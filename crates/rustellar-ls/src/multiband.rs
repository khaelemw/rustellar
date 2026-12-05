//! Several bands at once: one frequency for all, with one sinusoid for
//! every band or each band its own, and each band its own offset, fitted
//! exactly by weighted least squares (the multiband periodogram of
//! VanderPlas & Ivezic 2015, without its regularisation).

use std::num::NonZeroUsize;

use rustellar_core::LightCurve;

use crate::conditioned;
use crate::fast::{Grid, Local, Sums, fill_exact};
use crate::model::covariance;
use crate::parallel::{run_all, threads_for};
use crate::peaks::{Refine, refined, slope_from};
use crate::periodogram::{Buffer, Fit, GRAIN, has_avx2, normalize, solve};
use crate::sums::Sum;
use crate::{Frequencies, LombScargle, LsError, Mean, Normalization, Peak, Periodogram, Sinusoid};

/// Which sinusoid each band is fitted with.
///
/// Each band has its own offset either way (with [`Mean::Floating`] or
/// [`Mean::Subtracted`]): bands differ in their zero points.
///
/// # Examples
///
/// ```
/// use rustellar_ls::BandModel;
///
/// assert_eq!(BandModel::default(), BandModel::Shared);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum BandModel {
    /// One sinusoid for every band, the same amplitude and phase: two
    /// parameters whatever the number of bands, so the most sensitive
    /// where the signal is about the same in each (astropy's
    /// `LombScargleMultiband` with `nterms_base=1, nterms_band=0`, without
    /// regularisation).
    #[default]
    Shared,
    /// Each band its own sinusoid: the bands' own reductions in
    /// chi-squared add, for a signal whose amplitude or phase differs from
    /// band to band (`nterms_base=0, nterms_band=1`, without
    /// regularisation).
    Independent,
}

/// Several light curves of one star in different bands, set up for one
/// periodogram: the same frequency in every band, the sinusoid as
/// [`BandModel`] says, and each band its own offset.
///
/// Every band's times are measured from the middle of the whole span and
/// its weights scaled by the smallest error of any band, so the bands'
/// sums add. The power is the reduction in chi-squared of all the bands
/// together, against the reference chi-squared of all the bands, in any
/// [`Normalization`].
///
/// # Examples
///
/// ```
/// use rustellar_ls::{BandModel, Frequencies, LightCurve, Mean, Multiband, Normalization};
///
/// // A sinusoid of 0.37 cycles per day seen in two bands with different
/// // zero points and cadences.
/// let signal = |t: f64| 0.02 * (std::f64::consts::TAU * 0.37 * t).sin();
/// let g: Vec<f64> = (0..40).map(|i| 7.3 * f64::from(i)).collect();
/// let r: Vec<f64> = (0..30).map(|i| 9.1 * f64::from(i) + 2.0).collect();
/// let bands = [
///     LightCurve::from_days(g.clone(), g.iter().map(|&t| 15.0 + signal(t)).collect(), vec![1e-3; 40])?,
///     LightCurve::from_days(r.clone(), r.iter().map(|&t| 14.2 + signal(t)).collect(), vec![2e-3; 30])?,
/// ];
///
/// let mb = Multiband::new(&bands, Mean::Floating, BandModel::Shared)?;
/// let grid = Frequencies::uniform(0.30, 1e-4, 1000)?;
/// let p = mb.power(&grid, Normalization::Standard);
/// let best = mb.peaks(&p, 1)[0];
/// assert!((best.frequency() - 0.37).abs() < 1e-12);
///
/// // Each band's sinusoid: the same amplitude, its own offset.
/// let fits = mb.models(best.frequency())?;
/// assert!((fits[0].offset() - 15.0).abs() < 1e-12);
/// assert!((fits[1].offset() - 14.2).abs() < 1e-12);
/// assert!((fits[1].amplitude() - 0.02).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct Multiband {
    pub(crate) bands: Vec<LombScargle>,
    model: BandModel,
    mean: Mean,
    centre: f64,
    /// `1 / e_min^2`, the scale of every band's weights.
    scale: f64,
    /// The reference chi-squared of all the bands, in scaled weights.
    chi2_ref: f64,
    pub(crate) points: usize,
    threads: NonZeroUsize,
}

impl Multiband {
    /// Sets up `bands`, one light curve per band, with the given [`Mean`]
    /// (for each band) and [`BandModel`], computed on all cores.
    ///
    /// A band of one point, or of constant flux, is allowed: with a
    /// floating or subtracted mean it adds nothing to the power.
    ///
    /// # Errors
    ///
    /// - [`LsError::NoBands`] if `bands` is empty.
    /// - [`LsError::NoVariation`] if the reference chi-squared of all the
    ///   bands is zero.
    pub fn new(bands: &[LightCurve], mean: Mean, model: BandModel) -> Result<Self, LsError> {
        if bands.is_empty() {
            return Err(LsError::NoBands);
        }
        let (mut first, mut last, mut e_min) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY);
        for lc in bands {
            let time = lc.time();
            first = first.min(time[0].as_days());
            last = last.max(time[time.len() - 1].as_days());
            e_min = lc.flux_err().iter().copied().fold(e_min, f64::min);
        }
        let centre = first + 0.5 * (last - first);
        let bands: Vec<LombScargle> = bands
            .iter()
            .map(|lc| LombScargle::setup(lc, mean, centre, e_min))
            .collect();
        let mut chi2_ref = Sum::default();
        for band in &bands {
            chi2_ref.add(band.chi2_ref);
        }
        let chi2_ref = chi2_ref.value();
        if chi2_ref <= 0.0 {
            return Err(LsError::NoVariation);
        }
        Ok(Self {
            points: bands.iter().map(|b| b.time.len()).sum(),
            bands,
            model,
            mean,
            centre,
            scale: 1.0 / (e_min * e_min),
            chi2_ref,
            threads: std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN),
        })
    }

    /// The same, computed on `threads` threads.
    #[must_use]
    pub fn with_threads(self, threads: NonZeroUsize) -> Self {
        Self { threads, ..self }
    }

    /// The number of bands.
    #[must_use]
    pub fn bands(&self) -> usize {
        self.bands.len()
    }

    /// The [`BandModel`] fitted.
    #[must_use]
    pub const fn model(&self) -> BandModel {
        self.model
    }

    /// The [`Mean`] fitted in each band.
    #[must_use]
    pub const fn mean(&self) -> Mean {
        self.mean
    }

    /// The threads used.
    #[must_use]
    pub const fn threads(&self) -> NonZeroUsize {
        self.threads
    }

    /// The middle of all the bands' span, in days: the time the phases are
    /// measured from.
    #[must_use]
    pub const fn centre(&self) -> f64 {
        self.centre
    }

    /// The reference chi-squared of all the bands: each band's about its
    /// weighted mean, or about zero with [`Mean::Zero`].
    #[must_use]
    pub fn chi2_ref(&self) -> f64 {
        self.chi2_ref * self.scale
    }

    /// The power at each frequency, exactly, as
    /// [`LombScargle::power`](crate::LombScargle::power) does for one band:
    /// with [`BandModel::Shared`] the bands' normal equations added and
    /// solved once, with [`BandModel::Independent`] each band's solved and
    /// the reductions added.
    #[must_use]
    pub fn power(&self, frequencies: &Frequencies, normalization: Normalization) -> Periodogram {
        let n = frequencies.len();
        let mut power = vec![0.0; n];
        let threads = threads_for(self.threads.get(), n * self.points, GRAIN);
        let chunk = n.div_ceil(threads);
        let residual = matches!(normalization, Normalization::Model | Normalization::Log);
        let wide = has_avx2();
        run_all(power.chunks_mut(chunk).enumerate().map(|(k, out)| {
            move || {
                let mut buffers = self.buffers();
                for (j, p) in out.iter_mut().enumerate() {
                    let fit =
                        self.fit(frequencies.get(k * chunk + j), residual, wide, &mut buffers);
                    *p = self.normalized(fit, normalization);
                }
            }
        }));
        Periodogram {
            frequencies: frequencies.clone(),
            power,
            normalization,
        }
    }

    /// The power at each frequency of an even grid, each within `tolerance`
    /// of the exact power in the standard normalisation, in
    /// `O(n + B m log m)` for `n` points in all, `B` bands and `m`
    /// frequencies, as
    /// [`LombScargle::power_fast`](crate::LombScargle::power_fast) does for
    /// one band.
    ///
    /// Each band's sums come from its own three non-uniform FFTs on one
    /// plan. With [`BandModel::Shared`] the bands' sums and their error
    /// bounds add, and where the bound on the power's error exceeds
    /// `tolerance` the frequency is fitted exactly, as
    /// [`power`](Self::power). With [`BandModel::Independent`] each band
    /// is held to an equal share of the tolerance and fitted exactly on its
    /// own where it is not, so a small band costs little however often.
    /// The model and log normalisations divide by the chi-squared left,
    /// and are as accurate as that.
    ///
    /// # Errors
    ///
    /// - [`LsError::NotUniform`] unless `frequencies` is an even grid
    ///   ([`Frequencies::uniform`]).
    /// - [`LsError::NotPositive`] or [`LsError::NonFinite`] if `tolerance`
    ///   is not above zero and finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustellar_ls::{BandModel, Frequencies, LightCurve, Mean, Multiband, Normalization};
    ///
    /// let signal = |t: f64| 0.02 * (std::f64::consts::TAU * 0.37 * t).sin();
    /// let g: Vec<f64> = (0..400).map(|i| 0.73 * f64::from(i) + 0.1 * f64::from(i % 7)).collect();
    /// let r: Vec<f64> = (0..300).map(|i| 0.91 * f64::from(i) + 0.2).collect();
    /// let bands = [
    ///     LightCurve::from_days(g.clone(), g.iter().map(|&t| 15.0 + signal(t)).collect(), vec![1e-3; 400])?,
    ///     LightCurve::from_days(r.clone(), r.iter().map(|&t| 14.2 + signal(t)).collect(), vec![2e-3; 300])?,
    /// ];
    /// let grid = Frequencies::uniform(0.01, 1e-4, 5000)?;
    /// for model in [BandModel::Shared, BandModel::Independent] {
    ///     let mb = Multiband::new(&bands, Mean::Floating, model)?;
    ///     let fast = mb.power_fast(&grid, Normalization::Standard, 1e-9)?;
    ///     let exact = mb.power(&grid, Normalization::Standard);
    ///     for (a, b) in fast.power().iter().zip(exact.power()) {
    ///         assert!((a - b).abs() <= 1e-9);
    ///     }
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn power_fast(
        &self,
        frequencies: &Frequencies,
        normalization: Normalization,
        tolerance: f64,
    ) -> Result<Periodogram, LsError> {
        let threads = self.threads.get();
        let grid = Grid::new(frequencies, tolerance, threads)?;
        let residual = matches!(normalization, Normalization::Model | Normalization::Log);
        let allowed = tolerance * self.chi2_ref;
        let fits = match self.model {
            BandModel::Independent => {
                #[expect(clippy::cast_precision_loss, reason = "a band count")]
                let share = allowed / self.bands.len() as f64;
                let mut total = vec![[Sum::default(); 2]; frequencies.len()];
                for band in &self.bands {
                    let fits = band.fast_fits(&grid, frequencies, share, residual, threads);
                    for (t, fit) in total.iter_mut().zip(fits) {
                        t[0].add(fit.reduction);
                        t[1].add(fit.chi2);
                    }
                }
                total
                    .into_iter()
                    .map(|[reduction, chi2]| Fit {
                        reduction: reduction.value(),
                        chi2: chi2.value(),
                    })
                    .collect()
            }
            BandModel::Shared => self.shared_fast(&grid, frequencies, allowed, residual, threads),
        };
        Ok(Periodogram {
            frequencies: frequencies.clone(),
            power: fits
                .into_iter()
                .map(|fit| self.normalized(fit, normalization))
                .collect(),
            normalization,
        })
    }

    /// The shared fit at each frequency of the grid from every band's
    /// transforms, their sums and bounds added; exact wherever the bound on
    /// the reduction's error exceeds `allowed`.
    fn shared_fast(
        &self,
        grid: &Grid,
        frequencies: &Frequencies,
        allowed: f64,
        residual: bool,
        threads: usize,
    ) -> Vec<Fit> {
        let sums: Vec<Sums> = self
            .bands
            .iter()
            .map(|band| band.transforms(grid, threads))
            .collect();
        #[expect(clippy::cast_precision_loss, reason = "a point count")]
        let n = self.points as f64;
        let mut fits = vec![Fit::default(); frequencies.len()];
        let mut exact = Vec::new();
        for (k, fit) in fits.iter_mut().enumerate() {
            let mut local = Local::default();
            for (band, s) in self.bands.iter().zip(&sums) {
                local += band.local(s, k, grid.bound);
            }
            match local.bounded(n, allowed) {
                Some(reduction) => {
                    *fit = Fit {
                        reduction,
                        chi2: self.chi2_ref - reduction,
                    };
                }
                None => exact.push(k),
            }
        }
        let wide = has_avx2();
        fill_exact(
            &exact,
            &mut fits,
            threads,
            self.points,
            || self.buffers(),
            |k, buffers| self.fit(frequencies.get(k), residual, wide, buffers),
        );
        fits
    }

    /// The `count` highest peaks of `periodogram` (computed from this
    /// set-up), highest first, each refined off the grid to the zero of
    /// the power's derivative, as
    /// [`LombScargle::peaks`](crate::LombScargle::peaks).
    #[must_use]
    pub fn peaks(&self, periodogram: &Periodogram, count: usize) -> Vec<Peak> {
        let normalization = periodogram.normalization();
        let mut bands = Bands {
            multiband: self,
            buffers: self.buffers(),
            residual: matches!(normalization, Normalization::Model | Normalization::Log),
            wide: has_avx2(),
            normalization,
        };
        refined(periodogram, count, &mut bands)
    }

    /// Each band's sinusoid fitted at `frequency`, in cycles per day, in
    /// the order of the bands, with its standard errors: with
    /// [`BandModel::Shared`] the same cosine and sine (and errors from all
    /// the bands) and each band's own offset; with
    /// [`BandModel::Independent`] each band's own fit, as
    /// [`LombScargle::model`](crate::LombScargle::model). The phase is
    /// measured from [`centre`](Self::centre) in every band.
    ///
    /// # Errors
    ///
    /// [`LsError::NonFinite`] or [`LsError::NotPositive`] unless
    /// `frequency` is finite and above zero.
    pub fn models(&self, frequency: f64) -> Result<Vec<Sinusoid>, LsError> {
        if !frequency.is_finite() {
            return Err(LsError::NonFinite { name: "frequency" });
        }
        if frequency <= 0.0 {
            return Err(LsError::NotPositive { name: "frequency" });
        }
        match self.model {
            BandModel::Independent => self.bands.iter().map(|b| b.model(frequency)).collect(),
            BandModel::Shared => {
                let mut buffers = self.buffers();
                let mut means = Vec::with_capacity(self.bands.len());
                let mut total = [Sum::default(); 5];
                for (band, buffer) in self.bands.iter().zip(&mut buffers) {
                    means.push(band.centred(frequency, buffer));
                    for (t, s) in total.iter_mut().zip(band.sums(buffer)) {
                        t.add(s);
                    }
                }
                let [cc, cs, ss, yc, ys] = total.map(Sum::value);
                #[expect(clippy::cast_precision_loss, reason = "a point count")]
                let n = self.points as f64;
                let (cosine, sine) = solve(cc, cs, ss, yc, ys, n);
                let covariance = covariance(cc, cs, ss, n, self.scale);
                Ok(self
                    .bands
                    .iter()
                    .zip(means)
                    .map(|(band, m)| band.sinusoid(frequency, cosine, sine, covariance, m))
                    .collect())
            }
        }
    }

    /// A buffer for each band.
    pub(crate) fn buffers(&self) -> Vec<Buffer> {
        self.bands
            .iter()
            .map(|b| Buffer::new(b.time.len()))
            .collect()
    }

    fn normalized(&self, fit: Fit, normalization: Normalization) -> f64 {
        normalize(fit, normalization, self.chi2_ref, self.scale)
    }

    /// The fit of all the bands at `f`: the reduction in chi-squared and,
    /// if `residual`, the chi-squared left (else 0), in scaled weights.
    pub(crate) fn fit(&self, f: f64, residual: bool, wide: bool, buffers: &mut [Buffer]) -> Fit {
        match self.model {
            BandModel::Independent => {
                let (mut reduction, mut chi2) = (Sum::default(), Sum::default());
                for (band, buffer) in self.bands.iter().zip(buffers) {
                    let fit = band.fit(f, residual, wide, buffer);
                    reduction.add(fit.reduction);
                    chi2.add(fit.chi2);
                }
                Fit {
                    reduction: reduction.value(),
                    chi2: chi2.value(),
                }
            }
            BandModel::Shared => {
                #[cfg(target_arch = "x86_64")]
                if wide {
                    // SAFETY: `wide` only where the processor has AVX2.
                    return unsafe { self.shared_avx2(f, residual, buffers) };
                }
                self.shared(f, residual, buffers)
            }
        }
    }

    /// [`shared`](Self::shared) compiled for AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn shared_avx2(&self, f: f64, residual: bool, buffers: &mut [Buffer]) -> Fit {
        self.shared(f, residual, buffers)
    }

    /// The fit of one sinusoid to every band at `f`: each band's terms
    /// centred on its own means (its own offset), the bands' normal
    /// equations added, and solved once.
    #[inline(always)]
    fn shared(&self, f: f64, residual: bool, buffers: &mut [Buffer]) -> Fit {
        let mut total = [Sum::default(); 5];
        let (mut oc, mut os) = (Sum::default(), Sum::default());
        for (band, buffer) in self.bands.iter().zip(buffers.iter_mut()) {
            let (w, c_mean, s_mean) = band.centred(f, buffer);
            for (t, s) in total.iter_mut().zip(band.sums(buffer)) {
                t.add(s);
            }
            if self.mean == Mean::Floating {
                oc.add(w * c_mean * c_mean);
                os.add(w * s_mean * s_mean);
            }
        }
        let [cc, cs, ss, yc, ys] = total.map(Sum::value);
        if conditioned::ill(cc, cs, ss, oc.value(), os.value()) {
            let bands: Vec<&LombScargle> = self.bands.iter().collect();
            return conditioned::fit(&bands, f, residual);
        }
        #[expect(clippy::cast_precision_loss, reason = "a point count")]
        let (beta, gamma) = solve(cc, cs, ss, yc, ys, self.points as f64);
        let reduction = (beta * yc + gamma * ys).max(0.0);
        let mut chi2 = Sum::default();
        if residual {
            for (band, buffer) in self.bands.iter().zip(buffers.iter()) {
                for (((c, s), &wi), &y) in buffer
                    .c
                    .iter()
                    .zip(&buffer.s)
                    .zip(&band.weight)
                    .zip(&band.flux)
                {
                    let r = y - (beta * c.0 + gamma * s.0);
                    chi2.add(wi * r * r);
                }
            }
        }
        Fit {
            reduction,
            chi2: chi2.value(),
        }
    }

    /// The derivative of the reduction in chi-squared at `f`, over `2 pi`.
    pub(crate) fn slope(&self, f: f64, buffers: &mut [Buffer]) -> f64 {
        match self.model {
            BandModel::Independent => self
                .bands
                .iter()
                .zip(buffers)
                .map(|(band, buffer)| band.slope(f, buffer))
                .sum(),
            BandModel::Shared => {
                let (mut sums, mut d) = ([0.0; 5], [0.0; 5]);
                for (band, buffer) in self.bands.iter().zip(buffers) {
                    let (s, ds) = band.slope_sums(f, buffer);
                    for k in 0..5 {
                        sums[k] += s[k];
                        d[k] += ds[k];
                    }
                }
                #[expect(clippy::cast_precision_loss, reason = "a point count")]
                slope_from(sums, d, self.points as f64)
            }
        }
    }
}

/// The bands' [`Refine`].
struct Bands<'a> {
    multiband: &'a Multiband,
    buffers: Vec<Buffer>,
    residual: bool,
    wide: bool,
    normalization: Normalization,
}

impl Refine for Bands<'_> {
    fn slope(&mut self, f: f64) -> f64 {
        self.multiband.slope(f, &mut self.buffers)
    }

    fn power(&mut self, f: f64) -> f64 {
        let fit = self
            .multiband
            .fit(f, self.residual, self.wide, &mut self.buffers);
        self.multiband.normalized(fit, self.normalization)
    }
}

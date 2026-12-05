//! The periodogram on an even grid by non-uniform FFTs, to a tolerance:
//! each frequency's sums from three transforms, a bound on each power's
//! error from the transforms', and the exact fit wherever the bound is not
//! met.

use crate::fft::Complex;
use crate::nufft::Nufft;
use crate::parallel::{run_all, threads_for};
use crate::periodogram::{Buffer, Fit, GRAIN, has_avx2, solve};
use crate::sums::{phase, split, two_product_split};
use crate::{Frequencies, LombScargle, LsError, Mean, Normalization, Periodogram};

/// The smallest tolerance asked of the transforms, near their limit.
const SMALLEST: f64 = 1e-14;

impl LombScargle {
    /// The power at each frequency of an even grid, each within `tolerance`
    /// of the exact power in the standard normalisation (a fraction of the
    /// reference chi-squared), in `O(n + m log m)` for `n` points and `m`
    /// frequencies.
    ///
    /// The sums of the fit at every frequency come from three non-uniform
    /// FFTs (Leroy 2012) with the kernel of Barnett, Magland & af
    /// Klinteberg (2019), each point's phase exact; each power's error is
    /// bounded from the transforms' error, and where the bound exceeds
    /// `tolerance` (the lowest frequencies, where the fit's terms nearly
    /// coincide, and degenerate ones) the power is computed exactly
    /// instead, as [`power`](Self::power). So every power is within
    /// `tolerance`, however the data fall. The other normalisations come
    /// from the same sums: the model and log ones divide by the chi-squared
    /// left, and are as accurate as that.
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
    /// use rustellar_ls::{Frequencies, LightCurve, LombScargle, Mean, Normalization};
    ///
    /// let time: Vec<f64> = (0..2000).map(|i| 0.015 * f64::from(i) + 1e-4 * f64::from(i % 3)).collect();
    /// let flux = time.iter().map(|t| (std::f64::consts::TAU * 1.3 * t).sin() + 0.1 * (t * 7.7).sin()).collect();
    /// let lc = LightCurve::from_days(time, flux, vec![0.1; 2000])?;
    /// let ls = LombScargle::new(&lc, Mean::Floating)?;
    /// let grid = Frequencies::uniform(0.01, 0.002, 5000)?;
    ///
    /// let fast = ls.power_fast(&grid, Normalization::Standard, 1e-10)?;
    /// let exact = ls.power(&grid, Normalization::Standard);
    /// for (a, b) in fast.power().iter().zip(exact.power()) {
    ///     assert!((a - b).abs() <= 1e-10);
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
        let fits = self.fast_fits(
            &grid,
            frequencies,
            tolerance * self.chi2_ref,
            residual,
            threads,
        );
        Ok(Periodogram {
            frequencies: frequencies.clone(),
            power: fits
                .into_iter()
                .map(|fit| self.normalized(fit, normalization))
                .collect(),
            normalization,
        })
    }

    /// The fit at each frequency of the grid, each reduction within
    /// `allowed` (in scaled weights) of the exact one: from the transforms
    /// where their bound allows, else exact; the chi-squared left exact
    /// there if `residual`, else the reference less the reduction.
    pub(crate) fn fast_fits(
        &self,
        grid: &Grid,
        frequencies: &Frequencies,
        allowed: f64,
        residual: bool,
        threads: usize,
    ) -> Vec<Fit> {
        let sums = self.transforms(grid, threads);
        #[expect(clippy::cast_precision_loss, reason = "a point count")]
        let n = self.time.len() as f64;
        let mut fits = vec![Fit::default(); frequencies.len()];
        let mut exact = Vec::new();
        for (k, fit) in fits.iter_mut().enumerate() {
            match self.local(&sums, k, grid.bound).bounded(n, allowed) {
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
            self.time.len(),
            || Buffer::new(self.time.len()),
            |k, buffer| self.fit(frequencies.get(k), residual, wide, buffer),
        );
        fits
    }

    /// The three transforms' sums at each mode: `sum w e`, `sum w y e` at
    /// the frequencies and `sum w e` at twice them, `e` the turn of each
    /// point at the frequency.
    pub(crate) fn transforms(&self, grid: &Grid, threads: usize) -> Sums {
        let (centre, step) = (grid.centre, grid.step);
        let n = self.time.len();
        let mut once = Vec::with_capacity(n);
        let mut twice = Vec::with_capacity(n);
        let mut w = Vec::with_capacity(n);
        let mut wy = Vec::with_capacity(n);
        let mut w2 = Vec::with_capacity(n);
        let (step_halves, centre_halves) = (split(step), split(centre));
        let centre2 = 2.0 * centre;
        let centre2_halves = split(centre2);
        for ((&t, &th), (&wi, &y)) in self
            .time
            .iter()
            .zip(&self.halves)
            .zip(self.weight.iter().zip(&self.flux))
        {
            // Each point's place on the transforms' circle, in cycles.
            once.push(cycles(step, step_halves, t, th));
            twice.push(cycles(
                2.0 * step,
                (2.0 * step_halves.0, 2.0 * step_halves.1),
                t,
                th,
            ));
            let e = value(phase(centre, centre_halves, t, th));
            let e2 = value(phase(centre2, centre2_halves, t, th));
            w.push(Complex::new(wi * e.re, wi * e.im));
            wy.push(Complex::new(wi * y * e.re, wi * y * e.im));
            w2.push(Complex::new(wi * e2.re, wi * e2.im));
        }
        let [w, wy] = grid.plan.run(&once, [&w, &wy], threads);
        let [w2] = grid.plan.run(&twice, [&w2], threads);
        let weight_sum = self.weight.iter().sum();
        let flux_sum = self
            .weight
            .iter()
            .zip(&self.flux)
            .map(|(w, y)| w * y.abs())
            .sum();
        Sums {
            w,
            wy,
            w2,
            weight_sum,
            flux_sum,
        }
    }

    /// The normal equations' sums at mode `k`, with their errors (the sums'
    /// error `bound` times the strengths' sizes).
    pub(crate) fn local(&self, sums: &Sums, k: usize, bound: f64) -> Local {
        let (a, b, c) = (sums.w[k], sums.wy[k], sums.w2[k]);
        let w = sums.weight_sum;
        // The sums' errors: the transforms' times their strengths' sizes.
        let (dw, dy) = (bound * w, bound * sums.flux_sum);
        let (cc, ss, cs, d_matrix);
        if self.mean == Mean::Floating {
            let (mc, ms) = (a.re / w, a.im / w);
            cc = 0.5 * (w + c.re) - a.re * mc;
            ss = 0.5 * (w - c.re) - a.im * ms;
            cs = 0.5 * c.im - a.re * ms;
            d_matrix = 0.5 * dw + 2.0 * (mc.abs() + ms.abs()) * dw + dw * dw / w;
        } else {
            cc = 0.5 * (w + c.re);
            ss = 0.5 * (w - c.re);
            cs = 0.5 * c.im;
            d_matrix = 0.5 * dw;
        }
        Local {
            cc,
            cs,
            ss,
            yc: b.re,
            ys: b.im,
            d_matrix,
            dy,
        }
    }
}

/// An even grid's transforms: their plan, the grid's middle and step (the
/// frequencies `centre + m step`, `m` from `-modes / 2`), and the bound on
/// each sum's error over its strengths' size.
pub(crate) struct Grid {
    plan: Nufft,
    pub(crate) centre: f64,
    pub(crate) step: f64,
    pub(crate) bound: f64,
}

impl Grid {
    /// The plan for `frequencies` to `tolerance` on the standard power.
    ///
    /// # Errors
    ///
    /// - [`LsError::NotUniform`] unless `frequencies` is an even grid.
    /// - [`LsError::NotPositive`] or [`LsError::NonFinite`] if `tolerance`
    ///   is not above zero and finite.
    pub(crate) fn new(
        frequencies: &Frequencies,
        tolerance: f64,
        threads: usize,
    ) -> Result<Self, LsError> {
        if !tolerance.is_finite() {
            return Err(LsError::NonFinite { name: "tolerance" });
        }
        if tolerance <= 0.0 {
            return Err(LsError::NotPositive { name: "tolerance" });
        }
        let Some(step) = frequencies.uniform_step() else {
            return Err(LsError::NotUniform);
        };
        // The transforms to a hundredth of the tolerance: a power's error
        // is a few times theirs where the fit is well conditioned.
        let accuracy = (0.01 * tolerance).max(SMALLEST);
        let plan = Nufft::new(frequencies.len(), accuracy, threads);
        let half = plan.modes() / 2;
        // Frequencies `centre + m step`, m from -half: f_k at m = k - half.
        #[expect(clippy::cast_precision_loss, reason = "at most a billion")]
        let centre = frequencies.min() + half as f64 * step;
        Ok(Self {
            plan,
            centre,
            step,
            bound: 2.0 * accuracy,
        })
    }
}

/// The normal equations' sums at one frequency (centred on the offsets if
/// floating), with bounds on the matrix's error (`d_matrix`, each entry)
/// and the right-hand side's (`dy`). Bands' sums add.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Local {
    pub(crate) cc: f64,
    pub(crate) cs: f64,
    pub(crate) ss: f64,
    pub(crate) yc: f64,
    pub(crate) ys: f64,
    pub(crate) d_matrix: f64,
    pub(crate) dy: f64,
}

impl std::ops::AddAssign for Local {
    fn add_assign(&mut self, o: Self) {
        self.cc += o.cc;
        self.cs += o.cs;
        self.ss += o.ss;
        self.yc += o.yc;
        self.ys += o.ys;
        self.d_matrix += o.d_matrix;
        self.dy += o.dy;
    }
}

impl Local {
    /// The reduction in chi-squared from these sums (`n` points), or
    /// `None` unless its bound on the error is within `allowed`.
    pub(crate) fn bounded(&self, n: f64, allowed: f64) -> Option<f64> {
        let Self {
            cc,
            cs,
            ss,
            yc,
            ys,
            d_matrix,
            dy,
        } = *self;
        let trace = cc + ss;
        let det = cc * ss - cs * cs;
        // The fit is known only if the matrix's smaller eigenvalue is well
        // above its error.
        if det.is_nan() || det <= 0.0 || det / trace <= 4.0 * d_matrix {
            return None;
        }
        let (beta, gamma) = solve(cc, cs, ss, yc, ys, n);
        let reduction = (beta * yc + gamma * ys).max(0.0);
        let size = beta.abs() + gamma.abs();
        // First order in the errors, doubled: 2 x . db + x . dA x.
        let error = 2.0 * (2.0 * size * dy + size * size * d_matrix);
        (error <= allowed).then_some(reduction)
    }
}

/// The exact fits at `indices`, `fit(k, buffer)` on up to `threads`
/// threads with a buffer from `buffer` each, `points` the work per fit.
pub(crate) fn fill_exact<B>(
    indices: &[usize],
    fits: &mut [Fit],
    threads: usize,
    points: usize,
    buffer: impl Fn() -> B + Sync,
    fit: impl Fn(usize, &mut B) -> Fit + Sync,
) {
    if indices.is_empty() {
        return;
    }
    let threads = threads_for(threads, indices.len() * points, GRAIN);
    let chunk = indices.len().div_ceil(threads);
    let (buffer, fit) = (&buffer, &fit);
    let results = run_all(indices.chunks(chunk).map(|part| {
        move || {
            let mut b = buffer();
            part.iter().map(|&k| fit(k, &mut b)).collect::<Vec<_>>()
        }
    }));
    for (&k, f) in indices.iter().zip(results.into_iter().flatten()) {
        fits[k] = f;
    }
}

/// The transforms' sums at each mode, and the strengths' sizes.
pub(crate) struct Sums {
    w: Vec<Complex>,
    wy: Vec<Complex>,
    w2: Vec<Complex>,
    weight_sum: f64,
    flux_sum: f64,
}

/// `f t` in cycles less the nearest whole number, from the exact product.
fn cycles(f: f64, f_halves: (f64, f64), t: f64, t_halves: (f64, f64)) -> f64 {
    let (hi, lo) = two_product_split(f, f_halves, t, t_halves);
    (hi - hi.round()) + lo
}

/// The turn from its terms' bases and parts.
fn value(((cb, cx), (sb, sx)): ((f64, f64), (f64, f64))) -> Complex {
    Complex::new(cb + cx, sb + sx)
}

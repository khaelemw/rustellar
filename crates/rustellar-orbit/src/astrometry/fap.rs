//! The false-alarm probability of the highest peak of a periodogram of
//! circular orbits, after Baluev (2008, MNRAS 385, 1279), equations 6 to 8
//! with `d = 4` added parameters; in logarithms, so small probabilities
//! keep their digits.

use std::f64::consts::PI;

use super::{AstrometricPeriodogram, Exact};
use crate::error::OrbitError;

/// How the noise is taken when judging a periodogram's peak (Baluev 2008,
/// equations 1 and 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Noise {
    /// The errors (with any jitter) right but for a common factor: the
    /// power is the fall in `chi^2` over the background's `chi^2` (Baluev's
    /// `z_1`, the normalised periodogram).
    #[default]
    Scaled,
    /// The errors (with any jitter) right: the power is half the fall in
    /// `chi^2` (Baluev's `z`).
    Known,
}

/// The circular orbit's added parameters: `A, B, F, G`.
const ADDED: f64 = 4.0;

/// The null distribution for one data set, background and maximum
/// frequency.
struct Null {
    noise: Noise,
    /// The degrees of freedom with the orbit, `N_K`.
    nk: f64,
    /// The background's `chi^2`.
    chi_squared: f64,
    /// `ln W`: `W = f_max T_eff` the effective number of frequencies,
    /// `T_eff = sqrt(4 pi D_t)`.
    ln_w: f64,
    /// `ln(G(N_H / 2) / G((N_K + 1) / 2))`.
    ln_gamma: f64,
}

impl Null {
    /// `ln` of the probability at one frequency fixed in advance: the
    /// normalised power is `Beta(2, N_K / 2)`, with tail
    /// `(1 - p)^b (1 + b p)`, `b = N_K / 2`; the known-noise power
    /// `Gamma(2, 1)`, with tail `e^-z (1 + z)`.
    fn ln_single(&self, fall: f64) -> f64 {
        match self.noise {
            Noise::Scaled => {
                let p = fall / self.chi_squared;
                let b = 0.5 * self.nk;
                b.mul_add((-p).ln_1p(), (b * p).ln_1p())
            }
            Noise::Known => {
                let z = 0.5 * fall;
                -z + z.ln_1p()
            }
        }
    }

    /// `ln tau` (Baluev 2008, equations 7 and 8, with the alias-free
    /// bandwidth `A = 2 pi^((d + 1) / 2) W / G(d / 2)` for `d` parameters at
    /// one frequency): `W z^(3/2) e^-z`, or
    /// `W G(N_H / 2) / G((N_K + 1) / 2) p^(3/2) (1 - p)^((N_K - 1) / 2)`.
    fn ln_tau(&self, fall: f64) -> f64 {
        match self.noise {
            Noise::Scaled => {
                let p = fall / self.chi_squared;
                self.ln_w + self.ln_gamma + 1.5 * p.ln() + 0.5 * (self.nk - 1.0) * (-p).ln_1p()
            }
            Noise::Known => {
                let z = 0.5 * fall;
                self.ln_w + 1.5 * z.ln() - z
            }
        }
    }

    /// The alias-free approximation `1 - (1 - p1) e^-tau` (Baluev 2008,
    /// equation 6).
    fn probability(&self, fall: f64) -> f64 {
        if fall.is_nan() || fall <= 0.0 {
            return 1.0;
        }
        if self.noise == Noise::Scaled && fall >= self.chi_squared {
            return 0.0;
        }
        let single = self.ln_single(fall).exp();
        let tau = self.ln_tau(fall).exp();
        single.mul_add((-tau).exp(), -(-tau).exp_m1()).min(1.0)
    }
}

impl AstrometricPeriodogram {
    /// The probability that noise alone gives a highest peak with a fall in
    /// `chi^2` of at least `fall` over frequencies up to
    /// `maximum_frequency` (the inverse of the shortest trial period), with
    /// the noise taken as `noise` says: Baluev's (2008) alias-free
    /// approximation `1 - (1 - p1) e^-tau` (equation 6), an upper bound
    /// close where the probability is small, with `p1` the probability at
    /// one frequency and `tau` from equations 7 and 8 for the four
    /// Thiele-Innes constants added at one frequency. The effective number
    /// of frequencies is `W = f_max sqrt(4 pi D_t)`, with `D_t` the
    /// variance of the epochs weighted by each epoch's whitened rows
    /// (`1 / sigma^2` along a scan, the trace of the inverse covariance for
    /// positions).
    ///
    /// For circular orbits only, as [`AstrometricPeriodogram::new`] scans:
    /// a grid of eccentricities searches more and its peaks are higher.
    /// Any jitter in the data is in the errors; the background and its
    /// degrees of freedom are this periodogram's.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Eccentricity`] for a grid with an eccentricity above
    /// 0, [`OrbitError::Period`] unless `maximum_frequency` is finite and
    /// positive, [`OrbitError::Degenerate`] as for
    /// [`AstrometricPeriodogram::chi_squared_null`].
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroUsize;
    ///
    /// use rustellar_orbit::{AstrometricPeriodogram, Astrometry, Noise};
    ///
    /// // Noise alone: along-scan measurements of a fixed proper motion.
    /// let n = 120;
    /// let time: Vec<f64> = (0..n).map(|i| 12.5 * f64::from(i)).collect();
    /// let angle: Vec<f64> = (0..n).map(|i| 2.1 * f64::from(i)).collect();
    /// // Uniform scatter of standard deviation 0.1 from a hash of i.
    /// let noise = |i: i32| ((f64::from(i).sin() * 43758.5453).rem_euclid(1.0) - 0.5) * 0.3464;
    /// let abscissa: Vec<f64> = (0..n).map(noise).collect();
    /// let data = Astrometry::along_scan(time, &abscissa, &vec![0.1; 120], &angle)?;
    /// let search = AstrometricPeriodogram::new(data)?;
    /// let periods = search.periods(20.0, 2000.0, 5.0)?;
    /// let result = search.run(&periods, NonZeroUsize::MIN)?;
    /// let peak = result.delta_chi_squared()[result.best()];
    /// let fap = search.false_alarm_probability(peak, 1.0 / 20.0, Noise::Scaled)?;
    /// assert!(fap > 0.01);
    /// // The fall needed for a false-alarm probability of 1e-3.
    /// let level = search.false_alarm_level(1e-3, 1.0 / 20.0, Noise::Scaled)?;
    /// assert!(level > peak);
    /// # Ok::<(), rustellar_orbit::OrbitError>(())
    /// ```
    pub fn false_alarm_probability(
        &self,
        fall: f64,
        maximum_frequency: f64,
        noise: Noise,
    ) -> Result<f64, OrbitError> {
        Ok(self.null(maximum_frequency, noise)?.probability(fall))
    }

    /// The fall in `chi^2` whose false-alarm probability (as
    /// [`AstrometricPeriodogram::false_alarm_probability`]) is
    /// `probability`, to a few ulps.
    ///
    /// # Errors
    ///
    /// As [`AstrometricPeriodogram::false_alarm_probability`], and
    /// [`OrbitError::NotFinite`] unless `probability` is in `(0, 1)`.
    pub fn false_alarm_level(
        &self,
        probability: f64,
        maximum_frequency: f64,
        noise: Noise,
    ) -> Result<f64, OrbitError> {
        if !(probability > 0.0 && probability < 1.0) {
            return Err(OrbitError::NotFinite);
        }
        let null = self.null(maximum_frequency, noise)?;
        let ln_p = probability.ln();
        // The probability is at least the single frequency's, which falls
        // steadily: the level is above that one's, and below the first
        // doubling past it where the probability is below.
        let single = |fall: f64| null.ln_single(fall) - ln_p;
        let top = if noise == Noise::Scaled {
            null.chi_squared
        } else {
            f64::INFINITY
        };
        let mut low = 0.0;
        let mut high = 1.0_f64.min(0.5 * top);
        while single(high) > 0.0 {
            low = high;
            high = (2.0 * high).min(0.5 * (high + top));
        }
        let low = bisect(single, low, high);
        let total = |fall: f64| {
            let p = null.probability(fall);
            if p > 0.0 {
                p.ln() - ln_p
            } else {
                f64::NEG_INFINITY
            }
        };
        let mut high = (2.0 * low).min(0.5 * (low + top));
        while total(high) > 0.0 {
            high = (2.0 * high).min(0.5 * (high + top));
        }
        Ok(bisect(total, low, high))
    }

    fn null(&self, maximum_frequency: f64, noise: Noise) -> Result<Null, OrbitError> {
        if self.grid.eccentricities.iter().any(|&e| e > 0.0) {
            return Err(OrbitError::Eccentricity);
        }
        if !(maximum_frequency.is_finite() && maximum_frequency > 0.0) {
            return Err(OrbitError::Period);
        }
        let chi_squared = self.chi_squared_background()?;
        #[allow(clippy::cast_precision_loss)]
        let n = self.data.len() as f64;
        #[allow(clippy::cast_precision_loss)]
        let nh = n - self.background_columns() as f64;
        let nk = nh - ADDED;
        debug_assert!(nk >= 1.0, "new and with_motion leave a degree of freedom");
        // The weighted variance of the epochs, in two compensated passes.
        let (mut weight, mut first) = (Exact::default(), Exact::default());
        for &(i, u, v) in &self.data.rows {
            let w = u.mul_add(u, v * v);
            weight.add_product(w, 1.0);
            first.add_product(w, self.data.time[i]);
        }
        let (weight, mean) = (weight.value(), first.value() / weight.value());
        let mut spread = Exact::default();
        for &(i, u, v) in &self.data.rows {
            let d = self.data.time[i] - mean;
            spread.add_product(u.mul_add(u, v * v), d * d);
        }
        let variance = spread.value() / weight;
        // G(N_H / 2) / G((N_K + 1) / 2) = G(x + 3/2) / G(x) with x = (N_K +
        // 1) / 2 = (x + 1/2) G(x + 1/2) / G(x).
        let x = 0.5 * (nk + 1.0);
        Ok(Null {
            noise,
            nk,
            chi_squared,
            ln_w: (maximum_frequency * (4.0 * PI * variance).sqrt()).ln(),
            ln_gamma: (x + 0.5).ln() + gamma_ratio(x).ln(),
        })
    }
}

/// The root of `g`, falling from `g(low) >= 0` to `g(high) <= 0`, by
/// bisection to adjacent doubles.
fn bisect(g: impl Fn(f64) -> f64, mut low: f64, mut high: f64) -> f64 {
    for _ in 0..2100 {
        let mid = 0.5 * (low + high);
        if mid <= low || mid >= high {
            break;
        }
        if g(mid) > 0.0 {
            low = mid;
        } else {
            high = mid;
        }
    }
    0.5 * (low + high)
}

/// `G(x + 1/2) / G(x)` for `x` at least 1/2, `G` the gamma function: up by
/// `G(x + 3/2) / G(x + 1) = (x + 1/2) / x G(x + 1/2) / G(x)` to at least
/// 20, then `sqrt(x) e^s` with `s` the asymptotic series of
/// `ln(G(x + 1/2) / G(x)) - ln(x) / 2` in odd powers of `1 / x`.
fn gamma_ratio(x: f64) -> f64 {
    let mut x = x;
    let mut factor = 1.0;
    while x < 20.0 {
        factor *= x / (x + 0.5);
        x += 1.0;
    }
    let inverse = 1.0 / x;
    let i2 = inverse * inverse;
    let series = inverse
        * (-1.0 / 8.0
            + i2 * (1.0 / 192.0
                + i2 * (-1.0 / 640.0
                    + i2 * (17.0 / 14336.0 + i2 * (-31.0 / 18432.0 + i2 * (691.0 / 180_224.0))))));
    factor * x.sqrt() * series.exp()
}

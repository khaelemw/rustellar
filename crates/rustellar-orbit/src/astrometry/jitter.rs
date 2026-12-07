//! A jitter estimated with the linear parameters profiled: by maximum
//! likelihood or restricted maximum likelihood, by Fisher scoring in a
//! bracket.

use super::{AstrometricFit, AstrometricPeriodogram, Decomposed, Exact};
use crate::error::OrbitError;
use crate::kepler::Kepler;

/// How [`AstrometricPeriodogram::fit_with_jitter`] estimates the jitter `s`,
/// a variance `v = s^2` added to every measurement's (to both coordinates'
/// for positions; see [`Astrometry::with_jitter`](super::Astrometry::with_jitter)).
///
/// Both maximise a likelihood in `v` with the linear parameters (the
/// background and the Thiele-Innes constants) at their weighted least
/// squares for that `v`, so the result is the joint maximum over all of
/// them. The model is the one-variance-component linear model, as in
/// random-effects meta-regression, where both are the standard estimators.
/// Each has the Fisher information of `v` it states; the standard error of
/// `s` follows by the delta method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum JitterEstimate {
    /// Maximum likelihood: the Gaussian likelihood's maximum (Baluev 2009,
    /// MNRAS 393, 969, eqs. 1 and 4), as the Bayesian information criterion
    /// takes it. Biased low: it counts the fitted parameters' share of the
    /// residuals as noise, by about `d / n` of the variance with `d`
    /// parameters and `n` measurements. Fisher information
    /// `tr(C^-2) / 2` (Baluev's eq. 8), `C` the covariance.
    #[default]
    MaximumLikelihood,
    /// Restricted maximum likelihood (Patterson & Thompson 1971, Biometrika
    /// 58, 545; Harville 1977, JASA 72, 320): the likelihood of `v` with
    /// the linear parameters marginalised under a flat prior, which allows
    /// for their degrees of freedom: the exact form of Baluev's (2009)
    /// eq. 10 correction, and the estimator favoured for the same model in
    /// meta-analysis (Viechtbauer 2005, J. Educ. Behav. Stat. 30, 261).
    /// Fisher information `tr(P^2) / 2`, with
    /// `P = C^-1 - C^-1 X (X^T C^-1 X)^-1 X^T C^-1` and `X` the design.
    Restricted,
}

/// Steps of the search in `v` at most; it takes about ten.
const STEPS: usize = 100;

impl AstrometricPeriodogram {
    /// The linear fit at one period, eccentricity and time of periastron,
    /// as [`AstrometricPeriodogram::fit`], with a jitter estimated as
    /// `estimate` says; any jitter in the data is replaced. The fit's
    /// covariance is at the estimated jitter; its
    /// [`log_likelihood`](AstrometricFit::log_likelihood) is the Gaussian
    /// one there.
    ///
    /// # Errors
    ///
    /// As [`AstrometricPeriodogram::fit`], and
    /// [`OrbitError::TooFewPoints`] unless the measurements outnumber the
    /// linear parameters by two or more.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustellar_orbit::{AstrometricPeriodogram, Astrometry, JitterEstimate};
    ///
    /// // Along-scan measurements whose stated errors (0.1) are too small:
    /// // the scatter about a proper motion is 0.3.
    /// let n = 400;
    /// let time: Vec<f64> = (0..n).map(|i| 3.7 * f64::from(i)).collect();
    /// let angle: Vec<f64> = (0..n).map(|i| 0.7 * f64::from(i)).collect();
    /// // Uniform scatter of standard deviation 0.3 from a hash of i.
    /// let noise = |i: i32| ((f64::from(i).sin() * 43758.5453).rem_euclid(1.0) - 0.5) * 1.0392;
    /// let abscissa: Vec<f64> = (0..n)
    ///     .map(|i| {
    ///         let t = time[i as usize];
    ///         let (s, c) = angle[i as usize].sin_cos();
    ///         (1.0 + 0.01 * t) * s + (-2.0 + 0.003 * t) * c + noise(i)
    ///     })
    ///     .collect();
    /// let data = Astrometry::along_scan(time, &abscissa, &vec![0.1; 400], &angle)?;
    /// let search = AstrometricPeriodogram::new(data)?;
    /// let fit = search.fit_background_with_jitter(JitterEstimate::Restricted)?;
    /// // The stated 0.1 and the jitter make up the scatter.
    /// let total = 0.1_f64.hypot(fit.jitter());
    /// assert!((total - 0.3).abs() < 0.03);
    /// # Ok::<(), rustellar_orbit::OrbitError>(())
    /// ```
    pub fn fit_with_jitter(
        &self,
        period: f64,
        eccentricity: f64,
        time_of_periastron: f64,
        estimate: JitterEstimate,
    ) -> Result<AstrometricFit, OrbitError> {
        if !(period.is_finite() && period > 0.0) {
            return Err(OrbitError::Period);
        }
        if !time_of_periastron.is_finite() {
            return Err(OrbitError::NotFinite);
        }
        let kepler = Kepler::new(eccentricity)?;
        self.solve_jitter(Some((kepler, period, time_of_periastron)), estimate)
    }

    /// The linear fit of the background alone, as
    /// [`AstrometricPeriodogram::fit_background`], with a jitter estimated
    /// as `estimate` says.
    ///
    /// # Errors
    ///
    /// As [`AstrometricPeriodogram::fit_with_jitter`].
    pub fn fit_background_with_jitter(
        &self,
        estimate: JitterEstimate,
    ) -> Result<AstrometricFit, OrbitError> {
        self.solve_jitter(None, estimate)
    }

    /// This periodogram with jitter `sqrt(v)` in the data.
    fn jittered(&self, v: f64) -> Self {
        let mut out = self.clone();
        out.data.jitter = v.sqrt();
        out.data.whiten();
        out
    }

    /// The root in `v >= 0` of the likelihood's slope, or `0` where the
    /// slope is not positive there: Fisher scoring, kept in the bracket of
    /// the steps so far (`slope(lo) > 0 > slope(hi)`), with a secant or
    /// bisection where a step would leave it or the bracket shrinks slowly.
    fn solve_jitter(
        &self,
        trial: Option<(Kepler, f64, f64)>,
        estimate: JitterEstimate,
    ) -> Result<AstrometricFit, OrbitError> {
        let n = self.background_columns() + if trial.is_some() { 4 } else { 0 };
        if self.data.len() < n + 2 {
            return Err(OrbitError::TooFewPoints);
        }
        // The orbit's positions do not depend on the jitter: once.
        let orbit = self.orbit_positions(trial.as_ref());
        let evaluate = |v: f64| -> Result<(Self, Decomposed, f64, f64), OrbitError> {
            let at = self.jittered(v);
            let decomposed = at.decompose_at(orbit.as_deref())?;
            let (slope, information) = at.score(&decomposed, estimate);
            if !(slope.is_finite() && information.is_finite() && information > 0.0) {
                return Err(OrbitError::NotFinite);
            }
            Ok((at, decomposed, slope, information))
        };
        let mut current = evaluate(0.0)?;
        let mut v = 0.0;
        if current.2 > 0.0 {
            let (mut lo, mut slope_lo) = (0.0, current.2);
            let (mut hi, mut slope_hi) = (f64::INFINITY, f64::NAN);
            let mut widths = [f64::INFINITY; 2];
            let mut next = current.2 / current.3;
            for _ in 0..STEPS {
                v = next;
                current = evaluate(v)?;
                let (slope, information) = (current.2, current.3);
                if slope == 0.0 {
                    break;
                }
                if slope > 0.0 {
                    (lo, slope_lo) = (v, slope);
                } else {
                    (hi, slope_hi) = (v, slope);
                }
                let scoring = v + slope / information;
                let slow = hi - lo > 0.5 * widths[0];
                widths = [widths[1], hi - lo];
                next = if scoring > lo && scoring < hi && !slow {
                    scoring
                } else {
                    let secant = lo - slope_lo * (hi - lo) / (slope_hi - slope_lo);
                    if secant > lo && secant < hi && !slow {
                        secant
                    } else {
                        0.5 * (lo + hi)
                    }
                };
                if !next.is_finite() {
                    // No root below: the bracket's top is still open.
                    next = 4.0 * v;
                }
                if (next - v).abs() <= 4.0 * f64::EPSILON * v
                    || (hi.is_finite() && hi - lo <= 4.0 * f64::EPSILON * hi)
                {
                    break;
                }
            }
        }
        let (at, decomposed, _, information) = current;
        // In s = sqrt(v): I_s = 4 v I_v.
        let jitter_error = (v > 0.0).then(|| 0.5 / (v * information).sqrt());
        at.finish(trial, &decomposed, jitter_error)
    }

    /// The slope in `v` of the (restricted) log-likelihood at this data's
    /// jitter, with the linear parameters at their least squares (exact by
    /// the envelope theorem), and its Fisher information.
    ///
    /// Per epoch, `B` is the Gram matrix of its whitened rows' `(u, v)`:
    /// `W W^T` for the whitening `W`, so the slope is
    /// `(r^T B r - tr B) / 2` over the whitened residuals `r` (restricted:
    /// plus `tr(Q1^T B Q1) / 2`, `Q1` the design's orthonormal basis), and
    /// the information `tr(B^2) / 2` (restricted:
    /// `(tr(B^2) - 2 |B Q1|^2 + |Q1^T B Q1|^2) / 2`).
    fn score(&self, decomposed: &Decomposed, estimate: JitterEstimate) -> (f64, f64) {
        let m = self.data.len();
        let n = decomposed.n;
        let restricted = estimate == JitterEstimate::Restricted;
        let mut r = vec![0.0; m];
        r[n..].copy_from_slice(&decomposed.z[n..]);
        decomposed.qr.apply(&mut r);
        let q = if restricted {
            let mut q = vec![0.0; m * n];
            for (k, col) in q.chunks_exact_mut(m).enumerate() {
                col[k] = 1.0;
                decomposed.qr.apply(col);
            }
            q
        } else {
            Vec::new()
        };
        let rows = &self.data.rows;
        let mut slope = Exact::default();
        let mut squares = 0.0;
        let mut projected = 0.0;
        let mut gram = vec![0.0; if restricted { n * n } else { 0 }];
        let mut bq = vec![0.0; if restricted { n } else { 0 }];
        let mut start = 0;
        while start < m {
            let epoch = rows[start].0;
            let end = (start + 1..m).find(|&k| rows[k].0 != epoch).unwrap_or(m);
            for k in start..end {
                bq.fill(0.0);
                for l in start..end {
                    let b = rows[k].1.mul_add(rows[l].1, rows[k].2 * rows[l].2);
                    slope.add_product(b, r[k] * r[l]);
                    if k == l {
                        slope.add_product(-b, 1.0);
                    }
                    squares += b * b;
                    if restricted {
                        for (c, x) in bq.iter_mut().enumerate() {
                            *x += b * q[c * m + l];
                        }
                    }
                }
                if restricted {
                    // Row k of B Q1, and its part of Q1^T B Q1.
                    projected += bq.iter().map(|x| x * x).sum::<f64>();
                    for c in 0..n {
                        let qk = q[c * m + k];
                        for (e, x) in bq.iter().enumerate() {
                            gram[c * n + e] += qk * x;
                        }
                    }
                }
            }
            start = end;
        }
        if restricted {
            slope.add_product((0..n).map(|c| gram[c * n + c]).sum(), 1.0);
            let frobenius: f64 = gram.iter().map(|x| x * x).sum();
            let information = 2.0f64.mul_add(-projected, squares) + frobenius;
            (0.5 * slope.value(), 0.5 * information)
        } else {
            (0.5 * slope.value(), 0.5 * squares)
        }
    }
}

//! The Joker (Price-Whelan et al. 2017, 2020): the posterior of a
//! radial-velocity orbit from sparse data, by rejection sampling over the
//! nonlinear parameters with the linear ones marginalised.

use std::f64::consts::TAU;
use std::num::NonZeroUsize;
use std::thread;

use crate::lm::Householder;
use crate::rng::{Rng, splitmix64};
use crate::{Orbit, OrbitError, RvData};

/// The prior of a [`Joker`] run.
///
/// - Nonlinear: the period log-uniform between two bounds; the eccentricity
///   a beta distribution (Kipping 2013's, `a = 0.867`, `b = 3.03`, by
///   default); the star's argument of periastron and the mean anomaly at
///   the reference time each uniform on `[0, 2 pi)`; and the jitter, added
///   in quadrature to every error, fixed (0 by default) or log-normal.
/// - Linear, each Gaussian and marginalised: the semi-amplitude
///   `K ~ N(0, s_K^2)` with `s_K = s_K0 (P / P_0)^(-1/3) / sqrt(1 - e^2)`
///   (at most a cap), so the companion's mass, not `K`, has a fixed
///   prior (Price-Whelan et al. 2020); each dataset's offset
///   `N(mean, sd^2)`; and, if set, a linear trend `N(0, sd^2)` in time from
///   the reference time.
///
/// # Examples
///
/// ```
/// use rustellar_orbit::JokerPrior;
///
/// // Periods from 2 to 1000 d; K scale 30 at P_0 = 365 d; offsets
/// // N(0, 50^2), in the same velocity units as the data.
/// let prior = JokerPrior::new(2.0, 1000.0, 30.0, 365.0, 50.0)?
///     .with_jitter(0.5)?;
/// assert_eq!(prior.period_range(), (2.0, 1000.0));
/// # Ok::<(), rustellar_orbit::OrbitError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct JokerPrior {
    period: (f64, f64),
    beta: (f64, f64),
    jitter: Jitter,
    k_scale: f64,
    k_period: f64,
    k_max: f64,
    offset: (f64, f64),
    offsets: Vec<(usize, f64, f64)>,
    trend: Option<f64>,
}

/// The jitter's prior.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Jitter {
    Fixed(f64),
    /// `ln s ~ N(mean, sd^2)`.
    LogNormal(f64, f64),
}

impl JokerPrior {
    /// The default prior: periods log-uniform on `[period_min, period_max]`;
    /// `K`'s scale `semi_amplitude_scale` at `reference_period`; and each
    /// offset `N(0, offset_scale^2)`.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Prior`] unless `0 < period_min < period_max` and the
    /// scales are finite and positive.
    pub fn new(
        period_min: f64,
        period_max: f64,
        semi_amplitude_scale: f64,
        reference_period: f64,
        offset_scale: f64,
    ) -> Result<Self, OrbitError> {
        let positive = |v: f64| v.is_finite() && v > 0.0;
        if !(positive(period_min)
            && positive(period_max)
            && period_min < period_max
            && positive(semi_amplitude_scale)
            && positive(reference_period)
            && positive(offset_scale))
        {
            return Err(OrbitError::Prior);
        }
        Ok(Self {
            period: (period_min, period_max),
            beta: (0.867, 3.03),
            jitter: Jitter::Fixed(0.0),
            k_scale: semi_amplitude_scale,
            k_period: reference_period,
            k_max: f64::INFINITY,
            offset: (0.0, offset_scale),
            offsets: Vec::new(),
            trend: None,
        })
    }

    /// The eccentricity's prior `Beta(a, b)`.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Prior`] unless both are finite and positive.
    pub fn with_eccentricity_beta(mut self, a: f64, b: f64) -> Result<Self, OrbitError> {
        if !(a.is_finite() && a > 0.0 && b.is_finite() && b > 0.0) {
            return Err(OrbitError::Prior);
        }
        self.beta = (a, b);
        Ok(self)
    }

    /// A fixed jitter `s`.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Prior`] unless it is finite and not negative.
    pub fn with_jitter(mut self, s: f64) -> Result<Self, OrbitError> {
        if !(s.is_finite() && s >= 0.0) {
            return Err(OrbitError::Prior);
        }
        self.jitter = Jitter::Fixed(s);
        Ok(self)
    }

    /// A log-normal jitter: `ln s ~ N(mean, sd^2)`.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Prior`] unless both are finite and `sd` positive.
    pub fn with_log_normal_jitter(mut self, mean: f64, sd: f64) -> Result<Self, OrbitError> {
        if !(mean.is_finite() && sd.is_finite() && sd > 0.0) {
            return Err(OrbitError::Prior);
        }
        self.jitter = Jitter::LogNormal(mean, sd);
        Ok(self)
    }

    /// Caps `K`'s prior standard deviation at `max`.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Prior`] unless it is positive.
    pub fn with_max_semi_amplitude_scale(mut self, max: f64) -> Result<Self, OrbitError> {
        if max.is_nan() || max <= 0.0 {
            return Err(OrbitError::Prior);
        }
        self.k_max = max;
        Ok(self)
    }

    /// Dataset `dataset`'s offset prior `N(mean, sd^2)` (the others keep
    /// the default).
    ///
    /// # Errors
    ///
    /// [`OrbitError::Prior`] unless `mean` is finite and `sd` finite and
    /// positive.
    pub fn with_offset(mut self, dataset: usize, mean: f64, sd: f64) -> Result<Self, OrbitError> {
        if !(mean.is_finite() && sd.is_finite() && sd > 0.0) {
            return Err(OrbitError::Prior);
        }
        self.offsets.retain(|o| o.0 != dataset);
        self.offsets.push((dataset, mean, sd));
        Ok(self)
    }

    /// A linear trend in time from the reference time, prior `N(0, sd^2)`.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Prior`] unless `sd` is finite and positive.
    pub fn with_trend(mut self, sd: f64) -> Result<Self, OrbitError> {
        if !(sd.is_finite() && sd > 0.0) {
            return Err(OrbitError::Prior);
        }
        self.trend = Some(sd);
        Ok(self)
    }

    /// The period's bounds.
    #[must_use]
    pub const fn period_range(&self) -> (f64, f64) {
        self.period
    }

    /// `K`'s prior standard deviation at period `p` and eccentricity `e`.
    fn k_sd(&self, p: f64, e: f64) -> f64 {
        let s =
            self.k_scale * (p / self.k_period).powf(-1.0 / 3.0) / ((1.0 - e) * (1.0 + e)).sqrt();
        s.min(self.k_max)
    }

    /// Dataset `dataset`'s offset prior (mean, sd).
    fn offset_prior(&self, dataset: usize) -> (f64, f64) {
        self.offsets
            .iter()
            .find(|o| o.0 == dataset)
            .map_or(self.offset, |o| (o.1, o.2))
    }
}

/// One sample of the nonlinear parameters: the period, the eccentricity,
/// the star's argument of periastron `w`, the mean anomaly `M0` at the
/// reference time (`M = 2 pi (t - t_ref) / P - M0`) and the jitter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PriorSample {
    /// The period.
    pub period: f64,
    /// The eccentricity, in `[0, 1)`.
    pub eccentricity: f64,
    /// The star's argument of periastron (radians).
    pub argument_of_periastron: f64,
    /// The mean anomaly at the reference time (radians), subtracted.
    pub mean_anomaly: f64,
    /// The jitter.
    pub jitter: f64,
}

/// One posterior sample: the orbit with its linear parameters drawn from
/// their conditional posterior, the offsets, the trend and the jitter.
#[derive(Debug, Clone, PartialEq)]
pub struct JokerSample {
    orbit: Orbit,
    offsets: Vec<f64>,
    trend: Option<f64>,
    jitter: f64,
    log_likelihood: f64,
}

impl JokerSample {
    /// The orbit (its `K` may be negative: the same as `w + pi`).
    #[must_use]
    pub const fn orbit(&self) -> &Orbit {
        &self.orbit
    }

    /// Each dataset's offset.
    #[must_use]
    pub fn offsets(&self) -> &[f64] {
        &self.offsets
    }

    /// The trend, if in the prior.
    #[must_use]
    pub const fn trend(&self) -> Option<f64> {
        self.trend
    }

    /// The jitter.
    #[must_use]
    pub const fn jitter(&self) -> f64 {
        self.jitter
    }

    /// The marginal log-likelihood of its nonlinear parameters.
    #[must_use]
    pub const fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }
}

/// The samples a rejection-sampling run kept, with its counts.
#[derive(Debug, Clone, PartialEq)]
pub struct JokerSamples {
    samples: Vec<JokerSample>,
    prior_samples: usize,
    accepted: usize,
    max_log_likelihood: f64,
}

impl JokerSamples {
    /// The posterior samples kept (at most the number asked for), in the
    /// prior samples' order.
    #[must_use]
    pub fn samples(&self) -> &[JokerSample] {
        &self.samples
    }

    /// The prior samples drawn.
    #[must_use]
    pub const fn prior_samples(&self) -> usize {
        self.prior_samples
    }

    /// How many were accepted (perhaps more than kept).
    #[must_use]
    pub const fn accepted(&self) -> usize {
        self.accepted
    }

    /// The largest marginal log-likelihood over the prior samples.
    #[must_use]
    pub const fn max_log_likelihood(&self) -> f64 {
        self.max_log_likelihood
    }
}

/// The Joker: radial-velocity orbit posteriors for sparse data
/// (Price-Whelan et al. 2017, 2020).
///
/// Prior samples of the nonlinear parameters are drawn; each one's
/// likelihood with the linear parameters (`K`, the offsets, the trend)
/// integrated out under their Gaussian prior is computed; each is kept with
/// probability its likelihood over the largest; and each kept one's linear
/// parameters are drawn from their Gaussian conditional posterior. The
/// result is a fair sample of the posterior however multimodal, if enough
/// prior samples were drawn.
///
/// The marginal likelihood is computed in `O(n L^2)` for `n` velocities and
/// `L` linear parameters, from the QR of the whitened, prior-scaled design
/// matrix stacked on the identity: `y^T (C + M Lambda M^T)^-1 y` is then a
/// residual sum of squares, with nothing cancelling, and the log
/// determinant the sum of the logs of `R`'s diagonal (with the matrix
/// determinant lemma).
///
/// # Examples
///
/// ```
/// use std::num::NonZeroUsize;
///
/// use rustellar_orbit::{Joker, JokerPrior, Orbit, RvData};
///
/// let truth = Orbit::new(31.0, 5.0, 0.2, 1.0, 3.0)?;
/// let time: Vec<f64> = (0..8).map(|i| 17.3 * f64::from(i * i % 7) + 2.0 * f64::from(i)).collect();
/// let velocity = time.iter().map(|&t| truth.velocity(t) + 1.0).collect();
/// let data = RvData::new(time, velocity, vec![0.1; 8])?;
/// let prior = JokerPrior::new(2.0, 1000.0, 30.0, 365.0, 50.0)?;
/// let joker = Joker::new(vec![data], prior)?;
/// let run = joker.rejection_sample(1 << 16, 256, 7, NonZeroUsize::new(2).unwrap());
/// assert!(run.accepted() >= 1);
/// # Ok::<(), rustellar_orbit::OrbitError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Joker {
    pub(crate) data: Vec<RvData>,
    prior: JokerPrior,
    reference_time: f64,
    /// Every velocity's time, value, error and dataset, in turn.
    time: Vec<f64>,
    velocity: Vec<f64>,
    error: Vec<f64>,
    dataset: Vec<usize>,
}

/// Prior samples per thread task.
const CHUNK: usize = 1024;

impl Joker {
    /// The Joker on `data` under `prior`, with the reference time the
    /// earliest velocity's.
    ///
    /// # Errors
    ///
    /// [`OrbitError::NoData`] if `data` is empty, and [`OrbitError::Index`]
    /// for an offset prior of a dataset that is not there.
    pub fn new(data: Vec<RvData>, prior: JokerPrior) -> Result<Self, OrbitError> {
        if data.is_empty() {
            return Err(OrbitError::NoData);
        }
        if prior.offsets.iter().any(|o| o.0 >= data.len()) {
            return Err(OrbitError::Index);
        }
        let (mut time, mut velocity, mut error, mut dataset) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (j, d) in data.iter().enumerate() {
            time.extend_from_slice(d.time());
            velocity.extend_from_slice(d.velocity());
            error.extend_from_slice(d.error());
            dataset.extend(std::iter::repeat_n(j, d.len()));
        }
        let reference_time = time.iter().copied().fold(f64::INFINITY, f64::min);
        Ok(Self {
            data,
            prior,
            reference_time,
            time,
            velocity,
            error,
            dataset,
        })
    }

    /// Measures `M0` and the trend from `t` instead.
    ///
    /// # Errors
    ///
    /// [`OrbitError::NotFinite`] unless it is finite.
    pub fn with_reference_time(mut self, t: f64) -> Result<Self, OrbitError> {
        if !t.is_finite() {
            return Err(OrbitError::NotFinite);
        }
        self.reference_time = t;
        Ok(self)
    }

    /// The reference time.
    #[must_use]
    pub const fn reference_time(&self) -> f64 {
        self.reference_time
    }

    /// `n` samples from the prior, from `seed` (the same on every platform).
    #[must_use]
    pub fn prior_samples(&self, n: usize, seed: u64) -> Vec<PriorSample> {
        let mut rng = Rng::new(seed);
        let (lo, hi) = self.prior.period;
        let span = (hi / lo).ln();
        (0..n)
            .map(|_| {
                let period = lo * (span * rng.unit()).exp();
                let eccentricity = rng.beta(self.prior.beta.0, self.prior.beta.1);
                let argument_of_periastron = TAU * rng.unit();
                let mean_anomaly = TAU * rng.unit();
                let jitter = match self.prior.jitter {
                    Jitter::Fixed(s) => s,
                    Jitter::LogNormal(m, s) => s.mul_add(rng.normal(), m).exp(),
                };
                PriorSample {
                    period,
                    eccentricity,
                    argument_of_periastron,
                    mean_anomaly,
                    jitter,
                }
            })
            .collect()
    }

    /// The number of linear parameters.
    fn linear(&self) -> usize {
        1 + self.data.len() + usize::from(self.prior.trend.is_some())
    }

    /// The QR of the whitened, prior-scaled design matrix stacked on the
    /// identity, with `Q^T` of the whitened residual from the prior mean,
    /// and the log of the errors' determinant; `None` for a sample outside
    /// the prior's support.
    fn factor(&self, s: &PriorSample) -> Option<(Householder, Vec<f64>, f64, Vec<f64>)> {
        let n = self.time.len();
        let l = self.linear();
        let m = n + l;
        let tp = (s.period / TAU).mul_add(s.mean_anomaly, self.reference_time);
        let shape =
            Orbit::from_periastron(s.period, 1.0, s.eccentricity, s.argument_of_periastron, tp)
                .ok()?;
        if !(s.jitter.is_finite() && s.jitter >= 0.0) {
            return None;
        }
        let mut sd = Vec::with_capacity(l);
        let mut mean = Vec::with_capacity(l);
        sd.push(self.prior.k_sd(s.period, s.eccentricity));
        mean.push(0.0);
        for j in 0..self.data.len() {
            let (mu, sigma) = self.prior.offset_prior(j);
            sd.push(sigma);
            mean.push(mu);
        }
        if let Some(sigma) = self.prior.trend {
            sd.push(sigma);
            mean.push(0.0);
        }
        let mut a = vec![0.0; m * l];
        let mut rhs = vec![0.0; m];
        let s2 = s.jitter * s.jitter;
        let mut log_det_c = 0.0;
        for i in 0..n {
            let t = self.time[i];
            let var = self.error[i].mul_add(self.error[i], s2);
            log_det_c += (TAU * var).ln();
            let w = 1.0 / var.sqrt();
            let d = self.dataset[i];
            a[i] = w * shape.velocity(t) * sd[0];
            a[(1 + d) * m + i] = w * sd[1 + d];
            if self.prior.trend.is_some() {
                a[(l - 1) * m + i] = w * (t - self.reference_time) * sd[l - 1];
            }
            // The prior means of K and the trend are 0: only the offset's.
            rhs[i] = w * (self.velocity[i] - mean[1 + d]);
        }
        for k in 0..l {
            a[k * m + n + k] = 1.0;
        }
        let q = Householder::new(a, m, l);
        q.apply_transpose(&mut rhs);
        Some((q, rhs, log_det_c, sd))
    }

    /// The marginal log-likelihood of one prior sample (`-inf` outside the
    /// prior's support).
    #[must_use]
    pub fn marginal_log_likelihood(&self, sample: &PriorSample) -> f64 {
        let Some((q, z, log_det_c, _)) = self.factor(sample) else {
            return f64::NEG_INFINITY;
        };
        let l = self.linear();
        let chi: f64 = z[l..].iter().map(|v| v * v).sum();
        let log_det_g: f64 = (0..l).map(|k| q.diagonal(k).abs().ln()).sum::<f64>() * 2.0;
        -0.5 * (chi + log_det_g + log_det_c)
    }

    /// The marginal log-likelihood of each prior sample, over `threads`
    /// threads (the same on any number).
    #[must_use]
    pub fn marginal_log_likelihoods(
        &self,
        samples: &[PriorSample],
        threads: NonZeroUsize,
    ) -> Vec<f64> {
        let mut out = vec![0.0; samples.len()];
        let threads = threads.get().min(samples.len().div_ceil(CHUNK)).max(1);
        if threads == 1 {
            for (o, s) in out.iter_mut().zip(samples) {
                *o = self.marginal_log_likelihood(s);
            }
            return out;
        }
        let per = samples.len().div_ceil(threads);
        thread::scope(|scope| {
            for (o, s) in out.chunks_mut(per).zip(samples.chunks(per)) {
                scope.spawn(move || {
                    for (o, s) in o.iter_mut().zip(s) {
                        *o = self.marginal_log_likelihood(s);
                    }
                });
            }
        });
        out
    }

    /// The posterior sample for prior sample `s`, its linear parameters
    /// drawn with `rng`: `a = mu + sd (u_hat + R^-1 z)`, `z` standard
    /// normal.
    pub(crate) fn posterior(
        &self,
        s: &PriorSample,
        log_likelihood: f64,
        rng: &mut Rng,
    ) -> Option<JokerSample> {
        let (q, z, _, sd) = self.factor(s)?;
        let l = self.linear();
        let mut target: Vec<f64> = z[..l].to_vec();
        for t in &mut target {
            *t += rng.normal();
        }
        let u = q.solve(&target)?;
        let mut linear = Vec::with_capacity(l);
        for k in 0..l {
            let mean = if k >= 1 && k <= self.data.len() {
                self.prior.offset_prior(k - 1).0
            } else {
                0.0
            };
            linear.push(sd[k].mul_add(u[k], mean));
        }
        let tp = (s.period / TAU).mul_add(s.mean_anomaly, self.reference_time);
        let orbit = Orbit::from_periastron(
            s.period,
            linear[0],
            s.eccentricity,
            s.argument_of_periastron,
            tp,
        )
        .ok()?;
        Some(JokerSample {
            orbit,
            offsets: linear[1..=self.data.len()].to_vec(),
            trend: self.prior.trend.map(|_| linear[l - 1]),
            jitter: s.jitter,
            log_likelihood,
        })
    }

    /// Rejection sampling: `prior_samples` drawn from the prior from
    /// `seed`, each kept with probability its marginal likelihood over the
    /// largest, at most `max_samples` returned, each with its linear
    /// parameters drawn from their conditional posterior. The same for a
    /// seed on any number of threads.
    #[must_use]
    pub fn rejection_sample(
        &self,
        prior_samples: usize,
        max_samples: usize,
        seed: u64,
        threads: NonZeroUsize,
    ) -> JokerSamples {
        let samples = self.prior_samples(prior_samples, seed);
        let ll = self.marginal_log_likelihoods(&samples, threads);
        self.reject(&samples, &ll, max_samples, seed)
    }

    /// Rejection sampling over given prior samples and their marginal
    /// log-likelihoods (as [`rejection_sample`](Self::rejection_sample)
    /// draws and computes them).
    #[must_use]
    pub fn reject(
        &self,
        samples: &[PriorSample],
        log_likelihoods: &[f64],
        max_samples: usize,
        seed: u64,
    ) -> JokerSamples {
        let max = log_likelihoods
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        // The uniform draws from their own stream.
        let mut state = seed ^ 0x6a6f_6b65_7200_0001;
        let mut uniform = Rng::new(splitmix64(&mut state));
        let mut accepted = 0;
        let mut kept = Vec::new();
        for (i, (s, &ll)) in samples.iter().zip(log_likelihoods).enumerate() {
            let u = uniform.open_unit();
            if u.ln() < ll - max {
                accepted += 1;
                if kept.len() < max_samples {
                    // Each kept sample's linear draws from a stream of its
                    // own index.
                    let mut index = seed ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let mut rng = Rng::new(splitmix64(&mut index));
                    if let Some(p) = self.posterior(s, ll, &mut rng) {
                        kept.push(p);
                    }
                }
            }
        }
        JokerSamples {
            samples: kept,
            prior_samples: samples.len(),
            accepted,
            max_log_likelihood: max,
        }
    }
}

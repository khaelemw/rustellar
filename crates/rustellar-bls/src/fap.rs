//! The false-alarm probability of a search's highest power, by permutation:
//! the fluxes and their errors are shuffled over the times, which keeps the
//! sampling and the noise's distribution and breaks any periodic signal, and
//! each shuffle is searched again (Jenkins, Caldwell & Borucki 2002). The
//! highest powers of the shuffles give the probability directly, and, through
//! a generalised extreme-value distribution fitted to them (Süveges 2014),
//! probabilities far below one over the number of shuffles.

use std::num::NonZeroUsize;
use std::thread;

use rustellar_core::{Device, Periods};

use crate::{Bls, BlsError, Durations, SearchOptions, box_fit::Weighted, parallel::map};

/// How to estimate a false-alarm probability.
///
/// Start from [`FalseAlarmOptions::default`] and change what you need with
/// the `with_` methods; new settings may be added in minor releases.
///
/// # Examples
///
/// ```
/// use rustellar_bls::FalseAlarmOptions;
/// use std::num::NonZeroUsize;
///
/// let options = FalseAlarmOptions::default()
///     .with_trials(NonZeroUsize::new(100).unwrap())
///     .with_seed(7);
/// assert_eq!(options.trials.get(), 100);
/// assert_eq!(options.seed, 7);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct FalseAlarmOptions {
    /// How many shuffles to search. Default 500.
    pub trials: NonZeroUsize,
    /// The seed of the shuffles: the same seed gives the same shuffles, and
    /// the same result on any number of threads. Default 0.
    pub seed: u64,
    /// How many threads the shuffles are searched on, one search a thread.
    /// Default all available cores.
    pub threads: NonZeroUsize,
}

impl Default for FalseAlarmOptions {
    fn default() -> Self {
        Self {
            trials: NonZeroUsize::new(500).expect("not zero"),
            seed: 0,
            threads: thread::available_parallelism().unwrap_or(NonZeroUsize::MIN),
        }
    }
}

impl FalseAlarmOptions {
    /// With `trials` shuffles.
    #[must_use]
    pub fn with_trials(mut self, trials: NonZeroUsize) -> Self {
        self.trials = trials;
        self
    }

    /// With the shuffles drawn from `seed`.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// On `threads` threads.
    #[must_use]
    pub fn with_threads(mut self, threads: NonZeroUsize) -> Self {
        self.threads = threads;
        self
    }
}

/// A generalised extreme-value distribution, the limit of the distribution
/// of the largest of many values: `P(max <= z) = exp(-t(z))`, with
/// `t(z) = (1 + shape (z - location) / scale)^(-1 / shape)`, or
/// `exp(-(z - location) / scale)` at shape 0 (Gumbel).
///
/// # Examples
///
/// ```
/// use rustellar_bls::Gev;
///
/// let gumbel = Gev::new(0.0, 1.0, 0.0)?;
/// // P(max > 0) = 1 - exp(-1).
/// assert!((gumbel.exceedance(0.0) - (1.0 - (-1.0f64).exp())).abs() < 1e-15);
/// # Ok::<(), rustellar_bls::BlsError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Gev {
    /// Where the distribution sits.
    pub location: f64,
    /// Its width, above zero.
    pub scale: f64,
    /// Its tail: above zero a heavy tail, below zero a bounded one.
    pub shape: f64,
}

impl Gev {
    /// The distribution of `location`, `scale` and `shape`.
    ///
    /// # Errors
    ///
    /// - [`BlsError::NonFinite`] if any is NaN or infinite.
    /// - [`BlsError::NotPositive`] if `scale` is zero or negative.
    pub fn new(location: f64, scale: f64, shape: f64) -> Result<Self, BlsError> {
        for (value, name) in [(location, "location"), (scale, "scale"), (shape, "shape")] {
            if !value.is_finite() {
                return Err(BlsError::NonFinite { name });
            }
        }
        if scale <= 0.0 {
            return Err(BlsError::NotPositive { name: "scale" });
        }
        Ok(Self {
            location,
            scale,
            shape,
        })
    }

    /// `P(max > z)`, accurate far into the tail (from `-expm1(-t)`).
    #[must_use]
    pub fn exceedance(&self, z: f64) -> f64 {
        match self.t(z) {
            Some(t) => -(-t).exp_m1(),
            // Beyond the end of a bounded tail, or below the start of a heavy one.
            None => {
                if self.shape < 0.0 {
                    0.0
                } else {
                    1.0
                }
            }
        }
    }

    /// `t(z)`, or `None` outside the support.
    fn t(&self, z: f64) -> Option<f64> {
        let x = (z - self.location) / self.scale;
        if self.shape.abs() < GUMBEL {
            return Some((-x).exp());
        }
        let base = 1.0 + self.shape * x;
        (base > 0.0).then(|| (-base.ln() / self.shape).exp())
    }

    /// The negative log-likelihood of `values`, infinite outside the
    /// support.
    #[must_use]
    pub fn negative_log_likelihood(&self, values: &[f64]) -> f64 {
        let n = values.len() as f64;
        let mut total = n * self.scale.ln();
        for &v in values {
            let x = (v - self.location) / self.scale;
            if self.shape.abs() < GUMBEL {
                total += x + (-x).exp();
            } else {
                let base = 1.0 + self.shape * x;
                if base <= 0.0 {
                    return f64::INFINITY;
                }
                let log = base.ln();
                total += (1.0 + 1.0 / self.shape) * log + (-log / self.shape).exp();
            }
        }
        total
    }

    /// The distribution of largest likelihood for `values` (at least 3, not
    /// all equal), by the Nelder-Mead simplex over location, the scale's
    /// logarithm and shape, started from the Gumbel fit by moments at
    /// several shapes.
    ///
    /// # Errors
    ///
    /// [`BlsError::NotPositive`] (`name` `"spread"`) if there are fewer than
    /// 3 values or they do not vary, and [`BlsError::NonFinite`] if any is
    /// NaN or infinite.
    pub fn fit(values: &[f64]) -> Result<Self, BlsError> {
        if values.iter().any(|v| !v.is_finite()) {
            return Err(BlsError::NonFinite { name: "values" });
        }
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
        if values.len() < 3 || var <= 0.0 {
            return Err(BlsError::NotPositive { name: "spread" });
        }
        // Gumbel by moments: sd = pi scale / sqrt(6), mean = location +
        // Euler's gamma scale.
        let scale = var.sqrt() * 6f64.sqrt() / std::f64::consts::PI;
        let location = mean - 0.577_215_664_901_532_9 * scale;
        let nll = |p: &[f64; 3]| {
            Self {
                location: p[0],
                scale: p[1].exp(),
                shape: p[2],
            }
            .negative_log_likelihood(values)
        };
        let mut best: Option<([f64; 3], f64)> = None;
        for shape in [0.0, 0.2, -0.2] {
            let start = [location, scale.ln(), shape];
            let steps = [0.1 * scale, 0.1, 0.05];
            let first = nelder_mead(&nll, start, steps);
            // Polish from where it stopped.
            let p = first.0;
            let polished = nelder_mead(&nll, p, [0.01 * p[1].exp(), 0.01, 0.01]);
            let (p, f) = if polished.1 < first.1 {
                polished
            } else {
                first
            };
            if best.is_none_or(|b| f < b.1) {
                best = Some((p, f));
            }
        }
        let (p, _) = best.expect("three starts");
        Self::new(p[0], p[1].exp(), p[2])
    }
}

/// Below this shape the distribution is taken as Gumbel's: the general
/// formula loses digits to `1 / shape`.
const GUMBEL: f64 = 1e-9;

/// The Nelder-Mead simplex (standard coefficients) from `start` with
/// initial steps `steps`, until the simplex's values agree to 1e-13 of
/// themselves or 20,000 evaluations.
fn nelder_mead(f: &impl Fn(&[f64; 3]) -> f64, start: [f64; 3], steps: [f64; 3]) -> ([f64; 3], f64) {
    let mut simplex: Vec<([f64; 3], f64)> = (0..4)
        .map(|k| {
            let mut p = start;
            if k > 0 {
                p[k - 1] += steps[k - 1];
            }
            (p, f(&p))
        })
        .collect();
    let mut evaluations = 4;
    let combine = |a: &[f64; 3], b: &[f64; 3], t: f64| -> [f64; 3] {
        [
            a[0] + t * (b[0] - a[0]),
            a[1] + t * (b[1] - a[1]),
            a[2] + t * (b[2] - a[2]),
        ]
    };
    while evaluations < 20_000 {
        simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
        let (lo, hi) = (simplex[0].1, simplex[3].1);
        if hi.is_finite() && (hi - lo).abs() <= 1e-13 * lo.abs().max(1e-300) {
            break;
        }
        let mut centroid = [0.0; 3];
        for (p, _) in &simplex[..3] {
            for d in 0..3 {
                centroid[d] += p[d] / 3.0;
            }
        }
        let worst = simplex[3].0;
        let reflected = combine(&centroid, &worst, -1.0);
        let fr = f(&reflected);
        evaluations += 1;
        if fr < simplex[0].1 {
            let expanded = combine(&centroid, &worst, -2.0);
            let fe = f(&expanded);
            evaluations += 1;
            simplex[3] = if fe < fr {
                (expanded, fe)
            } else {
                (reflected, fr)
            };
        } else if fr < simplex[2].1 {
            simplex[3] = (reflected, fr);
        } else {
            let contracted = if fr < simplex[3].1 {
                combine(&centroid, &reflected, 0.5)
            } else {
                combine(&centroid, &worst, 0.5)
            };
            let fc = f(&contracted);
            evaluations += 1;
            if fc < simplex[3].1.min(fr) {
                simplex[3] = (contracted, fc);
            } else {
                let best = simplex[0].0;
                for item in &mut simplex[1..] {
                    item.0 = combine(&best, &item.0, 0.5);
                    item.1 = f(&item.0);
                    evaluations += 1;
                }
            }
        }
    }
    simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
    simplex[0]
}

/// The false-alarm probability of a power: how often a search of shuffled
/// data reaches it.
///
/// # Examples
///
/// See [`Bls::false_alarm`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FalseAlarm {
    /// The power tested.
    pub power: f64,
    /// The highest power of each shuffle's search, in the order drawn.
    pub maxima: Vec<f64>,
    /// How many of them reach `power`.
    pub exceed: usize,
    /// The permutation estimate, `(exceed + 1) / (trials + 1)`: never
    /// below `1 / (trials + 1)`, and on noise no more often below a level
    /// than that level allows.
    pub probability: f64,
    /// The extreme-value distribution fitted to `maxima`, if it could be:
    /// `None` if fewer than 3 maxima, or if more than a tenth of them repeat
    /// another. Repeats mean the search reaches the same box in many
    /// shuffles (with few points and many periods, often the best box any
    /// order of the fluxes allows), so the power says little about the
    /// signal, and `probability` is the estimate to use.
    pub gev: Option<Gev>,
}

impl FalseAlarm {
    /// The probability from the fitted extreme-value distribution, for
    /// probabilities far below `1 / trials`; `None` if no fit.
    #[must_use]
    pub fn gev_probability(&self) -> Option<f64> {
        self.gev.map(|g| g.exceedance(self.power))
    }
}

impl Bls {
    /// The false-alarm probability of `power`, the highest of a search's
    /// [`power`](crate::BlsResult::power) with these `periods`, `durations`
    /// and `options`: the fluxes and their errors are shuffled over the
    /// times, each shuffle searched the same way (on the CPU, one thread a
    /// search, peaks not refined), and the shuffles whose highest power
    /// reaches `power` counted. A generalised extreme-value distribution
    /// fitted to the shuffles' highest powers gives probabilities below
    /// `1 / trials` (Süveges 2014), when the shuffles' highest powers do not
    /// repeat (see [`FalseAlarm::gev`]).
    ///
    /// A shuffle keeps the times, so the gaps and their aliases, and the
    /// values of the noise; it assumes the noise is the same at every time
    /// and independent from point to point (correlated noise would make
    /// the probability too low).
    ///
    /// # Errors
    ///
    /// As [`Bls::search`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rustellar_bls::{Bls, Durations, FalseAlarmOptions, LightCurve, Periods, SearchOptions};
    /// use std::num::NonZeroUsize;
    ///
    /// // Noise only: the highest power is no surprise.
    /// let time: Vec<f64> = (0..80).map(|i| 25.0 * f64::from(i) + 0.3 * f64::from(i % 7)).collect();
    /// let flux = (0..80).map(|i| 1.0 + 1e-3 * ((i * 37 % 11) as f64 - 5.0) / 5.0).collect();
    /// let lc = LightCurve::from_days(time, flux, vec![1e-3; 80])?;
    /// let bls = Bls::new(&lc)?;
    /// let periods = Periods::from_days(&(0..200).map(|k| 1.0 + 0.01 * f64::from(k)).collect::<Vec<_>>())?;
    /// let durations = Durations::from_days(&[0.1])?;
    /// let options = SearchOptions::default().with_refine_peaks(0);
    /// let power = bls.search(&periods, &durations, &options)?.power().iter().copied().fold(0.0, f64::max);
    /// let fap = bls.false_alarm(
    ///     &periods,
    ///     &durations,
    ///     &options,
    ///     power,
    ///     &FalseAlarmOptions::default().with_trials(NonZeroUsize::new(50).unwrap()),
    /// )?;
    /// assert!(fap.probability > 0.01);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn false_alarm(
        &self,
        periods: &Periods,
        durations: &Durations,
        options: &SearchOptions,
        power: f64,
        fap: &FalseAlarmOptions,
    ) -> Result<FalseAlarm, BlsError> {
        let one = options
            .with_refine_peaks(0)
            .with_threads(NonZeroUsize::MIN)
            .with_device(Device::Cpu);
        let trials: Vec<u64> = (0..fap.trials.get() as u64).collect();
        let maxima = map(&trials, fap.threads.get(), &|&trial: &u64| {
            let shuffled = self.shuffled(fap.seed, trial);
            shuffled
                .search(periods, durations, &one)
                .map(|r| r.power().iter().copied().fold(0.0, f64::max))
        })
        .into_iter()
        .collect::<Result<Vec<f64>, BlsError>>()?;
        let exceed = maxima.iter().filter(|&&m| m >= power).count();
        let probability = (exceed + 1) as f64 / (maxima.len() + 1) as f64;
        let gev = if continuous(&maxima) {
            Gev::fit(&maxima).ok()
        } else {
            None
        };
        Ok(FalseAlarm {
            power,
            maxima,
            exceed,
            probability,
            gev,
        })
    }

    /// This light curve with its weighted fluxes shuffled over its times by
    /// trial `trial` of `seed` (Fisher-Yates from splitmix64). The weighted
    /// mean is the same, so each point keeps its centred flux and weight.
    fn shuffled(&self, seed: u64, trial: u64) -> Self {
        let w = &self.weighted;
        let n = w.weights.len();
        let mut order: Vec<usize> = (0..n).collect();
        let mut state = seed ^ trial.wrapping_mul(0xD1B5_4A32_D192_ED03);
        for i in (1..n).rev() {
            let j = (splitmix(&mut state) % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
        let weighted = Weighted {
            mean: w.mean,
            weights: order.iter().map(|&k| w.weights[k]).collect(),
            centred: order.iter().map(|&k| w.centred[k]).collect(),
            elapsed: w.elapsed.clone(),
            cells: w.cells.clone(),
        };
        self.with_weighted(weighted)
    }
}

/// Whether `maxima` look continuous: at least 90% of them distinct (to
/// 1e-12 of their size). With few points and many periods a search can
/// reach the same box, often the best possible one, in most shuffles; the
/// highest powers then pile up on one value, which no extreme-value
/// distribution describes.
fn continuous(maxima: &[f64]) -> bool {
    let mut sorted = maxima.to_vec();
    sorted.sort_by(f64::total_cmp);
    let repeats = sorted
        .windows(2)
        .filter(|w| w[1] - w[0] <= 1e-12 * w[1].abs())
        .count();
    10 * repeats <= maxima.len()
}

/// The next value of the splitmix64 sequence from `state`.
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

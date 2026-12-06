//! Radial velocities: Keplerian orbits fitted to one or more datasets.

use std::f64::consts::{PI, TAU};

use crate::lm::{self, Householder, Model};
use crate::{Orbit, OrbitError};

/// One dataset of radial velocities: times, velocities and their standard
/// errors, from one instrument (each dataset has its own offset, and its
/// own jitter if fitted).
///
/// # Examples
///
/// ```
/// use rustellar_orbit::{OrbitError, RvData};
///
/// let data = RvData::new(vec![0.0, 1.0], vec![3.0, -2.0], vec![1.0, 1.0])?;
/// assert_eq!(data.len(), 2);
/// assert_eq!(
///     RvData::new(vec![0.0], vec![1.0], vec![0.0]).unwrap_err(),
///     OrbitError::Errors
/// );
/// # Ok::<(), OrbitError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct RvData {
    time: Vec<f64>,
    velocity: Vec<f64>,
    error: Vec<f64>,
}

impl RvData {
    /// The dataset with times `time`, velocities `velocity` and their
    /// standard errors `error`.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Lengths`] unless the three are as long as each other,
    /// [`OrbitError::NoData`] if they are empty,
    /// [`OrbitError::NotFinite`] for a time or velocity not finite, and
    /// [`OrbitError::Errors`] for an error not finite and positive.
    pub fn new(time: Vec<f64>, velocity: Vec<f64>, error: Vec<f64>) -> Result<Self, OrbitError> {
        if time.len() != velocity.len() || time.len() != error.len() {
            return Err(OrbitError::Lengths);
        }
        if time.is_empty() {
            return Err(OrbitError::NoData);
        }
        if !time.iter().chain(&velocity).all(|v| v.is_finite()) {
            return Err(OrbitError::NotFinite);
        }
        if !error.iter().all(|&v| v.is_finite() && v > 0.0) {
            return Err(OrbitError::Errors);
        }
        Ok(Self {
            time,
            velocity,
            error,
        })
    }

    /// The times.
    #[must_use]
    pub fn time(&self) -> &[f64] {
        &self.time
    }

    /// The velocities.
    #[must_use]
    pub fn velocity(&self) -> &[f64] {
        &self.velocity
    }

    /// The velocities' standard errors.
    #[must_use]
    pub fn error(&self) -> &[f64] {
        &self.error
    }

    /// The number of velocities.
    #[must_use]
    pub fn len(&self) -> usize {
        self.time.len()
    }

    /// Whether there are none (never, once made).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.time.is_empty()
    }
}

/// A parameter of a radial-velocity fit: of the orbit (from 0, in the
/// order given), of the dataset (likewise), or the trend.
///
/// The orbits are fitted in `P`, `K`, `e cos w`, `e sin w` and the time of
/// conjunction: all smooth in the velocities at every eccentricity,
/// including 0, where `w` is undefined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RvParameter {
    /// The orbit's period.
    Period(usize),
    /// The orbit's semi-amplitude `K`.
    SemiAmplitude(usize),
    /// The orbit's `e cos w`.
    ECosOmega(usize),
    /// The orbit's `e sin w`.
    ESinOmega(usize),
    /// The orbit's time of conjunction.
    TimeOfConjunction(usize),
    /// The dataset's velocity offset.
    Offset(usize),
    /// The velocity's linear trend in time (velocity per unit time).
    Trend,
    /// The dataset's jitter: a standard deviation added in quadrature to
    /// each of its errors.
    Jitter(usize),
}

/// Why a fit stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Termination {
    /// The Gauss-Newton step fell below `1e-10` standard errors (in the
    /// norm of the residuals, if larger), or no step could lower the
    /// squared sum: the rounding floor.
    Converged,
    /// The iterations ran out first.
    MaxIterations,
}

/// A least-squares fit of Keplerian orbits to radial velocities from one
/// or more datasets, each with its own offset and, optionally, jitter; and
/// optionally a linear trend.
///
/// - The model: the sum of each [`Orbit`]'s velocity, the dataset's
///   offset, and the trend times `t - t_ref`.
/// - The fit: Levenberg-Marquardt with analytic derivatives, from the
///   orbits given (from a periodogram, say). It finds the nearest minimum:
///   a fit by least squares cannot search periods.
/// - Jitter, if fitted, by maximum likelihood: the velocities' errors
///   become `sqrt(error^2 + s^2)`, with `s` per dataset maximising the
///   Gaussian likelihood, by turns with the rest (the two are orthogonal
///   in the Fisher information, so the turns converge quickly).
/// - A semi-amplitude that ends negative is folded (`K -> -K`,
///   `w -> w + pi`): the same velocities. Each time of conjunction ends
///   within half a period of its guess's.
///
/// # Examples
///
/// ```
/// use rustellar_orbit::{Orbit, RvData, RvFit, RvParameter};
///
/// let truth = Orbit::new(7.3, 40.0, 0.2, 0.8, 1.5)?;
/// let time: Vec<f64> = (0..40).map(|i| 0.37 * f64::from(i) * f64::from(i) % 60.0).collect();
/// let velocity: Vec<f64> = time.iter().map(|&t| truth.velocity(t) + 5.0).collect();
/// let data = RvData::new(time, velocity, vec![1.0; 40])?;
///
/// let guess = Orbit::new(7.31, 30.0, 0.1, 0.0, 1.4)?;
/// let fit = RvFit::new(vec![data], vec![guess])?.run()?;
/// let orbit = fit.orbits()[0];
/// assert!((orbit.period() - 7.3).abs() < 1e-9);
/// assert!((orbit.eccentricity() - 0.2).abs() < 1e-9);
/// assert!((fit.offsets()[0] - 5.0).abs() < 1e-9);
/// assert!(fit.standard_error(RvParameter::SemiAmplitude(0)).unwrap() > 0.0);
/// # Ok::<(), rustellar_orbit::OrbitError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct RvFit {
    data: Vec<RvData>,
    orbits: Vec<Orbit>,
    offsets: Option<Vec<f64>>,
    trend: Option<f64>,
    jitter: bool,
    held: Vec<RvParameter>,
    max_iterations: usize,
}

/// Parameters per orbit in the fitted vector.
const PER_ORBIT: usize = 5;

impl RvFit {
    /// A fit of `orbits`, as starting guesses, to `data`.
    ///
    /// # Errors
    ///
    /// [`OrbitError::NoData`] if `data` is empty.
    pub fn new(data: Vec<RvData>, orbits: Vec<Orbit>) -> Result<Self, OrbitError> {
        if data.is_empty() {
            return Err(OrbitError::NoData);
        }
        Ok(Self {
            data,
            orbits,
            offsets: None,
            trend: None,
            jitter: false,
            held: Vec::new(),
            max_iterations: 200,
        })
    }

    /// Fits each dataset's jitter too.
    #[must_use]
    pub const fn with_jitter(mut self) -> Self {
        self.jitter = true;
        self
    }

    /// Fits a linear trend in time too, about `reference_time`.
    #[must_use]
    pub const fn with_trend(mut self, reference_time: f64) -> Self {
        self.trend = Some(reference_time);
        self
    }

    /// Starts each dataset's offset at `offsets` (one each); otherwise
    /// each starts at its weighted mean less the orbits' velocities.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Lengths`] unless there is one per dataset, and
    /// [`OrbitError::NotFinite`] for one not finite.
    pub fn with_offsets(mut self, offsets: Vec<f64>) -> Result<Self, OrbitError> {
        if offsets.len() != self.data.len() {
            return Err(OrbitError::Lengths);
        }
        if !offsets.iter().all(|v| v.is_finite()) {
            return Err(OrbitError::NotFinite);
        }
        self.offsets = Some(offsets);
        Ok(self)
    }

    /// Holds `parameter` at its starting value.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Index`] for an orbit or dataset that is not there, the
    /// trend when none is fitted, or a jitter (not fitted: leave
    /// [`with_jitter`](Self::with_jitter) off).
    pub fn hold(mut self, parameter: RvParameter) -> Result<Self, OrbitError> {
        if matches!(parameter, RvParameter::Jitter(_)) || self.index(parameter).is_none() {
            return Err(OrbitError::Index);
        }
        if !self.held.contains(&parameter) {
            self.held.push(parameter);
        }
        Ok(self)
    }

    /// Holds orbit `orbit` circular: its eccentricity at 0.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Index`] for an orbit that is not there.
    pub fn circular(mut self, orbit: usize) -> Result<Self, OrbitError> {
        let o = *self.orbits.get(orbit).ok_or(OrbitError::Index)?;
        self.orbits[orbit] = Orbit::new(
            o.period(),
            o.semi_amplitude(),
            0.0,
            0.0,
            o.time_of_conjunction(),
        )?;
        self.hold(RvParameter::ECosOmega(orbit))?
            .hold(RvParameter::ESinOmega(orbit))
    }

    /// At most `iterations` Jacobians per fit (200 by default).
    #[must_use]
    pub const fn with_max_iterations(mut self, iterations: usize) -> Self {
        self.max_iterations = iterations;
        self
    }

    /// Where `parameter` is in the full vector of fitted values.
    fn index(&self, parameter: RvParameter) -> Option<usize> {
        let orbits = self.orbits.len();
        let base = PER_ORBIT * orbits;
        match parameter {
            RvParameter::Period(i) if i < orbits => Some(PER_ORBIT * i),
            RvParameter::SemiAmplitude(i) if i < orbits => Some(PER_ORBIT * i + 1),
            RvParameter::ECosOmega(i) if i < orbits => Some(PER_ORBIT * i + 2),
            RvParameter::ESinOmega(i) if i < orbits => Some(PER_ORBIT * i + 3),
            RvParameter::TimeOfConjunction(i) if i < orbits => Some(PER_ORBIT * i + 4),
            RvParameter::Offset(j) if j < self.data.len() => Some(base + j),
            RvParameter::Trend if self.trend.is_some() => Some(base + self.data.len()),
            _ => None,
        }
    }

    /// Every parameter in the full vector, in order.
    fn parameters(&self) -> Vec<RvParameter> {
        let mut out = Vec::new();
        for i in 0..self.orbits.len() {
            out.extend([
                RvParameter::Period(i),
                RvParameter::SemiAmplitude(i),
                RvParameter::ECosOmega(i),
                RvParameter::ESinOmega(i),
                RvParameter::TimeOfConjunction(i),
            ]);
        }
        out.extend((0..self.data.len()).map(RvParameter::Offset));
        if self.trend.is_some() {
            out.push(RvParameter::Trend);
        }
        out
    }

    /// Runs the fit.
    ///
    /// # Errors
    ///
    /// [`OrbitError::TooFewPoints`] unless there are more velocities than
    /// parameters fitted.
    pub fn run(&self) -> Result<RvResult, OrbitError> {
        let all = self.parameters();
        let mut full = Vec::with_capacity(all.len());
        for o in &self.orbits {
            full.extend([
                o.period(),
                o.semi_amplitude(),
                o.e_cos_omega(),
                o.e_sin_omega(),
                o.time_of_conjunction(),
            ]);
        }
        let offsets = self.offsets.clone().unwrap_or_else(|| {
            self.data
                .iter()
                .map(|d| {
                    let (mut sum, mut weight) = (0.0, 0.0);
                    for i in 0..d.len() {
                        let w = 1.0 / (d.error[i] * d.error[i]);
                        let model: f64 = self.orbits.iter().map(|o| o.velocity(d.time[i])).sum();
                        sum += w * (d.velocity[i] - model);
                        weight += w;
                    }
                    sum / weight
                })
                .collect()
        });
        full.extend(offsets);
        if self.trend.is_some() {
            full.push(0.0);
        }
        let free: Vec<usize> = (0..all.len())
            .filter(|&p| !self.held.contains(&all[p]))
            .collect();
        let points: usize = self.data.iter().map(RvData::len).sum();
        let jitters = if self.jitter { self.data.len() } else { 0 };
        if points <= free.len() + jitters {
            return Err(OrbitError::TooFewPoints);
        }
        let mut jitter = vec![0.0; self.data.len()];
        let smallest = self
            .data
            .iter()
            .flat_map(|d| d.error.iter().copied())
            .fold(f64::INFINITY, f64::min);
        let mut iterations = 0;
        let mut converged;
        let mut rounds = 0;
        // The linear parameters (each K, the offsets, the trend) are
        // solved for at every step of the nonlinear ones: variable
        // projection, whose basin of convergence is far wider.
        let (linear, nonlinear): (Vec<usize>, Vec<usize>) =
            free.iter().partition(|&&p| is_linear(all[p]));
        loop {
            rounds += 1;
            // Every parameter at once from `start`: to the rounding floor.
            let polish = |start: &[f64]| -> Result<(Vec<f64>, lm::Solution), OrbitError> {
                let problem = Problem::new(self, start, &free, &jitter, points);
                let x0: Vec<f64> = free.iter().map(|&p| start[p]).collect();
                let solution =
                    lm::solve(&problem, &x0, self.max_iterations).ok_or(OrbitError::NotFinite)?;
                let mut out = start.to_vec();
                for (&p, &v) in free.iter().zip(&solution.x) {
                    out[p] = v;
                }
                Ok((out, solution))
            };
            // The projected path first: the nonlinear parameters alone, then
            // all. It usually reaches the minimum where the direct path
            // stalls; where it does not converge (running off towards
            // e = 1 with a huge K, a spike through single points), the
            // direct path from the same start runs too, and the better is
            // kept.
            let mut found: Option<(Vec<f64>, lm::Solution)> = None;
            if !nonlinear.is_empty() {
                let projected = Projected::new(self, &full, &nonlinear, &linear, &jitter, points);
                let x0: Vec<f64> = nonlinear.iter().map(|&p| full[p]).collect();
                let solution =
                    lm::solve(&projected, &x0, self.max_iterations).ok_or(OrbitError::NotFinite)?;
                iterations += solution.iterations;
                let mut start = full.clone();
                for (&p, &v) in nonlinear.iter().zip(&solution.x) {
                    start[p] = v;
                }
                if let Some(values) = projected.linear_at(&start) {
                    for (&p, v) in linear.iter().zip(values) {
                        start[p] = v;
                    }
                    let polished = polish(&start)?;
                    iterations += polished.1.iterations;
                    found = Some(polished);
                }
            }
            let (best, best_solution) = match found {
                Some(f) if f.1.converged => f,
                other => {
                    let direct = polish(&full)?;
                    iterations += direct.1.iterations;
                    match other {
                        Some(f) if f.1.chi_squared < direct.1.chi_squared => f,
                        _ => direct,
                    }
                }
            };
            full = best;
            converged = best_solution.converged;
            if !self.jitter || rounds >= 200 {
                break;
            }
            let residuals = self.residuals(&full);
            let mut change = 0.0_f64;
            for (j, d) in self.data.iter().enumerate() {
                let s = ml_jitter(&residuals[j], &d.error);
                change = change.max((s - jitter[j]).abs());
                jitter[j] = s;
            }
            let size = jitter.iter().fold(smallest, |a, &b| a.max(b));
            if change <= 1e-12 * size {
                break;
            }
        }
        // A negative K, folded: w + pi, the same periastron; then polished
        // again from there (the same minimum, approached from its own side).
        let mut folded_any = false;
        for i in 0..self.orbits.len() {
            let b = PER_ORBIT * i;
            if full[b + 1] < 0.0 {
                folded_any = true;
                let o =
                    Orbit::from_vector(full[b], full[b + 1], full[b + 2], full[b + 3], full[b + 4])
                        .ok_or(OrbitError::NotFinite)?;
                let folded = Orbit::from_periastron(
                    o.period(),
                    -o.semi_amplitude(),
                    o.eccentricity(),
                    o.argument_of_periastron() + PI,
                    o.time_of_periastron(),
                )?;
                let shift =
                    ((folded.time_of_conjunction() - o.time_of_conjunction()) / o.period()).round();
                let (h, k) = (-full[b + 2], -full[b + 3]);
                full[b..b + PER_ORBIT].copy_from_slice(&[
                    folded.period(),
                    folded.semi_amplitude(),
                    h,
                    k,
                    (-shift).mul_add(o.period(), folded.time_of_conjunction()),
                ]);
            }
        }
        if folded_any {
            let problem = Problem::new(self, &full, &free, &jitter, points);
            let x0: Vec<f64> = free.iter().map(|&p| full[p]).collect();
            let solution =
                lm::solve(&problem, &x0, self.max_iterations).ok_or(OrbitError::NotFinite)?;
            iterations += solution.iterations;
            converged = solution.converged;
            for (&p, &v) in free.iter().zip(&solution.x) {
                full[p] = v;
            }
        }
        // Each time of conjunction within half a period of the guess's: the
        // epoch the fit was set up with (its error depends on the epoch).
        for (i, o) in self.orbits.iter().enumerate() {
            let b = PER_ORBIT * i;
            let shift = ((full[b + 4] - o.time_of_conjunction()) / full[b]).round();
            full[b + 4] = (-shift).mul_add(full[b], full[b + 4]);
        }
        let problem = Problem::new(self, &full, &free, &jitter, points);
        let x: Vec<f64> = free.iter().map(|&p| full[p]).collect();
        let mut r = vec![0.0; points];
        let mut jac = vec![0.0; points * free.len()];
        if !problem.evaluate(&x, &mut r, Some(&mut jac)) {
            return Err(OrbitError::NotFinite);
        }
        let covariance = lm::covariance(&jac, points, free.len());
        let residuals = self.residuals(&full);
        let mut log_likelihood = 0.0;
        let mut jitter_errors = Vec::with_capacity(self.data.len());
        for (j, d) in self.data.iter().enumerate() {
            let s2 = jitter[j] * jitter[j];
            let mut information = 0.0;
            for (res, err) in residuals[j].iter().zip(&d.error) {
                let v = err.mul_add(*err, s2);
                log_likelihood -= 0.5 * (res * res / v + (TAU * v).ln());
                information += 2.0 * s2 / (v * v);
            }
            jitter_errors.push((jitter[j] > 0.0).then(|| information.sqrt().recip()));
        }
        let orbits = (0..self.orbits.len())
            .map(|i| {
                let b = PER_ORBIT * i;
                Orbit::from_vector(full[b], full[b + 1], full[b + 2], full[b + 3], full[b + 4])
                    .ok_or(OrbitError::NotFinite)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let base = PER_ORBIT * self.orbits.len();
        Ok(RvResult {
            orbits,
            offsets: full[base..base + self.data.len()].to_vec(),
            trend: self
                .trend
                .map(|reference| (full[base + self.data.len()], reference)),
            jitter: self.jitter.then_some(jitter),
            jitter_errors,
            free: free.iter().map(|&p| all[p]).collect(),
            covariance,
            chi_squared: lm::dot(&r, &r),
            log_likelihood,
            points,
            iterations,
            termination: if converged {
                Termination::Converged
            } else {
                Termination::MaxIterations
            },
            residuals,
        })
    }

    /// Each dataset's residuals, observed less model, at `full`.
    fn residuals(&self, full: &[f64]) -> Vec<Vec<f64>> {
        let orbits: Vec<Orbit> = (0..self.orbits.len())
            .filter_map(|i| {
                let b = PER_ORBIT * i;
                Orbit::from_vector(full[b], full[b + 1], full[b + 2], full[b + 3], full[b + 4])
            })
            .collect();
        let base = PER_ORBIT * self.orbits.len();
        self.data
            .iter()
            .enumerate()
            .map(|(j, d)| {
                (0..d.len())
                    .map(|i| {
                        let t = d.time[i];
                        let mut model = full[base + j];
                        if let Some(reference) = self.trend {
                            model = full[base + self.data.len()].mul_add(t - reference, model);
                        }
                        model += orbits.iter().map(|o| o.velocity(t)).sum::<f64>();
                        d.velocity[i] - model
                    })
                    .collect()
            })
            .collect()
    }
}

/// The weighted residuals of a fit, over its free parameters.
pub(crate) struct Problem<'a> {
    fit: &'a RvFit,
    full: &'a [f64],
    free: &'a [usize],
    /// The column of each full parameter, if free.
    column: Vec<Option<usize>>,
    /// `1 / sqrt(error^2 + s^2)` per velocity, datasets in turn.
    weight: Vec<f64>,
    points: usize,
}

impl<'a> Problem<'a> {
    pub(crate) fn new(
        fit: &'a RvFit,
        full: &'a [f64],
        free: &'a [usize],
        jitter: &[f64],
        points: usize,
    ) -> Self {
        let mut column = vec![None; full.len()];
        for (c, &p) in free.iter().enumerate() {
            column[p] = Some(c);
        }
        let weight = weights(fit, jitter);
        Self {
            fit,
            full,
            free,
            column,
            weight,
            points,
        }
    }
}

impl Model for Problem<'_> {
    fn len(&self) -> usize {
        self.points
    }

    fn evaluate(&self, x: &[f64], r: &mut [f64], mut jac: Option<&mut [f64]>) -> bool {
        let mut full = self.full.to_vec();
        for (&p, &v) in self.free.iter().zip(x) {
            full[p] = v;
        }
        let mut orbits = Vec::with_capacity(self.fit.orbits.len());
        for i in 0..self.fit.orbits.len() {
            let b = PER_ORBIT * i;
            match Orbit::from_vector(full[b], full[b + 1], full[b + 2], full[b + 3], full[b + 4]) {
                Some(o) => orbits.push(o),
                None => return false,
            }
        }
        let base = PER_ORBIT * orbits.len();
        let datasets = self.fit.data.len();
        let m = self.points;
        let mut row = 0;
        for (j, d) in self.fit.data.iter().enumerate() {
            for i in 0..d.len() {
                let t = d.time[i];
                let w = self.weight[row];
                let mut model = full[base + j];
                if let Some(reference) = self.fit.trend {
                    model = full[base + datasets].mul_add(t - reference, model);
                }
                let put = |p: usize, value: f64, jac: &mut Option<&mut [f64]>| {
                    if let (Some(c), Some(jac)) = (self.column[p], jac.as_deref_mut()) {
                        jac[c * m + row] = -value * w;
                    }
                };
                if jac.is_some() {
                    for (k, o) in orbits.iter().enumerate() {
                        let q = o.partials(t);
                        model += q.value;
                        let b = PER_ORBIT * k;
                        put(b, q.period, &mut jac);
                        put(b + 1, q.semi_amplitude, &mut jac);
                        put(b + 2, q.e_cos, &mut jac);
                        put(b + 3, q.e_sin, &mut jac);
                        put(b + 4, q.conjunction, &mut jac);
                    }
                    for k in 0..datasets {
                        put(base + k, if k == j { 1.0 } else { 0.0 }, &mut jac);
                    }
                    if let Some(reference) = self.fit.trend {
                        put(base + datasets, t - reference, &mut jac);
                    }
                } else {
                    model += orbits.iter().map(|o| o.velocity(t)).sum::<f64>();
                }
                r[row] = (d.velocity[i] - model) * w;
                row += 1;
            }
        }
        r.iter().all(|v| v.is_finite())
    }
}

/// Whether `p` enters the velocities linearly.
const fn is_linear(p: RvParameter) -> bool {
    matches!(
        p,
        RvParameter::SemiAmplitude(_) | RvParameter::Offset(_) | RvParameter::Trend
    )
}

/// The weighted residuals over the free nonlinear parameters alone, the
/// free linear ones solved for by least squares at each (Golub & Pereyra
/// 1973), with Kaufman's (1975) Jacobian `-P (dPhi/dx) a`, `P` the
/// projection off the linear columns `Phi`: its gradient `J^T r` is exact,
/// so the stationary points are the full problem's.
pub(crate) struct Projected<'a> {
    fit: &'a RvFit,
    full: &'a [f64],
    nonlinear: &'a [usize],
    /// The free linear parameters: the columns of `Phi`, in order.
    linear: &'a [usize],
    weight: Vec<f64>,
    points: usize,
}

/// The velocities' weighted pieces at one set of nonlinear parameters:
/// the linear columns, the rest of the model, and the derivatives.
struct Pieces {
    /// `Phi`, column-major, `points` by `linear.len()`.
    phi: Vec<f64>,
    /// The weighted velocities less the held linear parts.
    y: Vec<f64>,
    /// Per orbit, per point: the velocity's shape (`K = 1`) derivatives
    /// in P, e cos w, e sin w and t_c, weighted.
    shapes: Vec<Vec<[f64; 4]>>,
}

impl<'a> Projected<'a> {
    pub(crate) fn new(
        fit: &'a RvFit,
        full: &'a [f64],
        nonlinear: &'a [usize],
        linear: &'a [usize],
        jitter: &[f64],
        points: usize,
    ) -> Self {
        Self {
            fit,
            full,
            nonlinear,
            linear,
            weight: weights(fit, jitter),
            points,
        }
    }

    /// The pieces at `full`, or `None` outside the domain.
    fn pieces(&self, full: &[f64]) -> Option<Pieces> {
        let fit = self.fit;
        let orbits = fit.orbits.len();
        let mut shape_orbits = Vec::with_capacity(orbits);
        for i in 0..orbits {
            let b = PER_ORBIT * i;
            shape_orbits.push(Orbit::from_vector(
                full[b],
                1.0,
                full[b + 2],
                full[b + 3],
                full[b + 4],
            )?);
        }
        let m = self.points;
        let column: Vec<Option<usize>> = (0..full.len())
            .map(|p| self.linear.iter().position(|&q| q == p))
            .collect();
        let base = PER_ORBIT * orbits;
        let datasets = fit.data.len();
        let mut phi = vec![0.0; m * self.linear.len()];
        let mut y = vec![0.0; m];
        let mut shapes = vec![Vec::with_capacity(m); orbits];
        let mut row = 0;
        for (j, d) in fit.data.iter().enumerate() {
            for i in 0..d.len() {
                let t = d.time[i];
                let w = self.weight[row];
                let mut known = 0.0;
                let mut add = |p: usize, value: f64, known: &mut f64| match column[p] {
                    Some(c) => phi[c * m + row] = value * w,
                    None => *known = full[p].mul_add(value, *known),
                };
                for (k, o) in shape_orbits.iter().enumerate() {
                    let q = o.partials(t);
                    add(PER_ORBIT * k + 1, q.value, &mut known);
                    shapes[k].push([q.period * w, q.e_cos * w, q.e_sin * w, q.conjunction * w]);
                }
                add(base + j, 1.0, &mut known);
                if let Some(reference) = fit.trend {
                    add(base + datasets, t - reference, &mut known);
                }
                y[row] = (d.velocity[i] - known) * w;
                row += 1;
            }
        }
        Some(Pieces { phi, y, shapes })
    }

    /// The free linear parameters' values at `full` (its nonlinear ones).
    pub(crate) fn linear_at(&self, full: &[f64]) -> Option<Vec<f64>> {
        let pieces = self.pieces(full)?;
        let q = Householder::new(pieces.phi, self.points, self.linear.len());
        let mut z = pieces.y;
        q.apply_transpose(&mut z);
        q.solve(&z)
    }
}

impl Model for Projected<'_> {
    fn len(&self) -> usize {
        self.points
    }

    fn evaluate(&self, x: &[f64], r: &mut [f64], jac: Option<&mut [f64]>) -> bool {
        let mut full = self.full.to_vec();
        for (&p, &v) in self.nonlinear.iter().zip(x) {
            full[p] = v;
        }
        let Some(pieces) = self.pieces(&full) else {
            return false;
        };
        let m = self.points;
        let q = Householder::new(pieces.phi, m, self.linear.len());
        let mut z = pieces.y.clone();
        q.apply_transpose(&mut z);
        let Some(a) = q.solve(&z) else {
            return false;
        };
        // Each K: fitted, or held at its value.
        let k_of = |orbit: usize| {
            let p = PER_ORBIT * orbit + 1;
            self.linear
                .iter()
                .position(|&q| q == p)
                .map_or(full[p], |c| a[c])
        };
        z[..self.linear.len()].fill(0.0);
        q.apply(&mut z);
        r.copy_from_slice(&z);
        if let Some(jac) = jac {
            for (c, &p) in self.nonlinear.iter().enumerate() {
                let (orbit, which) = (p / PER_ORBIT, p % PER_ORBIT);
                let slot = match which {
                    0 => 0,
                    2 => 1,
                    3 => 2,
                    _ => 3,
                };
                let k = k_of(orbit);
                let col = &mut jac[c * m..(c + 1) * m];
                for (out, s) in col.iter_mut().zip(&pieces.shapes[orbit]) {
                    *out = -k * s[slot];
                }
                q.project_out(col);
            }
        }
        r.iter().all(|v| v.is_finite())
    }
}

/// `1 / sqrt(error^2 + s^2)` per velocity, datasets in turn.
fn weights(fit: &RvFit, jitter: &[f64]) -> Vec<f64> {
    fit.data
        .iter()
        .zip(jitter)
        .flat_map(|(d, &s)| {
            d.error
                .iter()
                .map(move |e| 1.0 / e.mul_add(*e, s * s).sqrt())
        })
        .collect()
}

/// The jitter `s` maximising the Gaussian likelihood of `residuals` with
/// errors `sqrt(error^2 + s^2)`: the root in `v = s^2` of
/// `sum r^2 / (e^2 + v)^2 - 1 / (e^2 + v)`, by Newton's steps kept in a
/// bracket (bisection where one would leave it); 0 where that is not
/// positive at `v = 0`.
pub(crate) fn ml_jitter(residuals: &[f64], error: &[f64]) -> f64 {
    let slope = |v: f64| -> (f64, f64) {
        let (mut d1, mut d2) = (0.0, 0.0);
        for (r, e) in residuals.iter().zip(error) {
            let total = e.mul_add(*e, v);
            let inv = 1.0 / total;
            let q = r * r * inv;
            d1 += (q - 1.0) * inv;
            d2 += 2.0f64.mul_add(-q, 1.0) * inv * inv;
        }
        (d1, d2)
    };
    if slope(0.0).0 <= 0.0 {
        return 0.0;
    }
    // Above the largest r^2 every term falls: the root is below it.
    let (mut lo, mut hi) = (0.0, residuals.iter().fold(0.0_f64, |a, r| a.max(r * r)));
    let mut v = 0.5 * hi;
    for _ in 0..200 {
        let (d1, d2) = slope(v);
        if d1 > 0.0 {
            lo = v;
        } else {
            hi = v;
        }
        let newton = v - d1 / d2;
        let next = if d2 < 0.0 && newton > lo && newton < hi {
            newton
        } else {
            0.5 * (lo + hi)
        };
        if (next - v).abs() <= 1e-15 * next || hi - lo <= 1e-15 * hi {
            v = next;
            break;
        }
        v = next;
    }
    v.sqrt()
}

/// A radial-velocity fit's result: the orbits, offsets, trend and jitters
/// at the best fit, with their covariance.
///
/// The covariance is `(J^T J)^-1` of the weighted residuals (with any
/// jitter in the weights): the errors taken as given. Each jitter's
/// variance is from its own Fisher information; the jitters are
/// uncorrelated with the rest there.
#[derive(Debug, Clone, PartialEq)]
pub struct RvResult {
    orbits: Vec<Orbit>,
    offsets: Vec<f64>,
    trend: Option<(f64, f64)>,
    jitter: Option<Vec<f64>>,
    jitter_errors: Vec<Option<f64>>,
    free: Vec<RvParameter>,
    covariance: Option<Vec<f64>>,
    chi_squared: f64,
    log_likelihood: f64,
    points: usize,
    iterations: usize,
    termination: Termination,
    residuals: Vec<Vec<f64>>,
}

impl RvResult {
    /// The fitted orbits, in the order given.
    #[must_use]
    pub fn orbits(&self) -> &[Orbit] {
        &self.orbits
    }

    /// Each dataset's velocity offset.
    #[must_use]
    pub fn offsets(&self) -> &[f64] {
        &self.offsets
    }

    /// The trend (velocity per unit time), if fitted.
    #[must_use]
    pub fn trend(&self) -> Option<f64> {
        self.trend.map(|(v, _)| v)
    }

    /// The time the trend is measured from, if fitted.
    #[must_use]
    pub fn trend_reference(&self) -> Option<f64> {
        self.trend.map(|(_, t)| t)
    }

    /// Each dataset's jitter, if fitted.
    #[must_use]
    pub fn jitters(&self) -> Option<&[f64]> {
        self.jitter.as_deref()
    }

    /// The parameters fitted (not held), in order.
    #[must_use]
    pub fn parameters(&self) -> &[RvParameter] {
        &self.free
    }

    /// The fitted value of `parameter`, or `None` if the fit has none such.
    #[must_use]
    pub fn value(&self, parameter: RvParameter) -> Option<f64> {
        let orbit = |i: usize| self.orbits.get(i);
        match parameter {
            RvParameter::Period(i) => orbit(i).map(Orbit::period),
            RvParameter::SemiAmplitude(i) => orbit(i).map(Orbit::semi_amplitude),
            RvParameter::ECosOmega(i) => orbit(i).map(Orbit::e_cos_omega),
            RvParameter::ESinOmega(i) => orbit(i).map(Orbit::e_sin_omega),
            RvParameter::TimeOfConjunction(i) => orbit(i).map(Orbit::time_of_conjunction),
            RvParameter::Offset(j) => self.offsets.get(j).copied(),
            RvParameter::Trend => self.trend(),
            RvParameter::Jitter(j) => self.jitter.as_ref().and_then(|s| s.get(j).copied()),
        }
    }

    /// The covariance of `p` and `q`: 0 if either was held, `None` if
    /// either is not in the fit, or the covariance is singular (a
    /// parameter the data do not constrain), or for a jitter fitted to 0
    /// (where its likelihood is flat to first order).
    #[must_use]
    pub fn covariance(&self, p: RvParameter, q: RvParameter) -> Option<f64> {
        self.value(p)?;
        self.value(q)?;
        if let RvParameter::Jitter(j) = p {
            return if p == q {
                self.jitter_errors[j].map(|s| s * s)
            } else {
                Some(0.0)
            };
        }
        if matches!(q, RvParameter::Jitter(_)) {
            return Some(0.0);
        }
        let n = self.free.len();
        let (Some(i), Some(j)) = (
            self.free.iter().position(|&x| x == p),
            self.free.iter().position(|&x| x == q),
        ) else {
            return Some(0.0);
        };
        self.covariance.as_ref().map(|c| c[i * n + j])
    }

    /// The standard error of `p`, as [`covariance`](Self::covariance).
    #[must_use]
    pub fn standard_error(&self, p: RvParameter) -> Option<f64> {
        self.covariance(p, p).map(f64::sqrt)
    }

    /// The standard error of a function of orbit `orbit`'s fitted
    /// parameters with gradient `gradient` in them (`P`, `K`, `e cos w`,
    /// `e sin w`, `t_c`).
    fn derived(&self, orbit: usize, gradient: [f64; PER_ORBIT]) -> Option<f64> {
        let p = [
            RvParameter::Period(orbit),
            RvParameter::SemiAmplitude(orbit),
            RvParameter::ECosOmega(orbit),
            RvParameter::ESinOmega(orbit),
            RvParameter::TimeOfConjunction(orbit),
        ];
        let mut v = 0.0;
        for a in 0..PER_ORBIT {
            for b in 0..PER_ORBIT {
                if gradient[a] != 0.0 && gradient[b] != 0.0 {
                    v += gradient[a] * gradient[b] * self.covariance(p[a], p[b])?;
                }
            }
        }
        Some(v.max(0.0).sqrt())
    }

    /// The standard error of orbit `orbit`'s eccentricity, from `e cos w`'s
    /// and `e sin w`'s; `None` at `e = 0` (where it is not differentiable),
    /// or as [`covariance`](Self::covariance).
    #[must_use]
    pub fn eccentricity_error(&self, orbit: usize) -> Option<f64> {
        let o = self.orbits.get(orbit)?;
        let e = o.eccentricity();
        (e > 0.0).then_some(())?;
        self.derived(
            orbit,
            [0.0, 0.0, o.e_cos_omega() / e, o.e_sin_omega() / e, 0.0],
        )
    }

    /// The standard error of orbit `orbit`'s argument of periastron
    /// (radians); `None` at `e = 0`, or as
    /// [`covariance`](Self::covariance).
    #[must_use]
    pub fn argument_of_periastron_error(&self, orbit: usize) -> Option<f64> {
        let o = self.orbits.get(orbit)?;
        let e = o.eccentricity();
        (e > 0.0).then_some(())?;
        let e2 = e * e;
        self.derived(
            orbit,
            [0.0, 0.0, -o.e_sin_omega() / e2, o.e_cos_omega() / e2, 0.0],
        )
    }

    /// The standard error of orbit `orbit`'s time of periastron; `None` at
    /// `e = 0`, or as [`covariance`](Self::covariance).
    #[must_use]
    pub fn time_of_periastron_error(&self, orbit: usize) -> Option<f64> {
        let o = self.orbits.get(orbit)?;
        let e = o.eccentricity();
        (e > 0.0).then_some(())?;
        // t_p = t_c - P M_c(e, w) / 2 pi.
        let (by_e, by_w) = o.mean_c_partials();
        let (s, c) = o.argument_of_periastron().sin_cos();
        let factor = -o.period() / TAU;
        self.derived(
            orbit,
            [
                -o.mean_at_conjunction() / TAU,
                0.0,
                factor * c.mul_add(by_e, -(s / e) * by_w),
                factor * s.mul_add(by_e, (c / e) * by_w),
                1.0,
            ],
        )
    }

    /// The squared sum of the weighted residuals (any jitter in the
    /// weights).
    #[must_use]
    pub const fn chi_squared(&self) -> f64 {
        self.chi_squared
    }

    /// The chi-squared over the degrees of freedom: the velocities less
    /// the parameters fitted (jitters too).
    #[must_use]
    pub fn reduced_chi_squared(&self) -> f64 {
        let fitted = self.free.len() + self.jitter.as_ref().map_or(0, Vec::len);
        #[allow(clippy::cast_precision_loss)]
        let dof = (self.points - fitted) as f64;
        self.chi_squared / dof
    }

    /// The Gaussian log-likelihood at the best fit, with any jitter.
    #[must_use]
    pub const fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// The number of velocities.
    #[must_use]
    pub const fn points(&self) -> usize {
        self.points
    }

    /// The Jacobians evaluated (over every round, with jitter).
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Why the fit stopped.
    #[must_use]
    pub const fn termination(&self) -> Termination {
        self.termination
    }

    /// Dataset `dataset`'s residuals, observed less model, unweighted.
    #[must_use]
    pub fn residuals(&self, dataset: usize) -> Option<&[f64]> {
        self.residuals.get(dataset).map(Vec::as_slice)
    }
}

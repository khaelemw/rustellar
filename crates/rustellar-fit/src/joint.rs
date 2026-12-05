//! Joint fits: one transit fitted to several light curves at once.

use crate::covariance::inverse_normal;
use crate::lm::{self, Residuals, Settings};
use crate::parameter::COUNT;
use crate::problem::{Problem, STEP, params_from, values_of};
use crate::result::Summary;
use crate::run::{scales, span};
use crate::{Covariance, FitError, FitResult, Parameter, Termination, TransitFit};

/// One transit fitted to several light curves at once: from different
/// instruments, cadences or bands, say.
///
/// The orbit is shared: the mid-transit time, period, `a / R*`, impact
/// parameter and eccentricity, and the radius ratio unless
/// [`with_separate_radius_ratios`](Self::with_separate_radius_ratios)
/// gives each light curve its own (a transmission spectrum, or a check
/// that the depth is the same in each band). The limb darkening and
/// baseline are each light curve's own.
///
/// Each light curve comes as a [`TransitFit`] set-up, which keeps its own
/// exposure, limb-darkening bounds and threads, and says which of its own
/// parameters are free and where they start. The shared parameters start
/// from the first set-up's values and are free as it says; the others'
/// values and flags for them are not used. The first set-up's iteration
/// limit and acceleration apply to the whole fit.
///
/// # Examples
///
/// ```
/// use rustellar_fit::{JointFit, Parameter, TransitFit};
/// use rustellar_model::{
///     Epoch, ImpactParameter, LightCurve, LimbDarkening, RadiusRatio, ScaledSemiMajorAxis,
///     TimeDelta, TransitParams,
/// };
///
/// let params = |u1: f64, u2: f64| -> Result<TransitParams, Box<dyn std::error::Error>> {
///     Ok(TransitParams::new(
///         Epoch::from_days(0.5)?,
///         TimeDelta::from_days(3.0)?,
///         RadiusRatio::new(0.1)?,
///         ScaledSemiMajorAxis::new(10.0)?,
///         ImpactParameter::new(0.3)?,
///         LimbDarkening::quadratic(u1, u2)?,
///     )?)
/// };
/// // The same transit in a blue band and a red one, limb darkened
/// // differently.
/// let curve = |truth: TransitParams, start: f64| -> Result<LightCurve, Box<dyn std::error::Error>> {
///     let time: Vec<f64> = (0..600).map(|i| start + 0.0005 * f64::from(i)).collect();
///     let mut flux = Vec::new();
///     for &t in &time {
///         flux.push(truth.flux_at(Epoch::from_days(t)?));
///     }
///     Ok(LightCurve::from_days(time, flux, vec![1e-3; 600])?)
/// };
/// let (blue, red) = (params(0.6, 0.2)?, params(0.3, 0.25)?);
/// let (lc_blue, lc_red) = (curve(blue, 0.35)?, curve(red, 3.35)?);
///
/// let fits = vec![
///     TransitFit::new(&lc_blue, params(0.5, 0.2)?).with_fixed(Parameter::Period),
///     TransitFit::new(&lc_red, params(0.4, 0.2)?),
/// ];
/// let result = JointFit::new(fits)?.run()?;
/// let (b, r) = (&result.results()[0], &result.results()[1]);
/// assert!((b.value(Parameter::RadiusRatio) - 0.1).abs() < 1e-8);
/// assert!((b.value(Parameter::U1) - 0.6).abs() < 1e-6);
/// assert!((r.value(Parameter::U1) - 0.3).abs() < 1e-6);
/// // The shared parameters are the same in each.
/// assert_eq!(b.value(Parameter::SemiMajorAxis), r.value(Parameter::SemiMajorAxis));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct JointFit<'a> {
    fits: Vec<TransitFit<'a>>,
    separate_k: bool,
}

/// A fitted parameter of a [`JointResult`]: a shared one, or one light
/// curve's own.
///
/// # Examples
///
/// ```
/// use rustellar_fit::{JointParameter, Parameter};
///
/// let k = JointParameter::shared(Parameter::RadiusRatio);
/// assert_eq!(k.light_curve(), None);
/// let u1 = JointParameter::of(1, Parameter::U1);
/// assert_eq!((u1.light_curve(), u1.parameter()), (Some(1), Parameter::U1));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct JointParameter {
    light_curve: Option<usize>,
    parameter: Parameter,
}

impl JointParameter {
    /// A parameter shared by every light curve.
    #[must_use]
    pub const fn shared(parameter: Parameter) -> Self {
        Self {
            light_curve: None,
            parameter,
        }
    }

    /// Light curve `light_curve`'s own `parameter` (or, where the
    /// parameter is shared, the shared one).
    #[must_use]
    pub const fn of(light_curve: usize, parameter: Parameter) -> Self {
        Self {
            light_curve: Some(light_curve),
            parameter,
        }
    }

    /// The light curve the parameter is its own, or `None` if shared.
    #[must_use]
    pub const fn light_curve(self) -> Option<usize> {
        self.light_curve
    }

    /// The parameter.
    #[must_use]
    pub const fn parameter(self) -> Parameter {
        self.parameter
    }
}

impl<'a> JointFit<'a> {
    /// A joint fit of `fits`' light curves, the radius ratio shared.
    ///
    /// # Errors
    ///
    /// [`FitError::NoLightCurves`] if `fits` is empty.
    pub fn new(fits: Vec<TransitFit<'a>>) -> Result<Self, FitError> {
        if fits.is_empty() {
            return Err(FitError::NoLightCurves);
        }
        Ok(Self {
            fits,
            separate_k: false,
        })
    }

    /// Whether each light curve has its own radius ratio (shared by
    /// default), each starting from and free as its own set-up says.
    #[must_use]
    pub fn with_separate_radius_ratios(self, separate: bool) -> Self {
        Self {
            separate_k: separate,
            ..self
        }
    }

    /// Whether each light curve has its own radius ratio.
    #[must_use]
    pub const fn separate_radius_ratios(&self) -> bool {
        self.separate_k
    }

    /// The light curves' set-ups.
    #[must_use]
    pub fn fits(&self) -> &[TransitFit<'a>] {
        &self.fits
    }

    /// Whether `parameter` is shared by every light curve: the orbit's
    /// always, the radius ratio unless each light curve has its own, the
    /// limb darkening and baseline never.
    #[must_use]
    pub const fn is_shared(&self, parameter: Parameter) -> bool {
        match parameter {
            Parameter::U1 | Parameter::U2 | Parameter::Baseline => false,
            Parameter::RadiusRatio => !self.separate_k,
            _ => true,
        }
    }

    /// Whether light curve `d` fits `p`: as the first set-up says if `p`
    /// is shared, else as its own does.
    fn fits_parameter(&self, d: usize, p: Parameter) -> bool {
        if self.is_shared(p) {
            self.fits[0].is_free(p)
        } else {
            self.fits[d].is_free(p)
        }
    }

    /// The parameters fitted, in the order of the fit's covariance: the
    /// first light curve's (shared and own) in [`Parameter::ALL`]'s order,
    /// then each other light curve's own.
    #[must_use]
    pub fn free(&self) -> Vec<JointParameter> {
        let mut out = Vec::new();
        for (d, _) in self.fits.iter().enumerate() {
            for p in Parameter::ALL {
                if !self.fits_parameter(d, p) {
                    continue;
                }
                if self.is_shared(p) {
                    if d == 0 {
                        out.push(JointParameter::shared(p));
                    }
                } else {
                    out.push(JointParameter::of(d, p));
                }
            }
        }
        out
    }

    /// Light curve `d`'s starting values: its own, with the shared ones
    /// from the first set-up.
    fn start_values(&self, d: usize) -> [f64; COUNT] {
        let first = values_of(self.fits[0].start, self.fits[0].baseline);
        let mut values = values_of(self.fits[d].start, self.fits[d].baseline);
        for p in Parameter::ALL {
            if self.is_shared(p) {
                values[p.index()] = first[p.index()];
            }
        }
        values
    }

    /// Whether the set-up can be fitted, as the fit itself checks first.
    ///
    /// # Errors
    ///
    /// - [`FitError::NothingToFit`] if every parameter is fixed.
    /// - [`FitError::TooFewPoints`] unless there are more points, over
    ///   every light curve, than free parameters.
    /// - [`FitError::NoPointsInTransit`] if a shared shape parameter is
    ///   free but the starting parameters put no point of any light curve
    ///   in transit, or a light curve's own radius ratio or limb darkening
    ///   is free but none of its points is.
    pub fn check(&self) -> Result<(), FitError> {
        let free = self.free();
        if free.is_empty() {
            return Err(FitError::NothingToFit);
        }
        let points: usize = self.fits.iter().map(|f| f.lc.len()).sum();
        if points <= free.len() {
            return Err(FitError::TooFewPoints {
                needed: free.len() + 1,
            });
        }
        let in_transit: Vec<bool> = (0..self.fits.len())
            .map(|d| {
                let fit = &self.fits[d];
                let Some(start) = params_from(&self.start_values(d)) else {
                    return false;
                };
                fit.lc.time().iter().any(|&t| {
                    let flux = match fit.exposure {
                        Some(exposure) => start.binned_flux_at(t, exposure),
                        None => start.flux_at(t),
                    };
                    flux < 1.0
                })
            })
            .collect();
        let shared_shape = free.iter().any(|p| p.light_curve.is_none());
        if shared_shape && !in_transit.contains(&true) {
            return Err(FitError::NoPointsInTransit);
        }
        let own_shape = |d: usize| {
            free.iter()
                .any(|p| p.light_curve == Some(d) && p.parameter != Parameter::Baseline)
        };
        if (0..self.fits.len()).any(|d| own_shape(d) && !in_transit[d]) {
            return Err(FitError::NoPointsInTransit);
        }
        Ok(())
    }

    /// Fits the transit to every light curve at once: Levenberg-Marquardt
    /// over every free parameter, as [`TransitFit::run`], to the least
    /// squares minimum of all the light curves' residuals together.
    ///
    /// Where the mid-transit time is free it is reported at the transit
    /// nearest the middle of all the data.
    ///
    /// # Errors
    ///
    /// Any error from [`check`](Self::check).
    pub fn run(&self) -> Result<JointResult, FitError> {
        self.check()?;
        let (mut joint, x0, steps) = self.set_up();
        let settings = Settings {
            max_iterations: self.fits[0].max_iterations,
            accelerate: self.fits[0].accelerate,
        };
        let solution = lm::solve(&mut joint, x0, &steps, settings);
        Ok(JointResult::new(&joint, self.free(), &steps, &solution))
    }

    /// The joint residuals, the start (on the bounds) and each joint
    /// parameter's differencing step.
    pub(crate) fn set_up(&self) -> (Joint<'a>, Vec<f64>, Vec<f64>) {
        let first_fit = &self.fits[0];
        let whole = self
            .fits
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |acc, f| {
                span(f.lc.time(), acc)
            });
        let mut shift = None;
        if first_fit.is_free(Parameter::MidTime) {
            let v = values_of(first_fit.start, first_fit.baseline);
            let (t0, period) = (v[0], v[1]);
            shift = Some(
                ((0.5 * (whole.0 + whole.1) - t0) / period)
                    .round()
                    .mul_add(period, t0),
            );
        }
        let free = self.free();
        let place = |d: usize, p: Parameter| {
            let label = if self.is_shared(p) {
                JointParameter::shared(p)
            } else {
                JointParameter::of(d, p)
            };
            free.iter().position(|&q| q == label)
        };
        let mut steps = vec![0.0; free.len()];
        let mut problems = Vec::with_capacity(self.fits.len());
        let mut maps = Vec::with_capacity(self.fits.len());
        let mut starts = Vec::with_capacity(self.fits.len() + 1);
        starts.push(0);
        let mut shared_scales = None;
        for (d, fit) in self.fits.iter().enumerate() {
            let mut values = self.start_values(d);
            if let Some(t0) = shift {
                values[0] = t0;
            }
            let own_span = span(fit.lc.time(), (f64::INFINITY, f64::NEG_INFINITY));
            let own = scales(fit.start, &values, own_span);
            let shared = *shared_scales.get_or_insert_with(|| scales(fit.start, &values, whole));
            let local: Vec<Parameter> = Parameter::ALL
                .into_iter()
                .filter(|&p| self.fits_parameter(d, p))
                .collect();
            let map: Vec<usize> = local
                .iter()
                .map(|&p| place(d, p).expect("every parameter fitted is placed"))
                .collect();
            for (&p, &g) in local.iter().zip(&map) {
                let scale = if self.is_shared(p) { shared } else { own };
                steps[g] = STEP * scale[p.index()];
            }
            problems.push(Problem::new(
                fit,
                values,
                local.iter().map(|p| p.index()).collect(),
            ));
            maps.push(map);
            starts.push(starts[d] + fit.lc.len());
        }

        let joint = Joint::new(problems, maps, starts);
        let mut x0 = vec![0.0; free.len()];
        for (problem, map) in joint.problems.iter().zip(&joint.maps) {
            for (v, &g) in problem.free_values().into_iter().zip(map) {
                x0[g] = v;
            }
        }
        joint.project(&mut x0);
        (joint, x0, steps)
    }
}

/// The residuals of every light curve, one after another, over the joint
/// parameters.
pub(crate) struct Joint<'a> {
    problems: Vec<Problem<'a>>,
    /// Each light curve's parameters' places among the joint ones.
    maps: Vec<Vec<usize>>,
    /// Where each light curve's residuals start, and the end.
    starts: Vec<usize>,
    /// Each light curve's parameters and Jacobian, kept between calls.
    local: Vec<Vec<f64>>,
    jacobians: Vec<Vec<f64>>,
}

impl<'a> Joint<'a> {
    fn new(problems: Vec<Problem<'a>>, maps: Vec<Vec<usize>>, starts: Vec<usize>) -> Self {
        let local = maps.iter().map(|m| vec![0.0; m.len()]).collect();
        let jacobians = maps
            .iter()
            .zip(starts.windows(2))
            .map(|(m, s)| vec![0.0; m.len() * (s[1] - s[0])])
            .collect();
        Self {
            problems,
            maps,
            starts,
            local,
            jacobians,
        }
    }

    /// Light curve `d`'s parameters at `x`.
    fn gather(&self, d: usize, x: &[f64]) -> Vec<f64> {
        self.maps[d].iter().map(|&g| x[g]).collect()
    }
}

impl Residuals for Joint<'_> {
    fn len(&self) -> usize {
        self.starts[self.starts.len() - 1]
    }

    fn eval(&mut self, x: &[f64], out: &mut [f64]) -> bool {
        for (d, problem) in self.problems.iter_mut().enumerate() {
            let local = &mut self.local[d];
            for (l, &g) in local.iter_mut().zip(&self.maps[d]) {
                *l = x[g];
            }
            if !problem.eval(local, &mut out[self.starts[d]..self.starts[d + 1]]) {
                return false;
            }
        }
        true
    }

    fn jacobian(&mut self, x: &[f64], jac: &mut [f64]) -> bool {
        for (d, problem) in self.problems.iter_mut().enumerate() {
            let local = &mut self.local[d];
            for (l, &g) in local.iter_mut().zip(&self.maps[d]) {
                *l = x[g];
            }
            if !problem.jacobian(local, &mut self.jacobians[d]) {
                return false;
            }
        }
        // Column-major: each light curve's columns into its rows of the
        // joint ones, zero elsewhere.
        let m = self.len();
        jac.fill(0.0);
        for (d, map) in self.maps.iter().enumerate() {
            let (start, end) = (self.starts[d], self.starts[d + 1]);
            let rows = end - start;
            for (c, &g) in map.iter().enumerate() {
                jac[g * m + start..g * m + end]
                    .copy_from_slice(&self.jacobians[d][c * rows..(c + 1) * rows]);
            }
        }
        true
    }

    fn bounds(&self, x: &[f64]) -> Vec<Vec<f64>> {
        let mut out = Vec::new();
        for (d, problem) in self.problems.iter().enumerate() {
            for normal in problem.bounds(&self.gather(d, x)) {
                let mut joint = vec![0.0; x.len()];
                for (&g, &v) in self.maps[d].iter().zip(&normal) {
                    joint[g] = v;
                }
                out.push(joint);
            }
        }
        out
    }

    fn project(&self, x: &mut [f64]) {
        // The shared parameters' bounds are the same for each light curve,
        // so each projection leaves the last one's alone.
        for (d, problem) in self.problems.iter().enumerate() {
            let mut local = self.gather(d, x);
            problem.project(&mut local);
            for (&g, &v) in self.maps[d].iter().zip(&local) {
                x[g] = v;
            }
        }
    }
}

/// A finished joint fit: each light curve's [`FitResult`], the joint
/// covariance, the total chi-squared, and how the fit got there.
///
/// Each light curve's result has the shared parameters' values and its
/// own, the errors and covariance of the parameters it fits from the joint
/// covariance (so the shared ones' are the joint fit's), and its own
/// chi-squared and points; the solver's counts and termination are the
/// whole fit's.
#[derive(Debug, Clone)]
pub struct JointResult {
    results: Vec<FitResult>,
    free: Vec<JointParameter>,
    /// Row-major, over `free`.
    covariance: Option<Vec<f64>>,
    summary: Summary,
}

impl JointResult {
    fn new(
        joint: &Joint<'_>,
        free: Vec<JointParameter>,
        steps: &[f64],
        solution: &lm::Solution,
    ) -> Self {
        let n = free.len();
        let mut covariance = inverse_normal(&solution.r, n);
        let mut results = Vec::with_capacity(joint.problems.len());
        for (d, (problem, map)) in joint.problems.iter().zip(&joint.maps).enumerate() {
            let local = joint.gather(d, &solution.x);
            let values = problem.values_at(&local);
            let params: Vec<Parameter> = map.iter().map(|&g| free[g].parameter).collect();
            let block = covariance.as_ref().map(|c| {
                let matrix = map
                    .iter()
                    .flat_map(|&i| map.iter().map(move |&j| c[i * n + j]))
                    .collect();
                Covariance::from_matrix(params.clone(), matrix)
            });
            let f = &solution.f[joint.starts[d]..joint.starts[d + 1]];
            let summary = Summary {
                chi_squared: f.iter().map(|r| r * r).sum(),
                points: f.len(),
                iterations: solution.iterations,
                evaluations: solution.evaluations,
                jacobians: solution.jacobians,
                termination: solution.termination,
            };
            let own_steps = map.iter().map(|&g| steps[g]).collect();
            results.push(FitResult::from_parts(
                values, params, own_steps, block, summary,
            ));
        }
        // Reported as |b|, so its covariances change sign with b.
        let b = free
            .iter()
            .position(|p| p.parameter == Parameter::ImpactParameter);
        if let (Some(c), Some(i)) = (covariance.as_mut(), b) {
            if solution.x[i] < 0.0 {
                for k in (0..n).filter(|&k| k != i) {
                    c[i * n + k] = -c[i * n + k];
                    c[k * n + i] = -c[k * n + i];
                }
            }
        }
        Self {
            results,
            free,
            covariance,
            summary: Summary {
                chi_squared: solution.f.iter().map(|r| r * r).sum(),
                points: solution.f.len(),
                iterations: solution.iterations,
                evaluations: solution.evaluations,
                jacobians: solution.jacobians,
                termination: solution.termination,
            },
        }
    }

    /// Each light curve's result, in the set-ups' order.
    #[must_use]
    pub fn results(&self) -> &[FitResult] {
        &self.results
    }

    /// The parameters fitted, in the order of the covariance.
    #[must_use]
    pub fn free(&self) -> &[JointParameter] {
        &self.free
    }

    fn place(&self, p: JointParameter) -> Option<usize> {
        self.free
            .iter()
            .position(|&q| q == p || (q.light_curve.is_none() && q.parameter == p.parameter))
    }

    /// The covariance of `p` and `q` (zero if either was held fixed), or
    /// `None` where the fit leaves some combination of the parameters
    /// unconstrained.
    #[must_use]
    pub fn covariance(&self, p: JointParameter, q: JointParameter) -> Option<f64> {
        let c = self.covariance.as_ref()?;
        Some(match (self.place(p), self.place(q)) {
            (Some(i), Some(j)) => c[i * self.free.len() + j],
            _ => 0.0,
        })
    }

    /// The whole covariance, row-major over [`free`](Self::free), or
    /// `None` where the fit leaves some combination of the parameters
    /// unconstrained.
    #[must_use]
    pub fn covariance_matrix(&self) -> Option<&[f64]> {
        self.covariance.as_deref()
    }

    /// The weighted sum of squared residuals over every light curve.
    #[must_use]
    pub const fn chi_squared(&self) -> f64 {
        self.summary.chi_squared
    }

    /// Chi-squared over the degrees of freedom: every point less every
    /// free parameter.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn reduced_chi_squared(&self) -> f64 {
        self.summary.chi_squared / (self.summary.points - self.free.len()) as f64
    }

    /// The points fitted, over every light curve.
    #[must_use]
    pub const fn points(&self) -> usize {
        self.summary.points
    }

    /// The steps the fit took.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.summary.iterations
    }

    /// The Jacobians from the geometry (see [`FitResult::jacobians`]).
    #[must_use]
    pub const fn jacobians(&self) -> usize {
        self.summary.jacobians
    }

    /// The evaluations of every light curve's model together.
    #[must_use]
    pub const fn evaluations(&self) -> usize {
        self.summary.evaluations
    }

    /// Why the fit stopped.
    #[must_use]
    pub const fn termination(&self) -> Termination {
        self.summary.termination
    }
}

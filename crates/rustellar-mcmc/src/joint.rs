//! Joint transit posteriors: one transit's parameters given several light
//! curves, shared as a joint fit shares them.

use rustellar_fit::{JointFit, JointParameter, JointResult, Parameter, TransitParams};
use rustellar_model::TransitModel;

use crate::rng::Rng;
use crate::transit::{
    BUFFER, Coordinate, Prior, Values, cholesky, coordinate_of, coordinates_for, density,
    parameter_of, params_from, slot, values_from_coordinates, values_of,
};
use crate::{LogProbability, McmcError};

/// One coordinate of a [`JointPosterior`]'s samples: a shared one, or one
/// light curve's own.
///
/// # Examples
///
/// ```
/// use rustellar_mcmc::transit::{Coordinate, JointCoordinate};
///
/// let q1 = JointCoordinate::of(1, Coordinate::Q1);
/// assert_eq!((q1.light_curve(), q1.coordinate()), (Some(1), Coordinate::Q1));
/// assert_eq!(JointCoordinate::shared(Coordinate::Period).light_curve(), None);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct JointCoordinate {
    light_curve: Option<usize>,
    coordinate: Coordinate,
}

impl JointCoordinate {
    /// A coordinate shared by every light curve.
    #[must_use]
    pub const fn shared(coordinate: Coordinate) -> Self {
        Self {
            light_curve: None,
            coordinate,
        }
    }

    /// Light curve `light_curve`'s own `coordinate` (or, where it is
    /// shared, the shared one).
    #[must_use]
    pub const fn of(light_curve: usize, coordinate: Coordinate) -> Self {
        Self {
            light_curve: Some(light_curve),
            coordinate,
        }
    }

    /// The light curve the coordinate is its own, or `None` if shared.
    #[must_use]
    pub const fn light_curve(self) -> Option<usize> {
        self.light_curve
    }

    /// The coordinate.
    #[must_use]
    pub const fn coordinate(self) -> Coordinate {
        self.coordinate
    }
}

/// One light curve's part of the likelihood.
#[derive(Debug, Clone)]
struct Part<'a> {
    model: TransitModel,
    flux: &'a [f64],
    weight: Vec<f64>,
    /// Every parameter's value where not sampled.
    fixed: Values,
    /// The coordinates it uses, and their places in the samples.
    coordinates: Vec<Coordinate>,
    places: Vec<usize>,
}

impl Part<'_> {
    /// Every parameter's value at `x`, or `None` outside the coordinates'
    /// ranges.
    fn values_at(&self, x: &[f64]) -> Option<Values> {
        let own: Vec<f64> = self.places.iter().map(|&i| x[i]).collect();
        values_from_coordinates(&self.coordinates, &own, self.fixed)
    }
}

/// The posterior of one transit's parameters given several light curves:
/// the product of each light curve's Gaussian likelihood under the
/// transit model (with its own exposure), times the priors.
///
/// The parameters are shared as the [`JointFit`] shares them: the orbit,
/// and the radius ratio unless each light curve has its own, are shared;
/// the limb darkening and baseline are each light curve's own. They are
/// sampled as [`JointCoordinate`]s, the shared ones first, then each
/// light curve's own, with the same coordinates and ranges as a
/// [`TransitPosterior`](crate::transit::TransitPosterior).
///
/// # Examples
///
/// ```
/// use rustellar_fit::{JointFit, Parameter, TransitFit};
/// use rustellar_mcmc::transit::{Coordinate, JointCoordinate, JointPosterior};
/// use rustellar_mcmc::LogProbability;
/// use rustellar_model::{
///     Epoch, ImpactParameter, LightCurve, LimbDarkening, RadiusRatio, ScaledSemiMajorAxis,
///     TimeDelta, TransitParams,
/// };
///
/// let truth = TransitParams::new(
///     Epoch::from_days(0.0)?,
///     TimeDelta::from_days(3.0)?,
///     RadiusRatio::new(0.1)?,
///     ScaledSemiMajorAxis::new(10.0)?,
///     ImpactParameter::new(0.3)?,
///     LimbDarkening::quadratic(0.4, 0.25)?,
/// )?;
/// let curve = |first: f64| -> Result<LightCurve, Box<dyn std::error::Error>> {
///     let time: Vec<f64> = (0..400).map(|i| first + 0.001 * f64::from(i)).collect();
///     let mut flux = Vec::new();
///     for &t in &time {
///         flux.push(truth.flux_at(Epoch::from_days(t)?));
///     }
///     Ok(LightCurve::from_days(time, flux, vec![1e-3; 400])?)
/// };
/// let (a, b) = (curve(-0.2)?, curve(2.8)?);
/// let joint = JointFit::new(vec![
///     TransitFit::new(&a, truth).with_fixed(Parameter::Period),
///     TransitFit::new(&b, truth),
/// ])?;
/// let posterior = JointPosterior::new(&joint)?;
/// // t0, k, a / R*, b shared; q1, q2 and the baseline each.
/// assert_eq!(posterior.coordinates().len(), 10);
/// assert_eq!(posterior.coordinates()[4], JointCoordinate::of(0, Coordinate::Q1));
/// let x = posterior.point(&[(truth, 1.0), (truth, 1.0)]);
/// assert_eq!(posterior.log_probability(&x), 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct JointPosterior<'a> {
    parts: Vec<Part<'a>>,
    coordinates: Vec<JointCoordinate>,
    priors: Vec<Option<Prior>>,
    density: Option<(f64, f64)>,
}

impl<'a> JointPosterior<'a> {
    /// The posterior of `fit`'s free parameters, from each light curve
    /// and its exposure; the fixed parameters keep their starting values,
    /// the shared ones the first set-up's.
    ///
    /// # Errors
    ///
    /// [`McmcError::NoDimensions`] if no parameter is free.
    pub fn new(fit: &JointFit<'a>) -> Result<Self, McmcError> {
        let fits = fit.fits();
        let shared = coordinates_for(|p| fit.is_shared(p) && fits[0].is_free(p));
        let mut coordinates: Vec<JointCoordinate> =
            shared.iter().map(|&c| JointCoordinate::shared(c)).collect();
        let first = values_of(fits[0].start(), fits[0].baseline());
        let mut parts = Vec::with_capacity(fits.len());
        for (d, f) in fits.iter().enumerate() {
            let own = coordinates_for(|p| !fit.is_shared(p) && f.is_free(p));
            let mut places: Vec<usize> = (0..shared.len()).collect();
            places.extend(coordinates.len()..coordinates.len() + own.len());
            coordinates.extend(own.iter().map(|&c| JointCoordinate::of(d, c)));
            let mut fixed = values_of(f.start(), f.baseline());
            for p in Parameter::ALL {
                if fit.is_shared(p) {
                    fixed[slot(p)] = first[slot(p)];
                }
            }
            let lc = f.light_curve();
            let times = lc.time().to_vec();
            parts.push(Part {
                model: match f.exposure() {
                    Some(exposure) => TransitModel::with_exposure(times, exposure),
                    None => TransitModel::new(times),
                },
                flux: lc.flux(),
                weight: lc.flux_err().iter().map(|e| e.recip()).collect(),
                fixed,
                coordinates: shared.iter().chain(&own).copied().collect(),
                places,
            });
        }
        if coordinates.is_empty() {
            return Err(McmcError::NoDimensions);
        }
        Ok(Self {
            parts,
            priors: vec![None; coordinates.len()],
            coordinates,
            density: None,
        })
    }

    /// The place of `c` among the coordinates: a shared one under any
    /// light curve's label too.
    fn place(&self, c: JointCoordinate) -> Option<usize> {
        self.coordinates
            .iter()
            .position(|&q| q == c || (q.light_curve.is_none() && q.coordinate == c.coordinate))
    }

    /// A prior on `coordinate`, on top of its range.
    ///
    /// # Errors
    ///
    /// [`McmcError::InvalidPrior`] if `coordinate` is not sampled.
    pub fn with_prior(
        mut self,
        coordinate: JointCoordinate,
        prior: Prior,
    ) -> Result<Self, McmcError> {
        let i = self.place(coordinate).ok_or(McmcError::InvalidPrior {
            name: coordinate.coordinate.name(),
        })?;
        self.priors[i] = Some(prior);
        Ok(self)
    }

    /// A normal prior on the star's density, `3 pi (a / R*)^3 / (G P^2)`,
    /// in g/cm^3: `mean` with standard deviation `sd`.
    ///
    /// # Errors
    ///
    /// [`McmcError::InvalidPrior`] unless both are finite and `sd` is
    /// above zero.
    pub fn with_stellar_density(mut self, mean: f64, sd: f64) -> Result<Self, McmcError> {
        if !(mean.is_finite() && sd.is_finite() && sd > 0.0) {
            return Err(McmcError::InvalidPrior {
                name: "stellar density",
            });
        }
        self.density = Some((mean, sd));
        Ok(self)
    }

    /// The coordinates sampled, in order.
    #[must_use]
    pub fn coordinates(&self) -> &[JointCoordinate] {
        &self.coordinates
    }

    /// The point of the coordinates for each light curve's parameters and
    /// baseline (the shared coordinates from the first's).
    ///
    /// # Panics
    ///
    /// If `params` has fewer entries than there are light curves.
    #[must_use]
    pub fn point(&self, params: &[(TransitParams, f64)]) -> Vec<f64> {
        let values: Vec<Values> = params.iter().map(|&(p, b)| values_of(p, b)).collect();
        self.coordinates
            .iter()
            .map(|c| coordinate_of(c.coordinate, &values[c.light_curve.unwrap_or(0)]))
            .collect()
    }

    /// Each light curve's transit parameters and baseline at `x`, or
    /// `None` outside their ranges.
    #[must_use]
    pub fn params_at(&self, x: &[f64]) -> Option<Vec<(TransitParams, f64)>> {
        self.parts
            .iter()
            .map(|part| {
                let v = part.values_at(x)?;
                Some((params_from(&v)?, v[slot(Parameter::Baseline)]))
            })
            .collect()
    }

    /// The star's density in g/cm^3 at `x`, from `a / R*` and the period.
    #[must_use]
    pub fn stellar_density(&self, x: &[f64]) -> Option<f64> {
        self.parts[0].values_at(x).map(|v| density(&v))
    }

    /// `walkers` starting points drawn from the joint fit's best
    /// parameters and covariance, each inside the posterior's support, as
    /// [`TransitPosterior::walkers`](crate::transit::TransitPosterior::walkers)
    /// draws them.
    ///
    /// # Errors
    ///
    /// [`McmcError::NoCovariance`] if the fit has none or its parameters
    /// differ from the posterior's; [`McmcError::OutsideSupport`] if at
    /// every width a hundred draws per walker leave too few inside.
    pub fn walkers(
        &self,
        result: &JointResult,
        walkers: usize,
        seed: u64,
    ) -> Result<Vec<Vec<f64>>, McmcError> {
        let matrix = result.covariance_matrix().ok_or(McmcError::NoCovariance)?;
        let labels = result.free();
        if result.results().len() != self.parts.len() {
            return Err(McmcError::NoCovariance);
        }
        let mut ours: Vec<JointParameter> = self
            .coordinates
            .iter()
            .map(|c| {
                let p = parameter_of(c.coordinate);
                c.light_curve
                    .map_or(JointParameter::shared(p), |d| JointParameter::of(d, p))
            })
            .collect();
        let mut theirs = labels.to_vec();
        ours.sort_unstable();
        theirs.sort_unstable();
        if ours != theirs {
            return Err(McmcError::NoCovariance);
        }
        let n = labels.len();
        let lower = cholesky(matrix, n).ok_or(McmcError::NoCovariance)?;
        let best: Vec<Values> = result
            .results()
            .iter()
            .map(|r| values_of(r.params(), r.baseline()))
            .collect();
        let mut rng = Rng::new(seed);
        let mut most = 0;
        let mut scale = 1.0;
        for _ in 0..7 {
            let mut out = Vec::with_capacity(walkers);
            for _ in 0..100 * walkers {
                let z: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
                let mut v = best.clone();
                for (i, label) in labels.iter().enumerate() {
                    let step: f64 = (0..=i).map(|j| lower[i * n + j] * z[j]).sum();
                    let at = slot(label.parameter());
                    match label.light_curve() {
                        Some(d) => v[d][at] += scale * step,
                        None => v.iter_mut().for_each(|v| v[at] += scale * step),
                    }
                }
                let x: Vec<f64> = self
                    .coordinates
                    .iter()
                    .map(|c| coordinate_of(c.coordinate, &v[c.light_curve.unwrap_or(0)]))
                    .collect();
                if self.log_probability(&x).is_finite() {
                    out.push(x);
                    if out.len() == walkers {
                        return Ok(out);
                    }
                }
            }
            most = most.max(out.len());
            scale *= 0.1;
        }
        Err(McmcError::OutsideSupport { walker: most })
    }
}

impl LogProbability for JointPosterior<'_> {
    fn log_probability(&self, x: &[f64]) -> f64 {
        let mut lp: f64 = self
            .priors
            .iter()
            .zip(x)
            .filter_map(|(p, &value)| p.map(|p| p.log_density(value)))
            .sum();
        if lp == f64::NEG_INFINITY {
            return lp;
        }
        let mut chi2 = 0.0;
        for (d, part) in self.parts.iter().enumerate() {
            let Some(v) = part.values_at(x) else {
                return f64::NEG_INFINITY;
            };
            let Some(params) = params_from(&v) else {
                return f64::NEG_INFINITY;
            };
            if d == 0 {
                if let Some((mean, sd)) = self.density {
                    let z = (density(&v) - mean) / sd;
                    lp -= 0.5 * z * z;
                }
            }
            let baseline = v[slot(Parameter::Baseline)];
            // Each thread's buffer for the model, kept between calls.
            chi2 += BUFFER.with_borrow_mut(|model| {
                model.resize(part.flux.len(), 0.0);
                // The lengths match by construction.
                let _ = part.model.light_curve_into(params, model);
                model
                    .iter()
                    .zip(part.flux)
                    .zip(&part.weight)
                    .map(|((&m, &y), &w)| {
                        let r = baseline.mul_add(m, -y) * w;
                        r * r
                    })
                    .sum::<f64>()
            });
        }
        (-0.5f64).mul_add(chi2, lp)
    }
}

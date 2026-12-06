//! The joint posterior of one orbit from light curves, radial velocities
//! and astrometry.

use std::cell::RefCell;
use std::f64::consts::{PI, TAU};

use rustellar_core::{Epoch, LightCurve, TimeDelta};
use rustellar_mcmc::LogProbability;
use rustellar_mcmc::transit::Prior;
use rustellar_model::{
    Exposure, ImpactParameter, LimbDarkening, RadiusRatio, ScaledSemiMajorAxis, TransitModel,
    TransitParams,
};
use rustellar_orbit::{AstrometricLikelihood, AstrometricOrbit, Orbit, RvData};

use crate::JointError;

thread_local! {
    static BUFFER: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// Newton's constant, m^3 kg^-1 s^-2 (CODATA 2018), for the star's density.
const G: f64 = 6.674_30e-11;
const SECONDS_PER_DAY: f64 = 86_400.0;
/// The nominal solar and terrestrial mass parameters `GM`, m^3 s^-2 (IAU
/// 2015 Resolution B3), for the planet's mass.
const GM_SUN: f64 = 1.327_124_4e20;
const GM_EARTH: f64 = 3.986_004e14;
/// The astronomical unit, m (IAU 2012 Resolution B2).
const AU: f64 = 1.495_978_707e11;

/// One coordinate of a [`JointPosterior`]'s samples.
///
/// The eccentricity is sampled as `sqrt(e) cos w` and `sqrt(e) sin w`
/// (uniform in both is uniform in `e` and `w`), with `w` the star's
/// argument of periastron, as radial-velocity codes and batman take it: the
/// planet transits at true anomaly `f = pi / 2 - w`. The limb darkening is
/// sampled as Kipping's (2013) `q1` and `q2` per band.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Coordinate {
    /// The time of mid-transit (inferior conjunction), in days.
    MidTime,
    /// The orbital period, in days.
    Period,
    /// `sqrt(e) cos w`.
    SqrtECosW,
    /// `sqrt(e) sin w`.
    SqrtESinW,
    /// The planet's radius over the star's, `k`, above 0 and below 1.
    RadiusRatio,
    /// The orbit's semi-major axis over the star's radius, above 1.
    SemiMajorAxis,
    /// The impact parameter at mid-transit, from 0 to `1 + k`.
    ImpactParameter,
    /// A band's `q1 = (u1 + u2)^2`, from 0 to 1.
    Q1(usize),
    /// A band's `q2 = u1 / (2 (u1 + u2))`, from 0 to 1.
    Q2(usize),
    /// A light curve's flux out of transit, above 0.
    Baseline(usize),
    /// The star's radial-velocity semi-amplitude `K`, at least 0.
    SemiAmplitude,
    /// A velocity dataset's offset.
    Offset(usize),
    /// A velocity dataset's jitter, added in quadrature to its errors, at
    /// least 0.
    Jitter(usize),
    /// A linear trend in the velocities, per day from the reference time.
    Trend,
    /// The semi-major axis of the star's (photocentre's) orbit on the sky,
    /// in the astrometry's units, above 0.
    AstrometricSemiMajorAxis,
    /// The cosine of the inclination, from -1 to 1 (uniform in it is
    /// isotropic): below 0 the star moves clockwise on the sky.
    CosInclination,
    /// The longitude of the ascending node, the node where the star moves
    /// away from the observer, in radians; any value, taken modulo `2 pi`.
    AscendingNode,
}

impl Coordinate {
    /// A short name: `t0`, `period`, `sqrt_e_cos_w`, `sqrt_e_sin_w`, `k`,
    /// `a_rs`, `b`, `q1_<band>`, `q2_<band>`, `baseline_<curve>`, `K`,
    /// `offset_<dataset>`, `jitter_<dataset>`, `trend`, `alpha`, `cos_i` or
    /// `node`.
    #[must_use]
    pub fn name(self) -> String {
        match self {
            Self::MidTime => "t0".to_owned(),
            Self::Period => "period".to_owned(),
            Self::SqrtECosW => "sqrt_e_cos_w".to_owned(),
            Self::SqrtESinW => "sqrt_e_sin_w".to_owned(),
            Self::RadiusRatio => "k".to_owned(),
            Self::SemiMajorAxis => "a_rs".to_owned(),
            Self::ImpactParameter => "b".to_owned(),
            Self::Q1(i) => format!("q1_{i}"),
            Self::Q2(i) => format!("q2_{i}"),
            Self::Baseline(i) => format!("baseline_{i}"),
            Self::SemiAmplitude => "K".to_owned(),
            Self::Offset(i) => format!("offset_{i}"),
            Self::Jitter(i) => format!("jitter_{i}"),
            Self::Trend => "trend".to_owned(),
            Self::AstrometricSemiMajorAxis => "alpha".to_owned(),
            Self::CosInclination => "cos_i".to_owned(),
            Self::AscendingNode => "node".to_owned(),
        }
    }
}

/// Every parameter of a joint model at one point.
///
/// The transit's parameters are ignored without light curves, and the
/// velocities' without velocity data; `limb_darkening` holds `(q1, q2)` per
/// band, `baselines` one per light curve, `offsets` and `jitters` one per
/// velocity dataset (a jitter that is not sampled is held at its value
/// here). The astrometric orbit's are ignored without astrometry.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct JointParams {
    /// The time of mid-transit (inferior conjunction), in days.
    pub mid_time: f64,
    /// The period, in days.
    pub period: f64,
    /// The eccentricity.
    pub eccentricity: f64,
    /// The star's argument of periastron, in radians.
    pub argument_of_periastron: f64,
    /// `k`.
    pub radius_ratio: f64,
    /// `a / R*`.
    pub semi_major_axis: f64,
    /// The impact parameter at mid-transit.
    pub impact_parameter: f64,
    /// `(q1, q2)` per band.
    pub limb_darkening: Vec<(f64, f64)>,
    /// One per light curve.
    pub baselines: Vec<f64>,
    /// `K`, in the velocities' units.
    pub semi_amplitude: f64,
    /// One per velocity dataset.
    pub offsets: Vec<f64>,
    /// One per velocity dataset.
    pub jitters: Vec<f64>,
    /// Per day from the reference time.
    pub trend: f64,
    /// The star's (photocentre's) orbit's semi-major axis on the sky, in
    /// the astrometry's units.
    pub astrometric_semi_major_axis: f64,
    /// The cosine of the inclination, from the astrometry.
    pub cos_inclination: f64,
    /// The longitude of the ascending node, in radians.
    pub ascending_node: f64,
}

/// One light curve, ready to score.
#[derive(Debug, Clone)]
struct Curve {
    model: TransitModel,
    flux: Vec<f64>,
    weight: Vec<f64>,
    band: usize,
    /// `-sum ln(sqrt(2 pi) sigma)`.
    norm: f64,
}

/// One velocity dataset.
#[derive(Debug, Clone)]
struct Velocities {
    data: RvData,
    jitter: bool,
}

/// The log-likelihood of each dataset at one point.
#[derive(Debug, Clone, PartialEq)]
pub struct LogLikelihoods {
    /// One per light curve.
    pub light_curves: Vec<f64>,
    /// One per velocity dataset.
    pub velocities: Vec<f64>,
    /// The astrometry's, its background marginalised; `None` without
    /// astrometry.
    pub astrometry: Option<f64>,
}

impl LogLikelihoods {
    /// The sum over every dataset.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.light_curves.iter().sum::<f64>()
            + self.velocities.iter().sum::<f64>()
            + self.astrometry.unwrap_or(0.0)
    }
}

/// The joint posterior of one planet's orbit from light curves, radial
/// velocities and astrometry: the period, time of mid-transit (inferior
/// conjunction), eccentricity and argument of periastron shared; the
/// transit's shape (`k`, `a / R*`, `b`) shared by every light curve, with
/// limb darkening per band and a baseline per curve; the velocities'
/// semi-amplitude shared, with an offset and optionally a jitter per
/// dataset, and optionally a linear trend; the star's orbit on the sky
/// (semi-major axis, inclination and ascending node) with its background
/// marginalised ([`AstrometricLikelihood`]).
///
/// The astrometric orbit takes the velocities' `w`, the star's: the
/// position is `x = r (cos(w + f) cos W - sin(w + f) sin W cos i)` north
/// and `y = r (cos(w + f) sin W + sin(w + f) cos W cos i)` east (the
/// Thiele-Innes constants of [`AstrometricOrbit`]), and the star recedes
/// as `z = r sin(w + f) sin i` grows, as its velocity
/// `K (cos(w + f) + e cos w)` has it. Light curves and astrometry do not
/// go together: each gives the inclination.
///
/// The log-likelihood is normalised (Gaussian errors, the light curves'
/// errors as given, the velocities' inflated by their jitter); the priors
/// are flat within each coordinate's range unless set
/// ([`JointPosterior::with_prior`]), with an optional normal prior on the
/// star's density. It implements [`LogProbability`] for
/// [`rustellar_mcmc::Ensemble`].
///
/// # Examples
///
/// ```
/// use rustellar_core::LightCurve;
/// use rustellar_joint::{JointParams, JointPosterior};
/// use rustellar_mcmc::LogProbability;
/// use rustellar_orbit::RvData;
///
/// let time: Vec<f64> = (0..200).map(|i| -0.1 + 0.001 * f64::from(i)).collect();
/// let lc = LightCurve::from_days(time, vec![1.0; 200], vec![1e-3; 200])?;
/// let rv = RvData::new(vec![0.3, 1.1, 2.0, 2.9], vec![10.0, -8.0, 5.0, 9.0], vec![2.0; 4])?;
/// let posterior = JointPosterior::new()
///     .with_light_curve(&lc, 0, None)?
///     .with_velocities(rv, true)?;
/// assert_eq!(posterior.coordinates().len(), 13);
/// let truth = JointParams {
///     mid_time: 0.0,
///     period: 3.0,
///     eccentricity: 0.1,
///     argument_of_periastron: 1.0,
///     radius_ratio: 0.1,
///     semi_major_axis: 10.0,
///     impact_parameter: 0.3,
///     limb_darkening: vec![(0.4, 0.3)],
///     baselines: vec![1.0],
///     semi_amplitude: 12.0,
///     offsets: vec![0.0],
///     jitters: vec![1.0],
///     trend: 0.0,
///     ..JointParams::default()
/// };
/// let x = posterior.point(&truth)?;
/// assert!(posterior.log_probability(&x).is_finite());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Default)]
pub struct JointPosterior {
    curves: Vec<Curve>,
    velocities: Vec<Velocities>,
    astrometry: Option<AstrometricLikelihood>,
    trend: bool,
    circular: bool,
    reference: Option<f64>,
    /// Every coordinate of the model, with its value where held fixed.
    held: Vec<(Coordinate, f64)>,
    priors: Vec<(Coordinate, Prior)>,
    density: Option<(f64, f64)>,
    /// The coordinates sampled, kept in step with the set-up.
    sampled: Vec<Coordinate>,
}

impl JointPosterior {
    /// A posterior with no data yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// A light curve in limb-darkening `band` (bands are numbered from 0
    /// with none skipped), its model averaged over `exposure` if given.
    ///
    /// # Errors
    ///
    /// [`JointError::Band`] for a band more than one past the highest so
    /// far, [`JointError::Inclination`] with astrometry.
    pub fn with_light_curve(
        mut self,
        lc: &LightCurve,
        band: usize,
        exposure: Option<Exposure>,
    ) -> Result<Self, JointError> {
        if band > self.bands() {
            return Err(JointError::Band);
        }
        if self.astrometry.is_some() {
            return Err(JointError::Inclination);
        }
        let times = lc.time().to_vec();
        let model = match exposure {
            Some(e) => TransitModel::with_exposure(times, e),
            None => TransitModel::new(times),
        };
        let norm = -lc
            .flux_err()
            .iter()
            .map(|s| (TAU.sqrt() * s).ln())
            .sum::<f64>();
        self.curves.push(Curve {
            model,
            flux: lc.flux().to_vec(),
            weight: lc.flux_err().iter().map(|s| s.recip()).collect(),
            band,
            norm,
        });
        self.update();
        Ok(self)
    }

    /// A velocity dataset, with its own offset and, if `jitter`, its own
    /// jitter. Its times are in days on the light curves' time scale.
    ///
    /// # Errors
    ///
    /// None at present; the result leaves room for checks.
    pub fn with_velocities(mut self, data: RvData, jitter: bool) -> Result<Self, JointError> {
        self.velocities.push(Velocities { data, jitter });
        self.update();
        Ok(self)
    }

    /// The star's astrometry, its times in days on the velocities' time
    /// scale; it replaces any given before. From
    /// [`AstrometricPeriodogram::likelihood`](rustellar_orbit::AstrometricPeriodogram::likelihood),
    /// which sets the background (offsets, proper motion, parallax).
    ///
    /// # Errors
    ///
    /// [`JointError::Inclination`] with light curves.
    pub fn with_astrometry(
        mut self,
        likelihood: AstrometricLikelihood,
    ) -> Result<Self, JointError> {
        if !self.curves.is_empty() {
            return Err(JointError::Inclination);
        }
        self.astrometry = Some(likelihood);
        self.update();
        Ok(self)
    }

    /// A linear trend in the velocities, about the reference time.
    #[must_use]
    pub fn with_trend(mut self) -> Self {
        self.trend = true;
        self.update();
        self
    }

    /// The reference time of the trend, in days (by default the mean
    /// velocity time).
    ///
    /// # Errors
    ///
    /// [`JointError::NotFinite`] unless finite.
    pub fn with_reference_time(mut self, t: f64) -> Result<Self, JointError> {
        if !t.is_finite() {
            return Err(JointError::NotFinite);
        }
        self.reference = Some(t);
        Ok(self)
    }

    /// A circular orbit: the eccentricity held at 0.
    #[must_use]
    pub fn circular(mut self) -> Self {
        self.circular = true;
        self.update();
        self
    }

    /// `coordinate` held at `value` rather than sampled.
    ///
    /// # Errors
    ///
    /// [`JointError::Coordinate`] if the model has no such coordinate,
    /// [`JointError::NotFinite`] unless `value` is finite.
    pub fn with_fixed(mut self, coordinate: Coordinate, value: f64) -> Result<Self, JointError> {
        if !value.is_finite() {
            return Err(JointError::NotFinite);
        }
        if !self.all().contains(&coordinate) {
            return Err(JointError::Coordinate);
        }
        self.held.retain(|(c, _)| *c != coordinate);
        self.held.push((coordinate, value));
        self.update();
        Ok(self)
    }

    /// A prior on `coordinate`, on top of its range.
    ///
    /// # Errors
    ///
    /// [`JointError::Coordinate`] unless the coordinate is sampled.
    pub fn with_prior(mut self, coordinate: Coordinate, prior: Prior) -> Result<Self, JointError> {
        if !self.sampled.contains(&coordinate) {
            return Err(JointError::Coordinate);
        }
        self.priors.retain(|(c, _)| *c != coordinate);
        self.priors.push((coordinate, prior));
        Ok(self)
    }

    /// A normal prior on the star's density, `3 pi (a / R*)^3 / (G P^2)`,
    /// in g/cm^3: `mean` with standard deviation `sd`.
    ///
    /// # Errors
    ///
    /// [`JointError::Prior`] unless both are finite and `sd` is above
    /// zero.
    pub fn with_stellar_density(mut self, mean: f64, sd: f64) -> Result<Self, JointError> {
        if !(mean.is_finite() && sd.is_finite() && sd > 0.0) {
            return Err(JointError::Prior);
        }
        self.density = Some((mean, sd));
        Ok(self)
    }

    fn bands(&self) -> usize {
        self.curves.iter().map(|c| c.band + 1).max().unwrap_or(0)
    }

    /// Every coordinate of the model, sampled or held, in order.
    fn all(&self) -> Vec<Coordinate> {
        let mut out = vec![Coordinate::MidTime, Coordinate::Period];
        if !self.circular {
            out.extend([Coordinate::SqrtECosW, Coordinate::SqrtESinW]);
        }
        if !self.curves.is_empty() {
            out.extend([
                Coordinate::RadiusRatio,
                Coordinate::SemiMajorAxis,
                Coordinate::ImpactParameter,
            ]);
            for b in 0..self.bands() {
                out.extend([Coordinate::Q1(b), Coordinate::Q2(b)]);
            }
            out.extend((0..self.curves.len()).map(Coordinate::Baseline));
        }
        if !self.velocities.is_empty() {
            out.push(Coordinate::SemiAmplitude);
            out.extend((0..self.velocities.len()).map(Coordinate::Offset));
            for (j, v) in self.velocities.iter().enumerate() {
                if v.jitter {
                    out.push(Coordinate::Jitter(j));
                }
            }
            if self.trend {
                out.push(Coordinate::Trend);
            }
        }
        if self.astrometry.is_some() {
            out.extend([
                Coordinate::AstrometricSemiMajorAxis,
                Coordinate::CosInclination,
                Coordinate::AscendingNode,
            ]);
        }
        out
    }

    fn update(&mut self) {
        let all = self.all();
        self.held.retain(|(c, _)| all.contains(c));
        self.priors.retain(|(c, _)| all.contains(c));
        self.sampled = all
            .into_iter()
            .filter(|c| !self.held.iter().any(|(h, _)| h == c))
            .collect();
    }

    /// The coordinates sampled, in order.
    #[must_use]
    pub fn coordinates(&self) -> &[Coordinate] {
        &self.sampled
    }

    /// The reference time of the trend.
    #[must_use]
    pub fn reference_time(&self) -> f64 {
        self.reference.unwrap_or_else(|| {
            let (sum, n) = self
                .velocities
                .iter()
                .flat_map(|v| v.data.time())
                .fold((0.0, 0.0), |(s, n), &t| (s + t, n + 1.0));
            if n > 0.0 { sum / n } else { 0.0 }
        })
    }

    /// The value of `c` in `p`.
    fn value_of(c: Coordinate, p: &JointParams) -> f64 {
        let root = p.eccentricity.sqrt();
        match c {
            Coordinate::MidTime => p.mid_time,
            Coordinate::Period => p.period,
            Coordinate::SqrtECosW => root * p.argument_of_periastron.cos(),
            Coordinate::SqrtESinW => root * p.argument_of_periastron.sin(),
            Coordinate::RadiusRatio => p.radius_ratio,
            Coordinate::SemiMajorAxis => p.semi_major_axis,
            Coordinate::ImpactParameter => p.impact_parameter,
            Coordinate::Q1(b) => p.limb_darkening.get(b).map_or(f64::NAN, |q| q.0),
            Coordinate::Q2(b) => p.limb_darkening.get(b).map_or(f64::NAN, |q| q.1),
            Coordinate::Baseline(i) => p.baselines.get(i).copied().unwrap_or(f64::NAN),
            Coordinate::SemiAmplitude => p.semi_amplitude,
            Coordinate::Offset(j) => p.offsets.get(j).copied().unwrap_or(f64::NAN),
            Coordinate::Jitter(j) => p.jitters.get(j).copied().unwrap_or(f64::NAN),
            Coordinate::Trend => p.trend,
            Coordinate::AstrometricSemiMajorAxis => p.astrometric_semi_major_axis,
            Coordinate::CosInclination => p.cos_inclination,
            Coordinate::AscendingNode => p.ascending_node,
        }
    }

    /// The point of the sampled coordinates for `params`.
    ///
    /// # Errors
    ///
    /// [`JointError::Lengths`] if `params` has too few bands, baselines,
    /// offsets or jitters for the data.
    pub fn point(&self, params: &JointParams) -> Result<Vec<f64>, JointError> {
        let x: Vec<f64> = self
            .sampled
            .iter()
            .map(|&c| Self::value_of(c, params))
            .collect();
        if x.iter().any(|v| v.is_nan()) {
            return Err(JointError::Lengths);
        }
        Ok(x)
    }

    /// Every parameter at `x`, or `None` outside the coordinates' ranges or
    /// where no orbit has them (the planet inside the star at periastron, or
    /// an impact parameter no inclination gives).
    #[must_use]
    pub fn params_at(&self, x: &[f64]) -> Option<JointParams> {
        if x.len() != self.sampled.len() {
            return None;
        }
        let bands = self.bands();
        let mut p = JointParams {
            mid_time: 0.0,
            period: 0.0,
            eccentricity: 0.0,
            argument_of_periastron: PI / 2.0,
            radius_ratio: 0.0,
            semi_major_axis: 0.0,
            impact_parameter: 0.0,
            limb_darkening: vec![(0.0, 0.0); bands],
            baselines: vec![0.0; self.curves.len()],
            semi_amplitude: 0.0,
            offsets: vec![0.0; self.velocities.len()],
            jitters: vec![0.0; self.velocities.len()],
            trend: 0.0,
            astrometric_semi_major_axis: 0.0,
            cos_inclination: 0.0,
            ascending_node: 0.0,
        };
        let (mut sc, mut ss) = (0.0, 0.0);
        let held = self.held.iter().copied();
        for (c, v) in self
            .sampled
            .iter()
            .copied()
            .zip(x.iter().copied())
            .chain(held)
        {
            if !v.is_finite() {
                return None;
            }
            match c {
                Coordinate::MidTime => p.mid_time = v,
                Coordinate::Period => p.period = v,
                Coordinate::SqrtECosW => sc = v,
                Coordinate::SqrtESinW => ss = v,
                Coordinate::RadiusRatio => p.radius_ratio = v,
                Coordinate::SemiMajorAxis => p.semi_major_axis = v,
                Coordinate::ImpactParameter => p.impact_parameter = v,
                Coordinate::Q1(b) => p.limb_darkening[b].0 = v,
                Coordinate::Q2(b) => p.limb_darkening[b].1 = v,
                Coordinate::Baseline(i) => p.baselines[i] = v,
                Coordinate::SemiAmplitude => p.semi_amplitude = v,
                Coordinate::Offset(j) => p.offsets[j] = v,
                Coordinate::Jitter(j) => p.jitters[j] = v,
                Coordinate::Trend => p.trend = v,
                Coordinate::AstrometricSemiMajorAxis => p.astrometric_semi_major_axis = v,
                Coordinate::CosInclination => p.cos_inclination = v,
                Coordinate::AscendingNode => p.ascending_node = v.rem_euclid(TAU),
            }
        }
        if !self.circular {
            p.eccentricity = sc.mul_add(sc, ss * ss);
            if p.eccentricity > 0.0 {
                p.argument_of_periastron = ss.atan2(sc);
            }
        }
        if !(p.period > 0.0 && p.eccentricity < 1.0) {
            return None;
        }
        if !self.curves.is_empty() {
            let (k, a, b) = (p.radius_ratio, p.semi_major_axis, p.impact_parameter);
            let ok = k > 0.0
                && k < 1.0
                && a > 1.0
                && (0.0..1.0 + k).contains(&b)
                && a * (1.0 - p.eccentricity) > 1.0
                && p.limb_darkening
                    .iter()
                    .all(|&(q1, q2)| (0.0..=1.0).contains(&q1) && (0.0..=1.0).contains(&q2))
                && p.baselines.iter().all(|&f| f > 0.0)
                && self.inclined(&p);
            if !ok {
                return None;
            }
        }
        if !self.velocities.is_empty()
            && !(p.semi_amplitude >= 0.0 && p.jitters.iter().all(|&s| s >= 0.0))
        {
            return None;
        }
        if self.astrometry.is_some()
            && !(p.astrometric_semi_major_axis > 0.0 && (-1.0..=1.0).contains(&p.cos_inclination))
        {
            return None;
        }
        Some(p)
    }

    /// Whether an inclination gives the impact parameter at conjunction
    /// (`cos i < 1`, Winn 2010, eq. 7), as the transit's parameters check.
    fn inclined(&self, p: &JointParams) -> bool {
        let (e, w) = if self.circular {
            (0.0, 0.0)
        } else {
            (p.eccentricity, p.argument_of_periastron)
        };
        let cos_i = p.impact_parameter / p.semi_major_axis * e.mul_add(w.sin(), 1.0)
            / ((1.0 - e) * (1.0 + e));
        cos_i < 1.0
    }

    /// The transit's parameters in `band`, or `None` where no orbit has
    /// them.
    fn transit(&self, p: &JointParams, band: usize) -> Option<TransitParams> {
        let (q1, q2) = p.limb_darkening[band];
        let r = q1.sqrt();
        let ld = LimbDarkening::quadratic(2.0 * r * q2, r * 2.0f64.mul_add(-q2, 1.0)).ok()?;
        let params = TransitParams::new(
            Epoch::from_days(p.mid_time).ok()?,
            TimeDelta::from_days(p.period).ok()?,
            RadiusRatio::new(p.radius_ratio).ok()?,
            ScaledSemiMajorAxis::new(p.semi_major_axis).ok()?,
            ImpactParameter::new(p.impact_parameter).ok()?,
            ld,
        )
        .ok()?;
        if self.circular {
            Some(params)
        } else {
            params
                .with_eccentricity(p.eccentricity, p.argument_of_periastron.to_degrees())
                .ok()
        }
    }

    /// The log-likelihood of each dataset at `x`, or `None` outside the
    /// support.
    #[must_use]
    pub fn log_likelihoods(&self, x: &[f64]) -> Option<LogLikelihoods> {
        let p = self.params_at(x)?;
        Some(self.likelihoods(&p))
    }

    fn likelihoods(&self, p: &JointParams) -> LogLikelihoods {
        let transits: Vec<Option<TransitParams>> =
            (0..self.bands()).map(|b| self.transit(p, b)).collect();
        let light_curves = self
            .curves
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let Some(params) = transits[c.band] else {
                    return f64::NEG_INFINITY;
                };
                let base = p.baselines[i];
                BUFFER.with_borrow_mut(|model| {
                    model.resize(c.flux.len(), 0.0);
                    if c.model.light_curve_into(params, model).is_err() {
                        return f64::NEG_INFINITY;
                    }
                    let chi2: f64 = model
                        .iter()
                        .zip(&c.flux)
                        .zip(&c.weight)
                        .map(|((m, f), w)| {
                            let r = base.mul_add(*m, -f) * w;
                            r * r
                        })
                        .sum();
                    (-0.5f64).mul_add(chi2, c.norm)
                })
            })
            .collect();
        let velocities = if self.velocities.is_empty() {
            Vec::new()
        } else {
            let orbit = Orbit::new(
                p.period,
                p.semi_amplitude,
                p.eccentricity,
                p.argument_of_periastron,
                p.mid_time,
            );
            let reference = self.reference_time();
            self.velocities
                .iter()
                .enumerate()
                .map(|(j, v)| {
                    let Ok(orbit) = &orbit else {
                        return f64::NEG_INFINITY;
                    };
                    let s2 = if v.jitter {
                        p.jitters[j] * p.jitters[j]
                    } else {
                        0.0
                    };
                    let d = &v.data;
                    let mut sum = 0.0;
                    for ((&t, &y), &e) in d.time().iter().zip(d.velocity()).zip(d.error()) {
                        let model = p
                            .trend
                            .mul_add(t - reference, orbit.velocity(t) + p.offsets[j]);
                        let var = e.mul_add(e, s2);
                        let r = y - model;
                        sum += r * r / var + (TAU * var).ln();
                    }
                    -0.5 * sum
                })
                .collect()
        };
        let astrometry = self.astrometry.as_ref().map(|likelihood| {
            // The time of periastron from conjunction (any K will do).
            let orbit = Orbit::new(
                p.period,
                1.0,
                p.eccentricity,
                p.argument_of_periastron,
                p.mid_time,
            )
            .and_then(|o| {
                AstrometricOrbit::from_campbell(
                    p.period,
                    p.eccentricity,
                    o.time_of_periastron(),
                    p.astrometric_semi_major_axis,
                    p.cos_inclination.acos(),
                    p.argument_of_periastron,
                    p.ascending_node,
                )
            });
            orbit.map_or(f64::NEG_INFINITY, |o| likelihood.log_likelihood(&o))
        });
        LogLikelihoods {
            light_curves,
            velocities,
            astrometry,
        }
    }

    /// The star's density in g/cm^3 at `x`, from `a / R*` and the period.
    #[must_use]
    pub fn stellar_density(&self, x: &[f64]) -> Option<f64> {
        let p = self.params_at(x)?;
        Some(density(&p))
    }

    /// The orbit's inclination at `x`, in degrees: the astrometry's, from 0
    /// to 180, or the transit's, from `cos i = (b / a) (1 + e sin w) /
    /// (1 - e^2)`. `None` with neither.
    #[must_use]
    pub fn inclination(&self, x: &[f64]) -> Option<f64> {
        let p = self.params_at(x)?;
        if self.astrometry.is_some() {
            return Some(p.cos_inclination.acos().to_degrees());
        }
        if self.curves.is_empty() {
            return None;
        }
        let e = p.eccentricity;
        let cos_i = p.impact_parameter / p.semi_major_axis
            * e.mul_add(p.argument_of_periastron.sin(), 1.0)
            / ((1.0 - e) * (1.0 + e));
        Some(cos_i.acos().to_degrees())
    }

    /// The planet's mass at `x` in Earth masses, for a star of
    /// `stellar_mass` solar masses and velocities in m/s: the root of
    /// `(m sin i)^3 / (M + m)^2 = P K^3 (1 - e^2)^(3/2) / (2 pi G)`, with
    /// the nominal `GM` of the Sun and Earth. `None` without light curves
    /// or astrometry (no inclination) or without velocities, or for a
    /// stellar mass that is not positive.
    #[must_use]
    pub fn planet_mass(&self, x: &[f64], stellar_mass: f64) -> Option<f64> {
        if (self.curves.is_empty() && self.astrometry.is_none())
            || self.velocities.is_empty()
            || stellar_mass.is_nan()
            || stellar_mass <= 0.0
        {
            return None;
        }
        let p = self.params_at(x)?;
        let sin_i = self.inclination(x)?.to_radians().sin();
        let e = p.eccentricity;
        let one_less = (1.0 - e) * (1.0 + e);
        // In GM units (m^3 s^-2): mu_p^3 sin^3 i / (mu_* + mu_p)^2 = f.
        let f = p.period * SECONDS_PER_DAY * p.semi_amplitude.powi(3) * one_less * one_less.sqrt()
            / TAU;
        let star = stellar_mass * GM_SUN;
        let s3 = sin_i.powi(3);
        let mut mu = (f * star * star / s3).cbrt();
        for _ in 0..50 {
            let g = mu.powi(3).mul_add(s3, -f * (star + mu).powi(2));
            let dg = (3.0 * mu * mu).mul_add(s3, -2.0 * f * (star + mu));
            let step = g / dg;
            mu -= step;
            if step.abs() <= 1e-15 * mu.abs() {
                break;
            }
        }
        Some(mu / GM_EARTH)
    }

    /// The parallax at `x` from the orbit alone, in the astrometry's units:
    /// the astrometric semi-major axis over the star's in AU, `a sin i = K
    /// P sqrt(1 - e^2) / (2 pi)` (`K` in m/s). For a companion that gives
    /// no light, so the photocentre is the star; to compare with the
    /// astrometry's own parallax. `None` without velocities and astrometry,
    /// or seen face-on.
    #[must_use]
    pub fn orbital_parallax(&self, x: &[f64]) -> Option<f64> {
        if self.velocities.is_empty() || self.astrometry.is_none() {
            return None;
        }
        let p = self.params_at(x)?;
        let c = p.cos_inclination;
        let sin_i = ((1.0 - c) * (1.0 + c)).sqrt();
        if sin_i == 0.0 {
            return None;
        }
        let e = p.eccentricity;
        let root = ((1.0 - e) * (1.0 + e)).sqrt();
        let a_sin_i = p.semi_amplitude * p.period * SECONDS_PER_DAY * root / TAU;
        Some(p.astrometric_semi_major_axis * AU * sin_i / a_sin_i)
    }

    /// `walkers` starting points about `centre`, each coordinate spread
    /// normally by its `scale`, every one inside the support; where too few
    /// land inside, the spread is narrowed tenfold, up to six times.
    ///
    /// # Errors
    ///
    /// [`JointError::Lengths`] unless `centre` and `scale` have one value
    /// per coordinate; [`JointError::Walkers`] if even the narrowest spread
    /// leaves too few inside.
    pub fn walkers(
        &self,
        centre: &[f64],
        scale: &[f64],
        walkers: usize,
        seed: u64,
    ) -> Result<Vec<Vec<f64>>, JointError> {
        let n = self.sampled.len();
        if centre.len() != n || scale.len() != n {
            return Err(JointError::Lengths);
        }
        let mut rng = crate::rng::Rng::new(seed);
        let mut factor = 1.0;
        for _ in 0..7 {
            let mut out = Vec::with_capacity(walkers);
            for _ in 0..100 * walkers {
                let x: Vec<f64> = centre
                    .iter()
                    .zip(scale)
                    .map(|(c, s)| (factor * s).mul_add(rng.normal(), *c))
                    .collect();
                if self.log_probability(&x).is_finite() {
                    out.push(x);
                    if out.len() == walkers {
                        return Ok(out);
                    }
                }
            }
            factor *= 0.1;
        }
        Err(JointError::Walkers)
    }
}

fn density(p: &JointParams) -> f64 {
    let period = p.period * SECONDS_PER_DAY;
    3.0 * PI * p.semi_major_axis.powi(3) / (G * period * period) / 1000.0
}

impl LogProbability for JointPosterior {
    fn log_probability(&self, x: &[f64]) -> f64 {
        let Some(p) = self.params_at(x) else {
            return f64::NEG_INFINITY;
        };
        let mut lp = 0.0;
        for (c, prior) in &self.priors {
            if let Some(i) = self.sampled.iter().position(|s| s == c) {
                lp += prior.log_density(x[i]);
            }
        }
        if let Some((mean, sd)) = self.density {
            let z = (density(&p) - mean) / sd;
            lp -= 0.5 * z * z;
        }
        if lp == f64::NEG_INFINITY {
            return lp;
        }
        let total = self.likelihoods(&p).total();
        if total.is_nan() {
            return f64::NEG_INFINITY;
        }
        lp + total
    }
}

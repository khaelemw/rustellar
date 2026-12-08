//! Astrometric orbits: the star's (or photocentre's) wobble on the sky
//! from two-dimensional positions or one-dimensional along-scan
//! measurements, as Thiele-Innes constants over a linear astrometric
//! background; a periodogram over period, eccentricity and time of
//! periastron; the linear fit at one trial with its covariance; and Campbell
//! elements from the Thiele-Innes constants.

use std::f64::consts::{PI, TAU};
use std::num::NonZeroUsize;
use std::thread;

use crate::error::OrbitError;
use crate::grouped::{Grouped, MAX_P};
use crate::kepler::Kepler;
use crate::lanes;
use crate::lm::{Householder, covariance, dot};

mod fap;
mod jitter;

pub use fap::Noise;
pub use jitter::JitterEstimate;

/// How the star moves apart from its orbit: a polynomial in time from the
/// reference time, of degree 0 to 3.
///
/// New variants may be added in minor releases, so a `match` on this type
/// needs a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Motion {
    /// A fixed position: the two offsets.
    Static,
    /// The offsets and a proper motion.
    #[default]
    Linear,
    /// The offsets, a proper motion and a constant acceleration (`x =
    /// x0 + mu tau + g tau^2 / 2`, `tau` the time from the reference time).
    Accelerated,
    /// The offsets, a proper motion, an acceleration and a constant jerk,
    /// the acceleration's rate (`x = x0 + mu tau + g tau^2 / 2 + j tau^3 /
    /// 6`). Models shifted by constants (`(tau^2 - c^2) / 2`, `(tau^2 -
    /// c^2) tau / 6`), chosen to decorrelate the terms, span the same
    /// columns: the fit and `chi^2` are the same, with the offsets and
    /// proper motion shifted.
    Jerk,
}

impl Motion {
    const fn columns(self) -> usize {
        match self {
            Self::Static => 2,
            Self::Linear => 4,
            Self::Accelerated => 6,
            Self::Jerk => 8,
        }
    }
}

/// One linear parameter of an astrometric fit. `Ra` is along right
/// ascension times the cosine of the declination, `Dec` along declination.
///
/// New variants may be added in minor releases, so a `match` on this type
/// needs a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AstrometricParameter {
    /// The offset in right ascension at the reference time.
    RaOffset,
    /// The offset in declination at the reference time.
    DecOffset,
    /// The proper motion in right ascension.
    RaProperMotion,
    /// The proper motion in declination.
    DecProperMotion,
    /// The acceleration in right ascension.
    RaAcceleration,
    /// The acceleration in declination.
    DecAcceleration,
    /// The jerk (the acceleration's rate) in right ascension.
    RaJerk,
    /// The jerk in declination.
    DecJerk,
    /// The parallax, in the units of the data per unit parallax factor.
    Parallax,
    /// The Thiele-Innes constant `A`.
    A,
    /// The Thiele-Innes constant `B`.
    B,
    /// The Thiele-Innes constant `F`.
    F,
    /// The Thiele-Innes constant `G`.
    G,
    /// The Thiele-Innes constant `A` of the known orbit of this index (see
    /// [`AstrometricPeriodogram::with_known_orbits`]).
    KnownA(usize),
    /// The Thiele-Innes constant `B` of a known orbit.
    KnownB(usize),
    /// The Thiele-Innes constant `F` of a known orbit.
    KnownF(usize),
    /// The Thiele-Innes constant `G` of a known orbit.
    KnownG(usize),
}

/// Astrometric measurements: two-dimensional positions, or one-dimensional
/// measurements along a scan direction, with optional parallax factors and
/// an optional jitter.
///
/// Units are the caller's: any angle unit for the positions (the same for
/// both coordinates and every derived size), any time unit for the times
/// (the same for periods).
#[derive(Debug, Clone, PartialEq)]
pub struct Astrometry {
    time: Vec<f64>,
    /// Per whitened row: its epoch, and the coefficients `u`, `v` by which a
    /// model's (ra, dec) at that epoch enters it.
    rows: Vec<(usize, f64, f64)>,
    /// The whitened measurement of each row.
    y: Vec<f64>,
    parallax: Option<Parallax>,
    /// The log of the whitening's determinant: minus half the log of the
    /// covariance's.
    log_whitening: f64,
    /// The standard deviation added in quadrature to every measurement's
    /// error (to both coordinates' for positions).
    jitter: f64,
    /// The measurements as given, for a background removed before
    /// whitening.
    raw: Raw,
}

/// Parallax factors: the displacement per unit parallax at each epoch.
#[derive(Debug, Clone, PartialEq)]
enum Parallax {
    /// In right ascension and declination.
    Sky(Vec<f64>, Vec<f64>),
    /// Along each measurement's scan direction.
    AlongScan(Vec<f64>),
}

/// Astrometric measurements as given, with their errors before any jitter.
#[derive(Debug, Clone, PartialEq)]
enum Raw {
    Positions {
        ra: Vec<f64>,
        dec: Vec<f64>,
        ra_error: Vec<f64>,
        dec_error: Vec<f64>,
        correlation: Option<Vec<f64>>,
    },
    AlongScan {
        abscissa: Vec<f64>,
        error: Vec<f64>,
        /// The scan angle's sine and cosine.
        direction: Vec<(f64, f64)>,
    },
}

/// `a + b` exactly as a sum of two doubles (Knuth's two-sum).
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

/// A double-double accumulator: `hi + lo`.
#[derive(Debug, Clone, Copy, Default)]
struct Exact {
    hi: f64,
    lo: f64,
}

impl Exact {
    /// Adds `a b`, the product split exactly by a fused multiply-add.
    fn add_product(&mut self, a: f64, b: f64) {
        let p = a * b;
        let e = a.mul_add(b, -p);
        let (s, t) = two_sum(self.hi, p);
        self.hi = s;
        self.lo += t + e;
    }

    fn value(self) -> f64 {
        self.hi + self.lo
    }
}

/// A sum carried in double-double.
fn compensated(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut total = Exact::default();
    for v in values {
        total.add_product(v, 1.0);
    }
    total.value()
}

fn finite(values: &[f64]) -> Result<(), OrbitError> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(OrbitError::NotFinite)
    }
}

fn positive(values: &[f64]) -> Result<(), OrbitError> {
    if values.iter().all(|&v| v.is_finite() && v > 0.0) {
        Ok(())
    } else {
        Err(OrbitError::Errors)
    }
}

impl Astrometry {
    /// Two-dimensional positions: offsets in right ascension (times the
    /// cosine of the declination) and declination, their standard errors,
    /// and optionally each epoch's correlation between the two.
    ///
    /// # Errors
    ///
    /// [`OrbitError::NoData`] with no epochs, [`OrbitError::Lengths`] for
    /// lengths that differ, [`OrbitError::NotFinite`] for a value that is
    /// not finite, [`OrbitError::Errors`] for an error that is not positive,
    /// [`OrbitError::Correlation`] for a correlation outside `(-1, 1)`.
    pub fn positions(
        time: Vec<f64>,
        ra: &[f64],
        dec: &[f64],
        ra_error: &[f64],
        dec_error: &[f64],
        correlation: Option<&[f64]>,
    ) -> Result<Self, OrbitError> {
        let n = time.len();
        if n == 0 {
            return Err(OrbitError::NoData);
        }
        if [ra.len(), dec.len(), ra_error.len(), dec_error.len()]
            .iter()
            .any(|&l| l != n)
            || correlation.is_some_and(|c| c.len() != n)
        {
            return Err(OrbitError::Lengths);
        }
        finite(&time)?;
        finite(ra)?;
        finite(dec)?;
        positive(ra_error)?;
        positive(dec_error)?;
        if correlation.is_some_and(|c| c.iter().any(|r| r.is_nan() || r.abs() >= 1.0)) {
            return Err(OrbitError::Correlation);
        }
        let mut data = Self {
            time,
            rows: Vec::with_capacity(2 * n),
            y: Vec::with_capacity(2 * n),
            parallax: None,
            log_whitening: 0.0,
            jitter: 0.0,
            raw: Raw::Positions {
                ra: ra.to_vec(),
                dec: dec.to_vec(),
                ra_error: ra_error.to_vec(),
                dec_error: dec_error.to_vec(),
                correlation: correlation.map(<[f64]>::to_vec),
            },
        };
        data.whiten();
        Ok(data)
    }

    /// The whitened rows, measurements and log-determinant from the
    /// measurements as given and the jitter.
    fn whiten(&mut self) {
        let s = self.jitter;
        self.rows.clear();
        self.y.clear();
        match &self.raw {
            Raw::Positions {
                ra,
                dec,
                ra_error,
                dec_error,
                correlation,
            } => {
                let mut log_whitening = Vec::with_capacity(ra.len());
                for i in 0..ra.len() {
                    let (sa, sd) = (ra_error[i].hypot(s), dec_error[i].hypot(s));
                    // The covariance of the two keeps its value: the
                    // correlation falls by the errors' growth.
                    let rho = correlation.as_ref().map_or(0.0, |c| {
                        if s == 0.0 {
                            c[i]
                        } else {
                            c[i] * (ra_error[i] / sa) * (dec_error[i] / sd)
                        }
                    });
                    // The inverse of the covariance's Cholesky factor, row
                    // by row.
                    let root = ((1.0 - rho) * (1.0 + rho)).sqrt();
                    let u1 = 1.0 / sa;
                    let u2 = -rho / (sa * root);
                    let v2 = 1.0 / (sd * root);
                    log_whitening.push((u1 * v2).ln());
                    self.rows.push((i, u1, 0.0));
                    self.y.push(u1 * ra[i]);
                    self.rows.push((i, u2, v2));
                    self.y.push(u2.mul_add(ra[i], v2 * dec[i]));
                }
                self.log_whitening = compensated(log_whitening);
            }
            Raw::AlongScan {
                abscissa,
                error,
                direction,
            } => {
                for i in 0..abscissa.len() {
                    let total = error[i].hypot(s);
                    let (sin, cos) = direction[i];
                    self.rows.push((i, sin / total, cos / total));
                    self.y.push(abscissa[i] / total);
                }
                self.log_whitening = -compensated(error.iter().map(|e| e.hypot(s).ln()));
            }
        }
    }

    /// One-dimensional measurements along scan directions: each the
    /// position projected on the direction at position angle `scan_angle`
    /// (radians, from north through east), so `w = ra sin(psi) + dec
    /// cos(psi)`; with their standard errors.
    ///
    /// # Errors
    ///
    /// As [`Astrometry::positions`].
    pub fn along_scan(
        time: Vec<f64>,
        abscissa: &[f64],
        error: &[f64],
        scan_angle: &[f64],
    ) -> Result<Self, OrbitError> {
        let n = time.len();
        if n == 0 {
            return Err(OrbitError::NoData);
        }
        if abscissa.len() != n || error.len() != n || scan_angle.len() != n {
            return Err(OrbitError::Lengths);
        }
        finite(&time)?;
        finite(abscissa)?;
        finite(scan_angle)?;
        positive(error)?;
        let mut data = Self {
            time,
            rows: Vec::with_capacity(n),
            y: Vec::with_capacity(n),
            parallax: None,
            log_whitening: 0.0,
            jitter: 0.0,
            raw: Raw::AlongScan {
                abscissa: abscissa.to_vec(),
                error: error.to_vec(),
                direction: scan_angle.iter().map(|a| a.sin_cos()).collect(),
            },
        };
        data.whiten();
        Ok(data)
    }

    /// A jitter `s`: a standard deviation added in quadrature to every
    /// measurement's error, for errors that are too small or for noise the
    /// model does not hold. For positions it is added to both coordinates'
    /// errors and their covariance kept, so each epoch's covariance gains
    /// `s^2` times the identity. It replaces any jitter set before (the
    /// errors as given stay as they were); `0` takes the errors as given.
    ///
    /// To estimate it, see [`AstrometricPeriodogram::fit_with_jitter`].
    ///
    /// # Errors
    ///
    /// [`OrbitError::Jitter`] unless finite and not negative.
    pub fn with_jitter(mut self, jitter: f64) -> Result<Self, OrbitError> {
        if !(jitter.is_finite() && jitter >= 0.0) {
            return Err(OrbitError::Jitter);
        }
        self.jitter = jitter;
        self.whiten();
        Ok(self)
    }

    /// The jitter: `0` unless set with [`Astrometry::with_jitter`].
    #[must_use]
    pub const fn jitter(&self) -> f64 {
        self.jitter
    }

    /// Each epoch's parallax factors in right ascension and declination
    /// (the displacement per unit parallax), which adds the parallax to the
    /// linear background. They come from the observer's position, which
    /// this crate leaves to the caller.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Lengths`] unless one per epoch, [`OrbitError::NotFinite`]
    /// for one that is not finite.
    pub fn with_parallax_factors(
        mut self,
        ra: Vec<f64>,
        dec: Vec<f64>,
    ) -> Result<Self, OrbitError> {
        if ra.len() != self.time.len() || dec.len() != self.time.len() {
            return Err(OrbitError::Lengths);
        }
        finite(&ra)?;
        finite(&dec)?;
        self.parallax = Some(Parallax::Sky(ra, dec));
        Ok(self)
    }

    /// Each measurement's parallax factor along its scan direction (the
    /// displacement per unit parallax along the scan), as along-scan
    /// catalogues publish them, which adds the parallax to the linear
    /// background. It enters each measurement as given, the same as factors
    /// `ra = f sin(psi)`, `dec = f cos(psi)` for
    /// [`Astrometry::with_parallax_factors`] but without their rounding. It
    /// replaces any parallax factors set before.
    ///
    /// # Errors
    ///
    /// [`OrbitError::AlongScanOnly`] for two-dimensional positions,
    /// [`OrbitError::Lengths`] unless one per measurement,
    /// [`OrbitError::NotFinite`] for one that is not finite.
    pub fn with_along_scan_parallax_factors(
        mut self,
        factors: Vec<f64>,
    ) -> Result<Self, OrbitError> {
        if !matches!(self.raw, Raw::AlongScan { .. }) {
            return Err(OrbitError::AlongScanOnly);
        }
        if factors.len() != self.time.len() {
            return Err(OrbitError::Lengths);
        }
        finite(&factors)?;
        self.parallax = Some(Parallax::AlongScan(factors));
        Ok(self)
    }

    /// The epochs.
    #[must_use]
    pub fn time(&self) -> &[f64] {
        &self.time
    }

    /// The number of measurements: two per epoch for positions, one for
    /// along-scan.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Never: there is at least one epoch.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

/// An astrometric orbit: period, eccentricity and time of periastron, and
/// the Thiele-Innes constants `A, B, F, G`, so that the offset is
///
/// `ra = B X + G Y`, `dec = A X + F Y`, with `X = cos E - e`,
/// `Y = sqrt(1 - e^2) sin E`
///
/// and `E` the eccentric anomaly. In Campbell elements (semi-major axis
/// `a`, inclination `i`, argument of periastron `w`, ascending node `W`):
///
/// `A = a (cos w cos W - sin w sin W cos i)`,
/// `B = a (cos w sin W + sin w cos W cos i)`,
/// `F = -a (sin w cos W + cos w sin W cos i)`,
/// `G = -a (sin w sin W - cos w cos W cos i)`.
///
/// Astrometry alone cannot tell `(w, W)` from `(w + pi, W + pi)`; this type
/// takes `W` in `[0, pi)`.
///
/// # Examples
///
/// ```
/// use rustellar_orbit::AstrometricOrbit;
///
/// let orbit = AstrometricOrbit::from_campbell(400.0, 0.3, 120.0, 2.5, 1.1, 0.7, 2.0)?;
/// let back = AstrometricOrbit::from_thiele_innes(400.0, 0.3, 120.0, orbit.thiele_innes())?;
/// assert!((back.inclination() - 1.1).abs() < 1e-15);
/// assert!((back.ascending_node() - 2.0).abs() < 1e-15);
/// # Ok::<(), rustellar_orbit::OrbitError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AstrometricOrbit {
    period: f64,
    kepler: Kepler,
    periastron: f64,
    thiele_innes: [f64; 4],
}

/// The Campbell elements `(a, i, w, W)` of Thiele-Innes constants, through
/// `A + G = a (1 + cos i) cos(w + W)`, `B - F = a (1 + cos i) sin(w + W)`,
/// `A - G = a (1 - cos i) cos(w - W)`, `-(B + F) = a (1 - cos i)
/// sin(w - W)`: no cancellation at any inclination.
fn campbell([a, b, f, g]: [f64; 4]) -> [f64; 4] {
    let p = (a + g).hypot(b - f);
    let q = (a - g).hypot(b + f);
    let sum = if p == 0.0 { 0.0 } else { (b - f).atan2(a + g) };
    let difference = if q == 0.0 {
        0.0
    } else {
        (-(b + f)).atan2(a - g)
    };
    let semi = 0.5 * (p + q);
    let inclination = 2.0 * (q / p).sqrt().atan();
    let mut omega = 0.5 * (sum + difference);
    let mut node = 0.5 * (sum - difference);
    // The node in [0, pi); w with it.
    if node < 0.0 {
        node += PI;
        omega += PI;
    } else if node >= PI {
        node -= PI;
        omega -= PI;
    }
    omega = omega.rem_euclid(TAU);
    [semi, inclination, omega, node]
}

impl AstrometricOrbit {
    /// The orbit with Thiele-Innes constants `[A, B, F, G]`.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Period`] for a period that is not finite and positive,
    /// [`OrbitError::Eccentricity`] unless `0 <= e < 1`,
    /// [`OrbitError::NotFinite`] for a time or constant that is not finite.
    pub fn from_thiele_innes(
        period: f64,
        eccentricity: f64,
        time_of_periastron: f64,
        thiele_innes: [f64; 4],
    ) -> Result<Self, OrbitError> {
        if !(period.is_finite() && period > 0.0) {
            return Err(OrbitError::Period);
        }
        let kepler = Kepler::new(eccentricity)?;
        if !time_of_periastron.is_finite() || thiele_innes.iter().any(|v| !v.is_finite()) {
            return Err(OrbitError::NotFinite);
        }
        Ok(Self {
            period,
            kepler,
            periastron: time_of_periastron,
            thiele_innes,
        })
    }

    /// The orbit with semi-major axis `a`, inclination `i`, argument of
    /// periastron `w` and ascending node `W` (radians).
    ///
    /// # Errors
    ///
    /// As [`AstrometricOrbit::from_thiele_innes`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_campbell(
        period: f64,
        eccentricity: f64,
        time_of_periastron: f64,
        semi_major_axis: f64,
        inclination: f64,
        argument_of_periastron: f64,
        ascending_node: f64,
    ) -> Result<Self, OrbitError> {
        let (sw, cw) = argument_of_periastron.sin_cos();
        let (sn, cn) = ascending_node.sin_cos();
        let ci = inclination.cos();
        let a = semi_major_axis;
        let constants = [
            a * (cw * cn - sw * sn * ci),
            a * (cw * sn + sw * cn * ci),
            -a * (sw * cn + cw * sn * ci),
            -a * (sw * sn - cw * cn * ci),
        ];
        Self::from_thiele_innes(period, eccentricity, time_of_periastron, constants)
    }

    /// The period.
    #[must_use]
    pub const fn period(&self) -> f64 {
        self.period
    }

    /// The eccentricity.
    #[must_use]
    pub const fn eccentricity(&self) -> f64 {
        self.kepler.eccentricity()
    }

    /// The time of periastron passage.
    #[must_use]
    pub const fn time_of_periastron(&self) -> f64 {
        self.periastron
    }

    /// The Thiele-Innes constants `[A, B, F, G]`.
    #[must_use]
    pub const fn thiele_innes(&self) -> [f64; 4] {
        self.thiele_innes
    }

    /// The semi-major axis.
    #[must_use]
    pub fn semi_major_axis(&self) -> f64 {
        campbell(self.thiele_innes)[0]
    }

    /// The inclination, in `[0, pi]`.
    #[must_use]
    pub fn inclination(&self) -> f64 {
        campbell(self.thiele_innes)[1]
    }

    /// The argument of periastron, in `[0, 2 pi)`.
    #[must_use]
    pub fn argument_of_periastron(&self) -> f64 {
        campbell(self.thiele_innes)[2]
    }

    /// The longitude of the ascending node, in `[0, pi)`.
    #[must_use]
    pub fn ascending_node(&self) -> f64 {
        campbell(self.thiele_innes)[3]
    }

    /// The offset `(ra, dec)` at time `t`.
    #[must_use]
    pub fn offset(&self, t: f64) -> (f64, f64) {
        let (x, y) = elliptic(&self.kepler, self.period, self.periastron, t);
        let [a, b, f, g] = self.thiele_innes;
        (b.mul_add(x, g * y), a.mul_add(x, f * y))
    }
}

/// `X = cos E - e` and `Y = sqrt(1 - e^2) sin E` at time `t`, the first as
/// `(1 - e) - (1 - cos E)`: no cancellation near periastron.
fn elliptic(kepler: &Kepler, period: f64, periastron: f64, t: f64) -> (f64, f64) {
    let d = t - periastron;
    let rest = (-(d / period).round()).mul_add(period, d);
    let a = kepler.anomalies(TAU * (rest / period));
    (
        kepler.one_less() - a.one_less_cos(),
        kepler.root() * a.sin_eccentric(),
    )
}

/// The periodogram's grid in eccentricity and time of periastron.
#[derive(Debug, Clone, PartialEq)]
struct Grid {
    eccentricities: Vec<f64>,
    phases: usize,
}

/// A periodogram of astrometric orbits: at each trial period, eccentricity
/// and time of periastron the orbit's four Thiele-Innes constants and the
/// linear background are fitted exactly, and the trial scores the fall in
/// `chi^2` from the background alone.
///
/// The background's QR is computed once; each trial projects the four
/// orbit columns out of it and sums the squares of the residual's
/// components along them, so the fall in `chi^2` is computed directly, not
/// as a difference of two `chi^2`: as accurate for a faint orbit as for a
/// strong one. A trial costs `O(n p)` for `p` background parameters.
///
/// For a circular orbit the time of periastron is absorbed in the
/// Thiele-Innes constants, so circular trials need one per period.
///
/// # Examples
///
/// ```
/// use std::num::NonZeroUsize;
/// use rustellar_orbit::{AstrometricOrbit, AstrometricPeriodogram, Astrometry};
///
/// let orbit = AstrometricOrbit::from_campbell(300.0, 0.0, 50.0, 1.0, 0.9, 0.0, 1.2)?;
/// let time: Vec<f64> = (0..60).map(|i| 17.3 * f64::from(i)).collect();
/// let (ra, dec): (Vec<f64>, Vec<f64>) = time
///     .iter()
///     .map(|&t| {
///         let (x, y) = orbit.offset(t);
///         (x + 3.0 + 0.002 * t, y - 1.0)
///     })
///     .unzip();
/// let data = Astrometry::positions(time, &ra, &dec, &[0.1; 60], &[0.1; 60], None)?;
/// let search = AstrometricPeriodogram::new(data)?;
/// let periods = search.periods(50.0, 2000.0, 5.0)?;
/// let result = search.run(&periods, NonZeroUsize::MIN)?;
/// let best = result.periods()[result.best()];
/// assert!((best - 300.0).abs() < 10.0);
/// # Ok::<(), rustellar_orbit::OrbitError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct AstrometricPeriodogram {
    data: Astrometry,
    motion: Motion,
    /// Orbits of given shape whose Thiele-Innes constants join the
    /// background.
    known: Vec<Known>,
    reference: f64,
    grid: Grid,
    /// Epochs within this time of the one before form a group in `run`.
    max_gap: Option<f64>,
}

/// An orbit of given period, eccentricity and time of periastron in the
/// background, with each epoch's `(X, Y)`.
#[derive(Debug, Clone, PartialEq)]
struct Known {
    period: f64,
    kepler: Kepler,
    periastron: f64,
    xy: Vec<(f64, f64)>,
}

/// The background's QR and what follows from it, shared by every trial.
#[derive(Debug, Clone, PartialEq)]
struct Setup {
    /// Per epoch, the whitened background design's QR.
    background: Householder,
    p: usize,
    /// The residual of the background fit in `Q`'s coordinates, rows `p..`.
    residual: Vec<f64>,
    chi_squared: f64,
}

/// Scratch for the grouped scan: mean anomalies and `cos E`, `sin E` for
/// every phase and group, and the exact trial's columns and residual.
struct GroupScratch {
    mean: Vec<f64>,
    cos: Vec<f64>,
    sin: Vec<f64>,
    columns: Vec<f64>,
    r: Vec<f64>,
}

impl GroupScratch {
    fn new(m: usize) -> Self {
        Self {
            mean: Vec::new(),
            cos: Vec::new(),
            sin: Vec::new(),
            columns: vec![0.0; 4 * m],
            r: Vec::with_capacity(m),
        }
    }
}

/// The pivots below this fraction of a column's own norm count as zero:
/// the orbit column lies in the background's span.
const DEGENERATE: f64 = 1e-12;

/// Trial periods per thread task.
const CHUNK: usize = 64;

impl AstrometricPeriodogram {
    /// A periodogram of `data` with a proper motion (and the parallax if
    /// `data` has parallax factors), a reference time at the mean epoch,
    /// and circular orbits only.
    ///
    /// # Errors
    ///
    /// [`OrbitError::TooFewPoints`] unless the data outnumber the background
    /// and orbit parameters.
    pub fn new(data: Astrometry) -> Result<Self, OrbitError> {
        #[allow(clippy::cast_precision_loss)]
        let reference = data.time.iter().sum::<f64>() / data.time.len() as f64;
        let search = Self {
            data,
            motion: Motion::Linear,
            known: Vec::new(),
            reference,
            grid: Grid {
                eccentricities: vec![0.0],
                phases: 1,
            },
            max_gap: None,
        };
        search.check()?;
        Ok(search)
    }

    fn check(&self) -> Result<(), OrbitError> {
        if self.data.len() <= self.background_columns() + 4 {
            return Err(OrbitError::TooFewPoints);
        }
        Ok(())
    }

    fn background_columns(&self) -> usize {
        self.known_column() + 4 * self.known.len()
    }

    /// The first known orbit's column: after the motion and the parallax.
    fn known_column(&self) -> usize {
        self.motion.columns() + usize::from(self.data.parallax.is_some())
    }

    /// Orbits of given period, eccentricity and time of periastron (each
    /// `(P, e, t_p)`, in the data's units) whose Thiele-Innes constants join
    /// the background, as [`AstrometricParameter::KnownA`] to
    /// [`AstrometricParameter::KnownG`] in the order given. Then
    /// [`Self::fit`] is the joint fit of these orbits and the trial one, all
    /// the constants linear; [`Self::fit_background`] fits these orbits
    /// alone; [`Self::run`] scans for one more orbit with these orbits'
    /// constants fitted at every trial; and the jitter fits, likelihood and
    /// false-alarm probability count their columns. Replaces any known
    /// orbits set before.
    ///
    /// The grouped scan ([`Self::with_groups`]) holds at most nine
    /// background columns; past them [`Self::run`] scans exactly.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Period`] for a period that is not finite and positive,
    /// [`OrbitError::Eccentricity`] unless `0 <= e < 1`,
    /// [`OrbitError::NotFinite`] for a time of periastron that is not
    /// finite, [`OrbitError::TooFewPoints`] unless the data outnumber the
    /// background and orbit parameters.
    pub fn with_known_orbits(mut self, orbits: &[(f64, f64, f64)]) -> Result<Self, OrbitError> {
        let mut known = Vec::with_capacity(orbits.len());
        for &(period, eccentricity, periastron) in orbits {
            if !(period.is_finite() && period > 0.0) {
                return Err(OrbitError::Period);
            }
            if !periastron.is_finite() {
                return Err(OrbitError::NotFinite);
            }
            let kepler = Kepler::new(eccentricity)?;
            let xy = self
                .data
                .time
                .iter()
                .map(|&t| elliptic(&kepler, period, periastron, t))
                .collect();
            known.push(Known {
                period,
                kepler,
                periastron,
                xy,
            });
        }
        self.known = known;
        self.check()?;
        Ok(self)
    }

    /// The motion apart from the orbit.
    ///
    /// # Errors
    ///
    /// [`OrbitError::TooFewPoints`] as for [`AstrometricPeriodogram::new`].
    pub fn with_motion(mut self, motion: Motion) -> Result<Self, OrbitError> {
        self.motion = motion;
        self.check()?;
        Ok(self)
    }

    /// The reference time of the offsets and proper motion.
    ///
    /// # Errors
    ///
    /// [`OrbitError::NotFinite`] unless finite.
    pub fn with_reference_time(mut self, t: f64) -> Result<Self, OrbitError> {
        if !t.is_finite() {
            return Err(OrbitError::NotFinite);
        }
        self.reference = t;
        Ok(self)
    }

    /// Eccentricities to try at each period, and for each above zero
    /// `phases` times of periastron spread evenly over the period.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Eccentricity`] for one outside `[0, 1)`,
    /// [`OrbitError::NoData`] for none or no phases.
    pub fn with_eccentricities(
        mut self,
        eccentricities: Vec<f64>,
        phases: usize,
    ) -> Result<Self, OrbitError> {
        if eccentricities.is_empty() || phases == 0 {
            return Err(OrbitError::NoData);
        }
        if eccentricities.iter().any(|e| !(0.0..1.0).contains(e)) {
            return Err(OrbitError::Eccentricity);
        }
        self.grid = Grid {
            eccentricities,
            phases,
        };
        Ok(self)
    }

    /// Epochs that come in groups close in time (each within `max_gap` of
    /// the one before, in time order): [`AstrometricPeriodogram::run`]
    /// evaluates the orbit once per group, at the group's time weighted by
    /// its measurements' inverse variances, to first order in each epoch's
    /// offset from it, and computes the fall from sums made once per group.
    /// Much faster where groups hold several epochs; the falls differ from
    /// the exact ones in the second order of the orbit's motion within a
    /// group (`(2 pi dt / P)^2` times the eccentric anomaly's curvature).
    /// A trial whose orbit columns lie nearly in the background's span is
    /// scored exactly. [`AstrometricPeriodogram::fit`],
    /// [`AstrometricPeriodogram::delta_chi_squared`] and the likelihood stay
    /// exact. `max_gap = 0` groups only epochs at the same time.
    ///
    /// # Errors
    ///
    /// [`OrbitError::NotFinite`] unless `max_gap` is finite and not
    /// negative.
    pub fn with_groups(mut self, max_gap: f64) -> Result<Self, OrbitError> {
        if !(max_gap.is_finite() && max_gap >= 0.0) {
            return Err(OrbitError::NotFinite);
        }
        self.max_gap = Some(max_gap);
        Ok(self)
    }

    /// The reference time.
    #[must_use]
    pub const fn reference_time(&self) -> f64 {
        self.reference
    }

    /// Trial periods from `min` to `max`, evenly spaced in frequency with
    /// `oversampling` steps per the inverse of the data's time span, in
    /// increasing period.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Period`] unless `0 < min < max` (finite) and
    /// `oversampling` is finite and positive, or for data at one epoch.
    pub fn periods(&self, min: f64, max: f64, oversampling: f64) -> Result<Vec<f64>, OrbitError> {
        let (lo, hi) = self
            .data
            .time
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &t| {
                (a.min(t), b.max(t))
            });
        let span = hi - lo;
        if !(min > 0.0 && min < max && max.is_finite() && oversampling > 0.0)
            || !oversampling.is_finite()
            || span <= 0.0
        {
            return Err(OrbitError::Period);
        }
        let step = 1.0 / (oversampling * span);
        let (f_lo, f_hi) = (1.0 / max, 1.0 / min);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let count = ((f_hi - f_lo) / step).floor() as usize + 1;
        #[allow(clippy::cast_precision_loss)]
        let mut out: Vec<f64> = (0..count)
            .map(|k| 1.0 / (k as f64).mul_add(step, f_lo))
            .collect();
        out.reverse();
        Ok(out)
    }

    /// The whitened background design (column-major, rows by columns).
    fn background(&self) -> Vec<f64> {
        let m = self.data.len();
        let p = self.background_columns();
        let mut a = vec![0.0; m * p];
        for (r, &(i, u, v)) in self.data.rows.iter().enumerate() {
            let tau = self.data.time[i] - self.reference;
            let mut col = 0;
            let mut put = |cu: f64, cv: f64| {
                a[col * m + r] = u.mul_add(cu, v * cv);
                col += 1;
            };
            put(1.0, 0.0);
            put(0.0, 1.0);
            if self.motion != Motion::Static {
                put(tau, 0.0);
                put(0.0, tau);
            }
            if matches!(self.motion, Motion::Accelerated | Motion::Jerk) {
                put(0.5 * tau * tau, 0.0);
                put(0.0, 0.5 * tau * tau);
            }
            if self.motion == Motion::Jerk {
                let cube = tau * tau * tau / 6.0;
                put(cube, 0.0);
                put(0.0, cube);
            }
            match (&self.data.parallax, &self.data.raw) {
                (Some(Parallax::Sky(pa, pd)), _) => put(pa[i], pd[i]),
                (Some(Parallax::AlongScan(f)), Raw::AlongScan { error, .. }) => {
                    a[col * m + r] = f[i] / error[i].hypot(self.data.jitter);
                }
                _ => {}
            }
        }
        let first = self.known_column();
        for (j, known) in self.known.iter().enumerate() {
            let col = first + 4 * j;
            for (r, &(i, u, v)) in self.data.rows.iter().enumerate() {
                let (x, y) = known.xy[i];
                a[col * m + r] = v * x;
                a[(col + 1) * m + r] = u * x;
                a[(col + 2) * m + r] = v * y;
                a[(col + 3) * m + r] = u * y;
            }
        }
        a
    }

    /// The four whitened orbit columns (column-major) for `[A, B, F, G]`.
    fn orbit_columns(&self, kepler: &Kepler, period: f64, periastron: f64, out: &mut [f64]) {
        let m = self.data.len();
        let mut last = usize::MAX;
        let (mut x, mut y) = (0.0, 0.0);
        for (r, &(i, u, v)) in self.data.rows.iter().enumerate() {
            if i != last {
                (x, y) = elliptic(kepler, period, periastron, self.data.time[i]);
                last = i;
            }
            out[r] = v * x;
            out[m + r] = u * x;
            out[2 * m + r] = v * y;
            out[3 * m + r] = u * y;
        }
    }

    fn setup(&self) -> Result<Setup, OrbitError> {
        let m = self.data.len();
        let p = self.background_columns();
        let design = self.background();
        let norms: Vec<f64> = (0..p)
            .map(|j| dot(&design[j * m..(j + 1) * m], &design[j * m..(j + 1) * m]).sqrt())
            .collect();
        let background = Householder::new(design, m, p);
        if (0..p).any(|j| background.diagonal(j).abs() <= DEGENERATE * norms[j]) {
            return Err(OrbitError::Degenerate);
        }
        let mut z = self.data.y.clone();
        background.apply_transpose(&mut z);
        let residual = z[p..].to_vec();
        let chi_squared = dot(&residual, &residual);
        Ok(Setup {
            background,
            p,
            residual,
            chi_squared,
        })
    }

    /// The fall in `chi^2` at one trial; `columns` and `r` are scratch.
    fn trial(
        &self,
        setup: &Setup,
        kepler: &Kepler,
        period: f64,
        periastron: f64,
        columns: &mut [f64],
        r: &mut Vec<f64>,
    ) -> f64 {
        let m = self.data.len();
        let p = setup.p;
        self.orbit_columns(kepler, period, periastron, columns);
        let mut norms = [0.0; 4];
        for (k, norm) in norms.iter_mut().enumerate() {
            let col = &mut columns[k * m..(k + 1) * m];
            *norm = dot(col, col).sqrt();
            setup.background.apply_transpose(col);
        }
        r.clear();
        r.extend_from_slice(&setup.residual);
        // A QR of the projected columns (rows p..), applied to the residual
        // as it goes; a column with no part outside the background (or the
        // columns before it) is skipped.
        let rows = m - p;
        let mut row = 0;
        let mut fall = 0.0;
        for k in 0..4 {
            let (head, rest) = columns.split_at_mut((k + 1) * m);
            let v = &mut head[k * m + p + row..];
            let length = dot(v, v).sqrt();
            if length <= DEGENERATE * norms[k] || row == rows {
                continue;
            }
            let alpha = if v[0] > 0.0 { -length } else { length };
            v[0] -= alpha;
            let beta = 2.0 / dot(v, v);
            let v = &*v;
            for j in k + 1..4 {
                let col = &mut rest[(j - k - 1) * m + p + row..(j - k) * m];
                let t = beta * dot(v, col);
                for (c, &vi) in col.iter_mut().zip(v) {
                    *c -= t * vi;
                }
            }
            let tail = &mut r[row..];
            let t = beta * dot(v, tail);
            for (c, &vi) in tail.iter_mut().zip(v) {
                *c -= t * vi;
            }
            fall += tail[0] * tail[0];
            row += 1;
        }
        fall
    }

    /// The best fall in `chi^2` over the grid at one period, with its
    /// eccentricity and time of periastron.
    fn best_at(&self, setup: &Setup, period: f64, keplers: &[Kepler]) -> (f64, f64, f64) {
        let m = self.data.len();
        let mut columns = vec![0.0; 4 * m];
        let mut r = Vec::with_capacity(m);
        let mut best = (f64::NEG_INFINITY, 0.0, self.reference);
        for kepler in keplers {
            let e = kepler.eccentricity();
            let phases = if e == 0.0 { 1 } else { self.grid.phases };
            for j in 0..phases {
                #[allow(clippy::cast_precision_loss)]
                let tp = (period * (j as f64 / phases as f64)) + self.reference;
                let fall = self.trial(setup, kepler, period, tp, &mut columns, &mut r);
                if fall > best.0 {
                    best = (fall, e, tp);
                }
            }
        }
        best
    }

    /// As [`Self::best_at`] from per-group sums, with Kepler's equation
    /// solved for every phase and group at once per eccentricity.
    fn best_at_grouped(
        &self,
        setup: &Setup,
        grouped: &Grouped,
        period: f64,
        keplers: &[Kepler],
        scratch: &mut GroupScratch,
    ) -> (f64, f64, f64) {
        let groups = grouped.len();
        let mut best = (f64::NEG_INFINITY, 0.0, self.reference);
        for kepler in keplers {
            let e = kepler.eccentricity();
            let phases = if e == 0.0 { 1 } else { self.grid.phases };
            scratch.mean.clear();
            for j in 0..phases {
                #[allow(clippy::cast_precision_loss)]
                let tp = (period * (j as f64 / phases as f64)) + self.reference;
                scratch.mean.extend(grouped.time.iter().map(|&t| {
                    let d = t - tp;
                    let rest = (-(d / period).round()).mul_add(period, d);
                    TAU * (rest / period)
                }));
            }
            let n = scratch.mean.len();
            scratch.cos.resize(n, 0.0);
            scratch.sin.resize(n, 0.0);
            lanes::cos_sin(kepler, &scratch.mean, &mut scratch.cos, &mut scratch.sin);
            for j in 0..phases {
                #[allow(clippy::cast_precision_loss)]
                let tp = (period * (j as f64 / phases as f64)) + self.reference;
                let (from, to) = (j * groups, (j + 1) * groups);
                let fall = grouped
                    .fall(
                        kepler,
                        period,
                        &scratch.cos[from..to],
                        &scratch.sin[from..to],
                    )
                    .unwrap_or_else(|| {
                        self.trial(
                            setup,
                            kepler,
                            period,
                            tp,
                            &mut scratch.columns,
                            &mut scratch.r,
                        )
                    });
                if fall > best.0 {
                    best = (fall, e, tp);
                }
            }
        }
        best
    }

    /// The `chi^2` of the background alone.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Degenerate`] where the data cannot constrain the
    /// background (say a parallax factor that is constant).
    pub fn chi_squared_null(&self) -> Result<f64, OrbitError> {
        Ok(self.setup()?.chi_squared)
    }

    /// The fall in `chi^2` from the background alone to the best orbit at
    /// one period, eccentricity and time of periastron. For many trials,
    /// [`AstrometricPeriodogram::run`] shares the background's QR among them.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Period`], [`OrbitError::Eccentricity`] or
    /// [`OrbitError::NotFinite`] for an invalid trial,
    /// [`OrbitError::Degenerate`] as for
    /// [`AstrometricPeriodogram::chi_squared_null`].
    pub fn delta_chi_squared(
        &self,
        period: f64,
        eccentricity: f64,
        time_of_periastron: f64,
    ) -> Result<f64, OrbitError> {
        if !(period.is_finite() && period > 0.0) {
            return Err(OrbitError::Period);
        }
        if !time_of_periastron.is_finite() {
            return Err(OrbitError::NotFinite);
        }
        let kepler = Kepler::new(eccentricity)?;
        let setup = self.setup()?;
        let m = self.data.len();
        let mut columns = vec![0.0; 4 * m];
        let mut r = Vec::with_capacity(m);
        Ok(self.trial(
            &setup,
            &kepler,
            period,
            time_of_periastron,
            &mut columns,
            &mut r,
        ))
    }

    /// The periodogram at `periods`, over `threads` threads (the same on
    /// any number).
    ///
    /// # Errors
    ///
    /// [`OrbitError::Period`] for a period that is not finite and positive,
    /// [`OrbitError::NoData`] for none, [`OrbitError::Degenerate`] as for
    /// [`AstrometricPeriodogram::chi_squared_null`].
    pub fn run(
        &self,
        periods: &[f64],
        threads: NonZeroUsize,
    ) -> Result<AstrometricPeriodogramResult, OrbitError> {
        if periods.is_empty() {
            return Err(OrbitError::NoData);
        }
        if periods.iter().any(|&p| !(p.is_finite() && p > 0.0)) {
            return Err(OrbitError::Period);
        }
        let setup = self.setup()?;
        let keplers: Vec<Kepler> = self
            .grid
            .eccentricities
            .iter()
            .map(|&e| Kepler::new(e))
            .collect::<Result<_, _>>()?;
        let mut best = vec![(0.0, 0.0, 0.0); periods.len()];
        let grouped = self.max_gap.filter(|_| setup.p <= MAX_P).map(|gap| {
            Grouped::new(
                &self.data.time,
                &self.data.rows,
                &setup.background,
                setup.p,
                &self.data.y,
                gap,
            )
        });
        let threads = threads.get().min(periods.len().div_ceil(CHUNK)).max(1);
        let m = self.data.len();
        let (setup, keplers, grouped) = (&setup, &keplers, grouped.as_ref());
        let score = move |slots: &mut [(f64, f64, f64)], chunk: &[f64]| {
            let mut scratch = GroupScratch::new(m);
            for (slot, &p) in slots.iter_mut().zip(chunk) {
                *slot = match grouped {
                    Some(g) => self.best_at_grouped(setup, g, p, keplers, &mut scratch),
                    None => self.best_at(setup, p, keplers),
                };
            }
        };
        if threads == 1 {
            score(&mut best, periods);
        } else {
            let per = periods.len().div_ceil(threads);
            let score = &score;
            thread::scope(|scope| {
                for (slots, chunk) in best.chunks_mut(per).zip(periods.chunks(per)) {
                    scope.spawn(move || score(slots, chunk));
                }
            });
        }
        Ok(AstrometricPeriodogramResult {
            periods: periods.to_vec(),
            fall: best.iter().map(|b| b.0).collect(),
            eccentricity: best.iter().map(|b| b.1).collect(),
            periastron: best.iter().map(|b| b.2).collect(),
            chi_squared_null: setup.chi_squared,
        })
    }

    /// The linear fit, background and Thiele-Innes constants, at one
    /// period, eccentricity and time of periastron.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Period`], [`OrbitError::Eccentricity`] or
    /// [`OrbitError::NotFinite`] for an invalid trial,
    /// [`OrbitError::Degenerate`] where the data cannot constrain every
    /// parameter.
    pub fn fit(
        &self,
        period: f64,
        eccentricity: f64,
        time_of_periastron: f64,
    ) -> Result<AstrometricFit, OrbitError> {
        if !(period.is_finite() && period > 0.0) {
            return Err(OrbitError::Period);
        }
        if !time_of_periastron.is_finite() {
            return Err(OrbitError::NotFinite);
        }
        let kepler = Kepler::new(eccentricity)?;
        self.solve(Some((kepler, period, time_of_periastron)))
    }

    /// The log-likelihood of any orbit given these data, with the background
    /// (this periodogram's motion, and the parallax if the data have its
    /// factors) marginalised: see [`AstrometricLikelihood`].
    ///
    /// # Errors
    ///
    /// [`OrbitError::Degenerate`] as for
    /// [`AstrometricPeriodogram::chi_squared_null`].
    pub fn likelihood(&self) -> Result<AstrometricLikelihood, OrbitError> {
        let setup = self.setup()?;
        let m = self.data.len();
        let p = setup.p;
        // The background fitted to the data, taken off the measurements as
        // given in double-double before whitening: what is left, and so
        // its rounding, is the size of the orbit and the noise, not of the
        // positions.
        let mut z = self.data.y.clone();
        setup.background.apply_transpose(&mut z);
        let beta = setup.background.solve(&z).unwrap_or_else(|| vec![0.0; p]);
        let residual = self.residual(&beta);
        #[allow(clippy::cast_precision_loss)]
        let half = 0.5 * (m - p) as f64;
        let constant = compensated([
            self.data.log_whitening,
            -half * TAU.ln(),
            -compensated((0..p).map(|j| setup.background.diagonal(j).abs().ln())),
        ]);
        Ok(AstrometricLikelihood {
            data: self.data.clone(),
            setup,
            residual,
            constant,
        })
    }

    /// The background's `chi^2`, as [`Self::chi_squared_null`] but from
    /// the residual of the fitted background taken off the measurements as
    /// given in double-double before whitening (as [`Self::likelihood`]),
    /// so its rounding is the residual's size, not the positions'.
    fn chi_squared_background(&self) -> Result<f64, OrbitError> {
        let setup = self.setup()?;
        let mut z = self.data.y.clone();
        setup.background.apply_transpose(&mut z);
        let beta = setup.background.solve(&z).ok_or(OrbitError::Degenerate)?;
        let mut r = self.residual(&beta);
        setup.background.apply_transpose(&mut r);
        Ok(dot(&r[setup.p..], &r[setup.p..]))
    }

    /// `(ra, dec)` at epoch `i` less the background `beta`, in
    /// double-double, rounded.
    fn less_background(&self, beta: &[f64], i: usize, ra: f64, dec: f64) -> (f64, f64) {
        let tau = self.data.time[i] - self.reference;
        let mut x = Exact { hi: ra, lo: 0.0 };
        let mut y = Exact { hi: dec, lo: 0.0 };
        x.add_product(-beta[0], 1.0);
        y.add_product(-beta[1], 1.0);
        let mut k = 2;
        if self.motion != Motion::Static {
            x.add_product(-beta[k], tau);
            y.add_product(-beta[k + 1], tau);
            k += 2;
        }
        if matches!(self.motion, Motion::Accelerated | Motion::Jerk) {
            let half = 0.5 * tau * tau;
            x.add_product(-beta[k], half);
            y.add_product(-beta[k + 1], half);
            k += 2;
        }
        if self.motion == Motion::Jerk {
            let cube = tau * tau * tau / 6.0;
            x.add_product(-beta[k], cube);
            y.add_product(-beta[k + 1], cube);
            k += 2;
        }
        if let Some(Parallax::Sky(pa, pd)) = &self.data.parallax {
            x.add_product(-beta[k], pa[i]);
            y.add_product(-beta[k], pd[i]);
        }
        let first = self.known_column();
        for (j, known) in self.known.iter().enumerate() {
            let c = first + 4 * j;
            let (kx, ky) = known.xy[i];
            y.add_product(-beta[c], kx);
            x.add_product(-beta[c + 1], kx);
            y.add_product(-beta[c + 2], ky);
            x.add_product(-beta[c + 3], ky);
        }
        (x.value(), y.value())
    }

    /// The whitened measurements less the background `beta`, the
    /// subtraction done before whitening.
    fn residual(&self, beta: &[f64]) -> Vec<f64> {
        match &self.data.raw {
            Raw::Positions { ra, dec, .. } => self
                .data
                .rows
                .iter()
                .map(|&(i, u, v)| {
                    let (x, y) = self.less_background(beta, i, ra[i], dec[i]);
                    u.mul_add(x, v * y)
                })
                .collect(),
            Raw::AlongScan {
                abscissa,
                error,
                direction,
            } => (0..abscissa.len())
                .map(|i| {
                    // The background along the scan: (0, 0) less it, negated.
                    let (x, y) = self.less_background(beta, i, 0.0, 0.0);
                    let (s, c) = direction[i];
                    let mut w = Exact {
                        hi: abscissa[i],
                        lo: 0.0,
                    };
                    w.add_product(s, x);
                    w.add_product(c, y);
                    if let Some(Parallax::AlongScan(f)) = &self.data.parallax {
                        w.add_product(-beta[self.motion.columns()], f[i]);
                    }
                    w.value() / error[i].hypot(self.data.jitter)
                })
                .collect(),
        }
    }

    /// The linear fit of the background alone, with no orbit.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Degenerate`] where the data cannot constrain every
    /// parameter.
    pub fn fit_background(&self) -> Result<AstrometricFit, OrbitError> {
        self.solve(None)
    }

    fn solve(&self, trial: Option<(Kepler, f64, f64)>) -> Result<AstrometricFit, OrbitError> {
        let decomposed = self.decompose(trial.as_ref())?;
        self.finish(trial, &decomposed, None)
    }

    /// The whitened design (the background's columns, then any orbit's
    /// four) with its QR, and `Q^T y`.
    fn decompose(&self, trial: Option<&(Kepler, f64, f64)>) -> Result<Decomposed, OrbitError> {
        self.decompose_at(self.orbit_positions(trial).as_deref())
    }

    /// Each epoch's `(X, Y)` (`cos E - e`, `sqrt(1 - e^2) sin E`) at a trial.
    fn orbit_positions(&self, trial: Option<&(Kepler, f64, f64)>) -> Option<Vec<(f64, f64)>> {
        trial.map(|(kepler, period, tp)| {
            self.data
                .time
                .iter()
                .map(|&t| elliptic(kepler, *period, *tp, t))
                .collect()
        })
    }

    /// As [`Self::decompose`] from each epoch's `(X, Y)`.
    fn decompose_at(&self, orbit: Option<&[(f64, f64)]>) -> Result<Decomposed, OrbitError> {
        let m = self.data.len();
        let p = self.background_columns();
        let n = p + if orbit.is_some() { 4 } else { 0 };
        let mut design = self.background();
        if let Some(xy) = orbit {
            design.resize(m * n, 0.0);
            let out = &mut design[m * p..];
            for (r, &(i, u, v)) in self.data.rows.iter().enumerate() {
                let (x, y) = xy[i];
                out[r] = v * x;
                out[m + r] = u * x;
                out[2 * m + r] = v * y;
                out[3 * m + r] = u * y;
            }
        }
        let norms: Vec<f64> = (0..n)
            .map(|j| dot(&design[j * m..(j + 1) * m], &design[j * m..(j + 1) * m]).sqrt())
            .collect();
        let qr = Householder::new(design.clone(), m, n);
        if (0..n).any(|j| qr.diagonal(j).abs() <= DEGENERATE * norms[j]) {
            return Err(OrbitError::Degenerate);
        }
        let mut z = self.data.y.clone();
        qr.apply_transpose(&mut z);
        Ok(Decomposed { design, qr, z, n })
    }

    /// The fit from its decomposition; `jitter_error` for a fitted jitter.
    fn finish(
        &self,
        trial: Option<(Kepler, f64, f64)>,
        decomposed: &Decomposed,
        jitter_error: Option<f64>,
    ) -> Result<AstrometricFit, OrbitError> {
        let m = self.data.len();
        let p = self.background_columns();
        let Decomposed { design, qr, z, n } = decomposed;
        let n = *n;
        let x = qr.solve(z).ok_or(OrbitError::Degenerate)?;
        let cov = covariance(design, m, n).ok_or(OrbitError::Degenerate)?;
        let mut parameters = vec![
            AstrometricParameter::RaOffset,
            AstrometricParameter::DecOffset,
        ];
        if self.motion != Motion::Static {
            parameters.extend([
                AstrometricParameter::RaProperMotion,
                AstrometricParameter::DecProperMotion,
            ]);
        }
        if matches!(self.motion, Motion::Accelerated | Motion::Jerk) {
            parameters.extend([
                AstrometricParameter::RaAcceleration,
                AstrometricParameter::DecAcceleration,
            ]);
        }
        if self.motion == Motion::Jerk {
            parameters.extend([AstrometricParameter::RaJerk, AstrometricParameter::DecJerk]);
        }
        if self.data.parallax.is_some() {
            parameters.push(AstrometricParameter::Parallax);
        }
        let first = self.known_column();
        let mut known = Vec::with_capacity(self.known.len());
        for (j, k) in self.known.iter().enumerate() {
            parameters.extend([
                AstrometricParameter::KnownA(j),
                AstrometricParameter::KnownB(j),
                AstrometricParameter::KnownF(j),
                AstrometricParameter::KnownG(j),
            ]);
            let c = first + 4 * j;
            known.push(AstrometricOrbit::from_thiele_innes(
                k.period,
                k.kepler.eccentricity(),
                k.periastron,
                [x[c], x[c + 1], x[c + 2], x[c + 3]],
            )?);
        }
        let orbit = match trial {
            Some((kepler, period, tp)) => {
                parameters.extend([
                    AstrometricParameter::A,
                    AstrometricParameter::B,
                    AstrometricParameter::F,
                    AstrometricParameter::G,
                ]);
                Some(AstrometricOrbit::from_thiele_innes(
                    period,
                    kepler.eccentricity(),
                    tp,
                    [x[p], x[p + 1], x[p + 2], x[p + 3]],
                )?)
            }
            None => None,
        };
        let chi_squared = dot(&z[n..], &z[n..]);
        #[allow(clippy::cast_precision_loss)]
        let log_likelihood = compensated([
            -0.5 * chi_squared,
            self.data.log_whitening,
            -0.5 * m as f64 * TAU.ln(),
        ]);
        Ok(AstrometricFit {
            parameters,
            values: x,
            covariance: cov,
            chi_squared,
            log_likelihood,
            jitter: self.data.jitter,
            jitter_error,
            points: m,
            reference: self.reference,
            orbit,
            known,
        })
    }
}

/// A whitened design, its QR and `Q^T y`.
struct Decomposed {
    /// Column-major, `m` by `n`.
    design: Vec<f64>,
    qr: Householder,
    z: Vec<f64>,
    n: usize,
}

/// An astrometric periodogram: at each trial period, the best fall in
/// `chi^2` over the grid, with its eccentricity and time of periastron.
#[derive(Debug, Clone, PartialEq)]
pub struct AstrometricPeriodogramResult {
    periods: Vec<f64>,
    fall: Vec<f64>,
    eccentricity: Vec<f64>,
    periastron: Vec<f64>,
    chi_squared_null: f64,
}

impl AstrometricPeriodogramResult {
    /// The trial periods.
    #[must_use]
    pub fn periods(&self) -> &[f64] {
        &self.periods
    }

    /// At each period, the fall in `chi^2` from the background alone to the
    /// best orbit on the grid.
    #[must_use]
    pub fn delta_chi_squared(&self) -> &[f64] {
        &self.fall
    }

    /// At each period, the fall in `chi^2` as a fraction of the background's
    /// `chi^2`, in `[0, 1]`.
    #[must_use]
    pub fn power(&self) -> Vec<f64> {
        self.fall
            .iter()
            .map(|f| f / self.chi_squared_null)
            .collect()
    }

    /// At each period, the best trial's eccentricity.
    #[must_use]
    pub fn eccentricities(&self) -> &[f64] {
        &self.eccentricity
    }

    /// At each period, the best trial's time of periastron.
    #[must_use]
    pub fn times_of_periastron(&self) -> &[f64] {
        &self.periastron
    }

    /// The `chi^2` of the background alone.
    #[must_use]
    pub const fn chi_squared_null(&self) -> f64 {
        self.chi_squared_null
    }

    /// The index of the period with the greatest fall in `chi^2`.
    #[must_use]
    pub fn best(&self) -> usize {
        self.fall
            .iter()
            .enumerate()
            .fold((0, f64::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            })
            .0
    }
}

/// The linear fit of an astrometric orbit and background at one period,
/// eccentricity and time of periastron, with its covariance.
#[derive(Debug, Clone, PartialEq)]
pub struct AstrometricFit {
    parameters: Vec<AstrometricParameter>,
    values: Vec<f64>,
    /// Row-major.
    covariance: Vec<f64>,
    chi_squared: f64,
    log_likelihood: f64,
    jitter: f64,
    /// The fitted jitter's standard error, if fitted and above 0.
    jitter_error: Option<f64>,
    points: usize,
    reference: f64,
    orbit: Option<AstrometricOrbit>,
    known: Vec<AstrometricOrbit>,
}

impl AstrometricFit {
    /// The parameters fitted, in order.
    #[must_use]
    pub fn parameters(&self) -> &[AstrometricParameter] {
        &self.parameters
    }

    fn index(&self, p: AstrometricParameter) -> Result<usize, OrbitError> {
        self.parameters
            .iter()
            .position(|&q| q == p)
            .ok_or(OrbitError::Index)
    }

    /// A parameter's value.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Index`] for one not fitted.
    pub fn value(&self, p: AstrometricParameter) -> Result<f64, OrbitError> {
        Ok(self.values[self.index(p)?])
    }

    /// A parameter's standard error.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Index`] for one not fitted.
    pub fn standard_error(&self, p: AstrometricParameter) -> Result<f64, OrbitError> {
        let i = self.index(p)?;
        Ok(self.covariance[i * self.values.len() + i].sqrt())
    }

    /// The covariance of two parameters.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Index`] for one not fitted.
    pub fn covariance(
        &self,
        p: AstrometricParameter,
        q: AstrometricParameter,
    ) -> Result<f64, OrbitError> {
        let (i, j) = (self.index(p)?, self.index(q)?);
        Ok(self.covariance[i * self.values.len() + j])
    }

    /// The orbit; `None` for a fit of the background alone.
    #[must_use]
    pub const fn orbit(&self) -> Option<&AstrometricOrbit> {
        self.orbit.as_ref()
    }

    /// The known orbits (see [`AstrometricPeriodogram::with_known_orbits`])
    /// with their fitted Thiele-Innes constants, in the order given.
    #[must_use]
    pub fn known_orbits(&self) -> &[AstrometricOrbit] {
        &self.known
    }

    /// The reference time of the offsets and proper motion.
    #[must_use]
    pub const fn reference_time(&self) -> f64 {
        self.reference
    }

    /// `chi^2`.
    #[must_use]
    pub const fn chi_squared(&self) -> f64 {
        self.chi_squared
    }

    /// The number of measurements.
    #[must_use]
    pub const fn points(&self) -> usize {
        self.points
    }

    /// The Gaussian log-likelihood at the fit, with any jitter in the
    /// errors: `-chi^2 / 2 - sum ln|C_i| / 2 - n ln(2 pi) / 2` over the
    /// epochs' covariances `C_i` and the `n` measurements. With a jitter
    /// fitted by [`JitterEstimate::MaximumLikelihood`] this is the
    /// likelihood's maximum, as the Bayesian information criterion
    /// `k ln n - 2 ln L` uses (`k` the [`AstrometricFit::parameters`], the
    /// orbit's period, eccentricity and time of periastron if searched,
    /// and the jitter if fitted).
    #[must_use]
    pub const fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// The jitter in the errors: fitted by
    /// [`AstrometricPeriodogram::fit_with_jitter`], else the data's
    /// ([`Astrometry::with_jitter`], `0` by default).
    #[must_use]
    pub const fn jitter(&self) -> f64 {
        self.jitter
    }

    /// The fitted jitter's standard error, from its Fisher information
    /// (see [`JitterEstimate`]); `None` unless fitted and above 0, where it
    /// is not defined in `s`.
    #[must_use]
    pub const fn jitter_standard_error(&self) -> Option<f64> {
        self.jitter_error
    }

    /// The covariance of the Campbell elements `(a, i, w, W)` (row-major,
    /// four by four), from the Thiele-Innes constants' to first order; `None`
    /// for an orbit seen face-on or edge-on to rounding, where the angles are
    /// not defined, or for a fit of the background alone.
    #[must_use]
    pub fn campbell_covariance(&self) -> Option<[f64; 16]> {
        let [a, b, f, g] = self.orbit?.thiele_innes;
        let (u1, u2) = (a + g, b - f);
        let (w1, w2) = (a - g, -(b + f));
        let p = u1.hypot(u2);
        let q = w1.hypot(w2);
        if !(p > 0.0 && q > 0.0) {
            return None;
        }
        // Gradients in (A, B, F, G) of p, q and of w + W, w - W.
        let dp = [u1 / p, u2 / p, -u2 / p, u1 / p];
        let dq = [w1 / q, -w2 / q, -w2 / q, -w1 / q];
        let ds = [-u2 / (p * p), u1 / (p * p), -u1 / (p * p), -u2 / (p * p)];
        let dd = [-w2 / (q * q), -w1 / (q * q), -w1 / (q * q), w2 / (q * q)];
        let root = (p * q).sqrt();
        let mut jac = [[0.0; 4]; 4];
        for k in 0..4 {
            jac[0][k] = 0.5 * (dp[k] + dq[k]);
            jac[1][k] = (p * dq[k] - q * dp[k]) / ((p + q) * root);
            jac[2][k] = 0.5 * (ds[k] + dd[k]);
            jac[3][k] = 0.5 * (ds[k] - dd[k]);
        }
        let n = self.values.len();
        let o = n - 4;
        let mut out = [0.0; 16];
        for r in 0..4 {
            for c in 0..4 {
                let mut sum = 0.0;
                for k in 0..4 {
                    for l in 0..4 {
                        sum += jac[r][k] * self.covariance[(o + k) * n + o + l] * jac[c][l];
                    }
                }
                out[r * 4 + c] = sum;
            }
        }
        Some(out)
    }
}

/// The log-likelihood of an astrometric orbit given astrometric data, with
/// the linear background (offsets, proper motion, acceleration, jerk, parallax)
/// marginalised under flat priors of unit density in the data's units:
///
/// `ln L = -chi^2 / 2 - (n - p) ln(2 pi) / 2 + ln|W| - ln|R|`
///
/// with `chi^2` the least over the background at that orbit, `n`
/// measurements, `p` background parameters, `W` the whitening (the inverse
/// of the covariance's Cholesky factor) and `R` the whitened background
/// design's triangular factor. The background design does not depend on
/// the orbit, so this is also the profile likelihood up to a constant; the
/// background's QR is computed once, and each orbit costs `O(n p)`.
///
/// For sampling an orbit's posterior, as `rustellar-joint` does with radial
/// velocities.
///
/// # Examples
///
/// ```
/// use rustellar_orbit::{AstrometricOrbit, AstrometricPeriodogram, Astrometry};
///
/// let orbit = AstrometricOrbit::from_campbell(300.0, 0.2, 50.0, 1.0, 0.9, 0.4, 1.2)?;
/// let time: Vec<f64> = (0..60).map(|i| 17.3 * f64::from(i)).collect();
/// let (ra, dec): (Vec<f64>, Vec<f64>) = time
///     .iter()
///     .map(|&t| {
///         let (x, y) = orbit.offset(t);
///         (x + 3.0 + 0.002 * t, y - 1.0)
///     })
///     .unzip();
/// let data = Astrometry::positions(time, &ra, &dec, &[0.1; 60], &[0.1; 60], None)?;
/// let likelihood = AstrometricPeriodogram::new(data)?.likelihood()?;
/// // The true orbit fits exactly; a smaller one does not.
/// assert!(likelihood.chi_squared(&orbit) < 1e-20);
/// let smaller = AstrometricOrbit::from_campbell(300.0, 0.2, 50.0, 0.9, 0.9, 0.4, 1.2)?;
/// assert!(likelihood.log_likelihood(&smaller) < likelihood.log_likelihood(&orbit));
/// # Ok::<(), rustellar_orbit::OrbitError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct AstrometricLikelihood {
    data: Astrometry,
    setup: Setup,
    /// The whitened measurements less a fitted background, subtracted
    /// before whitening.
    residual: Vec<f64>,
    /// Every term but `-chi^2 / 2`.
    constant: f64,
}

impl AstrometricLikelihood {
    /// The data.
    #[must_use]
    pub const fn data(&self) -> &Astrometry {
        &self.data
    }

    /// The least `chi^2` over the background with `orbit` subtracted.
    #[must_use]
    pub fn chi_squared(&self, orbit: &AstrometricOrbit) -> f64 {
        let mut r = self.residual.clone();
        let mut last = usize::MAX;
        let (mut ra, mut dec) = (0.0, 0.0);
        for (value, &(i, u, v)) in r.iter_mut().zip(&self.data.rows) {
            if i != last {
                (ra, dec) = orbit.offset(self.data.time[i]);
                last = i;
            }
            *value -= u.mul_add(ra, v * dec);
        }
        self.setup.background.apply_transpose(&mut r);
        dot(&r[self.setup.p..], &r[self.setup.p..])
    }

    /// The log-likelihood of `orbit`, the background marginalised.
    #[must_use]
    pub fn log_likelihood(&self, orbit: &AstrometricOrbit) -> f64 {
        (-0.5f64).mul_add(self.chi_squared(orbit), self.constant)
    }
}

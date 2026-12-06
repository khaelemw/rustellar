//! One Keplerian orbit, and the radial velocity it gives its star.

use std::f64::consts::{FRAC_PI_4, TAU};

use crate::OrbitError;
use crate::kepler::{Kepler, reduce, series};

/// One Keplerian orbit, as a star's radial velocity shows it: the period
/// `P`, the semi-amplitude `K`, the eccentricity `e`, the star's argument
/// of periastron `w` and the time of conjunction `t_c`.
///
/// The star's velocity, away from the observer, is
/// `K (cos(f + w) + e cos w)` for the true anomaly `f`; `w` is the star's
/// (the companion's is `w + pi`). At conjunction the companion passes in
/// front of the star (`f + w = pi / 2`): the time a transiting companion
/// transits. That epoch is defined at every eccentricity, so it is the one
/// kept; [`time_of_periastron`](Self::time_of_periastron) gives the other.
///
/// The velocity is formed without cancellation: as
/// `K sqrt(1 - e^2) / (1 - e cos E) (sqrt(1 - e^2) cos E cos w - sin E sin w)`
/// in the eccentric anomaly `E`, with `1 - e cos E` as
/// `(1 - e) + e (1 - cos E)`. The textbook `cos(f + w) + e cos w` loses
/// about `-log10(1 - e)` digits near apoastron as `e -> 1`; this loses
/// none. Times are reduced by whole periods with a fused multiply-add, so a
/// baseline of many periods costs no more than its own rounding.
///
/// Any consistent units: the velocity is in `K`'s, and times and the
/// period share theirs.
///
/// # Examples
///
/// ```
/// use rustellar_orbit::Orbit;
///
/// // P = 10 d, K = 50 m/s, e = 0.3, w = 1 rad, conjunction at t = 2.
/// let orbit = Orbit::new(10.0, 50.0, 0.3, 1.0, 2.0)?;
/// // At conjunction f + w = pi / 2: the velocity is K e cos w.
/// let v = orbit.velocity(2.0);
/// assert!((v - 50.0 * 0.3 * 1.0_f64.cos()).abs() < 1e-12);
/// // One period on, the same.
/// assert!((orbit.velocity(12.0) - v).abs() < 1e-12);
/// # Ok::<(), rustellar_orbit::OrbitError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Orbit {
    period: f64,
    semi_amplitude: f64,
    omega: f64,
    cos_w: f64,
    sin_w: f64,
    conjunction: f64,
    kepler: Kepler,
    /// The eccentric anomaly's sine and `1 - cos E` at conjunction, and
    /// `1 - e cos E` there.
    sin_c: f64,
    one_less_cos_c: f64,
    distance_c: f64,
    /// The mean anomaly at conjunction, in `[-pi, pi]`.
    mean_c: f64,
}

/// The velocity and its derivatives in the fitted parameters `P`, `K`,
/// `e cos w`, `e sin w` and `t_c`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Partials {
    pub value: f64,
    pub period: f64,
    pub semi_amplitude: f64,
    pub e_cos: f64,
    pub e_sin: f64,
    pub conjunction: f64,
}

impl Orbit {
    /// The orbit with period `period`, semi-amplitude `semi_amplitude`
    /// (negative is allowed: the same as `w + pi`), eccentricity
    /// `eccentricity`, the star's argument of periastron
    /// `argument_of_periastron` (radians) and time of conjunction
    /// `time_of_conjunction`.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Period`] unless the period is finite and positive,
    /// [`OrbitError::Eccentricity`] unless `0 <= e < 1`, and
    /// [`OrbitError::NotFinite`] for any other value not finite.
    pub fn new(
        period: f64,
        semi_amplitude: f64,
        eccentricity: f64,
        argument_of_periastron: f64,
        time_of_conjunction: f64,
    ) -> Result<Self, OrbitError> {
        if !(period.is_finite() && period > 0.0) {
            return Err(OrbitError::Period);
        }
        let kepler = Kepler::new(eccentricity)?;
        if !(semi_amplitude.is_finite()
            && argument_of_periastron.is_finite()
            && time_of_conjunction.is_finite())
        {
            return Err(OrbitError::NotFinite);
        }
        let omega = reduce(argument_of_periastron);
        let (sin_w, cos_w) = omega.sin_cos();
        // E at conjunction from f = pi / 2 - w by the half-angle tangents.
        let e = eccentricity;
        let (s, c) = (FRAC_PI_4 - 0.5 * omega).sin_cos();
        let big_e = reduce(2.0 * (kepler.one_less().sqrt() * s).atan2((1.0 + e).sqrt() * c));
        let (sin_c, cos_c) = big_e.sin_cos();
        let x = big_e.abs();
        let (x_less_sin, one_less_cos_c) = if x < 1.0 {
            series(x)
        } else {
            (x - x.sin(), 1.0 - cos_c)
        };
        // M = E - e sin E as (1 - e) E + e (E - sin E): no cancellation.
        let mean_c = big_e.signum() * kepler.one_less().mul_add(x, e * x_less_sin);
        Ok(Self {
            period,
            semi_amplitude,
            omega,
            cos_w,
            sin_w,
            conjunction: time_of_conjunction,
            kepler,
            sin_c,
            one_less_cos_c,
            distance_c: kepler.distance(one_less_cos_c),
            mean_c,
        })
    }

    /// The orbit with its time of periastron in place of conjunction.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    ///
    /// # Examples
    ///
    /// ```
    /// use rustellar_orbit::Orbit;
    ///
    /// let orbit = Orbit::from_periastron(10.0, 50.0, 0.3, 1.0, 4.0)?;
    /// assert!((orbit.time_of_periastron() - 4.0).abs() < 1e-14);
    /// # Ok::<(), rustellar_orbit::OrbitError>(())
    /// ```
    pub fn from_periastron(
        period: f64,
        semi_amplitude: f64,
        eccentricity: f64,
        argument_of_periastron: f64,
        time_of_periastron: f64,
    ) -> Result<Self, OrbitError> {
        let mut orbit = Self::new(
            period,
            semi_amplitude,
            eccentricity,
            argument_of_periastron,
            time_of_periastron,
        )?;
        orbit.conjunction = (period / TAU).mul_add(orbit.mean_c, time_of_periastron);
        Ok(orbit)
    }

    /// The orbit with `e cos w` and `e sin w` in place of `e` and `w`, or
    /// `None` where the period is not positive or `e` not below 1.
    pub(crate) fn from_vector(
        period: f64,
        semi_amplitude: f64,
        e_cos: f64,
        e_sin: f64,
        conjunction: f64,
    ) -> Option<Self> {
        let e = e_cos.hypot(e_sin);
        Self::new(period, semi_amplitude, e, e_sin.atan2(e_cos), conjunction).ok()
    }

    /// The period.
    #[must_use]
    pub const fn period(&self) -> f64 {
        self.period
    }

    /// The semi-amplitude `K`.
    #[must_use]
    pub const fn semi_amplitude(&self) -> f64 {
        self.semi_amplitude
    }

    /// The eccentricity.
    #[must_use]
    pub const fn eccentricity(&self) -> f64 {
        self.kepler.eccentricity()
    }

    /// The star's argument of periastron `w`, in `[-pi, pi]` (radians).
    #[must_use]
    pub const fn argument_of_periastron(&self) -> f64 {
        self.omega
    }

    /// `e cos w`.
    #[must_use]
    pub fn e_cos_omega(&self) -> f64 {
        self.eccentricity() * self.cos_w
    }

    /// `e sin w`.
    #[must_use]
    pub fn e_sin_omega(&self) -> f64 {
        self.eccentricity() * self.sin_w
    }

    /// The time of conjunction.
    #[must_use]
    pub const fn time_of_conjunction(&self) -> f64 {
        self.conjunction
    }

    /// The time of periastron passage nearest before or after the time of
    /// conjunction (within half a period of it).
    #[must_use]
    pub fn time_of_periastron(&self) -> f64 {
        (-self.period / TAU).mul_add(self.mean_c, self.conjunction)
    }

    /// The mean anomaly at conjunction, in `[-pi, pi]`.
    pub(crate) const fn mean_at_conjunction(&self) -> f64 {
        self.mean_c
    }

    /// The mean anomaly at time `t`, in `[-pi, pi]` (radians).
    #[must_use]
    pub fn mean_anomaly(&self, t: f64) -> f64 {
        reduce(self.mean_and_offset(t).0)
    }

    /// The mean anomaly at `t` (within a period of `[-pi, pi]`), and
    /// `t - t_c`.
    fn mean_and_offset(&self, t: f64) -> (f64, f64) {
        let d = t - self.conjunction;
        let p = self.period;
        // d less a whole number of periods, rounded once.
        let rest = (-(d / p).round()).mul_add(p, d);
        (TAU.mul_add(rest / p, self.mean_c), d)
    }

    /// The star's radial velocity at time `t`.
    #[must_use]
    pub fn velocity(&self, t: f64) -> f64 {
        let (m, _) = self.mean_and_offset(t);
        let a = self.kepler.anomalies(m);
        let root = self.kepler.root();
        let distance = self.kepler.distance(a.one_less_cos());
        let shape = root / distance
            * (root * a.cos_eccentric()).mul_add(self.cos_w, -(a.sin_eccentric() * self.sin_w));
        self.semi_amplitude * shape
    }

    /// The radial velocity at each time of `times`.
    #[must_use]
    pub fn velocities(&self, times: &[f64]) -> Vec<f64> {
        times.iter().map(|&t| self.velocity(t)).collect()
    }

    /// The velocity at `t` and its derivatives in `P`, `K`, `e cos w`,
    /// `e sin w` and `t_c`.
    ///
    /// With `theta = f + w` and `v = K (cos theta + e cos w)`, the time of
    /// conjunction held: `theta` moves with the mean anomaly at
    /// `g = df/dM = sqrt(1 - e^2) / (1 - e cos E)^2`, and with `e` and `w`
    /// through `f` and through the mean anomaly at conjunction. Each
    /// derivative in `e` and `w` is taken in a form with no cancellation and
    /// nothing divided by `e`, so `e = 0` needs no special case.
    pub(crate) fn partials(&self, t: f64) -> Partials {
        let (m, d) = self.mean_and_offset(t);
        let a = self.kepler.anomalies(m);
        let root = self.kepler.root();
        let (s, c) = (a.sin_eccentric(), a.cos_eccentric());
        let distance = self.kepler.distance(a.one_less_cos());
        let inv = 1.0 / distance;
        let (sin_f, cos_f) = (a.sin_true(), a.cos_true());
        let (cw, sw) = (self.cos_w, self.sin_w);
        let sin_theta = sin_f.mul_add(cw, cos_f * sw);
        let shape = root * inv * (root * c).mul_add(cw, -(s * sw));
        let k = self.semi_amplitude;
        let g = root * inv * inv;
        let ks = k * sin_theta * g;
        let p = self.period;
        // d theta / d w at fixed t_c, over e; and d theta / d e.
        let dc = self.distance_c;
        let over_e = (a.one_less_cos() - self.one_less_cos_c) * (distance + dc) * inv * inv;
        let root2 = root * root;
        let by_e = s.mul_add(distance + root2, -(self.sin_c * (dc + root2))) * inv * inv / root;
        let by_h = cw.mul_add(by_e, -(sw * over_e));
        let by_k = sw.mul_add(by_e, cw * over_e);
        Partials {
            value: k * shape,
            period: ks * TAU * d / (p * p),
            semi_amplitude: shape,
            e_cos: k * (-sin_theta).mul_add(by_h, 1.0),
            e_sin: -k * sin_theta * by_k,
            conjunction: ks * TAU / p,
        }
    }

    /// The derivatives of the mean anomaly at conjunction in `e` and `w`:
    /// `-df/de / g` and `-1 / g` there.
    pub(crate) fn mean_c_partials(&self) -> (f64, f64) {
        let root = self.kepler.root();
        let dc = self.distance_c;
        let g = root / (dc * dc);
        let df_de = self.sin_c * (dc + root * root) / (root * dc * dc);
        (-df_de / g, -1.0 / g)
    }
}

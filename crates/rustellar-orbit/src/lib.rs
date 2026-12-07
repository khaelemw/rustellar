//! Keplerian orbits: Kepler's equation solved to full double precision,
//! the base of radial-velocity and astrometric orbit models.
//!
//! In this crate:
//!
//! - [`Kepler`]: the eccentric and true anomalies at any mean anomaly, for
//!   any eccentricity in `[0, 1)`, to about an ulp, including near
//!   `e = 1` where the textbook iteration loses most of its digits; and
//!   [`Kepler::anomalies_many`] for many at once, on threads.
//! - [`Anomalies`]: the eccentric anomaly with its sine and cosine, and the
//!   true anomaly's sine and cosine, as orbit models use them.
//! - [`Orbit`]: one Keplerian orbit and the radial velocity it gives its
//!   star, without the textbook formula's cancellation near `e = 1`.
//! - [`RvFit`]: orbits fitted to radial velocities from one or more
//!   datasets, each with its own offset and optionally jitter, and an
//!   optional linear trend; [`RvResult`] holds the fit and its covariance.
//! - [`Joker`]: The Joker (Price-Whelan et al. 2017): the posterior of an
//!   orbit from a few velocities, however multimodal, by rejection sampling
//!   with `K`, the offsets and a trend marginalised under [`JokerPrior`].
//! - [`AstrometricPeriodogram`]: astrometric orbits from positions or
//!   along-scan measurements ([`Astrometry`]): at each trial period,
//!   eccentricity and time of periastron, the fall in `chi^2` with the
//!   Thiele-Innes constants and the linear background (offsets, proper
//!   motion, acceleration, jerk, parallax) fitted exactly;
//!   [`AstrometricPeriodogram::fit`] at one trial, with the covariance;
//!   a jitter fixed ([`Astrometry::with_jitter`]) or estimated with the fit
//!   ([`AstrometricPeriodogram::fit_with_jitter`], [`JitterEstimate`]);
//!   the highest peak's false-alarm probability
//!   ([`AstrometricPeriodogram::false_alarm_probability`]);
//!   [`AstrometricOrbit`] between Thiele-Innes and Campbell elements.
//!
//! Angles are in radians. Nothing here is tied to an instrument or a
//! catalogue.
//!
//! # Examples
//!
//! ```
//! use rustellar_orbit::Kepler;
//!
//! // A highly eccentric orbit just past periastron.
//! let kepler = Kepler::new(0.999)?;
//! let m = 1e-6;
//! let e_anomaly = kepler.eccentric_anomaly(m);
//! // M = E - e sin E, to the last digit.
//! let back = 0.001 * e_anomaly + 0.999 * (e_anomaly - e_anomaly.sin());
//! assert!((back - m).abs() < 1e-18);
//! # Ok::<(), rustellar_orbit::OrbitError>(())
//! ```

mod astrometry;
mod error;
mod grouped;
mod joker;
mod kepler;
mod lanes;
mod lm;
mod orbit;
mod rng;
mod rv;

#[cfg(test)]
mod tests;

pub use astrometry::{
    AstrometricFit, AstrometricLikelihood, AstrometricOrbit, AstrometricParameter,
    AstrometricPeriodogram, AstrometricPeriodogramResult, Astrometry, JitterEstimate, Motion,
    Noise,
};
pub use error::OrbitError;
pub use joker::{Joker, JokerPrior, JokerSample, JokerSamples, PriorSample};
pub use kepler::{Anomalies, Kepler};
pub use orbit::Orbit;
pub use rv::{RvData, RvFit, RvParameter, RvResult, Termination};

// The README's example, compiled and run as a doctest.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

//! Joint radial-velocity, transit and astrometric posteriors: one
//! companion's orbit from light curves or astrometry and radial velocities
//! together, sampled by ensemble MCMC.
//!
//! A transit fixes the time of conjunction, the period (with more than one
//! transit), `k`, the impact parameter and, through the duration, a mix of
//! `a / R*`, `e` and `w`; the velocities fix the period, `K`, `e` and `w`.
//! Together (with a prior on the star's density, if known) they give the
//! orbit's inclination and so the planet's true mass. This crate builds
//! that posterior from the transit model of `rustellar-model` and the
//! radial-velocity model of `rustellar-orbit`, for the samplers of
//! `rustellar-mcmc`. Astrometry gives the inclination too, and with the
//! velocities the distance from the orbit alone: the star's orbit on the
//! sky shares the velocities' period, eccentricity, `w` and conjunction,
//! its background (offsets, proper motion, parallax) marginalised by
//! `rustellar-orbit`'s `AstrometricLikelihood`. Nothing is tied to an
//! instrument.
//!
//! In this crate:
//!
//! - [`JointPosterior`]: the posterior, from any number of light curves
//!   (limb darkening per band, a baseline per curve, optional exposure
//!   averaging) and velocity datasets (an offset each, optionally a
//!   jitter) or one astrometric dataset, with an optional linear trend,
//!   priors on any coordinate
//!   ([`Coordinate`]), a stellar density prior and coordinates held fixed;
//!   it implements [`rustellar_mcmc::LogProbability`].
//! - [`JointParams`]: every parameter at one point, to and from the
//!   sampled coordinates; [`LogLikelihoods`]: each dataset's
//!   log-likelihood.
//! - Derived quantities: the star's density, the inclination, the planet's
//!   mass and the orbital parallax.
//!
//! # Examples
//!
//! ```
//! use rustellar_joint::{Coordinate, JointPosterior};
//! use rustellar_orbit::RvData;
//!
//! let rv = RvData::new(vec![0.0, 1.0, 2.0, 3.0], vec![1.0, -1.0, 1.0, -1.0], vec![0.5; 4])?;
//! let posterior = JointPosterior::new().with_velocities(rv, false)?.circular();
//! let names: Vec<String> = posterior.coordinates().iter().map(|c| c.name()).collect();
//! assert_eq!(names, ["t0", "period", "K", "offset_0"]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod error;
mod posterior;
mod rng;

#[cfg(test)]
mod tests;

pub use error::JointError;
pub use posterior::{Coordinate, JointParams, JointPosterior, LogLikelihoods};

// The README's example, compiled and run as a doctest.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

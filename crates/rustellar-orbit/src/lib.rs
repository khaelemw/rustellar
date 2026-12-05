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

mod error;
mod kepler;
mod lm;
mod orbit;
mod rv;

#[cfg(test)]
mod tests;

pub use error::OrbitError;
pub use kepler::{Anomalies, Kepler};
pub use orbit::Orbit;
pub use rv::{RvData, RvFit, RvParameter, RvResult, Termination};

// The README's example, compiled and run as a doctest.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

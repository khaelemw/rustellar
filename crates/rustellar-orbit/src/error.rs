use std::fmt;

/// Why an orbit could not be set up.
///
/// New variants may be added in minor releases, so a `match` on this type
/// needs a wildcard arm.
///
/// # Examples
///
/// ```
/// use rustellar_orbit::{Kepler, OrbitError};
///
/// assert_eq!(Kepler::new(1.0).unwrap_err(), OrbitError::Eccentricity);
/// assert_eq!(
///     OrbitError::Eccentricity.to_string(),
///     "the eccentricity must be at least 0 and below 1"
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum OrbitError {
    /// The eccentricity is not in `[0, 1)` (or is NaN).
    Eccentricity,
}

impl fmt::Display for OrbitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Eccentricity => write!(f, "the eccentricity must be at least 0 and below 1"),
        }
    }
}

impl std::error::Error for OrbitError {}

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
    /// The period is not finite and positive.
    Period,
    /// A value is not finite.
    NotFinite,
    /// Inputs that go together are not as long as each other.
    Lengths,
    /// There are no data.
    NoData,
    /// A velocity's standard error is not finite and positive.
    Errors,
    /// An orbit, dataset or parameter that the fit does not have.
    Index,
    /// No more velocities than parameters fitted.
    TooFewPoints,
    /// A prior's bounds or scales are not valid.
    Prior,
    /// A correlation is not in `(-1, 1)`.
    Correlation,
    /// The data cannot constrain every parameter of the model.
    Degenerate,
    /// A jitter is not finite and at least 0.
    Jitter,
    /// An option for measurements along a scan given other measurements.
    AlongScanOnly,
}

impl fmt::Display for OrbitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Eccentricity => write!(f, "the eccentricity must be at least 0 and below 1"),
            Self::Period => write!(f, "the period must be finite and positive"),
            Self::NotFinite => write!(f, "a value is not finite"),
            Self::Lengths => write!(f, "inputs that go together differ in length"),
            Self::NoData => write!(f, "there are no data"),
            Self::Errors => write!(f, "the standard errors must be finite and positive"),
            Self::Index => write!(f, "no such orbit, dataset or parameter in the fit"),
            Self::Prior => write!(f, "the prior's bounds or scales are not valid"),
            Self::Correlation => write!(f, "a correlation must be above -1 and below 1"),
            Self::Degenerate => write!(f, "the data cannot constrain every parameter"),
            Self::Jitter => write!(f, "a jitter must be finite and at least 0"),
            Self::AlongScanOnly => write!(f, "that needs measurements along a scan"),
            Self::TooFewPoints => write!(f, "there must be more velocities than parameters fitted"),
        }
    }
}

impl std::error::Error for OrbitError {}

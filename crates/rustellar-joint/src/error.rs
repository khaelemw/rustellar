use std::fmt;

/// Why a joint posterior could not be set up or started.
///
/// New variants may be added in minor releases, so a `match` on this type
/// needs a wildcard arm.
///
/// # Examples
///
/// ```
/// use rustellar_joint::JointError;
///
/// assert_eq!(
///     JointError::Band.to_string(),
///     "bands are numbered from 0 with none skipped"
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum JointError {
    /// A limb-darkening band more than one past the highest so far.
    Band,
    /// A coordinate the model does not sample.
    Coordinate,
    /// A value that is not finite.
    NotFinite,
    /// A prior's parameters are not valid.
    Prior,
    /// Values that go with the coordinates or data are too few or too many.
    Lengths,
    /// Too few starting points fell inside the posterior's support.
    Walkers,
    /// Astrometry and light curves together: each gives the inclination,
    /// which this posterior does not reconcile.
    Inclination,
}

impl fmt::Display for JointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Band => write!(f, "bands are numbered from 0 with none skipped"),
            Self::Coordinate => write!(f, "the model does not sample that coordinate"),
            Self::NotFinite => write!(f, "a value is not finite"),
            Self::Prior => write!(f, "a prior's parameters are not valid"),
            Self::Lengths => write!(f, "values do not match the coordinates or data in number"),
            Self::Walkers => write!(f, "too few starting points fell inside the support"),
            Self::Inclination => write!(
                f,
                "astrometry and light curves both give the inclination: use one or the other"
            ),
        }
    }
}

impl std::error::Error for JointError {}

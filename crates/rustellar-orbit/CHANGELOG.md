# Changelog

All notable changes to this crate are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## 0.2.0 - 2026-12-18

### Added

- `AstrometricPeriodogram::with_groups`: a faster `run` for measurements
  that come in groups close in time. The orbit is evaluated once per group
  to first order in each measurement's offset, the fall comes from
  per-group normal equations (exact QR where they lose digits), and
  Kepler's equation is solved in vectorisable blocks of four lanes, each
  checked against its residual and solved again by `Kepler` if it falls
  short. Off by default; `fit`, `delta_chi_squared` and `likelihood` are
  unchanged.
- Astrometric jitter: `Astrometry::with_jitter` (a standard deviation added
  in quadrature to every error), and `AstrometricPeriodogram::fit_with_jitter`
  and `fit_background_with_jitter` estimating it by maximum likelihood or
  restricted maximum likelihood (`JitterEstimate`), with the linear
  parameters profiled; `AstrometricFit::log_likelihood`, `jitter` and
  `jitter_standard_error`; `OrbitError::Jitter`.
- `AstrometricPeriodogram::false_alarm_probability` and
  `false_alarm_level` for a periodogram of circular orbits (Baluev 2008
  with four parameters at one frequency), with `Noise::{Scaled, Known}`.
- `Motion::Jerk`: a cubic term in the motion, with
  `AstrometricParameter::RaJerk` and `DecJerk`.
- `Astrometry::with_along_scan_parallax_factors`: one parallax factor per
  along-scan measurement, as along-scan catalogues publish them, in place
  of a pair projected on the sky; `OrbitError::AlongScanOnly`.
- `AstrometricPeriodogram::with_known_orbits`: orbits of given period,
  eccentricity and time of periastron whose Thiele-Innes constants join the
  background, for joint fits of several companions and a scan for one more;
  `AstrometricParameter::KnownA` to `KnownG` and
  `AstrometricFit::known_orbits`.

### Changed

- `Motion` and `AstrometricParameter` are `#[non_exhaustive]`, and have new
  variants: a breaking change for an exhaustive `match` on them.

## 0.1.0 - 2026-12-06

Initial release: Kepler's equation, radial-velocity orbits and fits, The Joker, and astrometric orbits.

### Added

- `Kepler`: the eccentric and true anomalies for any mean anomaly and any
  eccentricity in [0, 1), to about an ulp; `anomalies_many` on threads.
- `Anomalies`, `OrbitError`.
- `Orbit`: one Keplerian orbit's radial velocity, without the textbook
  formula's cancellation near e = 1; from the time of conjunction or of
  periastron.
- `RvFit`, `RvData`, `RvParameter`, `RvResult`, `Termination`: orbits
  fitted to radial velocities from several datasets, with offsets, jitter
  (maximum likelihood) and a trend; variable projection, analytic
  derivatives and the covariance.
- `Joker`, `JokerPrior`, `PriorSample`, `JokerSample`, `JokerSamples`: The
  Joker's rejection sampling of sparse radial-velocity posteriors, with
  the linear parameters marginalised.
- `Astrometry`, `AstrometricPeriodogram`, `AstrometricPeriodogramResult`,
  `AstrometricFit`, `AstrometricOrbit`, `AstrometricParameter`, `Motion`:
  astrometric orbits from positions or along-scan measurements, a
  periodogram over the Thiele-Innes constants and a linear background, the
  linear fit with its covariance, and Campbell elements.
- `AstrometricLikelihood` (from `AstrometricPeriodogram::likelihood`): an
  astrometric orbit's log-likelihood with the background marginalised.
- `OrbitError::Correlation` and `OrbitError::Degenerate`.

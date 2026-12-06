# Changelog

All notable changes to this crate are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## 0.1.0 - Unreleased

Initial release: Kepler's equation, and radial-velocity orbits.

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

# Changelog

All notable changes to this crate are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## 0.1.0 - Unreleased

Initial release: Kepler's equation.

### Added

- `Kepler`: the eccentric and true anomalies for any mean anomaly and any
  eccentricity in [0, 1), to about an ulp; `anomalies_many` on threads.
- `Anomalies`, `OrbitError`.

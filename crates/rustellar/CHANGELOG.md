# Changelog

All notable changes to this crate are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## 0.1.2 - 2026-12-18

### Changed

- Requires `rustellar-orbit` 0.2.0 and `rustellar-joint` 0.1.1.
  `rustellar::orbit` gains jitter, false-alarm probabilities, jerk,
  along-scan parallax factors, known orbits and a grouped scan; `Motion`
  and `AstrometricParameter` are now `#[non_exhaustive]`.

## 0.1.1 - 2026-12-06

### Added

- The `orbit` feature: `rustellar-orbit` as `rustellar::orbit` (also in
  `full`).
- The `joint` feature: `rustellar-joint` as `rustellar::joint` (also in
  `full`).

### Changed

- Requires the 0.1.1 releases of `rustellar-core`, `-model`, `-bls`,
  `-detrend`, `-tls`, `-ls`, `-fit`, `-mcmc` and `-vet`.
- README: points to each tool's How it compares section.

## 0.1.0 - 2026-11-23

Initial release.

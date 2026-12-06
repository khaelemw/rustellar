# Changelog

All notable changes to this crate are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## 0.1.1 - 2026-12-06

### Added

- `transit::JointPosterior`: the posterior of one transit given several
  light curves, shared as a `rustellar_fit::JointFit` shares them, with
  priors on any `JointCoordinate`, the stellar density prior, and walkers
  from a `JointResult`.

### Changed

- Needs `rustellar-fit` 0.1.1.
- README: the comparisons with other packages are in one section, How it
  compares, with each package in its own row or column, named in full, and
  the better value in bold.

## 0.1.0 - 2026-11-23

Initial release.

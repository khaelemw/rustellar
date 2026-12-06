# Changelog

All notable changes to this crate are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## 0.1.1 - 2026-12-06

### Added

- `JointFit`: one transit fitted to several light curves at once, the
  orbit (and the radius ratio, unless `with_separate_radius_ratios`)
  shared, the limb darkening and baseline each light curve's own, each
  light curve with its own exposure, bounds and threads. `JointResult`
  gives each light curve's `FitResult`, the joint covariance
  (`JointParameter` labels) and the total chi-squared.
- `FitError::NoLightCurves`.

### Changed

- README: the comparisons with other packages are in one section, How it
  compares, with each package in its own row or column, named in full, and
  the better value in bold.

### Fixed

- With `LimbDarkeningBounds::Valid` and one limb-darkening coefficient
  fixed, a step past the valid range moved both coefficients onto it and
  then kept only the free one's new value, leaving the pair outside the
  range. Only the free one moves now.

## 0.1.0 - 2026-11-23

Initial release.

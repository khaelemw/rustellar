# Changelog

All notable changes to this crate are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## 0.1.1 - 2026-12-06

### Added

- `Multiband` (`BandModel`): one periodogram over several bands, each band
  with its own offset, and either one sinusoid for every band (`Shared`)
  or each band its own (`Independent`), fitted exactly without
  regularisation; its power in every normalisation, peaks refined off the
  grid, and each band's sinusoid with standard errors.
- `LsError::NoBands`.
- `Multiband::power_fast`: the multiband power on an even grid, every
  power within a tolerance, from each band's non-uniform FFTs, exact
  wherever the error bound fails (both band models).
- `Multiband::false_alarm_probability` and `false_alarm_level`: for the
  shared sinusoid Baluev (2008) with each band's offset in the reference
  fit; for independent sinusoids the exact single-frequency probability
  (a beta tail with integer first parameter, a finite sum) and the naive
  count. `LsError::OneSinusoidOnly`.

### Changed

- Where the sinusoid's terms nearly depend on each other (few points,
  aliases, frequencies below 1 / T), the fit is made with the terms in
  double-double and projected by Gram-Schmidt twice: the power keeps its
  digits at any independence, where it lost about a rounding of the terms
  over the independence (3e-14 of the peak on three points). The power at
  every other frequency is unchanged, bit for bit.
- README: the comparisons with other packages are in one section, How it
  compares, with each package in its own row or column, named in full, and
  the better value in bold.

## 0.1.0 - 2026-11-23

Initial release.

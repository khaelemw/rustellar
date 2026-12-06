# Changelog

All notable changes to this crate are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## 0.1.1 - 2026-12-06

### Added

- `sampling_aliases` (`SamplingOptions`, `SamplingAliases`,
  `SamplingAliasRow`, `SamplingAlias`): the candidate at each period its
  frequency could be confused with by the sampling, `1 / |1 / P + k
  f_s|` for the strongest peaks `f_s` of the light curve's own spectral
  window, each searched in phase and refined, with its fit, evidence and
  chi-squared against the refined candidate's.
- `spectral_window` and `window_peaks` (`WindowPeak`): the window of the
  light curve's times, exactly, and its strongest peaks.

### Changed

- README: the comparisons with other packages are in one section, How it
  compares, with each package in its own row or column, named in full, and
  the better value in bold.

## 0.1.0 - 2026-11-23

Initial release.

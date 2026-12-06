# Changelog

All notable changes to this crate are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## 0.1.1 - 2026-12-06

### Added

- `Epoch::tcb_to_tdb` and `Epoch::tdb_to_tcb` (with the Julian date of
  the times' zero), `TimeDelta::tcb_to_tdb` and `tdb_to_tcb`,
  `LightCurve::tcb_to_tdb` and `tdb_to_tcb`, and `L_B`: barycentric
  coordinate time to dynamical time and back (IAU 2006 Resolution B3),
  each the exact value rounded once.

### Changed

- README: the comparisons with other packages are in one section, How it
  compares, with each package in its own row or column, named in full, and
  the better value in bold.

## 0.1.0 - 2026-11-23

Initial release.

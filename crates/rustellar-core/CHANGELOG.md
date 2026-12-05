# Changelog

All notable changes to this crate are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## 0.1.1 - Unreleased

### Added

- `Epoch::tcb_to_tdb` and `Epoch::tdb_to_tcb` (with the Julian date of
  the times' zero), `TimeDelta::tcb_to_tdb` and `tdb_to_tcb`,
  `LightCurve::tcb_to_tdb` and `tdb_to_tcb`, and `L_B`: barycentric
  coordinate time to dynamical time and back (IAU 2006 Resolution B3),
  each the exact value rounded once.

## 0.1.0 - 2026-11-23

Initial release.

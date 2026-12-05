# Changelog

All notable changes to this crate are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## 0.1.1 - Unreleased

### Added

- `Multiband` (`BandModel`): one periodogram over several bands, each band
  with its own offset, and either one sinusoid for every band (`Shared`)
  or each band its own (`Independent`), fitted exactly without
  regularisation; its power in every normalisation, peaks refined off the
  grid, and each band's sinusoid with standard errors.
- `LsError::NoBands`.

## 0.1.0 - 2026-11-23

Initial release.

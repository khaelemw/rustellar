# Changelog

All notable changes to this crate are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## 0.1.1 - 2026-12-06

### Changed

- `with_eccentricity` and an eccentric orbit's contacts search for the
  transit only within the true anomalies where the planet can be over the
  star (`r |cos(w + f)| < 1 + k` with `r >= a (1 - e)`), not over the
  whole orbit, scanning 64 points there rather than 2,048 round the orbit,
  with the same contacts.
- README: the comparisons with other packages are in one section, How it
  compares, with each package in its own row or column, named in full, and
  the better value in bold.

## 0.1.0 - 2026-11-23

Initial release.

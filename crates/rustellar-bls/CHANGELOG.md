# Changelog

All notable changes to this crate are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## 0.1.1 - Unreleased

### Added

- `Method::Exact` (`SearchOptions::with_method`): the exact search at every
  period, over every mid-transit time and every duration from the shortest
  to the longest given, with no phase bins, for sparse light curves; with
  the fewest points a box must hold (`min_in_transit`), which the
  refinement of the peaks honours too.
- `Method::Exact`'s `longest_scale` (`LongestScale`): a longest box that
  grows with the cube root of the period, as a transit's duration does.

## 0.1.0 - 2026-11-23

Initial release.

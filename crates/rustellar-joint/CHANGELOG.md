# Changelog

All notable changes to this crate are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## 0.1.1 - 2026-12-18

### Changed

- Requires `rustellar-orbit` 0.2.0.

## 0.1.0 - 2026-12-06

Initial release: joint radial-velocity, transit and astrometric posteriors.

### Added

- `JointPosterior`: one orbit's posterior from light curves and radial
  velocities, for `rustellar-mcmc`'s samplers: limb darkening per band, a
  baseline per light curve, an offset and optional jitter per velocity
  dataset, an optional trend, priors, a stellar density prior and fixed
  coordinates; the star's density, the inclination and the planet's mass
  at any point; starting walkers.
- `JointPosterior::with_astrometry`: the star's orbit on the sky with the
  velocities, its background marginalised (`rustellar-orbit`'s
  `AstrometricLikelihood`); the inclination from it, and
  `orbital_parallax`.
- `Coordinate`, `JointParams`, `LogLikelihoods`, `JointError`.

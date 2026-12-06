# rustellar-joint

Joint radial-velocity, transit and astrometric posteriors in pure Rust:
one companion's orbit from light curves or astrometry and radial
velocities together, sampled by ensemble MCMC.

Part of [rustellar](https://github.com/khaelemw/rustellar). Use it on its own, or through the
`rustellar` crate with the `joint` feature.

```toml
[dependencies]
# Through the umbrella crate:
rustellar = { version = "0.1", features = ["joint"] }
# Or this crate alone:
rustellar-joint = "0.1"
```

**Status:** version 0.1. The API may still change before 1.0.

## Statement of need

A transit gives a planet's radius, its time of conjunction and, through
the transit's shape, a mix of `a / R*`, the inclination, the eccentricity
and the argument of periastron; radial velocities give the period, the
eccentricity, the argument of periastron and `K`, so the mass times the
sine of the inclination. Only together do they give the planet's true mass
and density, and each constrains the other's orbit: the velocities fix the
eccentricity the transit's duration depends on. This crate is that joint
posterior, built from `rustellar-model`'s transit model and
`rustellar-orbit`'s radial-velocity model on one shared orbit, for
`rustellar-mcmc`'s samplers.

Astrometry does the same for companions that do not transit: the star's
orbit on the sky gives the inclination (and which way the star goes
round), so with the velocities the true mass; and its size against `K`
gives the distance from the orbit alone, to set against the parallax.

## What it does

- `JointPosterior`: the posterior from any number of light curves and
  velocity datasets, sharing the time of mid-transit (conjunction), the
  period, and `sqrt(e) cos w` and `sqrt(e) sin w` (uniform in both is
  uniform in `e` and `w`), with `w` the star's argument of periastron as
  radial-velocity codes and batman take it (the planet transits at
  `f = pi / 2 - w`).
  - Light curves: `k`, `a / R*` and the impact parameter shared; Kipping's
    (2013) `q1` and `q2` per band, a baseline per curve, and optionally
    the model averaged over each exposure.
  - Velocities: `K` shared; an offset per dataset and optionally a jitter
    (added in quadrature to the errors); optionally a linear trend.
  - Astrometry (`with_astrometry`, one dataset of positions or along-scan
    measurements, in place of light curves): the star's (photocentre's)
    orbit on the sky, its semi-major axis, `cos i` (isotropic when
    uniform) and the ascending node, with the velocities' `w`. Its
    background (offsets, proper motion, an acceleration, the parallax) is
    marginalised exactly by `rustellar-orbit`'s `AstrometricLikelihood`, so
    it adds three coordinates, not eight.
  - Flat priors within each coordinate's range unless set (`Prior` from
    `rustellar-mcmc`), a normal prior on the star's density, and any
    coordinate held fixed.
  - The log-likelihood is normalised, per dataset (`log_likelihoods`), so
    jitter is fitted correctly.
- `JointParams`: every parameter at one point, to and from the sampled
  coordinates (`point`, `params_at`).
- Derived at any point: the star's density, the inclination (the
  transit's or the astrometry's), the planet's mass from `K`, the period,
  `e` and the inclination for a given stellar mass (the mass function
  solved exactly, not in the small-mass limit), and with astrometry the
  orbital parallax (the astrometric semi-major axis over the star's orbit
  in AU from `K`).
- `walkers`: starting points about a centre, all inside the support.

```rust
use rustellar_joint::{Coordinate, JointPosterior};
use rustellar_mcmc::transit::Prior;
use rustellar_orbit::RvData;

let rv = RvData::new(vec![0.0, 1.0, 2.0, 3.0], vec![1.0, -1.0, 1.0, -1.0], vec![0.5; 4])?;
let posterior = JointPosterior::new()
    .with_velocities(rv, true)?
    .with_prior(Coordinate::Period, Prior::normal(2.0, 0.01)?)?;
assert_eq!(posterior.coordinates().len(), 7);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## How it compares

Against exact values (mpmath at 40 digits) and against the same
posteriors written with batman 2.5.1, exoplanet-core 0.4.0 and numpy 2.4.3
and sampled by zeus 2.5.4. Each package is named in full. Every table
gives errors, gaps or times, so lower is better, and the better value is
in **bold**.

### Accuracy

The log-likelihood at 300 points about the truth of a synthetic planet (a
light curve of 400 points and 30 velocities from two instruments;
`tests/joint.rs`), against the exact value: the velocities' from mpmath at
40 digits, with exoplanet-core 0.4.0's (radvel's conversion from the time
of conjunction) alongside, as relative errors; the light curve's from the
sky separations at 40 digits and exoplanet-core's full-precision flux,
with batman 2.5.1's alongside, as differences in `ln L`:

| Worst error | rustellar-joint | Other package | Its error |
|---|--:|---|--:|
| Light curve, in `ln L` | **5.2e-11** | batman 2.5.1 | 2.4e-3 |
| Velocities, relative | **3.1e-15** | exoplanet-core 0.4.0 | 3.7e-14 |

batman's error comes from its default tolerance on the flux, 1 ppm.

The posterior, sampled from 40 walkers (differential evolution with the
snooker move a fifth of the time, 20,000 steps, the first 5,000
discarded), against zeus 2.5.4 on the same log-probability written with
batman and exoplanet-core (eight chains of 20,000 steps pooled; 14
coordinates and the star's density and the inclination): the worst gap
of any percentile of rustellar-joint's posterior from zeus's, in zeus's
sigma, beyond zeus's own chains' spread:

| Percentiles | Seed 11 (the test) | Worst of 20 seeds | Median of 20 seeds | The test allows |
|---|--:|--:|--:|--:|
| 16th, 50th and 84th | 0.034 | 0.079 | 0.029 | 0.15 |
| 2.5th and 97.5th | 0.044 | 0.156 | 0.035 | 0.3 |

The chain takes about 9 seconds on 8 threads.

#### Astrometry with velocities

The log-likelihood at 300 points about the truth of a synthetic star with
a dark companion (40 two-dimensional positions with correlated errors,
parallax and proper motion; 40 velocities from two instruments;
`tests/astrometry.rs`), against the exact value (mpmath, 40 digits; the
astrometric orbit from its three-dimensional geometry rather than
Thiele-Innes constants, the background solved from the normal
equations):

| Worst error | rustellar-joint | Other package | Its error |
|---|--:|---|--:|
| Astrometry, in `ln L` | **7.1e-14** | numpy 2.4.3 (`lstsq`) | 2.1e-13 |
| Velocities, relative | **2.0e-14** | exoplanet-core 0.4.0 | 1.3e-13 |

The reference script also checks the convention numerically: the star's
motion away from the observer, differentiated, is its radial velocity to
2.5e-10 of `K`.

The posterior, sampled as above, against zeus 2.5.4 on the same
log-probability written in numpy and exoplanet-core (eight chains of
20,000 steps pooled; 11 coordinates, the inclination, the orbital
parallax and the companion's mass for a star of one solar mass): the
worst gap of any percentile of rustellar-joint's posterior from zeus's, in
zeus's sigma, beyond zeus's own chains' spread:

| Percentiles | Seed 11 (the test) | Worst of 20 seeds | Median of 20 seeds | The test allows |
|---|--:|--:|--:|--:|
| 16th, 50th and 84th | 0.021 | 0.027 | 0.014 | 0.06 |
| 2.5th and 97.5th | 0.022 | 0.037 | 0.015 | 0.08 |

The chain takes about 4 seconds on 8 threads.

### Speed

One thread, on an AMD Ryzen 7 5700G, Rust 1.99, Python 3.12: the time per
log-probability evaluation of the posteriors above. `cargo validate speed
joint` reruns them.

| Point | rustellar-joint | batman 2.5.1 + exoplanet-core 0.4.0 |
|---|--:|--:|
| The truth | **55.4 µs** | 100.8 µs |
| About the truth | **54.6 µs** | 154.3 µs |

With astrometry:

| Point | rustellar-joint | numpy 2.4.3 + exoplanet-core 0.4.0 |
|---|--:|--:|
| The truth | **9.6 µs** | 368.6 µs |
| About the truth | **9.6 µs** | 376.4 µs |

## References

- Eastman, J., Gaudi, B. S., & Agol, E. 2013, PASP, 125, 83
- Kipping, D. M. 2013, MNRAS, 435, 2152
- Kreidberg, L. 2015, PASP, 127, 1161 (batman)
- Winn, J. N. 2010, in Exoplanets, ed. S. Seager (Univ. of Arizona Press)
- Wright, J. T., & Howard, A. W. 2009, ApJS, 182, 205
- Karamanis, M., Beutler, F., & Peacock, J. A. 2021, MNRAS, 508, 3589 (zeus)

## License

MIT or Apache-2.0.

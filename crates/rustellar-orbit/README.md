# rustellar-orbit

Keplerian orbits in pure Rust: Kepler's equation solved to full double
precision, radial-velocity orbits without the textbook formula's
cancellation, least-squares fits of orbits to radial velocities from
several instruments, The Joker's posteriors for sparse data, and
astrometric orbits: a periodogram and linear fits over the Thiele-Innes
constants, from positions or along-scan measurements.

Part of [rustellar](https://github.com/khaelemw/rustellar). Use it on its own, or through the
`rustellar` crate with the `orbit` feature.

```toml
[dependencies]
# Through the umbrella crate:
rustellar = { version = "0.1", features = ["orbit"] }
# Or this crate alone:
rustellar-orbit = "0.1"
```

**Status:** version 0.1. The API may still change before 1.0.

## Statement of need

Every Keplerian orbit model, for radial velocities, astrometry or
eccentric transits, turns times into positions by solving Kepler's
equation, `M = E - e sin E`, for the eccentric anomaly `E`, usually
millions of times in a fit or a sampler. The usual solvers are fast but
lose digits as the eccentricity nears 1, where `E - e sin E` is a small
difference of nearly equal terms. This crate solves it to about one unit
in the last place for every mean anomaly and every eccentricity below 1,
and faster than the common solvers.

## What it does

- `Kepler`: a solver for one eccentricity in `[0, 1)`. `anomalies(M)`
  gives the eccentric anomaly with its sine and cosine and the true
  anomaly's sine and cosine (`Anomalies`); `eccentric_anomaly` and
  `true_anomaly` give one each. Any mean anomaly is accepted: it is
  reduced to `[-pi, pi]` with 2 pi in two parts.
- The method: Markley's (1995) starter and fifth-order correction, with
  the residual `M - (E - e sin E)` formed as `(1 - e) E + e (E - sin E) -
  M` from series where `E` is small and `e` large, so nothing cancels;
  Newton steps follow wherever the correction was large. The true anomaly
  uses `1 - e cos E = (1 - e) + e (1 - cos E)` and
  `sqrt(1 - e^2) = sqrt((1 - e)(1 + e))`, so it keeps its precision too.
- `anomalies_many` and `anomalies_into` solve many mean anomalies at once,
  on threads, the same to the bit on any number. From 64 at a time they
  start from a table made for the eccentricity (Taylor series of the
  inverse of Kepler's equation about 65 points, as Brandt et al. 2021
  tabulate it) and need only a Halley step, which halves the time.

- `Orbit`: one Keplerian orbit (`P`, `K`, `e`, the star's `w`, and the
  time of conjunction, or of periastron) and the star's radial velocity,
  formed as `K sqrt(1 - e^2) / (1 - e cos E) (sqrt(1 - e^2) cos E cos w -
  sin E sin w)` so nothing cancels near apoastron as `e -> 1`, with times
  reduced by whole periods by a fused multiply-add.
- `RvFit`: orbits fitted to radial velocities from one or more datasets
  (`RvData`), each with its own offset and optionally its jitter, and an
  optional linear trend; any parameter can be held, and an orbit held
  circular. The orbits are fitted in `P`, `K`, `e cos w`, `e sin w` and the
  time of conjunction, smooth at every eccentricity including 0.
  - Variable projection (Golub & Pereyra 1973, with Kaufman's 1975
    Jacobian): each `K`, the offsets and the trend are solved for at every
    step of the nonlinear parameters, which widens the basin of convergence
    a long way; then Levenberg-Marquardt on every parameter at once, with
    analytic derivatives and QR (no normal equations), to the rounding
    floor.
  - Jitter by maximum likelihood, by turns with the rest (orthogonal to
    them in the Fisher information).
  - `RvResult`: the fit, the covariance `(J^T J)^-1` and each jitter's
    Fisher error; the errors of `e`, `w` and the time of periastron
    propagated from them; the log-likelihood and the residuals.

- `Joker`: The Joker (Price-Whelan et al. 2017, 2020), the posterior of
  an orbit from a few velocities however multimodal: prior samples of the
  period (log-uniform), eccentricity (beta, Kipping 2013's by default),
  `w` and the mean anomaly at a reference time (uniform), and the jitter
  (fixed or log-normal), each scored by its likelihood with `K`, the
  offsets and an optional trend integrated out under Gaussian priors
  (`JokerPrior`; `K`'s scaled with `P^(-1/3) / sqrt(1 - e^2)`), kept with
  probability its likelihood over the best, and given linear parameters
  drawn from their conditional posterior. Each marginal likelihood costs
  `O(n L^2)`, from the QR of the whitened, prior-scaled design matrix on
  the identity, with no cancellation; on threads, the same for a seed on
  any number.

- `AstrometricPeriodogram`: astrometric orbits from two-dimensional
  positions (with correlated errors) or one-dimensional measurements along
  scan directions (`Astrometry`), over a linear background: offsets, a
  proper motion, optionally an acceleration and a jerk (`Motion`: a
  polynomial of degree up to 3 in time, as the 7- and 9-parameter
  accelerating solutions use; constant-shifted forms of those terms span
  the same columns), and the parallax
  from parallax factors the caller supplies (in right ascension and
  declination, or one along each scan as along-scan catalogues publish
  them). At a trial period,
  eccentricity and time of periastron the orbit is linear in its four
  Thiele-Innes constants (as in Wright & Howard 2009), so the best orbit
  and background there are a least-squares solve; `run` scores a grid of
  trials by the fall in `chi^2` from the background alone, on threads (the
  same on any number). The background's QR is computed once; each trial
  projects the orbit's four columns out of it and sums the squares of the
  residual's components along them, so the fall is computed directly,
  never as a difference of two `chi^2`. Circular trials need one time of
  periastron per period (it is absorbed in the constants).
  - `with_groups(max_gap)`: for measurements that come in groups close in
    time (each within `max_gap` of the one before), `run` evaluates the
    orbit once per group, at its inverse-variance-weighted time and to
    first order in each measurement's offset from it, and scores each
    trial from sums made once per group (the normal equations of the four
    constants against the background's orthonormal basis), with Kepler's
    equation solved for every group and time of periastron at once in a
    branch-free form the compiler vectorises. A trial whose columns lie
    nearly in the background's span (a Cholesky pivot below `1e-8` of its
    diagonal) is scored by the exact QR. On along-scan data in groups of
    nine within a minute (8 datasets, 558 to 1,663 measurements), the
    falls stayed within `1.6e-6` of the exact scan's, with the same best
    trial at every period; 27 times faster on a generic x86-64 build, 41
    with AVX2 and FMA enabled. `fit` and `likelihood` stay exact.
  - `fit` at one trial and `fit_background` with no orbit
    (`AstrometricFit`): every linear parameter with its covariance, by QR,
    and the Campbell elements' covariance propagated from it.
  - `with_known_orbits`: orbits of given period, eccentricity and time of
    periastron whose Thiele-Innes constants join the linear background, so
    several companions are fitted together (each orbit is linear in its
    own four constants, as Wright & Howard 2009 use for several planets):
    `fit` is then the joint fit of the known orbits and the trial one,
    `fit_background` the known orbits alone, and `run` scans for one more
    orbit with the known orbits' constants fitted at every trial. The
    jitter fits, likelihood and false-alarm probability count their
    columns. The grouped scan holds up to nine background columns; past
    them `run` scans exactly.
  - A jitter: a standard deviation added in quadrature to every
    measurement's error (to both coordinates' for positions, their
    covariance kept), fixed with `Astrometry::with_jitter` (for a
    periodogram at a jitter fitted beforehand) or estimated with the fit by
    `fit_with_jitter` and `fit_background_with_jitter`: by maximum
    likelihood, or by restricted maximum likelihood (Patterson & Thompson
    1971), which allows for the fitted parameters' degrees of freedom (the
    exact form of Baluev 2009's correction). The linear parameters are
    profiled exactly at each trial variance, the slope in it comes from one
    QR (the envelope theorem), and Fisher scoring (Harville 1977) kept in a
    bracket finds its root, in about ten QRs. The jitter's standard error
    is from its Fisher information, and every fit gives its Gaussian
    log-likelihood, for model comparison by the Bayesian information
    criterion.
  - `false_alarm_probability` and `false_alarm_level`: the probability
    that noise alone gives a periodogram of circular orbits a highest
    peak at least as high, by Baluev's (2008) alias-free approximation
    (an upper bound, close for small probabilities) with the four
    Thiele-Innes constants added at one frequency (`d = 4`: the Rice
    factor `tau = W z^(3/2) e^-z`, or its normalised form), for errors
    known (`Noise::Known`) or known but for a common factor
    (`Noise::Scaled`, the normalised periodogram). In logarithms, so
    probabilities far below `1e-16` keep their digits; the background's
    `chi^2` from the residual taken off in double-double.
  - `likelihood` (`AstrometricLikelihood`): the log-likelihood of any
    orbit with the background marginalised exactly (flat priors), for
    sampling an orbit's posterior (as `rustellar-joint` does with radial
    velocities). A background fitted once is taken off the measurements as
    given, in double-double, before whitening; each orbit then costs one
    projection through the background's QR.
  - `AstrometricOrbit`: Thiele-Innes constants to and from Campbell
    elements (`a`, `i`, `w`, `W`), through `A + G`, `B - F`, `A - G` and
    `B + F`, so the inclination is exact face-on and edge-on; and the
    offset at any time, with `cos E - e` as `(1 - e) - (1 - cos E)`.

```rust
use rustellar_orbit::Kepler;

let kepler = Kepler::new(0.3)?;
let a = kepler.anomalies(2.0);
assert!((a.eccentric() - 0.3 * a.sin_eccentric() - 2.0).abs() < 1e-15);
# Ok::<(), rustellar_orbit::OrbitError>(())
```

## How it compares

Against exact values (mpmath at 40 or 50 digits) and against
exoplanet-core 0.4.0, PyTransit 2.6.18, scipy 1.17.1, thejoker 1.3.1,
numpy 2.4.3, htof 1.2.1, orvara 1.2.1 and scipy 1.18.1 run on the same inputs. Each
package has its own column, rustellar-orbit first. Every table gives
errors or times, so lower is better, and the better value in each row is
in **bold**.

### Accuracy

#### Kepler's equation

Against the exact solution (mpmath at 50 digits) on 36,077 inputs
(`tests/kepler.rs`): a grid of eccentricities up to `1 - 2^-52` and mean
anomalies down to `1e-300` and up to pi; 20,000 random pairs with `|M|`
up to 10 pi; 4,000 in the corner where `1 - e` falls to `2^-53` and `M`
to `1e-12`; and 200 mean anomalies up to `1e6` in size. exoplanet-core
0.4.0's solver (Raposo-Pulido & Pelaez 2017 with Brandt et al. 2021's
refinements) ran on the same inputs. The worst error: `E` in units in the
last place (ulp), the sines and cosines relative. exoplanet-core gives the
true anomaly's sine and cosine rather than `E`, so that is its column:

| Inputs | rustellar-orbit, `E` | rustellar-orbit, sines and cosines of `E` | exoplanet-core 0.4.0, true anomaly |
|---|--:|--:|--:|
| Grid | 1 ulp | **4.4e-16** | 2.6e-7 |
| Random | 1 ulp | **5.6e-16** | 6.6e-13 |
| Corner, `e` near 1 | 1 ulp | **3.3e-16** | 1.1e-8 |
| Large `M` | 1 ulp | **3.3e-16** | 3.0e-10 |

The sines of `E` and of the true anomaly are also within 1e-15 of their
own size wherever `M` is within `[-pi, pi]`. (After reducing a larger
`M`, the reduced value is rounded to a float near pi, so a small sine
there is known only to a part in 1e16 of pi.) Solving many at once from
the table is as accurate.

#### Radial velocities

Against the exact velocity (mpmath, 40 digits; `tests/rv.rs`) at 1,980
times round orbits with `e` from 0 to `1 - 1e-9`, including next to
apoastron, each error over the velocity's own sensitivity to rounding its
inputs (`K (1 + e)` plus `dv/dM` times the mean anomaly), in units of the
float epsilon. exoplanet-core 0.4.0's velocity is its Kepler solver with
the usual `K (cos(f + w) + e cos w)` and radvel's conversion from the time
of conjunction:

| e | rustellar-orbit | exoplanet-core 0.4.0 |
|--:|--:|--:|
| 0 | **0.37** | 3.6e8 |
| 0.5 | **0.24** | 2.6e8 |
| 0.9 | **0.08** | 1.4e8 |
| 0.999 | **0.02** | 1.8e7 |
| 1 - 1e-9 | **0.00** | 1.8e4 |

#### Radial-velocity fits

Seven synthetic cases (`tests/rv.rs`): one orbit and two, `e` from 0.02 to
0.85, one to three datasets, a trend, and jitter (one with 14 velocities).
Each is fitted from the same starting guesses by rustellar-orbit and by
scipy 1.17.1 (`least_squares`, method `lm`, tolerances 1e-12, then
`minimize` for jitter) on exoplanet-core's model, and compared with its
exact best fit (Levenberg-Marquardt at 40 digits in mpmath). The worst
parameter's distance from it, in its standard errors:

| Case | rustellar-orbit | scipy 1.17.1 |
|---|--:|--:|
| single | **6.9e-9** | 7.2e-7 |
| eccentric (e = 0.7, two datasets) | **2.1e-8** | 5.3e-5 |
| near circular (e = 0.02) | **2.4e-10** | 6.8e-7 |
| high e (0.85) | **2.1e-8** | 3.0e-5 |
| two orbits and a trend, three datasets | **9.9e-9** | 9.2e-6 |
| jitter, two datasets | **6.5e-10** | 3.1e-6 |
| sparse, jitter (14 velocities) | **1.6e-8** | 1.6e-5 |

The standard errors are within 1.2e-7 of the exact covariance's. The
log-likelihoods match the exact ones to 1e-12; scipy's fall short by up to
5.9e-10.

#### The Joker

The marginal log-likelihood of 5,400 samples over three cases (10
velocities; 12 with a trend; 9 and 6 from two instruments), half from the
prior and half near the truth, some with jitter, against its exact value
(mpmath, 40 digits, the dense `-(r^T B^-1 r + ln det 2 pi B) / 2`;
`tests/joker.rs`), as relative errors. thejoker 1.3.1 ran the same samples
(the two-instrument case has no thejoker column: it puts the second
offset relative to the first, a different prior):

| Case | rustellar-orbit | thejoker 1.3.1, no jitter | thejoker 1.3.1, jitter |
|---|--:|--:|--:|
| single | **6.1e-14** | 5.4e-12 | 21 |
| trend | **4.4e-14** | 4.8e-12 | 4.8 |
| two datasets | 1.0e-13 | - | - |

thejoker 1.3.1 ignores the jitter in its likelihood (it computes the
inflated inverse variances, then uses the original ones), so with jitter
its values are those without. Rejection sampling here keeps samples in
proportion to their likelihood (the kept samples' mean `ln P` agrees with
the likelihood-weighted prior's to 1.9 standard errors over 1,510 kept).

#### Astrometric orbits

Three synthetic cases (`tests/astrometry.rs`): 60 two-dimensional
positions with correlated errors, parallax and a proper motion; 90
along-scan measurements with parallax and an acceleration; and 200
positions with an orbit a fifth the size of the errors. Against exact
values (mpmath, 50 digits, from the original measurements), numpy 2.4.3's
`lstsq` with exoplanet-core's Kepler solver alongside. The fall in `chi^2`
at 150 trials per case, worst relative error:

| Case | rustellar-orbit | numpy 2.4.3 (two fits differenced) |
|---|--:|--:|
| positions | **2.0e-14** | 1.6e-13 |
| along scan, accelerated | **9.6e-14** | 7.4e-8 |
| faint | **2.1e-14** | 2.5e-13 |

The linear fits, worst parameter's error in its standard deviations (htof
1.2.1's `AstrometricFitter` for the background of the two-dimensional
cases):

| Case | Fit | rustellar-orbit | numpy 2.4.3 | htof 1.2.1 |
|---|---|--:|--:|--:|
| positions | background | **9.1e-14** | 8.9e-12 | 1.2e-6 |
| positions | orbit at the truth | **9.6e-14** | 2.8e-11 | - |
| along scan | background | **7.9e-14** | 2.0e-9 | - |
| along scan | orbit at the truth | **6.4e-14** | 2.9e-9 | - |
| faint | background | **4.5e-13** | 4.0e-12 | 8.4e-7 |
| faint | orbit at the truth | **4.2e-13** | 1.0e-10 | - |

htof builds its normal matrix in float32; built in float64 its error falls
to 1.6e-8. The standard errors here are within 1e-5 of the exact ones.

The likelihood's `chi^2` (`AstrometricLikelihood`) at each trial's best
orbit against the exact `chi^2_0` less the exact fall, worst relative
error: positions 2.1e-15, along scan 5.1e-14, faint 1.7e-15. Its
log-likelihood against the exact value in `rustellar-joint`'s tests: 7.1e-14
in `ln L`, numpy's 2.1e-13.

False-alarm probabilities (`tests/astrometry.rs`), on three of the jitter
cases (300 along-scan measurements, 80 positions, 24 along-scan
measurements with an acceleration), each noise, at probabilities from 0.5
to 1e-40: against the same formulas at 80 digits (mpmath's regularised
incomplete beta and gamma functions and its gamma function, independent of
the crate's closed forms), worst error over the probability's own
sensitivity to rounding the fall, and the levels' worst error, against
the same formulas evaluated directly with scipy 1.18.1's `special`:

| | rustellar-orbit | scipy 1.18.1 |
|---|--:|--:|
| Probability, in its conditioning | **1.6** | 5.7e13 (0 below 1e-16) |
| Level, in eps | **2.4** | - |

In 3,000 simulations of noise alone each (100 along-scan measurements, or
100 positions, over 1,500 d with a proper motion and parallax; periods
from 10 to 3,000 d), the fraction of highest peaks at a false-alarm
probability of at most 0.5, 0.1 and 0.01 (scaled noise):

| Data | 0.5 | 0.1 | 0.01 |
|---|--:|--:|--:|
| Along scan | 0.416 | 0.090 | 0.0117 |
| Positions | 0.445 | 0.092 | 0.0103 |

(standard errors 0.009, 0.0055 and 0.0018): an upper bound, close for
small probabilities, as Baluev finds for his. With known noise: 0.339,
0.078, 0.0093 and 0.399, 0.086, 0.0077.

With a jerk in the motion (`tests/astrometry.rs`): 150 along-scan
measurements with an orbit and 60 positions, against the exact fit
(mpmath, 50 digits), worst parameter's error in its standard deviations:
rustellar-orbit **2.3e-13**, numpy 2.4.3's `lstsq` 2.7e-7.

With parallax factors along the scan (`tests/astrometry.rs`): 200
along-scan measurements with an orbit, with no jitter and with one fixed
at 0.07, the background alone and with the orbit, against the exact fit
(mpmath, 50 digits), worst parameter's error in its standard deviations:
rustellar-orbit **2.4e-13**, numpy 2.4.3's `lstsq` 9.9e-12. The same
factors projected on the sky (`ra = f sin(psi)`, `dec = f cos(psi)`)
give 2.4e-13 too, and agree with them to 1e-11 standard deviations on
random scan angles, the jitter fixed or fitted; the factors along the
scan save the projection and enter each measurement exactly.

With two orbits (`tests/astrometry.rs`): 200 along-scan measurements with a
proper motion and 80 positions with an acceleration, each with two orbits,
both known or one known and one the trial, against the exact joint fit
(mpmath, 50 digits), worst parameter's error in its standard deviations:
rustellar-orbit **2.5e-13**, numpy 2.4.3's `lstsq` 1.2e-9.

The offset on eight orbits (`e` from 0 to 0.999, 40 times each), worst
error over the semi-major axis: rustellar-orbit 5.6e-16, orvara 1.2.1's
relative orbit (`calc_offsets`, the same Thiele-Innes convention) 3.8e-15.

#### Astrometric jitter

Four synthetic cases (`tests/astrometry.rs`): 300 along-scan measurements
with errors from 0.05 to 0.3 and a jitter of 0.12 (scan); 80 positions
with correlated errors and a jitter of 0.08 (positions); 120 along-scan
measurements with less noise than their errors (zero); and 24 along-scan
measurements with an acceleration and 11 linear parameters (few). Each is
fitted with the background alone and at the true orbit. The exact jitter
is from mpmath at 50 digits: the likelihood's maximum where its numerical
derivative is zero, independent of the crate's formulas. scipy 1.18.1 ran
the same fits in two ways: `minimize` (BFGS, analytic gradient) over every
parameter and `ln s` together, as a general model fitter does (maximum
likelihood only); and `minimize_scalar` (bounded, `xatol` 1e-12) over
`ln s` with `numpy.linalg.lstsq` inside. The worst relative error in the
jitter over each case's two fits:

| Case | Estimate | rustellar-orbit | scipy 1.18.1, BFGS | scipy 1.18.1, bounded |
|---|---|--:|--:|--:|
| scan | ML | **0** | 6.0e-11 | 3.1e-8 |
| scan | REML | **4.8e-16** | - | 3.3e-8 |
| positions | ML | **1.1e-14** | 2.3e-11 | 1.3e-8 |
| positions | REML | **4.2e-15** | - | 2.2e-8 |
| zero | ML | **7.6e-16** | 4.9e-12 | 1.2e-8 |
| zero | REML | **5.5e-16** | - | 1.6e-8 |
| few | ML | **5.5e-16** | 2.2e-9 | 3.6e-8 |
| few | REML | **1.5e-15** | - | 2.8e-8 |

Where the exact jitter is 0 (the zero case at its orbit), rustellar-orbit
gives 0 and scipy, working in `ln s`, gives 6e-9 (BFGS) and 2e-7
(bounded). The log-likelihood at the jitter is within 5.3e-15 of the
exact value, and the jitter's standard error within 1e-10 of the exact
Fisher information's.

### Speed

One thread, on an AMD Ryzen 7 5700G, Rust 1.99, Python 3.12 (numpy 2.4):
the time per mean anomaly, from the mean anomalies to the anomalies
(exoplanet-core: the true anomaly's sine and cosine, after reducing `M`
to `[0, 2 pi)` as it needs; PyTransit 2.6.18: the true anomaly from its
Newton iteration to 1e-8). `cargo validate speed orbit` reruns them.

| Mean anomalies | e | rustellar-orbit | exoplanet-core 0.4.0 | PyTransit 2.6.18 |
|--:|--:|--:|--:|--:|
| 100 | 0.1 | **84 ns** | 158 ns | 149 ns |
| 100 | 0.5 | **81 ns** | 160 ns | 170 ns |
| 100 | 0.9 | **82 ns** | 160 ns | 202 ns |
| 100 | 0.999 | **83 ns** | 164 ns | 219 ns |
| 1,000,000 | 0.1 | **48 ns** | 58 ns | 80 ns |
| 1,000,000 | 0.5 | **48 ns** | 57 ns | 107 ns |
| 1,000,000 | 0.9 | **50 ns** | 59 ns | 124 ns |
| 1,000,000 | 0.999 | **52 ns** | 58 ns | 409 ns |

At 100 the Python packages' own call overhead is part of their time.

The radial-velocity fits above, from the same starting guesses (scipy
with its own differenced Jacobian, as usual; the starting offsets
computed outside its timing):

| Case | rustellar-orbit | scipy 1.17.1 + exoplanet-core 0.4.0 |
|---|--:|--:|
| single | **0.16 ms** | 4.04 ms |
| eccentric | **1.39 ms** | 20.37 ms |
| near circular | **0.10 ms** | 3.90 ms |
| high e | **1.12 ms** | 12.66 ms |
| two orbits, trend | **0.89 ms** | 17.47 ms |
| jitter | **1.91 ms** | 171.08 ms |
| sparse jitter | **0.35 ms** | 38.77 ms |

The Joker's marginal likelihood, per prior sample, over 65,536 from the
prior, one thread (thejoker: `marginal_ln_likelihood`, in memory):

| Case | rustellar-orbit | thejoker 1.3.1 |
|---|--:|--:|
| single (10 velocities) | **1,653 ns** | 6,836 ns |
| trend (12 velocities) | **1,982 ns** | 14,075 ns |

The astrometric periodogram per trial, over 1,000 periods from 20 to
3,000 d with the circular orbit and `e` = 0.3 and 0.6 at four times of
periastron (9,000 trials; numpy: the textbook loop, the design vectorised
and `lstsq` per trial); and `lstsq` per trial):

| Case | rustellar-orbit | numpy 2.4.3 |
|---|--:|--:|
| positions (60) | **10,310 ns** | 77,561 ns |
| along scan (90) | **12,884 ns** | 81,208 ns |
| faint (200) | **33,385 ns** | 99,300 ns |

The background's fit (htof: `fit_line` on a fitter built once, its set-up
not timed; rustellar-orbit's sets up each time):

| Case | rustellar-orbit | htof 1.2.1 |
|---|--:|--:|
| positions (60) | **7.4 µs** | 308.0 µs |
| faint (200) | **17.0 µs** | 651.1 µs |

The jitter's fits above, per fit (scipy's batched over the epochs in
numpy, no loop in Python; the data's set-up not timed):

| Case | rustellar-orbit, ML | scipy 1.18.1 BFGS, ML | scipy 1.18.1 bounded, ML | rustellar-orbit, REML | scipy 1.18.1 bounded, REML |
|---|--:|--:|--:|--:|--:|
| scan background | **169 µs** | 12840 µs | 2637 µs | **287 µs** | 2818 µs |
| scan orbit | **349 µs** | 8402 µs | 3448 µs | **799 µs** | 4155 µs |
| positions background | **199 µs** | 5916 µs | 1664 µs | **306 µs** | 1844 µs |
| positions orbit | **337 µs** | 5569 µs | 2390 µs | **749 µs** | 2649 µs |
| zero background | **18 µs** | 9742 µs | 1717 µs | **28 µs** | 1784 µs |
| zero orbit | **33 µs** | 12279 µs | 5105 µs | **46 µs** | 5320 µs |
| few background | **11 µs** | 8806 µs | 1082 µs | **14 µs** | 1551 µs |
| few orbit | **26 µs** | 12990 µs | 1280 µs | **41 µs** | 1310 µs |

## References

- Baluev, R. V. 2009, MNRAS, 393, 969
- Binnendijk, L. 1960, Properties of Double Stars (Univ. of Pennsylvania
  Press)
- Brandt, G. M., et al. 2021, AJ, 162, 230 (htof)
- Brandt, T. D., et al. 2021, AJ, 162, 186 (orvara; tabulated starters)
- Kipping, D. M. 2013, MNRAS, 434, L51
- Golub, G. H., & Pereyra, V. 1973, SIAM J. Numer. Anal., 10, 413
- Harville, D. A. 1977, J. Am. Stat. Assoc., 72, 320
- Kaufman, L. 1975, BIT, 15, 49
- Markley, F. L. 1995, Celest. Mech. Dyn. Astron., 63, 101
- Patterson, H. D., & Thompson, R. 1971, Biometrika, 58, 545
- More, J. J. 1978, in Numerical Analysis, LNM 630, 105
- Price-Whelan, A. M., et al. 2017, ApJ, 837, 20 (The Joker)
- Price-Whelan, A. M., et al. 2020, ApJ, 895, 2
- Raposo-Pulido, V., & Pelaez, J. 2017, MNRAS, 467, 1702
- Viechtbauer, W. 2005, J. Educ. Behav. Stat., 30, 261
- Wright, J. T., & Howard, A. W. 2009, ApJS, 182, 205

## License

MIT or Apache-2.0.

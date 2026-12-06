# rustellar-bls

Box least squares (BLS) transit search in pure Rust. It computes the
periodogram of Kovacs, Zucker & Mazeh (2002), weighted by the flux errors
(give every point the same error for an unweighted search), and refits the
highest peaks exactly.

Part of [rustellar](https://github.com/khaelemw/rustellar). Use it on its own, or through the
`rustellar` crate with the `bls` feature.

```toml
[dependencies]
# Through the umbrella crate (what most projects want):
rustellar = { version = "0.1", features = ["bls"] }
# Or this crate alone:
rustellar-bls = "0.1"
```

This crate re-exports the core types it uses (`LightCurve`, `Epoch`,
`TimeDelta` and their errors), so you don't need to add `rustellar-core`
yourself or keep its version in step.

**Status:** version 0.1. The API may still change before 1.0.

## Statement of need

BLS is the standard first search for transiting planets in survey light
curves. The usual implementation, astropy's `BoxLeastSquares`, is a Python
package with a C kernel, so a Rust pipeline has to call into Python or write
its own. Its fast method also rounds each box to its phase bins, so the period,
mid-transit time and depth it reports are only as good as the bins.

This crate is that search in Rust. It depends only on `rustellar-core`
(plus `cudarc` if you turn on the GPU feature), uses all cores, and gives
bit-identical results on any number of threads. A binned search finds the
peaks, then each of the highest is searched again exactly: over every
mid-transit time, a continuous range of durations, and periods between the
grid points. Its accuracy is measured against astropy, transitleastsquares
and exact rational arithmetic, and every comparison is part of the test
suite.

## Quick start

```rust
use rustellar_bls::{Bls, Durations, LightCurve, Objective, OfirPeriod, SearchOptions};

// Every 30 minutes for 20 days, with a dip of 0.005 lasting 0.15 days
// every 3 days.
let time: Vec<f64> = (0..960).map(|i| f64::from(i) / 48.0).collect();
let flux = time
    .iter()
    .map(|t| if (t % 3.0 - 1.0).abs() < 0.075 { 0.995 } else { 1.0 })
    .collect();
let lc = LightCurve::from_days(time, flux, vec![1e-3; 960])?;

// Ofir's (2014) optimal period grid for a Sun-like star.
let periods = OfirPeriod::default().periods(&lc)?;
let result = Bls::new(&lc)?.search(
    &periods,
    &Durations::from_days(&[0.05, 0.1, 0.15, 0.2])?,
    &SearchOptions::default().with_objective(Objective::Snr),
)?;
let best = result.best().expect("there is a dip");
assert!((best.transit.period().as_days() - 3.0).abs() < 0.01);
# Ok::<(), Box<dyn std::error::Error>>(())
```

`result.power()` is the periodogram and `result.peaks()` the refined peaks.
`AutoPeriod` gives astropy's automatic period grid, and `TransitBox` fits a
single box exactly.

## Sparse light curves

A light curve of tens to a few thousand points over a long baseline (a few
points every few weeks for years, say) gains nothing from phase bins: a
short transit holds one or two points, and the bins cost more than the
points. `Method::Exact` skips them and searches every box at every period,
over every mid-transit time and every duration from the shortest to the
longest given, as Sparse BLS (Panahi & Zucker 2021) does. With few points
a box holding a single low point can beat a real transit, so set the
fewest points a box must hold:

```rust
use rustellar_bls::{Bls, Durations, LightCurve, LongestScale, Method, Periods, SearchOptions};
use std::num::NonZeroUsize;

# let time: Vec<f64> = (0..60).map(|i| 33.3 * f64::from(i)).collect();
# let lc = LightCurve::from_days(time, vec![1.0; 60], vec![1e-3; 60])?;
# let periods = Periods::from_days(&[2.5, 3.0, 3.5])?;
// At least 3 points in a box, and the longest box at period P days at
// most 0.15 P^(1/3) days.
let options = SearchOptions::default().with_method(Method::Exact {
    min_in_transit: NonZeroUsize::new(3).unwrap(),
    longest_scale: Some(LongestScale::new(0.15)?),
});
let result = Bls::new(&lc)?.search(&periods, &Durations::from_days(&[0.02, 1.0])?, &options)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

Each period costs a sort of the points by phase and about two runs of
points per point, more when a longest box holds many. Its power at each
period is the same as exact rational arithmetic over every box, to 1e-12,
on sparse curves of 63 to 73 points over 2000 days (`tests/sparse.rs`). It
runs on the CPU.

For the comparison with Sparse BLS, see [Against Sparse
BLS](#against-sparse-bls).

The grid matters more than the search here. On 300 transits injected into
such curves (signal to noise 8 to 14, at least 3 points in transit, 0.5 to
20 days), a frequency step of 1e-4 per day (Sparse BLS's default) fails to
reach the true transit's power for 12% of them; a step of 1e-5 and Ofir's
grid never do. About half the transits are lost on every grid to false
alarms: with a few points in a box, a chance alignment of noise often beats
a real transit, so judge a sparse detection by its false-alarm probability,
not its power alone.

## False-alarm probability

`Bls::false_alarm` shuffles the fluxes and their errors over the times,
searches each shuffle the same way, and counts how often the highest power
reaches yours (Jenkins, Caldwell & Borucki 2002): `(exceed + 1) / (trials +
1)`, valid at any level on white noise, the same for a seed on any number
of threads. Where the shuffles' highest powers vary continuously, a
generalised extreme-value distribution is fitted to them (Süveges 2014) for
probabilities below `1 / trials`; its fit is at least as likely as scipy's
`genextreme.fit` on the test samples, and its tail matches 50-digit
arithmetic to 1e-13.

On sparse curves the shuffles' highest powers often repeat: with about 70
points and tens of thousands of periods, almost any three points line up at
some period, so many shuffles reach the same best box. No extreme-value
distribution fits that (`gev` is `None`), and the permutation count is the
answer: a transit only as strong as the best chance alignment cannot be
told from noise on that sampling. On 100 transits injected into such curves
(signal to noise 8 to 14) and 100 of noise, with 50 shuffles each:

| Permutation probability | Right period | Wrong period | Noise |
|---|--:|--:|--:|
| 0.1 or less | 37 | 2 | 12 |
| 1/51 (no shuffle reached it) | 26 | 0 | 1 |

## How it compares

Against astropy 7.2.0's `BoxLeastSquares` for accuracy and speed, with
transitleastsquares 1.32 on subsets, and against Sparse BLS on sparse
light curves. Each package has its own row or column, named in full, and
the better result is in **bold**.

### Accuracy against astropy

#### Injection and recovery

4,000 box-shaped transits in two independent
sets, in simulated TESS, Kepler-like and ground-based light curves (signal
to noise 5 to 100). Both searches run blind over the same Ofir grid and
durations. A transit counts as recovered when the best period is within 1%.
**Recovered**: how many each search found (higher is better). The other
columns are median errors over the recovered transits (lower is better):

| Set | Search | Recovered | Period (relative) | Mid-transit time (days) | Depth (relative) |
|---|---|--:|--:|--:|--:|
| First 1,000 | rustellar-bls | **928** | **2.6e-4** | **1.9e-3** | **0.037** |
| | astropy 7.2.0 (fast) | 917 | 3.4e-4 | 3.2e-3 | 0.055 |
| Wide 3,000 | rustellar-bls | **2,777** | **2.2e-4** | **1.8e-3** | **0.044** |
| | astropy 7.2.0 (fast) | 2,768 | 3.4e-4 | 3.6e-3 | 0.062 |

The errors are lower than astropy's in every survey and signal-to-noise
group of both sets. Recovery is a tie: 51 transits only rustellar-bls found
and 31 only astropy did, which is not significant at 1%. On a subset of 250,
transitleastsquares 1.32 recovered exactly as many; rustellar-bls's
mid-transit time and depth errors are lower (1.6e-3 days against 4.9e-3 on
the first set), and its period error is about the same.

#### Limb-darkened transits

Real transits are rounded, which favours transitleastsquares. 1,000
transits from the Mandel & Agol model (quadratic limb darkening, impact
parameters 0 to 1), plus 1,000 light curves of pure noise to set each
search's detection threshold for 1% false alarms. Recovered: higher is
better; median errors: lower is better.

| Search | Recovered | Period (relative) | Mid-transit time (days) |
|---|--:|--:|--:|
| rustellar-bls | 790 | **2.5e-4** | **1.8e-3** |
| astropy 7.2.0 (fast) | 790 | 2.7e-4 | 2.6e-3 |

On a subset of 252, transitleastsquares recovered 212 to rustellar-bls's
200, since it fits a limb-darkened shape instead of a box. Its period
error is the same as rustellar-bls's (2.5e-4) and its mid-transit time
error is larger (2.8e-3 days against 1.5e-3).

#### Against brute force

On 36 survey light curves at 864 periods, the
exact search never finds lower power than astropy's brute-force (`slow`)
method, and finds higher power at 788 of them.

#### Rounding

On 234,000 and 1,008,000 points, the depth, signal-to-noise ratio and
power of the reported boxes are compared with their values in exact
rational arithmetic. rustellar-bls's largest relative error is 2.0e-15,
within a bound derived from the data. astropy's grows with the period, to
3.0e-13 at 400 days, because it adds up large running totals without
compensation.

### Speed against astropy

Seconds per search over 12 durations (lower is better; the fastest in
**bold**), on an AMD Ryzen 7 5700G (8 cores, 16
threads), Rust 1.99. astropy 7.2.0 (`fast`, oversampling 10) runs on one
thread. The rustellar-bls columns do not refine the peaks (`refine 0`).
Refining five takes 0.04 to 0.07 seconds more on one sector, 1.0 (16
threads) to 4.4 (1 thread) on thirteen, and 0.2 to 1.6 on Kepler. The
light curves are the survey's: one TESS sector at 2-minute cadence
(18,000 points), thirteen sectors (234,000) and four years of Kepler at
30 minutes (66,253). Ofir's grid runs from 0.6 days (to 100 days for
Kepler).

| Light curve | Periods | astropy 7.2.0 | rustellar-bls, 1 thread | rustellar-bls, 16 threads |
|---|--:|--:|--:|--:|
| 1 sector | 10,000 | 4.23 | 1.40 | **0.202** |
| 1 sector, Ofir | 2,353 | 0.767 | 0.287 | **0.0426** |
| 13 sectors, Ofir | 42,692 | 88.8 | 47.4 | **7.02** |
| Kepler, Ofir | 166,108 | 200 | 81.8 | **11.8** |

`cargo validate speed bls` reruns the rustellar-bls columns and prints
them beside astropy's recorded times. `cargo bench -p rustellar-bls` runs
the 16-thread cases alone.

### Against Sparse BLS

Sparse BLS (Java, commit 4cb8dcb) on its own settings (19,901
frequencies from 0.01 to 2 per day, 3 points or more, boxes up to 0.15
P^(1/3) days), on six of the curves in
[Sparse light curves](#sparse-light-curves): rustellar-bls's power is
never lower, and the same to 3e-12 at 84 to 93% of the periods. Elsewhere
it is higher, because Sparse BLS takes a box's length from halfway between
the points either side, so it skips some boxes that fit; exact arithmetic
over each method's boxes gives each one's power. Seconds a search (lower
is better), best of five, on the machine of the astropy table above
(Java 24):

| Light curves | Sparse BLS | rustellar-bls, 1 thread | rustellar-bls, 16 threads |
|---|--:|--:|--:|
| 63 to 73 points, 19,901 periods | 0.32 to 0.40 | 0.10 to 0.12 | **0.016 to 0.021** |

### On a GPU

With the `cuda` feature (Rust 1.88 or later, an NVIDIA driver and the CUDA
NVRTC library at run time), `Bls::search` runs the binned step and the
refinement of the peaks on the GPU. The peaks, refined boxes and best box
are bit-identical to the CPU's, and the rest of the power spectrum agrees
to a relative 1e-12. `SearchOptions::device` chooses where a search runs:

- `Device::Auto` (the default): the first GPU if the feature is on and a
  GPU is usable, otherwise the CPU, with no error. If the GPU fails partway
  through, the CPU finishes the search.
- `Device::Cpu`: always the CPU, so the power is bit-identical on every
  machine.
- `Device::Gpu(index)`: that GPU, or `BlsError::GpuUnavailable`.

`BlsResult::device` reports where a search ran.

How the results stay identical:

- Binned step: every point goes in the same bin as on the CPU, and the bin
  sums are exact 64-bit fixed point, so the order they are added in does
  not matter. Any period whose power could change the peaks or the best
  box is searched again on the CPU.
- Refinement: each fold is computed on the GPU with the same arithmetic in
  the same order as the CPU (compensated sums, one point after another),
  and each run of points is scored the same way. The CPU builds each best
  box from its run.

A missing GPU or CUDA driver never causes a panic. The kernels are
compiled once per program (a quarter of a second), and each light curve's
points are copied to the GPU on its first search there (tens of
milliseconds). Seconds per search (lower is better) on an RTX 3060 Ti,
next to the same 16-thread CPU timed in the same run (a separate run from
the table above, so the CPU times differ from it by up to 20%):

| Light curve | GPU, refine 0 | 16 threads, refine 0 | GPU, refine 5 | 16 threads, refine 5 |
|---|--:|--:|--:|--:|
| 1 sector, Ofir | **0.012** | 0.047 | **0.046** | 0.115 |
| 13 sectors, Ofir | **0.94** | 8.3 | **1.35** | 9.3 |
| Kepler, Ofir | **1.82** | 12.8 | **1.95** | 13.0 |

For many light curves at once, run one search per thread (16 threads,
a new `Bls` for each curve, refine 5, six durations); the searches share
the GPU. Seconds per light curve:

| Light curve | Points | Periods | GPU | CPU |
|---|--:|--:|--:|--:|
| 30-minute sector | 1,162 | 2,438 | **0.005** | 0.010 |
| Two 30-minute sectors | 2,339 | 5,510 | **0.011** | 0.031 |
| Kepler quarter, half kept | 2,049 | 9,046 | **0.016** | 0.061 |
| 2-minute sector | 18,000 | 2,353 | **0.026** | 0.075 |

## Limits

- The power spectrum comes from the binned search. Only the peaks are
  refitted exactly, so a detection statistic measured from the power is
  not inflated.
- The errors are taken as white noise. For noise correlated over a few
  cadences, `Bls::search_whitened` searches a light curve filtered by an
  autoregressive model (`rustellar-detrend`'s `Whitened::matched`), the
  matched filter for a box in that noise. On 400 injected curves it
  finds 23% more transits than the plain search on white noise at the
  same false-alarm rate, and no more under AR(1) red noise (the study is
  in `rustellar-detrend`'s README). Otherwise, inflate the flux errors.
- Detection thresholds are left to you. For vetting statistics and alias
  checks, see `rustellar-vet`.

## References

- Collier Cameron, A., et al. 2006, MNRAS, 373, 799
- Hippke, M. & Heller, R. 2019, A&A, 623, A39
- Kovacs, G., Zucker, S. & Mazeh, T. 2002, A&A, 391, 369
- Mandel, K. & Agol, E. 2002, ApJ, 580, L171
- Ofir, A. 2014, A&A, 561, A138
- Jenkins, J. M., Caldwell, D. A. & Borucki, W. J. 2002, ApJ, 564, 495
- Panahi, A. & Zucker, S. 2021, PASP, 133 (arXiv:2103.06193)
- Süveges, M. 2014, MNRAS, 440, 2099 (arXiv:1212.0645)

## License

MIT or Apache-2.0.

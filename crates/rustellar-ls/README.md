# rustellar-ls

The Lomb-Scargle periodogram for unevenly sampled series in pure Rust.

Part of [rustellar](https://github.com/khaelemw/rustellar). Use it on its own, or through the
`rustellar` crate with the `ls` feature.

```toml
[dependencies]
# Through the umbrella crate (what most projects want):
rustellar = { version = "0.1", features = ["ls"] }
# Or this crate alone:
rustellar-ls = "0.1"
```

This crate re-exports the core types it uses (`LightCurve`, `Epoch`,
`TimeDelta` and their errors), so you don't need to add `rustellar-core`
yourself or keep its version in step.

**Status:** version 0.1. The API may still change before 1.0.

## Statement of need

The Lomb-Scargle periodogram is the standard first look for periodic
signals in unevenly sampled data: stellar rotation, pulsations, eclipsing
and ellipsoidal binaries, radial velocities. For each trial frequency a
sinusoid and a floating mean are fitted by weighted least squares
(Zechmeister & Kurster 2009), and the power is how much they lower
chi-squared.

This crate computes that periodogram exactly, or faster to a tolerance you
choose. It also refines peaks between grid frequencies, gives the best-fit
sinusoid, and computes false-alarm probabilities. Frequencies are in
cycles per day on the data's own time scale; nothing is tied to a
particular instrument.

## What it does

- `Frequencies`: an even grid or any list of frequencies, validated once.
- `AutoFrequency`: astropy's automatic grid (VanderPlas 2018), with the
  same defaults, and every setting can be overridden.
- `LombScargle`: the exact periodogram on all cores, with a floating mean
  (Zechmeister & Kurster 2009), the mean subtracted once, or no mean
  (`Mean`), in any of astropy's four normalisations (`Normalization`).
- `LombScargle::power_fast`: the same on an even grid, using non-uniform
  FFTs, to a tolerance you set. Every power is checked against a bound on
  its error, and recomputed exactly where the bound isn't met.
- `LombScargle::peaks`: the highest peaks, each refined off the grid to
  where the power's derivative is zero (`Peak`).
- `LombScargle::model`: the sinusoid fitted at a frequency, with its
  offset, amplitude and phase and their standard errors (`Sinusoid`).
- `LombScargle::false_alarm_probability` and `false_alarm_level`: the
  probability that noise alone would produce a highest peak this high,
  and the inverse. Methods (`FalseAlarm`): Baluev's (2008) approximation,
  the Davies bound, a naive count of independent frequencies, or a single
  frequency.
- `Multiband`: one periodogram over several bands of one star (VanderPlas
  & Ivezić 2015), each band with its own offset, and either one sinusoid
  for every band or each band its own (`BandModel`); its power, peaks and
  each band's sinusoid, exactly, its power on an even grid within a
  tolerance (`Multiband::power_fast`), and its false-alarm probabilities.

For example, astropy's automatic grid with its range set:

```rust
use rustellar_ls::{AutoFrequency, LightCurve};

// 400 points over 20 days; the grid from 0.01 to 5 cycles per day.
let time: Vec<f64> = (0..400).map(|i| 0.05 * f64::from(i)).collect();
let lc = LightCurve::from_days(time, vec![1.0; 400], vec![1e-3; 400])?;
let grid = AutoFrequency::default()
    .with_minimum(0.01)
    .with_maximum(5.0)
    .frequencies(&lc)?;
assert_eq!(grid.min(), 0.01);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Multiband

Several bands of one star (a survey's few broad bands, or the same star
from two instruments) can be searched together. Each band keeps its own
offset, since bands differ in their zero points. The sinusoid is either
shared by every band (`BandModel::Shared`: two parameters whatever the
number of bands, the most sensitive when the signal is about the same in
each), or each band's own (`BandModel::Independent`: the bands' own
reductions in chi-squared add). Both are exact linear least squares: the
bands' sums are formed as for one band, with one time centre and weight
scale for all, then added.

astropy's `LombScargleMultiband` fits a base sinusoid and band sinusoids
together. With one of each, that model is singular, so astropy adds a
small penalty to the band terms by default (1e-6 of the trace), which
biases the power. With `nterms_base=1, nterms_band=0` it is our shared
model, and with `0, 1` our independent one, each up to that penalty.

`Multiband::false_alarm_probability` and `false_alarm_level` take the same
methods as for one band. For the shared sinusoid it is Baluev (2008), with
the reference fit holding each band's offset: `N - B` and `N - B - 2`
degrees of freedom for `B` bands and `N` points. The effective number of
frequencies comes from the variance of all the times, since the sinusoid's
phase must hold across every band; the offsets take out constants, not the
gaps between bands. For independent sinusoids the standard power at one
frequency follows a beta distribution whose first parameter is the number
of bands, so its tail is a finite sum: `Single` is exact and `Naive`
counts `f_max T` frequencies. Baluev's and Davies's bounds are for one
sinusoid, so they return an error here.

```rust
use rustellar_ls::{BandModel, Frequencies, LightCurve, Mean, Multiband, Normalization};

// Two bands with different zero points and cadences, one sinusoid.
let signal = |t: f64| 0.02 * (std::f64::consts::TAU * 0.37 * t).sin();
let g: Vec<f64> = (0..40).map(|i| 7.3 * f64::from(i)).collect();
let r: Vec<f64> = (0..30).map(|i| 9.1 * f64::from(i) + 2.0).collect();
let bands = [
    LightCurve::from_days(g.clone(), g.iter().map(|&t| 15.0 + signal(t)).collect(), vec![1e-3; 40])?,
    LightCurve::from_days(r.clone(), r.iter().map(|&t| 14.2 + signal(t)).collect(), vec![2e-3; 30])?,
];
let mb = Multiband::new(&bands, Mean::Floating, BandModel::Shared)?;
let p = mb.power(&Frequencies::uniform(0.30, 1e-4, 1000)?, Normalization::Standard);
let best = mb.peaks(&p, 1)[0];
assert!((best.frequency() - 0.37).abs() < 1e-12);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## How it compares

Against astropy 7.2.0's `LombScargle` (its slow, cython and fast methods)
and `LombScargleMultiband`, and against exact values: the same least
squares and Baluev's formulas at 40 digits in mpmath. Each package has its
own column, named in full. Every table gives errors or times, so lower is
better, and where packages share a row the better value is in **bold**.

### Accuracy

The power is the weighted least-squares fit at each frequency, computed
so that rounding error doesn't grow with the data:

- Each phase comes from the exact product of frequency and time, reduced
  to the nearest quarter cycle, so times of millions of days lose no
  precision.
- Each sine and cosine is split into a base value and a small remainder,
  so terms near 0 or 1 keep their digits. Sums are centred on their means
  and use compensated summation, so frequencies far below 1 / T lose
  nothing either.
- The weighted mean is subtracted at twice `f64` precision.
- Where one of the sinusoid's terms is constant across all points (the
  Nyquist frequency of even sampling), only the other term is fitted.
- Where the cosine, sine and mean nearly depend on each other (few points,
  aliases, frequencies below 1 / T), the normal equations would lose about
  a rounding of the terms over their independence. There (an independence
  below 0.1, read off the sums already formed) the fit is made again with
  the terms in double-double: the phase from the exact product, the time's
  own rounding against the centre kept, and sine and cosine from their
  Taylor series to about 1e-32. The terms are centred twice and projected
  by Gram-Schmidt twice. This takes no measurable time, since few
  frequencies need it.

This is compared with the same least squares at 40 digits on six seeded
cases (uneven sampling, BJD-sized times, a near-perfect sinusoid,
frequencies far below 1 / T, even sampling through its Nyquist frequency,
and five points), alongside astropy 7.2's three methods on the same
frequencies. The table gives the largest error as a fraction of the
periodogram's peak (floating mean, standard normalisation):

| Case | rustellar-ls | astropy 7.2.0, slow | astropy 7.2.0, cython | astropy 7.2.0, fast |
|---|--:|--:|--:|--:|
| Uneven sampling | **6e-16** | 5e-15 | 1e-14 | 3e-3 |
| BJD-sized times | **1e-16** | 2e-10 | 2e-10 | 3e-3 |
| Near-perfect sinusoid | **4e-16** | 5e-15 | 5e-15 | 5e-2 |
| Far below 1 / T | **1e-15** | 0.18 | 0.18 | 0.20 |
| Even sampling, Nyquist | **4e-16** | NaN | NaN | 0.51 |
| Five points | **9e-16** | 2e-2 | 2e-2 | 9e-2 |

Every mean option and normalisation is within ten rounding errors of the
peak at every frequency. (The model and log normalisations, which divide
by the remaining chi-squared, are also within a few rounding errors
relative to the flux over the residuals.) That includes five points at
2.5 cycles per day, where the fit's terms are independent only to 2e-15,
so the exact answer turns on the times' last digits. Fitted in
double-double it is within 5e-16 of the 40-digit value, where astropy is
off by 2e-2.

rustellar-ls's fast method (`power_fast`) at three tolerances, its
largest error in the standard normalisation on the same cases (floating
mean), with astropy's fast method from the table above:

| Case | rustellar-ls fast, tolerance 1e-4 | tolerance 1e-8 | tolerance 1e-12 | astropy 7.2.0, fast |
|---|--:|--:|--:|--:|
| Uneven sampling | 5e-8 | 6e-12 | 6e-15 | 3e-3 |
| BJD-sized times | 5e-8 | 6e-12 | 6e-15 | 3e-3 |
| Near-perfect sinusoid | 2e-7 | 3e-11 | 7e-15 | 5e-2 |
| Far below 1 / T | 3e-6 | 2e-10 | 3e-14 | 0.20 |
| Even sampling, Nyquist | 2e-7 | 7e-11 | 4e-15 | 0.51 |
| Five points | 2e-6 | 2e-10 | 3e-14 | 9e-2 |

Each point's phase is computed exactly before it is spread onto the FFT
grid, so times of any size lose nothing. The transforms (Leroy 2012, with
the kernel of Barnett, Magland & af Klinteberg 2019) run at a hundredth
of the requested tolerance, and each power's error is bounded using
theirs and the fit's conditioning. Where the bound fails (the lowest
frequencies, where the fit's terms nearly coincide, and degenerate ones
such as the Nyquist frequency of even sampling), that power is computed
exactly instead.

#### Peaks and the sinusoid

Each peak is moved to where the power's derivative is zero, using the
derivative's own sums (the same centred terms as the power) and the ITP
root finder (Oliveira & Takahashi 2020). Interpolating the power instead
can't place a peak closer than about 1e-8 of its width, because the
power's change there is smaller than its rounding error. Compared with the
40-digit maximum on the same cases (each case's three highest peaks, with
every mean option), the largest error in peak frequency as a fraction of
the peak width 1 / T:

| Case | rustellar-ls | parabola through three powers | astropy 7.2.0, the grid's best |
|---|--:|--:|--:|
| Uneven sampling | **1e-14** | 1e-2 | 6e-2 |
| BJD-sized times | **1e-14** | 1e-2 | 6e-2 |
| Near-perfect sinusoid | **2e-15** | 2e-5 | 3e-3 |
| Far below 1 / T | **4e-14** | 2e-5 | 1e-4 |
| Even sampling, Nyquist | **7e-15** | 5e-3 | 6e-2 |
| Five points | **2e-15** | 1e-1 | 9e-2 |

The power at the refined peak is within 2e-15 of the exact maximum. The
sinusoid there (offset, amplitude, phase and their standard errors) is
within 4e-15 of the 40-digit values in every case. astropy's
`model_parameters` gets the amplitude wrong by up to 5e-10 at BJD-sized
times, and by 100% far below 1 / T, where its normal equations lose all
precision to cancellation.

#### False-alarm probabilities

Compared with Baluev's (2008) formulas at 40 digits, on the same cases
plus 100,000 evenly spaced points, for probabilities from 0.5 down to
1e-40 in every normalisation, the largest relative error:

| Method | rustellar-ls, probability | astropy 7.2.0, probability | rustellar-ls, level | astropy 7.2.0, level |
|---|--:|--:|--:|--:|
| Baluev | **9e-14** | 6e-11 | **2e-14** | 1e-8, fails below 1e-16 |
| Davies | **8e-14** | 7e-11 | **2e-14** | 1e-8, fails below 1e-16 |
| Naive | **1e-14** | 4e-12 | **5e-15** | 8e-4, fails below 1e-16 |
| Single | **1e-14** | 4e-12 | **3e-15** | 3e-12 |

Probabilities are computed in logarithms, so values far below 1e-16 keep
their precision. The gamma-function ratio uses its asymptotic series
rather than a difference of log-gammas, and each level is solved to the
last bits with ITP. With no mean, the degrees of freedom follow Baluev
(none for the reference fit, two with the sinusoid); astropy refuses this
case. In 4,000 simulations of Gaussian noise on 60 uneven points, the
fraction whose highest peak exceeds the Baluev level for 0.5, 0.1 and
0.01 is 0.464, 0.097 and 0.0105 (Baluev is an upper bound, and close for
small probabilities). For the naive level at 0.1 it is 0.24.

#### Multiband accuracy

Compared with the same least squares at 40 digits on five seeded cases
(three sparse bands measured together at about 60 epochs over 2,000 days;
two bands at BJD-sized times with one sinusoid; two bands out of phase;
four bands including a single point, a constant band and even sampling
through its Nyquist frequency; and bands of three to five points), the
largest error as a fraction of the periodogram's peak (floating mean,
standard normalisation):

| Case | Model | rustellar-ls | astropy 7.2.0 (default) | astropy 7.2.0 (no penalty) |
|---|---|--:|--:|--:|
| Sparse, three bands | shared | **5e-16** | 1e-9 | 8e-13 |
| | independent | **6e-16** | 2e-5 | 8e-13 |
| BJD-sized times | shared | **3e-16** | 5e-8 | 5e-11 |
| | independent | **3e-16** | 1e-5 | 5e-11 |
| Out of phase | shared | **6e-16** | 1e-7 | 4e-15 |
| | independent | **6e-16** | 1e-5 | 5e3 |
| Awkward bands | shared | **5e-16** | 4e-6 | 3e-15 |
| | independent | **4e-16** | 2e-5 | 6e3 |
| Three to five points | shared | 2e-15 | 8e-5 | 2e-15 |
| | independent | **2e-15** | 5e-2 | 5e-2 |

Every mean and normalisation is within ten rounding errors of the peak at
every frequency, as for one band. That holds however nearly the fit's
terms depend on each other: the last case has a band of five points whose
terms at 2.5 cycles per day are independent only to 3e-15. Without the
penalty astropy's independent model is singular, and on some cases its
power is meaningless. The peaks are refined to within 4e-13 of 1 / T of
the 40-digit peak, their powers within 6e-16, and each band's offset,
cosine, sine and standard errors within 4e-14. With one band, the
multiband periodogram is the single-band one, bit for bit.

`Multiband::power_fast` takes each band's sums from its own non-uniform
FFTs, as `LombScargle::power_fast` does for one band. For the shared
sinusoid the bands' sums and their error bounds add; for independent ones
each band is held to an equal share of the tolerance and fitted exactly
on its own where it is not. Against the same 40-digit powers, the largest
error in either model (floating mean, standard normalisation); astropy has
no fast method for this power (see below):

| Case | rustellar-ls fast, tolerance 1e-4 | tolerance 1e-8 | tolerance 1e-12 |
|---|--:|--:|--:|
| Sparse, three bands | 2e-7 | 5e-11 | 4e-13 |
| BJD-sized times | 2e-8 | 2e-12 | 1e-15 |
| Out of phase | 8e-8 | 7e-12 | 1e-15 |
| Awkward bands | 9e-8 | 1e-11 | 1e-15 |
| Three to five points | 1e-6 | 7e-11 | 2e-14 |

Every mean is within the tolerance at every frequency. astropy's
multiband `fast` method adds the bands' fast periodograms with independent
sinusoids only, and weights each band by the sum of its squared powers
rather than its chi-squared, so its power is not the multiband
least-squares power (0.04 off at a peak of 0.97 on three unequal bands).

The multiband false-alarm probabilities, compared with the same formulas
at 40 digits (mpmath's incomplete beta and gamma functions for the
independent tails) on the five cases above plus three bands of 20,000
points, from 0.5 down to 1e-40: the largest relative error is 7e-14 in
probability and 1e-14 in level.

In 3,000 simulations of Gaussian noise on two bands of 30 points, 15 days
each and 45 days apart:
- The shared Baluev level for 0.1 and 0.01 is exceeded 0.056 and 0.0057
  of the time: an upper bound, within a factor of 2 across the gap.
- With the variance taken within each band instead, it is exceeded 0.30
  and 0.038 of the time, so that choice would understate the probability
  several times over.
- At one fixed frequency, the exact levels for 0.5, 0.1 and 0.01 are
  exceeded 0.512, 0.103 and 0.0107 of the time (shared) and 0.498, 0.108
  and 0.0120 (independent).

### Speed

Seconds or milliseconds per periodogram (lower is better) on an AMD Ryzen
7 5700G (8 cores, 16 threads), floating mean, standard normalisation,
against astropy 7.2 on the same machine and light curves (`n` points over
30 days with a 2.7-day sinusoid, on an even grid from 0.01 per day in
steps of 0.005), best of three. `cargo validate speed ls` reruns these
tables.

| Points x frequencies | rustellar-ls exact, 1 thread | rustellar-ls exact, 16 threads | astropy 7.2.0, slow | astropy 7.2.0, cython |
|---|--:|--:|--:|--:|
| 1,000 x 10,000 | 65 ms | **8.5 ms** | 0.51 s | 0.23 s |
| 10,000 x 10,000 | 0.66 s | **88 ms** | 5.4 s | 2.3 s |

The exact method costs about 7 ns per point and frequency on one thread,
a third of astropy's cython method. The phase comes from two exact
products, and the sine and cosine from fdlibm's minimax polynomials on
the reduced angle (no library sine, and no fused multiply-add needed).
It is compiled for AVX2 where the processor supports it, with the same
arithmetic, so the results are bit-identical either way.

The fast method on 16 threads, against astropy's fast method (which has no
tolerance; see Accuracy):

| Points x frequencies | rustellar-ls fast, tolerance 1e-6 | rustellar-ls fast, tolerance 1e-12 | astropy 7.2.0, fast |
|---|--:|--:|--:|
| 1,000 x 10,000 | **3.1 ms** | **3.1 ms** | 7.7 ms |
| 10,000 x 10,000 | **3.7 ms** | 4.4 ms | 9.4 ms |
| 10,000 x 100,000 | **28 ms** | 29 ms | 80 ms |
| 100,000 x 100,000 | **37 ms** | 41 ms | 0.12 s |
| 1,000,000 x 1,000,000 | **0.34 s** | 0.37 s | 2.0 s |

It costs `O(n + m log m)` for `n` points and `m` frequencies, using this
crate's own cache-blocked FFT, with bit-identical results on any number
of threads. Frequencies below a few times 1 / T are computed exactly (see
Accuracy), which takes most of the time on the smallest grids. `cargo
bench -p rustellar-ls` times both methods alone.

The multiband periodogram, three bands (the light curve above, its times
0.37 days later and flux 0.1 higher per band), against astropy's flexible
method (`nterms_base=1, nterms_band=0` for shared, `0, 1` for
independent):

| Points per band x frequencies | Model | rustellar-ls, 1 thread | rustellar-ls, 16 threads | astropy 7.2.0 |
|---|---|--:|--:|--:|
| 3 x 100 x 10,000 | shared | 21 ms | **4.1 ms** | 0.53 s |
| 3 x 100 x 10,000 | independent | 22 ms | **4.0 ms** | 0.79 s |
| 3 x 1,000 x 10,000 | shared | 0.20 s | **28 ms** | 1.3 s |
| 3 x 1,000 x 10,000 | independent | 0.21 s | **26 ms** | 2.3 s |

It costs the same per point and frequency as one band. astropy builds and
solves the whole design matrix at each frequency.

The multiband fast method on 16 threads, against astropy's multiband fast
method (`sb_method="fast"`; independent sinusoids only, and not the same
power, see Multiband):

| Points per band x frequencies | Model | rustellar-ls fast, tolerance 1e-6 | rustellar-ls fast, tolerance 1e-12 | astropy 7.2.0, fast |
|---|---|--:|--:|--:|
| 3 x 1,000 x 100,000 | shared | **72 ms** | 74 ms | 0.22 s |
| 3 x 1,000 x 100,000 | independent | **82 ms** | 83 ms | 0.22 s |
| 3 x 100,000 x 1,000,000 | shared | **0.69 s** | **0.69 s** | 4.3 s |
| 3 x 100,000 x 1,000,000 | independent | **0.74 s** | 0.75 s | 4.3 s |

Each band has its own transforms, so it costs about the bands' number of
single-band fast periodograms on the same grid.

## License

MIT or Apache-2.0.

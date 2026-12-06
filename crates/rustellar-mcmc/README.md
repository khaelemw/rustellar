# rustellar-mcmc

Ensemble Markov chain Monte Carlo in pure Rust. It samples a posterior
from its log-probability, provides diagnostics that tell you when the
chains can be trusted, and builds transit posteriors on `rustellar-model`
and `rustellar-fit`.

Part of [rustellar](https://github.com/khaelemw/rustellar). Use it on its own, or through the
`rustellar` crate with the `mcmc` feature.

```toml
[dependencies]
# Through the umbrella crate (what most projects want):
rustellar = { version = "0.1", features = ["mcmc"] }
# Or this crate alone:
rustellar-mcmc = "0.1"
```

**Status:** version 0.1. The API may still change before 1.0.

## Statement of need

A least-squares fit gives the best parameters and their errors to first
order. A transit's parameters are often far from that: a/R*, b and k trade
along a curved valley, b is bounded at zero, limb darkening is bounded by
physics, and grazing or faint transits have posteriors nothing like a
Gaussian. Sampling the posterior gives the real uncertainties and their
correlations. This crate samples any log-probability with an ensemble of
walkers (Goodman & Weare 2010; Foreman-Mackey et al. 2013), tells you when
the chains have converged, and provides transit posteriors with the usual
priors, at a lower cost per independent sample than the Python samplers.

## What it does

- `LogProbability`: the function being sampled. It is implemented for any
  closure `Fn(&[f64]) -> f64`.
- `Ensemble`: the walkers' starting points, validated once (an even
  number of walkers, at least twice the dimension, all finite, and not
  confined to a subspace), plus a seed and a thread count. `check`
  confirms every walker starts where the log-probability is finite.
- `Ensemble::run`: each step, the walkers are split into two random
  halves and moved one half at a time, as in emcee, using any weighted
  mixture of moves. All of a half's random numbers are drawn before its
  log-probabilities are computed, so a seed gives the same chain on any
  number of threads. Threads are started once per run and pick up
  log-probabilities (or slice updates) one at a time, so one slow
  evaluation doesn't hold the others up.
- `Move`: Goodman & Weare's stretch move (the default, scale 2) and walk
  move; differential evolution (ter Braak 2006, with Nelson et al.'s
  random scale); ter Braak & Vrugt's snooker move; and the ensemble slice
  sampler (Karamanis & Beutler 2021), stepping along differences of
  walkers or along Gaussian directions drawn from the other half's
  covariance, with its width tuned over the first steps. Every move except
  the snooker move is affine-invariant: applying an affine map to the
  space maps the chain onto itself, proposal for proposal. (The snooker
  move is invariant under rotations, uniform scalings and shifts.) Each
  move recovers Gaussians in one, three (correlated, with standard
  deviations from 1e-3 to 1e3) and ten dimensions, with means and
  covariances within a few percent of their spread.
- `transit::TransitPosterior`: the posterior of a `rustellar-fit` set-up's
  free parameters: the Gaussian likelihood of the flux under the transit
  model (with the set-up's exposure), times the priors. When both
  parameters of a pair are free, limb darkening is sampled as Kipping's
  (2013) `q1` and `q2`, and eccentricity as `sqrt(e) cos w` and
  `sqrt(e) sin w` (Eastman, Gaudi & Agol 2013). Each coordinate is uniform
  over its valid range unless you give it a uniform, normal or
  log-uniform `Prior`, and you can add a normal prior on the star's
  density, which follows from `a / R*` and the period (Seager &
  Mallen-Ornelas 2003). `walkers` draws starting points from the fit's
  best parameters and covariance. Where the posterior is close to
  Gaussian, its spreads match the fit's errors to within a few percent.
- `transit::JointPosterior`: one transit given several light curves,
  shared as `rustellar-fit`'s `JointFit` shares them (the orbit, and the
  radius ratio unless each light curve has its own; limb darkening and
  baseline each light curve's own), each with its own exposure. Priors go
  on any `JointCoordinate`, and `walkers` starts from a `JointResult`.
  With one light curve it is the `TransitPosterior` to the bit; with two,
  the sum of each one's log-likelihood.
- `Chain`: every walker's position and log-probability after each step,
  plus acceptance fractions, means, covariance, traces, and the final
  positions for starting another run.
- `diagnostics`: the integrated autocorrelation time with Sokal's
  automatic window (as in emcee's `integrated_time`, with `trusted` for
  its 50-times rule), and the rank-normalised split-R-hat and bulk and
  tail effective sample sizes (Vehtari et al. 2021, as in ArviZ). They
  work per parameter of a `Chain` (treating each walker as a chain) or on
  any set of equal-length chains. On 14 sets of chains (independent,
  autocorrelated up to 0.99, anticorrelated, unconverged, tied,
  heavy-tailed, drifting, too short, constant) they agree with emcee
  3.1.6 and ArviZ 1.0 to 5e-15 relative. The normal quantile used in the
  rank normalisation (Wichura's AS 241) is within 1e-15 relative of
  50-digit values, from 1e-300 to 1 - 2^-53.
- Random numbers: xoshiro256** (Blackman & Vigna 2021), seeded through
  SplitMix64 and matching the reference implementations' output, so a
  seed gives the same chain on every platform.

## How it compares

Against emcee 3.1.6 and zeus 2.5.4, the Python ensemble samplers, with
batman 2.5.1 and PyTransit 2.6.18 as the transit model. Each sampler has
its own row, rustellar-mcmc first. Lower is better in every column: an
autocorrelation time (tau) or a count of log-probabilities is the cost of
an independent sample, and a time is wall time. Where one sampler is
clearly better (beyond the spread across seeds), its value is in
**bold**.

### The moves against emcee

Autocorrelation times from `tests/study.rs` (run with `--ignored`): the
largest over the parameters, averaged over three seeds, with their
spread. The targets are a ten-dimensional normal (which stands for any
Gaussian, for the affine-invariant moves) with 40 walkers and 20,000
steps, and Goodman & Weare's Rosenbrock density
`exp(-(100 (y - x^2)^2 + (1 - x)^2) / 20)` with 20 walkers and 50,000
steps. emcee ran the same targets (vectorised). Its walk move takes about
a millisecond per walker per step, so it ran only once, for 6,000 steps,
on the normal. Most moves cost one log-probability per walker per step,
so tau is also the log-probabilities per independent sample; the slice
moves take several per step. A move with one row is in rustellar-mcmc
only.

| Target | Move | Sampler | tau | Log-probabilities per independent sample | Seconds per 1000 steps |
|---|---|---|--:|--:|--:|
| normal, 10-d | stretch | rustellar-mcmc | 127 ± 2 | 127 | **0.0065** |
| | | emcee | 123 ± 3 | 123 | 0.30 |
| | walk | rustellar-mcmc | 40 ± 1 | 40 | **0.046** |
| | | emcee | 40 | 40 | 6.0 |
| | differential evolution | rustellar-mcmc | 35 ± 1 | 35 | **0.0080** |
| | | emcee | 35 ± 1 | 35 | 0.094 |
| | DE 0.8, snooker 0.2 | rustellar-mcmc | 40 ± 0.4 | 40 | 0.0088 |
| | slice, differential | rustellar-mcmc | 21 ± 0.2 | 102 | 0.017 |
| | slice, Gaussian | rustellar-mcmc | 21 ± 0.5 | 104 | 0.052 |
| Rosenbrock | stretch | rustellar-mcmc | 2323 ± 154 | 2323 | **0.0025** |
| | | emcee | 2278 ± 272 | 2278 | 0.27 |
| | walk | rustellar-mcmc | 848 ± 138 | 848 | 0.010 |
| | differential evolution | rustellar-mcmc | 698 ± 93 | 698 | **0.0035** |
| | | emcee | 908 ± 208 | 908 | 0.28 |
| | DE 0.8, snooker 0.2 | rustellar-mcmc | 1001 ± 262 | 1001 | 0.0038 |
| | slice, differential | rustellar-mcmc | 1209 ± 56 | 9046 | 0.0089 |
| | slice, Gaussian | rustellar-mcmc | 1032 ± 171 | 6272 | 0.014 |

Where both packages have a move, the times agree within their spread, as
expected for the same algorithm; rustellar-mcmc takes 12 to 130 times
less wall time per step. emcee's snooker move is left out because it
samples the wrong distribution: it scales its projection by the distance
to the third walker and halves the Hastings term, so a five-dimensional
normal comes out with only 42% to 78% of its true variance, depending on
its scale. rustellar-mcmc's snooker move is tested to give the right
variance at every scale. On these targets, differential evolution needs
the fewest log-probabilities per independent sample. The slice moves take
the fewest steps but several log-probabilities each. The wall times
measure each sampler's own overhead on cheap targets; for transits, where
the model dominates, see below.

### The slice moves against zeus

zeus is Karamanis & Beutler's own ensemble slice sampler. It ran on the
same targets, walkers, steps and seeds as the table above, and on the
transit posterior below (40 walkers, 30,000 steps with the first 5,000
discarded, using batman for the model). zeus's differential move tunes
its width until expansions and contractions are roughly balanced, then
stops tuning. Its Gaussian move keeps a fixed width of twice the other
walkers' spread, which corresponds to a width of 2 here
(`Move::slice_gaussian(2.0, 0)`). A move with one row is in
rustellar-mcmc only.

| Target | Move | Sampler | tau | Log-probabilities per independent sample | Seconds per 1000 steps |
|---|---|---|--:|--:|--:|
| normal, 10-d | differential, tuned | rustellar-mcmc | 21 ± 0.2 | 102 | **0.017** |
| | | zeus | 20.8 ± 0.3 | 102 | 1.2 |
| | Gaussian, width 2 | rustellar-mcmc | 20.6 ± 0.2 | 102 | **0.054** |
| | | zeus | 20.5 ± 0.3 | 102 | 1.4 |
| Rosenbrock | differential, tuned | rustellar-mcmc | 1209 ± 56 | 9046 | **0.0089** |
| | | zeus | **878 ± 16** | **6097** | 1.5 |
| | differential, width 2 | rustellar-mcmc | 480 ± 73 | 3789 | 0.010 |
| | Gaussian, width 2 | rustellar-mcmc | 626 ± 65 | 4821 | **0.016** |
| | | zeus | 556 ± 90 | 4280 | 1.7 |
| transit | differential, tuned | rustellar-mcmc | 140 | 864 | |
| | | zeus | **128** | **708** | |
| | differential, width 1 | rustellar-mcmc | 125 | 787 | |

With the width fixed, the two cost the same number of log-probabilities
per step to within 1.3% (6.96 and 6.88 at a width of 1 on the Rosenbrock
density, 4.877 and 4.874 on the normal), confirming they are the same
algorithm. Where they differ, it's because tuning settles on a different
width. zeus stops tuning after a few dozen steps, at a width that varies
from run to run (it picks pairs of walkers with Python's own `random`,
which numpy's seed doesn't control; an earlier run of the same study gave
1287 on the Rosenbrock density), whereas rustellar-mcmc tunes for `tune`
steps. Balancing expansions and contractions isn't optimal, though: on
the curved Rosenbrock density, a fixed width of 2 needs 2.4 times fewer
log-probabilities than the tuned width (zeus's tuned differential move
likewise needs more than its fixed-width Gaussian one), and on the normal
the fixed width costs nothing extra. On the transit, zeus needs 10% to
20% fewer log-probabilities per independent sample, but each one costs
four times as much. Its 43.6 ms per independent sample (one thread) is
3.3 times slower than rustellar-mcmc's tuned slice move on one thread
(13.1 ms) and 11 times slower than on four threads (3.9 ms). Both are
slower on this posterior than differential evolution.

### The transit posterior against emcee with batman

The test case is one hot Jupiter transit (500 points, 0.0006 d apart,
white noise of 1e-3; `k` 0.1, `a / R*` 10, `b` 0.3), with t0, k, a/R*, b,
q1, q2 and the baseline free under uniform priors. The reference is emcee
3.1.6 with batman 2.5.1, using the stretch move with 40 walkers for
60,000 steps: 2.4 million log-probabilities in 137 s, with
autocorrelation times from 170 steps (t0) to 620 (b). rustellar-mcmc uses
differential evolution with 40 walkers started from the fit's
covariance, for 30,000 steps with the first 5,000 discarded. Over 30
seeds, every 16th, 50th and 84th percentile of every coordinate and of
the star's density agrees with emcee's to within 0.093 of the posterior's
standard deviation, and every 2.5th and 97.5th to within 0.152, which is
what the two chains' Monte Carlo errors allow. The test
(`tests/transit.rs`) allows 0.15 and 0.3, because each platform's maths
library rounds differently and so draws a different chain from the same
seed.

### Grazing and eccentric transits against zeus

Two harder posteriors, each sampled with 40 walkers started from the fit,
using differential evolution with the snooker move a fifth of the time:

- A grazing transit (`k` 0.1, `a / R*` 10, `b` 1.0, noise of 5e-4, `k`
  uniform below 0.3): 200,000 steps, the first fifth discarded.
- An eccentric orbit (`e` 0.3, `w` 60 degrees, noise of 1e-3, the
  eccentricity free as sqrt(e) cos w and sqrt(e) sin w, the star's density
  known to 10%): 100,000 steps.

The references come from zeus 2.5.4 with batman 2.5.1, pooling four
chains of 40,000 steps for the grazing transit and eight of 120,000 for
the eccentric orbit. Each percentile comparison subtracts the reference's
own uncertainty at that percentile: how far its individual chains strayed
from the pooled result (`tests/reference/<case>_spread.csv`).

emcee 3.1.6 isn't used as the reference here. On the eccentric
posterior, four chains of its differential-evolution moves (300,000 steps
each) agreed with each other, but all of them missed a tail of the
distribution: q2 above 0.4, and sqrt(e) sin w below zero. zeus and
rustellar-mcmc both find that tail from any starting point, and their
log-probabilities agree to 0.002 at the same points. emcee's stretch move
mixes too slowly on either posterior.

Gaps between rustellar-mcmc's percentiles and zeus's, in zeus's standard
deviations and after subtracting its own spread, over 30 seeds (lower is
better):

| Posterior | Percentiles | Median gap | Worst gap | The test allows |
|---|---|--:|--:|--:|
| Grazing | 16th to 84th | 0.003 | 0.081 | 0.15 |
| | 2.5th and 97.5th | 0.010 | 0.03 | 0.3 |
| Eccentric | 16th to 84th | 0.19 | 0.37 | 0.5 |
| | 2.5th and 97.5th | 0.34 | 0.74 | 1.0 |

The grazing figures leave out 2 of the 30 seeds. In each of those, one
walker spent the whole run stuck in a narrow region where the planet
fully transits (`a / R*` near 16, `b` near 0.76), which shifts the 97.5th
percentiles of `a / R*` and the density by up to 7 sigma. One of zeus's
four chains did the same, so the grazing test uses the median of three
seeds.

On the eccentric orbit, the lower tail of t0 and sqrt(e) sin w mix slowly
in both samplers; in zeus their autocorrelation times reach 10,000 to
27,000 steps.

### Time per independent sample

The hot Jupiter posterior again, with 40 walkers and 30,000 steps (the
first 5,000 discarded). Time per independent sample is the run time
divided by 40 × 25,000 / (largest autocorrelation time); lower is better,
and the fastest for each move is in **bold**. emcee 3.1.6 runs with
batman 2.5.1 and with PyTransit 2.6.18 (its quadratic model, within 3e-8
of batman's), and rustellar-mcmc on 1 and 4 threads (`tests/study.rs`;
`cargo validate speed mcmc` reruns the table).

| Sampler | Move | tau | ms per independent sample |
|---|---|--:|--:|
| rustellar-mcmc, 1 thread | stretch | 520 | 7.9 |
| rustellar-mcmc, 4 threads | stretch | 520 | **2.7** |
| emcee + PyTransit | stretch | 543 | 24 |
| emcee + batman | stretch | 552 | 39 |
| rustellar-mcmc, 1 thread | differential evolution | 241 | 3.3 |
| rustellar-mcmc, 4 threads | differential evolution | 241 | **1.2** |
| emcee + PyTransit | differential evolution | 231 | 9.4 |
| emcee + batman | differential evolution | 239 | 16 |
| rustellar-mcmc, 1 thread | slice | 140 | 12 |
| rustellar-mcmc, 4 threads | slice | 140 | **3.6** |
| zeus 2.5.4 + batman | slice | 128 | 44 |

The autocorrelation times match emcee's for each move, and each
log-probability costs a third of PyTransit's and a fifth of batman's
under emcee. So on one thread rustellar-mcmc needs 2.8 to 4.9 times less
time per independent sample, and on four threads 8 to 14 times less. The
slice move mixes best per step but needs 864 log-probabilities per
independent sample against differential evolution's 289, so on a cheap
posterior like this one differential evolution is faster.

### Threads

A transit posterior (t0, k, a/R*, b, q1, q2 and the baseline free; 40
walkers, the stretch move, 1000 steps; `tests/study.rs`) on a 16-thread
machine: the time on one thread, and how many times faster each thread
count runs. The chains are bit-identical at every thread count.

| Points | Time on 1 thread | 2 threads | 4 threads | 8 threads | 16 threads |
|---|--:|--:|--:|--:|--:|
| 500 | 0.55 s | 1.8× | **2.9×** | **2.9×** | 1.4× |
| 5000 | 6.4 s | 1.9× | 3.6× | 5.6× | **5.8×** |

Each half-step has only 20 log-probabilities to share out, so when they're
cheap the threads soon spend more time waiting than working. A few
threads help on short light curves, and more on long ones.

## Quick start

```rust
use rustellar_mcmc::{Ensemble, LogProbability};

let target = |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>();
let start = vec![vec![0.1], vec![-0.1]];
let chain = Ensemble::new(start)?.with_seed(1).run(&target, 1000)?;
assert_eq!(chain.steps(), 1000);
# Ok::<(), rustellar_mcmc::McmcError>(())
```

## References

- Blackman, D. & Vigna, S. 2021, ACM TOMS, 47, 36
- ter Braak, C. J. F. 2006, Statistics and Computing, 16, 239
- ter Braak, C. J. F. & Vrugt, J. A. 2008, Statistics and Computing, 18, 435
- Eastman, J., Gaudi, B. S. & Agol, E. 2013, PASP, 125, 83
- Foreman-Mackey, D., Hogg, D. W., Lang, D. & Goodman, J. 2013, PASP, 125, 306
- Geyer, C. J. 1992, Statistical Science, 7, 473
- Goodman, J. & Weare, J. 2010, CAMCoS, 5, 65
- Karamanis, M. & Beutler, F. 2021, Statistics and Computing, 31, 61
- Kipping, D. M. 2013, MNRAS, 435, 2152
- Neal, R. M. 2003, Annals of Statistics, 31, 705
- Nelson, B., Ford, E. B. & Payne, M. J. 2014, ApJS, 210, 11
- Seager, S. & Mallen-Ornelas, G. 2003, ApJ, 585, 1038
- Sokal, A. 1997, in Functional Integration, NATO ASI Series B, 361, 131
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. & Bürkner, P.-C. 2021, Bayesian Analysis, 16, 667
- Wichura, M. J. 1988, Applied Statistics, 37, 477

## License

MIT or Apache-2.0.

# rustellar-orbit

Keplerian orbits in pure Rust, starting with Kepler's equation solved to
full double precision: the base of radial-velocity and astrometric orbit
models.

Part of [rustellar](https://github.com/khaelemw/rustellar). Use it on its own, or through the
`rustellar` crate with the `orbit` feature.

```toml
[dependencies]
# Through the umbrella crate:
rustellar = { version = "0.1", features = ["orbit"] }
# Or this crate alone:
rustellar-orbit = "0.1"
```

**Status:** unreleased. The API may still change before 1.0.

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

```rust
use rustellar_orbit::Kepler;

let kepler = Kepler::new(0.3)?;
let a = kepler.anomalies(2.0);
assert!((a.eccentric() - 0.3 * a.sin_eccentric() - 2.0).abs() < 1e-15);
# Ok::<(), rustellar_orbit::OrbitError>(())
```

## Accuracy

Against the exact solution (mpmath at 50 digits) on 36,077 inputs
(`tests/kepler.rs`): a grid of eccentricities up to `1 - 2^-52` and mean
anomalies down to `1e-300` and up to pi; 20,000 random pairs with `|M|`
up to 10 pi; 4,000 in the corner where `1 - e` falls to `2^-53` and `M`
to `1e-12`; and 200 mean anomalies up to `1e6` in size. exoplanet-core
0.4.0's solver (Raposo-Pulido & Pelaez 2017 with Brandt et al. 2021's
refinements) ran on the same inputs:

| Inputs | `E`, this crate | sines and cosines, this crate | true anomaly, exoplanet-core |
|---|--:|--:|--:|
| Grid | 1 ulp | 4.4e-16 | 2.6e-7 |
| Random | 1 ulp | 5.6e-16 | 6.6e-13 |
| Corner, `e` near 1 | 1 ulp | 3.3e-16 | 1.1e-8 |
| Large `M` | 1 ulp | 3.3e-16 | 3.0e-10 |

The sines of `E` and of the true anomaly are also within 1e-15 of their
own size wherever `M` is within `[-pi, pi]`. (After reducing a larger
`M`, the reduced value is rounded to a float near pi, so a small sine
there is known only to a part in 1e16 of pi.) Solving many at once from
the table is as accurate.

## Speed

One thread, on an AMD Ryzen 7 5700G, Rust 1.99, Python 3.12 (numpy 2.4):
the time per mean anomaly, from the mean anomalies to the anomalies
(exoplanet-core: the true anomaly's sine and cosine, after reducing `M`
to `[0, 2 pi)` as it needs; PyTransit 2.6.18: the true anomaly from its
Newton iteration to 1e-8). `cargo validate speed orbit` reruns them.

| Mean anomalies | e | rustellar-orbit | exoplanet-core 0.4.0 | PyTransit 2.6.18 |
|--:|--:|--:|--:|--:|
| 100 | 0.1 | 85 ns | 158 ns | 149 ns |
| 100 | 0.5 | 82 ns | 160 ns | 170 ns |
| 100 | 0.9 | 83 ns | 160 ns | 202 ns |
| 100 | 0.999 | 84 ns | 164 ns | 219 ns |
| 1,000,000 | 0.1 | 48 ns | 58 ns | 80 ns |
| 1,000,000 | 0.5 | 49 ns | 57 ns | 107 ns |
| 1,000,000 | 0.9 | 50 ns | 59 ns | 124 ns |
| 1,000,000 | 0.999 | 53 ns | 58 ns | 409 ns |

At 100 the Python packages' own call overhead is part of their time.

## References

- Brandt, T. D., et al. 2021, AJ, 162, 186 (orvara; tabulated starters)
- Markley, F. L. 1995, Celest. Mech. Dyn. Astron., 63, 101
- Raposo-Pulido, V., & Pelaez, J. 2017, MNRAS, 467, 1702

## License

MIT or Apache-2.0.

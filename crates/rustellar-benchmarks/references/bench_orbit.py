"""exoplanet-core and PyTransit solving Kepler's equation: timings for
rustellar-benchmarks's orbit speed table. The same inputs as the Rust side:
n mean anomalies evenly over [-pi, pi) at one eccentricity, the true
anomaly's sine and cosine (exoplanet-core's kepler, after reducing M to
[0, 2 pi) as it needs) or the true anomaly (PyTransit's ta_newton_v, its
Newton iteration to 1e-8, with t0 = 0 and P = 2 pi so its mean anomaly is
the time less its offset for w = pi / 2). The best of seven repeats, each
the mean of a loop lasting about 0.2 s.

Writes crates/rustellar-benchmarks/data/speed_orbit.csv, cases
"<n> e <e>", package "exoplanet-core 0.4.0" or "PyTransit 2.6.18".

Run: python crates/rustellar-benchmarks/references/bench_orbit.py
"""

import os
import sys
import time

import exoplanet_core
import numpy as np
import pytransit
from pytransit.orbits import orbits_py as pt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "speed_orbit.csv")

SIZES = [100, 1_000_000]
ECCENTRICITIES = [0.1, 0.5, 0.9, 0.999]


def best(fn):
    began = time.perf_counter()
    fn()
    once = time.perf_counter() - began
    number = max(1, int(0.2 / max(once, 1e-6)))
    times = []
    for _ in range(7):
        began = time.perf_counter()
        for _ in range(number):
            fn()
        times.append((time.perf_counter() - began) / number)
    return min(times)


def main():
    with open(OUT, "w", newline="\n") as fp:
        fp.write("case,package,seconds\n")
        for n in SIZES:
            m = -np.pi + 2 * np.pi * np.arange(n) / n
            for e in ECCENTRICITIES:
                ee = np.full(n, e)
                s = best(lambda: exoplanet_core.kepler(np.mod(m, 2 * np.pi), ee))
                fp.write(f"{n} e {e},exoplanet-core {exoplanet_core.__version__},{s!r}\n")
                p = best(lambda: pt.ta_newton_v(m, 0.0, 2 * np.pi, e, 0.5 * np.pi))
                fp.write(f"{n} e {e},PyTransit {pytransit.__version__},{p!r}\n")
                print(f"{n:8} e {e:6}: exoplanet-core {s * 1e9 / n:7.1f} ns, "
                      f"PyTransit {p * 1e9 / n:7.1f} ns each", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()

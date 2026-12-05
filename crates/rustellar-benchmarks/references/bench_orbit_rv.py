"""scipy fitting radial velocities with exoplanet-core's model: timings for
rustellar-benchmarks's orbit speed table. The cases, starting guesses and
methods of make_orbit_rv_reference.py (the same data, from the same seed):
least_squares (method "lm", tolerances 1e-12, its own differenced
Jacobian), then with jitter minimize (L-BFGS-B) of the negative
log-likelihood. The best of seven repeats, each the mean of a loop lasting
about 0.2 s.

Writes crates/rustellar-benchmarks/data/speed_orbit_rv.csv, cases
"rv <case>", package "scipy <version> + exoplanet-core <version>".

Run: python crates/rustellar-benchmarks/references/bench_orbit_rv.py
"""

import os
import sys
import time

import exoplanet_core
import numpy as np
import scipy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_orbit_rv_reference as reference  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "speed_orbit_rv.csv")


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
    rng = np.random.default_rng(29)
    cases = [reference.Case(spec, rng) for spec in reference.CASES]
    package = f"scipy {scipy.__version__} + exoplanet-core {exoplanet_core.__version__}"
    with open(OUT, "w", newline="\n") as fp:
        fp.write("case,package,seconds\n")
        for c in cases:
            # The starting point once, outside the timing (its Python loop
            # is not the fit's).
            x0 = c.start()
            s = best(lambda: reference.scipy_fit(c, x0))
            fp.write(f"rv {c.name},{package},{s!r}\n")
            print(f"rv {c.name}: {s * 1e3:.2f} ms", flush=True)


if __name__ == "__main__":
    main()

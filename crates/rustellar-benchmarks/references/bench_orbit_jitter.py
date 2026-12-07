"""Astrometric jitter fits: timings for rustellar-benchmarks's orbit speed
table.

The four cases of make_orbit_jitter_reference.py (regenerated from its
seed, as it wrote them), each fitted with the background alone and at the
true orbit: scipy's minimize (BFGS, analytic gradient) over the linear
parameters and ln s together, maximum likelihood only, and scipy's
minimize_scalar (bounded, xatol 1e-12) over ln s with numpy.linalg.lstsq
inside, both estimates; as in the reference script. The data's set-up is
not timed. Seconds per fit: the best of three repeats, each as many fits
as take 0.2 s.

Writes crates/rustellar-benchmarks/data/speed_orbit_jitter.csv, cases
"jitter <bfgs|bounded> <case> <background|orbit> <ml|reml>", package
"scipy <version>".

Run: python -I crates/rustellar-benchmarks/references/bench_orbit_jitter.py
"""

import os
import sys
import time
from importlib.metadata import version

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_orbit_jitter_reference import blocks, load_cases, scale_of, scipy_joint, scipy_profile  # noqa: E402

OUT = os.path.join(HERE, "..", "data", "speed_orbit_jitter.csv")


def timed(f):
    f()
    number, start = 0, time.perf_counter()
    while time.perf_counter() - start < 0.2:
        f()
        number += 1
    runs = []
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(number):
            f()
        runs.append((time.perf_counter() - start) / number)
    return min(runs)


def main():
    package = f"scipy {version('scipy')}"
    with open(OUT, "w", newline="\n") as fp:
        fp.write("case,package,seconds\n")
        for c in load_cases():
            scale = scale_of(c)
            for fit, trial in (("background", None), ("orbit", c["truth"])):
                plain = blocks(c, trial, False)
                for estimate in ("ml", "reml"):
                    restricted = estimate == "reml"
                    name = f"{c['name']} {fit} {estimate}"
                    s = timed(lambda: scipy_profile(plain, restricted, scale))
                    fp.write(f"jitter bounded {name},{package},{s!r}\n")
                    print(f"bounded {name}: {s * 1e3:.2f} ms", flush=True)
                    if not restricted:
                        s = timed(lambda: scipy_joint(plain, scale))
                        fp.write(f"jitter bfgs {name},{package},{s!r}\n")
                        print(f"bfgs {name}: {s * 1e3:.2f} ms", flush=True)


if __name__ == "__main__":
    main()

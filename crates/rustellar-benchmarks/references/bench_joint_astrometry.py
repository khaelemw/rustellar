"""The joint log-probability of astrometry and radial velocities written in
numpy (the astrometric orbit and its marginalised background) and
exoplanet-core (the velocities): timings for rustellar-benchmarks's joint
speed table. The posterior of make_joint_astrometry_reference.py (read from
its data), one process: at the truth (the mean of 300 calls, the best of
seven repeats) and over the 300 points of joint_astrometry_loglike.csv (the
best of seven).

Writes crates/rustellar-benchmarks/data/speed_joint_astrometry.csv, cases
"truth" and "about the truth", package "numpy <version> + exoplanet-core
<version>", seconds per evaluation.

Run: python crates/rustellar-benchmarks/references/bench_joint_astrometry.py
"""

import csv
import os
import sys
import time
from importlib.metadata import version

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_joint_astrometry_reference import OUT, Posterior, to_x  # noqa: E402

DATA = os.path.join(HERE, "..", "data", "speed_joint_astrometry.csv")


def main():
    post = Posterior()
    x = to_x()
    points = [np.array([float(v) for v in list(r.values())[:11]])
              for r in csv.DictReader(open(os.path.join(OUT, "joint_astrometry_loglike.csv")))]
    truth = []
    about = []
    for _ in range(7):
        start = time.perf_counter()
        for _ in range(300):
            post(x)
        truth.append((time.perf_counter() - start) / 300)
        start = time.perf_counter()
        for p in points:
            post(p)
        about.append((time.perf_counter() - start) / len(points))
    package = f"numpy {np.__version__} + exoplanet-core {version('exoplanet-core')}"
    with open(DATA, "w", newline="\n") as fp:
        fp.write("case,package,seconds\n")
        fp.write(f"truth,{package},{min(truth)!r}\n")
        fp.write(f"about the truth,{package},{min(about)!r}\n")
    print(f"truth {min(truth) * 1e6:.1f} us, about {min(about) * 1e6:.1f} us")


if __name__ == "__main__":
    main()

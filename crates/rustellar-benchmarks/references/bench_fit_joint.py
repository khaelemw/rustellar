"""batman and PyTransit with scipy least_squares: joint fit timings for
rustellar-benchmarks's speed table. The same joint fits as
make_fit_joint_reference.py (its methods and options), on the light curves
it wrote to crates/rustellar-fit/tests/reference: the best of seven
repeats, each the mean of a loop of fits lasting about 0.2 s.

Writes crates/rustellar-benchmarks/data/speed_fit_joint.csv, cases
"joint <case> <method>" (method: lm 2-point, trf 3-point, tight,
PyTransit), package "batman 2.5.1" or "PyTransit 2.6.18".

Run: python crates/rustellar-benchmarks/references/bench_fit_joint.py
"""

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import batman  # noqa: E402
import numpy as np  # noqa: E402
import pytransit  # noqa: E402

import make_fit_joint_reference as ref  # noqa: E402
from bench_fit import SHORT, best  # noqa: E402

ROOT = os.path.join(HERE, "..", "..", "..")
DATA = os.path.join(ROOT, "crates", "rustellar-fit", "tests", "reference")
OUT = os.path.join(ROOT, "crates", "rustellar-benchmarks", "data", "speed_fit_joint.csv")


def cases():
    """Each case: its name, whether k is each light curve's own, and its
    light curves as make_fit_joint_reference.py lists them, with their
    times and fluxes."""
    points = {}
    with open(os.path.join(DATA, "joint_points.csv")) as fp:
        for row in csv.DictReader(fp):
            key = (row["case"], int(row["light_curve"]))
            points.setdefault(key, ([], []))
            points[key][0].append(float(row["time"]))
            points[key][1].append(float(row["flux"]))
    out = {}
    with open(os.path.join(DATA, "joint_cases.csv")) as fp:
        for row in csv.DictReader(fp):
            samples = int(row["samples"])
            exposure = (float(row["exposure_days"]), samples) if samples > 1 else None
            fixed = [f for f in row["fixed"].split(";") if f]
            truth = [float(row["truth_" + n]) for n in ref.NAMES]
            start = [float(row["start_" + n]) for n in ref.NAMES]
            t, flux = points[(row["case"], int(row["light_curve"]))]
            case = out.setdefault(row["case"], (row["separate_k"] == "1", []))
            case[1].append((truth, start, None, float(row["sigma"]), None, exposure, fixed,
                            np.array(t), np.array(flux)))
    return out


def main():
    packages = {
        "batman": f"batman {batman.__version__}",
        "PyTransit": f"PyTransit {pytransit.__version__}",
    }
    with open(OUT, "w", newline="\n") as fp:
        fp.write("case,package,seconds\n")
        for name, (separate, rows) in cases().items():
            curves = [r[:7] for r in rows]
            fluxes = [r[8] for r in rows]
            sigmas = [r[3] for r in rows]
            for label, kind, options in ref.METHODS:
                # The models set up once, as a user fitting would.
                models = [kind(r[7], r[5]) for r in rows]
                s = best(lambda: ref.fit(models, fluxes, sigmas, curves, separate, options))
                package = packages[label.split(" ")[0]]
                fp.write(f"joint {name} {SHORT[label]},{package},{s!r}\n")
                print(f"joint {name:22} {SHORT[label]:12} {s * 1e3:9.2f} ms", flush=True)


if __name__ == "__main__":
    main()

"""thejoker's marginal likelihoods: timings for rustellar-benchmarks's
orbit speed table. The single and trend cases of
make_orbit_joker_reference.py (read from rustellar-orbit's reference
files), 65,536 prior samples drawn from its prior (numpy, seeded), one
process: TheJoker.marginal_ln_likelihood(..., in_memory=True). The best of
five repeats.

Writes crates/rustellar-benchmarks/data/speed_orbit_joker.csv, cases
"joker <case>", package "thejoker <version>", seconds for all the samples.

Run: python crates/rustellar-benchmarks/references/bench_orbit_joker.py
"""

import csv
import os
import time
import warnings

import astropy.units as u
import numpy as np

warnings.filterwarnings("ignore")
import thejoker as tj  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "..", "rustellar-orbit", "tests", "reference")
OUT = os.path.join(HERE, "..", "data", "speed_orbit_joker.csv")
N = 65536


def main():
    cases = {r["case"]: r for r in csv.DictReader(open(os.path.join(REF, "joker_cases.csv")))}
    points = list(csv.DictReader(open(os.path.join(REF, "joker_points.csv"))))
    with open(OUT, "w", newline="\n") as fp:
        fp.write("case,package,seconds\n")
        for name in ["single", "trend"]:
            c = cases[name]
            rows = [p for p in points if p["case"] == name]
            data = tj.RVData(t=np.array([float(p["t"]) for p in rows]),
                             rv=np.array([float(p["v"]) for p in rows]) * u.km / u.s,
                             rv_err=np.array([float(p["error"]) for p in rows]) * u.km / u.s,
                             t_ref=False)
            sigma_v = float(c["sigma_v"]) * u.km / u.s
            kwargs = {}
            if c["sigma_trend"]:
                sigma_v = [sigma_v, float(c["sigma_trend"]) * u.km / u.s / u.day]
                kwargs["poly_trend"] = 2
            prior = tj.JokerPrior.default(
                P_min=float(c["period_min"]) * u.day, P_max=float(c["period_max"]) * u.day,
                sigma_K0=float(c["sigma_k0"]) * u.km / u.s, P0=float(c["p0"]) * u.day,
                sigma_v=sigma_v, **kwargs)
            samples = prior.sample(N, rng=np.random.default_rng(1))
            joker = tj.TheJoker(prior, rng=np.random.default_rng(0))
            joker.marginal_ln_likelihood(data, samples, in_memory=True)
            best = min(
                (lambda: (lambda b: (joker.marginal_ln_likelihood(data, samples, in_memory=True),
                                     time.perf_counter() - b)[1])(time.perf_counter()))()
                for _ in range(5))
            fp.write(f"joker {name},thejoker {tj.__version__},{best!r}\n")
            print(f"joker {name}: {best * 1e9 / N:.0f} ns per sample", flush=True)


if __name__ == "__main__":
    main()

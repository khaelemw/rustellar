"""Astrometric orbit periodograms and background fits: timings for
rustellar-benchmarks's orbit speed table.

The three cases of make_orbit_astrometry_reference.py (read from
rustellar-orbit's reference files), each over the same grid as the Rust
benchmark: 1,000 periods log-spaced from 20 to 3,000 d, and at each the
circular orbit and e = 0.3 and 0.6 at 4 times of periastron (9,000
trials). The textbook numpy periodogram: the whitened design vectorised
(Kepler's equation by exoplanet-core), np.linalg.lstsq per trial, the fall
in chi^2 from the background's. And htof's AstrometricFitter.fit_line for
the background alone (the two-dimensional cases), on a fitter built once
(its set-up is not timed; rustellar's background fit sets up every time). The best of three
repeats (five for htof).

Writes crates/rustellar-benchmarks/data/speed_orbit_astrometry.csv, cases
"astrometry <case>" (seconds for all the trials, package "numpy <version>")
and "background <case>" (seconds per fit, package "htof <version>").

Run: python crates/rustellar-benchmarks/references/bench_orbit_astrometry.py
"""

import csv
import os
import time
import warnings
from importlib.metadata import version

import numpy as np

warnings.filterwarnings("ignore")
import exoplanet_core as xo  # noqa: E402
from htof.fit import AstrometricFitter  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "..", "rustellar-orbit", "tests", "reference")
OUT = os.path.join(HERE, "..", "data", "speed_orbit_astrometry.csv")
PERIODS = np.geomspace(20.0, 3000.0, 1000)
ECCENTRICITIES = [0.3, 0.6]
PHASES = 4


def load(name, kind, motion, reference):
    rows = [r for r in csv.DictReader(open(os.path.join(REF, "astrometry_epochs.csv")))
            if r["case"] == name]
    f = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
    t = f("t")
    parallax = rows[0]["parallax_ra"] != ""
    idx, u, v, y = [], [], [], []
    for i, r in enumerate(rows):
        if kind == "positions":
            sa, sd, rho = float(r["ra_error"]), float(r["dec_error"]), float(r["correlation"])
            s = np.sqrt((1 - rho) * (1 + rho))
            u1, u2, v2 = 1 / sa, -rho / (sa * s), 1 / (sd * s)
            idx += [i, i]
            u += [u1, u2]
            v += [0.0, v2]
            y += [u1 * float(r["ra"]), u2 * float(r["ra"]) + v2 * float(r["dec"])]
        else:
            psi, err = float(r["scan_angle"]), float(r["error"])
            idx.append(i)
            u.append(np.sin(psi) / err)
            v.append(np.cos(psi) / err)
            y.append(float(r["abscissa"]) / err)
    idx, u, v, y = np.array(idx), np.array(u), np.array(v), np.array(y)
    tau = t[idx] - reference
    cols = [(np.ones_like(tau), 0 * tau), (0 * tau, np.ones_like(tau))]
    if motion != "static":
        cols += [(tau, 0 * tau), (0 * tau, tau)]
    if motion == "accelerated":
        cols += [(tau * tau / 2, 0 * tau), (0 * tau, tau * tau / 2)]
    if parallax:
        cols.append((f("parallax_ra")[idx], f("parallax_dec")[idx]))
    design = np.column_stack([u * a + v * b for a, b in cols])
    return {"t": t, "idx": idx, "u": u, "v": v, "y": y, "design": design, "rows": rows,
            "parallax": parallax}


def periodogram(c, reference):
    t, idx, u, v, y, d0 = c["t"], c["idx"], c["u"], c["v"], c["y"], c["design"]
    x0, *_ = np.linalg.lstsq(d0, y, rcond=None)
    chi0 = float(np.sum((y - d0 @ x0) ** 2))
    best = np.empty(len(PERIODS))
    for k, p in enumerate(PERIODS):
        top = -np.inf
        trials = [(0.0, reference)] + [(e, reference + p * j / PHASES)
                                       for e in ECCENTRICITIES for j in range(PHASES)]
        for e, tp in trials:
            m = np.mod(2 * np.pi * (t - tp) / p, 2 * np.pi)
            sinf, cosf = xo.kepler(m, e + np.zeros_like(m))
            den = 1 + e * cosf
            x = ((e + cosf) / den - e)[idx]
            yy = ((1 - e * e) * sinf / den)[idx]
            d = np.column_stack([d0, v * x, u * x, v * yy, u * yy])
            sol, *_ = np.linalg.lstsq(d, y, rcond=None)
            r = y - d @ sol
            top = max(top, chi0 - float(r @ r))
        best[k] = top
    return best


def main():
    cases = list(csv.DictReader(open(os.path.join(REF, "astrometry_cases.csv"))))
    trials = len(PERIODS) * (1 + len(ECCENTRICITIES) * PHASES)
    with open(OUT, "w", newline="\n") as fp:
        fp.write("case,package,seconds\n")
        for case in cases:
            name, reference = case["case"], float(case["reference"])
            c = load(name, case["kind"], case["motion"], reference)
            runs = []
            for _ in range(3):
                start = time.perf_counter()
                periodogram(c, reference)
                runs.append(time.perf_counter() - start)
            fp.write(f"astrometry {name},numpy {np.__version__},{min(runs)!r}\n")
            print(f"astrometry {name}: {min(runs) * 1e9 / trials:.0f} ns per trial", flush=True)
            if case["kind"] != "positions":
                continue
            rows = c["rows"]
            icov = []
            for r in rows:
                sa, sd, rho = float(r["ra_error"]), float(r["dec_error"]), float(r["correlation"])
                icov.append(np.linalg.inv([[sa * sa, rho * sa * sd], [rho * sa * sd, sd * sd]]))
            kw = {}
            if c["parallax"]:
                kw["parallactic_pertubations"] = {
                    "ra_plx": np.array([float(r["parallax_ra"]) for r in rows]),
                    "dec_plx": np.array([float(r["parallax_dec"]) for r in rows])}
            ra = np.array([float(r["ra"]) for r in rows])
            dec = np.array([float(r["dec"]) for r in rows])
            # The fitter is built once (its matrices, in Python per epoch),
            # as in a sampler that refits the same epochs; only fit_line is
            # timed.
            fitter = AstrometricFitter(inverse_covariance_matrices=np.array(icov),
                                       epoch_times=c["t"], use_parallax=c["parallax"],
                                       fit_degree=1, central_epoch_ra=reference,
                                       central_epoch_dec=reference, **kw)
            runs = []
            for _ in range(5):
                start = time.perf_counter()
                for _ in range(100):
                    fitter.fit_line(ra, dec)
                runs.append((time.perf_counter() - start) / 100)
            fp.write(f"background {name},htof {version('htof')},{min(runs)!r}\n")
            print(f"background {name}: {min(runs) * 1e6:.0f} us per fit", flush=True)


if __name__ == "__main__":
    main()

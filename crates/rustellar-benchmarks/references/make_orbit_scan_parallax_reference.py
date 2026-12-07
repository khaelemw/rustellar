"""Reference values for rustellar-orbit's along-scan parallax factors: one
factor per along-scan measurement, the displacement per unit parallax
along its scan, entering the whitened design as f / sqrt(e^2 + s^2).

Two synthetic cases (seeded; offsets in mas, times in days), each 200
along-scan measurements with errors 0.1, a linear motion, a parallax of
3 and an orbit (P 500 d, e 0.3, a 0.5):

- scan: no jitter;
- scan_jitter: noise of sqrt(0.1^2 + 0.07^2), fitted with the jitter
  fixed at 0.07.

The along-scan factor is f = pa sin(psi) + pd cos(psi) for smooth
right-ascension and declination factors pa, pd: what an along-scan
catalogue publishes.

For each, the linear fit of the background (offsets, proper motion,
parallax) alone and with the orbit at the truth: every parameter exactly
(mpmath at 50 digits, normal equations) with its standard deviation, and
numpy's (np.linalg.lstsq on the whitened design); and chi^2 of each fit,
exact.

Writes crates/rustellar-orbit/tests/reference/astrometry_scan_parallax_*.csv.

Run: python -I crates/rustellar-benchmarks/references/make_orbit_scan_parallax_reference.py
"""

import os
import sys

import mpmath as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_orbit_astrometry_reference import mp_lstsq, mp_xy, np_xy, thiele_innes  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
OUT = os.path.join(ROOT, "crates", "rustellar-orbit", "tests", "reference")

mp.mp.dps = 50
T0 = 2458000.0
TRUTH = (500.0, 0.3, 140.0, 0.5, 1.0, 2.0, 0.6)

# name, n, jitter
CASES = [("scan", 200, 0.0), ("scan_jitter", 200, 0.07)]


def make_case(rng, name, n, jitter):
    t = np.sort(T0 + rng.uniform(0, 2000, n))
    reference = float(np.mean(t))
    p, e, tpo, a, inc, w, node = TRUTH
    orbit = (p, e, T0 + tpo)
    ti = [float(v) for v in thiele_innes(mp.mpf(a), mp.mpf(inc), mp.mpf(w), mp.mpf(node))]
    epochs = []
    for tk in t:
        tau = tk - reference
        phase = 2 * np.pi * (tk - T0) / 365.25
        pa, pd = float(np.sin(phase)), float(0.4 * np.cos(phase + 0.3))
        psi = float(rng.uniform(0, 2 * np.pi))
        f = float(pa * np.sin(psi) + pd * np.cos(psi))
        x, y = (float(v) for v in mp_xy(tk, *orbit))
        ra = 2.0 + 0.004 * tau + ti[1] * x + ti[3] * y
        dec = -1.0 - 0.002 * tau + ti[0] * x + ti[2] * y
        noise = rng.normal(0, np.hypot(0.1, jitter))
        wv = ra * np.sin(psi) + dec * np.cos(psi) + 3.0 * f + noise
        epochs.append({"t": float(tk), "w": float(wv), "w_err": 0.1, "psi": psi, "f": f})
    return {"name": name, "reference": reference, "epochs": epochs, "truth": orbit,
            "jitter": jitter}


def design(case, trial, exact):
    """Whitened rows and measurements; at 50 digits if exact."""
    f = mp.mpf if exact else float
    rows, ys = [], []
    for ep in case["epochs"]:
        tau = f(ep["t"]) - f(case["reference"])
        psi = f(ep["psi"])
        s, c = (mp.sin(psi), mp.cos(psi)) if exact else (np.sin(psi), np.cos(psi))
        err = mp.hypot(f(ep["w_err"]), f(case["jitter"])) if exact else \
            np.hypot(ep["w_err"], case["jitter"])
        cols = [(f(1), f(0)), (f(0), f(1)), (tau, f(0)), (f(0), tau)]
        row = [(s * a + c * b) / err for a, b in cols] + [f(ep["f"]) / err]
        if trial is not None:
            if exact:
                x, y = mp_xy(ep["t"], *trial)
            else:
                xs, ysn = np_xy(np.array([ep["t"]]), *trial)
                x, y = float(xs[0]), float(ysn[0])
            row += [(s * a + c * b) / err for a, b in ((f(0), x), (x, f(0)), (f(0), y), (y, f(0)))]
        rows.append(row)
        ys.append(f(ep["w"]) / err)
    return rows, ys


def main():
    rng = np.random.default_rng(45)
    cases = [make_case(rng, *c) for c in CASES]
    with open(os.path.join(OUT, "astrometry_scan_parallax_epochs.csv"), "w", newline="\n") as fp:
        fp.write("case,t,ra,dec,ra_error,dec_error,correlation,abscissa,error,scan_angle,"
                 "parallax_ra,parallax_dec,parallax_along_scan\n")
        for c in cases:
            for ep in c["epochs"]:
                fp.write(f"{c['name']},{ep['t']!r},,,,,,{ep['w']!r},{ep['w_err']!r},"
                         f"{ep['psi']!r},,,{ep['f']!r}\n")
    with open(os.path.join(OUT, "astrometry_scan_parallax_cases.csv"), "w", newline="\n") as fp:
        fp.write("case,kind,motion,reference,period,e,tp,jitter\n")
        for c in cases:
            truth = ",".join(repr(float(v)) for v in c["truth"])
            fp.write(f"{c['name']},along_scan,linear,{c['reference']!r},{truth},{c['jitter']!r}\n")
    with open(os.path.join(OUT, "astrometry_scan_parallax_fit.csv"), "w", newline="\n") as fp:
        fp.write("case,orbit,index,exact,sd,numpy,exact_chi_squared\n")
        for c in cases:
            for orbit, trial in ((0, None), (1, c["truth"])):
                rows, ys = design(c, trial, True)
                x, chi, sd = mp_lstsq(rows, ys)
                nr, ny = design(c, trial, False)
                xn, *_ = np.linalg.lstsq(np.array(nr), np.array(ny), rcond=None)
                for j in range(len(x)):
                    fp.write(f"{c['name']},{orbit},{j},{mp.nstr(x[j], 25)},{mp.nstr(sd[j], 8)},"
                             f"{float(xn[j])!r},{mp.nstr(chi, 25)}\n")
            print(c["name"], "done", flush=True)


if __name__ == "__main__":
    main()

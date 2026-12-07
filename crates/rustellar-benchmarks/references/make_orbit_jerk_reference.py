"""Reference values for rustellar-orbit's motion with a jerk (x = x0 + mu
tau + g tau^2 / 2 + j tau^3 / 6, tau from the reference time).

Two synthetic cases (seeded; offsets in mas, times in days):

- scan: 150 along-scan measurements, errors 0.1, parallax, a jerk and an
  orbit (P 500 d, e 0.3, a 0.5);
- positions: 60 two-dimensional positions with correlated errors (0.1,
  0.15), parallax and a jerk, no orbit.

For each, the linear fit of the background (offsets, proper motion,
acceleration, jerk, parallax) alone and with the orbit at the truth
(scan only): every parameter exactly (mpmath at 50 digits, normal
equations) with its standard deviation, and numpy's (np.linalg.lstsq on
the whitened design); and chi^2 of each fit, exact.

Writes crates/rustellar-orbit/tests/reference/astrometry_jerk_*.csv.

Run: python -I crates/rustellar-benchmarks/references/make_orbit_jerk_reference.py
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

# name, kind, n, truth (P, e, t_p offset, a, i, w, node) or None
CASES = [
    ("scan", "along_scan", 150, (500.0, 0.3, 140.0, 0.5, 1.0, 2.0, 0.6)),
    ("positions", "positions", 60, None),
]


def make_case(rng, name, kind, n, truth):
    t = np.sort(T0 + rng.uniform(0, 2000, n))
    reference = float(np.mean(t))
    orbit = None
    if truth is not None:
        p, e, tpo, a, inc, w, node = truth
        orbit = (p, e, T0 + tpo)
        ti = [float(v) for v in thiele_innes(mp.mpf(a), mp.mpf(inc), mp.mpf(w), mp.mpf(node))]
    epochs = []
    for tk in t:
        tau = tk - reference
        pa = float(np.sin(2 * np.pi * (tk - T0) / 365.25))
        pd = float(0.4 * np.cos(2 * np.pi * (tk - T0) / 365.25 + 0.3))
        ra = 2.0 + 0.004 * tau + 2e-6 * tau ** 2 / 2 + 3e-9 * tau ** 3 / 6 + 3.0 * pa
        dec = -1.0 - 0.002 * tau - 1e-6 * tau ** 2 / 2 - 5e-9 * tau ** 3 / 6 + 3.0 * pd
        if orbit is not None:
            x, y = (float(v) for v in mp_xy(tk, *orbit))
            ra += ti[1] * x + ti[3] * y
            dec += ti[0] * x + ti[2] * y
        ep = {"t": float(tk), "pa": pa, "pd": pd}
        if kind == "positions":
            sa, sd = 0.1, 0.15
            rho = float(rng.uniform(-0.5, 0.5))
            cov = np.array([[sa * sa, rho * sa * sd], [rho * sa * sd, sd * sd]])
            na, nd = rng.multivariate_normal([0, 0], cov)
            ep.update(ra=float(ra + na), dec=float(dec + nd), ra_err=sa, dec_err=sd, corr=rho)
        else:
            psi = float(rng.uniform(0, 2 * np.pi))
            wv = ra * np.sin(psi) + dec * np.cos(psi) + rng.normal(0, 0.1)
            ep.update(w=float(wv), w_err=0.1, psi=psi)
        epochs.append(ep)
    return {"name": name, "kind": kind, "reference": reference, "epochs": epochs, "truth": orbit}


def design(case, trial, exact):
    """Whitened rows and measurements; at 50 digits if exact."""
    f = mp.mpf if exact else float
    rows, ys = [], []
    for ep in case["epochs"]:
        tau = f(ep["t"]) - f(case["reference"])
        cols = [(f(1), f(0)), (f(0), f(1)), (tau, f(0)), (f(0), tau),
                (tau * tau / 2, f(0)), (f(0), tau * tau / 2),
                (tau ** 3 / 6, f(0)), (f(0), tau ** 3 / 6),
                (f(ep["pa"]), f(ep["pd"]))]
        if trial is not None:
            if exact:
                x, y = mp_xy(ep["t"], *trial)
            else:
                xs, ysn = np_xy(np.array([ep["t"]]), *trial)
                x, y = float(xs[0]), float(ysn[0])
            cols += [(f(0), x), (x, f(0)), (f(0), y), (y, f(0))]
        if case["kind"] == "positions":
            sa, sd, rho = f(ep["ra_err"]), f(ep["dec_err"]), f(ep["corr"])
            s = mp.sqrt((1 - rho) * (1 + rho)) if exact else np.sqrt((1 - rho) * (1 + rho))
            u1, u2, v2 = 1 / sa, -rho / (sa * s), 1 / (sd * s)
            for u, v, y in ((u1, f(0), u1 * f(ep["ra"])), (u2, v2, u2 * f(ep["ra"]) + v2 * f(ep["dec"]))):
                rows.append([u * a + v * b for a, b in cols])
                ys.append(y)
        else:
            psi, err = f(ep["psi"]), f(ep["w_err"])
            s, c = (mp.sin(psi), mp.cos(psi)) if exact else (np.sin(psi), np.cos(psi))
            rows.append([(s * a + c * b) / err for a, b in cols])
            ys.append(f(ep["w"]) / err)
    return rows, ys


def main():
    rng = np.random.default_rng(47)
    cases = [make_case(rng, *c) for c in CASES]
    with open(os.path.join(OUT, "astrometry_jerk_epochs.csv"), "w", newline="\n") as fp:
        fp.write("case,t,ra,dec,ra_error,dec_error,correlation,abscissa,error,scan_angle,"
                 "parallax_ra,parallax_dec\n")
        for c in cases:
            for ep in c["epochs"]:
                g = lambda k: repr(ep[k]) if k in ep else ""  # noqa: E731
                fp.write(f"{c['name']},{g('t')},{g('ra')},{g('dec')},{g('ra_err')},{g('dec_err')},"
                         f"{g('corr')},{g('w')},{g('w_err')},{g('psi')},{g('pa')},{g('pd')}\n")
    with open(os.path.join(OUT, "astrometry_jerk_cases.csv"), "w", newline="\n") as fp:
        fp.write("case,kind,motion,reference,period,e,tp\n")
        for c in cases:
            truth = ",".join(repr(float(v)) for v in c["truth"]) if c["truth"] else ",,"
            fp.write(f"{c['name']},{c['kind']},jerk,{c['reference']!r},{truth}\n")
    with open(os.path.join(OUT, "astrometry_jerk_fit.csv"), "w", newline="\n") as fp:
        fp.write("case,orbit,index,exact,sd,numpy,exact_chi_squared\n")
        for c in cases:
            trials = [(0, None)] + ([(1, c["truth"])] if c["truth"] else [])
            for orbit, trial in trials:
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

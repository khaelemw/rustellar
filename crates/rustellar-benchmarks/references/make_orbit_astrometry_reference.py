"""Reference values for rustellar-orbit's astrometric orbits.

Three synthetic cases (seeded; offsets in mas, times in days from a
Julian-date-like origin):

- positions: 60 two-dimensional positions with correlated errors, parallax
  factors, a proper motion and an orbit (P 310 d, e 0.4, a 0.5 mas);
- along_scan: 90 one-dimensional along-scan measurements at varied scan
  angles, parallax, a proper motion and an acceleration, and an orbit
  (P 820 d, e 0.2, a 0.8 mas);
- faint: 200 two-dimensional positions with an orbit at a fifth of the
  errors (P 95 d, e 0.1, a 0.02 mas against 0.1 mas errors).

For each:

- trials: 150 (P, e, time of periastron), half random and half near the
  truth, with the fall in chi^2 from the background alone to the best
  orbit there: exact (mpmath at 50 digits, Kepler's equation to 50
  digits, the least-squares fits by normal equations at 50 digits, which
  leaves over 30 digits at these condition numbers), and numpy's (two
  np.linalg.lstsq fits differenced, Kepler's equation from exoplanet-core);
- the fit at the truth: every linear parameter, exact and numpy's;
- the background alone (offsets, proper motion, parallax): exact, and for
  the two-dimensional cases htof's (AstrometricFitter.fit_line, which
  builds its normal matrix in float32).

And orvara's relative orbit (orbit.calc_offsets) on 8 orbits (e up to
0.999) at 40 epochs each, against the exact positions: for orvara from its
own (reference epoch, mean longitude), for the crate from the time of
periastron as the double the file holds.

Writes crates/rustellar-orbit/tests/reference/astrometry_*.csv.

Run: python crates/rustellar-benchmarks/references/make_orbit_astrometry_reference.py
"""

import os
import sys
import tempfile
import warnings

import mpmath as mp
import numpy as np

warnings.filterwarnings("ignore")
import exoplanet_core as xo  # noqa: E402
from htof.fit import AstrometricFitter  # noqa: E402
from orvara import orbit as orv  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_orbit_rv_reference import mp_kepler  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
OUT = os.path.join(ROOT, "crates", "rustellar-orbit", "tests", "reference")

mp.mp.dps = 50
T0 = 2458000.0

# name, kind, motion, n, truth (P, e, t_p offset, a, i, w, node), errors
CASES = [
    ("positions", "positions", "linear", 60, (310.0, 0.4, 77.0, 0.5, 1.0, 2.0, 0.6), (0.1, 0.15)),
    ("along_scan", "along_scan", "accelerated", 90, (820.0, 0.2, 300.0, 0.8, 0.5, 4.0, 2.2), (0.12, None)),
    ("faint", "positions", "linear", 200, (95.0, 0.1, 20.0, 0.02, 2.0, 1.0, 1.5), (0.1, 0.1)),
]


def thiele_innes(a, i, w, node):
    sw, cw, sn, cn, ci = mp.sin(w), mp.cos(w), mp.sin(node), mp.cos(node), mp.cos(i)
    return [a * (cw * cn - sw * sn * ci), a * (cw * sn + sw * cn * ci),
            -a * (sw * cn + cw * sn * ci), -a * (sw * sn - cw * cn * ci)]


def mp_xy(t, p, e, tp):
    """X = cos E - e, Y = sqrt(1 - e^2) sin E at t, to 50 digits."""
    t, p, e, tp = mp.mpf(t), mp.mpf(p), mp.mpf(e), mp.mpf(tp)
    m = 2 * mp.pi * (t - tp) / p
    m = m - 2 * mp.pi * mp.floor((m + mp.pi) / (2 * mp.pi))
    big_e = mp_kepler(m, e) if e > 0 else m
    return mp.cos(big_e) - e, mp.sqrt(1 - e * e) * mp.sin(big_e)


def np_xy(t, p, e, tp):
    """The same in doubles: exoplanet-core's true anomaly, then E."""
    m = np.mod(2 * np.pi * (t - tp) / p, 2 * np.pi)
    sinf, cosf = xo.kepler(m, e + np.zeros_like(m))
    den = 1 + e * cosf
    return (e + cosf) / den - e, (1 - e * e) * sinf / den


def rows(case, exact):
    """Per measurement: (epoch, u, v, y), whitened by the inverse of the
    covariance's Cholesky factor; at 50 digits if exact, else in doubles."""
    f = mp.mpf if exact else float
    out = []
    for i, ep in enumerate(case["epochs"]):
        if case["kind"] == "positions":
            sa, sd, rho = f(ep["ra_err"]), f(ep["dec_err"]), f(ep["corr"])
            s = ((1 - rho) * (1 + rho)) ** 0.5 if not exact else mp.sqrt((1 - rho) * (1 + rho))
            u1, u2, v2 = 1 / sa, -rho / (sa * s), 1 / (sd * s)
            out.append((i, u1, f(0), u1 * f(ep["ra"])))
            out.append((i, u2, v2, u2 * f(ep["ra"]) + v2 * f(ep["dec"])))
        else:
            psi = f(ep["psi"])
            s, c = (mp.sin(psi), mp.cos(psi)) if exact else (np.sin(psi), np.cos(psi))
            err = f(ep["w_err"])
            out.append((i, s / err, c / err, f(ep["w"]) / err))
    return out


def background_columns(case, t, i):
    tau = t - case["reference"]
    cols = [(1.0, 0.0), (0.0, 1.0)]
    if case["motion"] != "static":
        cols += [(tau, 0.0), (0.0, tau)]
    if case["motion"] == "accelerated":
        cols += [(tau * tau / 2, 0.0), (0.0, tau * tau / 2)]
    if case["parallax"]:
        cols.append((case["epochs"][i]["pa"], case["epochs"][i]["pd"]))
    return cols


def mp_design(case, whitened, trial):
    d = []
    for (i, u, v, _) in whitened:
        t = mp.mpf(case["epochs"][i]["t"])
        u, v = mp.mpf(u), mp.mpf(v)
        cols = background_columns(case, t, i)
        row = [u * mp.mpf(cu) + v * mp.mpf(cv) for cu, cv in cols]
        if trial is not None:
            x, y = mp_xy(case["epochs"][i]["t"], *trial)
            row += [v * x, u * x, v * y, u * y]
        d.append(row)
    return d


def mp_lstsq(d, y):
    n = len(d[0])
    a = mp.matrix(n, n)
    b = mp.matrix(n, 1)
    for row, yi in zip(d, y):
        for j in range(n):
            b[j] += row[j] * yi
            for k in range(j, n):
                a[j, k] += row[j] * row[k]
    for j in range(n):
        for k in range(j):
            a[j, k] = a[k, j]
    x = mp.lu_solve(a, b)
    chi = mp.fsum((yi - mp.fsum(row[j] * x[j] for j in range(n))) ** 2 for row, yi in zip(d, y))
    cov = a ** -1
    return [x[j] for j in range(n)], chi, [mp.sqrt(cov[j, j]) for j in range(n)]


def np_design(case, whitened, trial):
    d = []
    for (i, u, v, _) in whitened:
        t = case["epochs"][i]["t"]
        row = [u * cu + v * cv for cu, cv in background_columns(case, t, i)]
        if trial is not None:
            x, y = np_xy(np.array([t]), *trial)
            row += [v * x[0], u * x[0], v * y[0], u * y[0]]
        d.append(row)
    return np.array(d)


def np_chi(d, y):
    x, *_ = np.linalg.lstsq(d, y, rcond=None)
    r = y - d @ x
    return x, float(r @ r)


def make_case(rng, name, kind, motion, n, truth, errors):
    p, e, tpo, a, inc, w, node = truth
    tp = T0 + tpo
    ti = [float(v) for v in thiele_innes(mp.mpf(a), mp.mpf(inc), mp.mpf(w), mp.mpf(node))]
    t = np.sort(T0 + rng.uniform(0, 1600, n))
    reference = float(np.mean(t))
    epochs = []
    for tk in t:
        x, y = (float(v) for v in mp_xy(tk, p, e, tp))
        ra_orb, dec_orb = ti[1] * x + ti[3] * y, ti[0] * x + ti[2] * y
        pa = float(np.sin(2 * np.pi * (tk - T0) / 365.25))
        pd = float(0.4 * np.cos(2 * np.pi * (tk - T0) / 365.25 + 0.3))
        tau = tk - reference
        ra = 2.0 + 0.004 * tau + 3.0 * pa + ra_orb
        dec = -1.0 - 0.002 * tau + 3.0 * pd + dec_orb
        if motion == "accelerated":
            ra += 1e-6 * tau * tau / 2
            dec -= 2e-6 * tau * tau / 2
        ep = {"t": float(tk), "pa": pa, "pd": pd}
        if kind == "positions":
            sa, sd = errors
            rho = float(rng.uniform(-0.5, 0.5))
            cov = np.array([[sa * sa, rho * sa * sd], [rho * sa * sd, sd * sd]])
            na, nd = rng.multivariate_normal([0, 0], cov)
            ep.update(ra=float(ra + na), dec=float(dec + nd), ra_err=sa, dec_err=sd, corr=rho)
        else:
            psi = float(rng.uniform(0, 2 * np.pi))
            err = errors[0]
            wv = ra * np.sin(psi) + dec * np.cos(psi) + rng.normal(0, err)
            ep.update(w=float(wv), w_err=err, psi=psi)
        epochs.append(ep)
    parallax = name != "faint"
    return {"name": name, "kind": kind, "motion": motion, "reference": reference,
            "epochs": epochs, "parallax": parallax, "truth": (p, e, tp), "ti": ti,
            "campbell": (a, inc, w, node)}


def orvara_offsets(rng):
    """orvara's relative orbit against the exact one."""
    lines = []
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rel.txt")
        for k, ecc in enumerate([0.0, 0.1, 0.4, 0.7, 0.9, 0.97, 0.99, 0.999]):
            ep = np.sort(2455000.0 + rng.uniform(0, 6000, 40))
            np.savetxt(path, np.c_[ep, np.ones(40), 0.1 * np.ones(40), 10 * np.ones(40), np.ones(40)])
            data = orv.Data(None, None, None, path, verbose=False)
            arg = rng.uniform(0, 2 * np.pi)
            par = np.array([1.0, 0.01, rng.uniform(1, 8), np.sqrt(ecc) * np.sin(arg),
                            np.sqrt(ecc) * np.cos(arg), rng.uniform(0.1, 3.0),
                            rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi), -5.0])
            prm = orv.Params(par)
            model = orv.Model(data)
            orv.calc_EA_RPP(data, prm, model)
            orv.calc_offsets(data, prm, model)
            sep, pa = model.return_relsep(), model.return_PAs()
            # orvara's own doubles, taken as exact.
            period, e, w = prm.per, prm.ecc, prm.arg
            tp = mp.mpf(data.refep) - mp.mpf(period) * (mp.mpf(prm.lam) - mp.mpf(w)) / (2 * mp.pi)
            tif = thiele_innes(mp.mpf(prm.sau), mp.mpf(prm.inc), mp.mpf(w), mp.mpf(prm.asc))
            # orvara's from its own (refep, lambda); the crate's from t_p
            # rounded to a double, as the file holds it.
            tpd = float(tp)
            for j, tk in enumerate(ep):
                x, y = mp_xy(tk, period, e, tp)
                ra, dec = tif[1] * x + tif[3] * y, tif[0] * x + tif[2] * y
                x, y = mp_xy(tk, period, e, tpd)
                rad, decd = tif[1] * x + tif[3] * y, tif[0] * x + tif[2] * y
                lines.append(f"{k},{period!r},{e!r},{float(tp)!r},{prm.sau!r},{prm.inc!r},{w!r},"
                             f"{prm.asc!r},{float(tk)!r},{mp.nstr(ra, 25)},{mp.nstr(dec, 25)},"
                             f"{float(sep[j] * np.sin(pa[j]))!r},{float(sep[j] * np.cos(pa[j]))!r},"
                             f"{mp.nstr(rad, 25)},{mp.nstr(decd, 25)}")
    return lines


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(35)
    cases = [make_case(rng, *c) for c in CASES]
    with open(os.path.join(OUT, "astrometry_epochs.csv"), "w", newline="\n") as fp:
        fp.write("case,t,ra,dec,ra_error,dec_error,correlation,abscissa,error,scan_angle,"
                 "parallax_ra,parallax_dec\n")
        for c in cases:
            for ep in c["epochs"]:
                g = lambda k: repr(ep[k]) if k in ep else ""  # noqa: E731
                pa = g("pa") if c["parallax"] else ""
                pd = g("pd") if c["parallax"] else ""
                fp.write(f"{c['name']},{g('t')},{g('ra')},{g('dec')},{g('ra_err')},{g('dec_err')},"
                         f"{g('corr')},{g('w')},{g('w_err')},{g('psi')},{pa},{pd}\n")
    with open(os.path.join(OUT, "astrometry_cases.csv"), "w", newline="\n") as fp:
        fp.write("case,kind,motion,reference,period,e,tp,a,inclination,omega,node\n")
        for c in cases:
            fp.write(f"{c['name']},{c['kind']},{c['motion']},{c['reference']!r},"
                     + ",".join(repr(float(v)) for v in c["truth"] + c["campbell"]) + "\n")
    fp_trials = open(os.path.join(OUT, "astrometry_trials.csv"), "w", newline="\n")
    fp_trials.write("case,period,e,tp,exact_chi0,exact_fall,numpy_fall\n")
    fp_fit = open(os.path.join(OUT, "astrometry_fit.csv"), "w", newline="\n")
    fp_fit.write("case,orbit,index,exact,sd,numpy,htof\n")
    for c in cases:
        whitened = rows(c, True)
        plain = rows(c, False)
        y_mp = [r[3] for r in whitened]
        y_np = np.array([r[3] for r in plain])
        d0 = mp_design(c, whitened, None)
        x0, chi0, sd0 = mp_lstsq(d0, y_mp)
        d0n = np_design(c, plain, None)
        x0n, chi0n = np_chi(d0n, y_np)
        # htof: the background alone, two-dimensional only.
        theirs = [None] * len(x0)
        if c["kind"] == "positions":
            icov = []
            for ep in c["epochs"]:
                sa, sd, rho = ep["ra_err"], ep["dec_err"], ep["corr"]
                icov.append(np.linalg.inv([[sa * sa, rho * sa * sd], [rho * sa * sd, sd * sd]]))
            t = np.array([ep["t"] for ep in c["epochs"]])
            kw = {}
            if c["parallax"]:
                kw["parallactic_pertubations"] = {"ra_plx": np.array([ep["pa"] for ep in c["epochs"]]),
                                                  "dec_plx": np.array([ep["pd"] for ep in c["epochs"]])}
            fitter = AstrometricFitter(inverse_covariance_matrices=np.array(icov), epoch_times=t,
                                       use_parallax=c["parallax"], fit_degree=1,
                                       central_epoch_ra=c["reference"],
                                       central_epoch_dec=c["reference"], **kw)
            sol = fitter.fit_line(np.array([ep["ra"] for ep in c["epochs"]]),
                                  np.array([ep["dec"] for ep in c["epochs"]]))
            # htof: [plx,] ra0, dec0, mu_ra, mu_dec; ours: ra0, dec0, mu_ra, mu_dec[, plx].
            if c["parallax"]:
                sol = list(sol[1:]) + [sol[0]]
            theirs = [float(v) for v in sol]
        for j in range(len(x0)):
            h = "" if theirs[j] is None else repr(theirs[j])
            fp_fit.write(f"{c['name']},0,{j},{mp.nstr(x0[j], 25)},{mp.nstr(sd0[j], 6)},"
                         f"{float(x0n[j])!r},{h}\n")
        # The fit at the truth.
        d1 = mp_design(c, whitened, c["truth"])
        x1, _, sd1 = mp_lstsq(d1, y_mp)
        x1n, _ = np_chi(np_design(c, plain, c["truth"]), y_np)
        for j in range(len(x1)):
            fp_fit.write(f"{c['name']},1,{j},{mp.nstr(x1[j], 25)},{mp.nstr(sd1[j], 6)},"
                         f"{float(x1n[j])!r},\n")
        # Trials.
        p, e, tp = c["truth"]
        half = 75
        ps = np.concatenate([np.exp(rng.uniform(np.log(20), np.log(3000), half)),
                             p * np.exp(rng.normal(0, 0.003, half))])
        es = np.concatenate([rng.uniform(0, 0.9, half), np.clip(e + rng.normal(0, 0.03, half), 0, 0.95)])
        tps = np.concatenate([T0 + rng.uniform(0, 3000, half), tp + rng.normal(0, 3, half)])
        es[0] = 0.0
        for k in range(len(ps)):
            trial = (float(ps[k]), float(es[k]), float(tps[k]))
            _, chi1, _ = mp_lstsq(mp_design(c, whitened, trial), y_mp)
            _, chi1n = np_chi(np_design(c, plain, trial), y_np)
            fp_trials.write(f"{c['name']},{trial[0]!r},{trial[1]!r},{trial[2]!r},"
                            f"{mp.nstr(chi0, 25)},{mp.nstr(chi0 - chi1, 25)},{chi0n - chi1n!r}\n")
        print(c["name"], "done", flush=True)
    fp_trials.close()
    fp_fit.close()
    with open(os.path.join(OUT, "astrometry_orvara.csv"), "w", newline="\n") as fp:
        fp.write("orbit,period,e,tp,a,inclination,omega,node,t,exact_ra,exact_dec,orvara_ra,orvara_dec,"
                 "exact_ra_rounded_tp,exact_dec_rounded_tp\n")
        for line in orvara_offsets(rng):
            fp.write(line + "\n")
    print("orvara done")


if __name__ == "__main__":
    main()

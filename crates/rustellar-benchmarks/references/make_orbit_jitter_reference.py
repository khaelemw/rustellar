"""Reference values for rustellar-orbit's astrometric jitter.

Four synthetic cases (seeded; offsets in mas, times in days), each with
noise beyond (or, in "zero", within) the stated errors:

- scan: 300 along-scan measurements, errors from 0.05 to 0.3, a proper
  motion, parallax and an orbit (P 410 d, e 0.35, a 0.6), jitter 0.12;
- positions: 80 two-dimensional positions with correlated errors (0.1,
  0.15), parallax and an orbit (P 260 d, e 0.2, a 0.4), jitter 0.08;
- zero: 120 along-scan measurements whose noise (0.12) is below the stated
  errors (0.2): the maximum likelihood jitter is 0;
- few: 24 along-scan measurements with an acceleration, parallax and an
  orbit (11 linear parameters), errors 0.1, jitter 0.2: where maximum
  likelihood and restricted maximum likelihood differ most.

For each, the fit of the background alone and the fit at the true (P, e,
t_p), with the jitter by maximum likelihood ("ml") and by restricted
maximum likelihood ("reml"):

- exact: mpmath at 50 digits. The log-likelihood (Gaussian, the linear
  parameters at their weighted least squares by normal equations;
  restricted: less ln det(X^T C^-1 X) / 2, plus n ln(2 pi) / 2) as a
  function of v = s^2; its maximum where mp.diff's derivative is zero
  (findroot), or v = 0 where that derivative at 0 is not positive. The
  Fisher information from the epochs' covariance blocks: tr(C^-2) / 2, and
  restricted tr(P^2) / 2 = (tr(C^-2) - 2 tr(A^-1 X^T C^-3 X) +
  tr((A^-1 X^T C^-2 X)^2)) / 2 with A = X^T C^-1 X. Independent of the
  crate's formulas (QR, the slope by the envelope theorem, Gram matrices).
- scipy: minimize (BFGS, analytic gradient) over the linear parameters and
  ln s together, the way a general model fitter does (maximum likelihood
  only); and minimize_scalar (bounded, xatol 1e-12) over ln s with
  numpy.linalg.lstsq inside (both estimates). Both batched over the epochs
  (numpy's stacked Cholesky, solves and inverses), no loop in Python.

Writes crates/rustellar-orbit/tests/reference/astrometry_jitter_*.csv.

Run: python -I crates/rustellar-benchmarks/references/make_orbit_jitter_reference.py
"""

import os
import sys
import warnings

import mpmath as mp
import numpy as np
from scipy import optimize

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_orbit_astrometry_reference import mp_xy, np_xy, thiele_innes  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
OUT = os.path.join(ROOT, "crates", "rustellar-orbit", "tests", "reference")

mp.mp.dps = 50
T0 = 2458000.0

# name, kind, motion, n, truth (P, e, t_p offset, a, i, w, node), errors, noise
CASES = [
    ("scan", "along_scan", "linear", 300, (410.0, 0.35, 120.0, 0.6, 0.8, 1.0, 2.0), (0.05, 0.3), 0.12),
    ("positions", "positions", "linear", 80, (260.0, 0.2, 40.0, 0.4, 1.2, 2.5, 0.4), (0.1, 0.15), 0.08),
    ("zero", "along_scan", "linear", 120, (700.0, 0.1, 300.0, 0.5, 0.3, 0.2, 1.0), (0.2, 0.2), -0.12),
    ("few", "along_scan", "accelerated", 24, (330.0, 0.5, 90.0, 0.9, 1.5, 4.0, 2.6), (0.1, 0.1), 0.2),
]


def make_case(rng, name, kind, motion, n, truth, errors, noise):
    p, e, tpo, a, inc, w, node = truth
    tp = T0 + tpo
    ti = [float(v) for v in thiele_innes(mp.mpf(a), mp.mpf(inc), mp.mpf(w), mp.mpf(node))]
    t = np.sort(T0 + rng.uniform(0, 1800, n))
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
            cov = np.array([[sa * sa + noise ** 2, rho * sa * sd], [rho * sa * sd, sd * sd + noise ** 2]])
            na, nd = rng.multivariate_normal([0, 0], cov)
            ep.update(ra=float(ra + na), dec=float(dec + nd), ra_err=sa, dec_err=sd, corr=rho)
        else:
            psi = float(rng.uniform(0, 2 * np.pi))
            err = float(rng.uniform(*errors))
            # noise < 0: the scatter is |noise| in all, below the stated error.
            sigma = np.hypot(err, noise) if noise >= 0 else -noise
            wv = ra * np.sin(psi) + dec * np.cos(psi) + rng.normal(0, sigma)
            ep.update(w=float(wv), w_err=err, psi=psi)
        epochs.append(ep)
    return {"name": name, "kind": kind, "motion": motion, "reference": reference,
            "epochs": epochs, "truth": (p, e, tp)}


def columns(case, i, f):
    """The background's columns at epoch i as (ra, dec) coefficient pairs."""
    tau = f(case["epochs"][i]["t"]) - f(case["reference"])
    cols = [(f(1), f(0)), (f(0), f(1)), (tau, f(0)), (f(0), tau)]
    if case["motion"] == "accelerated":
        cols += [(tau * tau / 2, f(0)), (f(0), tau * tau / 2)]
    cols.append((f(case["epochs"][i]["pa"]), f(case["epochs"][i]["pd"])))
    return cols


def blocks(case, trial, exact):
    """Per epoch, the measurement-space design X_i (rows by n), the
    measurements y_i and the covariance C_i before jitter."""
    f = mp.mpf if exact else float
    out = []
    for i, ep in enumerate(case["epochs"]):
        cols = columns(case, i, f)
        if trial is not None:
            if exact:
                x, y = mp_xy(ep["t"], *trial)
            else:
                xs, ys = np_xy(np.array([ep["t"]]), *trial)
                x, y = float(xs[0]), float(ys[0])
            # [A, B, F, G]: ra = B X + G Y, dec = A X + F Y.
            cols += [(f(0), x), (x, f(0)), (f(0), y), (y, f(0))]
        if case["kind"] == "positions":
            sa, sd, rho = f(ep["ra_err"]), f(ep["dec_err"]), f(ep["corr"])
            xi = [[c[0] for c in cols], [c[1] for c in cols]]
            yi = [f(ep["ra"]), f(ep["dec"])]
            ci = [[sa * sa, rho * sa * sd], [rho * sa * sd, sd * sd]]
        else:
            psi = f(ep["psi"])
            s, c = (mp.sin(psi), mp.cos(psi)) if exact else (np.sin(psi), np.cos(psi))
            xi = [[s * a + c * b for a, b in cols]]
            yi = [f(ep["w"])]
            ci = [[f(ep["w_err"]) ** 2]]
        out.append((xi, yi, ci))
    return out


def mp_inv2(c):
    if len(c) == 1:
        return [[1 / c[0][0]]]
    det = c[0][0] * c[1][1] - c[0][1] * c[1][0]
    return [[c[1][1] / det, -c[0][1] / det], [-c[1][0] / det, c[0][0] / det]]


def mp_det(c):
    return c[0][0] if len(c) == 1 else c[0][0] * c[1][1] - c[0][1] * c[1][0]


def mp_mul(a, b):
    return [[mp.fsum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
            for i in range(len(a))]


def mp_t(a):
    return [list(r) for r in zip(*a)]


def jittered(c, v):
    return [[c[i][j] + (v if i == j else 0) for j in range(len(c))] for i in range(len(c))]


def mp_loglike(bl, v, restricted):
    n = len(bl[0][0][0])
    a = mp.matrix(n, n)
    b = mp.matrix(n, 1)
    logdet = mp.mpf(0)
    m = 0
    pre = []
    for xi, yi, ci in bl:
        cv = jittered(ci, v)
        w = mp_inv2(cv)
        logdet += mp.log(mp_det(cv))
        xtw = mp_mul(mp_t(xi), w)
        for j in range(n):
            b[j] += mp.fsum(xtw[j][k] * yi[k] for k in range(len(yi)))
            for k in range(n):
                a[j, k] += mp.fsum(xtw[j][l] * xi[l][k] for l in range(len(yi)))
        m += len(yi)
        pre.append((xi, yi, w))
    beta = mp.lu_solve(a, b)
    chi = mp.mpf(0)
    for xi, yi, w in pre:
        r = [yi[k] - mp.fsum(xi[k][j] * beta[j] for j in range(n)) for k in range(len(yi))]
        chi += mp.fsum(r[k] * w[k][l] * r[l] for k in range(len(r)) for l in range(len(r)))
    ll = -chi / 2 - logdet / 2 - m * mp.log(2 * mp.pi) / 2
    if restricted:
        ll += -mp.log(mp.det(a)) / 2 + n * mp.log(2 * mp.pi) / 2
    return ll


def mp_information(bl, v, restricted):
    n = len(bl[0][0][0])
    a = mp.zeros(n, n)
    x2 = mp.zeros(n, n)
    x3 = mp.zeros(n, n)
    tr2 = mp.mpf(0)
    for xi, _, ci in bl:
        w = mp_inv2(jittered(ci, v))
        w2 = mp_mul(w, w)
        w3 = mp_mul(w2, w)
        tr2 += mp.fsum(w2[k][k] for k in range(len(w)))
        for mat, wk in ((a, w), (x2, w2), (x3, w3)):
            prod = mp_mul(mp_mul(mp_t(xi), wk), xi)
            for j in range(n):
                for k in range(n):
                    mat[j, k] += prod[j][k]
    if not restricted:
        return tr2 / 2
    ai = a ** -1
    t3 = sum((ai * x3)[j, j] for j in range(n))
    q = ai * x2
    t4 = sum((q * q)[j, j] for j in range(n))
    return (tr2 - 2 * t3 + t4) / 2


def mp_estimate(bl, restricted, start):
    """v maximising the (restricted) log-likelihood, from near `start`."""
    f = lambda v: mp_loglike(bl, v, restricted)  # noqa: E731
    slope = lambda v: mp.diff(f, v)  # noqa: E731
    if slope(mp.mpf(0)) <= 0:
        return mp.mpf(0)
    v = mp.findroot(slope, (mp.mpf(start) * 0.999, mp.mpf(start) * 1.001), solver="secant", tol=mp.mpf(10) ** -40)
    # The bracket of a scan, to show it is the maximum.
    for k in range(-30, 31):
        u = v * mp.mpf(10) ** (mp.mpf(k) / 10)
        assert f(u) <= f(v) + mp.mpf(10) ** -30, (k, u, v)
    return v


def np_arrays(bl):
    """The blocks as arrays: designs (m, b, n), measurements (m, b) and
    covariances (m, b, b), b = 1 or 2 rows per epoch."""
    x = np.array([np.array(xi, dtype=float) for xi, _, _ in bl])
    y = np.array([np.array(yi, dtype=float) for _, yi, _ in bl])
    c = np.array([np.array(ci, dtype=float) for _, _, ci in bl])
    return x, y, c


def np_blocks(bl):
    """Whitened design rows and measurements in doubles, and the epochs'
    log-determinants, at v (a function); batched over the epochs."""
    x, y, c = np_arrays(bl)
    eye = np.eye(c.shape[1])

    def at(v):
        low = np.linalg.cholesky(c + v * eye)
        wx = np.linalg.solve(low, x)
        wy = np.linalg.solve(low, y[..., None])[..., 0]
        logdet = 2 * np.sum(np.log(np.diagonal(low, axis1=1, axis2=2)))
        return wx.reshape(-1, x.shape[2]), wy.reshape(-1), logdet
    return at


def scipy_profile(bl, restricted, scale):
    at = np_blocks(bl)
    m = sum(len(b[1]) for b in bl)

    def neg(log_s):
        d, y, logdet = at(np.exp(2 * log_s))
        x, *_ = np.linalg.lstsq(d, y, rcond=None)
        r = y - d @ x
        ll = -0.5 * (r @ r) - 0.5 * logdet - 0.5 * m * np.log(2 * np.pi)
        if restricted:
            ll -= 0.5 * np.linalg.slogdet(d.T @ d)[1] - 0.5 * d.shape[1] * np.log(2 * np.pi)
        return -ll

    res = optimize.minimize_scalar(neg, bounds=(np.log(1e-6 * scale), np.log(100 * scale)),
                                   method="bounded", options={"xatol": 1e-12})
    return float(np.exp(res.x)), -float(res.fun)


def scipy_joint(bl, scale):
    """BFGS over (beta, ln s): the Gaussian negative log-likelihood and its
    gradient, batched over the epochs, the way a general fitter would."""
    x, y, c = np_arrays(bl)
    m, n = y.size, x.shape[2]
    eye = np.eye(c.shape[1])
    d0, y0, _ = np_blocks(bl)(0.0)
    beta0, *_ = np.linalg.lstsq(d0, y0, rcond=None)

    def neg(theta):
        beta, log_s = theta[:n], theta[n]
        v = np.exp(2 * log_s)
        cv = c + v * eye
        w = np.linalg.inv(cv)
        r = y - x @ beta
        wr = (w @ r[..., None])[..., 0]
        val = 0.5 * m * np.log(2 * np.pi) + 0.5 * np.sum(r * wr) + 0.5 * np.sum(np.linalg.slogdet(cv)[1])
        gb = -np.einsum("kbn,kb->n", x, wr)
        gs = (np.sum(np.trace(w, axis1=1, axis2=2)) - np.sum(wr * wr)) * v
        return val, np.concatenate([gb, [gs]])

    res = optimize.minimize(neg, np.concatenate([beta0, [np.log(scale)]]), jac=True, method="BFGS",
                            options={"gtol": 1e-12, "maxiter": 10000})
    return float(np.exp(res.x[n])), -float(res.fun)


def load_cases():
    rng = np.random.default_rng(46)
    return [make_case(rng, *c) for c in CASES]


def scale_of(case):
    if case["kind"] == "positions":
        return float(np.median([ep["ra_err"] for ep in case["epochs"]]))
    return float(np.median([ep["w_err"] for ep in case["epochs"]]))


def main():
    os.makedirs(OUT, exist_ok=True)
    cases = load_cases()
    with open(os.path.join(OUT, "astrometry_jitter_epochs.csv"), "w", newline="\n") as fp:
        fp.write("case,t,ra,dec,ra_error,dec_error,correlation,abscissa,error,scan_angle,"
                 "parallax_ra,parallax_dec\n")
        for c in cases:
            for ep in c["epochs"]:
                g = lambda k: repr(ep[k]) if k in ep else ""  # noqa: E731
                fp.write(f"{c['name']},{g('t')},{g('ra')},{g('dec')},{g('ra_err')},{g('dec_err')},"
                         f"{g('corr')},{g('w')},{g('w_err')},{g('psi')},{g('pa')},{g('pd')}\n")
    with open(os.path.join(OUT, "astrometry_jitter_cases.csv"), "w", newline="\n") as fp:
        fp.write("case,kind,motion,reference,period,e,tp\n")
        for c in cases:
            fp.write(f"{c['name']},{c['kind']},{c['motion']},{c['reference']!r},"
                     + ",".join(repr(float(v)) for v in c["truth"]) + "\n")
    with open(os.path.join(OUT, "astrometry_jitter.csv"), "w", newline="\n") as fp:
        fp.write("case,orbit,estimate,exact_s,exact_log_likelihood,exact_s_error,"
                 "scipy_joint_s,scipy_joint_log_likelihood,scipy_profile_s,scipy_profile_log_likelihood\n")
        for c in cases:
            scale = scale_of(c)
            for orbit, trial in ((0, None), (1, c["truth"])):
                exact = blocks(c, trial, True)
                plain = blocks(c, trial, False)
                for estimate in ("ml", "reml"):
                    restricted = estimate == "reml"
                    ps, pl = scipy_profile(plain, restricted, scale)
                    js, jl = scipy_joint(plain, scale) if not restricted else (None, None)
                    v = mp_estimate(exact, restricted, ps * ps)
                    # The Gaussian log-likelihood at the estimate, either way.
                    ll = mp_loglike(exact, v, False)
                    se = 1 / (2 * mp.sqrt(v * mp_information(exact, v, restricted))) if v > 0 else None
                    pl_ml = pl if not restricted else None
                    fp.write(f"{c['name']},{orbit},{estimate},{mp.nstr(mp.sqrt(v), 25)},"
                             f"{mp.nstr(ll, 25)},{'' if se is None else mp.nstr(se, 25)},"
                             f"{'' if js is None else repr(js)},{'' if jl is None else repr(jl)},"
                             f"{ps!r},{'' if pl_ml is None else repr(pl_ml)}\n")
                    print(c["name"], orbit, estimate, mp.nstr(mp.sqrt(v), 15), flush=True)


if __name__ == "__main__":
    main()

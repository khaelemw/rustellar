"""Reference data for rustellar-orbit's radial-velocity model and fit.

1. Velocities: the exact radial velocity (mpmath, 40 digits) of orbits from
   e = 0 to 1 - 1e-9 at times all round the orbit, and exoplanet-core
   0.4.0's on the same float64 inputs (its Kepler solver, then the usual
   K (cos(f + w) + e cos w), with the time of periastron from the time of
   conjunction as radvel's timetrans_to_timeperi forms it).
   Writes rv_velocity.csv.

2. Fits: synthetic datasets (seeded), each fitted three ways from the
   same starting guesses, in the same parameters (P, K, e cos w, e sin w,
   t_c, an offset per dataset, a trend, a jitter per dataset):
   - exact: the best fit to 40 digits (mpmath Gauss-Newton with
     differences at 40 digits; jitter by turns with its likelihood root),
     with its covariance (J^T J)^-1 and the jitters' Fisher errors;
   - scipy: least_squares (method "lm", tolerances 1e-12, its own
     differenced Jacobian) on exoplanet-core's model, then, with jitter,
     minimize (L-BFGS-B) of the negative log-likelihood from there.
   Writes rv_points.csv, rv_guess.csv, rv_cases.csv and rv_fit.csv.

Run: python crates/rustellar-benchmarks/references/make_orbit_rv_reference.py
"""

import math
import os

import exoplanet_core
import mpmath as mp
import numpy as np
from scipy.optimize import least_squares, minimize

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
OUT = os.path.join(ROOT, "crates", "rustellar-orbit", "tests", "reference")

mp.mp.dps = 40

# (name, orbits [(P, K, e, w, t_c)], datasets [(n, offset, error, jitter)],
#  baseline, trend (slope, reference) or None, jitter fitted)
CASES = [
    ("single", [(4.23, 35.0, 0.15, 1.0, 2.1)], [(40, 0.0, 2.0, 0.0)], 120.0, None, False),
    ("eccentric", [(17.5, 60.0, 0.7, -2.0, 5.0)],
     [(20, -15.0, 3.0, 0.0), (15, 40.0, 1.5, 0.0)], 300.0, None, False),
    ("near_circular", [(2.9, 12.0, 0.02, 0.5, 0.7)], [(25, 3.0, 1.0, 0.0)], 60.0, None, False),
    ("high_e", [(12.0, 25.0, 0.85, 2.4, 3.0)], [(80, 0.0, 1.5, 0.0)], 200.0, None, False),
    ("two_planets_trend", [(3.1, 18.0, 0.05, 0.3, 1.0), (41.0, 30.0, 0.35, -1.0, 12.0)],
     [(30, -5.0, 2.0, 0.0), (25, 10.0, 1.2, 0.0), (20, 0.0, 3.0, 0.0)], 400.0, (0.01, 200.0),
     False),
    ("jitter", [(8.7, 22.0, 0.25, 2.8, 3.0)], [(25, 1.0, 1.0, 4.0), (20, -8.0, 2.0, 1.5)],
     200.0, None, True),
    ("sparse_jitter", [(5.5, 40.0, 0.4, -0.7, 1.0)], [(14, 0.0, 2.0, 3.0)], 150.0, None, True),
]


# ---------------------------------------------------------------- models


def mp_kepler(m, e):
    """E with E - e sin E = m, m in [-pi, pi], to the working precision:
    bisection in float64 to a start, then Newton's steps at 40 digits."""
    if e == 0 or m == 0:
        return mp.mpf(m)
    sign = 1 if m > 0 else -1
    ma, ef = abs(m), float(e)
    lo, hi = 0.0, math.pi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mid - ef * math.sin(mid) < float(ma):
            lo = mid
        else:
            hi = mid
    x = mp.mpf(0.5 * (lo + hi))
    for _ in range(20):
        step = (x - e * mp.sin(x) - ma) / (1 - e * mp.cos(x))
        x -= step
        if abs(step) < mp.mpf(10) ** (-mp.mp.dps + 2) * x:
            break
    return sign * x


def mp_mean_at_conjunction(e, w):
    f = mp.pi / 2 - w
    big_e = 2 * mp.atan2(mp.sqrt(1 - e) * mp.sin(f / 2), mp.sqrt(1 + e) * mp.cos(f / 2))
    m = big_e - e * mp.sin(big_e)
    return m - 2 * mp.pi * mp.floor((m + mp.pi) / (2 * mp.pi))


def mp_velocity(t, p, k, h, kk, tc):
    e = mp.sqrt(h * h + kk * kk)
    w = mp.atan2(kk, h) if e > 0 else mp.mpf(0)
    mc = mp_mean_at_conjunction(e, w)
    m = 2 * mp.pi * (t - tc) / p + mc
    m = m - 2 * mp.pi * mp.floor((m + mp.pi) / (2 * mp.pi))
    big_e = mp_kepler(m, e)
    f = 2 * mp.atan2(mp.sqrt(1 + e) * mp.sin(big_e / 2), mp.sqrt(1 - e) * mp.cos(big_e / 2))
    return k * (mp.cos(f + w) + e * mp.cos(w))


def ec_velocity(t, p, k, e, w, tc):
    """exoplanet-core's velocity, with radvel's conversion to periastron."""
    f = np.pi / 2 - w
    big_e = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(f / 2))
    tp = tc - p / (2 * np.pi) * (big_e - e * np.sin(big_e))
    m = np.mod(2 * np.pi * (np.asarray(t) - tp) / p, 2 * np.pi)
    sin_f, cos_f = exoplanet_core.kepler(m, np.full_like(m, e))
    return k * (cos_f * np.cos(w) - sin_f * np.sin(w) + e * np.cos(w))


# ------------------------------------------------------------ velocities


def velocities():
    rows = []
    rng = np.random.default_rng(31)
    es = [0.0, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999, 1 - 1e-6, 1 - 1e-9]
    for e in es:
        for w in [0.0, 0.7, -2.2, 3.0]:
            p, k, tc = 7.0, 30.0, 1.25
            for t in list(np.linspace(-20.0, 20.0, 41)) + list(rng.uniform(-1e4, 1e4, 10)):
                rows.append((p, k, e, w, tc, float(t)))
            # Near apoastron, where cos(f + w) + e cos w cancels: M = pi.
            mc = float(mp_mean_at_conjunction(mp.mpf(e), mp.mpf(w)))
            tp = tc - p / (2 * np.pi) * mc
            for d in [0.0, 1e-6, -1e-3, 1e-2]:
                rows.append((p, k, e, w, tc, float(tp + p / 2 + d)))
    with open(os.path.join(OUT, "rv_velocity.csv"), "w", newline="\n") as fp:
        fp.write("period,k,e,omega,tc,t,velocity,exoplanet_core\n")
        for p, k, e, w, tc, t in rows:
            em, wm = mp.mpf(e), mp.mpf(w)
            exact = mp_velocity(mp.mpf(t), mp.mpf(p), mp.mpf(k), em * mp.cos(wm),
                                em * mp.sin(wm), mp.mpf(tc))
            ec = float(ec_velocity(np.array([t]), p, k, e, w, tc)[0])
            fp.write(f"{p!r},{k!r},{e!r},{w!r},{tc!r},{t!r},{mp.nstr(exact, 25)},{ec!r}\n")
    print("velocities", len(rows))


# ------------------------------------------------------------------ fits


class Case:
    def __init__(self, spec, rng):
        name, orbits, datasets, baseline, trend, jitter = spec
        self.name, self.orbits, self.trend, self.jitter = name, orbits, trend, jitter
        self.points = []  # (dataset, t, v, err)
        for j, (n, offset, err, s) in enumerate(datasets):
            ts = np.sort(rng.uniform(0, baseline, n))
            for t in ts:
                v = offset + sum(ec_velocity(np.array([t]), *o)[0] for o in orbits)
                if trend:
                    v += trend[0] * (t - trend[1])
                v += rng.normal(0, math.hypot(err, s))
                self.points.append((j, float(t), float(v), err))
        self.datasets = len(datasets)
        self.offsets = [d[1] for d in datasets]
        self.jitters = [d[3] for d in datasets]
        self.guess = [(p * (1 + 2e-4), k * 0.8, e * 0.8, w + 0.2, tc + 0.02 * p)
                      for p, k, e, w, tc in orbits]

    def names(self):
        out = []
        for i in range(len(self.orbits)):
            out += [f"P{i}", f"K{i}", f"h{i}", f"k{i}", f"tc{i}"]
        out += [f"offset{j}" for j in range(self.datasets)]
        if self.trend:
            out.append("trend")
        return out

    def start(self):
        x = []
        for p, k, e, w, tc in self.guess:
            x += [p, k, e * math.cos(w), e * math.sin(w), tc]
        # Offsets: each dataset's weighted mean less the guessed orbits.
        for j in range(self.datasets):
            num = den = 0.0
            for d, t, v, err in self.points:
                if d == j:
                    model = sum(ec_velocity(np.array([t]), *o)[0] for o in self.guess)
                    num += (v - model) / err**2
                    den += 1 / err**2
            x.append(num / den)
        if self.trend:
            x.append(0.0)
        return x

    def model_float(self, x):
        n = len(self.orbits)
        t = np.array([p[1] for p in self.points])
        out = np.zeros_like(t)
        for i in range(n):
            p, k, h, kk, tc = x[5 * i:5 * i + 5]
            e = math.hypot(h, kk)
            if e >= 1 or p <= 0:
                return None
            out += ec_velocity(t, p, k, e, math.atan2(kk, h), tc)
        d = np.array([p[0] for p in self.points])
        out += np.array(x[5 * n:5 * n + self.datasets])[d]
        if self.trend:
            out += x[-1] * (t - self.trend[1])
        return out

    def truth(self, offsets):
        x = []
        for p, k, e, w, tc in self.orbits:
            x += [p, k, e * math.cos(w), e * math.sin(w), tc]
        x += offsets
        if self.trend:
            x.append(self.trend[0])
        return x

    def model_mp(self, x):
        n = len(self.orbits)
        for i in range(n):
            if x[5 * i] <= 0 or x[5 * i + 2] ** 2 + x[5 * i + 3] ** 2 >= 1:
                return None
        out = []
        for d, t, _, _ in self.points:
            tm = mp.mpf(t)
            v = x[5 * n + d]
            for i in range(n):
                v += mp_velocity(tm, *x[5 * i:5 * i + 5])
            if self.trend:
                v += x[-1] * (tm - mp.mpf(self.trend[1]))
            out.append(v)
        return out


def ml_jitter_mp(res, err):
    def slope(v):
        return mp.fsum(r * r / (e * e + v) ** 2 - 1 / (e * e + v) for r, e in zip(res, err))

    if slope(mp.mpf(0)) <= 0:
        return mp.mpf(0)
    lo, hi = mp.mpf(0), max(r * r for r in res)
    for _ in range(400):
        mid = (lo + hi) / 2
        if slope(mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < mp.mpf(10) ** (-mp.mp.dps + 3) * hi:
            break
    return mp.sqrt((lo + hi) / 2)


def exact_fit(case, x0, s0):
    """The best fit to the working precision, from x0 (and jitters s0):
    Levenberg-Marquardt at 40 digits, its Jacobian by central differences
    at 40 digits; with jitter, by turns with each jitter's likelihood
    root."""
    x = [mp.mpf(v) for v in x0]
    jitter = [mp.mpf(v) for v in s0]
    v_obs = [mp.mpf(p[2]) for p in case.points]
    errs = [mp.mpf(p[3]) for p in case.points]
    data = [p[0] for p in case.points]
    n = len(x)

    def resid(z, weight):
        model = case.model_mp(z)
        if model is None:
            return None
        return [(o - m) * w for o, m, w in zip(v_obs, model, weight)]

    for _round in range(80):
        weight = [1 / mp.sqrt(e * e + jitter[d] ** 2) for e, d in zip(errs, data)]
        lam = mp.mpf(10) ** -6
        for _ in range(200):
            r = resid(x, weight)
            chi = mp.fsum(v * v for v in r)
            jac = []
            for j in range(n):
                h = mp.mpf(10) ** -14 * max(abs(x[j]), mp.mpf(1))
                up = list(x)
                up[j] += h
                down = list(x)
                down[j] -= h
                ru, rd = resid(up, weight), resid(down, weight)
                jac.append([(a - b) / (2 * h) for a, b in zip(ru, rd)])
            jtj = mp.matrix(n, n)
            jtr = mp.matrix(n, 1)
            for a in range(n):
                jtr[a] = -mp.fsum(jac[a][i] * r[i] for i in range(len(r)))
                for b in range(a, n):
                    jtj[a, b] = jtj[b, a] = mp.fsum(jac[a][i] * jac[b][i] for i in range(len(r)))
            while True:
                damped = jtj.copy()
                for a in range(n):
                    damped[a, a] *= 1 + lam
                step = mp.lu_solve(damped, jtr)
                trial = [x[a] + step[a] for a in range(n)]
                rt = resid(trial, weight)
                if rt is not None and mp.fsum(v * v for v in rt) <= chi:
                    x = trial
                    lam = max(lam / 10, mp.mpf(10) ** -30)
                    break
                lam *= 10
                if lam > 10**20:
                    break
            size = max(abs(step[a]) * mp.sqrt(jtj[a, a]) for a in range(n))
            if size < mp.mpf(10) ** -26 or lam > 10**20:
                break
        if not case.jitter:
            break
        model = case.model_mp(x)
        new = []
        for d in range(case.datasets):
            res = [o - m for o, m, dd in zip(v_obs, model, data) if dd == d]
            err = [e for e, dd in zip(errs, data) if dd == d]
            new.append(ml_jitter_mp(res, err))
        change = max(abs(a - b) for a, b in zip(new, jitter))
        jitter = new
        if change < mp.mpf(10) ** -26:
            break
    # The covariance at the best fit, with its final weights.
    weight = [1 / mp.sqrt(e * e + jitter[d] ** 2) for e, d in zip(errs, data)]
    jac = []
    for j in range(n):
        h = mp.mpf(10) ** -14 * max(abs(x[j]), mp.mpf(1))
        up = list(x)
        up[j] += h
        down = list(x)
        down[j] -= h
        ru, rd = resid(up, weight), resid(down, weight)
        jac.append([(a - b) / (2 * h) for a, b in zip(ru, rd)])
    jtj = mp.matrix(n, n)
    for a in range(n):
        for b in range(a, n):
            jtj[a, b] = jtj[b, a] = mp.fsum(jac[a][i] * jac[b][i] for i in range(len(v_obs)))
    cov = mp.inverse(jtj)
    model = case.model_mp(x)
    loglike = mp.mpf(0)
    info = [mp.mpf(0)] * case.datasets
    for o, m, e, d in zip(v_obs, model, errs, data):
        var = e * e + jitter[d] ** 2
        loglike -= (o - m) ** 2 / var / 2 + mp.log(2 * mp.pi * var) / 2
        info[d] += 2 * jitter[d] ** 2 / var**2
    jitter_err = [1 / mp.sqrt(i) if i > 0 else mp.mpf(0) for i in info]
    return x, [mp.sqrt(cov[a, a]) for a in range(n)], jitter, jitter_err, loglike


def scipy_fit(case, x0):
    v = np.array([p[2] for p in case.points])
    err = np.array([p[3] for p in case.points])
    data = np.array([p[0] for p in case.points])

    def resid(x, s):
        model = case.model_float(x)
        w = 1 / np.sqrt(err**2 + np.asarray(s)[data] ** 2)
        if model is None:
            return np.full(len(v), 1e10)
        return (v - model) * w

    s0 = np.zeros(case.datasets)
    fit = least_squares(resid, x0, args=(s0,), method="lm", xtol=1e-12, ftol=1e-12, gtol=1e-12)
    x = fit.x
    s = s0
    if case.jitter:
        n = len(x)

        def nll(z):
            r = resid(z[:n], z[n:])
            var = err**2 + z[n:][data] ** 2
            return 0.5 * np.sum(r**2 + np.log(2 * np.pi * var))

        z0 = np.concatenate([x, np.ones(case.datasets)])
        bounds = [(None, None)] * n + [(0, None)] * case.datasets
        res = minimize(nll, z0, method="L-BFGS-B", bounds=bounds,
                       options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 20000})
        x, s = res.x[:n], res.x[n:]
    r = resid(x, s)
    var = err**2 + np.asarray(s)[data] ** 2
    loglike = -0.5 * np.sum(r**2 + np.log(2 * np.pi * var))
    return list(x), list(s), loglike


def fits():
    rng = np.random.default_rng(29)
    cases = [Case(spec, rng) for spec in CASES]
    with open(os.path.join(OUT, "rv_points.csv"), "w", newline="\n") as fp:
        fp.write("case,dataset,t,v,error\n")
        for c in cases:
            for d, t, v, err in c.points:
                fp.write(f"{c.name},{d},{t!r},{v!r},{err!r}\n")
    with open(os.path.join(OUT, "rv_guess.csv"), "w", newline="\n") as fp:
        fp.write("case,orbit,period,k,e,omega,tc\n")
        for c in cases:
            for i, g in enumerate(c.guess):
                fp.write(f"{c.name},{i}," + ",".join(repr(float(v)) for v in g) + "\n")
    with open(os.path.join(OUT, "rv_cases.csv"), "w", newline="\n") as fp:
        fp.write("case,orbits,datasets,jitter,trend_reference\n")
        for c in cases:
            ref = repr(c.trend[1]) if c.trend else ""
            fp.write(f"{c.name},{len(c.orbits)},{c.datasets},{int(c.jitter)},{ref}\n")
    with open(os.path.join(OUT, "rv_fit.csv"), "w", newline="\n") as fp:
        fp.write("case,parameter,exact,exact_error,scipy\n")
        for c in cases:
            x0 = c.start()
            xs, ss, ll_s = scipy_fit(c, x0)
            # From scipy's answer and from the truth: the better of the
            # two minima they reach (they may differ where e is high).
            s0 = c.jitters if c.jitter else [0.0] * c.datasets
            fits = [exact_fit(c, c.truth(c.offsets), s0),
                    exact_fit(c, xs, ss if c.jitter else s0)]
            x, err, jitter, jitter_err, ll = max(fits, key=lambda f: f[4])
            for name, a, b, ref in zip(c.names(), x, err, xs):
                fp.write(f"{c.name},{name},{mp.nstr(a, 25)},{mp.nstr(b, 17)},{float(ref)!r}\n")
            if c.jitter:
                for j in range(c.datasets):
                    fp.write(f"{c.name},jitter{j},{mp.nstr(jitter[j], 25)},"
                             f"{mp.nstr(jitter_err[j], 17)},{float(ss[j])!r}\n")
            fp.write(f"{c.name},loglike,{mp.nstr(ll, 25)},0,{float(ll_s)!r}\n")
            print("fit", c.name, "loglike exact", mp.nstr(ll, 15), "scipy", ll_s)


def main():
    os.makedirs(OUT, exist_ok=True)
    velocities()
    fits()


if __name__ == "__main__":
    main()

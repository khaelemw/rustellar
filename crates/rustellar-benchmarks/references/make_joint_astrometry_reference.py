"""Reference values for rustellar-joint with astrometry: a star's joint
posterior from two-dimensional astrometry and radial velocities from two
instruments, by zeus 2.5.4 on the same log-probability written in numpy
(the astrometric orbit from its three-dimensional geometry, not from
Thiele-Innes constants; the velocities by exoplanet-core 0.4.0 with
radvel's conversion from the time of conjunction); and the log-likelihood
at 300 points, exactly (mpmath, 40 digits) and by numpy and
exoplanet-core.

The convention checked: north x = r (cos u cos W - sin u sin W cos i),
east y = r (cos u sin W + sin u cos W cos i), away from the observer
z = r sin u sin i, u = w + f with w the star's argument of periastron;
the star's velocity dz/dt is then K (cos u + e cos w). The script checks
that numerically before anything else.

The case (seeded; times in days, velocities in m/s, angles in mas):

- truth: conjunction t0 = 600, P = 300 d, e = 0.3, w = 2.0 rad,
  K = 1500 m/s, cos i = -0.4, node 1.0 rad; the star's semi-major axis on
  the sky alpha from K, P, e and i at a parallax of 10 mas (a dark
  companion);
- velocities: 25 points over 1,200 d at 5 m/s (offset 1 m/s) and 15 at
  8 m/s with 4 m/s of jitter (offset -5 m/s, jitter sampled);
- astrometry: 40 epochs over 1,200 d, errors 0.05 and 0.07 mas with a
  correlation of 0.2, an offset (1, -2) mas and a proper motion
  (0.002, -0.001) mas/d at the reference time 600 d, and a parallax of
  10 mas with synthetic parallax factors (sin and 0.4 cos of the year).
  The background is marginalised (flat priors), as rustellar-orbit's
  AstrometricLikelihood does.

Free: t0, P, sqrt(e) cos w, sqrt(e) sin w, K, both offsets, the second
jitter, alpha, cos i and the node; flat priors (K, jitter and alpha not
negative, cos i in [-1, 1], the node periodic).

zeus's ensemble slice sampler, 40 walkers from a small ball about the
truth, eight independent chains of 20,000 steps with the first 5,000
discarded, pooled.

Writes crates/rustellar-joint/tests/reference/: joint_astrometry_rv.csv
and joint_astrometry_positions.csv (the data),
joint_astrometry_posterior.csv (the 2.5, 16, 50, 84 and 97.5 percentiles
of each coordinate, the inclination in degrees, the orbital parallax and
the companion's mass for a star of one solar mass),
joint_astrometry_spread.csv (how far each chain's percentiles stray from
the pooled ones, in the pooled sigma) and joint_astrometry_loglike.csv
(300 points: each dataset's log-likelihood exactly, and by numpy and
exoplanet-core).

Run: python crates/rustellar-benchmarks/references/make_joint_astrometry_reference.py
(with the argument loglike, only the data and joint_astrometry_loglike.csv)
"""

import math
import os
import sys
import time
from multiprocessing import Pool

import mpmath as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_orbit_rv_reference import ec_velocity, mp_kepler, mp_velocity  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "rustellar-joint", "tests", "reference")
mp.mp.dps = 40
AU = 1.495_978_707e11
GM_SUN = 1.327_124_4e20
GM_EARTH = 3.986_004e14
DAY = 86_400.0
PARALLAX = 10.0
REFERENCE = 600.0

TRUTH = dict(t0=600.0, period=300.0, e=0.3, w=2.0, K=1500.0, off=(1.0, -5.0), jit=4.0,
             cos_i=-0.4, node=1.0)
NAMES = ["t0", "period", "sqrt_e_cos_w", "sqrt_e_sin_w", "K", "offset_0", "offset_1",
         "jitter_1", "alpha", "cos_i", "node"]
WALKERS, STEPS, DISCARD, RUNS = 40, 20_000, 5_000, 8
QUANTILES = [2.5, 16, 50, 84, 97.5]


def alpha_of(kamp, period, e, cos_i, parallax=PARALLAX):
    """The star's semi-major axis on the sky, mas, from K at a parallax."""
    a_sin_i = kamp * period * DAY * math.sqrt(1 - e * e) / (2 * math.pi)
    return parallax * a_sin_i / math.sqrt(1 - cos_i * cos_i) / AU


TRUTH["alpha"] = alpha_of(TRUTH["K"], TRUTH["period"], TRUTH["e"], TRUTH["cos_i"])


def np_kepler(m, e):
    big_e = m + 0.85 * e * np.sign(np.sin(m))
    for _ in range(40):
        f = big_e - e * np.sin(big_e) - m
        big_e = big_e - f / (1 - e * np.cos(big_e))
    return big_e


def mean_at_conjunction(e, w):
    fc = math.pi / 2 - w
    ec = 2 * math.atan2(math.sqrt(1 - e) * math.sin(fc / 2), math.sqrt(1 + e) * math.cos(fc / 2))
    return ec - e * math.sin(ec)


def np_sky(t, t0, period, e, w, alpha, cos_i, node):
    """(east, north, away) of the star, in alpha's units, from the 3-D
    geometry."""
    m = mean_at_conjunction(e, w) + 2 * np.pi * (t - t0) / period
    m = np.mod(m + np.pi, 2 * np.pi) - np.pi
    big_e = np_kepler(m, e)
    f = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(big_e / 2), np.sqrt(1 - e) * np.cos(big_e / 2))
    r = alpha * (1 - e * np.cos(big_e))
    u = w + f
    sin_i = math.sqrt(1 - cos_i * cos_i)
    north = r * (np.cos(u) * math.cos(node) - np.sin(u) * math.sin(node) * cos_i)
    east = r * (np.cos(u) * math.sin(node) + np.sin(u) * math.cos(node) * cos_i)
    away = r * np.sin(u) * sin_i
    return east, north, away


def check_convention():
    """dz/dt of the 3-D orbit, in m/s, against exoplanet-core's velocity."""
    tr = TRUTH
    t = np.linspace(0, 600, 37)
    h = 1e-3
    a_star = tr["alpha"] / PARALLAX * AU  # metres
    up = np_sky(t + h, tr["t0"], tr["period"], tr["e"], tr["w"], a_star, tr["cos_i"], tr["node"])
    down = np_sky(t - h, tr["t0"], tr["period"], tr["e"], tr["w"], a_star, tr["cos_i"],
                  tr["node"])
    v = (up[2] - down[2]) / (2 * h * DAY)
    rv = ec_velocity(t, tr["period"], tr["K"], tr["e"], tr["w"], tr["t0"])
    worst = np.max(np.abs(v - rv)) / tr["K"]
    assert worst < 1e-6, worst
    print("convention: dz/dt against the velocity, worst", worst, flush=True)


def data():
    rng = np.random.default_rng(39)
    tr = TRUTH
    rv = []
    for j, (n, err, jit) in enumerate([(25, 5.0, 0.0), (15, 8.0, tr["jit"])]):
        times = np.sort(rng.uniform(0, 1200, n))
        v = ec_velocity(times, tr["period"], tr["K"], tr["e"], tr["w"], tr["t0"]) + tr["off"][j]
        v = v + rng.normal(0, math.sqrt(err * err + jit * jit), n)
        rv.append((times, v, np.full(n, err)))
    t = np.sort(rng.uniform(0, 1200, 40))
    year = 2 * np.pi * (t - 80) / 365.25
    pa, pd = np.sin(year), 0.4 * np.cos(year)
    east, north, _ = np_sky(t, tr["t0"], tr["period"], tr["e"], tr["w"], tr["alpha"],
                            tr["cos_i"], tr["node"])
    tau = t - REFERENCE
    ra = 1.0 + 0.002 * tau + PARALLAX * pa + east
    dec = -2.0 - 0.001 * tau + PARALLAX * pd + north
    sa, sd, rho = 0.05, 0.07, 0.2
    cov = np.array([[sa * sa, rho * sa * sd], [rho * sa * sd, sd * sd]])
    noise = rng.multivariate_normal([0, 0], cov, len(t))
    ast = dict(t=t, ra=ra + noise[:, 0], dec=dec + noise[:, 1], sa=np.full(40, sa),
               sd=np.full(40, sd), rho=np.full(40, rho), pa=pa, pd=pd)
    return rv, ast


def to_x():
    tr = TRUTH
    r = math.sqrt(tr["e"])
    return [tr["t0"], tr["period"], r * math.cos(tr["w"]), r * math.sin(tr["w"]), tr["K"],
            tr["off"][0], tr["off"][1], tr["jit"], tr["alpha"], tr["cos_i"], tr["node"]]


class Posterior:
    def __init__(self):
        self.rv, self.ast = data()
        a = self.ast
        n = len(a["t"])
        # Per epoch, the inverse Cholesky factor of the covariance.
        self.whiten = np.zeros((n, 2, 2))
        log_w = 0.0
        for i in range(n):
            c = np.array([[a["sa"][i] ** 2, a["rho"][i] * a["sa"][i] * a["sd"][i]],
                          [a["rho"][i] * a["sa"][i] * a["sd"][i], a["sd"][i] ** 2]])
            w = np.linalg.inv(np.linalg.cholesky(c))
            self.whiten[i] = w
            log_w += math.log(abs(np.linalg.det(w)))
        tau = a["t"] - REFERENCE
        cols = [(np.ones(n), np.zeros(n)), (np.zeros(n), np.ones(n)), (tau, np.zeros(n)),
                (np.zeros(n), tau), (a["pa"], a["pd"])]
        self.design = np.column_stack([self.white(c[0], c[1]) for c in cols])
        self.y = self.white(a["ra"], a["dec"])
        _, logdet = np.linalg.slogdet(self.design.T @ self.design)
        m, p = self.design.shape
        self.const = -0.5 * (m - p) * math.log(2 * math.pi) + log_w - 0.5 * logdet

    def white(self, ra, dec):
        out = np.einsum("nij,nj->ni", self.whiten, np.column_stack([ra, dec]))
        return out.reshape(-1)

    def unpack(self, x):
        t0, period, sc, ss, kamp, o0, o1, jit, alpha, cos_i, node = x
        e = sc * sc + ss * ss
        w = math.atan2(ss, sc) if e > 0 else math.pi / 2
        ok = period > 0 and e < 1 and kamp >= 0 and jit >= 0 and alpha > 0 and -1 <= cos_i <= 1
        return ok, (t0, period, e, w, kamp, (o0, o1), jit, alpha, cos_i, node % (2 * math.pi))

    def parts(self, x):
        ok, (t0, period, e, w, kamp, off, jit, alpha, cos_i, node) = self.unpack(x)
        if not ok:
            return None
        rvs = []
        for j, (times, v, err) in enumerate(self.rv):
            s2 = jit * jit if j == 1 else 0.0
            var = err * err + s2
            model = ec_velocity(times, period, kamp, e, w, t0) + off[j]
            rvs.append(-0.5 * float(np.sum((v - model) ** 2 / var + np.log(2 * np.pi * var))))
        east, north, _ = np_sky(self.ast["t"], t0, period, e, w, alpha, cos_i, node)
        r = self.y - self.white(east, north)
        beta, *_ = np.linalg.lstsq(self.design, r, rcond=None)
        res = r - self.design @ beta
        ast = float(self.const - 0.5 * float(res @ res))
        return rvs, ast

    def __call__(self, x):
        p = self.parts(x)
        if p is None:
            return -np.inf
        return sum(p[0]) + p[1]


def exact_rv(post, x):
    _, (t0, period, _, _, kamp, off, jit, _, _, _) = post.unpack(x)
    sc, ss = mp.mpf(x[2]), mp.mpf(x[3])
    e_mp = sc * sc + ss * ss
    w_mp = mp.atan2(ss, sc)
    h, kk = e_mp * mp.cos(w_mp), e_mp * mp.sin(w_mp)
    out = []
    for j, (times, v, err) in enumerate(post.rv):
        s2 = mp.mpf(jit) ** 2 if j == 1 else mp.mpf(0)
        total = mp.mpf(0)
        for ti, vi, ei in zip(times, v, err):
            model = mp_velocity(mp.mpf(float(ti)), mp.mpf(period), mp.mpf(kamp), h, kk,
                                mp.mpf(t0)) + mp.mpf(off[j])
            var = mp.mpf(float(ei)) ** 2 + s2
            total += (mp.mpf(float(vi)) - model) ** 2 / var + mp.log(2 * mp.pi * var)
        out.append(-total / 2)
    return out


def exact_astrometry(post, x):
    """The marginal log-likelihood at 40 digits: the orbit from its 3-D
    geometry, each epoch's covariance whitened by its Cholesky factor, the
    background solved from the normal equations."""
    t0, period, sc, ss, _, _, _, _, alpha, cos_i, node = [mp.mpf(float(v)) for v in x]
    e = sc * sc + ss * ss
    w = mp.atan2(ss, sc)
    node = node - 2 * mp.pi * mp.floor(node / (2 * mp.pi))
    fc = mp.pi / 2 - w
    ec = 2 * mp.atan2(mp.sqrt(1 - e) * mp.sin(fc / 2), mp.sqrt(1 + e) * mp.cos(fc / 2))
    mc = ec - e * mp.sin(ec)
    sin_i = mp.sqrt(1 - cos_i * cos_i)
    a = post.ast
    rows, ys = [], []
    log_w = mp.mpf(0)
    for i, ti in enumerate(a["t"]):
        t = mp.mpf(float(ti))
        m = mc + 2 * mp.pi * (t - t0) / period
        m = m - 2 * mp.pi * mp.floor((m + mp.pi) / (2 * mp.pi))
        big_e = mp_kepler(m, e)
        f = 2 * mp.atan2(mp.sqrt(1 + e) * mp.sin(big_e / 2), mp.sqrt(1 - e) * mp.cos(big_e / 2))
        r = alpha * (1 - e * mp.cos(big_e))
        u = w + f
        north = r * (mp.cos(u) * mp.cos(node) - mp.sin(u) * mp.sin(node) * cos_i)
        east = r * (mp.cos(u) * mp.sin(node) + mp.sin(u) * mp.cos(node) * cos_i)
        sa, sd, rho = (mp.mpf(float(a[k][i])) for k in ("sa", "sd", "rho"))
        s = mp.sqrt(1 - rho * rho)
        # The inverse Cholesky factor [[1/sa, 0], [-rho/(sa s), 1/(sd s)]].
        u1, u2, v2 = 1 / sa, -rho / (sa * s), 1 / (sd * s)
        log_w += mp.log(u1 * v2)
        tau = t - REFERENCE
        pa, pd = mp.mpf(float(a["pa"][i])), mp.mpf(float(a["pd"][i]))
        cols = [(1, 0), (0, 1), (tau, 0), (0, tau), (pa, pd)]
        ra_res = mp.mpf(float(a["ra"][i])) - east
        dec_res = mp.mpf(float(a["dec"][i])) - north
        rows.append([u1 * c[0] for c in cols])
        ys.append(u1 * ra_res)
        rows.append([u2 * c[0] + v2 * c[1] for c in cols])
        ys.append(u2 * ra_res + v2 * dec_res)
    xm = mp.matrix(rows)
    ym = mp.matrix(ys)
    normal = xm.T * xm
    rhs = xm.T * ym
    beta = mp.lu_solve(normal, rhs)
    res = ym - xm * beta
    chi2 = sum(v * v for v in res)
    n, p = len(ys), 5
    return -chi2 / 2 - (n - p) * mp.log(2 * mp.pi) / 2 + log_w - mp.log(mp.det(normal)) / 2


def chain(run):
    import random

    import zeus
    post = Posterior()
    rng = np.random.default_rng(1 + run)
    centre = np.array(to_x())
    scale = np.array([0.1, 0.01, 1e-3, 1e-3, 1.0, 0.5, 0.5, 0.5, 1e-3, 1e-3, 1e-3])
    p0 = centre + scale * rng.standard_normal((WALKERS, len(centre)))
    random.seed(2 + 10 * run)
    np.random.seed(2 + 10 * run)
    sampler = zeus.EnsembleSampler(WALKERS, len(centre), post, verbose=False)
    start = time.perf_counter()
    sampler.run_mcmc(p0, STEPS, progress=False)
    tau = zeus.AutoCorrTime(sampler.get_chain(discard=DISCARD))
    print("run", run, "seconds", round(time.perf_counter() - start), "tau", np.round(tau),
          flush=True)
    return sampler.get_chain(discard=DISCARD, flat=True)


def planet_mass(period, kamp, e, sin_i, stellar=1.0):
    """The companion's mass in Earth masses, the mass function solved by
    Newton's method in GM units, as rustellar-joint does."""
    f = period * DAY * kamp ** 3 * (1 - e * e) ** 1.5 / (2 * np.pi)
    star = stellar * GM_SUN
    s3 = sin_i ** 3
    mu = np.cbrt(f * star * star / s3)
    for _ in range(60):
        g = mu ** 3 * s3 - f * (star + mu) ** 2
        dg = 3 * mu * mu * s3 - 2 * f * (star + mu)
        mu = mu - g / dg
    return mu / GM_EARTH


def derived(flat):
    cols = [flat[:, i] for i in range(flat.shape[1])]
    cols[10] = np.mod(cols[10], 2 * np.pi)
    period, kamp, alpha, cos_i = flat[:, 1], flat[:, 4], flat[:, 8], flat[:, 9]
    e = flat[:, 2] ** 2 + flat[:, 3] ** 2
    sin_i = np.sqrt((1 - cos_i) * (1 + cos_i))
    inc = np.degrees(np.arccos(cos_i))
    a_sin_i = kamp * period * DAY * np.sqrt((1 - e) * (1 + e)) / (2 * np.pi)
    parallax = alpha * AU * sin_i / a_sin_i
    return cols + [inc, parallax, planet_mass(period, kamp, e, sin_i)]


def main():
    check_convention()
    os.makedirs(OUT, exist_ok=True)
    post = Posterior()
    print("alpha", TRUTH["alpha"], flush=True)
    with open(os.path.join(OUT, "joint_astrometry_rv.csv"), "w", newline="\n") as fp:
        fp.write("dataset,time,velocity,error\n")
        for j, (times, v, err) in enumerate(post.rv):
            for ti, vi, ei in zip(times, v, err):
                fp.write(f"{j},{float(ti)!r},{float(vi)!r},{float(ei)!r}\n")
    a = post.ast
    with open(os.path.join(OUT, "joint_astrometry_positions.csv"), "w", newline="\n") as fp:
        fp.write("time,ra,dec,ra_err,dec_err,corr,parallax_ra,parallax_dec\n")
        for i in range(len(a["t"])):
            fp.write(",".join(repr(float(a[k][i])) for k in
                              ("t", "ra", "dec", "sa", "sd", "rho", "pa", "pd")) + "\n")
    rng = np.random.default_rng(5)
    centre = np.array(to_x())
    spread = np.array([1.0, 0.1, 0.02, 0.02, 10.0, 3.0, 3.0, 2.0, 0.01, 0.02, 0.02])
    with open(os.path.join(OUT, "joint_astrometry_loglike.csv"), "w", newline="\n") as fp:
        fp.write(",".join(NAMES) + ",rv0_exact,rv1_exact,astrometry_exact,"
                 "rv0_exoplanet_core,rv1_exoplanet_core,astrometry_numpy\n")
        kept = 0
        while kept < 300:
            x = centre + spread * rng.standard_normal(len(centre))
            parts = post.parts(x)
            if parts is None:
                continue
            rv = exact_rv(post, x)
            fp.write(",".join(repr(float(v)) for v in x) + ","
                     + ",".join(mp.nstr(v, 25) for v in rv) + ","
                     + mp.nstr(exact_astrometry(post, x), 25) + ","
                     + ",".join(repr(v) for v in parts[0]) + f",{parts[1]!r}\n")
            kept += 1
    print("log-likelihoods done", flush=True)
    if sys.argv[1:] == ["loglike"]:
        return
    with Pool(RUNS) as pool:
        chains = pool.map(chain, range(RUNS))
    pooled = derived(np.concatenate(chains))
    each = [derived(c) for c in chains]
    header = "name,p2.5,p16,p50,p84,p97.5\n"
    names = NAMES + ["inclination", "orbital_parallax", "planet_mass"]
    with open(os.path.join(OUT, "joint_astrometry_posterior.csv"), "w", newline="\n") as fh, \
            open(os.path.join(OUT, "joint_astrometry_spread.csv"), "w", newline="\n") as sp:
        fh.write(header)
        sp.write(header)
        for j, (name, col) in enumerate(zip(names, pooled)):
            q = np.percentile(col, QUANTILES)
            fh.write(name + "," + ",".join(repr(float(v)) for v in q) + "\n")
            sigma_q = (q[3] - q[1]) / 2
            runs = np.array([np.percentile(r[j], QUANTILES) for r in each])
            worst = np.abs(runs - q).max(axis=0) / sigma_q
            sp.write(name + "," + ",".join(f"{v:.3f}" for v in worst) + "\n")
            print(name, np.round(q, 5), "spread", np.round(worst, 2), flush=True)


if __name__ == "__main__":
    main()

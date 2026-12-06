"""Reference values for rustellar-joint: one planet's joint posterior from a
light curve and radial velocities from two instruments, by zeus 2.5.4 on
the same log-probability written with batman 2.5.1 (the transit) and
exoplanet-core 0.4.0 (the velocities, with radvel's conversion from the
time of conjunction); and the log-likelihood at 300 points, exact and by
those packages.

The case (seeded; times in days, velocities in m/s):

- truth: t0 = 0, P = 4.2 d, e = 0.25, w = 1.1 rad (the star's, the
  planet transiting at f = pi/2 - w), k = 0.1, a/R* = 12, b = 0.4,
  quadratic limb darkening (0.4, 0.25), baseline 1; K = 40 m/s;
- light curve: 400 points 0.0008 d apart about mid-transit, white noise
  1e-3;
- velocities: 18 points over 60 d at 3 m/s (offset 10 m/s, no jitter) and
  12 at 4 m/s with 5 m/s of jitter (offset -20 m/s, jitter sampled).

Free: t0, P, sqrt(e) cos w, sqrt(e) sin w, k, a/R*, b, q1, q2, the
baseline, K, both offsets and the second jitter; flat priors within each
range (k in (0, 1), a/R* above 1 with a (1 - e) > 1, b in [0, 1 + k),
q1 and q2 in [0, 1], baseline, K and jitter not negative). The
log-likelihood is normalised, as rustellar-joint's.

zeus's ensemble slice sampler, 40 walkers from a small ball about the
truth, eight independent chains of 20,000 steps with the first 5,000
discarded, pooled.

Writes crates/rustellar-joint/tests/reference/: joint_lc.csv, joint_rv.csv
(the data), joint_posterior.csv (the 2.5, 16, 50, 84 and 97.5 percentiles
of each coordinate, the star's density and the inclination),
joint_spread.csv (how far each chain's percentiles stray from the pooled
ones, in the pooled sigma) and joint_loglike.csv (300 points: the light
curve's log-likelihood by batman and exactly (the sky separation at 40
digits, the flux by exoplanet-core's full-precision quadratic limb
darkening), the velocities' exactly and by exoplanet-core).

Run: python crates/rustellar-benchmarks/references/make_joint_posterior_reference.py
(with the argument loglike, only the data and joint_loglike.csv)
"""

import math
import os
import sys
import time
from multiprocessing import Pool

import batman
import mpmath as mp
import numpy as np
from exoplanet_core import quad_limbdark_light_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_orbit_rv_reference import ec_velocity, mp_kepler, mp_velocity  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "rustellar-joint", "tests", "reference")
mp.mp.dps = 40
G = 6.674_30e-11

TRUTH = dict(t0=0.0, period=4.2, e=0.25, w=1.1, k=0.1, a=12.0, b=0.4, u1=0.4, u2=0.25,
             base=1.0, K=40.0, off=(10.0, -20.0), jit=5.0)
SIGMA_LC = 1e-3
NAMES = ["t0", "period", "sqrt_e_cos_w", "sqrt_e_sin_w", "k", "a_rs", "b", "q1_0", "q2_0",
         "baseline_0", "K", "offset_0", "offset_1", "jitter_1"]
WALKERS, STEPS, DISCARD, RUNS = 40, 20_000, 5_000, 8
QUANTILES = [2.5, 16, 50, 84, 97.5]


def batman_params(t0, period, k, a, b, u1, u2, e, w):
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a = t0, period, k, a
    cos_i = b / a * (1 + e * math.sin(w)) / (1 - e * e)
    p.inc = math.degrees(math.acos(cos_i))
    p.ecc, p.w = e, math.degrees(w)
    p.limb_dark, p.u = "quadratic", [u1, u2]
    return p


def data():
    rng = np.random.default_rng(37)
    tr = TRUTH
    t = np.array([0.0008 * (i - 199.5) for i in range(400)])
    p = batman_params(tr["t0"], tr["period"], tr["k"], tr["a"], tr["b"], tr["u1"], tr["u2"],
                      tr["e"], tr["w"])
    flux = batman.TransitModel(p, t).light_curve(p) + SIGMA_LC * rng.standard_normal(400)
    rv = []
    for j, (n, err, jit) in enumerate([(18, 3.0, 0.0), (12, 4.0, tr["jit"])]):
        times = np.sort(rng.uniform(-30, 30, n))
        v = ec_velocity(times, tr["period"], tr["K"], tr["e"], tr["w"], tr["t0"]) + tr["off"][j]
        v = v + rng.normal(0, math.sqrt(err * err + jit * jit), n)
        rv.append((times, v, np.full(n, err)))
    return t, flux, rv


def to_x():
    tr = TRUTH
    r = math.sqrt(tr["e"])
    q1 = (tr["u1"] + tr["u2"]) ** 2
    q2 = tr["u1"] / (2 * (tr["u1"] + tr["u2"]))
    return [tr["t0"], tr["period"], r * math.cos(tr["w"]), r * math.sin(tr["w"]), tr["k"],
            tr["a"], tr["b"], q1, q2, tr["base"], tr["K"], tr["off"][0], tr["off"][1], tr["jit"]]


class Posterior:
    def __init__(self):
        self.t, self.flux, self.rv = data()
        tr = TRUTH
        self.model = batman.TransitModel(
            batman_params(0.0, tr["period"], tr["k"], tr["a"], tr["b"], 0.4, 0.25, tr["e"],
                          tr["w"]), self.t)
        self.lc_norm = -len(self.t) * math.log(math.sqrt(2 * math.pi) * SIGMA_LC)

    def unpack(self, x):
        t0, period, sc, ss, k, a, b, q1, q2, base, kamp, o0, o1, jit = x
        e = sc * sc + ss * ss
        w = math.atan2(ss, sc) if e > 0 else math.pi / 2
        ok = (period > 0 and e < 1 and 0 < k < 1 and a > 1 and a * (1 - e) > 1
              and 0 <= b < 1 + k and 0 <= q1 <= 1 and 0 <= q2 <= 1 and base > 0
              and kamp >= 0 and jit >= 0)
        if ok and b / a * (1 + e * math.sin(w)) / (1 - e * e) >= 1:
            ok = False
        return ok, (t0, period, e, w, k, a, b, q1, q2, base, kamp, (o0, o1), jit)

    def parts(self, x):
        ok, (t0, period, e, w, k, a, b, q1, q2, base, kamp, off, jit) = self.unpack(x)
        if not ok:
            return None
        r = math.sqrt(q1)
        m = self.model.light_curve(batman_params(t0, period, k, a, b, 2 * r * q2,
                                                 r * (1 - 2 * q2), e, w))
        lc = self.lc_norm - 0.5 * np.sum(((base * m - self.flux) / SIGMA_LC) ** 2)
        rvs = []
        for j, (times, v, err) in enumerate(self.rv):
            s2 = jit * jit if j == 1 else 0.0
            var = err * err + s2
            model = ec_velocity(times, period, kamp, e, w, t0) + off[j]
            rvs.append(-0.5 * float(np.sum((v - model) ** 2 / var + np.log(2 * np.pi * var))))
        return float(lc), rvs

    def __call__(self, x):
        p = self.parts(x)
        if p is None:
            return -np.inf
        return p[0] + sum(p[1])


def exact_rv(post, x):
    _, (t0, period, _, _, _, _, _, _, _, _, kamp, off, jit) = post.unpack(x)
    out = []
    for j, (times, v, err) in enumerate(post.rv):
        s2 = mp.mpf(jit) ** 2 if j == 1 else mp.mpf(0)
        total = mp.mpf(0)
        # The sampled coordinates as given (doubles), e and w from them at 40
        # digits.
        sc, ss = mp.mpf(x[2]), mp.mpf(x[3])
        e_mp = sc * sc + ss * ss
        w_mp = mp.atan2(ss, sc)
        h, kk = e_mp * mp.cos(w_mp), e_mp * mp.sin(w_mp)
        for ti, vi, ei in zip(times, v, err):
            model = mp_velocity(mp.mpf(float(ti)), mp.mpf(period), mp.mpf(kamp), h, kk,
                                mp.mpf(t0)) + mp.mpf(off[j])
            var = mp.mpf(float(ei)) ** 2 + s2
            total += (mp.mpf(float(vi)) - model) ** 2 / var + mp.log(2 * mp.pi * var)
        out.append(-total / 2)
    return out


def exact_lc(post, x):
    """The light curve's log-likelihood with the sky separation at 40
    digits (Kepler's equation and the orbit, as Winn 2010) and
    exoplanet-core's quadratic limb darkening at full precision."""
    _, (t0, period, _, _, k, a, b, q1, q2, base, _, _, _) = post.unpack(x)
    sc, ss = mp.mpf(float(x[2])), mp.mpf(float(x[3]))
    e = sc * sc + ss * ss
    w = mp.atan2(ss, sc) if e > 0 else mp.pi / 2
    a_mp, b_mp = mp.mpf(float(a)), mp.mpf(float(b))
    cos_i = b_mp / a_mp * (1 + e * mp.sin(w)) / (1 - e * e)
    fc = mp.pi / 2 - w
    ec = 2 * mp.atan2(mp.sqrt(1 - e) * mp.sin(fc / 2), mp.sqrt(1 + e) * mp.cos(fc / 2))
    mc = ec - e * mp.sin(ec)
    z, front = [], []
    for ti in post.t:
        m = mc + 2 * mp.pi * (mp.mpf(float(ti)) - mp.mpf(float(t0))) / mp.mpf(float(period))
        m = m - 2 * mp.pi * mp.floor((m + mp.pi) / (2 * mp.pi))
        big_e = mp_kepler(m, e)
        f = 2 * mp.atan2(mp.sqrt(1 + e) * mp.sin(big_e / 2), mp.sqrt(1 - e) * mp.cos(big_e / 2))
        r = a_mp * (1 - e * mp.cos(big_e))
        z.append(float(r * mp.sqrt(mp.cos(w + f) ** 2 + mp.sin(w + f) ** 2 * cos_i ** 2)))
        front.append(mp.sin(w + f) > 0)
    root = math.sqrt(q1)
    u1, u2 = 2 * root * q2, root * (1 - 2 * q2)
    dip = quad_limbdark_light_curve(u1, u2, np.array(z), np.full(len(z), float(k)))
    total = mp.mpf(0)
    for fi, d, fr in zip(post.flux, dip, front):
        model = mp.mpf(float(base)) * (1 + (mp.mpf(float(d)) if fr else 0))
        total += ((model - mp.mpf(float(fi))) / SIGMA_LC) ** 2
    return post.lc_norm - total / 2


def chain(run):
    import random

    import zeus
    post = Posterior()
    rng = np.random.default_rng(1 + run)
    centre = np.array(to_x())
    scale = np.array([1e-4, 1e-4, 1e-3, 1e-3, 1e-4, 1e-3, 1e-3, 1e-3, 1e-3, 1e-5, 0.1, 0.1, 0.1,
                      0.1])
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


def derived(flat):
    cols = [flat[:, i] for i in range(flat.shape[1])]
    period, a = flat[:, 1], flat[:, 5]
    e = flat[:, 2] ** 2 + flat[:, 3] ** 2
    w = np.arctan2(flat[:, 3], flat[:, 2])
    rho = 3 * np.pi * a ** 3 / (G * (period * 86400.0) ** 2) / 1000.0
    inc = np.degrees(np.arccos(flat[:, 6] / a * (1 + e * np.sin(w)) / (1 - e * e)))
    return cols + [rho, inc]


def main():
    os.makedirs(OUT, exist_ok=True)
    post = Posterior()
    with open(os.path.join(OUT, "joint_lc.csv"), "w", newline="\n") as fp:
        fp.write("time,flux,flux_err\n")
        for ti, fi in zip(post.t, post.flux):
            fp.write(f"{float(ti)!r},{float(fi)!r},{SIGMA_LC!r}\n")
    with open(os.path.join(OUT, "joint_rv.csv"), "w", newline="\n") as fp:
        fp.write("dataset,time,velocity,error\n")
        for j, (times, v, err) in enumerate(post.rv):
            for ti, vi, ei in zip(times, v, err):
                fp.write(f"{j},{float(ti)!r},{float(vi)!r},{float(ei)!r}\n")
    # Log-likelihoods at points about the truth.
    rng = np.random.default_rng(5)
    centre = np.array(to_x())
    spread = np.array([2e-4, 2e-3, 0.05, 0.05, 2e-3, 0.3, 0.05, 0.05, 0.05, 1e-4, 2.0, 1.0, 1.0,
                       1.0])
    with open(os.path.join(OUT, "joint_loglike.csv"), "w", newline="\n") as fp:
        fp.write(",".join(NAMES) + ",lc_batman,rv0_exact,rv1_exact,rv0_exoplanet_core,"
                 "rv1_exoplanet_core,lc_exact\n")
        kept = 0
        while kept < 300:
            x = centre + spread * rng.standard_normal(len(centre))
            parts = post.parts(x)
            if parts is None:
                continue
            exact = exact_rv(post, x)
            fp.write(",".join(repr(float(v)) for v in x) + f",{parts[0]!r},"
                     + ",".join(mp.nstr(v, 25) for v in exact) + ","
                     + ",".join(repr(v) for v in parts[1]) + ","
                     + mp.nstr(exact_lc(post, x), 25) + "\n")
            kept += 1
    print("log-likelihoods done", flush=True)
    if sys.argv[1:] == ["loglike"]:
        return
    with Pool(RUNS) as pool:
        chains = pool.map(chain, range(RUNS))
    pooled = derived(np.concatenate(chains))
    each = [derived(c) for c in chains]
    header = "name,p2.5,p16,p50,p84,p97.5\n"
    with open(os.path.join(OUT, "joint_posterior.csv"), "w", newline="\n") as fh, \
            open(os.path.join(OUT, "joint_spread.csv"), "w", newline="\n") as sp:
        fh.write(header)
        sp.write(header)
        for j, (name, col) in enumerate(zip(NAMES + ["density", "inclination"], pooled)):
            q = np.percentile(col, QUANTILES)
            fh.write(name + "," + ",".join(repr(float(v)) for v in q) + "\n")
            sigma_q = (q[3] - q[1]) / 2
            runs = np.array([np.percentile(r[j], QUANTILES) for r in each])
            worst = np.abs(runs - q).max(axis=0) / sigma_q
            sp.write(name + "," + ",".join(f"{v:.3f}" for v in worst) + "\n")
            print(name, np.round(q, 5), "spread", np.round(worst, 2), flush=True)


if __name__ == "__main__":
    main()

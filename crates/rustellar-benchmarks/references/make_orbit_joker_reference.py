"""Reference marginal likelihoods for rustellar-orbit's Joker.

For three synthetic cases (seeded; velocities in km/s, times in days):

- single: 10 velocities of one orbit;
- trend: 12 velocities with a linear trend (a trend term in the prior);
- two_datasets: 9 and 6 velocities from two instruments with different
  offsets (rustellar's own prior: each offset N(0, sigma_v^2); thejoker
  instead puts the second offset relative to the first, a different prior,
  so this case has no thejoker column);

and, per case, 1,600 samples of (P, e, w, M0): half from the prior, half
near the truth (where the likelihood matters), all with jitter 0, and 200
more with jitter from 0.05 to 1 km/s, the marginal log-likelihood of each:

- exact: mpmath at 40 digits, dense: -(r^T B^-1 r + ln det(2 pi B)) / 2
  with B = C + M Lambda M^T, r = y - M mu, Kepler's equation solved to 40
  digits, M = 2 pi (t - t_ref) / P - M0, t_ref = 0;
- thejoker 1.3.1: TheJoker.marginal_ln_likelihood(..., in_memory=True),
  with t_ref=False (so t_ref = 0) and JokerPrior.default with the same
  P range, sigma_K0, P0 and sigma_v (and poly_trend=2 for the trend).
  Its jitter is ignored (local upstream note JK1), so for the samples with
  jitter its values are those of jitter 0.

Writes crates/rustellar-orbit/tests/reference/joker_points.csv,
joker_cases.csv and joker_samples.csv.

Run: python crates/rustellar-benchmarks/references/make_orbit_joker_reference.py
"""

import math
import os
import sys
import warnings

import astropy.units as u
import mpmath as mp
import numpy as np

warnings.filterwarnings("ignore")
import thejoker as tj  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_orbit_rv_reference import mp_kepler  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
OUT = os.path.join(ROOT, "crates", "rustellar-orbit", "tests", "reference")

mp.mp.dps = 40

P_MIN, P_MAX, SIGMA_K0, P0, SIGMA_V, SIGMA_TREND = 2.0, 1000.0, 30.0, 365.0, 50.0, 0.05

# name, truth (P, K, e, w, M0), datasets [(n, offset, error)], trend slope
CASES = [
    ("single", (37.0, 6.0, 0.3, 1.2, 0.8), [(10, 2.0, 0.15)], None),
    ("trend", (12.5, 3.0, 0.1, -0.5, 2.5), [(12, -4.0, 0.2)], 0.004),
    ("two_datasets", (61.0, 9.0, 0.55, 2.2, 4.0), [(9, 1.0, 0.1), (6, -7.0, 0.3)], None),
]


def shape(t, p, e, w, m0):
    """The velocity at K = 1, M = 2 pi t / P - M0 (t_ref = 0), to 40 digits."""
    m = 2 * mp.pi * t / p - m0
    m = m - 2 * mp.pi * mp.floor((m + mp.pi) / (2 * mp.pi))
    big_e = mp_kepler(m, e)
    f = 2 * mp.atan2(mp.sqrt(1 + e) * mp.sin(big_e / 2), mp.sqrt(1 - e) * mp.cos(big_e / 2))
    return mp.cos(f + w) + e * mp.cos(w)


def exact(points, datasets, trend, sample):
    p, e, w, m0, s = (mp.mpf(v) for v in sample)
    n = len(points)
    ksd = mp.mpf(SIGMA_K0) * (p / P0) ** (mp.mpf(-1) / 3) / mp.sqrt(1 - e * e)
    var = [ksd**2] + [mp.mpf(SIGMA_V) ** 2] * datasets
    if trend:
        var.append(mp.mpf(SIGMA_TREND) ** 2)
    rows = []
    for d, t, _, _ in points:
        tm = mp.mpf(t)
        row = [shape(tm, p, e, w, m0)] + [mp.mpf(int(d == j)) for j in range(datasets)]
        if trend:
            row.append(tm)
        rows.append(row)
    b = mp.matrix(n, n)
    for i in range(n):
        for k in range(i, n):
            v = mp.fsum(rows[i][a] * rows[k][a] * var[a] for a in range(len(var)))
            if i == k:
                v += mp.mpf(points[i][3]) ** 2 + s * s
            b[i, k] = b[k, i] = v
    chol = mp.cholesky(b)
    y = mp.matrix([mp.mpf(pt[2]) for pt in points])
    z = mp.lu_solve(chol, y)  # lower-triangular solve
    chi = mp.fsum(z[i] ** 2 for i in range(n))
    log_det = mp.fsum(2 * mp.log(chol[i, i]) + mp.log(2 * mp.pi) for i in range(n))
    return -(chi + log_det) / 2


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(33)
    with open(os.path.join(OUT, "joker_points.csv"), "w", newline="\n") as fp_points, \
            open(os.path.join(OUT, "joker_cases.csv"), "w", newline="\n") as fp_cases, \
            open(os.path.join(OUT, "joker_samples.csv"), "w", newline="\n") as fp_samples:
        fp_points.write("case,dataset,t,v,error\n")
        fp_cases.write("case,datasets,period_min,period_max,sigma_k0,p0,sigma_v,sigma_trend\n")
        fp_samples.write("case,period,e,omega,m0,jitter,exact,thejoker\n")
        for name, (p, k, e, w, m0), datasets, trend in CASES:
            points = []
            for j, (n, offset, err) in enumerate(datasets):
                for t in np.sort(rng.uniform(0, 300, n)):
                    v = k * float(shape(mp.mpf(t), mp.mpf(p), mp.mpf(e), mp.mpf(w), mp.mpf(m0)))
                    v += offset + (trend or 0.0) * t + rng.normal(0, err)
                    points.append((j, float(t), float(v), err))
                    fp_points.write(f"{name},{j},{float(t)!r},{float(v)!r},{err!r}\n")
            fp_cases.write(f"{name},{len(datasets)},{P_MIN!r},{P_MAX!r},{SIGMA_K0!r},{P0!r},"
                           f"{SIGMA_V!r},{SIGMA_TREND if trend else ''}\n")
            # Samples: half from the prior, half near the truth.
            half = 800
            ps = np.exp(rng.uniform(np.log(P_MIN), np.log(P_MAX), half))
            es = rng.beta(0.867, 3.03, half)
            ws = rng.uniform(0, 2 * np.pi, half)
            ms = rng.uniform(0, 2 * np.pi, half)
            ps = np.concatenate([ps, p * np.exp(rng.normal(0, 0.003, half))])
            es = np.concatenate([es, np.clip(e + rng.normal(0, 0.03, half), 0, 0.99)])
            ws = np.concatenate([ws, np.mod(w + rng.normal(0, 0.1, half), 2 * np.pi)])
            ms = np.concatenate([ms, np.mod(m0 + rng.normal(0, 0.1, half), 2 * np.pi)])
            ss = np.zeros(2 * half)
            extra = 200
            ps = np.concatenate([ps, p * np.exp(rng.normal(0, 0.003, extra))])
            es = np.concatenate([es, np.clip(e + rng.normal(0, 0.03, extra), 0, 0.99)])
            ws = np.concatenate([ws, np.mod(w + rng.normal(0, 0.1, extra), 2 * np.pi)])
            ms = np.concatenate([ms, np.mod(m0 + rng.normal(0, 0.1, extra), 2 * np.pi)])
            ss = np.concatenate([ss, np.exp(rng.uniform(np.log(0.05), 0, extra))])
            theirs = [None] * len(ps)
            if len(datasets) == 1:
                data = tj.RVData(t=np.array([pt[1] for pt in points]),
                                 rv=np.array([pt[2] for pt in points]) * u.km / u.s,
                                 rv_err=np.array([pt[3] for pt in points]) * u.km / u.s,
                                 t_ref=False)
                sigma_v = SIGMA_V * u.km / u.s
                kwargs = {}
                if trend:
                    sigma_v = [SIGMA_V * u.km / u.s, SIGMA_TREND * u.km / u.s / u.day]
                    kwargs["poly_trend"] = 2
                prior = tj.JokerPrior.default(P_min=P_MIN * u.day, P_max=P_MAX * u.day,
                                              sigma_K0=SIGMA_K0 * u.km / u.s, P0=P0 * u.day,
                                              sigma_v=sigma_v, **kwargs)
                samples = tj.JokerSamples(t_ref=None, poly_trend=2 if trend else 1)
                samples["P"] = ps * u.day
                samples["e"] = es * u.one
                samples["omega"] = ws * u.rad
                samples["M0"] = ms * u.rad
                samples["s"] = ss * u.km / u.s
                joker = tj.TheJoker(prior, rng=np.random.default_rng(0))
                theirs = joker.marginal_ln_likelihood(data, samples, in_memory=True)
            for i in range(len(ps)):
                sample = (float(ps[i]), float(es[i]), float(ws[i]), float(ms[i]), float(ss[i]))
                value = exact(points, len(datasets), trend, sample)
                th = "" if theirs[i] is None else repr(float(theirs[i]))
                fp_samples.write(f"{name}," + ",".join(repr(v) for v in sample)
                                 + f",{mp.nstr(value, 25)},{th}\n")
            print(name, "done", flush=True)


if __name__ == "__main__":
    main()

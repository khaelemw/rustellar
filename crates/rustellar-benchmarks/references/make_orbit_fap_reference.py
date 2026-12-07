"""Reference values for rustellar-orbit's false-alarm probability of an
astrometric periodogram of circular orbits (Baluev 2008, MNRAS 385, 1279,
equations 6 to 8, with d = 4 parameters added at one frequency).

The data are three of make_orbit_jitter_reference.py's cases (regenerated
from its seed): scan (300 along-scan measurements, proper motion and
parallax), positions (80 positions with correlated errors, proper motion
and parallax) and few (24 along-scan measurements, an acceleration and
parallax), each with the errors as given, a maximum frequency of 0.1 per
day.

For each case and noise ("scaled": the power is the fall in chi^2 over
the background's chi^2; "known": half the fall), at false-alarm
probabilities from 0.5 to 1e-40:

- exact: mpmath at 80 digits. The background's chi^2 by normal equations;
  T_eff = sqrt(4 pi D_t), D_t the epochs' variance weighted by the trace of
  their inverse covariance; the single-frequency probability from mpmath's
  regularised incomplete beta B(2, N_K / 2) (scaled) or gamma G(2)
  (known); tau = W G(N_H / 2) / G((N_K + 1) / 2) p^(3/2) (1 - p)^((N_K -
  1) / 2) or W z^(3/2) e^-z; FAP = 1 - (1 - p1) e^-tau, as -expm1(-tau) + p1 e^-tau. The level (the fall
  at the probability) by bisection to 2^-200, then the exact probability at that fall
  rounded to a double.
- scipy: the same formulas evaluated directly in doubles with
  scipy.special (betaincc, gammaincc, gammaln) and numpy.

Writes crates/rustellar-orbit/tests/reference/astrometry_fap.csv.

Run: python -I crates/rustellar-benchmarks/references/make_orbit_fap_reference.py
"""

import os
import sys

import mpmath as mp
import numpy as np
from scipy import special

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_orbit_jitter_reference import blocks, load_cases, mp_inv2, mp_mul, mp_t  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
OUT = os.path.join(ROOT, "crates", "rustellar-orbit", "tests", "reference")

mp.mp.dps = 80
F_MAX = 0.1
PROBABILITIES = ["0.5", "0.1", "1e-2", "1e-4", "1e-8", "1e-16", "1e-30", "1e-40"]


def setup(case):
    """N, d_H, the background's chi^2 and D_t, at 50 digits."""
    bl = blocks(case, None, True)
    n = len(bl[0][0][0])
    a = mp.zeros(n, n)
    b = mp.zeros(n, 1)
    weights, times = [], []
    m = 0
    for (xi, yi, ci), ep in zip(bl, case["epochs"]):
        w = mp_inv2(ci)
        xtw = mp_mul(mp_t(xi), w)
        for j in range(n):
            b[j] += mp.fsum(xtw[j][k] * yi[k] for k in range(len(yi)))
            for k in range(n):
                a[j, k] += mp.fsum(xtw[j][l] * xi[l][k] for l in range(len(yi)))
        weights.append(mp.fsum(w[k][k] for k in range(len(w))))
        times.append(mp.mpf(ep["t"]))
        m += len(yi)
    beta = mp.lu_solve(a, b)
    chi = mp.mpf(0)
    for xi, yi, ci in bl:
        w = mp_inv2(ci)
        r = [yi[k] - mp.fsum(xi[k][j] * beta[j] for j in range(n)) for k in range(len(yi))]
        chi += mp.fsum(r[k] * w[k][l] * r[l] for k in range(len(r)) for l in range(len(r)))
    total = mp.fsum(weights)
    mean = mp.fsum(w * t for w, t in zip(weights, times)) / total
    dt = mp.fsum(w * (t - mean) ** 2 for w, t in zip(weights, times)) / total
    return m, n, chi, dt


def mp_fap(fall, noise, m, dh, chi, dt):
    nh, nk = mp.mpf(m - dh), mp.mpf(m - dh - 4)
    w = mp.mpf(F_MAX) * mp.sqrt(4 * mp.pi * dt)
    if noise == "scaled":
        p = fall / chi
        single = mp.betainc(2, nk / 2, p, 1, regularized=True)
        tau = w * mp.gamma(nh / 2) / mp.gamma((nk + 1) / 2) * p ** 1.5 * (1 - p) ** ((nk - 1) / 2)
    else:
        z = fall / 2
        single = mp.gammainc(2, z, mp.inf, regularized=True)
        tau = w * z ** 1.5 * mp.exp(-z)
    # 1 - (1 - p1) e^-tau, without its cancellation.
    return -mp.expm1(-tau) + single * mp.exp(-tau)


def scipy_fap(fall, noise, m, dh, chi, dt):
    nh, nk = m - dh, m - dh - 4
    w = F_MAX * np.sqrt(4 * np.pi * dt)
    if noise == "scaled":
        p = fall / chi
        single = special.betaincc(2.0, nk / 2, p)
        tau = w * np.exp(special.gammaln(nh / 2) - special.gammaln((nk + 1) / 2)) \
            * p ** 1.5 * (1 - p) ** ((nk - 1) / 2)
    else:
        z = fall / 2
        single = special.gammaincc(2.0, z)
        tau = w * z ** 1.5 * np.exp(-z)
    return 1 - (1 - single) * np.exp(-tau)


def main():
    cases = {c["name"]: c for c in load_cases()}
    with open(os.path.join(OUT, "astrometry_fap.csv"), "w", newline="\n") as fp:
        fp.write("case,noise,probability,exact_level,fall,exact_fap,scipy_fap\n")
        for name in ("scan", "positions", "few"):
            m, dh, chi, dt = setup(cases[name])
            for noise in ("scaled", "known"):
                f = lambda x: mp_fap(x, noise, m, dh, chi, dt)  # noqa: E731
                for prob in PROBABILITIES:
                    target = mp.mpf(prob)
                    # The level: the root of ln FAP - ln p, bracketed.
                    g = lambda x: mp.log(f(x)) - mp.log(target)  # noqa: E731
                    lo, hi = mp.mpf("1e-6"), mp.mpf(1)
                    top = chi if noise == "scaled" else mp.inf
                    while g(hi) > 0:
                        lo, hi = hi, min(2 * hi, (hi + top) / 2)
                    for _ in range(200):
                        mid = (lo + hi) / 2
                        if g(mid) > 0:
                            lo = mid
                        else:
                            hi = mid
                    level = (lo + hi) / 2
                    fall = float(level)
                    fap = f(mp.mpf(fall))
                    sp = scipy_fap(fall, noise, m, dh, float(chi), float(dt))
                    fp.write(f"{name},{noise},{prob},{mp.nstr(level, 25)},{fall!r},"
                             f"{mp.nstr(fap, 25)},{float(sp)!r}\n")
                print(name, noise, "done", flush=True)


if __name__ == "__main__":
    main()

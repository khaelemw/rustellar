"""Exact (mpmath, 50 digits) solutions of Kepler's equation, M = E - e sin E,
for rustellar-orbit's tests, with exoplanet-core 0.4.0's answers on the
same inputs.

Inputs (each a float64, as the tests read them):

- grid: e from 0 to 0.99 by 0.01 and 0.999, 0.9999, 1 - 1e-6, 1 - 1e-9,
  1 - 1e-12, 1 - 2^-40, 1 - 2^-52; M at 101 points evenly from -pi to pi
  and at 1e-300, 1e-100, 1e-30, 1e-10, 1e-5, 1e-3, pi - 1e-3, pi - 1e-10,
  the largest float below pi, and pi as rounded;
- random: 20,000 seeded (e uniform in [0, 1), M uniform in [-10 pi, 10 pi]);
- corner: 4,000 seeded with 1 - e log-uniform in [2^-53, 1e-2] and M
  log-uniform in [1e-12, 1];
- large: 200 with M up to 1e6 in size.

For each: the exact E (in [-pi, pi], from M reduced exactly), sin E,
cos E, the true anomaly's sin f and cos f, each to 25 digits; and
exoplanet-core's kepler (sin f, cos f; it takes M in [0, 2 pi), so M is
reduced first in float64 as a user would).

Writes crates/rustellar-orbit/tests/reference/kepler.csv.

Run: python crates/rustellar-benchmarks/references/make_orbit_kepler_reference.py
"""

import os

import exoplanet_core
import mpmath as mp
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
OUT = os.path.join(ROOT, "crates", "rustellar-orbit", "tests", "reference", "kepler.csv")

mp.mp.dps = 50


def inputs():
    out = []
    es = [i / 100 for i in range(100)] + [0.999, 0.9999, 1 - 1e-6, 1 - 1e-9, 1 - 1e-12,
                                          1 - 2.0**-40, 1 - 2.0**-52]
    ms = list(np.linspace(-np.pi, np.pi, 101)) + [
        1e-300, 1e-100, 1e-30, 1e-10, 1e-5, 1e-3, np.pi - 1e-3, np.pi - 1e-10,
        np.nextafter(np.pi, 0.0), np.pi,
    ]
    out += [("grid", float(m), float(e)) for e in es for m in ms]
    rng = np.random.default_rng(8)
    out += [("random", float(m), float(e))
            for m, e in zip(rng.uniform(-10 * np.pi, 10 * np.pi, 20000), rng.uniform(0, 1, 20000))]
    one_less = 10.0 ** rng.uniform(np.log10(2.0**-53), -2, 4000)
    m = 10.0 ** rng.uniform(-12, 0, 4000)
    out += [("corner", float(mi), float(1 - d)) for mi, d in zip(m, one_less)]
    out += [("large", float(mi), float(e))
            for mi, e in zip(rng.uniform(-1e6, 1e6, 200), rng.uniform(0, 1, 200))]
    return out


def solve(m, e):
    """E in [-pi, pi] with E - e sin E = M (mod 2 pi), exactly."""
    m, e = mp.mpf(m), mp.mpf(e)
    two_pi = 2 * mp.pi
    r = m - two_pi * mp.floor((m + mp.pi) / two_pi)
    if r == 0:
        return mp.mpf(0)
    sign = 1 if r > 0 else -1
    r = abs(r)
    # E - e sin E rises from 0 to pi on [0, pi], so bisect then polish.
    lo, hi = mp.mpf(0), mp.pi
    for _ in range(60):
        mid = (lo + hi) / 2
        if mid - e * mp.sin(mid) < r:
            lo = mid
        else:
            hi = mid
    x = (lo + hi) / 2
    for _ in range(100):
        f = x - e * mp.sin(x) - r
        step = f / (1 - e * mp.cos(x))
        x -= step
        if abs(step) < mp.mpf(10) ** (-mp.mp.dps + 3) * max(abs(x), mp.mpf(10) ** -320):
            break
    return sign * x


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rows = inputs()
    m = np.array([r[1] for r in rows])
    e = np.array([r[2] for r in rows])
    reduced = np.mod(m, 2 * np.pi)
    sin_f_ec, cos_f_ec = exoplanet_core.kepler(reduced, e)
    with open(OUT, "w", newline="\n") as fp:
        fp.write("set,m,e,ea,sin_ea,cos_ea,sin_ta,cos_ta,"
                 "exoplanet_core_sin_ta,exoplanet_core_cos_ta\n")
        for i, (name, mi, ei) in enumerate(rows):
            big_e = solve(mi, ei)
            se, ce = mp.sin(big_e), mp.cos(big_e)
            em = mp.mpf(ei)
            den = 1 - em * ce
            sf = mp.sqrt(1 - em**2) * se / den
            cf = (ce - em) / den
            vals = [big_e, se, ce, sf, cf]
            fp.write(f"{name},{mi!r},{ei!r},"
                     + ",".join(mp.nstr(v, 25) for v in vals) + ","
                     + f"{float(sin_f_ec[i])!r},{float(cos_f_ec[i])!r}\n")
    print("written", OUT, len(rows), "rows")


if __name__ == "__main__":
    main()

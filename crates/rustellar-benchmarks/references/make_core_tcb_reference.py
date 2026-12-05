"""Exact (mpmath, 40 digits) TCB to TDB conversions and back, with
astropy 7.2's (ERFA's tcbtdb and tdbtcb, on two-part Julian dates), for
rustellar-core's tests.

IAU 2006 Resolution B3: TDB = TCB - L_B (JD_TCB - T_0) + TDB_0, with
L_B = 1.550519768e-8, T_0 = 2443144.5003725 (1977 January 1.0 TAI) and
TDB_0 = -6.55e-5 s; the inverse solves it exactly.

For each zero point (offset: 0, 2400000.5, 2450000 and 2455000, as Julian
dates) and 300 seeded times t (float64) spanning Julian dates 2440000 to
2470000, both directions: the exact converted time in the same form, to
25 digits, and astropy's: Time(offset, t, format="jd") on the source
scale, converted, as (jd1 - offset) + jd2.

Writes crates/rustellar-core/tests/reference/tcb_tdb.csv.

Run: python crates/rustellar-benchmarks/references/make_core_tcb_reference.py
"""

import os

import mpmath as mp
import numpy as np
from astropy.time import Time

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
OUT = os.path.join(ROOT, "crates", "rustellar-core", "tests", "reference", "tcb_tdb.csv")

mp.mp.dps = 40

L_B = mp.mpf("1.550519768e-8")
T0 = mp.mpf("2443144.5") + mp.mpf("32.184") / 86400
TDB0 = mp.mpf("-6.55e-5") / 86400


def tcb_to_tdb(jd):
    return jd - L_B * (jd - T0) + TDB0


def tdb_to_tcb(jd):
    return T0 + (jd - TDB0 - T0) / (1 - L_B)


def main():
    rng = np.random.default_rng(25)
    with open(OUT, "w", newline="\n") as fp:
        fp.write("direction,offset,t,exact,astropy\n")
        for offset in [0.0, 2400000.5, 2450000.0, 2455000.0]:
            jds = rng.uniform(2440000.0, 2470000.0, 300)
            for jd in jds:
                t = float(jd - offset)
                for direction, exact, scale, target in [
                    ("tcb_to_tdb", tcb_to_tdb, "tcb", "tdb"),
                    ("tdb_to_tcb", tdb_to_tcb, "tdb", "tcb"),
                ]:
                    want = exact(mp.mpf(offset) + mp.mpf(t)) - mp.mpf(offset)
                    got = getattr(Time(offset, t, format="jd", scale=scale), target)
                    theirs = (got.jd1 - offset) + got.jd2
                    fp.write(f"{direction},{offset!r},{t!r},{mp.nstr(want, 25)},{theirs!r}\n")
    print("written", OUT)


if __name__ == "__main__":
    main()

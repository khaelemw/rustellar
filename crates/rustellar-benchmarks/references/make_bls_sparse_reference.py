"""Write exact reference values for the exact BLS method on sparse light curves.

Sparse light curves: a few tens of points over about 2000 days, taken in
short visits (one to three points an hour or two apart) weeks apart, some
with a box transit added. For each curve, at several periods, the best box
of any duration from `shortest` to `longest` and any mid-transit time,
among the boxes holding at least `min_in_transit` points and showing a dip,
by the fall in chi-squared from a flat line (Kovacs, Zucker & Mazeh 2002).

How it is computed, independently of the crate's two-pointer search over
running totals: every time and flux is taken as the exact rational value of
its double. The phases (t - t0) mod P are exact. A box is the open interval
(a, b) of phase, b - a its duration. The points it holds depend only on
which gap between neighbouring phases a falls in and which b falls in, so
every pair of gaps is tried (O(N^2) pairs), kept if some a and b in them
are between `shortest` and `longest` apart, and the points strictly between
counted directly. Each set's chi-squared fall is computed from its
definition, sum w (x - mean)^2 for the flat line less the same about the
in-transit and out-of-transit means, in exact rationals, and rounded to the
nearest double once.

Writes, under crates/rustellar-bls/tests/reference/:

    sparse_points.csv  case, time, flux, flux_err
    sparse_power.csv   case, period, shortest, longest, min_in_transit,
                       delta_chi2 (empty if no box qualifies), n_in

Run from the repository root:

    python crates/rustellar-benchmarks/references/make_bls_sparse_reference.py
"""

import random
from fractions import Fraction
from pathlib import Path

OUT = Path(__file__).resolve().parents[3] / "crates" / "rustellar-bls" / "tests" / "reference"


def sparse_times(rng, baseline=2000.0):
    """Visits every 20 to 80 days, each of 1 to 3 points 0.074 days apart."""
    times, t = [], rng.uniform(0.0, 30.0)
    while t < baseline:
        for k in range(rng.choice([1, 1, 2, 2, 3])):
            times.append(t + 0.074 * k + rng.uniform(0.0, 0.002))
        t += rng.uniform(20.0, 80.0)
    return times


def make_case(rng, name, transit):
    """A sparse light curve, with a box transit (period, duration, depth,
    mid-transit time) or none."""
    times = sparse_times(rng)
    errs = [1e-3 * (1.0 + rng.random()) for _ in times]
    flux = [1.0 + rng.gauss(0.0, e) for e in errs]
    if transit is not None:
        period, duration, depth, t0 = transit
        for k, t in enumerate(times):
            phase = (t - t0 + 0.5 * period) % period - 0.5 * period
            if abs(phase) < 0.5 * duration:
                flux[k] -= depth
    return name, times, flux, errs


def best_box(times, flux, errs, period, shortest, longest, min_points):
    """The largest chi-squared fall over every box, as described above, and
    the number of points it holds; (None, 0) if no box qualifies."""
    t = [Fraction(x) for x in times]
    x = [Fraction(v) for v in flux]
    w = [1 / Fraction(e) ** 2 for e in errs]
    p, lo, hi = Fraction(period), Fraction(shortest), Fraction(longest)
    n = len(t)
    phase = [(tk - t[0]) % p for tk in t]
    order = sorted(range(n), key=lambda k: phase[k])
    ph = [phase[k] for k in order]
    # Phases unwrapped over two orbits, so a box may cross phase 0.
    ext = ph + [v + p for v in ph] + [ph[0] + 2 * p]
    big_w = sum(w)
    mean = sum(wk * xk for wk, xk in zip(w, x)) / big_w
    flat = sum(wk * (xk - mean) ** 2 for wk, xk in zip(w, x))
    best, best_n, seen = None, 0, set()
    for i in range(n):
        # a in the gap (ext[i-1], ext[i]) (the gap before the first point
        # wraps round from the last).
        a_low = ext[i - 1] if i > 0 else ph[-1] - p
        a_high = ext[i]
        if not a_low < a_high:
            continue
        for j in range(i + 1, i + n):
            # b in the gap (ext[j-1], ext[j]): the box holds points i..j-1.
            b_low, b_high = ext[j - 1], ext[j]
            if not b_low < b_high:
                continue
            # Some a, b in the open gaps with lo <= b - a <= hi?
            if not (b_low - a_high < hi and b_high - a_low > lo):
                continue
            members = frozenset(order[k % n] for k in range(i, j))
            if len(members) < min_points or len(members) == n or members in seen:
                continue
            seen.add(members)
            w_in = sum(w[k] for k in members)
            w_out = big_w - w_in
            m_in = sum(w[k] * x[k] for k in members) / w_in
            m_out = (sum(w[k] * x[k] for k in range(n)) - m_in * w_in) / w_out
            if not m_in < m_out:
                continue  # no dip
            box = sum(w[k] * (x[k] - (m_in if k in members else m_out)) ** 2 for k in range(n))
            fall = flat - box
            if best is None or fall > best:
                best, best_n = fall, len(members)
    return best, best_n


def main():
    rng = random.Random(20261204)
    cases = [
        make_case(rng, "noise_a", None),
        make_case(rng, "noise_b", None),
        make_case(rng, "transit_a", (3.217, 0.18, 0.01, 101.3)),
        make_case(rng, "transit_b", (1.4871, 0.11, 0.006, 55.0)),
        make_case(rng, "transit_c", (7.93, 0.25, 0.02, 400.0)),
        make_case(rng, "deep_short", (0.9137, 0.08, 0.03, 12.0)),
    ]
    rows = []
    for name, times, flux, errs in cases:
        periods = [round(rng.uniform(0.5, 40.0), 6) for _ in range(5)]
        true = {"transit_a": 3.217, "transit_b": 1.4871, "transit_c": 7.93,
                "deep_short": 0.9137}.get(name)
        if true is not None:
            periods += [true, true * (1 + 1e-5), 2 * true]
        for period in periods:
            for shortest, longest in [(0.05, 0.3), (0.15, 0.15)]:
                for min_points in [1, 3]:
                    fall, n_in = best_box(times, flux, errs, period, shortest, longest, min_points)
                    rows.append((name, period, shortest, longest, min_points,
                                 "" if fall is None else repr(float(fall)), n_in))
        print(name, len(times), "points", flush=True)

    with open(OUT / "sparse_points.csv", "w", newline="\n") as f:
        f.write("# Sparse light curves (make_bls_sparse_reference.py)\n")
        f.write("case,time,flux,flux_err\n")
        for name, times, flux, errs in cases:
            for t, x, e in zip(times, flux, errs):
                f.write(f"{name},{t!r},{x!r},{e!r}\n")
    with open(OUT / "sparse_power.csv", "w", newline="\n") as f:
        f.write("# Best box by exact rational arithmetic (make_bls_sparse_reference.py)\n")
        f.write("case,period,shortest,longest,min_in_transit,delta_chi2,n_in\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")
    print(len(rows), "rows")


if __name__ == "__main__":
    main()

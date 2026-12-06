"""Exact (mpmath, 40 digits) spectral windows and their peaks for
rustellar-vet's sampling-alias tests.

The window of times t_k (float64, as the tests read them) at frequency f
is |sum_k exp(2 pi i f t_k)|^2 / n^2. Cases (seeded):

- nightly: three points a night (0, 0.05 and 0.11 days in) for 40 nights;
- ground: 60 nights of 24 points five minutes apart, each night starting
  0.3 days in plus up to 0.02 days of jitter, at BJD-sized times;
- sparse: 140 points in pairs 0.074 days apart, the pairs 3 to 40 days
  apart at random, each pair's start on a 0.25-day pattern plus 0.01 days
  of jitter;
- even: 500 times 0.02 days apart.

For each case: the window at 400 frequencies evenly from 0 to 5 per day
and at 0.001-per-day steps either side of each peak; and the peaks: every
local maximum of the window on a grid of a fifth of 1 / T up to the
case's maximum frequency, after the first minimum, of power at least
0.05, refined to the zero of the derivative at 40 digits (mpmath's
findroot from the grid point), strongest first.

Writes crates/rustellar-vet/tests/reference/window_points.csv,
window_values.csv and window_peaks.csv.

Run: python crates/rustellar-benchmarks/references/make_vet_window_reference.py
"""

import os

import mpmath as mp
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
OUT = os.path.join(ROOT, "crates", "rustellar-vet", "tests", "reference")

mp.mp.dps = 40


def cases():
    rng = np.random.default_rng(20261205)
    nightly = np.array([d + h for d in range(40) for h in (0.0, 0.05, 0.11)])
    ground = []
    for d in range(60):
        start = 2459000.0 + d + 0.3 + 0.02 * rng.random()
        ground.extend(start + i / 288.0 for i in range(24))
    sparse = []
    t = 0.0
    while len(sparse) < 140:
        t += 3.0 + 37.0 * rng.random()
        start = 0.25 * np.floor(t / 0.25) + 0.01 * rng.random()
        sparse.extend([start, start + 0.074])
    even = 0.02 * np.arange(500)
    return [
        ("nightly", nightly, 3.5),
        ("ground", np.array(ground), 3.5),
        ("sparse", np.array(sparse), 9.0),
        ("even", even, 60.0),
    ]


def sums(ts, f):
    re = mp.fsum(mp.cos(2 * mp.pi * f * t) for t in ts)
    im = mp.fsum(mp.sin(2 * mp.pi * f * t) for t in ts)
    return re, im


def window(ts, f):
    re, im = sums(ts, f)
    return (re**2 + im**2) / len(ts) ** 2


def slope(ts, f):
    re, im = sums(ts, f)
    dre = mp.fsum(-2 * mp.pi * t * mp.sin(2 * mp.pi * f * t) for t in ts)
    dim = mp.fsum(2 * mp.pi * t * mp.cos(2 * mp.pi * f * t) for t in ts)
    return 2 * (re * dre + im * dim) / len(ts) ** 2


def peaks(t, fmax):
    """The window's peaks above 0.05, exactly, strongest first."""
    tc = t - (t[0] + 0.5 * (t[-1] - t[0]))
    span = t[-1] - t[0]
    step = 1.0 / (5.0 * span)
    grid = np.arange(int(np.floor(fmax / step)) + 1) * step
    z = np.exp(2j * np.pi * np.outer(grid, tc))
    w = np.abs(z.sum(axis=1)) ** 2 / len(t) ** 2
    k0 = next(k for k in range(1, len(w)) if w[k] <= w[k - 1] and (k + 1 >= len(w) or w[k] <= w[k + 1]))
    ts = [mp.mpf(float(v)) for v in t]
    out = []
    for k in range(k0 + 1, len(w) - 1):
        if w[k] > w[k - 1] and w[k] >= w[k + 1] and w[k] >= 0.025:
            f = mp.findroot(lambda x: slope(ts, x), (mp.mpf(grid[k - 1]), mp.mpf(grid[k + 1])), solver="anderson")
            p = window(ts, f)
            if p >= 0.05 and f <= fmax:
                out.append((f, p))
    out.sort(key=lambda x: -x[1])
    return out


def main():
    with open(os.path.join(OUT, "window_points.csv"), "w", newline="\n") as fp:
        fp.write("case,time\n")
        for name, t, _ in cases():
            for v in t:
                fp.write(f"{name},{float(v)!r}\n")
    with open(os.path.join(OUT, "window_values.csv"), "w", newline="\n") as vp, open(
        os.path.join(OUT, "window_peaks.csv"), "w", newline="\n"
    ) as pp:
        vp.write("case,frequency,window\n")
        pp.write("case,max_frequency,frequency,power\n")
        for name, t, fmax in cases():
            ts = [mp.mpf(float(v)) for v in t]
            found = peaks(t, fmax)
            freqs = [float(f) for f in np.linspace(0.0, 5.0, 400)]
            for f, _ in found:
                freqs.extend(float(f) + 0.001 * j for j in (-2, -1, 1, 2))
            for f in freqs:
                vp.write(f"{name},{f!r},{mp.nstr(window(ts, mp.mpf(f)), 25)}\n")
            for f, p in found:
                pp.write(f"{name},{fmax!r},{mp.nstr(f, 25)},{mp.nstr(p, 25)}\n")
            print(name, len(found), "peaks", flush=True)


if __name__ == "__main__":
    main()

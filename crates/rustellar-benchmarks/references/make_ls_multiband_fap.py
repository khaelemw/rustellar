"""Exact (mpmath, 40 digits) false-alarm probabilities and levels of the
multiband Lomb-Scargle periodogram's highest peak, for rustellar-ls's
tests. Uses the bands of make_ls_multiband_reference.py (read from its
points file), plus "large": three bands of 20,000 even times 0.01 days
apart, band b 0.003 b days later, unit errors.

Shared sinusoid: Baluev (2008, Table 1 and equations 5 and 6) with each
band's offset in the reference fit, so N_H = N - B and N_K = N - B - 2
with a floating mean (N and N - 2 without), and the effective number of
frequencies f_max sqrt(4 pi var(t)) from the weighted variance of all the
times about their weighted mean.

Independent sinusoids (each band its own; floating mean: N_K = N - 3 B,
without: N - 2 B): at one frequency the standard power is
Beta(B, N_K / 2), so the single-frequency probability is the regularised
incomplete beta function's upper tail at the standard-equivalent power
(z, z / (1 + z), 1 - e^-z for standard, model, log), and the PSD's is the
regularised upper incomplete gamma function Q(B, z). Naive: 1 - (1 -
p1)^(f_max T), T the whole span. Baluev and Davies are for one sinusoid.

The maximum frequency is the case's grid's highest (from the powers
file); 5 per day for "large". For each case, mean (floating, zero), model,
normalisation, method and probability p: the exact level z, z rounded to
float64, and the exact probability at that float z.

Writes crates/rustellar-ls/tests/reference/ls_multiband_fap.csv.

Run: python crates/rustellar-benchmarks/references/make_ls_multiband_fap.py
"""

import os
from collections import OrderedDict

import mpmath as mp

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
REF = os.path.join(ROOT, "crates", "rustellar-ls", "tests", "reference")

mp.mp.dps = 40

NORMS = ["standard", "model", "log", "psd"]
PS = ["0.5", "1e-2", "1e-6", "1e-15", "1e-40"]


def cases():
    """Each case's bands (lists of (t, dy), each the float64 the tests read) and
    maximum frequency."""
    bands = OrderedDict()
    with open(os.path.join(REF, "ls_multiband_points.csv")) as fp:
        next(fp)
        for line in fp:
            case, band, t, _y, dy = line.strip().split(",")
            bands.setdefault(case, OrderedDict()).setdefault(band, []).append((t, dy))
    grids = {}
    with open(os.path.join(REF, "ls_multiband_powers.csv")) as fp:
        next(fp)
        for line in fp:
            f = line.strip().split(",")
            if f[1] == "floating" and f[2] == "shared":
                f0, df, _ = grids.get(f[0], (f[3], f[4], 0))
                grids[f[0]] = (f0, df, grids.get(f[0], (0, 0, 0))[2] + 1)
    out = []
    for case, bs in bands.items():
        f0, df, nf = grids[case]
        fmax = mp.mpf(f0) + mp.mpf(df) * (nf - 1)
        out.append((case, [[(mp.mpf(float(t)), mp.mpf(float(dy))) for t, dy in b] for b in bs.values()], fmax))
    large = [[(mp.mpf(i) / 100 + mp.mpf(3) * b / 1000, mp.mpf(1)) for i in range(20000)] for b in range(3)]
    out.append(("large", large, mp.mpf(5)))
    return out


class Null:
    def __init__(self, bands, fmax, mean, model, norm, method):
        n = sum(len(b) for b in bands)
        count = len(bands)
        offset = count if mean == "floating" else 0
        self.sinusoids = count if model == "independent" else 1
        self.nh = mp.mpf(n - offset)
        self.nk = mp.mpf(n - offset - 2 * self.sinusoids)
        pts = [p for b in bands for p in b]
        w = [1 / dy**2 for _, dy in pts]
        ts = [t for t, _ in pts]
        sw = mp.fsum(w)
        mt = mp.fsum(a * b for a, b in zip(w, ts)) / sw
        var = mp.fsum(a * (b - mt) ** 2 for a, b in zip(w, ts)) / sw
        self.w = fmax * mp.sqrt(4 * mp.pi * var)
        self.indep = fmax * (max(ts) - min(ts))
        self.norm, self.method = norm, method

    def gamma(self, m):
        return mp.sqrt(2 / m) * mp.gamma(m / 2) / mp.gamma((m - 1) / 2)

    def single(self, z):
        nk, b = self.nk, self.sinusoids
        if self.norm == "psd":
            return mp.gammainc(b, z, mp.inf, regularized=True)
        # The upper tail of Beta(B, N_K / 2) at x is I_(1 - x)(N_K / 2, B),
        # from 0: mpmath forms the tail from x to 1 as one less the lower
        # part, which cancels to 0 below about 1e-40.
        if self.norm == "standard":
            y = 1 - z
        elif self.norm == "model":
            y = 1 / (1 + z)
        else:
            y = mp.exp(-z)
        return mp.betainc(nk / 2, b, 0, y, regularized=True)

    def tau(self, z):
        nh, nk, w = self.nh, self.nk, self.w
        if self.norm == "standard":
            return self.gamma(nh) * w * (1 - z) ** ((nk - 1) / 2) * mp.sqrt(nh * z / 2)
        if self.norm == "model":
            return self.gamma(nk) * w * (1 + z) ** (-nk / 2) * mp.sqrt(nk * z / 2)
        if self.norm == "log":
            return self.gamma(nk) * w * mp.exp(-z * (nk - mp.mpf(0.5)) / 2) * mp.sqrt(nk * mp.sinh(z / 2))
        return w * mp.exp(-z) * mp.sqrt(z)

    def fap(self, z):
        z = mp.mpf(z)
        if z <= 0:
            return mp.mpf(1)
        if self.norm == "standard" and z >= 1:
            return mp.mpf(0)
        s = self.single(z)
        if self.method == "single":
            return s
        if self.method == "naive":
            return -mp.expm1(self.indep * mp.log1p(-s))
        tau = self.tau(z)
        if self.method == "davies":
            return min(s + tau, mp.mpf(1))
        return -mp.expm1(-tau) + s * mp.exp(-tau)

    def level(self, p):
        p = mp.mpf(p)
        lo = mp.mpf(0)
        hi = mp.mpf(1) if self.norm == "standard" else mp.mpf(1)
        if self.norm != "standard":
            while self.fap(hi) >= p:
                hi *= 2
        # Bisection in the logarithm of the probability, to the working
        # precision.
        for _ in range(300):
            mid = (lo + hi) / 2
            if self.fap(mid) >= p:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2


def main():
    path = os.path.join(REF, "ls_multiband_fap.csv")
    with open(path, "w", newline="\n") as fp:
        fp.write("case,mean,model,normalization,method,fmax,p,z_exact,z,fap_exact\n")
        for name, bands, fmax in cases():
            for mean in ["floating", "zero"]:
                for model in ["shared", "independent"]:
                    needed = 3 if mean == "floating" else 2
                    if model == "independent" and min(len(b) for b in bands) < needed:
                        continue
                    methods = ["baluev", "davies", "naive", "single"] if model == "shared" else ["naive", "single"]
                    for norm in NORMS:
                        for method in methods:
                            null = Null(bands, fmax, mean, model, norm, method)
                            for p in PS:
                                z_exact = null.level(p)
                                z = float(z_exact)
                                fap = null.fap(z)
                                fp.write(
                                    f"{name},{mean},{model},{norm},{method},{float(fmax)!r},{p},"
                                    f"{mp.nstr(z_exact, 25)},{z!r},{mp.nstr(fap, 25)}\n"
                                )
            print(name, flush=True)


if __name__ == "__main__":
    main()

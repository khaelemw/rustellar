"""Write reference values for rustellar-bls's generalised extreme-value fit.

1. Samples drawn from known GEV distributions (scipy.stats.genextreme,
   seeded; scipy's shape c is minus ours), each fitted by maximum
   likelihood with scipy's `genextreme.fit`, then polished with
   scipy.optimize.minimize (Nelder-Mead, tight tolerances) from that fit.
   The test asks that rustellar-bls's fit reach a negative log-likelihood
   no higher than the better of the two.
2. Exceedances P(max > z) = 1 - exp(-t), t = (1 + xi (z - mu) / sigma)^(-1/xi),
   at 50 digits with mpmath, far into the tail.

Writes, under crates/rustellar-bls/tests/reference/:

    gev_samples.csv  case, value
    gev_fits.csv     case, n, true location, scale, shape, fitted location,
                     scale, shape, negative log-likelihood
    gev_tail.csv     location, scale, shape, z, exceedance

Run from the repository root:

    python crates/rustellar-benchmarks/references/make_bls_gev_reference.py
"""

from pathlib import Path

import mpmath
import numpy as np
from scipy import optimize, stats

OUT = Path(__file__).resolve().parents[3] / "crates" / "rustellar-bls" / "tests" / "reference"

CASES = [  # name, n, location, scale, shape (ours: positive is heavy-tailed)
    ("gumbel_200", 200, 30.0, 4.0, 0.0),
    ("heavy_500", 500, 25.0, 3.0, 0.15),
    ("bounded_500", 500, 40.0, 5.0, -0.2),
    ("small_100", 100, 1e-6, 2e-7, 0.05),
]


def nll(params, x):
    mu, log_sigma, xi = params
    sigma = np.exp(log_sigma)
    z = (x - mu) / sigma
    if abs(xi) < 1e-9:
        return len(x) * log_sigma + np.sum(z + np.exp(-z))
    base = 1 + xi * z
    if np.any(base <= 0):
        return np.inf
    return len(x) * log_sigma + np.sum((1 + 1 / xi) * np.log(base) + base ** (-1 / xi))


def main():
    samples, fits = [], []
    for k, (name, n, mu, sigma, xi) in enumerate(CASES):
        x = stats.genextreme.rvs(-xi, loc=mu, scale=sigma, size=n, random_state=np.random.default_rng(100 + k))
        c, loc, scale = stats.genextreme.fit(x)
        start = np.array([loc, np.log(scale), -c])
        best = (start, nll(start, x))
        res = optimize.minimize(nll, start, args=(x,), method="Nelder-Mead",
                                options={"xatol": 1e-12, "fatol": 1e-13, "maxiter": 20000, "maxfev": 40000})
        if res.fun < best[1]:
            best = (res.x, res.fun)
        p, f = best
        samples += [(name, v) for v in x]
        fits.append((name, n, mu, sigma, xi, p[0], np.exp(p[1]), p[2], f))

    tails = []
    mpmath.mp.dps = 50
    for mu, sigma, xi in [(0.0, 1.0, 0.0), (30.0, 4.0, 0.15), (40.0, 5.0, -0.2), (1e-6, 2e-7, 0.05)]:
        for k in [-1.0, 0.0, 1.0, 3.0, 8.0, 20.0, 40.0]:
            z = mu + k * sigma
            x = (mpmath.mpf(z) - mu) / sigma
            if xi == 0.0:
                t = mpmath.exp(-x)
            else:
                base = 1 + mpmath.mpf(xi) * x
                if base <= 0:
                    continue
                t = base ** (-1 / mpmath.mpf(xi))
            tails.append((mu, sigma, xi, z, float(-mpmath.expm1(-t))))

    with open(OUT / "gev_samples.csv", "w", newline="\n") as f:
        f.write("# GEV samples (make_bls_gev_reference.py)\ncase,value\n")
        for name, v in samples:
            f.write(f"{name},{float(v)!r}\n")
    with open(OUT / "gev_fits.csv", "w", newline="\n") as f:
        f.write("# scipy genextreme.fit, polished (make_bls_gev_reference.py)\n")
        f.write("case,n,location,scale,shape,fit_location,fit_scale,fit_shape,nll\n")
        for r in fits:
            f.write(",".join(r[0:1] + tuple(repr(float(v)) if not isinstance(v, int) else str(v) for v in r[1:])) + "\n")
    with open(OUT / "gev_tail.csv", "w", newline="\n") as f:
        f.write("# P(max > z) at 50 digits (make_bls_gev_reference.py)\nlocation,scale,shape,z,exceedance\n")
        for r in tails:
            f.write(",".join(repr(float(v)) for v in r) + "\n")
    print(len(samples), "samples", len(fits), "fits", len(tails), "tail points")


if __name__ == "__main__":
    main()

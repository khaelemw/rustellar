"""Joint transit fits of several light curves by batman 2.5.1 and
PyTransit 2.6.18 with scipy 1.17.1's least_squares, for rustellar-fit's
joint-fit reference test.

Each case is one transit seen in several light curves. The orbit (t0, P,
a/R*, b) is shared, and the radius ratio k too unless the case gives each
light curve its own; the limb darkening (u1, u2) and the baseline are each
light curve's own. Each light curve: the truth's flux by batman
(instantaneous, or the mean over each exposure by the midpoint rule of
Kipping 2010, batman evaluated at the samples and averaged here), plus
Gaussian noise from SplitMix64 (Steele, Lea & Flood 2014) and Box-Muller,
seeded per light curve.

Every method fits every parameter but the case's fixed ones from the
case's start, residuals (baseline * model - flux) / err of every light
curve end to end, x_scale='jac':

- batman, scipy 'lm' (MINPACK), 2-point Jacobian;
- batman, scipy 'trf', 3-point;
- batman, scipy 'trf', 3-point, tolerances 1e-15;
- PyTransit (QuadraticModel, exact), 'trf', 3-point.

Long cadence: batman with supersample_factor and exp_time, PyTransit with
nsamples and exptimes, as a user would.

Records per method and light curve: its eight parameters, the joint
chi-squared by the method's own model, model evaluations, seconds,
scipy's status, and standard errors from the final Jacobian,
(J^T J)^-1.

Writes crates/rustellar-fit/tests/reference/joint_cases.csv,
joint_points.csv and joint_methods.csv.

Run: python crates/rustellar-benchmarks/references/make_fit_joint_reference.py
"""

import math
import os
import time

import batman
import numpy as np
from pytransit import QuadraticModel
from scipy.optimize import least_squares

OUT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "..", "crates", "rustellar-fit", "tests", "reference",
)

NAMES = ["t0", "P", "k", "a_rs", "b", "u1", "u2", "baseline"]
ORBIT = ["t0", "P", "a_rs", "b"]


class SplitMix64:
    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def uniform(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z ^= z >> 31
        return ((z >> 11) + 1) / float(1 << 53)

    def normal(self):
        u, v = self.uniform(), self.uniform()
        return math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * v)


# A light curve: truth, start (each the eight parameters; the orbit's
# start is the first light curve's), (first time, step, points), sigma,
# noise seed (None: noiseless), exposure (days, samples) or None, fixed
# parameters (of its own).
ORBIT_TRUTH = [1.3, 3.0, None, 10.0, 0.3]
ORBIT_START = [1.302, 3.0005, None, 9.0, 0.4]


def light_curve(k, u, base, k_start, u_start, base_start, grid, sigma, seed,
                exposure=None, fixed=()):
    truth = ORBIT_TRUTH[:2] + [k] + ORBIT_TRUTH[3:] + list(u) + [base]
    start = ORBIT_START[:2] + [k_start] + ORBIT_START[3:] + list(u_start) + [base_start]
    return truth, start, grid, sigma, seed, exposure, list(fixed)


# name, whether k is each light curve's own, light curves
CASES = [
    ("two_bands_noiseless", False, [
        light_curve(0.1, (0.6, 0.2), 1.0, 0.105, (0.5, 0.2), 1.0,
                    (1.1, 2.0 / 1440.0, 288), 1e-3, None),
        light_curve(0.1, (0.3, 0.25), 0.998, 0.105, (0.4, 0.2), 1.0,
                    (10.1, 2.0 / 1440.0, 288), 1.5e-3, None),
    ]),
    ("two_bands", False, [
        light_curve(0.1, (0.6, 0.2), 1.0, 0.105, (0.5, 0.2), 1.0,
                    (1.1, 2.0 / 1440.0, 288), 1e-3, 11),
        light_curve(0.1, (0.3, 0.25), 0.998, 0.105, (0.4, 0.2), 1.0,
                    (10.1, 2.0 / 1440.0, 288), 1.5e-3, 12),
    ]),
    ("mixed_cadence", False, [
        light_curve(0.1, (0.4, 0.25), 1.0, 0.09, (0.3, 0.2), 1.0,
                    (1.1, 2.0 / 1440.0, 288), 5e-4, 21),
        light_curve(0.1, (0.4, 0.25), 1.0005, 0.09, (0.4, 0.25), 1.0,
                    (0.0, 30.0 / 1440.0, 1440), 5e-4, 22, (30.0 / 1440.0, 15), ("u1", "u2")),
    ]),
    ("separate_k", True, [
        light_curve(0.100, (0.6, 0.2), 1.0, 0.105, (0.5, 0.2), 1.0,
                    (1.1, 2.0 / 1440.0, 288), 3e-4, 31),
        light_curve(0.103, (0.45, 0.25), 1.0, 0.105, (0.4, 0.2), 1.0,
                    (4.1, 2.0 / 1440.0, 288), 3e-4, 32),
        light_curve(0.097, (0.3, 0.25), 1.0, 0.105, (0.3, 0.2), 1.0,
                    (7.1, 2.0 / 1440.0, 288), 3e-4, 33),
    ]),
]


def batman_params(x):
    t0, per, k, a, b, u1, u2, _ = x
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a = t0, per, k, a
    p.inc = math.degrees(math.acos(max(-1.0, min(1.0, b / a))))
    p.ecc, p.w = 0.0, 90.0
    p.limb_dark, p.u = "quadratic", [u1, u2]
    return p


def times(first, step, n):
    return np.array([first + step * i for i in range(n)])


def truth_flux(x, t, exposure):
    """The truth's flux by batman, averaged by the midpoint rule."""
    if exposure is None:
        m = batman.TransitModel(batman_params(x), t)
        return x[7] * m.light_curve(batman_params(x))
    duration, samples = exposure
    offsets = [duration * ((2 * i + 1 - samples) / (2 * samples)) for i in range(samples)]
    total = np.zeros_like(t)
    for dt in offsets:
        m = batman.TransitModel(batman_params(x), t + dt)
        total += m.light_curve(batman_params(x))
    return x[7] * total / samples


class Batman:
    def __init__(self, t, exposure):
        p = batman_params([1.0, 3.0, 0.1, 10.0, 0.3, 0.4, 0.25, 1.0])
        if exposure is None:
            self.m = batman.TransitModel(p, t)
        else:
            self.m = batman.TransitModel(
                p, t, supersample_factor=exposure[1], exp_time=exposure[0])

    def __call__(self, x):
        return x[7] * self.m.light_curve(batman_params(x))


class PyTransit:
    def __init__(self, t, exposure):
        self.m = QuadraticModel()
        if exposure is None:
            self.m.set_data(t)
        else:
            self.m.set_data(t, exptimes=[exposure[0]], nsamples=[exposure[1]])

    def __call__(self, x):
        t0, per, k, a, b, u1, u2, base = x
        inc = math.acos(max(-1.0, min(1.0, b / a)))
        flux = self.m.evaluate(k, [u1, u2], t0, per, a, inc)
        return base * np.asarray(flux, dtype=float).ravel()


METHODS = [
    ("batman lm 2-point", Batman, dict(method="lm", jac="2-point")),
    ("batman trf 3-point", Batman, dict(method="trf", jac="3-point")),
    ("batman trf 3-point tight", Batman,
     dict(method="trf", jac="3-point", ftol=1e-15, xtol=1e-15, gtol=1e-15,
          max_nfev=100000)),
    ("PyTransit trf 3-point", PyTransit, dict(method="trf", jac="3-point")),
]


def layout(separate, curves):
    """The joint parameters: (light curve or None if shared, name), the
    first light curve's in NAMES' order, then each other's own."""
    shared = set(ORBIT) | (set() if separate else {"k"})
    out = []
    for d, (_, _, _, _, _, _, fixed) in enumerate(curves):
        for n in NAMES:
            if n in shared:
                if d == 0:
                    out.append((None, n))
            elif n not in fixed:
                out.append((d, n))
    return out, shared


def fit(models, fluxes, sigmas, curves, separate, options):
    joint, shared = layout(separate, curves)
    starts = [np.array(c[1], dtype=float) for c in curves]
    for d in range(1, len(curves)):
        for n in shared:
            starts[d][NAMES.index(n)] = starts[0][NAMES.index(n)]
    calls = [0]

    def full(y):
        xs = [s.copy() for s in starts]
        for v, (d, n) in zip(y, joint):
            for e in (range(len(xs)) if d is None else [d]):
                xs[e][NAMES.index(n)] = v
        return xs

    def residuals(y):
        calls[0] += 1
        xs = full(y)
        return np.concatenate([(m(x) - f) / s for m, x, f, s in zip(models, xs, fluxes, sigmas)])

    y0 = np.array([starts[0 if d is None else d][NAMES.index(n)] for d, n in joint])
    began = time.perf_counter()
    res = least_squares(residuals, y0, x_scale="jac", **options)
    seconds = time.perf_counter() - began
    chi2 = float(np.sum(residuals(res.x) ** 2))
    try:
        cov = np.linalg.inv(res.jac.T @ res.jac)
        err = np.sqrt(np.abs(np.diag(cov)))
    except np.linalg.LinAlgError:
        err = np.full(len(joint), np.inf)
    errors = [np.zeros(len(NAMES)) for _ in curves]
    for e, (d, n) in zip(err, joint):
        for c in (range(len(curves)) if d is None else [d]):
            errors[c][NAMES.index(n)] = e
    return full(res.x), chi2, calls[0], seconds, res.status, errors


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "joint_cases.csv"), "w", newline="\n") as cases, \
            open(os.path.join(OUT, "joint_points.csv"), "w", newline="\n") as points, \
            open(os.path.join(OUT, "joint_methods.csv"), "w", newline="\n") as methods:
        cases.write("case,separate_k,light_curve,sigma,exposure_days,samples,fixed,"
                    + ",".join("truth_" + n for n in NAMES) + ","
                    + ",".join("start_" + n for n in NAMES) + "\n")
        points.write("case,light_curve,time,flux\n")
        methods.write("case,method,light_curve," + ",".join(NAMES)
                      + ",chi2,evaluations,seconds,status,"
                      + ",".join("err_" + n for n in NAMES) + "\n")
        for name, separate, curves in CASES:
            fluxes, sigmas = [], []
            ts = []
            for d, (truth, start, grid, sigma, seed, exposure, fixed) in enumerate(curves):
                t = times(*grid)
                flux = truth_flux(truth, t, exposure)
                if seed is not None:
                    noise = SplitMix64(seed)
                    flux = flux + sigma * np.array([noise.normal() for _ in t])
                ts.append(t)
                fluxes.append(flux)
                sigmas.append(sigma)
                exp_days, samples = exposure if exposure else (0.0, 1)
                cases.write(f"{name},{int(separate)},{d},{sigma!r},{exp_days!r},{samples},"
                            f"{';'.join(fixed)},"
                            + ",".join(repr(v) for v in truth) + ","
                            + ",".join(repr(v) for v in start) + "\n")
                for ti, fi in zip(t, flux):
                    points.write(f"{name},{d},{float(ti)!r},{float(fi)!r}\n")
            for label, kind, options in METHODS:
                models = [kind(t, c[5]) for t, c in zip(ts, curves)]
                xs, chi2, calls, seconds, status, errors = fit(
                    models, fluxes, sigmas, curves, separate, options)
                for d, (x, err) in enumerate(zip(xs, errors)):
                    methods.write(f"{name},{label},{d},"
                                  + ",".join(repr(float(v)) for v in x)
                                  + f",{chi2!r},{calls},{seconds!r},{status},"
                                  + ",".join(repr(float(v)) for v in err) + "\n")
                print(f"{name:22} {label:26} chi2 {chi2:.10g} calls {calls:6} "
                      f"{seconds:.3f} s status {status}", flush=True)


if __name__ == "__main__":
    main()

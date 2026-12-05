"""Exact (mpmath, 40 digits) multiband Lomb-Scargle powers, peaks and
best-fit sinusoids, with astropy 7.2's LombScargleMultiband beside them,
for rustellar-ls's tests.

Cases (seeded), each a few bands of one star:

- sparse: three bands measured together at about 60 sparse epochs over
  2,000 days (a pair of points a few hours apart every 15 to 60 days),
  the sinusoid's amplitude different in each band, errors 1 to 5 mmag;
- shared: two bands of uneven sampling at BJD-sized times, the same
  sinusoid in both, different zero points and errors;
- shifted: two bands whose sinusoids differ in phase by 2 radians;
- awkward: four bands, one of a single point, one of constant flux, one
  evenly sampled with its Nyquist frequency on the grid;
- few: three bands of three, four and five points.

Models: shared (one sinusoid for every band) and independent (each band
its own), each band with its own offset. Means: floating (each band's
offset fitted), subtracted (each band's weighted mean taken once), zero.

The exact reduction in chi-squared: Gram-Schmidt in the weighted inner
product (raw weights 1 / dy^2) at 40 digits over the model's columns
(each band's indicator with a floating mean; cos and sin of every point
for shared; each band's own cos and sin for independent), dropping a
column whose residual norm is below 1e-30 of sqrt(sum w); the reference
chi-squared about each band's weighted mean (or zero); `independence`
the smallest kept column's norm after orthogonalising over before.

astropy (floating mean only, where its model matches): `flexible` with
nterms_base=1, nterms_band=0 (shared) and nterms_base=0, nterms_band=1
(independent), with its default regularisation (reg_band=1e-6 of the
trace) and with none (reg_base=reg_band=None).

Peaks: for each case, mean and model, the highest peak of the grid's
exact power refined to the zero of the derivative within one grid step
(as make_ls_models.py), the exact power there, and each band's sinusoid

    y_k = offset_k + a cos(2 pi f (t - tc)) + b sin(2 pi f (t - tc))

(a and b the same in every band for shared), tc = first + 0.5 (last -
first) in float64 over all bands, with standard errors from (X^T W X)^-1
and the amplitude's and phase's by first-order propagation. Independent
bands are fitted one by one, each band's terms centred on its own means
(the same fit as with an offset column where that is regular); where a
band's terms are the same at its points (a single point), the
minimum-norm solution, with infinite errors.

Writes, under crates/rustellar-ls/tests/reference/:

    ls_multiband_points.csv  case, band, t, y, dy
    ls_multiband_powers.csv  case, mean, model, f0, df, nf, k, reduction,
                             chi2, chi2_ref, independence, astropy_default,
                             astropy_none
    ls_multiband_models.csv  case, mean, model, band, f_peak, power, offset,
                             cosine, sine, offset_err, amplitude_err,
                             phase_err

Run: python crates/rustellar-benchmarks/references/make_ls_multiband_reference.py
"""

import os
import warnings

import mpmath as mp
import numpy as np
from astropy.timeseries import LombScargleMultiband

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
OUT = os.path.join(ROOT, "crates", "rustellar-ls", "tests", "reference")
mp.mp.dps = 40

MEANS = ["floating", "subtracted", "zero"]
MODELS = ["shared", "independent"]


def cases():
    rng = np.random.default_rng(20261205)
    out = []

    # Sparse: pairs of points every 15 to 60 days over 2,000 days, three
    # bands measured together, amplitudes 1, 1.3 and 0.8 of 0.05.
    epochs = []
    t = rng.uniform(0, 20)
    while t < 2000:
        epochs += [t, t + 0.0737]
        t += rng.uniform(15, 60)
    epochs = np.array(epochs) + 1700.0
    f_true = 1 / 0.6123
    bands = []
    for amp, zero, err in [(1.0, 15.0, 1e-3), (1.3, 15.4, 5e-3), (0.8, 14.5, 4e-3)]:
        tb = epochs + rng.uniform(0, 1e-3, len(epochs))
        dy = err * rng.uniform(0.8, 1.2, len(tb))
        y = zero + 0.05 * amp * np.sin(2 * np.pi * f_true * tb + 0.3) + dy * rng.standard_normal(len(tb))
        bands.append((tb, y, dy))
    out.append(("sparse", bands, (f_true - 2e-4, 2e-6, 200)))

    # Shared: two uneven bands at BJD-sized times, one sinusoid.
    bands = []
    for n, zero, err in [(150, 1.0, 1e-3), (90, 0.97, 3e-3)]:
        tb = np.sort(rng.uniform(0, 40, n)) + 2460123.25
        dy = err * rng.uniform(0.7, 1.3, n)
        y = zero + 4e-3 * np.cos(2 * np.pi * tb / 3.1 - 1.1) + dy * rng.standard_normal(n)
        bands.append((tb, y, dy))
    out.append(("shared", bands, (0.01, 0.004, 150)))

    # Shifted: two bands, the second's phase 2 radians later.
    bands = []
    for n, shift in [(120, 0.0), (110, 2.0)]:
        tb = np.sort(rng.uniform(0, 25, n))
        dy = np.full(n, 2e-3)
        y = 3e-3 * np.sin(2 * np.pi * 0.77 * tb + shift) + dy * rng.standard_normal(n)
        bands.append((tb, y, dy))
    out.append(("shifted", bands, (0.6, 0.002, 160)))

    # Awkward: a single point, constant flux, even sampling (Nyquist 1
    # cycle per day at index 90), and an ordinary band.
    t3 = 0.5 * np.arange(40)
    bands = [
        (np.array([3.3]), np.array([1.02]), np.array([1e-2])),
        (np.sort(rng.uniform(0, 20, 30)), np.full(30, 0.5), np.full(30, 1e-2)),
        (t3, 1 + 1e-2 * rng.standard_normal(40), np.full(40, 1e-2)),
        (np.sort(rng.uniform(0, 20, 50)), 2 + 1e-2 * rng.standard_normal(50), np.full(50, 2e-2)),
    ]
    out.append(("awkward", bands, (0.1, 0.01, 120)))

    # Few: bands of three, four and five points.
    bands = [
        (np.array([0.0, 1.1, 2.9]), np.array([1.0, 1.2, 0.9]), np.array([0.1, 0.1, 0.2])),
        (np.array([0.4, 1.6, 2.2, 3.7]), np.array([2.0, 2.3, 1.8, 2.1]), np.array([0.2, 0.1, 0.1, 0.1])),
        (np.array([0.2, 0.9, 1.4, 3.0, 4.1]), np.array([0.5, 0.7, 0.4, 0.6, 0.45]), np.full(5, 0.15)),
    ]
    out.append(("few", bands, (0.05, 0.05, 80)))
    return out


def columns(bands, f, mean, model):
    """Each column of the model over all points, band after band."""
    n = sum(len(b[0]) for b in bands)
    two_pi_f = 2 * mp.pi * mp.mpf(f)
    cols = []
    starts = np.cumsum([0] + [len(b[0]) for b in bands])
    if mean == "floating":
        for k in range(len(bands)):
            col = [mp.mpf(0)] * n
            for i in range(starts[k], starts[k + 1]):
                col[i] = mp.mpf(1)
            cols.append(col)
    times = [mp.mpf(float(ti)) for b in bands for ti in b[0]]
    cos = [mp.cos(two_pi_f * ti) for ti in times]
    sin = [mp.sin(two_pi_f * ti) for ti in times]
    if model == "shared":
        cols += [cos, sin]
    else:
        for k in range(len(bands)):
            for full in (cos, sin):
                col = [mp.mpf(0)] * n
                for i in range(starts[k], starts[k + 1]):
                    col[i] = full[i]
                cols.append(col)
    return cols


def centred(bands, mean):
    """The weights and the flux, less each band's weighted mean unless zero."""
    w, ys = [], []
    for t, y, dy in bands:
        wb = [1 / mp.mpf(float(e)) ** 2 for e in dy]
        yb = [mp.mpf(float(v)) for v in y]
        if mean != "zero":
            mu = mp.fsum(a * b for a, b in zip(wb, yb)) / mp.fsum(wb)
            yb = [v - mu for v in yb]
        w += wb
        ys += yb
    return w, ys


def exact(bands, f, mean, model):
    w, ys = centred(bands, mean)

    def dot(a, b):
        return mp.fsum(wi * ai * bi for wi, ai, bi in zip(w, a, b))

    chi2_ref = dot(ys, ys)
    scale = mp.sqrt(mp.fsum(w))
    offsets = len(bands) if mean == "floating" else 0
    kept, independence, reduction = [], mp.mpf(1), mp.mpf(0)
    for j, v in enumerate(columns(bands, f, mean, model)):
        before = mp.sqrt(dot(v, v))
        if before == 0:
            continue
        for _ in range(2):
            for q in kept:
                c = dot(v, q)
                v = [a - c * b for a, b in zip(v, q)]
        norm = mp.sqrt(dot(v, v))
        if norm > mp.mpf("1e-30") * scale:
            q = [a / norm for a in v]
            kept.append(q)
            # The offsets' own share is the reference fit's, not the
            # sinusoid's (zero up to rounding: each band is centred).
            if j >= offsets:
                reduction += dot(ys, q) ** 2
                independence = min(independence, norm / before)
    return reduction, chi2_ref, independence


def power(bands, f, mean, model):
    red, ref, _ = exact(bands, f, mean, model)
    return red / ref


def derivative(bands, f, mean, model):
    return mp.diff(lambda x: power(bands, x, mean, model), mp.mpf(f))


def refine(bands, freq, k, mean, model):
    fk = mp.mpf(float(freq[k]))
    g = derivative(bands, fk, mean, model)
    other = k + 1 if g > 0 else k - 1
    if g == 0 or other < 0 or other >= len(freq):
        return fk
    fo = mp.mpf(float(freq[other]))
    go = derivative(bands, fo, mean, model)
    if (g > 0) == (go > 0):
        return fk
    a, b = (fk, fo) if fk < fo else (fo, fk)
    return mp.findroot(lambda x: derivative(bands, x, mean, model), (a, b), solver="anderson")


def band_fit(t, y, dy, f, mean, tc):
    """One band's own sinusoid: its terms centred on its weighted means with
    a floating mean (the offset's share removed), the 2 x 2 normal
    equations solved; where they are singular (the terms the same at the
    band's points), the minimum-norm solution, with infinite errors. The
    same as the joint fit with an offset column wherever that is regular."""
    w = [1 / mp.mpf(float(e)) ** 2 for e in dy]
    ys = [mp.mpf(float(v)) for v in y]
    wsum = mp.fsum(w)
    mu = mp.fsum(a * b for a, b in zip(w, ys)) / wsum if mean != "zero" else mp.mpf(0)
    ys = [v - mu for v in ys]
    two_pi_f = 2 * mp.pi * mp.mpf(f)
    c = [mp.cos(two_pi_f * mp.mpf(float(ti - tc))) for ti in t]
    s = [mp.sin(two_pi_f * mp.mpf(float(ti - tc))) for ti in t]
    cm = sm = mp.mpf(0)
    if mean == "floating":
        cm = mp.fsum(a * b for a, b in zip(w, c)) / wsum
        sm = mp.fsum(a * b for a, b in zip(w, s)) / wsum
        c = [v - cm for v in c]
        s = [v - sm for v in s]

    def dot(a, b):
        return mp.fsum(wi * ai * bi for wi, ai, bi in zip(w, a, b))

    a00, a01, a11 = dot(c, c), dot(c, s), dot(s, s)
    b0, b1 = dot(c, ys), dot(s, ys)
    det = a00 * a11 - a01 * a01
    inf = mp.inf
    if det > mp.mpf("1e-30") * a00 * a11:
        ca, cb = (a11 * b0 - a01 * b1) / det, (a00 * b1 - a01 * b0) / det
        vaa, vab, vbb = a11 / det, -a01 / det, a00 / det
        terms = cm**2 * vaa + 2 * cm * sm * vab + sm**2 * vbb
        amp2 = ca**2 + cb**2
        if amp2 == 0:
            # No sinusoid at all (a band of constant flux): the first-order
            # errors of amplitude and phase are 0 / 0.
            amp_err = phase_err = mp.nan
        else:
            var_amp = (ca**2 * vaa + cb**2 * vbb + 2 * ca * cb * vab) / amp2
            var_phase = (cb**2 * vaa + ca**2 * vbb - 2 * ca * cb * vab) / amp2**2
            amp_err, phase_err = mp.sqrt(var_amp), mp.sqrt(var_phase)
    else:
        trace = a00 + a11
        if trace > 0:
            x, yv = (a00, a01) if a00 >= a11 else (a01, a11)
            norm = mp.hypot(x, yv)
            x, yv = x / norm, yv / norm
            along = (x * b0 + yv * b1) / trace
            ca, cb = along * x, along * yv
        else:
            ca = cb = mp.mpf(0)
        terms, amp_err, phase_err = inf, inf, inf
    if mean == "floating":
        left = mp.fsum(a * b for a, b in zip(w, ys)) / wsum
        offset, offset_err = mu + left - ca * cm - cb * sm, mp.sqrt(1 / wsum + terms)
    elif mean == "subtracted":
        offset, offset_err = mu, mp.sqrt(1 / wsum)
    else:
        offset, offset_err = mp.mpf(0), mp.mpf(0)
    return offset, ca, cb, offset_err, amp_err, phase_err


def sinusoids(bands, f, mean, model, tc):
    """Each band's offset, cosine and sine, and their standard errors."""
    if model == "independent":
        return [band_fit(t, y, dy, f, mean, tc) for t, y, dy in bands]
    w, ys = centred(bands, mean)
    means = []
    for t, y, dy in bands:
        wb = [1 / mp.mpf(float(e)) ** 2 for e in dy]
        yb = [mp.mpf(float(v)) for v in y]
        means.append(mp.fsum(a * b for a, b in zip(wb, yb)) / mp.fsum(wb) if mean != "zero" else mp.mpf(0))
    shifted = [(b[0] - tc, b[1], b[2]) for b in bands]
    # The times less tc in float64 (as rustellar-ls), then exact.
    cols = columns(shifted, f, mean, model)
    m = len(cols)
    a = mp.matrix(m, m)
    rhs = mp.matrix(m, 1)
    for i in range(m):
        rhs[i] = mp.fsum(wi * ci * yi for wi, ci, yi in zip(w, cols[i], ys))
        for j in range(m):
            a[i, j] = mp.fsum(wi * ci * cj for wi, ci, cj in zip(w, cols[i], cols[j]))
    cov = a**-1
    x = cov * rhs
    nb = len(bands)
    off = nb if mean == "floating" else 0
    out = []
    for k in range(nb):
        if mean == "floating":
            offset, var_offset = means[k] + x[k], cov[k, k]
        elif mean == "subtracted":
            wsum = mp.fsum(1 / mp.mpf(float(e)) ** 2 for e in bands[k][2])
            offset, var_offset = means[k], 1 / wsum
        else:
            offset, var_offset = mp.mpf(0), mp.mpf(0)
        ca, cb = x[off], x[off + 1]
        vaa, vbb, vab = cov[off, off], cov[off + 1, off + 1], cov[off, off + 1]
        amp2 = ca**2 + cb**2
        var_amp = (ca**2 * vaa + cb**2 * vbb + 2 * ca * cb * vab) / amp2
        var_phase = (cb**2 * vaa + ca**2 * vbb - 2 * ca * cb * vab) / amp2**2
        out.append((offset, ca, cb, mp.sqrt(var_offset), mp.sqrt(var_amp), mp.sqrt(var_phase)))
    return out


def astropy_power(bands, freq, model, regularised):
    t = np.concatenate([b[0] for b in bands])
    y = np.concatenate([b[1] for b in bands])
    dy = np.concatenate([b[2] for b in bands])
    labels = np.concatenate([np.full(len(b[0]), k) for k, b in enumerate(bands)])
    nterms = dict(nterms_base=1, nterms_band=0) if model == "shared" else dict(nterms_base=0, nterms_band=1)
    reg = {} if regularised else dict(reg_base=None, reg_band=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ls = LombScargleMultiband(t, y, labels, dy, **nterms, **reg)
            return np.asarray(ls.power(freq, method="flexible"), float)
        except Exception:  # noqa: BLE001 (a singular system: no power)
            return np.full(len(freq), np.nan)


def peak(p):
    n = len(p)
    found = [k for k in range(n) if (k == 0 or p[k] > p[k - 1]) and (k == n - 1 or p[k] >= p[k + 1])]
    return max(found, key=lambda k: p[k])


def num(x):
    return repr(float(x))


def main():
    os.makedirs(OUT, exist_ok=True)
    all_cases = cases()
    with open(os.path.join(OUT, "ls_multiband_points.csv"), "w", newline="\n") as fp:
        fp.write("case,band,t,y,dy\n")
        for name, bands, _ in all_cases:
            for k, (t, y, dy) in enumerate(bands):
                for row in zip(t, y, dy):
                    fp.write(f"{name},{k}," + ",".join(num(v) for v in row) + "\n")
    powers = open(os.path.join(OUT, "ls_multiband_powers.csv"), "w", newline="\n")
    powers.write("case,mean,model,f0,df,nf,k,reduction,chi2,chi2_ref,independence,astropy_default,astropy_none\n")
    models = open(os.path.join(OUT, "ls_multiband_models.csv"), "w", newline="\n")
    models.write("case,mean,model,band,f_peak,power,offset,cosine,sine,offset_err,amplitude_err,phase_err\n")
    for name, bands, (f0, df, nf) in all_cases:
        freq = f0 + df * np.arange(nf)
        first = min(b[0][0] for b in bands)
        last = max(b[0][-1] for b in bands)
        tc = float(first + 0.5 * (last - first))
        for mean in MEANS:
            for model in MODELS:
                if mean == "floating":
                    ast = [astropy_power(bands, freq, model, r) for r in (True, False)]
                else:
                    ast = [np.full(nf, np.nan)] * 2
                p = []
                for k, f in enumerate(freq):
                    red, ref, ind = exact(bands, f, mean, model)
                    p.append(float(red / ref))
                    powers.write(
                        f"{name},{mean},{model},{num(f0)},{num(df)},{nf},{k},"
                        f"{num(red)},{num(ref - red)},{num(ref)},{num(ind)},"
                        f"{num(ast[0][k])},{num(ast[1][k])}\n"
                    )
                k = peak(p)
                f = refine(bands, freq, k, mean, model)
                pw = power(bands, f, mean, model)
                for band, s in enumerate(sinusoids(bands, f, mean, model, tc)):
                    models.write(
                        f"{name},{mean},{model},{band},{num(f)},{num(pw)},"
                        + ",".join(num(v) for v in s)
                        + "\n"
                    )
                print(name, mean, model, "peak", float(f), flush=True)
    powers.close()
    models.close()


if __name__ == "__main__":
    main()

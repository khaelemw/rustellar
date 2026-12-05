//! The fit where the sinusoid's terms nearly depend on each other, or on
//! the offsets: the terms in double-double, centred twice, and projected
//! by Gram-Schmidt twice, so the power keeps its digits however close the
//! terms come, down to the double-double's own accuracy (about 1e-32).
//!
//! The fit from the normal equations loses about a rounding of the terms
//! over their independence (each term's own rounding, against the small
//! part of it the fit turns on): 3e-14 of the power at an independence of
//! 0.015, as three points with three parameters give. Here every
//! cancellation happens in double-double, and what is rounded to `f64`
//! is already the small part, so it keeps its own digits.

use crate::periodogram::Fit;
use crate::sums::{Dd, Sum, dd_add, dd_scale, phase_dd, split};
use crate::{LombScargle, Mean};

/// The squared independence below which a fit is made here: the normal
/// equations' error is then above about 2e-15 of the power.
const ILL: f64 = 1e-2;

/// A term whose norm after projection is at most this fraction of its
/// norm before is dropped: the terms depend on each other to the
/// double-double's accuracy (about 1e-32), so what is left is noise.
const DROP: f64 = 1e-30;

/// Whether the fit from the normal equations' sums `cc`, `cs`, `ss` (of
/// the centred terms) is too poorly conditioned, with `oc` and `os` the
/// offsets' shares of the raw terms' norms (`sum w_b mean_b^2` over the
/// bands with a floating mean, else 0): the sine nearly along the cosine,
/// or either nearly constant in each band.
pub(crate) fn ill(cc: f64, cs: f64, ss: f64, oc: f64, os: f64) -> bool {
    cc * ss - cs * cs <= ILL * cc * ss || cc < ILL * (cc + oc) || ss < ILL * (ss + os)
}

/// The fit of one sinusoid to every band at `f`, each band with its own
/// offset as its [`Mean`] says (one band: the single-band fit): the
/// reduction in chi-squared and, if `residual`, the chi-squared left
/// (else 0), in the bands' scaled weights, which must be on one scale.
pub(crate) fn fit(bands: &[&LombScargle], f: f64, residual: bool) -> Fit {
    let f_halves = split(f);
    let floating = bands[0].mean == Mean::Floating;
    let (mut raw_c, mut raw_s) = (Sum::default(), Sum::default());
    let mut terms: Vec<(Vec<Dd>, Vec<Dd>)> = Vec::with_capacity(bands.len());
    for band in bands {
        let (mut c, mut s): (Vec<Dd>, Vec<Dd>) = band
            .time
            .iter()
            .zip(&band.halves)
            .zip(&band.time_lo)
            .map(|((&t, &th), &tl)| phase_dd(f, f_halves, t, th, tl))
            .unzip();
        for ((ci, si), &w) in c.iter().zip(&s).zip(&band.weight) {
            raw_c.add(w * ci.0 * ci.0);
            raw_s.add(w * si.0 * si.0);
        }
        if floating {
            centre_dd(&mut c, &band.weight);
            centre_dd(&mut s, &band.weight);
        }
        terms.push((c, s));
    }
    let (raw_c, raw_s) = (raw_c.value(), raw_s.value());
    // The cosine, if it is not constant in each band to the kernels'
    // accuracy, then the sine less its projection on it: the projection
    // in double-double, so the small difference keeps its digits.
    let mut columns: Vec<Vec<Vec<f64>>> = Vec::with_capacity(2);
    let cosine: Vec<Vec<f64>> = terms
        .iter()
        .map(|(c, _)| c.iter().map(|x| x.0 + x.1).collect())
        .collect();
    let c_norm = norm(&cosine, bands);
    let keep_cosine = c_norm > DROP * DROP * raw_c;
    let k = if keep_cosine {
        dot(
            &cosine,
            &terms
                .iter()
                .map(|(_, s)| s.iter().map(|x| x.0 + x.1).collect())
                .collect::<Vec<Vec<f64>>>(),
            bands,
        ) / c_norm
    } else {
        0.0
    };
    let mut sine: Vec<Vec<f64>> = terms
        .iter()
        .map(|(c, s)| {
            c.iter()
                .zip(s)
                .map(|(&ci, &si)| {
                    let d = dd_add(si, dd_scale(ci, -k));
                    d.0 + d.1
                })
                .collect()
        })
        .collect();
    if keep_cosine {
        // Once more, in f64: what is left of the cosine in the sine is
        // already small.
        let k2 = dot(&cosine, &sine, bands) / c_norm;
        for (s, c) in sine.iter_mut().zip(&cosine) {
            for (si, &ci) in s.iter_mut().zip(c) {
                *si -= k2 * ci;
            }
        }
        if floating {
            for (s, band) in sine.iter_mut().zip(bands) {
                centre(s, &band.weight);
            }
        }
        columns.push(cosine);
    }
    if norm(&sine, bands) > DROP * DROP * raw_s {
        columns.push(sine);
    }
    // The fall in chi-squared along each orthogonal column, and what is
    // left.
    let mut reduction = Sum::default();
    let mut coefficients = Vec::with_capacity(columns.len());
    for column in &columns {
        let mut along = Sum::default();
        for (q, band) in column.iter().zip(bands) {
            for ((&qi, &w), &y) in q.iter().zip(&band.weight).zip(&band.flux) {
                along.add(w * qi * y);
            }
        }
        let (a, n) = (along.value(), norm(column, bands));
        reduction.add(a * (a / n));
        coefficients.push(a / n);
    }
    let mut chi2 = Sum::default();
    if residual {
        for (b, band) in bands.iter().enumerate() {
            for (i, (&w, &y)) in band.weight.iter().zip(&band.flux).enumerate() {
                let mut r = y;
                for (column, &a) in columns.iter().zip(&coefficients) {
                    r -= a * column[b][i];
                }
                chi2.add(w * r * r);
            }
        }
    }
    Fit {
        reduction: reduction.value().max(0.0),
        chi2: chi2.value(),
    }
}

/// The weighted sum of squares of a column over the bands.
fn norm(column: &[Vec<f64>], bands: &[&LombScargle]) -> f64 {
    dot(column, column, bands)
}

/// The weighted inner product of two columns over the bands.
fn dot(a: &[Vec<f64>], b: &[Vec<f64>], bands: &[&LombScargle]) -> f64 {
    let mut sum = Sum::default();
    for ((x, y), band) in a.iter().zip(b).zip(bands) {
        for ((&xi, &yi), &w) in x.iter().zip(y).zip(&band.weight) {
            sum.add(w * xi * yi);
        }
    }
    sum.value()
}

/// `x` less its weighted mean, twice: the second pass takes out what the
/// first's rounding left, so the result is centred to a rounding of
/// itself, however small.
fn centre_dd(x: &mut [Dd], weight: &[f64]) {
    for _ in 0..2 {
        let (mut wx, mut w) = (Sum::default(), Sum::default());
        for (xi, &wi) in x.iter().zip(weight) {
            wx.add(wi * xi.0);
            wx.add(wi * xi.1);
            w.add(wi);
        }
        let mean = wx.value() / w.value();
        for xi in x.iter_mut() {
            *xi = dd_add(*xi, (-mean, 0.0));
        }
    }
}

/// `x` less its weighted mean, in `f64` (for a column already centred to
/// near a rounding of itself).
fn centre(x: &mut [f64], weight: &[f64]) {
    let (mut wx, mut w) = (Sum::default(), Sum::default());
    for (&xi, &wi) in x.iter().zip(weight) {
        wx.add(wi * xi);
        w.add(wi);
    }
    let mean = wx.value() / w.value();
    for xi in x.iter_mut() {
        *xi -= mean;
    }
}

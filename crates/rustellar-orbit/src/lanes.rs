//! Kepler's equation four mean anomalies at a time, written so the compiler
//! can vectorise it on any target: no calls, a fixed number of steps, and
//! plain arithmetic (a fused multiply-add is a library call where the
//! target lacks one). Danby's starter, two Halley steps with the sine and
//! cosine from their series, then two Halley steps whose sine and cosine
//! follow by rotation. A lane whose residual is then above `TOLERANCE` (near
//! `e = 1`) is solved again by [`Kepler`]: `E` is then within
//! `TOLERANCE / (1 - e cos E)` of the root.

use std::f64::consts::{FRAC_PI_2, PI};

use crate::kepler::Kepler;

/// The largest residual `|E - e sin E - M|` accepted, relative to
/// `max(M, 1)`: about four roundings of `E`.
const TOLERANCE: f64 = 1e-15;

/// `pi / 2` in two parts, for the reduction.
const HALF_PI_HI: f64 = FRAC_PI_2;
const HALF_PI_LO: f64 = 6.123_233_995_736_766e-17;

/// `(-1)^(k + 1) / (2k + 1)!` and `(-1)^(k + 1) / (2k)!` for k from 9 down to
/// 1, as in the scalar solver: `x - sin x` is `x^3` times the first
/// polynomial in `x^2`, `1 - cos x` is `x^2` times the second.
const SIN: [f64; 9] = [
    1.0 / 121_645_100_408_832_000.0,
    -1.0 / 355_687_428_096_000.0,
    1.0 / 1_307_674_368_000.0,
    -1.0 / 6_227_020_800.0,
    1.0 / 39_916_800.0,
    -1.0 / 362_880.0,
    1.0 / 5_040.0,
    -1.0 / 120.0,
    1.0 / 6.0,
];
const COS: [f64; 9] = [
    1.0 / 6_402_373_705_728_000.0,
    -1.0 / 20_922_789_888_000.0,
    1.0 / 87_178_291_200.0,
    -1.0 / 479_001_600.0,
    1.0 / 3_628_800.0,
    -1.0 / 40_320.0,
    1.0 / 720.0,
    -1.0 / 24.0,
    1.0 / 2.0,
];

/// Mean anomalies per block: each step is a loop over a fixed-size block
/// with no calls or branches, which the compiler vectorises.
const BLOCK: usize = 64;

type Block = [f64; BLOCK];

/// `x` rounded to the nearest integer, for `|x| < 2^51`, without a call
/// (rounding is a library call on targets without SSE4.1).
#[inline(always)]
fn round(x: f64) -> f64 {
    const MAGIC: f64 = 6_755_399_441_055_744.0;
    (x + MAGIC) - MAGIC
}

/// `sin x` and `cos x` for `x` in about `[-pi / 4, 5 pi / 4]`: reduced by
/// the nearest multiple of `pi / 2` (0, 1 or 2), then the series (to
/// `x^17` and `x^16`, below 1e-16 for `|r| <= pi / 4`).
#[inline(always)]
fn sin_cos(x: &Block, s: &mut Block, c: &mut Block) {
    for l in 0..BLOCK {
        let k = round(x[l] * (1.0 / FRAC_PI_2)).clamp(0.0, 2.0);
        let r = (x[l] - k * HALF_PI_HI) - k * HALF_PI_LO;
        let r2 = r * r;
        let (mut a, mut b) = (0.0, 0.0);
        for j in 2..9 {
            a = a * r2 + SIN[j];
            b = b * r2 + COS[j];
        }
        let sr = r - a * r * r2;
        let cr = 1.0 - b * r2;
        // Quadrant 0: (sin, cos); 1: (cos, -sin); 2: (-sin, -cos).
        let q1 = if k == 1.0 { 1.0 } else { 0.0 };
        let q2 = if k == 2.0 { 1.0 } else { 0.0 };
        let q0 = 1.0 - q1 - q2;
        s[l] = (q0 - q2) * sr + q1 * cr;
        c[l] = (q0 - q2) * cr - q1 * sr;
    }
}

/// One Halley step on every lane, `big` updated; the corrections in `d`.
#[inline(always)]
fn halley(big: &mut Block, s: &Block, c: &Block, m: &Block, e: f64, d: &mut Block) {
    for l in 0..BLOCK {
        let f = big[l] - e * s[l] - m[l];
        let f1 = 1.0 - e * c[l];
        let f2 = e * s[l];
        d[l] = -f / (f1 - 0.5 * f * f2 / f1);
        big[l] += d[l];
    }
}

/// `cos E` and `sin E` for mean anomalies `m` in `[-pi, pi]`, written to
/// `cos` and `sin`.
pub(crate) fn cos_sin(kepler: &Kepler, m: &[f64], cos: &mut [f64], sin: &mut [f64]) {
    let e = kepler.eccentricity();
    let (mut ma, mut big, mut s, mut c, mut d) = (
        [0.0; BLOCK],
        [0.0; BLOCK],
        [0.0; BLOCK],
        [0.0; BLOCK],
        [0.0; BLOCK],
    );
    for ((m, cos), sin) in m
        .chunks(BLOCK)
        .zip(cos.chunks_mut(BLOCK))
        .zip(sin.chunks_mut(BLOCK))
    {
        let n = m.len();
        ma[..n].copy_from_slice(m);
        ma[n..].fill(0.0);
        for l in 0..BLOCK {
            ma[l] = ma[l].abs();
            big[l] = (ma[l] + 0.85 * e).min(PI);
        }
        sin_cos(&big, &mut s, &mut c);
        for _ in 0..2 {
            halley(&mut big, &s, &c, &ma, e, &mut d);
            sin_cos(&big, &mut s, &mut c);
        }
        for _ in 0..2 {
            halley(&mut big, &s, &c, &ma, e, &mut d);
            for l in 0..BLOCK {
                let d2 = d[l] * d[l];
                let sd = d[l] * (1.0 - d2 / 6.0 * (1.0 - d2 / 20.0 * (1.0 - d2 / 42.0)));
                let cd = 1.0 - d2 / 2.0 * (1.0 - d2 / 12.0 * (1.0 - d2 / 30.0 * (1.0 - d2 / 56.0)));
                let s2 = s[l] * cd + c[l] * sd;
                c[l] = c[l] * cd - s[l] * sd;
                s[l] = s2;
            }
        }
        for l in 0..n {
            let residual = big[l] - e * s[l] - ma[l];
            if residual.abs() <= TOLERANCE * ma[l].max(1.0)
                && (s[l] * s[l] + c[l] * c[l] - 1.0).abs() <= 1e-15
            {
                cos[l] = c[l];
                sin[l] = if m[l] < 0.0 { -s[l] } else { s[l] };
            } else {
                let a = kepler.anomalies(m[l]);
                cos[l] = a.cos_eccentric();
                sin[l] = a.sin_eccentric();
            }
        }
    }
}

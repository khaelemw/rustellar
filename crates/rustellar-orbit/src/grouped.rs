//! The astrometric periodogram for measurements that come in groups close
//! in time: the orbit evaluated once per group, to first order in each
//! measurement's offset from the group's time, and the fall in `chi^2`
//! from per-group sums.
//!
//! With the whitened orbit columns `C = [v x, u x, v y, u y]` (the four
//! Thiele-Innes constants `A, B, F, G`), the background's orthonormal basis
//! `Q` and the background fit's residual `r`, the fall is `b' G^-1 b` with
//! `b = C' r` and `G = C'C - (Q'C)'(Q'C)`. Within a group each row's orbit
//! is `x + x' dt` (and the same for `y`), so every entry of `b`, `C'C` and
//! `Q'C` is a sum over groups of the orbit and its rate times sums made once:
//! `u^2, uv, v^2` with `1, dt, dt^2`; `ur, vr, u q_k, v q_k` with `1, dt`.
//! The error left is second order in `x'' dt^2`. A trial whose Cholesky
//! pivot falls below [`GUARD`] of its diagonal is left to the exact QR.

use crate::kepler::Kepler;
use crate::lm::Householder;

/// Pivots below this fraction of their diagonal send a trial to the exact
/// QR: its columns lie nearly in the background's span, where the normal
/// equations lose digits.
pub(crate) const GUARD: f64 = 1e-8;

/// The most background columns (offsets, motion to the jerk, parallax).
pub(crate) const MAX_P: usize = 9;

/// Per group, with offsets `dt` from its time: `uu, uv, vv` times `1, dt,
/// dt^2` (9), `ur, vr` times `1, dt` (4), then `u q_k, v q_k` times `1, dt`
/// (`4 p`).
fn stride(p: usize) -> usize {
    13 + 4 * p
}

/// Groups per block: the sums of four groups sit together, field by field,
/// so a trial's loop over groups runs four at a time in vector registers.
pub(crate) const LANES: usize = 4;

/// `a b + c`, fused where the target has a fused multiply-add (elsewhere a
/// fused one is a library call, several times slower).
#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(target_feature = "fma") {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// The groups and their sums.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Grouped {
    p: usize,
    /// Each group's time: its rows' times weighted by `u^2 + v^2`; then
    /// padding to a whole block (groups with no rows and zero sums).
    pub(crate) time: Vec<f64>,
    /// Block by block, field by field, lane by lane.
    sums: Vec<f64>,
}

impl Grouped {
    /// The groups of epochs whose times, in time order, are within
    /// `max_gap` of the one before; `rows` are the whitened rows (epoch,
    /// `u`, `v`), `background` the background design's QR with `p` columns,
    /// `y` the whitened measurements.
    pub(crate) fn new(
        time: &[f64],
        rows: &[(usize, f64, f64)],
        background: &Householder,
        p: usize,
        y: &[f64],
        max_gap: f64,
    ) -> Self {
        let m = rows.len();
        let mut order: Vec<usize> = (0..time.len()).collect();
        order.sort_by(|&a, &b| time[a].total_cmp(&time[b]));
        let mut group_of = vec![0; time.len()];
        let mut groups = 0;
        for (k, &i) in order.iter().enumerate() {
            if k > 0 && time[i] - time[order[k - 1]] > max_gap {
                groups += 1;
            }
            group_of[i] = groups;
        }
        let groups = groups + 1;
        // The background's orthonormal basis and the residual, by row.
        let q: Vec<Vec<f64>> = (0..p)
            .map(|k| {
                let mut e = vec![0.0; m];
                e[k] = 1.0;
                background.apply(&mut e);
                e
            })
            .collect();
        let mut r = y.to_vec();
        background.project_out(&mut r);
        let (mut weight, mut weighted) = (vec![0.0; groups], vec![0.0; groups]);
        for &(i, u, v) in rows {
            let w = u.mul_add(u, v * v);
            weight[group_of[i]] += w;
            weighted[group_of[i]] += w * time[i];
        }
        // A group of rows that carry no weight (impossible for valid data)
        // keeps its plain time.
        let mut group_time: Vec<f64> = weighted.iter().zip(&weight).map(|(s, w)| s / w).collect();
        for (k, &i) in order.iter().enumerate() {
            let g = group_of[i];
            if !group_time[g].is_finite() && (k == 0 || group_of[order[k - 1]] != g) {
                group_time[g] = time[i];
            }
        }
        let s = stride(p);
        let blocks = groups.div_ceil(LANES);
        let mut sums = vec![0.0; blocks * s * LANES];
        for (row, &(i, u, v)) in rows.iter().enumerate() {
            let g = group_of[i];
            let dt = time[i] - group_time[g];
            let (block, lane) = (g / LANES, g % LANES);
            let mut add =
                |field: usize, value: f64| sums[(block * s + field) * LANES + lane] += value;
            let rr = r[row];
            for (k, w) in [u * u, u * v, v * v].into_iter().enumerate() {
                add(k, w);
                add(3 + k, w * dt);
                add(6 + k, w * dt * dt);
            }
            add(9, u * rr);
            add(10, v * rr);
            add(11, u * rr * dt);
            add(12, v * rr * dt);
            for (k, qk) in q.iter().enumerate() {
                let base = 13 + 4 * k;
                add(base, u * qk[row]);
                add(base + 1, v * qk[row]);
                add(base + 2, u * qk[row] * dt);
                add(base + 3, v * qk[row] * dt);
            }
        }
        // Padding groups: any time (their sums are zero).
        group_time.resize(blocks * LANES, group_time[groups - 1]);
        Self {
            p,
            time: group_time,
            sums,
        }
    }

    /// Groups, with the padding to a whole block.
    pub(crate) fn len(&self) -> usize {
        self.time.len()
    }

    /// The fall for one trial from each group's eccentric anomaly (`cos E`,
    /// `sin E`, in group order, padding included) for `kepler` at
    /// `period`; `None` where the guard trips.
    pub(crate) fn fall(
        &self,
        kepler: &Kepler,
        period: f64,
        cos: &[f64],
        sin: &[f64],
    ) -> Option<f64> {
        type Lane = [f64; LANES];
        let p = self.p;
        let s = stride(p);
        let rate = std::f64::consts::TAU / period;
        let (e, root) = (kepler.eccentricity(), kepler.root());
        let mut g = [[0.0; LANES]; 10];
        let mut b = [[0.0; LANES]; 4];
        let mut qc = [[[0.0; LANES]; 4]; MAX_P];
        for ((w, cos), sin) in self
            .sums
            .chunks_exact(s * LANES)
            .zip(cos.chunks_exact(LANES))
            .zip(sin.chunks_exact(LANES))
        {
            let at = |f: usize| -> &Lane {
                w[f * LANES..(f + 1) * LANES]
                    .try_into()
                    .unwrap_or(&[0.0; LANES])
            };
            let cos: &Lane = cos.try_into().unwrap_or(&[0.0; LANES]);
            let sin: &Lane = sin.try_into().unwrap_or(&[0.0; LANES]);
            let (mut x, mut y, mut xd, mut yd): (Lane, Lane, Lane, Lane) = Default::default();
            for l in 0..LANES {
                let (c, sn) = (cos[l], sin[l]);
                x[l] = c - e;
                y[l] = root * sn;
                let de = rate / (1.0 - e * c);
                xd[l] = -sn * de;
                yd[l] = root * c * de;
            }
            // Each pair of columns' products, with their moments, against
            // the sums `uu` (0), `uv` (1), `vv` (2).
            let mut pairs = [[0.0; LANES]; 9];
            for l in 0..LANES {
                let (a, ad, c, cd) = (x[l], xd[l], y[l], yd[l]);
                pairs[0][l] = a * a;
                pairs[1][l] = 2.0 * a * ad;
                pairs[2][l] = ad * ad;
                pairs[3][l] = a * c;
                pairs[4][l] = fma(a, cd, ad * c);
                pairs[5][l] = ad * cd;
                pairs[6][l] = c * c;
                pairs[7][l] = 2.0 * c * cd;
                pairs[8][l] = cd * cd;
            }
            // (entry of C'C, pair, weight): A = v x, B = u x, F = v y, G = u y.
            const TERMS: [(usize, usize, usize); 10] = [
                (0, 0, 2),
                (1, 0, 1),
                (2, 3, 2),
                (3, 3, 1),
                (4, 0, 0),
                (5, 3, 1),
                (6, 3, 0),
                (7, 6, 2),
                (8, 6, 1),
                (9, 6, 0),
            ];
            for (entry, pair, weight) in TERMS {
                let (w0, w1, w2) = (at(weight), at(3 + weight), at(6 + weight));
                for l in 0..LANES {
                    let v = fma(
                        pairs[pair][l],
                        w0[l],
                        fma(pairs[pair + 1][l], w1[l], pairs[pair + 2][l] * w2[l]),
                    );
                    g[entry][l] += v;
                }
            }
            let (ur, vr, ur1, vr1) = (at(9), at(10), at(11), at(12));
            for l in 0..LANES {
                b[0][l] = fma(x[l], vr[l], fma(xd[l], vr1[l], b[0][l]));
                b[1][l] = fma(x[l], ur[l], fma(xd[l], ur1[l], b[1][l]));
                b[2][l] = fma(y[l], vr[l], fma(yd[l], vr1[l], b[2][l]));
                b[3][l] = fma(y[l], ur[l], fma(yd[l], ur1[l], b[3][l]));
            }
            for (j, row) in qc.iter_mut().take(p).enumerate() {
                let base = 13 + 4 * j;
                let (qu, qv, qu1, qv1) = (at(base), at(base + 1), at(base + 2), at(base + 3));
                for l in 0..LANES {
                    row[0][l] = fma(x[l], qv[l], fma(xd[l], qv1[l], row[0][l]));
                    row[1][l] = fma(x[l], qu[l], fma(xd[l], qu1[l], row[1][l]));
                    row[2][l] = fma(y[l], qv[l], fma(yd[l], qv1[l], row[2][l]));
                    row[3][l] = fma(y[l], qu[l], fma(yd[l], qu1[l], row[3][l]));
                }
            }
        }
        let total = |v: &Lane| v.iter().sum::<f64>();
        let g: [f64; 10] = std::array::from_fn(|i| total(&g[i]));
        let b: [f64; 4] = std::array::from_fn(|i| total(&b[i]));
        let qc: [[f64; 4]; MAX_P] =
            std::array::from_fn(|j| std::array::from_fn(|i| total(&qc[j][i])));
        cholesky_fall(&g, &b, &qc[..p])
    }
}

/// `b' G^-1 b` with `G = g - qc' qc`, or `None` where a pivot is below
/// [`GUARD`] of its diagonal.
fn cholesky_fall(g: &[f64; 10], b: &[f64; 4], qc: &[[f64; 4]]) -> Option<f64> {
    const INDEX: [[usize; 4]; 4] = [[0, 1, 2, 3], [1, 4, 5, 6], [2, 5, 7, 8], [3, 6, 8, 9]];
    let mut a = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in 0..=i {
            let mut v = g[INDEX[i][j]];
            for row in qc {
                v -= row[i] * row[j];
            }
            a[i][j] = v;
        }
    }
    let mut l = [[0.0f64; 4]; 4];
    let mut z = [0.0f64; 4];
    let mut fall = 0.0;
    for i in 0..4 {
        for j in 0..=i {
            let mut v = a[i][j];
            for (lik, ljk) in l[i].iter().zip(&l[j]).take(j) {
                v = (-lik).mul_add(*ljk, v);
            }
            if i == j {
                // NaN fails too.
                if v.partial_cmp(&(GUARD * a[i][i])) != Some(std::cmp::Ordering::Greater) {
                    return None;
                }
                l[i][i] = v.sqrt();
            } else {
                l[i][j] = v / l[j][j];
            }
        }
        let mut w = b[i];
        for k in 0..i {
            w = (-l[i][k]).mul_add(z[k], w);
        }
        z[i] = w / l[i][i];
        fall = z[i].mul_add(z[i], fall);
    }
    Some(fall)
}

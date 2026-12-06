//! A Levenberg-Marquardt solver for small weighted least-squares problems
//! with analytic Jacobians: QR of the Jacobian, so the conditioning is
//! never squared, and More's (1978) scaling of the damping by the
//! Jacobian's column norms.

/// Weighted residuals `r(x)`, whose squared sum is minimised.
pub(crate) trait Model {
    /// The number of residuals.
    fn len(&self) -> usize;

    /// The residuals at `x` into `r`, and the Jacobian `dr/dx` (column-major,
    /// `len` by `x.len()`) into `jac` if given; `false` where `x` is
    /// outside the model's domain.
    fn evaluate(&self, x: &[f64], r: &mut [f64], jac: Option<&mut [f64]>) -> bool;
}

/// Where the solver stopped.
#[derive(Debug, Clone)]
pub(crate) struct Solution {
    pub x: Vec<f64>,
    pub chi_squared: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// The Gauss-Newton step's size, in standard errors, below which the fit
/// has converged, per unit of the residuals' norm (at least 1): rounding
/// in `Q^T r` is about 1e-16 of that norm times the square root of the
/// points.
const TOLERANCE: f64 = 1e-10;

/// Minimises `sum r(x)^2` from `x0`, which must be in the model's domain,
/// for at most `max_iterations` Jacobians; `None` if it is not.
pub(crate) fn solve<M: Model>(model: &M, x0: &[f64], max_iterations: usize) -> Option<Solution> {
    let (m, n) = (model.len(), x0.len());
    let mut x = x0.to_vec();
    let mut r = vec![0.0; m];
    let mut jac = vec![0.0; m * n];
    if !model.evaluate(&x, &mut r, Some(&mut jac)) {
        return None;
    }
    let mut chi = dot(&r, &r);
    let mut scale = vec![0.0_f64; n];
    let (mut mu, mut nu) = (1e-3, 2.0);
    let mut trial = vec![0.0; n];
    let mut r_trial = vec![0.0; m];
    let mut iterations = 0;
    let mut converged = false;
    while iterations < max_iterations {
        iterations += 1;
        let (big_r, c) = qr(&jac, m, n, &r);
        for (j, d) in scale.iter_mut().enumerate() {
            *d = d.max(dot(&jac[j * m..(j + 1) * m], &jac[j * m..(j + 1) * m]).sqrt());
        }
        let size = chi.sqrt().max(1.0);
        if dot(&c, &c).sqrt() <= TOLERANCE * size {
            converged = true;
            break;
        }
        let mut accepted = false;
        while mu < 1e30 {
            let Some(step) = damped(&big_r, &c, &scale, mu) else {
                mu *= nu;
                nu *= 2.0;
                continue;
            };
            for ((t, &xi), &s) in trial.iter_mut().zip(&x).zip(&step) {
                *t = xi + s;
            }
            // The decrease the linear model predicts: |c|^2 - |c + R s|^2.
            let mut left = 0.0;
            for i in 0..n {
                let mut v = c[i];
                for j in i..n {
                    v = big_r[i * n + j].mul_add(step[j], v);
                }
                left += v * v;
            }
            let predicted = dot(&c, &c) - left;
            if !model.evaluate(&trial, &mut r_trial, None) {
                mu *= nu;
                nu *= 2.0;
                continue;
            }
            let chi_trial = dot(&r_trial, &r_trial);
            let rho = (chi - chi_trial) / predicted;
            // Where the predicted decrease is below what the sum's rounding
            // can show, the ratio is noise: the quadratic model is good
            // there, so a step that leaves the sum no worse than its
            // rounding is taken, and the next Jacobian's test decides.
            let floor = 1e-12 * chi;
            let unresolved = predicted <= floor && chi_trial <= chi + floor;
            if chi_trial.is_finite() && predicted > 0.0 && (rho > 1e-4 || unresolved) {
                let ratio = 2.0f64.mul_add(rho, -1.0);
                mu *= (1.0 / 3.0_f64).max(1.0 - ratio * ratio * ratio);
                nu = 2.0;
                x.copy_from_slice(&trial);
                model.evaluate(&x, &mut r, Some(&mut jac));
                chi = chi_trial;
                accepted = true;
                break;
            }
            mu *= nu;
            nu *= 2.0;
        }
        if !accepted {
            // No step lowers the sum: at the rounding floor.
            converged = true;
            break;
        }
    }
    Some(Solution {
        x,
        chi_squared: chi,
        iterations,
        converged,
    })
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Householder QR of `a` (column-major, `m` by `n`): `R` (row-major `n` by
/// `n`, upper triangular) and the first `n` entries of `Q^T f`.
pub(crate) fn qr(a: &[f64], m: usize, n: usize, f: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut a = a.to_vec();
    let mut f = f.to_vec();
    let mut big_r = vec![0.0; n * n];
    for j in 0..n.min(m) {
        let (head, rest) = a.split_at_mut((j + 1) * m);
        let col = &mut head[j * m..];
        let norm = dot(&col[j..], &col[j..]).sqrt();
        if norm == 0.0 {
            for k in j + 1..n {
                big_r[j * n + k] = rest[(k - j - 1) * m + j];
            }
            continue;
        }
        let alpha = if col[j] > 0.0 { -norm } else { norm };
        col[j] -= alpha;
        let vv = dot(&col[j..], &col[j..]);
        let v = &col[j..];
        for k in j + 1..n {
            let other = &mut rest[(k - j - 1) * m + j..(k - j) * m];
            let t = 2.0 * dot(v, other) / vv;
            for (o, &vi) in other.iter_mut().zip(v) {
                *o -= t * vi;
            }
            big_r[j * n + k] = other[0];
        }
        let t = 2.0 * dot(v, &f[j..]) / vv;
        for (o, &vi) in f[j..].iter_mut().zip(v) {
            *o -= t * vi;
        }
        big_r[j * n + j] = alpha;
    }
    f.truncate(n);
    f.resize(n, 0.0);
    (big_r, f)
}

/// The damped step: `s` minimising `|R s + c|^2 + mu |D s|^2`, from the
/// QR of the stacked `[R; sqrt(mu) D]`; `None` if it is singular.
fn damped(big_r: &[f64], c: &[f64], scale: &[f64], mu: f64) -> Option<Vec<f64>> {
    let n = c.len();
    let m = 2 * n;
    let mut a = vec![0.0; m * n];
    for j in 0..n {
        for i in 0..=j {
            a[j * m + i] = big_r[i * n + j];
        }
        a[j * m + n + j] = mu.sqrt() * scale[j];
    }
    let mut f: Vec<f64> = c.iter().map(|v| -v).collect();
    f.resize(m, 0.0);
    let (s, g) = qr(&a, m, n, &f);
    back_substitute(&s, &g)
}

/// `x` with `S x = g` for `S` upper triangular (row-major); `None` if a
/// pivot is zero or the result is not finite.
fn back_substitute(s: &[f64], g: &[f64]) -> Option<Vec<f64>> {
    let n = g.len();
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut v = g[i];
        for j in i + 1..n {
            v = (-s[i * n + j]).mul_add(x[j], v);
        }
        if s[i * n + i] == 0.0 {
            return None;
        }
        x[i] = v / s[i * n + i];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// `(J^T J)^-1` (row-major) from the Jacobian `jac` (column-major, `m` by
/// `n`), as `R^-1 R^-T` from its QR with the columns scaled to unit norm
/// first, so the conditioning is never squared; `None` where a scaled pivot
/// is below `1e-12` of the largest.
pub(crate) fn covariance(jac: &[f64], m: usize, n: usize) -> Option<Vec<f64>> {
    let norms: Vec<f64> = (0..n)
        .map(|j| dot(&jac[j * m..(j + 1) * m], &jac[j * m..(j + 1) * m]).sqrt())
        .collect();
    if norms.iter().any(|&v| v == 0.0 || !v.is_finite()) {
        return None;
    }
    let mut scaled = jac.to_vec();
    for (j, &d) in norms.iter().enumerate() {
        for v in &mut scaled[j * m..(j + 1) * m] {
            *v /= d;
        }
    }
    let (big_r, _) = qr(&scaled, m, n, &vec![0.0; m]);
    let largest = (0..n).map(|i| big_r[i * n + i].abs()).fold(0.0, f64::max);
    if (0..n).any(|i| big_r[i * n + i].abs() <= 1e-12 * largest) {
        return None;
    }
    // R^-1, upper triangular, column by column.
    let mut inv = vec![0.0; n * n];
    for k in 0..n {
        let mut e = vec![0.0; n];
        e[k] = 1.0;
        let col = back_substitute(&big_r, &e)?;
        for i in 0..n {
            inv[i * n + k] = col[i];
        }
    }
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut v = 0.0;
            for k in i.max(j)..n {
                v = inv[i * n + k].mul_add(inv[j * n + k], v);
            }
            out[i * n + j] = v / (norms[i] * norms[j]);
        }
    }
    Some(out)
}

/// A Householder QR kept as its reflectors, to apply `Q` and `Q^T` to any
/// vector and solve with `R`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Householder {
    m: usize,
    n: usize,
    /// Column-major: each reflector below and on the diagonal, `R` above.
    a: Vec<f64>,
    beta: Vec<f64>,
    diagonal: Vec<f64>,
}

impl Householder {
    /// The QR of `a` (column-major, `m` by `n`, `m >= n`).
    pub(crate) fn new(mut a: Vec<f64>, m: usize, n: usize) -> Self {
        let mut beta = vec![0.0; n];
        let mut diagonal = vec![0.0; n];
        for j in 0..n {
            let (head, rest) = a.split_at_mut((j + 1) * m);
            let v = &mut head[j * m + j..];
            let norm = dot(v, v).sqrt();
            if norm == 0.0 {
                continue;
            }
            let alpha = if v[0] > 0.0 { -norm } else { norm };
            v[0] -= alpha;
            let vv = dot(v, v);
            beta[j] = 2.0 / vv;
            diagonal[j] = alpha;
            let v = &*v;
            for k in j + 1..n {
                let col = &mut rest[(k - j - 1) * m + j..(k - j) * m];
                let t = beta[j] * dot(v, col);
                for (c, &vi) in col.iter_mut().zip(v) {
                    *c -= t * vi;
                }
            }
        }
        Self {
            m,
            n,
            a,
            beta,
            diagonal,
        }
    }

    fn reflect(&self, j: usize, x: &mut [f64]) {
        let v = &self.a[j * self.m + j..(j + 1) * self.m];
        let t = self.beta[j] * dot(v, &x[j..]);
        for (xi, &vi) in x[j..].iter_mut().zip(v) {
            *xi -= t * vi;
        }
    }

    /// `x <- Q^T x`.
    pub(crate) fn apply_transpose(&self, x: &mut [f64]) {
        for j in 0..self.n {
            self.reflect(j, x);
        }
    }

    /// `x <- Q x`.
    pub(crate) fn apply(&self, x: &mut [f64]) {
        for j in (0..self.n).rev() {
            self.reflect(j, x);
        }
    }

    /// `x` with `R x = z[..n]`, or `None` where a pivot is below `1e-13`
    /// of the largest.
    pub(crate) fn solve(&self, z: &[f64]) -> Option<Vec<f64>> {
        let n = self.n;
        let largest = self.diagonal.iter().fold(0.0_f64, |a, d| a.max(d.abs()));
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let d = self.diagonal[i];
            if d.abs() <= 1e-13 * largest || d == 0.0 {
                return None;
            }
            let mut v = z[i];
            for (j, xj) in x.iter().enumerate().skip(i + 1) {
                v = (-self.a[j * self.m + i]).mul_add(*xj, v);
            }
            x[i] = v / d;
        }
        Some(x)
    }

    /// `R`'s `k`-th diagonal entry.
    pub(crate) fn diagonal(&self, k: usize) -> f64 {
        self.diagonal[k]
    }

    /// `x <- (I - Q_1 Q_1^T) x`: `x` less its projection on `A`'s columns.
    pub(crate) fn project_out(&self, x: &mut [f64]) {
        self.apply_transpose(x);
        x[..self.n].fill(0.0);
        self.apply(x);
    }
}

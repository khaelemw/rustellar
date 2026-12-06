// The solver's pieces: QR, the covariance, and a small fit.

use crate::lm::{self, Model, covariance, qr};

#[test]
fn qr_solves_least_squares() {
    // Columns (1, 1, 1, 1) and (0, 1, 2, 3); rhs (1, 3, 5, 7): exact
    // fit 1 + 2t.
    let a = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 2.0, 3.0];
    let f = [1.0, 3.0, 5.0, 7.0];
    let (r, c) = qr(&a, 4, 2, &f);
    // R x = Q^T f.
    let x1 = c[1] / r[3];
    let x0 = (c[0] - r[1] * x1) / r[0];
    assert!((x0 - 1.0).abs() < 1e-14 && (x1 - 2.0).abs() < 1e-14);
    // |R| columns keep the norms.
    assert!((r[0].abs() - 2.0).abs() < 1e-14);
}

#[test]
fn covariance_is_the_normal_inverse() {
    let a = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 2.0, 3.0];
    let c = covariance(&a, 4, 2).expect("regular");
    // J^T J = [[4, 6], [6, 14]], inverse [[14, -6], [-6, 4]] / 20.
    let expect = [0.7, -0.3, -0.3, 0.2];
    for (x, y) in c.iter().zip(expect) {
        assert!((x - y).abs() < 1e-14, "{c:?}");
    }
    // Two equal columns: singular.
    assert!(covariance(&[1.0, 2.0, 1.0, 2.0], 2, 2).is_none());
    assert!(covariance(&[0.0, 0.0, 1.0, 2.0], 2, 2).is_none());
}

/// `y = a exp(b t)`, with the domain `b < 1`.
struct Exponential {
    t: Vec<f64>,
    y: Vec<f64>,
}

impl Model for Exponential {
    fn len(&self) -> usize {
        self.t.len()
    }

    fn evaluate(&self, x: &[f64], r: &mut [f64], jac: Option<&mut [f64]>) -> bool {
        if x[1] >= 1.0 {
            return false;
        }
        let m = self.t.len();
        let mut jac = jac;
        for i in 0..m {
            let e = (x[1] * self.t[i]).exp();
            r[i] = self.y[i] - x[0] * e;
            if let Some(j) = jac.as_deref_mut() {
                j[i] = -e;
                j[m + i] = -x[0] * self.t[i] * e;
            }
        }
        true
    }
}

#[test]
fn a_small_fit_converges() {
    let t: Vec<f64> = (0..20).map(|i| 0.1 * f64::from(i)).collect();
    let y = t.iter().map(|&t| 3.0 * (0.4 * t).exp()).collect();
    let model = Exponential { t, y };
    let s = lm::solve(&model, &[1.0, -0.5], 100).expect("feasible");
    assert!(s.converged);
    assert!(
        (s.x[0] - 3.0).abs() < 1e-12 && (s.x[1] - 0.4).abs() < 1e-12,
        "{:?}",
        s.x
    );
    // Outside the domain from the start: none.
    assert!(lm::solve(&model, &[1.0, 2.0], 100).is_none());
}

#[test]
fn householder_projects_and_solves() {
    use crate::lm::Householder;
    // Columns (1, 1, 1, 1) and (0, 1, 2, 3).
    let a = vec![1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 2.0, 3.0];
    let q = Householder::new(a, 4, 2);
    let mut y = vec![1.0, 3.0, 5.0, 8.0];
    let mut z = y.clone();
    q.apply_transpose(&mut z);
    let x = q.solve(&z).expect("regular");
    // Least squares of (1, 3, 5, 8) on 1 and t: 0.8 + 2.3 t.
    assert!(
        (x[0] - 0.8).abs() < 1e-14 && (x[1] - 2.3).abs() < 1e-14,
        "{x:?}"
    );
    q.project_out(&mut y);
    // The residuals.
    for (a, b) in y.iter().zip([0.2, -0.1, -0.4, 0.3]) {
        assert!((a - b).abs() < 1e-14, "{y:?}");
    }
    // Back by Q: Q^T then Q is the identity.
    let mut w = vec![0.3, -1.0, 2.0, 0.5];
    let keep = w.clone();
    q.apply_transpose(&mut w);
    q.apply(&mut w);
    for (a, b) in w.iter().zip(keep) {
        assert!((a - b).abs() < 1e-15);
    }
}

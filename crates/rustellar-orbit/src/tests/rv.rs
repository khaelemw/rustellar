// The jitter's maximum-likelihood root.

use crate::rv::ml_jitter;

#[test]
fn jitter_by_maximum_likelihood() {
    // Equal errors: s^2 = mean(r^2) - e^2 exactly.
    let r = [3.0, -1.0, 2.0, -4.0];
    let e = [1.0; 4];
    let mean = r.iter().map(|x| x * x).sum::<f64>() / 4.0;
    let s = ml_jitter(&r, &e);
    assert!((s * s - (mean - 1.0)).abs() < 1e-13, "{s}");
    // Residuals within their errors: no jitter.
    assert_eq!(ml_jitter(&[0.1, -0.2], &[1.0, 1.0]), 0.0);
    // Unequal errors: the slope is zero at the root.
    let e = [0.5, 1.0, 2.0, 0.3];
    let s = ml_jitter(&r, &e);
    let slope: f64 = r
        .iter()
        .zip(&e)
        .map(|(r, e)| {
            let v = e * e + s * s;
            r * r / (v * v) - 1.0 / v
        })
        .sum();
    assert!(s > 0.0 && slope.abs() < 1e-14, "{s} {slope}");
}

#[test]
fn the_jacobian_matches_differences() {
    use crate::lm::Model;
    use crate::rv::Problem;
    use crate::{Orbit, RvData, RvFit};
    let orbits = vec![
        Orbit::new(17.5, 48.0, 0.56, -1.8, 5.35).unwrap(),
        Orbit::new(3.1, 10.0, 0.0, 0.0, 1.0).unwrap(),
    ];
    let make = |n: u32, shift: f64| {
        let t: Vec<f64> = (0..n)
            .map(|i| 13.7 * f64::from(i) % 300.0 + shift)
            .collect();
        let v = t.iter().map(|x| (x * 0.1).sin() * 30.0).collect();
        RvData::new(t, v, vec![1.5; n as usize]).unwrap()
    };
    let fit = RvFit::new(vec![make(20, 0.0), make(15, 0.3)], orbits)
        .unwrap()
        .with_trend(100.0);
    let full: Vec<f64> = vec![
        17.5, 48.0, -0.127, -0.545, 5.35, 3.1, 10.0, 0.0, 0.0, 1.0, -16.6, 39.5, 0.01,
    ];
    let free: Vec<usize> = (0..full.len()).collect();
    let problem = Problem::new(&fit, &full, &free, &[0.5, 0.0], 35);
    let n = full.len();
    let mut r = vec![0.0; 35];
    let mut jac = vec![0.0; 35 * n];
    assert!(problem.evaluate(&full, &mut r, Some(&mut jac)));
    for j in 0..n {
        let h = 1e-6 * full[j].abs().max(1e-2);
        let (mut up, mut down) = (full.clone(), full.clone());
        up[j] += h;
        down[j] -= h;
        let (mut ru, mut rd) = (vec![0.0; 35], vec![0.0; 35]);
        assert!(problem.evaluate(&up, &mut ru, None));
        assert!(problem.evaluate(&down, &mut rd, None));
        for i in 0..35 {
            let numeric = (ru[i] - rd[i]) / (2.0 * h);
            let a = jac[j * 35 + i];
            assert!(
                (a - numeric).abs() <= 1e-5 * (1.0 + a.abs()),
                "column {j} row {i}: {a} against {numeric}"
            );
        }
    }
}

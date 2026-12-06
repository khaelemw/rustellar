// The gamma and beta variates' moments.

use crate::rng::Rng;

#[test]
fn gamma_and_beta_moments() {
    let mut rng = Rng::new(3);
    let n = 200_000;
    for a in [0.3, 0.867, 1.0, 3.03, 12.0] {
        let x: Vec<f64> = (0..n).map(|_| rng.gamma(a)).collect();
        let mean = x.iter().sum::<f64>() / f64::from(n);
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / f64::from(n);
        // Mean and variance a; the mean's standard error sqrt(a / n).
        assert!(
            (mean - a).abs() < 5.0 * (a / f64::from(n)).sqrt(),
            "a {a}: mean {mean}"
        );
        assert!((var / a - 1.0).abs() < 0.05, "a {a}: var {var}");
        assert!(x.iter().all(|&v| v > 0.0 && v.is_finite()));
    }
    let (a, b) = (0.867, 3.03);
    let x: Vec<f64> = (0..n).map(|_| rng.beta(a, b)).collect();
    let mean = x.iter().sum::<f64>() / f64::from(n);
    let expect = a / (a + b);
    let var = a * b / ((a + b) * (a + b) * (a + b + 1.0));
    assert!(
        (mean - expect).abs() < 5.0 * (var / f64::from(n)).sqrt(),
        "{mean} {expect}"
    );
    assert!(x.iter().all(|&v| (0.0..1.0).contains(&v)));
}

use crate::rng::Rng;

#[test]
fn normals_have_unit_moments() {
    let mut rng = Rng::new(5);
    let n = 200_000;
    let (mut s, mut s2) = (0.0, 0.0);
    for _ in 0..n {
        let z = rng.normal();
        s += z;
        s2 += z * z;
    }
    let mean = s / f64::from(n);
    let var = s2 / f64::from(n) - mean * mean;
    assert!(mean.abs() < 0.01, "{mean}");
    assert!((var - 1.0).abs() < 0.01, "{var}");
}

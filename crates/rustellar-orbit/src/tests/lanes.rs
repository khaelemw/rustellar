use std::f64::consts::PI;

use crate::kepler::Kepler;
use crate::lanes::cos_sin;

#[test]
fn matches_the_scalar_solver_at_any_eccentricity() {
    // A length that is not a whole number of blocks, the ends of the range
    // and tiny anomalies of both signs.
    let n = 20_011;
    let mut m: Vec<f64> = (0..n)
        .map(|i| PI * (2.0 * f64::from(i) / f64::from(n - 1) - 1.0))
        .collect();
    m.extend([
        0.0,
        1e-300,
        -1e-300,
        1e-12,
        -1e-9,
        1e-4,
        PI,
        -PI,
        PI - 1e-15,
    ]);
    for e in [0.0, 0.1, 0.5, 0.9, 0.95, 0.99, 0.999, 0.999_999] {
        let kepler = Kepler::new(e).unwrap();
        let (mut cos, mut sin) = (vec![0.0; m.len()], vec![0.0; m.len()]);
        cos_sin(&kepler, &m, &mut cos, &mut sin);
        let mut worst = 0.0_f64;
        for (i, &mi) in m.iter().enumerate() {
            let a = kepler.anomalies(mi);
            // An error dE in E moves both by dE; dE is at most the residual
            // over 1 - e cos E.
            let scale = 1.0 - e * a.cos_eccentric();
            worst = worst.max((cos[i] - a.cos_eccentric()).abs() * scale);
            worst = worst.max((sin[i] - a.sin_eccentric()).abs() * scale);
        }
        assert!(worst < 2e-15, "e {e}: {worst:e}");
    }
}

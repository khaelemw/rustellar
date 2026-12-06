// The velocity's analytic derivatives against central differences, at
// every eccentricity from 0 to near 1, and the mean anomaly at conjunction.

use std::f64::consts::{FRAC_PI_2, TAU};

use crate::Orbit;

/// The velocity of `(P, K, e cos w, e sin w, t_c)` at `t`.
fn velocity(x: [f64; 5], t: f64) -> f64 {
    Orbit::from_vector(x[0], x[1], x[2], x[3], x[4])
        .expect("valid")
        .velocity(t)
}

#[test]
fn partials_match_differences() {
    let cases = [
        // (P, K, e, w, t_c)
        (3.7, 20.0, 0.0, 0.0, 1.0),
        (3.7, 20.0, 1e-9, 2.0, 1.0),
        (12.0, 55.0, 0.3, 1.1, -4.0),
        (12.0, -55.0, 0.6, -2.5, 30.0),
        (100.0, 8.0, 0.9, 0.3, 5.0),
        (40.0, 3.0, 0.97, -1.2, 0.0),
    ];
    for &(p, k, e, w, tc) in &cases {
        let orbit = Orbit::new(p, k, e, w, tc).expect("valid");
        let x = [p, k, orbit.e_cos_omega(), orbit.e_sin_omega(), tc];
        for i in 0..60 {
            let t = tc + 0.37 * p * f64::from(i) - 3.0 * p;
            let q = orbit.partials(t);
            assert!((q.value - orbit.velocity(t)).abs() <= 1e-12 * k.abs());
            let analytic = [q.period, q.semi_amplitude, q.e_cos, q.e_sin, q.conjunction];
            for (j, &a) in analytic.iter().enumerate() {
                // A step of about the cube root of the precision, in each
                // parameter's own scale, and kept off e = 1.
                let scale = [p, k.abs(), 1.0, 1.0, p][j];
                let h = 1e-6
                    * scale
                    * if j == 2 || j == 3 {
                        (1.0 - e).min(0.1)
                    } else {
                        1.0
                    };
                let (mut up, mut down) = (x, x);
                up[j] += h;
                down[j] -= h;
                let numeric = (velocity(up, t) - velocity(down, t)) / (2.0 * h);
                // The differences' error: the step squared times the third
                // derivative, which grows as (1 - e)^-3 or so.
                let size = k.abs() * (1.0 + scale.recip()) / (1.0 - e).powi(3);
                assert!(
                    (a - numeric).abs() <= 1e-6 * size,
                    "e {e} t {t} parameter {j}: {a} against {numeric}"
                );
            }
        }
    }
}

#[test]
fn conjunction_and_periastron() {
    for &(e, w) in &[
        (0.0, 0.7),
        (0.4, 0.7),
        (0.4, -2.9),
        (0.95, 2.0),
        (0.999, -0.2),
    ] {
        let orbit = Orbit::new(5.0, 10.0, e, w, 3.0).expect("valid");
        // f + w = pi / 2 at conjunction.
        let kepler = crate::Kepler::new(e).expect("valid");
        let f = kepler.true_anomaly(orbit.mean_anomaly(3.0));
        let off = crate::kepler::reduce(f + w - FRAC_PI_2);
        assert!(off.abs() < 1e-12, "e {e} w {w}: {off}");
        // Periastron: M = 0 there.
        let tp = orbit.time_of_periastron();
        assert!(orbit.mean_anomaly(tp).abs() < 1e-14);
        assert!(
            (tp - 3.0).abs() <= 2.5,
            "e {e} w {w}: {tp} {}",
            orbit.mean_at_conjunction()
        );
        let back = Orbit::from_periastron(5.0, 10.0, e, w, tp).expect("valid");
        assert!((back.time_of_conjunction() - 3.0).abs() < 1e-14);
        // The mean anomaly at conjunction's derivatives, by differences.
        let (by_e, by_w) = orbit.mean_c_partials();
        let mc = |e: f64, w: f64| {
            Orbit::new(5.0, 10.0, e, w, 0.0)
                .expect("valid")
                .mean_at_conjunction()
        };
        let h = 1e-7 * (1.0 - e).min(0.1);
        if e > h {
            let numeric = (mc(e + h, w) - mc(e - h, w)) / (2.0 * h);
            assert!(
                (by_e - numeric).abs() <= 1e-5 * by_e.abs().max(1.0),
                "e {e}"
            );
        }
        let numeric = (mc(e, w + 1e-7) - mc(e, w - 1e-7)) / 2e-7;
        assert!(
            (by_w - numeric).abs() <= 1e-5 * by_w.abs().max(1.0),
            "e {e}"
        );
    }
}

#[test]
fn whole_periods_cost_nothing() {
    // A time a million periods on: the phase as exact as the inputs.
    let orbit = Orbit::new(0.731, 10.0, 0.2, 1.0, 0.25).expect("valid");
    let t = 0.731f64.mul_add(1e6, 0.25) + 0.1;
    let reference = 0.731f64.mul_add(1e6, 0.25);
    // The exact offset from conjunction t - t_c - 1e6 P, in floating point.
    let d = (t - reference) / 0.731;
    let m = orbit.mean_anomaly(t);
    let near = orbit.mean_anomaly(0.25 + (t - reference));
    assert!((m - near).abs() < 1e-9, "{m} {near}");
    assert!(d.is_finite() && (m - (TAU * d + orbit.mean_at_conjunction())).abs() < 1e-9);
}

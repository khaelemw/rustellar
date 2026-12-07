use std::f64::consts::{PI, TAU};
use std::num::NonZeroUsize;

use crate::{
    AstrometricOrbit, AstrometricParameter, AstrometricPeriodogram, Astrometry, Motion, OrbitError,
};

/// Noiseless positions of `orbit` with an offset, a proper motion and a
/// parallax; with small deterministic perturbations if `noise`.
fn positions(orbit: &AstrometricOrbit, n: usize, noise: f64) -> Astrometry {
    let time: Vec<f64> = (0..n)
        .map(|i| 13.7 * i as f64 + 0.37 * (i * i % 7) as f64)
        .collect();
    let pa: Vec<f64> = time.iter().map(|t| (t / 58.1).sin()).collect();
    let pd: Vec<f64> = time.iter().map(|t| 0.4 * (t / 58.1).cos()).collect();
    let (mut ra, mut dec) = (Vec::new(), Vec::new());
    for (i, &t) in time.iter().enumerate() {
        let (x, y) = orbit.offset(t);
        let wiggle = noise * ((i * 7919 % 113) as f64 / 56.0 - 1.0);
        ra.push(x + 2.0 + 0.003 * (t - 400.0) + 4.0 * pa[i] + wiggle);
        dec.push(y - 1.0 - 0.002 * (t - 400.0) + 4.0 * pd[i] - 0.7 * wiggle);
    }
    let corr: Vec<f64> = (0..n).map(|i| 0.3 * ((i % 5) as f64 / 2.0 - 1.0)).collect();
    Astrometry::positions(time, &ra, &dec, &vec![0.1; n], &vec![0.15; n], Some(&corr))
        .unwrap()
        .with_parallax_factors(pa, pd)
        .unwrap()
}

#[test]
fn campbell_round_trip_at_any_inclination() {
    for &(i, w, node) in &[
        (1.1, 0.7, 2.0),
        (1e-3, 4.0, 0.5),
        (PI - 1e-3, 1.0, 3.0),
        (PI / 2.0, 5.5, 0.1),
    ] {
        let o = AstrometricOrbit::from_campbell(400.0, 0.3, 120.0, 2.5, i, w, node).unwrap();
        let back =
            AstrometricOrbit::from_thiele_innes(400.0, 0.3, 120.0, o.thiele_innes()).unwrap();
        assert!((back.semi_major_axis() - 2.5).abs() < 1e-14, "{i}");
        assert!((back.inclination() - i).abs() < 1e-12, "{i}");
        // The angles are only well defined away from face-on.
        if (0.01..PI - 0.01).contains(&i) {
            assert!((back.argument_of_periastron() - w).abs() < 1e-13, "{i}");
            assert!((back.ascending_node() - node).abs() < 1e-13, "{i}");
        }
    }
    // (w, W) and (w + pi, W + pi) are the same orbit: W comes back in [0, pi).
    let o = AstrometricOrbit::from_campbell(10.0, 0.0, 0.0, 1.0, 0.8, 1.0, 4.0).unwrap();
    assert!((o.ascending_node() - (4.0 - PI)).abs() < 1e-14);
    assert!((o.argument_of_periastron() - (1.0 + PI)).abs() < 1e-14);
}

#[test]
fn fall_in_chi_squared_matches_the_two_fits() {
    let truth = AstrometricOrbit::from_campbell(310.0, 0.4, 77.0, 0.5, 1.0, 2.0, 0.6).unwrap();
    let data = positions(&truth, 70, 0.05);
    let search = AstrometricPeriodogram::new(data)
        .unwrap()
        .with_reference_time(400.0)
        .unwrap()
        .with_eccentricities(vec![0.0, 0.4], 6)
        .unwrap();
    let null = search.chi_squared_null().unwrap();
    let periods = [150.0, 310.0, 523.0];
    let result = search.run(&periods, NonZeroUsize::MIN).unwrap();
    for (k, &p) in periods.iter().enumerate() {
        let fit = search
            .fit(
                p,
                result.eccentricities()[k],
                result.times_of_periastron()[k],
            )
            .unwrap();
        let fall = result.delta_chi_squared()[k];
        assert!(
            (null - fit.chi_squared() - fall).abs() <= 1e-9 * null,
            "{p}: {fall} against {}",
            null - fit.chi_squared()
        );
    }
    assert_eq!(result.best(), 1);
    let power = result.power();
    assert!(power.iter().all(|&v| (0.0..=1.0).contains(&v)));
}

#[test]
fn recovers_the_orbit_without_noise() {
    let truth = AstrometricOrbit::from_campbell(310.0, 0.4, 77.0, 0.5, 1.0, 2.0, 0.6).unwrap();
    let data = positions(&truth, 50, 0.0);
    let search = AstrometricPeriodogram::new(data)
        .unwrap()
        .with_reference_time(400.0)
        .unwrap();
    let fit = search.fit(310.0, 0.4, 77.0).unwrap();
    assert!(fit.chi_squared() < 1e-20, "{}", fit.chi_squared());
    let got = fit.orbit().unwrap().thiele_innes();
    for (g, t) in got.iter().zip(truth.thiele_innes()) {
        assert!((g - t).abs() < 1e-12, "{g} {t}");
    }
    assert!((fit.value(AstrometricParameter::Parallax).unwrap() - 4.0).abs() < 1e-12);
    assert!((fit.value(AstrometricParameter::RaProperMotion).unwrap() - 0.003).abs() < 1e-15);
    assert_eq!(
        fit.value(AstrometricParameter::RaAcceleration),
        Err(OrbitError::Index)
    );
    assert!(fit.standard_error(AstrometricParameter::A).unwrap() > 0.0);
    let background = search.fit_background().unwrap();
    assert!(background.orbit().is_none() && background.campbell_covariance().is_none());
    assert_eq!(background.parameters().len(), 5);
    assert!((background.chi_squared() - search.chi_squared_null().unwrap()).abs() < 1e-9);
}

#[test]
fn along_scan_finds_the_period() {
    let truth = AstrometricOrbit::from_campbell(200.0, 0.0, 10.0, 1.0, 0.6, 0.0, 1.0).unwrap();
    let n = 80;
    let time: Vec<f64> = (0..n).map(|i| 11.3 * f64::from(i)).collect();
    let psi: Vec<f64> = (0..n).map(|i| 0.9 * f64::from(i)).collect();
    let w: Vec<f64> = time
        .iter()
        .zip(&psi)
        .map(|(&t, &s)| {
            let (x, y) = truth.offset(t);
            (x + 0.5 + 0.001 * t) * s.sin() + (y - 0.2) * s.cos()
        })
        .collect();
    let data = Astrometry::along_scan(time, &w, &vec![0.05; 80], &psi).unwrap();
    let search = AstrometricPeriodogram::new(data).unwrap();
    let periods = search.periods(30.0, 3000.0, 4.0).unwrap();
    assert!(periods.windows(2).all(|p| p[0] < p[1]));
    let result = search.run(&periods, NonZeroUsize::MIN).unwrap();
    let best = result.periods()[result.best()];
    // Within half a grid step (P^2 / (4 span) / 2, about 5.6).
    assert!((best - 200.0).abs() < 6.0, "{best}");
    let fit = search.fit(200.0, 0.0, 10.0).unwrap();
    assert!((fit.orbit().unwrap().semi_major_axis() - 1.0).abs() < 1e-10);
    assert!((fit.orbit().unwrap().inclination() - 0.6).abs() < 1e-10);
}

#[test]
fn the_same_on_any_number_of_threads() {
    let truth = AstrometricOrbit::from_campbell(310.0, 0.4, 77.0, 0.5, 1.0, 2.0, 0.6).unwrap();
    let search = AstrometricPeriodogram::new(positions(&truth, 60, 0.05))
        .unwrap()
        .with_motion(Motion::Accelerated)
        .unwrap()
        .with_eccentricities(vec![0.0, 0.3, 0.6], 5)
        .unwrap();
    let periods = search.periods(20.0, 2000.0, 3.0).unwrap();
    let one = search.run(&periods, NonZeroUsize::MIN).unwrap();
    let four = search.run(&periods, NonZeroUsize::new(4).unwrap()).unwrap();
    assert_eq!(one, four);
}

#[test]
fn campbell_covariance_by_finite_differences() {
    let truth = AstrometricOrbit::from_campbell(310.0, 0.4, 77.0, 0.5, 1.0, 2.0, 0.6).unwrap();
    let search = AstrometricPeriodogram::new(positions(&truth, 60, 0.05)).unwrap();
    let fit = search.fit(310.0, 0.4, 77.0).unwrap();
    let cov = fit.campbell_covariance().unwrap();
    // J Sigma J^T with J by central differences.
    let ti = fit.orbit().unwrap().thiele_innes();
    let elements = |c: [f64; 4]| {
        let o = AstrometricOrbit::from_thiele_innes(310.0, 0.4, 77.0, c).unwrap();
        [
            o.semi_major_axis(),
            o.inclination(),
            o.argument_of_periastron(),
            o.ascending_node(),
        ]
    };
    let mut jac = [[0.0; 4]; 4];
    for k in 0..4 {
        let h = 1e-6;
        let (mut up, mut down) = (ti, ti);
        up[k] += h;
        down[k] -= h;
        let (eu, ed) = (elements(up), elements(down));
        for r in 0..4 {
            jac[r][k] = (eu[r] - ed[r]) / (2.0 * h);
        }
    }
    use AstrometricParameter::{A, B, F, G};
    let names = [A, B, F, G];
    for r in 0..4 {
        for c in 0..4 {
            let mut want = 0.0;
            for k in 0..4 {
                for l in 0..4 {
                    want += jac[r][k] * fit.covariance(names[k], names[l]).unwrap() * jac[c][l];
                }
            }
            let got = cov[r * 4 + c];
            assert!(
                (got - want).abs() <= 1e-6 * want.abs().max(1e-12),
                "{r} {c}: {got} {want}"
            );
        }
    }
}

#[test]
fn rejects_bad_input() {
    let t = vec![0.0, 1.0];
    assert_eq!(
        Astrometry::positions(
            t.clone(),
            &[0.0; 2],
            &[0.0; 2],
            &[1.0; 2],
            &[1.0; 2],
            Some(&[0.0, 1.0])
        ),
        Err(OrbitError::Correlation)
    );
    assert_eq!(
        Astrometry::along_scan(t, &[0.0; 2], &[0.0; 2], &[0.0; 2]),
        Err(OrbitError::Errors)
    );
    // A parallax factor that is constant is the offset again.
    let n = 20;
    let time: Vec<f64> = (0..n).map(f64::from).collect();
    let data = Astrometry::positions(time, &[0.0; 20], &[0.0; 20], &[1.0; 20], &[1.0; 20], None)
        .unwrap()
        .with_parallax_factors(vec![1.0; 20], vec![0.0; 20])
        .unwrap();
    let search = AstrometricPeriodogram::new(data).unwrap();
    assert_eq!(search.chi_squared_null(), Err(OrbitError::Degenerate));
    let few = Astrometry::along_scan(vec![0.0, 1.0, 2.0], &[0.0; 3], &[1.0; 3], &[0.0; 3]).unwrap();
    assert_eq!(
        AstrometricPeriodogram::new(few),
        Err(OrbitError::TooFewPoints)
    );
}

/// The marginal log-likelihood against the normal equations written out,
/// for along-scan data and a fixed position: `chi^2` from the residual of
/// the two-parameter fit, and the determinant of `X^T X` directly.
#[test]
fn likelihood_matches_the_normal_equations() {
    let orbit = AstrometricOrbit::from_campbell(90.0, 0.4, 7.0, 2.0, 0.8, 1.3, 0.6).unwrap();
    let n = 40;
    let time: Vec<f64> = (0..n).map(|i| 11.7 * f64::from(i)).collect();
    let psi: Vec<f64> = (0..n).map(|i| 0.37 * f64::from(i * i)).collect();
    let err: Vec<f64> = (0..n).map(|i| 0.1 + 0.01 * f64::from(i % 5)).collect();
    let w: Vec<f64> = (0..n as usize)
        .map(|i| {
            let (s, c) = psi[i].sin_cos();
            let noise = 0.05 * ((i * 7919) % 13) as f64 / 13.0 - 0.025;
            s * 1.5 + c * (-0.7) + noise
        })
        .collect();
    let data = Astrometry::along_scan(time.clone(), &w, &err, &psi).unwrap();
    let likelihood = AstrometricPeriodogram::new(data)
        .unwrap()
        .with_motion(Motion::Static)
        .unwrap()
        .likelihood()
        .unwrap();
    // Whitened design columns (sin psi, cos psi) / err, data (w - orbit) / err.
    let (mut a11, mut a12, mut a22, mut b1, mut b2, mut yy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let mut log_w = 0.0;
    for i in 0..n as usize {
        let (s, c) = psi[i].sin_cos();
        let (ra, dec) = orbit.offset(time[i]);
        let (x1, x2) = (s / err[i], c / err[i]);
        let y = (w[i] - (s * ra + c * dec)) / err[i];
        a11 += x1 * x1;
        a12 += x1 * x2;
        a22 += x2 * x2;
        b1 += x1 * y;
        b2 += x2 * y;
        yy += y * y;
        log_w -= err[i].ln();
    }
    let det = a11 * a22 - a12 * a12;
    let chi2 = yy - (a22 * b1 * b1 - 2.0 * a12 * b1 * b2 + a11 * b2 * b2) / det;
    let expected = -0.5 * chi2 - 0.5 * f64::from(n - 2) * TAU.ln() + log_w - 0.5 * det.ln();
    assert!((likelihood.chi_squared(&orbit) - chi2).abs() < 1e-10 * chi2);
    assert!((likelihood.log_likelihood(&orbit) - expected).abs() < 1e-10 * expected.abs());
}

/// Along-scan measurements in groups of nine a few seconds apart, the
/// groups days apart at irregular times, of an eccentric orbit with a
/// proper motion, a parallax and deterministic noise.
fn grouped_along_scan(orbit: &AstrometricOrbit, groups: usize) -> Astrometry {
    let (mut time, mut w, mut psi, mut pa, mut pd) = (vec![], vec![], vec![], vec![], vec![]);
    for g in 0..groups {
        let start = 31.0 * g as f64 + 9.0 * ((g * g % 11) as f64 / 11.0);
        let angle = 2.3 * g as f64;
        for k in 0..9 {
            let t = start + 5e-5 * k as f64;
            let (x, y) = orbit.offset(t);
            let (fa, fd) = ((t / 58.1).sin(), 0.4 * (t / 58.1).cos());
            let wiggle = 0.03 * (((g * 9 + k) * 7919 % 113) as f64 / 56.0 - 1.0);
            let (s, c) = (angle + 1e-6 * k as f64).sin_cos();
            let ra = x + 1.5 + 0.004 * (t - 900.0) + 3.0 * fa;
            let dec = y - 0.5 - 0.002 * (t - 900.0) + 3.0 * fd;
            time.push(t);
            w.push(ra * s + dec * c + wiggle);
            psi.push(angle + 1e-6 * k as f64);
            pa.push(fa);
            pd.push(fd);
        }
    }
    let n = time.len();
    let error: Vec<f64> = (0..n)
        .map(|i| 0.1 + 0.05 * ((i % 9) as f64 / 8.0))
        .collect();
    Astrometry::along_scan(time, &w, &error, &psi)
        .unwrap()
        .with_parallax_factors(pa, pd)
        .unwrap()
}

/// The largest relative difference in the per-period best fall, and the
/// periods whose best trial differs.
fn against_exact(search: &AstrometricPeriodogram, periods: &[f64], gap: f64) -> (f64, usize, bool) {
    let exact = search.run(periods, NonZeroUsize::MIN).unwrap();
    let grouped = search
        .clone()
        .with_groups(gap)
        .unwrap()
        .run(periods, NonZeroUsize::MIN)
        .unwrap();
    let worst = exact
        .delta_chi_squared()
        .iter()
        .zip(grouped.delta_chi_squared())
        .map(|(a, b)| (a - b).abs() / a.max(1.0))
        .fold(0.0, f64::max);
    let moved = (0..periods.len())
        .filter(|&i| {
            exact.eccentricities()[i] != grouped.eccentricities()[i]
                || exact.times_of_periastron()[i] != grouped.times_of_periastron()[i]
        })
        .count();
    (worst, moved, exact.best() == grouped.best())
}

#[test]
fn grouped_scan_matches_the_exact_one() {
    let truth = AstrometricOrbit::from_campbell(300.0, 0.6, 40.0, 0.8, 1.1, 2.0, 0.7).unwrap();
    for motion in [Motion::Static, Motion::Linear, Motion::Accelerated] {
        let search = AstrometricPeriodogram::new(grouped_along_scan(&truth, 60))
            .unwrap()
            .with_motion(motion)
            .unwrap()
            .with_eccentricities(vec![0.0, 0.3, 0.6, 0.9], 8)
            .unwrap();
        let periods = search.periods(10.0, 3000.0, 3.0).unwrap();
        let (worst, moved, same) = against_exact(&search, &periods, 0.01);
        // The second-order error of the orbit within a group: largest at
        // the shortest periods.
        assert!(worst < 1e-5, "{motion:?}: {worst:e}");
        assert_eq!(moved, 0, "{motion:?}");
        assert!(same, "{motion:?}");
    }
}

#[test]
fn groups_of_one_epoch_are_exact_but_for_rounding() {
    // Two-dimensional positions with correlated errors (two rows per
    // epoch): with no gap every epoch is its own group, so only the normal
    // equations' rounding is left.
    let truth = AstrometricOrbit::from_campbell(310.0, 0.4, 77.0, 0.5, 1.0, 2.0, 0.6).unwrap();
    let search = AstrometricPeriodogram::new(positions(&truth, 60, 0.05))
        .unwrap()
        .with_motion(Motion::Accelerated)
        .unwrap()
        .with_eccentricities(vec![0.0, 0.3, 0.6], 5)
        .unwrap();
    let periods = search.periods(20.0, 2000.0, 3.0).unwrap();
    let (worst, moved, same) = against_exact(&search, &periods, 0.0);
    assert!(worst < 1e-9, "{worst:e}");
    assert_eq!(moved, 0);
    assert!(same);
}

#[test]
fn grouped_scan_is_the_same_on_any_number_of_threads() {
    let truth = AstrometricOrbit::from_campbell(300.0, 0.6, 40.0, 0.8, 1.1, 2.0, 0.7).unwrap();
    let search = AstrometricPeriodogram::new(grouped_along_scan(&truth, 40))
        .unwrap()
        .with_eccentricities(vec![0.0, 0.5], 6)
        .unwrap()
        .with_groups(0.01)
        .unwrap();
    let periods = search.periods(10.0, 2000.0, 3.0).unwrap();
    let one = search.run(&periods, NonZeroUsize::MIN).unwrap();
    let four = search.run(&periods, NonZeroUsize::new(4).unwrap()).unwrap();
    assert_eq!(one, four);
}

#[test]
fn grouped_scan_finds_the_orbit() {
    let truth = AstrometricOrbit::from_campbell(300.0, 0.6, 40.0, 0.8, 1.1, 2.0, 0.7).unwrap();
    let search = AstrometricPeriodogram::new(grouped_along_scan(&truth, 60))
        .unwrap()
        .with_eccentricities(vec![0.0, 0.3, 0.6, 0.9], 8)
        .unwrap()
        .with_groups(0.01)
        .unwrap();
    let periods = search.periods(10.0, 3000.0, 3.0).unwrap();
    let result = search.run(&periods, NonZeroUsize::MIN).unwrap();
    let best = result.periods()[result.best()];
    assert!((best - 300.0).abs() < 15.0, "{best}");
    assert!((result.eccentricities()[result.best()] - 0.6).abs() < 0.31);
}

#[test]
fn rejects_a_bad_gap() {
    let truth = AstrometricOrbit::from_campbell(300.0, 0.6, 40.0, 0.8, 1.1, 2.0, 0.7).unwrap();
    let search = AstrometricPeriodogram::new(grouped_along_scan(&truth, 10)).unwrap();
    for gap in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            search.clone().with_groups(gap).unwrap_err(),
            OrbitError::NotFinite
        );
    }
}

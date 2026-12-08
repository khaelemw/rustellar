use std::f64::consts::{PI, TAU};
use std::num::NonZeroUsize;

use crate::{
    AstrometricOrbit, AstrometricParameter, AstrometricPeriodogram, Astrometry, JitterEstimate,
    Motion, OrbitError,
};

/// The inputs of [`positions`].
struct PositionInputs {
    time: Vec<f64>,
    ra: Vec<f64>,
    dec: Vec<f64>,
    ra_error: Vec<f64>,
    dec_error: Vec<f64>,
    correlation: Vec<f64>,
    pa: Vec<f64>,
    pd: Vec<f64>,
}

fn position_inputs(orbit: &AstrometricOrbit, n: usize, noise: f64) -> PositionInputs {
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
    let correlation: Vec<f64> = (0..n).map(|i| 0.3 * ((i % 5) as f64 / 2.0 - 1.0)).collect();
    PositionInputs {
        time,
        ra,
        dec,
        ra_error: vec![0.1; n],
        dec_error: vec![0.15; n],
        correlation,
        pa,
        pd,
    }
}

/// Noiseless positions of `orbit` with an offset, a proper motion and a
/// parallax; with small deterministic perturbations if `noise`.
fn positions(orbit: &AstrometricOrbit, n: usize, noise: f64) -> Astrometry {
    let p = position_inputs(orbit, n, noise);
    Astrometry::positions(
        p.time,
        &p.ra,
        &p.dec,
        &p.ra_error,
        &p.dec_error,
        Some(&p.correlation),
    )
    .unwrap()
    .with_parallax_factors(p.pa, p.pd)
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
    grouped_along_scan_of(std::slice::from_ref(orbit), groups)
}

/// As [`grouped_along_scan`] with the sum of `orbits`.
fn grouped_along_scan_of(orbits: &[AstrometricOrbit], groups: usize) -> Astrometry {
    let (mut time, mut w, mut psi, mut pa, mut pd) = (vec![], vec![], vec![], vec![], vec![]);
    for g in 0..groups {
        let start = 31.0 * g as f64 + 9.0 * ((g * g % 11) as f64 / 11.0);
        let angle = 2.3 * g as f64;
        for k in 0..9 {
            let t = start + 5e-5 * k as f64;
            let (x, y) = orbits[1..].iter().fold(orbits[0].offset(t), |(x, y), o| {
                let (dx, dy) = o.offset(t);
                (x + dx, y + dy)
            });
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
    for motion in [
        Motion::Static,
        Motion::Linear,
        Motion::Accelerated,
        Motion::Jerk,
    ] {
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

/// Along-scan measurements of `orbit` (if any) with a proper motion and a
/// parallax, errors from 0.05 to 0.15, and Gaussian noise of standard
/// deviation `hypot(error, jitter)` from `seed`.
struct Scan {
    time: Vec<f64>,
    abscissa: Vec<f64>,
    error: Vec<f64>,
    angle: Vec<f64>,
    pa: Vec<f64>,
    pd: Vec<f64>,
}

impl Scan {
    fn new(orbit: Option<&AstrometricOrbit>, n: usize, jitter: f64, seed: u64) -> Self {
        let mut rng = crate::rng::Rng::new(seed);
        let mut scan = Self {
            time: vec![],
            abscissa: vec![],
            error: vec![],
            angle: vec![],
            pa: vec![],
            pd: vec![],
        };
        for _ in 0..n {
            let t = 1500.0 * rng.unit();
            let angle = TAU * rng.unit();
            let e = 0.05 + 0.1 * rng.unit();
            let (fa, fd) = ((t / 58.1).sin(), 0.4 * (t / 58.1).cos());
            let (x, y) = orbit.map_or((0.0, 0.0), |o| o.offset(t));
            let (s, c) = angle.sin_cos();
            let ra = x + 1.5 + 0.004 * (t - 700.0) + 3.0 * fa;
            let dec = y - 0.5 - 0.002 * (t - 700.0) + 3.0 * fd;
            scan.time.push(t);
            scan.abscissa
                .push(ra.mul_add(s, dec * c) + e.hypot(jitter) * rng.normal());
            scan.error.push(e);
            scan.angle.push(angle);
            scan.pa.push(fa);
            scan.pd.push(fd);
        }
        scan
    }

    /// The data, with the abscissae and errors times `scale`.
    fn data(&self, scale: f64) -> Astrometry {
        let big = |x: &[f64]| x.iter().map(|v| scale * v).collect::<Vec<f64>>();
        Astrometry::along_scan(
            self.time.clone(),
            &big(&self.abscissa),
            &big(&self.error),
            &self.angle,
        )
        .unwrap()
        .with_parallax_factors(self.pa.clone(), self.pd.clone())
        .unwrap()
    }
}

impl Scan {
    /// Each measurement's parallax factor along its scan,
    /// `pa sin(psi) + pd cos(psi)`.
    fn factors(&self) -> Vec<f64> {
        (0..self.time.len())
            .map(|i| {
                let (s, c) = self.angle[i].sin_cos();
                self.pa[i].mul_add(s, self.pd[i] * c)
            })
            .collect()
    }

    /// The data with the factors along the scan in place of the pair.
    fn along(&self) -> Astrometry {
        Astrometry::along_scan(self.time.clone(), &self.abscissa, &self.error, &self.angle)
            .unwrap()
            .with_along_scan_parallax_factors(self.factors())
            .unwrap()
    }

    /// The along-scan factors of [`Scan::along`] projected back on the sky:
    /// `ra = f sin(psi)`, `dec = f cos(psi)`.
    fn projected(&self) -> Astrometry {
        let (mut ra, mut dec) = (vec![], vec![]);
        for i in 0..self.time.len() {
            let (s, c) = self.angle[i].sin_cos();
            let f = self.pa[i].mul_add(s, self.pd[i] * c);
            ra.push(f * s);
            dec.push(f * c);
        }
        Astrometry::along_scan(self.time.clone(), &self.abscissa, &self.error, &self.angle)
            .unwrap()
            .with_parallax_factors(ra, dec)
            .unwrap()
    }
}

fn noisy_along_scan(
    orbit: Option<&AstrometricOrbit>,
    n: usize,
    jitter: f64,
    seed: u64,
) -> Astrometry {
    Scan::new(orbit, n, jitter, seed).data(1.0)
}
#[test]
fn jitter_zero_is_the_data_as_given() {
    let truth = AstrometricOrbit::from_campbell(310.0, 0.4, 77.0, 0.5, 1.0, 2.0, 0.6).unwrap();
    let data = positions(&truth, 40, 0.05);
    assert_eq!(data.jitter(), 0.0);
    assert_eq!(data.clone().with_jitter(0.0).unwrap(), data);
    // A jitter replaces the one before: it does not add to it.
    let twice = data
        .clone()
        .with_jitter(0.3)
        .unwrap()
        .with_jitter(0.2)
        .unwrap();
    assert_eq!(twice, data.clone().with_jitter(0.2).unwrap());
    assert_eq!(
        twice.with_jitter(0.0).unwrap(),
        data,
        "the errors as given come back"
    );
    for bad in [f64::NAN, -0.1, f64::INFINITY] {
        assert_eq!(
            data.clone().with_jitter(bad).unwrap_err(),
            OrbitError::Jitter
        );
    }
}

#[test]
fn jitter_is_the_errors_inflated() {
    // Along-scan: errors sqrt(e^2 + s^2).
    let raw = Scan::new(None, 80, 0.1, 3);
    let scan = raw.data(1.0);
    let inflated: Vec<f64> = raw.error.iter().map(|e| e.hypot(0.2)).collect();
    let by_hand = Astrometry::along_scan(raw.time.clone(), &raw.abscissa, &inflated, &raw.angle)
        .unwrap()
        .with_parallax_factors(raw.pa.clone(), raw.pd.clone())
        .unwrap();
    let a = AstrometricPeriodogram::new(scan.with_jitter(0.2).unwrap())
        .unwrap()
        .fit_background()
        .unwrap();
    let b = AstrometricPeriodogram::new(by_hand)
        .unwrap()
        .fit_background()
        .unwrap();
    assert!((a.chi_squared() - b.chi_squared()).abs() < 1e-12 * b.chi_squared());
    assert!((a.log_likelihood() - b.log_likelihood()).abs() < 1e-12 * b.log_likelihood().abs());
    assert_eq!(a.jitter(), 0.2);
    assert_eq!(b.jitter(), 0.0);
    // Positions: both variances gain s^2, the covariance kept.
    let truth = AstrometricOrbit::from_campbell(310.0, 0.4, 77.0, 0.5, 1.0, 2.0, 0.6).unwrap();
    let p = position_inputs(&truth, 40, 0.05);
    let data = positions(&truth, 40, 0.05);
    let s = 0.07;
    let sa: Vec<f64> = p.ra_error.iter().map(|e| e.hypot(s)).collect();
    let sd: Vec<f64> = p.dec_error.iter().map(|e| e.hypot(s)).collect();
    let rho: Vec<f64> = (0..p.ra.len())
        .map(|i| p.correlation[i] * p.ra_error[i] * p.dec_error[i] / (sa[i] * sd[i]))
        .collect();
    let by_hand = Astrometry::positions(p.time, &p.ra, &p.dec, &sa, &sd, Some(&rho))
        .unwrap()
        .with_parallax_factors(p.pa, p.pd)
        .unwrap();
    let a = AstrometricPeriodogram::new(data.with_jitter(s).unwrap())
        .unwrap()
        .fit(310.0, 0.4, 77.0)
        .unwrap();
    let b = AstrometricPeriodogram::new(by_hand)
        .unwrap()
        .fit(310.0, 0.4, 77.0)
        .unwrap();
    assert!((a.chi_squared() - b.chi_squared()).abs() < 1e-12 * b.chi_squared());
    assert!((a.log_likelihood() - b.log_likelihood()).abs() < 1e-12 * b.log_likelihood().abs());
}

#[test]
fn log_likelihood_is_gaussian() {
    // Along-scan, no jitter: -chi^2/2 - sum ln e - n ln(2 pi)/2.
    let raw = Scan::new(None, 60, 0.0, 5);
    let scan = raw.data(1.0);
    let logs: f64 = raw.error.iter().map(|e| e.ln()).sum();
    let fit = AstrometricPeriodogram::new(scan.clone())
        .unwrap()
        .fit_background()
        .unwrap();
    let expected = -0.5 * fit.chi_squared() - logs - 30.0 * TAU.ln();
    assert!((fit.log_likelihood() - expected).abs() < 1e-12 * expected.abs());
}

#[test]
fn fitted_jitter_maximises_the_likelihood() {
    let truth = AstrometricOrbit::from_campbell(420.0, 0.3, 50.0, 0.4, 0.9, 1.0, 2.0).unwrap();
    let data = noisy_along_scan(Some(&truth), 200, 0.12, 11);
    let search = AstrometricPeriodogram::new(data.clone()).unwrap();
    for trial in [None, Some((420.0, 0.3, 50.0))] {
        let fit_at = |s: f64| {
            let fixed = AstrometricPeriodogram::new(data.clone().with_jitter(s).unwrap()).unwrap();
            match trial {
                None => fixed.fit_background(),
                Some((p, e, tp)) => fixed.fit(p, e, tp),
            }
            .unwrap()
        };
        let fit = match trial {
            None => search.fit_background_with_jitter(JitterEstimate::MaximumLikelihood),
            Some((p, e, tp)) => search.fit_with_jitter(p, e, tp, JitterEstimate::MaximumLikelihood),
        }
        .unwrap();
        let s = fit.jitter();
        // Without the orbit, the jitter takes up the orbit's motion too.
        let range = if trial.is_some() {
            0.08..0.16
        } else {
            0.16..0.4
        };
        assert!(range.contains(&s), "{s}");
        // The fit is the fixed-jitter fit at s, and no s nearby does better.
        let same = fit_at(s);
        assert!(
            (same.log_likelihood() - fit.log_likelihood()).abs()
                < 1e-12 * fit.log_likelihood().abs()
        );
        assert_eq!(same.chi_squared(), fit.chi_squared());
        for f in [0.99, 0.999, 1.001, 1.01] {
            assert!(fit_at(s * f).log_likelihood() < fit.log_likelihood(), "{f}");
        }
        // Restricted maximum likelihood allows for the fitted parameters:
        // a larger jitter.
        let restricted = match trial {
            None => search.fit_background_with_jitter(JitterEstimate::Restricted),
            Some((p, e, tp)) => search.fit_with_jitter(p, e, tp, JitterEstimate::Restricted),
        }
        .unwrap();
        assert!(restricted.jitter() > s);
        assert!(restricted.log_likelihood() < fit.log_likelihood());
        // A jitter already in the data does not change the estimate.
        let again = AstrometricPeriodogram::new(data.clone().with_jitter(0.5).unwrap()).unwrap();
        let again = match trial {
            None => again.fit_background_with_jitter(JitterEstimate::MaximumLikelihood),
            Some((p, e, tp)) => again.fit_with_jitter(p, e, tp, JitterEstimate::MaximumLikelihood),
        }
        .unwrap();
        assert!((again.jitter() - s).abs() < 1e-13 * s);
    }
}

#[test]
fn fitted_jitter_is_recovered() {
    // 4,000 measurements, errors 0.05 to 0.15, jitter 0.2: the standard
    // error is about 1.4% of s.
    let raw = Scan::new(None, 4000, 0.2, 17);
    let data = raw.data(1.0);
    let search = AstrometricPeriodogram::new(data.clone()).unwrap();
    for estimate in [
        JitterEstimate::MaximumLikelihood,
        JitterEstimate::Restricted,
    ] {
        let fit = search.fit_background_with_jitter(estimate).unwrap();
        let se = fit.jitter_standard_error().unwrap();
        assert!(
            (fit.jitter() - 0.2).abs() < 3.0 * se,
            "{estimate:?} {}",
            fit.jitter()
        );
        assert!(se > 0.002 && se < 0.004, "{se}");
    }
    // The maximum likelihood standard error is Fisher's, 1 / sqrt(4 v I) with
    // I = sum 1 / (e^2 + v)^2 / 2.
    let fit = search
        .fit_background_with_jitter(JitterEstimate::MaximumLikelihood)
        .unwrap();
    let v = fit.jitter() * fit.jitter();
    let information: f64 = raw
        .error
        .iter()
        .map(|e| 0.5 / e.mul_add(*e, v).powi(2))
        .sum();
    let expected = 0.5 / (v * information).sqrt();
    assert!((fit.jitter_standard_error().unwrap() - expected).abs() < 1e-12 * expected);
}

#[test]
fn fitted_jitter_is_zero_where_the_errors_cover_the_noise() {
    // The noise is the stated errors' alone: the slope at 0 is negative here.
    let data = noisy_along_scan(None, 300, 0.0, 23);
    let search = AstrometricPeriodogram::new(data).unwrap();
    let fit = search
        .fit_background_with_jitter(JitterEstimate::MaximumLikelihood)
        .unwrap();
    assert_eq!(fit.jitter(), 0.0);
    assert_eq!(fit.jitter_standard_error(), None);
    assert_eq!(fit, search.fit_background().unwrap());
}

#[test]
fn fitted_jitter_scales_with_the_data() {
    let raw = Scan::new(None, 150, 0.1, 29);
    let data = raw.data(1.0);
    let scaled = raw.data(1000.0);
    for estimate in [
        JitterEstimate::MaximumLikelihood,
        JitterEstimate::Restricted,
    ] {
        let a = AstrometricPeriodogram::new(data.clone())
            .unwrap()
            .fit_background_with_jitter(estimate)
            .unwrap();
        let b = AstrometricPeriodogram::new(scaled.clone())
            .unwrap()
            .fit_background_with_jitter(estimate)
            .unwrap();
        assert!((b.jitter() - 1000.0 * a.jitter()).abs() < 1e-12 * b.jitter());
        let (sa, sb) = (
            a.jitter_standard_error().unwrap(),
            b.jitter_standard_error().unwrap(),
        );
        assert!((sb - 1000.0 * sa).abs() < 1e-10 * sb);
    }
}

#[test]
fn fitted_jitter_needs_two_spare_measurements() {
    // 5 background parameters (offsets, proper motion, parallax) and 4
    // Thiele-Innes constants: 10 measurements are one short.
    let data = noisy_along_scan(None, 10, 0.1, 31);
    let search = AstrometricPeriodogram::new(data).unwrap();
    assert_eq!(
        search
            .fit_with_jitter(300.0, 0.1, 20.0, JitterEstimate::Restricted)
            .unwrap_err(),
        OrbitError::TooFewPoints
    );
    assert!(
        search
            .fit_background_with_jitter(JitterEstimate::Restricted)
            .is_ok()
    );
    assert_eq!(
        search
            .fit_with_jitter(-1.0, 0.1, 20.0, JitterEstimate::Restricted)
            .unwrap_err(),
        OrbitError::Period
    );
}

#[test]
fn jerk_spans_shifted_cubics() {
    // A motion in decorrelated terms, (tau^2 - c^2) / 2 and (tau^2 - d^2)
    // tau / 6, is a jerk motion with shifted offsets and proper motion: fitted
    // exactly, the acceleration and jerk recovered.
    let (c, d) = (500.0, 700.0);
    let (g, j) = ([2e-6, -1e-6], [3e-9, -5e-9]);
    let n = 80;
    let time: Vec<f64> = (0..n)
        .map(|i| 25.0 * i as f64 + (i * i % 7) as f64)
        .collect();
    let reference = 1000.0;
    let angle: Vec<f64> = (0..n).map(|i| 2.3 * i as f64).collect();
    let w: Vec<f64> = time
        .iter()
        .zip(&angle)
        .map(|(&t, &psi)| {
            let tau = t - reference;
            let a = 0.5 * (tau * tau - c * c);
            let b = (tau * tau - d * d) * tau / 6.0;
            let ra = 1.0 + 0.003 * tau + g[0] * a + j[0] * b;
            let dec = -2.0 + 0.001 * tau + g[1] * a + j[1] * b;
            ra * psi.sin() + dec * psi.cos()
        })
        .collect();
    let data = Astrometry::along_scan(time, &w, &vec![0.1; n], &angle).unwrap();
    let fit = AstrometricPeriodogram::new(data)
        .unwrap()
        .with_motion(Motion::Jerk)
        .unwrap()
        .with_reference_time(reference)
        .unwrap()
        .fit_background()
        .unwrap();
    assert!(fit.chi_squared() < 1e-18, "{}", fit.chi_squared());
    let value = |p| fit.value(p).unwrap();
    assert!((value(AstrometricParameter::RaJerk) - j[0]).abs() < 1e-18);
    assert!((value(AstrometricParameter::DecJerk) - j[1]).abs() < 1e-18);
    assert!((value(AstrometricParameter::RaAcceleration) - g[0]).abs() < 1e-15);
    // The offset takes -g c^2 / 2, the proper motion -j d^2 / 6.
    assert!((value(AstrometricParameter::RaOffset) - (1.0 - 0.5 * g[0] * c * c)).abs() < 1e-10);
    assert!(
        (value(AstrometricParameter::DecProperMotion) - (0.001 - j[1] * d * d / 6.0)).abs() < 1e-13
    );
    assert_eq!(fit.parameters().len(), 8);
}

#[test]
fn along_scan_parallax_is_its_projection_on_the_sky() {
    // On random scan angles, the factors along the scan and the same
    // projected on the sky fit the same to rounding: the background alone
    // and with an orbit, the jitter fixed and fitted.
    let truth = AstrometricOrbit::from_campbell(310.0, 0.4, 77.0, 0.5, 1.0, 2.0, 0.6).unwrap();
    for seed in 1..=6 {
        let scan = Scan::new(Some(&truth), 90, 0.08, seed);
        let search = |data: Astrometry| {
            AstrometricPeriodogram::new(data)
                .unwrap()
                .with_reference_time(700.0)
                .unwrap()
        };
        let (along, sky) = (search(scan.along()), search(scan.projected()));
        let fits = |s: &AstrometricPeriodogram| {
            [
                s.fit_background().unwrap(),
                s.fit(310.0, 0.4, 77.0).unwrap(),
                s.fit_background_with_jitter(JitterEstimate::MaximumLikelihood)
                    .unwrap(),
                s.fit_with_jitter(310.0, 0.4, 77.0, JitterEstimate::Restricted)
                    .unwrap(),
            ]
        };
        for (a, b) in fits(&along).iter().zip(&fits(&sky)) {
            assert_eq!(a.parameters(), b.parameters());
            assert!(a.parameters().contains(&AstrometricParameter::Parallax));
            for &p in a.parameters() {
                let sd = a.standard_error(p).unwrap();
                let gap = (a.value(p).unwrap() - b.value(p).unwrap()).abs() / sd;
                assert!(gap < 1e-11, "seed {seed} {p:?}: {gap:e}");
                assert!((sd - b.standard_error(p).unwrap()).abs() < 1e-11 * sd);
            }
            let close = |x: f64, y: f64| (x - y).abs() <= 1e-11 * x.abs().max(1.0);
            assert!(close(a.chi_squared(), b.chi_squared()), "seed {seed}");
            assert!(close(a.log_likelihood(), b.log_likelihood()), "seed {seed}");
            assert!(close(a.jitter(), b.jitter()), "seed {seed}");
        }
        let fall = |s: &AstrometricPeriodogram| s.delta_chi_squared(310.0, 0.4, 77.0).unwrap();
        assert!((fall(&along) - fall(&sky)).abs() < 1e-10 * fall(&along));
    }
}

#[test]
fn along_scan_parallax_is_recovered() {
    // Noise-free data with a parallax of 3 along the scan only.
    let scan = Scan::new(None, 60, 0.0, 9);
    let factors = scan.factors();
    let abscissa: Vec<f64> = (0..scan.time.len())
        .map(|i| {
            let (s, c) = scan.angle[i].sin_cos();
            let tau = scan.time[i] - 700.0;
            0.004f64
                .mul_add(tau, 1.5)
                .mul_add(s, (-0.002f64).mul_add(tau, -0.5) * c)
                + 3.0 * factors[i]
        })
        .collect();
    let data = Astrometry::along_scan(scan.time.clone(), &abscissa, &scan.error, &scan.angle)
        .unwrap()
        .with_along_scan_parallax_factors(factors)
        .unwrap();
    let fit = AstrometricPeriodogram::new(data)
        .unwrap()
        .with_reference_time(700.0)
        .unwrap()
        .fit_background()
        .unwrap();
    let parallax = fit.value(AstrometricParameter::Parallax).unwrap();
    assert!((parallax - 3.0).abs() < 1e-12, "{parallax}");
    assert!(fit.chi_squared() < 1e-20, "{}", fit.chi_squared());
}

#[test]
fn along_scan_parallax_replaces_the_factors_before() {
    let scan = Scan::new(None, 30, 0.0, 4);
    let along = scan.along();
    let factors = scan.factors();
    // Along the scan after the pair, and the pair after along the scan.
    assert_eq!(
        scan.data(1.0)
            .with_along_scan_parallax_factors(factors.clone())
            .unwrap(),
        along
    );
    assert_eq!(
        along
            .with_parallax_factors(scan.pa.clone(), scan.pd.clone())
            .unwrap(),
        scan.data(1.0)
    );
}

#[test]
fn along_scan_parallax_rejects_bad_factors() {
    let truth = AstrometricOrbit::from_campbell(310.0, 0.4, 77.0, 0.5, 1.0, 2.0, 0.6).unwrap();
    let data = positions(&truth, 40, 0.05);
    assert_eq!(
        data.with_along_scan_parallax_factors(vec![0.5; 40])
            .unwrap_err(),
        OrbitError::AlongScanOnly
    );
    let scan = Scan::new(None, 30, 0.0, 5).data(1.0);
    for n in [0, 29, 31] {
        assert_eq!(
            scan.clone()
                .with_along_scan_parallax_factors(vec![0.5; n])
                .unwrap_err(),
            OrbitError::Lengths
        );
    }
    for bad in [f64::NAN, f64::INFINITY] {
        let mut factors = vec![0.5; 30];
        factors[7] = bad;
        assert_eq!(
            scan.clone()
                .with_along_scan_parallax_factors(factors)
                .unwrap_err(),
            OrbitError::NotFinite
        );
    }
}

/// One known orbit fitted with the background alone is the fit at that
/// orbit: the same `chi^2`, likelihood, constants and errors, with the
/// errors as given and with a fitted jitter.
#[test]
fn one_known_orbit_is_the_fit_at_that_orbit() {
    let (p, e, tp) = (300.0, 0.6, 40.0);
    let truth = AstrometricOrbit::from_campbell(p, e, tp, 0.8, 1.1, 2.0, 0.7).unwrap();
    let search =
        AstrometricPeriodogram::new(Scan::new(Some(&truth), 80, 0.3, 3).data(1.0)).unwrap();
    let known = search.clone().with_known_orbits(&[(p, e, tp)]).unwrap();
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-10 * a.abs().max(b.abs());
    let ml = JitterEstimate::MaximumLikelihood;
    let pairs = [
        (
            known.fit_background().unwrap(),
            search.fit(p, e, tp).unwrap(),
        ),
        (
            known.fit_background_with_jitter(ml).unwrap(),
            search.fit_with_jitter(p, e, tp, ml).unwrap(),
        ),
    ];
    assert!(pairs[1].1.jitter() > 0.1, "{}", pairs[1].1.jitter());
    for (a, b) in &pairs {
        assert!(a.orbit().is_none());
        assert_eq!(a.known_orbits().len(), 1);
        assert!(close(a.chi_squared(), b.chi_squared()));
        assert!(close(a.log_likelihood(), b.log_likelihood()));
        assert_eq!(a.jitter() == 0.0, b.jitter() == 0.0);
        assert!(a.jitter() == 0.0 || close(a.jitter(), b.jitter()));
        let (ka, kb) = (
            a.known_orbits()[0].thiele_innes(),
            b.orbit().unwrap().thiele_innes(),
        );
        for k in 0..4 {
            assert!(close(ka[k], kb[k]), "{k}: {} {}", ka[k], kb[k]);
        }
        for (q, r) in [
            (AstrometricParameter::KnownA(0), AstrometricParameter::A),
            (AstrometricParameter::KnownB(0), AstrometricParameter::B),
            (AstrometricParameter::KnownF(0), AstrometricParameter::F),
            (AstrometricParameter::KnownG(0), AstrometricParameter::G),
        ] {
            assert!(close(a.value(q).unwrap(), b.value(r).unwrap()));
            assert!(close(
                a.standard_error(q).unwrap(),
                b.standard_error(r).unwrap()
            ));
        }
        assert_eq!(
            a.value(AstrometricParameter::A).unwrap_err(),
            OrbitError::Index
        );
    }
}

/// The likelihood with a known orbit, at the trial orbit of the joint fit,
/// is the joint fit's `chi^2`: along the scan with the parallax factors as
/// a pair or along the scan, and for positions.
#[test]
fn likelihood_with_a_known_orbit_is_the_joint_fit() {
    let truth = AstrometricOrbit::from_campbell(300.0, 0.6, 40.0, 0.8, 1.1, 2.0, 0.7).unwrap();
    let scan = Scan::new(Some(&truth), 80, 0.0, 6);
    for (name, data) in [
        ("pair", scan.data(1.0)),
        ("along", scan.along()),
        ("positions", positions(&truth, 40, 0.05)),
    ] {
        let search = AstrometricPeriodogram::new(data)
            .unwrap()
            .with_motion(Motion::Accelerated)
            .unwrap()
            .with_known_orbits(&[(120.0, 0.2, 10.0)])
            .unwrap();
        let fit = search.fit(300.0, 0.6, 40.0).unwrap();
        let at = search
            .likelihood()
            .unwrap()
            .chi_squared(fit.orbit().unwrap());
        let chi = fit.chi_squared();
        assert!((at - chi).abs() < 1e-9 * chi, "{name}: {at} against {chi}");
    }
}

/// With a known orbit the scan finds a second one; at nine background
/// columns the grouped scan is close to the exact one, and past them (a
/// jerk) the grouped scan is the exact one.
#[test]
fn scan_with_a_known_orbit() {
    let a = AstrometricOrbit::from_campbell(300.0, 0.6, 40.0, 0.8, 1.1, 2.0, 0.7).unwrap();
    let b = AstrometricOrbit::from_campbell(70.0, 0.2, 5.0, 0.4, 0.6, 1.0, 2.5).unwrap();
    let search = AstrometricPeriodogram::new(grouped_along_scan_of(&[a, b], 60))
        .unwrap()
        .with_known_orbits(&[(300.0, 0.6, 40.0)])
        .unwrap()
        .with_eccentricities(vec![0.0, 0.2, 0.4, 0.6], 8)
        .unwrap();
    let periods = search.periods(10.0, 3000.0, 3.0).unwrap();
    let (worst, moved, same) = against_exact(&search, &periods, 0.01);
    assert!(worst < 1e-5, "{worst:e}");
    assert_eq!(moved, 0);
    assert!(same);
    let found = search
        .clone()
        .with_groups(0.01)
        .unwrap()
        .run(&periods, NonZeroUsize::MIN)
        .unwrap();
    let best = periods[found.best()];
    assert!((best / 70.0 - 1.0).abs() < 0.01, "{best}");
    let jerk = search.with_motion(Motion::Jerk).unwrap();
    let exact = jerk.run(&periods, NonZeroUsize::MIN).unwrap();
    let grouped = jerk
        .with_groups(0.01)
        .unwrap()
        .run(&periods, NonZeroUsize::MIN)
        .unwrap();
    assert_eq!(exact, grouped);
}

#[test]
fn rejects_bad_known_orbits() {
    let truth = AstrometricOrbit::from_campbell(300.0, 0.6, 40.0, 0.8, 1.1, 2.0, 0.7).unwrap();
    let search = AstrometricPeriodogram::new(grouped_along_scan(&truth, 10)).unwrap();
    let with = |orbit: (f64, f64, f64)| search.clone().with_known_orbits(&[orbit]).unwrap_err();
    for p in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(with((p, 0.1, 0.0)), OrbitError::Period);
    }
    for e in [-0.1, 1.0, f64::NAN] {
        assert_eq!(with((100.0, e, 0.0)), OrbitError::Eccentricity);
    }
    for tp in [f64::NAN, f64::INFINITY] {
        assert_eq!(with((100.0, 0.1, tp)), OrbitError::NotFinite);
    }
    // Replaced, not added to.
    let once = search
        .clone()
        .with_known_orbits(&[(100.0, 0.1, 0.0)])
        .unwrap();
    assert_eq!(once.with_known_orbits(&[]).unwrap(), search);
    // Twelve measurements: the offsets and proper motion, a known orbit and
    // the trial orbit leave none spare.
    let time: Vec<f64> = (0..12).map(|i| 30.0 * f64::from(i)).collect();
    let angle: Vec<f64> = (0..12).map(|i| 0.7 * f64::from(i)).collect();
    let few = Astrometry::along_scan(time, &[0.0; 12], &[1.0; 12], &angle).unwrap();
    let few = AstrometricPeriodogram::new(few).unwrap();
    assert_eq!(
        few.with_known_orbits(&[(100.0, 0.1, 0.0)]).unwrap_err(),
        OrbitError::TooFewPoints
    );
}

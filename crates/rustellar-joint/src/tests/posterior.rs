use std::f64::consts::TAU;

use rustellar_core::{Epoch, LightCurve, TimeDelta};
use rustellar_mcmc::LogProbability;
use rustellar_mcmc::transit::Prior;
use rustellar_model::{
    ImpactParameter, LimbDarkening, RadiusRatio, ScaledSemiMajorAxis, TransitParams,
};
use rustellar_orbit::{
    AstrometricLikelihood, AstrometricOrbit, AstrometricPeriodogram, Astrometry, Orbit, RvData,
};

use crate::{Coordinate, JointError, JointParams, JointPosterior};

fn truth() -> JointParams {
    JointParams {
        mid_time: 0.01,
        period: 3.0,
        eccentricity: 0.2,
        argument_of_periastron: 1.1,
        radius_ratio: 0.1,
        semi_major_axis: 10.0,
        impact_parameter: 0.3,
        limb_darkening: vec![(0.4, 0.3), (0.5, 0.2)],
        baselines: vec![1.0, 0.999],
        semi_amplitude: 30.0,
        offsets: vec![5.0, -3.0],
        jitters: vec![0.0, 2.0],
        trend: 0.01,
        ..Default::default()
    }
}

fn lc(seed: f64) -> LightCurve {
    let time: Vec<f64> = (0..150).map(|i| -0.1 + 0.0015 * f64::from(i)).collect();
    let flux = time
        .iter()
        .map(|t| 1.0 + 1e-3 * (seed * t * 997.0).sin())
        .collect();
    LightCurve::from_days(time, flux, vec![1e-3; 150]).unwrap()
}

fn rv(n: u32, shift: f64) -> RvData {
    let time: Vec<f64> = (0..n).map(|i| 0.37 * f64::from(i) + shift).collect();
    let v = time.iter().map(|t| 20.0 * (t * 2.1).sin()).collect();
    RvData::new(time, v, vec![3.0; n as usize]).unwrap()
}

fn posterior() -> JointPosterior {
    JointPosterior::new()
        .with_light_curve(&lc(1.0), 0, None)
        .unwrap()
        .with_light_curve(&lc(2.0), 1, None)
        .unwrap()
        .with_velocities(rv(12, 0.0), false)
        .unwrap()
        .with_velocities(rv(8, 0.1), true)
        .unwrap()
        .with_trend()
}

#[test]
fn coordinates_in_order() {
    let p = posterior();
    let names: Vec<String> = p.coordinates().iter().map(|c| c.name()).collect();
    assert_eq!(
        names,
        [
            "t0",
            "period",
            "sqrt_e_cos_w",
            "sqrt_e_sin_w",
            "k",
            "a_rs",
            "b",
            "q1_0",
            "q2_0",
            "q1_1",
            "q2_1",
            "baseline_0",
            "baseline_1",
            "K",
            "offset_0",
            "offset_1",
            "jitter_1",
            "trend"
        ]
    );
    let held = p.clone().with_fixed(Coordinate::Period, 3.0).unwrap();
    assert_eq!(held.coordinates().len(), 17);
    assert!(!held.coordinates().contains(&Coordinate::Period));
    assert_eq!(
        held.clone()
            .with_prior(Coordinate::Period, Prior::normal(3.0, 0.1).unwrap())
            .unwrap_err(),
        JointError::Coordinate
    );
    assert_eq!(
        p.clone()
            .with_fixed(Coordinate::Jitter(0), 1.0)
            .unwrap_err(),
        JointError::Coordinate
    );
    assert_eq!(
        JointPosterior::new()
            .with_light_curve(&lc(1.0), 1, None)
            .unwrap_err(),
        JointError::Band
    );
    assert_eq!(p.circular().coordinates().len(), 16);
}

#[test]
fn point_and_params_round_trip() {
    let p = posterior();
    let t = truth();
    let x = p.point(&t).unwrap();
    let back = p.params_at(&x).unwrap();
    assert!((back.eccentricity - t.eccentricity).abs() < 1e-15);
    assert!((back.argument_of_periastron - t.argument_of_periastron).abs() < 1e-15);
    assert_eq!(back.limb_darkening, t.limb_darkening);
    assert_eq!(back.jitters, t.jitters);
    let mut short = t;
    short.baselines.pop();
    assert_eq!(p.point(&short), Err(JointError::Lengths));
}

#[test]
fn log_likelihoods_by_hand() {
    let p = posterior();
    let t = truth();
    let x = p.point(&t).unwrap();
    let ll = p.log_likelihoods(&x).unwrap();
    // The light curves.
    for (i, (seed, band)) in [(1.0, 0), (2.0, 1)].into_iter().enumerate() {
        let (q1, q2) = t.limb_darkening[band];
        let r = f64::sqrt(q1);
        let params = TransitParams::new(
            Epoch::from_days(t.mid_time).unwrap(),
            TimeDelta::from_days(t.period).unwrap(),
            RadiusRatio::new(t.radius_ratio).unwrap(),
            ScaledSemiMajorAxis::new(t.semi_major_axis).unwrap(),
            ImpactParameter::new(t.impact_parameter).unwrap(),
            LimbDarkening::quadratic(2.0 * r * q2, r * (1.0 - 2.0 * q2)).unwrap(),
        )
        .unwrap()
        .with_eccentricity(t.eccentricity, t.argument_of_periastron.to_degrees())
        .unwrap();
        let curve = lc(seed);
        let mut want = 0.0;
        for ((&time, &f), &s) in curve.time().iter().zip(curve.flux()).zip(curve.flux_err()) {
            let z = (t.baselines[i] * params.flux_at(time) - f) / s;
            want -= 0.5 * z * z + (TAU.sqrt() * s).ln();
        }
        assert!((ll.light_curves[i] - want).abs() < 1e-9 * want.abs(), "{i}");
    }
    // The velocities.
    let orbit = Orbit::new(3.0, 30.0, 0.2, 1.1, 0.01).unwrap();
    let reference = p.reference_time();
    for (j, (data, s)) in [(rv(12, 0.0), 0.0), (rv(8, 0.1), 2.0)]
        .into_iter()
        .enumerate()
    {
        let mut want = 0.0;
        for ((&time, &v), &e) in data.time().iter().zip(data.velocity()).zip(data.error()) {
            let m = orbit.velocity(time) + t.offsets[j] + t.trend * (time - reference);
            let var = e * e + s * s;
            want -= 0.5 * ((v - m) * (v - m) / var + (TAU * var).ln());
        }
        assert!((ll.velocities[j] - want).abs() < 1e-12 * want.abs(), "{j}");
    }
    assert_eq!(p.log_probability(&x), ll.total());
    let with_prior = p
        .clone()
        .with_prior(Coordinate::SemiAmplitude, Prior::normal(30.0, 2.0).unwrap())
        .unwrap();
    let extra = with_prior.log_probability(&x) - ll.total();
    assert!((extra - Prior::normal(30.0, 2.0).unwrap().log_density(30.0)).abs() < 1e-12);
}

#[test]
fn outside_the_support() {
    let p = posterior();
    let base = p.point(&truth()).unwrap();
    let at = |i: usize, v: f64| {
        let mut x = base.clone();
        x[i] = v;
        p.log_probability(&x)
    };
    assert_eq!(at(1, -1.0), f64::NEG_INFINITY); // period
    assert_eq!(at(2, 1.0), f64::NEG_INFINITY); // e above 1
    assert_eq!(at(6, 1.2), f64::NEG_INFINITY); // b beyond 1 + k
    assert_eq!(at(7, 1.5), f64::NEG_INFINITY); // q1
    assert_eq!(at(13, -1.0), f64::NEG_INFINITY); // K
    assert_eq!(at(16, -0.5), f64::NEG_INFINITY); // jitter
    // The planet inside the star at periastron: a (1 - e) at most 1.
    let close = JointParams {
        semi_major_axis: 1.2,
        ..truth()
    };
    assert!(p.params_at(&p.point(&close).unwrap()).is_none());
    assert!(p.params_at(&base[1..]).is_none());
}

#[test]
fn derived_quantities() {
    // The Earth round the Sun, edge-on: one Earth mass from K.
    let year = 365.25;
    let mu_star = 1.327_124_4e20;
    let mu_earth = 3.986_004e14;
    let k = (TAU / (year * 86_400.0)).cbrt() * mu_earth / (mu_star + mu_earth).powf(2.0 / 3.0);
    let p = JointPosterior::new()
        .with_light_curve(&lc(1.0), 0, None)
        .unwrap()
        .with_velocities(rv(5, 0.0), false)
        .unwrap()
        .circular();
    let earth = JointParams {
        period: year,
        eccentricity: 0.0,
        semi_major_axis: 215.0,
        impact_parameter: 0.0,
        radius_ratio: 0.009,
        semi_amplitude: k,
        limb_darkening: vec![(0.4, 0.3)],
        baselines: vec![1.0],
        offsets: vec![0.0],
        ..truth()
    };
    let x = p.point(&earth).unwrap();
    assert!((p.inclination(&x).unwrap() - 90.0).abs() < 1e-12);
    let m = p.planet_mass(&x, 1.0).unwrap();
    assert!((m - 1.0).abs() < 1e-12, "{m}");
    assert!(p.planet_mass(&x, 0.0).is_none());
    // The density, 3 pi a^3 / (G P^2), in g/cm^3.
    let rho = p.stellar_density(&x).unwrap();
    let want = 3.0 * std::f64::consts::PI * 215f64.powi(3)
        / (6.674_30e-11 * (year * 86_400.0).powi(2))
        / 1000.0;
    assert!((rho - want).abs() < 1e-12 * want);
}

#[test]
fn walkers_inside_and_reproducible() {
    let p = posterior();
    let x = p.point(&truth()).unwrap();
    let scale = vec![1e-3; x.len()];
    let a = p.walkers(&x, &scale, 30, 4).unwrap();
    assert_eq!(a.len(), 30);
    assert!(a.iter().all(|w| p.log_probability(w).is_finite()));
    assert_eq!(a, p.walkers(&x, &scale, 30, 4).unwrap());
    assert_eq!(p.walkers(&x[1..], &scale, 3, 1), Err(JointError::Lengths));
}

/// Two-dimensional positions over 1,000 days with an offset and a proper
/// motion, and a small wobble.
fn astrometry() -> AstrometricLikelihood {
    let time: Vec<f64> = (0..30).map(|i| 33.0 * f64::from(i) + 0.5).collect();
    let ra: Vec<f64> = time
        .iter()
        .map(|t| 1.0 + 0.001 * t + 0.1 * (t / 50.0).sin())
        .collect();
    let dec: Vec<f64> = time.iter().map(|t| -2.0 + 0.1 * (t / 50.0).cos()).collect();
    let data = Astrometry::positions(time, &ra, &dec, &[0.05; 30], &[0.07; 30], None).unwrap();
    AstrometricPeriodogram::new(data)
        .unwrap()
        .likelihood()
        .unwrap()
}

fn with_astrometry() -> JointPosterior {
    JointPosterior::new()
        .with_velocities(rv(12, 0.0), true)
        .unwrap()
        .with_astrometry(astrometry())
        .unwrap()
}

fn astrometric_truth() -> JointParams {
    JointParams {
        mid_time: 3.0,
        period: 300.0,
        eccentricity: 0.3,
        argument_of_periastron: 2.0,
        semi_amplitude: 20.0,
        offsets: vec![1.0],
        jitters: vec![2.0],
        astrometric_semi_major_axis: 0.1,
        cos_inclination: -0.4,
        ascending_node: 1.0,
        ..Default::default()
    }
}

#[test]
fn astrometry_adds_its_coordinates_and_excludes_light_curves() {
    let p = with_astrometry();
    let names: Vec<String> = p.coordinates().iter().map(|c| c.name()).collect();
    assert_eq!(
        names,
        [
            "t0",
            "period",
            "sqrt_e_cos_w",
            "sqrt_e_sin_w",
            "K",
            "offset_0",
            "jitter_0",
            "alpha",
            "cos_i",
            "node"
        ]
    );
    assert_eq!(
        p.clone().with_light_curve(&lc(1.0), 0, None).unwrap_err(),
        JointError::Inclination
    );
    let transit = JointPosterior::new()
        .with_light_curve(&lc(1.0), 0, None)
        .unwrap();
    assert_eq!(
        transit.with_astrometry(astrometry()).unwrap_err(),
        JointError::Inclination
    );
}

#[test]
fn astrometric_log_likelihood_is_the_orbits() {
    let p = with_astrometry();
    let truth = astrometric_truth();
    let x = p.point(&truth).unwrap();
    let ll = p.log_likelihoods(&x).unwrap();
    let tp = Orbit::new(300.0, 1.0, 0.3, 2.0, 3.0)
        .unwrap()
        .time_of_periastron();
    let orbit =
        AstrometricOrbit::from_campbell(300.0, 0.3, tp, 0.1, (-0.4f64).acos(), 2.0, 1.0).unwrap();
    assert_eq!(ll.astrometry, Some(astrometry().log_likelihood(&orbit)));
    assert_eq!(ll.total(), ll.velocities[0] + ll.astrometry.unwrap());
    // The node is periodic; alpha and cos i are bounded.
    let mut turned = x.clone();
    turned[9] += TAU;
    let again = p.log_likelihoods(&turned).unwrap().astrometry.unwrap();
    assert!((again - ll.astrometry.unwrap()).abs() < 1e-9);
    for (i, v) in [(7, -0.1), (8, 1.01), (8, -1.01)] {
        let mut y = x.clone();
        y[i] = v;
        assert_eq!(p.log_probability(&y), f64::NEG_INFINITY);
    }
    assert!((p.inclination(&x).unwrap() - (-0.4f64).acos().to_degrees()).abs() < 1e-12);
}

#[test]
fn orbital_parallax_and_mass_from_astrometry() {
    // Jupiter round the Sun at 10 parsecs (0.1 arcsec of parallax), seen at
    // 60 degrees: the star's orbit is a m / (M + m).
    let (mu_star, mu_jup) = (1.327_124_4e20, 1.266_865_3e17);
    let au = 1.495_978_707e11;
    let period = 4332.59;
    let seconds = period * 86_400.0;
    let a = (mu_star + mu_jup) * (seconds / TAU).powi(2);
    let a = a.cbrt();
    let a_star = a * mu_jup / (mu_star + mu_jup);
    let sin_i = 60f64.to_radians().sin();
    let k = TAU * a_star * sin_i / seconds;
    let p = with_astrometry();
    let x = p
        .point(&JointParams {
            period,
            eccentricity: 0.0,
            semi_amplitude: k,
            astrometric_semi_major_axis: 100.0 * a_star / au,
            cos_inclination: 0.5,
            ..astrometric_truth()
        })
        .unwrap();
    assert!((p.orbital_parallax(&x).unwrap() - 100.0).abs() < 1e-11);
    let m = p.planet_mass(&x, 1.0).unwrap();
    assert!((m - mu_jup / 3.986_004e14).abs() < 1e-9 * m, "{m}");
    assert!(posterior().orbital_parallax(&x).is_none());
}

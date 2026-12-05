// The joint transit posterior: one light curve as the single posterior,
// two as the sum of each one's log-likelihood; sampled from the joint
// fit's walkers, its means and spreads match the fit's estimates where
// the posterior is near Gaussian; each light curve's own radius ratio;
// the checks.

use rustellar_fit::{
    Epoch, ImpactParameter, JointFit, LightCurve, LimbDarkening, Parameter, RadiusRatio,
    ScaledSemiMajorAxis, TimeDelta, TransitFit, TransitParams,
};
use rustellar_mcmc::transit::{
    Coordinate, JointCoordinate, JointPosterior, Prior, TransitPosterior,
};
use rustellar_mcmc::{Ensemble, LogProbability, McmcError, Move};

fn params(k: f64, u1: f64, u2: f64) -> TransitParams {
    TransitParams::new(
        Epoch::from_days(0.0).unwrap(),
        TimeDelta::from_days(3.0).unwrap(),
        RadiusRatio::new(k).unwrap(),
        ScaledSemiMajorAxis::new(10.0).unwrap(),
        ImpactParameter::new(0.5).unwrap(),
        LimbDarkening::quadratic(u1, u2).unwrap(),
    )
    .unwrap()
}

/// `n` points 0.0006 d apart about the transit `cycles` periods on, with
/// white noise `sigma`.
fn noisy(params: TransitParams, cycles: f64, n: u32, sigma: f64, seed: u64) -> LightCurve {
    let mut s = seed;
    let mut unit = || {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let time: Vec<f64> = (0..n)
        .map(|i| 0.0006f64.mul_add(f64::from(i) - 0.5 * f64::from(n - 1), 3.0 * cycles))
        .collect();
    let flux = time
        .iter()
        .map(|&t| {
            let (u1, u2) = (1.0 - unit(), unit());
            let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            sigma.mul_add(z, params.flux_at(Epoch::from_days(t).unwrap()))
        })
        .collect();
    LightCurve::from_days(time, flux, vec![sigma; n as usize]).unwrap()
}

#[test]
fn one_light_curve_is_the_single_posterior() {
    let truth = params(0.1, 0.4, 0.25);
    let lc = noisy(truth, 0.0, 400, 1e-3, 1);
    let fit = TransitFit::new(&lc, truth)
        .with_fixed(Parameter::Period)
        .with_free(Parameter::ESinW)
        .with_free(Parameter::ECosW);
    let single = TransitPosterior::new(&fit).unwrap();
    let joint = JointPosterior::new(&JointFit::new(vec![fit]).unwrap()).unwrap();
    assert_eq!(joint.coordinates().len(), single.coordinates().len());
    for (k, b, e) in [(0.1, 0.5, 0.0), (0.098, 0.3, 0.05), (0.102, 0.6, 0.1)] {
        let p = TransitParams::new(
            Epoch::from_days(0.001).unwrap(),
            TimeDelta::from_days(3.0).unwrap(),
            RadiusRatio::new(k).unwrap(),
            ScaledSemiMajorAxis::new(10.0).unwrap(),
            ImpactParameter::new(b).unwrap(),
            LimbDarkening::quadratic(0.35, 0.3).unwrap(),
        )
        .unwrap()
        .with_eccentricity(e, 70.0)
        .unwrap();
        let ours = joint.log_probability(&joint.point(&[(p, 1.0001)]));
        let theirs = single.log_probability(&single.point(p, 1.0001));
        assert_eq!(ours, theirs);
    }
}

#[test]
fn two_light_curves_sum() {
    let (blue, red) = (params(0.1, 0.6, 0.2), params(0.1, 0.3, 0.25));
    let (a, b) = (
        noisy(blue, 0.0, 300, 1e-3, 2),
        noisy(red, 2.0, 300, 1e-3, 3),
    );
    let fits = vec![
        TransitFit::new(&a, blue).with_fixed(Parameter::Period),
        TransitFit::new(&b, red).with_fixed(Parameter::Period),
    ];
    let joint = JointPosterior::new(&JointFit::new(fits.clone()).unwrap()).unwrap();
    let singles: Vec<TransitPosterior> = fits
        .iter()
        .map(|f| TransitPosterior::new(f).unwrap())
        .collect();
    for (k, u1) in [(0.1, 0.0), (0.097, 0.1), (0.104, -0.05)] {
        let (pb, pr) = (params(k, 0.6 + u1, 0.2), params(k, 0.3 - u1, 0.25));
        let x = joint.point(&[(pb, 1.0), (pr, 0.999)]);
        let sum = singles[0].log_probability(&singles[0].point(pb, 1.0))
            + singles[1].log_probability(&singles[1].point(pr, 0.999));
        let ours = joint.log_probability(&x);
        assert!((ours - sum).abs() < 1e-12 * sum.abs(), "{ours} {sum}");
        let back = joint.params_at(&x).unwrap();
        assert!((back[1].1 - 0.999).abs() < 1e-15);
        assert!((back[1].0.k().get() - k).abs() < 1e-15);
    }
    // The density from the shared orbit.
    let x = joint.point(&[(blue, 1.0), (red, 1.0)]);
    let rho = joint.stellar_density(&x).unwrap();
    assert!((rho - 2.1018).abs() < 1e-3);
    // Outside a light curve's own range.
    let mut out = x.clone();
    let q1 = joint
        .coordinates()
        .iter()
        .position(|&c| c == JointCoordinate::of(1, Coordinate::Q1))
        .unwrap();
    out[q1] = 1.2;
    assert_eq!(joint.log_probability(&out), f64::NEG_INFINITY);
    assert!(joint.params_at(&out).is_none());
}

fn mean_sd(chain: &rustellar_mcmc::Chain, discard: usize, i: usize) -> (f64, f64) {
    let (m, c) = (chain.mean(discard), chain.covariance(discard));
    let d = chain.dimensions();
    (m[i], c[i * d + i].sqrt())
}

#[test]
fn matches_the_joint_fit_where_near_gaussian() {
    let (blue, red) = (params(0.1, 0.6, 0.2), params(0.1, 0.3, 0.25));
    let (a, b) = (
        noisy(blue, 0.0, 500, 3e-4, 4),
        noisy(red, 2.0, 500, 3e-4, 5),
    );
    let joint = JointFit::new(vec![
        TransitFit::new(&a, blue).with_fixed(Parameter::Period),
        TransitFit::new(&b, red),
    ])
    .unwrap();
    let result = joint.run().unwrap();
    let posterior = JointPosterior::new(&joint).unwrap();
    // The period as the first set-up says: fixed.
    assert!(
        !posterior
            .coordinates()
            .contains(&JointCoordinate::shared(Coordinate::Period))
    );
    let start = posterior.walkers(&result, 40, 7).unwrap();
    let chain = Ensemble::new(start)
        .unwrap()
        .with_seed(3)
        .with_move(Move::differential_evolution(None, 1e-5).unwrap())
        .run(&posterior, 4000)
        .unwrap();
    let place = |c| {
        posterior
            .coordinates()
            .iter()
            .position(|&q| q == c)
            .unwrap()
    };
    for (c, p, d) in [
        (
            JointCoordinate::shared(Coordinate::MidTime),
            Parameter::MidTime,
            0,
        ),
        (
            JointCoordinate::of(0, Coordinate::Baseline),
            Parameter::Baseline,
            0,
        ),
        (
            JointCoordinate::of(1, Coordinate::Baseline),
            Parameter::Baseline,
            1,
        ),
    ] {
        let (m, sd) = mean_sd(&chain, 1000, place(c));
        let fit = result.results()[d].estimate(p);
        assert!(
            (m - fit.value()).abs() < 0.15 * fit.error(),
            "{p}: {m} vs {fit}"
        );
        assert!((sd / fit.error() - 1.0).abs() < 0.1, "{p}: {sd} vs {fit}");
    }
}

#[test]
fn separate_radius_ratios_and_priors() {
    let (blue, red) = (params(0.1, 0.6, 0.2), params(0.104, 0.3, 0.25));
    let (a, b) = (
        noisy(blue, 0.0, 300, 1e-3, 6),
        noisy(red, 2.0, 300, 1e-3, 7),
    );
    let joint = JointFit::new(vec![
        TransitFit::new(&a, blue).with_fixed(Parameter::Period),
        TransitFit::new(&b, red),
    ])
    .unwrap()
    .with_separate_radius_ratios(true);
    let posterior = JointPosterior::new(&joint).unwrap();
    let k = |d| JointCoordinate::of(d, Coordinate::RadiusRatio);
    assert!(posterior.coordinates().contains(&k(0)));
    assert!(posterior.coordinates().contains(&k(1)));
    let x = posterior.point(&[(blue, 1.0), (red, 1.0)]);
    let base = posterior.log_probability(&x);
    let with = posterior
        .clone()
        .with_prior(k(1), Prior::normal(0.104, 0.001).unwrap())
        .unwrap();
    let expected = Prior::normal(0.104, 0.001).unwrap().log_density(0.104);
    assert!((with.log_probability(&x) - base - expected).abs() < 1e-9);
    // A shared coordinate under a light curve's label is the shared one.
    let shared = posterior
        .clone()
        .with_prior(
            JointCoordinate::of(1, Coordinate::MidTime),
            Prior::uniform(-1.0, 1.0).unwrap(),
        )
        .unwrap();
    assert!((shared.log_probability(&x) - base + 2f64.ln()).abs() < 1e-9);
    // Not sampled.
    assert_eq!(
        posterior
            .clone()
            .with_prior(
                JointCoordinate::shared(Coordinate::Q1),
                Prior::uniform(0.0, 1.0).unwrap()
            )
            .unwrap_err(),
        McmcError::InvalidPrior { name: "q1" }
    );
    // Walkers from the matching fit, not another.
    let result = joint.run().unwrap();
    assert_eq!(posterior.walkers(&result, 24, 1).unwrap().len(), 24);
    let shared_k = JointFit::new(joint.fits().to_vec()).unwrap().run().unwrap();
    assert_eq!(
        posterior.walkers(&shared_k, 24, 1).unwrap_err(),
        McmcError::NoCovariance
    );
}

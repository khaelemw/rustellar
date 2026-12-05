//! Joint fits of several light curves: one light curve as `TransitFit`
//! exactly, the shared parameters tighter than from either light curve
//! alone, each light curve's own radius ratio, the set-up's errors, and
//! against batman 2.5.1 and PyTransit 2.6.18 with scipy 1.17.1's
//! `least_squares` fitting the same light curves jointly.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use rustellar_fit::{
    Epoch, Exposure, FitError, ImpactParameter, JointFit, JointParameter, JointResult, LightCurve,
    LimbDarkening, Parameter, RadiusRatio, ScaledSemiMajorAxis, Termination, TimeDelta, TransitFit,
    TransitParams,
};
use rustellar_model::TransitModel;

const CASES: &str = include_str!("reference/joint_cases.csv");
const POINTS: &str = include_str!("reference/joint_points.csv");
const METHODS: &str = include_str!("reference/joint_methods.csv");

/// The parameters of a circular orbit, in the order the CSV files list
/// them.
const CIRCULAR: [Parameter; 8] = [
    Parameter::MidTime,
    Parameter::Period,
    Parameter::RadiusRatio,
    Parameter::SemiMajorAxis,
    Parameter::ImpactParameter,
    Parameter::U1,
    Parameter::U2,
    Parameter::Baseline,
];

fn slot(p: Parameter) -> usize {
    CIRCULAR.iter().position(|&q| q == p).unwrap()
}

fn eight(fields: &[&str]) -> [f64; 8] {
    std::array::from_fn(|i| fields[i].parse().unwrap())
}

fn params(v: &[f64; 8]) -> Option<TransitParams> {
    TransitParams::new(
        Epoch::from_days(v[0]).ok()?,
        TimeDelta::from_days(v[1]).ok()?,
        RadiusRatio::new(v[2]).ok()?,
        ScaledSemiMajorAxis::new(v[3]).ok()?,
        ImpactParameter::new(v[4].abs()).ok()?,
        LimbDarkening::quadratic(v[5], v[6]).ok()?,
    )
    .ok()
}

fn transit(t0: f64, k: f64, u1: f64, u2: f64) -> TransitParams {
    params(&[t0, 3.0, k, 10.0, 0.5, u1, u2, 1.0]).unwrap()
}

/// SplitMix64 and Box-Muller, for seeded noise.
struct Noise(u64);

impl Noise {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        #[allow(clippy::cast_precision_loss)]
        let u = ((z >> 11) + 1) as f64 / (1u64 << 53) as f64;
        u
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

/// `n` points `step` days apart from `first`, the truth's flux times
/// `baseline` plus noise of `sigma` (none for seed 0).
fn curve(
    truth: TransitParams,
    baseline: f64,
    (first, step, n): (f64, f64, u32),
    sigma: f64,
    seed: u64,
) -> LightCurve {
    let mut noise = Noise(seed);
    let time: Vec<f64> = (0..n).map(|i| step.mul_add(f64::from(i), first)).collect();
    let flux = time
        .iter()
        .map(|&t| {
            let e = if seed == 0 {
                0.0
            } else {
                sigma * noise.normal()
            };
            baseline.mul_add(truth.flux_at(Epoch::from_days(t).unwrap()), e)
        })
        .collect();
    LightCurve::from_days(time, flux, vec![sigma; n as usize]).unwrap()
}

#[test]
fn one_light_curve_is_transit_fit() {
    let lc = curve(
        transit(1.3, 0.1, 0.4, 0.25),
        1.0,
        (1.1, 0.002, 200),
        1e-3,
        7,
    );
    let start = transit(1.302, 0.105, 0.3, 0.2);
    for eccentric in [false, true] {
        let mut fit = TransitFit::new(&lc, start).with_fixed(Parameter::Period);
        if eccentric {
            fit = fit.with_free(Parameter::ESinW);
        }
        let alone = fit.run().unwrap();
        let joint = JointFit::new(vec![fit]).unwrap().run().unwrap();
        let ours = &joint.results()[0];
        for p in Parameter::ALL {
            assert_eq!(ours.value(p).to_bits(), alone.value(p).to_bits(), "{p}");
            assert_eq!(ours.estimate(p), alone.estimate(p), "{p}");
        }
        assert_eq!(ours.covariance(), alone.covariance());
        assert_eq!(joint.chi_squared(), alone.chi_squared());
        assert_eq!(joint.iterations(), alone.iterations());
        assert_eq!(joint.free().len(), alone.free().len());
        assert_eq!(ours.stellar_density(), alone.stellar_density());
    }
}

#[test]
fn two_light_curves_tighten_the_shared_parameters() {
    let blue = transit(1.3, 0.1, 0.6, 0.2);
    let red = transit(1.3, 0.1, 0.3, 0.25);
    let lc_blue = curve(blue, 1.0, (1.1, 0.002, 200), 1e-3, 1);
    let lc_red = curve(red, 0.998, (10.1, 0.002, 200), 1e-3, 2);
    let fit_blue =
        TransitFit::new(&lc_blue, transit(1.302, 0.105, 0.5, 0.2)).with_fixed(Parameter::Period);
    let fit_red =
        TransitFit::new(&lc_red, transit(10.302, 0.105, 0.4, 0.2)).with_fixed(Parameter::Period);
    let alone = [fit_blue.run().unwrap(), fit_red.run().unwrap()];
    let joint = JointFit::new(vec![fit_blue, fit_red])
        .unwrap()
        .run()
        .unwrap();
    assert_eq!(joint.termination(), Termination::Converged);
    assert_eq!(joint.points(), 400);
    // Four shared (t0, k, a / R*, b), three each.
    assert_eq!(joint.free().len(), 10);
    let chi2: f64 = joint.results().iter().map(|r| r.chi_squared()).sum();
    assert!((chi2 - joint.chi_squared()).abs() < 1e-9 * chi2);
    for p in [
        Parameter::RadiusRatio,
        Parameter::SemiMajorAxis,
        Parameter::ImpactParameter,
    ] {
        let e = joint.results()[0].estimate(p);
        assert_eq!(e, joint.results()[1].estimate(p), "{p}");
        // b's error falls steeply as b rises, so alone, at a larger b, it
        // can be smaller; the others tighten.
        if p != Parameter::ImpactParameter {
            for a in &alone {
                assert!(
                    e.error() < a.estimate(p).error(),
                    "{p}: {e} against {}",
                    a.estimate(p)
                );
            }
        }
        let truth = [0.1, 10.0, 0.5][[2, 3, 4].iter().position(|&i| i == p.index()).unwrap()];
        assert!((e.value() - truth).abs() < 4.0 * e.error(), "{p}: {e}");
    }
    for (r, (u1, u2, base)) in joint
        .results()
        .iter()
        .zip([(0.6, 0.2, 1.0), (0.3, 0.25, 0.998)])
    {
        for (p, v) in [
            (Parameter::U1, u1),
            (Parameter::U2, u2),
            (Parameter::Baseline, base),
        ] {
            let e = r.estimate(p);
            assert!((e.value() - v).abs() < 4.0 * e.error(), "{p}: {e}");
        }
    }
    // The joint covariance: one light curve's limb darkening against the
    // shared radius ratio, none against the other's baseline beyond what
    // runs through the shared ones.
    let k = JointParameter::shared(Parameter::RadiusRatio);
    let u1 = JointParameter::of(0, Parameter::U1);
    assert_eq!(
        joint.covariance(k, u1),
        Some(
            joint.results()[0]
                .covariance()
                .unwrap()
                .get(Parameter::RadiusRatio, Parameter::U1)
        )
    );
    // The shared one under either light curve's label.
    assert_eq!(
        joint.covariance(JointParameter::of(1, Parameter::RadiusRatio), u1),
        joint.covariance(k, u1)
    );
    assert_eq!(
        joint.covariance(JointParameter::of(0, Parameter::Period), u1),
        Some(0.0)
    );
    let n = joint.free().len();
    let matrix = joint.covariance_matrix().unwrap();
    for i in 0..n {
        for j in 0..n {
            assert_eq!(matrix[i * n + j], matrix[j * n + i]);
        }
    }
}

#[test]
fn separate_radius_ratios() {
    let ks = [0.1, 0.103, 0.097];
    let curves: Vec<LightCurve> = ks
        .iter()
        .zip([1.1, 4.1, 7.1])
        .map(|(&k, first)| {
            curve(
                transit(1.3, k, 0.4, 0.25),
                1.0,
                (first, 0.002, 200),
                1e-4,
                0,
            )
        })
        .collect();
    let fits: Vec<TransitFit<'_>> = curves
        .iter()
        .map(|lc| TransitFit::new(lc, transit(1.302, 0.1, 0.35, 0.2)))
        .collect();
    let joint = JointFit::new(fits.clone())
        .unwrap()
        .with_separate_radius_ratios(true);
    assert!(!joint.is_shared(Parameter::RadiusRatio));
    let result = joint.run().unwrap();
    assert_eq!(result.termination(), Termination::Converged);
    for (r, &k) in result.results().iter().zip(&ks) {
        assert!((r.value(Parameter::RadiusRatio) - k).abs() < 1e-9);
        assert!((r.value(Parameter::SemiMajorAxis) - 10.0).abs() < 1e-7);
    }
    // Shared, the depths cannot all be met.
    let shared = JointFit::new(fits).unwrap().run().unwrap();
    assert!(shared.chi_squared() > 100.0, "{}", shared.chi_squared());
}

#[test]
fn set_up_errors() {
    assert_eq!(
        JointFit::new(Vec::new()).unwrap_err(),
        FitError::NoLightCurves
    );
    let truth = transit(1.3, 0.1, 0.4, 0.25);
    let lc = curve(truth, 1.0, (1.1, 0.002, 200), 1e-3, 0);
    // Out of transit throughout.
    let flat = curve(truth, 1.0, (2.0, 0.002, 200), 1e-3, 0);
    let fit = TransitFit::new(&lc, truth);
    // Its own limb darkening, with nothing to fit it to.
    let joint = JointFit::new(vec![fit.clone(), TransitFit::new(&flat, truth)]).unwrap();
    assert_eq!(joint.run().unwrap_err(), FitError::NoPointsInTransit);
    // Only its baseline: fine.
    let baseline_only = TransitFit::new(&flat, truth)
        .with_fixed(Parameter::U1)
        .with_fixed(Parameter::U2);
    let result = JointFit::new(vec![fit.clone(), baseline_only])
        .unwrap()
        .run()
        .unwrap();
    assert!((result.results()[1].value(Parameter::Baseline) - 1.0).abs() < 1e-12);
    // The transit in neither.
    let joint = JointFit::new(vec![
        TransitFit::new(&flat, truth)
            .with_fixed(Parameter::U1)
            .with_fixed(Parameter::U2),
    ])
    .unwrap();
    assert_eq!(joint.check().unwrap_err(), FitError::NoPointsInTransit);
    let mut none = fit;
    for p in Parameter::ALL {
        none = none.with_fixed(p);
    }
    assert_eq!(
        JointFit::new(vec![none]).unwrap().run().unwrap_err(),
        FitError::NothingToFit
    );
}

#[test]
fn threads_and_exposures_per_light_curve() {
    let truth = transit(1.3, 0.1, 0.4, 0.25);
    let exposure = Exposure::new(
        TimeDelta::from_days(0.02).unwrap(),
        NonZeroUsize::new(9).unwrap(),
    )
    .unwrap();
    let short = curve(truth, 1.0, (1.1, 0.002, 2000), 1e-3, 3);
    let mut model = TransitModel::with_exposure(
        (0..400)
            .map(|i| Epoch::from_days(0.02f64.mul_add(f64::from(i), 0.0)).unwrap())
            .collect(),
        exposure,
    );
    let long_time: Vec<f64> = (0..400).map(|i| 0.02 * f64::from(i)).collect();
    let long = LightCurve::from_days(
        long_time,
        model.light_curve(truth).to_vec(),
        vec![5e-4; 400],
    )
    .unwrap();
    let start = transit(1.301, 0.105, 0.35, 0.2);
    let run = |threads: usize| -> JointResult {
        let threads = NonZeroUsize::new(threads).unwrap();
        JointFit::new(vec![
            TransitFit::new(&short, start).with_threads(threads),
            TransitFit::new(&long, start)
                .with_exposure(exposure)
                .with_fixed(Parameter::U1)
                .with_fixed(Parameter::U2)
                .with_threads(threads),
        ])
        .unwrap()
        .run()
        .unwrap()
    };
    let one = run(1);
    let four = run(4);
    for p in Parameter::ALL {
        for d in 0..2 {
            assert_eq!(
                one.results()[d].value(p).to_bits(),
                four.results()[d].value(p).to_bits()
            );
        }
    }
    let k = one.results()[0].estimate(Parameter::RadiusRatio);
    assert!((k.value() - 0.1).abs() < 4.0 * k.error());
}

struct Curve {
    sigma: f64,
    exposure: Option<Exposure>,
    fixed: Vec<Parameter>,
    truth: [f64; 8],
    start: [f64; 8],
    time: Vec<f64>,
    flux: Vec<f64>,
}

struct Method {
    name: String,
    values: Vec<[f64; 8]>,
    own_chi2: f64,
    errors: Vec<[f64; 8]>,
}

/// Each case: whether k is each light curve's own, and its light curves.
fn cases() -> BTreeMap<String, (bool, Vec<Curve>)> {
    let mut out: BTreeMap<String, (bool, Vec<Curve>)> = BTreeMap::new();
    for line in CASES.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        let samples: usize = f[5].parse().unwrap();
        let exposure = (samples > 1).then(|| {
            Exposure::new(
                TimeDelta::from_days(f[4].parse().unwrap()).unwrap(),
                NonZeroUsize::new(samples).unwrap(),
            )
            .unwrap()
        });
        let fixed = CIRCULAR
            .into_iter()
            .filter(|p| f[6].split(';').any(|n| n == p.name()))
            .collect();
        let entry = out
            .entry(f[0].to_string())
            .or_insert_with(|| (f[1] == "1", Vec::new()));
        entry.1.push(Curve {
            sigma: f[3].parse().unwrap(),
            exposure,
            fixed,
            truth: eight(&f[7..15]),
            start: eight(&f[15..23]),
            time: Vec::new(),
            flux: Vec::new(),
        });
    }
    for line in POINTS.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        let c = &mut out.get_mut(f[0]).unwrap().1[f[1].parse::<usize>().unwrap()];
        c.time.push(f[2].parse().unwrap());
        c.flux.push(f[3].parse().unwrap());
    }
    out
}

fn methods() -> BTreeMap<String, Vec<Method>> {
    let mut out: BTreeMap<String, Vec<Method>> = BTreeMap::new();
    for line in METHODS.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        let list = out.entry(f[0].to_string()).or_default();
        if f[2] == "0" {
            list.push(Method {
                name: f[1].to_string(),
                values: Vec::new(),
                own_chi2: f[11].parse().unwrap(),
                errors: Vec::new(),
            });
        }
        let m = list.last_mut().unwrap();
        m.values.push(eight(&f[3..11]));
        m.errors.push(eight(&f[15..23]));
    }
    out
}

/// The joint chi-squared of `values` (each light curve's) by this crate's
/// model.
fn chi_squared(curves: &[Curve], values: &[[f64; 8]]) -> Option<f64> {
    let mut total = 0.0;
    for (c, v) in curves.iter().zip(values) {
        let p = params(v)?;
        let times = c
            .time
            .iter()
            .map(|&t| Epoch::from_days(t).unwrap())
            .collect();
        let mut model = match c.exposure {
            Some(e) => TransitModel::with_exposure(times, e),
            None => TransitModel::new(times),
        };
        total += model
            .light_curve(p)
            .iter()
            .zip(&c.flux)
            .map(|(m, y)| ((v[7] * m - y) / c.sigma).powi(2))
            .sum::<f64>();
    }
    Some(total)
}

#[test]
fn against_batman_and_pytransit() {
    let methods = methods();
    for (name, (separate, curves)) in &cases() {
        let lcs: Vec<LightCurve> = curves
            .iter()
            .map(|c| {
                LightCurve::from_days(c.time.clone(), c.flux.clone(), vec![c.sigma; c.time.len()])
                    .unwrap()
            })
            .collect();
        let fits = curves
            .iter()
            .zip(&lcs)
            .map(|(c, lc)| {
                let mut fit = TransitFit::new(lc, params(&c.start).unwrap());
                if let Some(e) = c.exposure {
                    fit = fit.with_exposure(e);
                }
                for &p in &c.fixed {
                    fit = fit.with_fixed(p);
                }
                fit
            })
            .collect();
        let result = JointFit::new(fits)
            .unwrap()
            .with_separate_radius_ratios(*separate)
            .run()
            .unwrap();
        // Converged, or at the minimum on a bound (b = 0).
        assert!(
            matches!(
                result.termination(),
                Termination::Converged | Termination::PrecisionLimit
            ),
            "{name}"
        );
        let ours = result.chi_squared();
        let values: Vec<[f64; 8]> = result
            .results()
            .iter()
            .map(|r| std::array::from_fn(|i| r.value(CIRCULAR[i])))
            .collect();
        let check = chi_squared(curves, &values).unwrap();
        assert!((check - ours).abs() <= 1e-9 * ours.max(1.0), "{name}");
        eprintln!(
            "{name}: chi2 {ours:.10}, {} evaluations",
            result.evaluations()
        );
        for m in &methods[name] {
            let (excess, scale) = match chi_squared(curves, &m.values) {
                Some(c) => (c - ours, "ours"),
                None => (m.own_chi2 - ours, "own"),
            };
            assert!(
                excess >= -1e-9 * ours.max(1.0),
                "{name}, {}: {excess}",
                m.name
            );
            // Distance from our fit and the errors' agreement, every light
            // curve's every fitted parameter, t0 to the nearest transit.
            let (mut off, mut errors) = (0.0f64, 0.0f64);
            for ((r, v), e) in result.results().iter().zip(&m.values).zip(&m.errors) {
                for p in CIRCULAR {
                    let sd = r.estimate(p).error();
                    if sd == 0.0 {
                        continue;
                    }
                    let mut d = v[slot(p)] - r.value(p);
                    // The same transit, where t0's errors compare.
                    let period = r.value(Parameter::Period);
                    let same = (d / period).round() == 0.0;
                    if p == Parameter::MidTime {
                        d -= (d / period).round() * period;
                    }
                    if p == Parameter::ImpactParameter {
                        d = v[4].abs() - r.value(p);
                    }
                    off = off.max((d / sd).abs());
                    if p != Parameter::MidTime || same {
                        let ratio = (e[slot(p)] / sd - 1.0).abs();
                        errors = errors.max(ratio);
                    }
                }
            }
            if off < 1e-2 {
                assert!(errors < 1e-2, "{name}, {}: errors {errors}", m.name);
            }
            eprintln!(
                "  {:26} excess chi2 {excess:9.2e} ({scale:4})  off by {off:9.2e} sd  errors within {errors:.0e}",
                m.name
            );
        }
        if name.ends_with("noiseless") {
            for (r, c) in result.results().iter().zip(curves) {
                for p in CIRCULAR {
                    let mut d = r.value(p) - c.truth[slot(p)];
                    if p == Parameter::MidTime {
                        d -= (d / c.truth[1]).round() * c.truth[1];
                    }
                    assert!(d.abs() < 2e-5, "{p}: {d}");
                }
            }
        }
    }
}

/// On simulated noise the shared parameters' pulls have mean about 0 and
/// standard deviation about 1.
#[test]
fn pulls() {
    let blue = transit(1.3, 0.1, 0.6, 0.2);
    let red = transit(1.3, 0.1, 0.3, 0.25);
    let params = [
        (Parameter::RadiusRatio, 0.1),
        (Parameter::SemiMajorAxis, 10.0),
        (Parameter::ImpactParameter, 0.5),
    ];
    let mut pulls = vec![Vec::new(); params.len()];
    for seed in 1..=200u64 {
        let lc_blue = curve(blue, 1.0, (1.15, 0.002, 150), 5e-4, 2 * seed);
        let lc_red = curve(red, 1.0, (10.15, 0.002, 150), 5e-4, 2 * seed + 1);
        let result = JointFit::new(vec![
            TransitFit::new(&lc_blue, blue).with_fixed(Parameter::Period),
            TransitFit::new(&lc_red, red),
        ])
        .unwrap()
        .run()
        .unwrap();
        for (out, &(p, truth)) in pulls.iter_mut().zip(&params) {
            let e = result.results()[0].estimate(p);
            out.push((e.value() - truth) / e.error());
        }
    }
    for (p, (name, _)) in pulls.iter().zip(&params) {
        #[allow(clippy::cast_precision_loss)]
        let n = p.len() as f64;
        let mean = p.iter().sum::<f64>() / n;
        let sd = (p.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        eprintln!("{name}: pulls mean {mean:.3}, sd {sd:.3}");
        assert!(
            mean.abs() < 0.25 && (sd - 1.0).abs() < 0.25,
            "{name}: {mean} {sd}"
        );
    }
}

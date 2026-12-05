//! Radial velocities against exact references (mpmath, 40 digits): the
//! model at eccentricities to 1 - 1e-9, with exoplanet-core 0.4.0's on the
//! same inputs; and fits of synthetic datasets against their exact best
//! fits, with scipy's (least_squares, and minimize for jitter, on
//! exoplanet-core's model) from the same starting guesses.

use std::collections::BTreeMap;

use rustellar_orbit::{Kepler, Orbit, OrbitError, RvData, RvFit, RvParameter, Termination};

const VELOCITY: &str = include_str!("reference/rv_velocity.csv");
const POINTS: &str = include_str!("reference/rv_points.csv");
const GUESS: &str = include_str!("reference/rv_guess.csv");
const CASES: &str = include_str!("reference/rv_cases.csv");
const FIT: &str = include_str!("reference/rv_fit.csv");

fn fields(csv: &str) -> impl Iterator<Item = Vec<&str>> {
    csv.lines().skip(1).map(|l| l.split(',').collect())
}

fn num(s: &str) -> f64 {
    s.parse().unwrap()
}

#[test]
fn velocities_against_the_oracle_and_exoplanet_core() {
    // Each error over the velocity's own sensitivity to rounding its
    // inputs: K (1 + e), and dv/dM times the mean anomaly's size.
    let mut worst: BTreeMap<String, [f64; 2]> = BTreeMap::new();
    for f in fields(VELOCITY) {
        let [p, k, e, w, tc, t, exact, theirs] = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| num(f[i]));
        let orbit = Orbit::new(p, k, e, w, tc).unwrap();
        let a = Kepler::new(e).unwrap().anomalies(orbit.mean_anomaly(t));
        let root = (1.0 - e) * (1.0 + e);
        let distance = 1.0 - e * a.cos_eccentric();
        let g = root.sqrt() / (distance * distance);
        let phase = std::f64::consts::TAU * ((t - tc) / p).abs() + 4.0;
        let condition = k.abs().mul_add(1.0 + e, k.abs() * g * phase);
        let ours = (orbit.velocity(t) - exact).abs() / (f64::EPSILON * condition);
        let theirs = (theirs - exact).abs() / (f64::EPSILON * condition);
        let key = format!("e {e}");
        let slot = worst.entry(key).or_insert([0.0; 2]);
        slot[0] = slot[0].max(ours);
        slot[1] = slot[1].max(theirs);
    }
    eprintln!("velocity errors over their condition, in eps: ours, exoplanet-core");
    for (key, [ours, theirs]) in &worst {
        eprintln!("{key}: {ours:.2} {theirs:.3e}");
        assert!(*ours <= 4.0, "{key}: {ours}");
    }
}

struct Case {
    data: Vec<RvData>,
    guess: Vec<Orbit>,
    jitter: bool,
    trend: Option<f64>,
}

fn cases() -> BTreeMap<String, Case> {
    let mut out = BTreeMap::new();
    for f in fields(CASES) {
        let trend = (!f[4].is_empty()).then(|| num(f[4]));
        let datasets: usize = f[2].parse().unwrap();
        let mut data = Vec::new();
        for j in 0..datasets {
            let rows: Vec<Vec<&str>> = fields(POINTS)
                .filter(|r| r[0] == f[0] && r[1].parse::<usize>().unwrap() == j)
                .collect();
            let col = |i: usize| rows.iter().map(|r| num(r[i])).collect::<Vec<f64>>();
            data.push(RvData::new(col(2), col(3), col(4)).unwrap());
        }
        let guess = fields(GUESS)
            .filter(|r| r[0] == f[0])
            .map(|r| Orbit::new(num(r[2]), num(r[3]), num(r[4]), num(r[5]), num(r[6])).unwrap())
            .collect();
        out.insert(
            f[0].to_owned(),
            Case {
                data,
                guess,
                jitter: f[3] == "1",
                trend,
            },
        );
    }
    out
}

fn parameter(name: &str) -> Option<RvParameter> {
    let (head, tail) = name.split_at(name.find(|c: char| c.is_ascii_digit())?);
    let i: usize = tail.parse().ok()?;
    Some(match head {
        "P" => RvParameter::Period(i),
        "K" => RvParameter::SemiAmplitude(i),
        "h" => RvParameter::ECosOmega(i),
        "k" => RvParameter::ESinOmega(i),
        "tc" => RvParameter::TimeOfConjunction(i),
        "offset" => RvParameter::Offset(i),
        "jitter" => RvParameter::Jitter(i),
        _ => return None,
    })
}

#[test]
fn fits_against_the_exact_best_fits_and_scipy() {
    let cases = cases();
    let mut worst = [0.0_f64; 4];
    eprintln!("case: ours and scipy off the exact best fit, in standard errors; log-likelihoods");
    for (name, case) in &cases {
        let mut fit = RvFit::new(case.data.clone(), case.guess.clone()).unwrap();
        if case.jitter {
            fit = fit.with_jitter();
        }
        if let Some(t) = case.trend {
            fit = fit.with_trend(t);
        }
        let result = fit.run().unwrap();
        eprintln!(
            "{name}: {:?} after {} iterations",
            result.termination(),
            result.iterations()
        );
        assert_eq!(result.termination(), Termination::Converged, "{name}");
        let (mut ours_off, mut scipy_off, mut error_off) = (0.0_f64, 0.0_f64, 0.0_f64);
        for f in fields(FIT).filter(|r| r[0] == name) {
            let (exact, sigma, scipy) = (num(f[2]), num(f[3]), num(f[4]));
            if f[1] == "loglike" {
                let ours = result.log_likelihood();
                eprintln!(
                    "{name}: log-likelihood exact {exact:.12} ours {ours:.12} scipy {scipy:.12}"
                );
                assert!(ours >= exact - 1e-9 * exact.abs().max(1.0), "{name}");
                worst[3] = worst[3].max(exact - scipy);
                continue;
            }
            let p = if f[1] == "trend" {
                RvParameter::Trend
            } else {
                parameter(f[1]).unwrap()
            };
            let mut value = result.value(p).unwrap();
            let mut scipy = scipy;
            // A time of conjunction is defined to a whole period.
            if let RvParameter::TimeOfConjunction(i) = p {
                let period = result.orbits()[i].period();
                value -= ((value - exact) / period).round() * period;
                scipy -= ((scipy - exact) / period).round() * period;
            }
            if sigma == 0.0 {
                // A jitter at 0: its likelihood is flat to first order
                // there, so no error.
                assert!(value == 0.0 && scipy.abs() < 1e-3, "{name} {}", f[1]);
                assert!(result.standard_error(p).is_none());
                continue;
            }
            ours_off = ours_off.max((value - exact).abs() / sigma);
            scipy_off = scipy_off.max((scipy - exact).abs() / sigma);
            let error = result.standard_error(p).unwrap();
            error_off = error_off.max((error / sigma - 1.0).abs());
        }
        eprintln!("{name}: ours {ours_off:.2e} scipy {scipy_off:.2e}; errors off {error_off:.2e}");
        worst[0] = worst[0].max(ours_off);
        worst[1] = worst[1].max(scipy_off);
        worst[2] = worst[2].max(error_off);
    }
    eprintln!(
        "worst: ours {:.2e} scipy {:.2e} errors {:.2e} scipy log-likelihood short by {:.2e}",
        worst[0], worst[1], worst[2], worst[3]
    );
    assert!(worst[0] <= 1e-7, "{worst:?}");
    assert!(worst[2] <= 1e-6, "{worst:?}");
}

#[test]
fn a_noise_free_orbit_is_recovered_exactly() {
    let truth = [
        Orbit::new(3.3, 15.0, 0.0, 0.0, 0.4).unwrap(),
        Orbit::new(25.0, 40.0, 0.85, -2.0, 7.0).unwrap(),
    ];
    let time: Vec<f64> = (0..80).map(|i| 0.731 * f64::from(i * i) % 300.0).collect();
    let velocity = time
        .iter()
        .map(|&t| truth.iter().map(|o| o.velocity(t)).sum::<f64>() - 3.0)
        .collect();
    let data = RvData::new(time, velocity, vec![1.0; 80]).unwrap();
    let guess = vec![
        Orbit::new(3.3003, 12.0, 0.05, 1.0, 0.45).unwrap(),
        Orbit::new(25.01, 35.0, 0.8, -1.8, 7.3).unwrap(),
    ];
    let result = RvFit::new(vec![data], guess).unwrap().run().unwrap();
    let [a, b] = [result.orbits()[0], result.orbits()[1]];
    assert!((a.period() - 3.3).abs() < 1e-11 && (b.period() - 25.0).abs() < 1e-10);
    assert!(a.eccentricity() < 1e-10 && (b.eccentricity() - 0.85).abs() < 1e-11);
    assert!((b.argument_of_periastron() + 2.0).abs() < 1e-10);
    assert!((result.offsets()[0] + 3.0).abs() < 1e-10);
    assert!(result.chi_squared() < 1e-18, "{}", result.chi_squared());
    // e = 0: its error and w's are undefined.
    assert!(result.eccentricity_error(0).is_none() || a.eccentricity() > 0.0);
    assert!(result.eccentricity_error(1).unwrap() > 0.0);
}

#[test]
fn held_folded_and_circular() {
    let truth = Orbit::new(6.0, 20.0, 0.3, 1.0, 2.0).unwrap();
    let time: Vec<f64> = (0..30).map(|i| 1.37 * f64::from(i)).collect();
    let velocity: Vec<f64> = time.iter().map(|&t| truth.velocity(t)).collect();
    let data = RvData::new(time.clone(), velocity.clone(), vec![1.0; 30]).unwrap();
    // A held period stays.
    let guess = Orbit::new(6.01, 20.0, 0.3, 1.0, 2.0).unwrap();
    let r = RvFit::new(vec![data.clone()], vec![guess])
        .unwrap()
        .hold(RvParameter::Period(0))
        .unwrap()
        .run()
        .unwrap();
    assert_eq!(r.orbits()[0].period(), 6.01);
    assert_eq!(r.standard_error(RvParameter::Period(0)), Some(0.0));
    assert!(!r.parameters().contains(&RvParameter::Period(0)));
    // Started from K < 0 (and w + pi): ends with K > 0, the same orbit.
    let flipped = Orbit::new(6.0, -18.0, 0.3, 1.0 + std::f64::consts::PI, 2.0).unwrap();
    let r = RvFit::new(vec![data.clone()], vec![flipped])
        .unwrap()
        .run()
        .unwrap();
    let o = r.orbits()[0];
    assert!(o.semi_amplitude() > 0.0);
    assert!(
        (o.semi_amplitude() - 20.0).abs() < 1e-9 && (o.argument_of_periastron() - 1.0).abs() < 1e-9
    );
    assert!((o.time_of_periastron() - truth.time_of_periastron()).abs() % 6.0 < 1e-9);
    // Circular: e held at 0.
    let r = RvFit::new(vec![data.clone()], vec![guess])
        .unwrap()
        .circular(0)
        .unwrap()
        .run()
        .unwrap();
    assert_eq!(r.orbits()[0].eccentricity(), 0.0);
    // Errors.
    assert_eq!(
        RvFit::new(vec![data.clone()], vec![guess])
            .unwrap()
            .hold(RvParameter::Period(1))
            .unwrap_err(),
        OrbitError::Index
    );
    assert_eq!(
        RvFit::new(vec![data.clone()], vec![guess])
            .unwrap()
            .hold(RvParameter::Trend)
            .unwrap_err(),
        OrbitError::Index
    );
    assert_eq!(
        RvFit::new(vec![], vec![guess]).unwrap_err(),
        OrbitError::NoData
    );
    let few = RvData::new(time[..5].to_vec(), velocity[..5].to_vec(), vec![1.0; 5]).unwrap();
    assert_eq!(
        RvFit::new(vec![few], vec![guess])
            .unwrap()
            .run()
            .unwrap_err(),
        OrbitError::TooFewPoints
    );
    assert_eq!(
        RvData::new(vec![0.0], vec![1.0, 2.0], vec![1.0]).unwrap_err(),
        OrbitError::Lengths
    );
    assert_eq!(
        Orbit::new(0.0, 1.0, 0.0, 0.0, 0.0).unwrap_err(),
        OrbitError::Period
    );
    assert_eq!(
        Orbit::new(1.0, f64::NAN, 0.0, 0.0, 0.0).unwrap_err(),
        OrbitError::NotFinite
    );
}

// False-alarm probabilities: the extreme-value fit at least as good as
// scipy's, its tail as exact arithmetic, the permutation estimate the same
// on any number of threads, calibrated on noise, and small for a real
// transit.

use std::num::NonZeroUsize;

use rustellar_bls::{
    Bls, Durations, FalseAlarmOptions, Gev, LightCurve, LongestScale, Method, Periods,
    SearchOptions,
};

// ==========================
// Helper Functions
// ==========================

const SAMPLES: &str = include_str!("reference/gev_samples.csv");
const FITS: &str = include_str!("reference/gev_fits.csv");
const TAIL: &str = include_str!("reference/gev_tail.csv");

fn rows(csv: &str) -> impl Iterator<Item = Vec<&str>> {
    csv.lines()
        .filter(|line| !line.starts_with('#'))
        .skip(1)
        .map(|line| line.split(',').collect())
}

fn num(s: &str) -> f64 {
    s.parse().unwrap()
}

/// splitmix64, for the simulated curves.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next()
    }

    fn gauss(&mut self) -> f64 {
        let (u, v) = (self.next().max(1e-300), self.next());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// A sparse curve (visits every 20 to 80 days over 2000 days, 1 to 3 points
/// each) of white noise, with a box dip of `depth` every `period` days, 0.15
/// days long, if `depth` is above 0.
fn sparse_curve(rng: &mut Rng, period: f64, depth: f64) -> LightCurve {
    let mut time = vec![];
    let mut t = rng.uniform(0.0, 30.0);
    while t < 2000.0 {
        let k = [1, 1, 2, 2, 3][(rng.next() * 5.0) as usize];
        for j in 0..k {
            time.push(t + 0.074 * f64::from(j) + rng.uniform(0.0, 0.002));
        }
        t += rng.uniform(20.0, 80.0);
    }
    let flux = time
        .iter()
        .map(|&t| {
            let x = t / period - (t / period).round();
            let dip = if depth > 0.0 && x.abs() * period < 0.075 {
                depth
            } else {
                0.0
            };
            1.0 - dip + 1e-3 * rng.gauss()
        })
        .collect();
    let n = time.len();
    LightCurve::from_days(time, flux, vec![1e-3; n]).unwrap()
}

fn exact() -> SearchOptions {
    SearchOptions::default()
        .with_method(Method::Exact {
            min_in_transit: NonZeroUsize::new(3).unwrap(),
            longest_scale: Some(LongestScale::new(0.15).unwrap()),
        })
        .with_refine_peaks(0)
}

fn highest(bls: &Bls, periods: &Periods, durations: &Durations) -> f64 {
    bls.search(periods, durations, &exact())
        .unwrap()
        .power()
        .iter()
        .copied()
        .fold(0.0, f64::max)
}

fn trials(n: usize) -> FalseAlarmOptions {
    FalseAlarmOptions::default().with_trials(NonZeroUsize::new(n).unwrap())
}

// ==========================
// Tests
// ==========================

#[test]
fn the_fit_is_as_likely_as_scipys() {
    for r in rows(FITS) {
        let case = r[0];
        let values: Vec<f64> = rows(SAMPLES)
            .filter(|s| s[0] == case)
            .map(|s| num(s[1]))
            .collect();
        assert_eq!(values.len(), r[1].parse::<usize>().unwrap());
        let ours = Gev::fit(&values).unwrap();
        let theirs = num(r[8]);
        let nll = ours.negative_log_likelihood(&values);
        // The maximum is flat: a likelihood within 1e-9 of scipy's polished
        // one, or better, and the parameters near.
        assert!(
            nll <= theirs + 1e-9 * theirs.abs(),
            "{case}: {nll} > {theirs}"
        );
        let scale = num(r[6]);
        assert!(
            (ours.location - num(r[5])).abs() < 1e-3 * scale,
            "{case}: {ours:?}"
        );
        assert!((ours.scale / scale - 1.0).abs() < 1e-3, "{case}: {ours:?}");
        assert!((ours.shape - num(r[7])).abs() < 1e-3, "{case}: {ours:?}");
    }
}

#[test]
fn the_tail_is_exact() {
    for r in rows(TAIL) {
        let gev = Gev::new(num(r[0]), num(r[1]), num(r[2])).unwrap();
        let (z, want) = (num(r[3]), num(r[4]));
        let got = gev.exceedance(z);
        // A few roundings in ln, exp and expm1, times |ln(base) / shape|,
        // at most about 30 here.
        assert!((got / want - 1.0).abs() < 1e-13, "{r:?}: {got} vs {want}");
    }
    // Outside the support.
    let bounded = Gev::new(0.0, 1.0, -0.5).unwrap();
    assert_eq!(bounded.exceedance(3.0), 0.0);
    let heavy = Gev::new(0.0, 1.0, 0.5).unwrap();
    assert_eq!(heavy.exceedance(-3.0), 1.0);
}

#[test]
fn the_same_on_any_number_of_threads() {
    let mut rng = Rng(1);
    let lc = sparse_curve(&mut rng, 3.3, 0.0);
    let bls = Bls::new(&lc).unwrap();
    let periods = Periods::from_days(
        &(0..300)
            .map(|k| 1.0 + 0.013 * f64::from(k))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let durations = Durations::from_days(&[0.02, 1.0]).unwrap();
    let power = highest(&bls, &periods, &durations);
    let one = bls
        .false_alarm(
            &periods,
            &durations,
            &exact(),
            power,
            &trials(40).with_threads(NonZeroUsize::MIN),
        )
        .unwrap();
    let many = bls
        .false_alarm(
            &periods,
            &durations,
            &exact(),
            power,
            &trials(40).with_threads(NonZeroUsize::new(6).unwrap()),
        )
        .unwrap();
    assert_eq!(one, many);
    assert_eq!(one.maxima.len(), 40);
    assert_eq!(one.probability, (one.exceed + 1) as f64 / 41.0);
    let other = bls
        .false_alarm(
            &periods,
            &durations,
            &exact(),
            power,
            &trials(40).with_seed(9),
        )
        .unwrap();
    assert_ne!(one.maxima, other.maxima);
}

#[test]
fn calibrated_on_noise() {
    // On sparse noise, the permutation probability is below 0.1 for about a
    // tenth of the curves (at most, by construction).
    let mut rng = Rng(2);
    let periods = Periods::from_days(
        &(0..400)
            .map(|k| 0.8 + 0.02 * f64::from(k))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let durations = Durations::from_days(&[0.02, 1.0]).unwrap();
    let (n, mut low) = (100, 0);
    for k in 0..n {
        let lc = sparse_curve(&mut rng, 1.0, 0.0);
        let bls = Bls::new(&lc).unwrap();
        let power = highest(&bls, &periods, &durations);
        let fap = bls
            .false_alarm(
                &periods,
                &durations,
                &exact(),
                power,
                &trials(39).with_seed(k),
            )
            .unwrap();
        low += usize::from(fap.probability <= 0.1);
    }
    // Binomial(100, 0.1): mean 10, sd 3.
    assert!((1..=20).contains(&low), "{low} of {n}");
}

#[test]
fn the_tail_is_calibrated_on_denser_noise() {
    // 400 points over 100 days: the shuffles' highest powers vary
    // continuously, an extreme-value distribution is fitted, and its
    // probability is below 0.1 for about a tenth of noise curves.
    let mut rng = Rng(4);
    let periods = Periods::from_days(
        &(0..300)
            .map(|k| 1.0 + 0.03 * f64::from(k))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let durations = Durations::from_days(&[0.05, 0.2]).unwrap();
    let (n, mut low, mut fitted) = (100, 0, 0);
    for k in 0..n {
        let mut time: Vec<f64> = (0..400).map(|_| rng.uniform(0.0, 100.0)).collect();
        time.sort_by(f64::total_cmp);
        let flux = (0..400).map(|_| 1.0 + 1e-3 * rng.gauss()).collect();
        let lc = LightCurve::from_days(time, flux, vec![1e-3; 400]).unwrap();
        let bls = Bls::new(&lc).unwrap();
        let power = highest(&bls, &periods, &durations);
        let fap = bls
            .false_alarm(
                &periods,
                &durations,
                &exact(),
                power,
                &trials(60).with_seed(k),
            )
            .unwrap();
        if let Some(p) = fap.gev_probability() {
            fitted += 1;
            low += usize::from(p <= 0.1);
        }
    }
    assert!(fitted >= 95, "fitted {fitted} of {n}");
    assert!((2..=20).contains(&low), "{low} of {fitted}");
}

#[test]
fn small_for_a_real_transit() {
    let mut rng = Rng(3);
    let lc = sparse_curve(&mut rng, 2.0, 0.008);
    let bls = Bls::new(&lc).unwrap();
    let periods = Periods::from_days(
        &(0..400)
            .map(|k| 1.8 + 0.001 * f64::from(k))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let durations = Durations::from_days(&[0.02, 1.0]).unwrap();
    let power = highest(&bls, &periods, &durations);
    let fap = bls
        .false_alarm(&periods, &durations, &exact(), power, &trials(100))
        .unwrap();
    // No shuffle comes near it: the least the permutation can say.
    assert_eq!(fap.exceed, 0);
    assert_eq!(fap.probability, 1.0 / 101.0);
    if let Some(p) = fap.gev_probability() {
        assert!(p < 1e-4, "{fap:?}");
    }
}

#[test]
fn no_tail_when_the_shuffles_reach_the_same_box() {
    // Three low points among 60, and many periods: almost any three points
    // line up at some period, so most shuffles reach the same best box and
    // the observed power is no surprise. No extreme-value fit is made.
    let time: Vec<f64> = (0..60)
        .map(|i| 33.0 * f64::from(i) + 0.37 * f64::from(i * i % 13))
        .collect();
    let mut flux = vec![1.0; 60];
    for (k, f) in flux.iter_mut().enumerate() {
        *f += 1e-4 * ((k * 7919 % 61) as f64 / 61.0 - 0.5);
    }
    for k in [5, 23, 41] {
        flux[k] = 0.99;
    }
    let lc = LightCurve::from_days(time, flux, vec![1e-3; 60]).unwrap();
    let bls = Bls::new(&lc).unwrap();
    let periods = Periods::from_days(
        &(0..20_000)
            .map(|k| 0.5 + 0.000_5 * f64::from(k))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let durations = Durations::from_days(&[0.02, 1.0]).unwrap();
    let power = highest(&bls, &periods, &durations);
    let fap = bls
        .false_alarm(&periods, &durations, &exact(), power, &trials(30))
        .unwrap();
    assert!(fap.probability > 0.5, "{fap:?}");
    assert!(fap.gev.is_none());
}

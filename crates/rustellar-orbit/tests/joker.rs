//! The Joker's marginal likelihoods against exact ones (mpmath, 40 digits,
//! the dense formula) and thejoker 1.3.1's on the same samples; and its
//! rejection sampling against the likelihood-weighted prior.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use rustellar_orbit::{Joker, JokerPrior, PriorSample, RvData};

const POINTS: &str = include_str!("reference/joker_points.csv");
const CASES: &str = include_str!("reference/joker_cases.csv");
const SAMPLES: &str = include_str!("reference/joker_samples.csv");

fn fields(csv: &str) -> impl Iterator<Item = Vec<&str>> {
    csv.lines().skip(1).map(|l| l.split(',').collect())
}

fn num(s: &str) -> f64 {
    s.parse().unwrap()
}

fn jokers() -> BTreeMap<String, Joker> {
    let mut out = BTreeMap::new();
    for c in fields(CASES) {
        let datasets: usize = c[1].parse().unwrap();
        let data = (0..datasets)
            .map(|j| {
                let rows: Vec<Vec<&str>> = fields(POINTS)
                    .filter(|r| r[0] == c[0] && r[1].parse::<usize>().unwrap() == j)
                    .collect();
                let col = |i: usize| rows.iter().map(|r| num(r[i])).collect::<Vec<f64>>();
                RvData::new(col(2), col(3), col(4)).unwrap()
            })
            .collect();
        let mut prior =
            JokerPrior::new(num(c[2]), num(c[3]), num(c[4]), num(c[5]), num(c[6])).unwrap();
        if !c[7].is_empty() {
            prior = prior.with_trend(num(c[7])).unwrap();
        }
        let joker = Joker::new(data, prior)
            .unwrap()
            .with_reference_time(0.0)
            .unwrap();
        out.insert(c[0].to_owned(), joker);
    }
    out
}

fn sample(r: &[&str]) -> PriorSample {
    PriorSample {
        period: num(r[1]),
        eccentricity: num(r[2]),
        argument_of_periastron: num(r[3]),
        mean_anomaly: num(r[4]),
        jitter: num(r[5]),
    }
}

#[test]
fn marginal_likelihoods_against_exact_and_thejoker() {
    let jokers = jokers();
    // Per case: our worst error, thejoker's (jitter 0), thejoker's (jitter).
    let mut worst: BTreeMap<&str, [f64; 3]> = BTreeMap::new();
    for r in fields(SAMPLES) {
        let joker = &jokers[r[0]];
        let s = sample(&r);
        let exact = num(r[6]);
        let ours = joker.marginal_log_likelihood(&s);
        let slot = worst.entry(r[0]).or_insert([0.0; 3]);
        // In units of the rounding of a sum as large as the terms.
        let scale = exact.abs().max(1.0);
        slot[0] = slot[0].max((ours - exact).abs() / scale);
        if !r[7].is_empty() {
            let k = if s.jitter > 0.0 { 2 } else { 1 };
            slot[k] = slot[k].max((num(r[7]) - exact).abs() / scale);
        }
    }
    eprintln!(
        "relative error of the marginal log-likelihood: ours, thejoker (s = 0), thejoker (s > 0)"
    );
    for (case, [ours, theirs, jitter]) in &worst {
        eprintln!("{case}: {ours:.2e} {theirs:.2e} {jitter:.2e}");
        assert!(*ours < 3e-13, "{case}: {ours}");
    }
}

#[test]
fn the_same_on_any_number_of_threads() {
    let jokers = jokers();
    let joker = &jokers["two_datasets"];
    let samples = joker.prior_samples(5000, 9);
    let one = joker.marginal_log_likelihoods(&samples, NonZeroUsize::MIN);
    let four = joker.marginal_log_likelihoods(&samples, NonZeroUsize::new(4).unwrap());
    assert_eq!(one, four);
    let a = joker.rejection_sample(5000, 10, 9, NonZeroUsize::MIN);
    let b = joker.rejection_sample(5000, 10, 9, NonZeroUsize::new(3).unwrap());
    assert_eq!(a, b);
}

#[test]
fn rejection_sampling_is_fair() {
    // The kept samples' mean log period against the likelihood-weighted mean
    // over every prior sample: equal in expectation. Five velocities of
    // the single case.
    let rows: Vec<Vec<&str>> = fields(POINTS)
        .filter(|r| r[0] == "single")
        .take(5)
        .collect();
    let col = |i: usize| rows.iter().map(|r| num(r[i])).collect::<Vec<f64>>();
    // Errors of 2 km/s on a 6 km/s orbit: a broad, multimodal posterior.
    let data = RvData::new(col(2), col(3), vec![2.0; 5]).unwrap();
    let prior = JokerPrior::new(2.0, 1000.0, 30.0, 365.0, 50.0).unwrap();
    let joker = &Joker::new(vec![data], prior).unwrap();
    let n = 1 << 18;
    let samples = joker.prior_samples(n, 21);
    let ll = joker.marginal_log_likelihoods(&samples, NonZeroUsize::new(4).unwrap());
    let max = ll.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (mut weight, mut sum, mut square) = (0.0, 0.0, 0.0);
    for (s, &l) in samples.iter().zip(&ll) {
        let w = (l - max).exp();
        weight += w;
        sum += w * s.period.ln();
        square += w * s.period.ln() * s.period.ln();
    }
    let mean = sum / weight;
    let sd = (square / weight - mean * mean).max(0.0).sqrt();
    let run = joker.reject(&samples, &ll, usize::MAX, 21);
    let kept = run.samples();
    assert_eq!(kept.len(), run.accepted());
    assert!(run.accepted() > 20, "{}", run.accepted());
    #[allow(clippy::cast_precision_loss)]
    let count = kept.len() as f64;
    let ours = kept.iter().map(|k| k.orbit().period().ln()).sum::<f64>() / count;
    // Within five standard errors (the weights' own spread adds a little).
    assert!(
        (ours - mean).abs() <= 5.0 * sd / count.sqrt(),
        "{ours} against {mean} (sd {sd}, {count} kept)"
    );
    // Each kept orbit fits: its log-likelihood is within reach of the best.
    assert!(kept.iter().all(|k| k.log_likelihood() > max - 40.0));
    eprintln!(
        "kept {} of {n}; mean ln P {ours:.4} against {mean:.4} (sd {sd:.3})",
        kept.len()
    );
}

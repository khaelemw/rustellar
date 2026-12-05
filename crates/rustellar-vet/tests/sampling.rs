// Sampling aliases: the spectral window and its peaks against 40 digits
// (mpmath) on four sampling patterns; the true period recovered from a
// candidate at its sampling alias, nightly and sparse; the candidate kept
// when it is the true period; the options, the table's text and what
// cannot be measured.

use std::collections::BTreeMap;

use rustellar_vet::{
    Candidate, Epoch, LightCurve, SamplingOptions, Shape, TimeDelta, VetError, sampling_aliases,
    spectral_window, window_peaks,
};

// ==========================
// Helper Functions
// ==========================

const POINTS: &str = include_str!("reference/window_points.csv");
const VALUES: &str = include_str!("reference/window_values.csv");
const PEAKS: &str = include_str!("reference/window_peaks.csv");

fn days(d: f64) -> TimeDelta {
    TimeDelta::from_days(d).unwrap()
}

fn at(t: f64) -> Epoch {
    Epoch::from_days(t).unwrap()
}

/// Each reference case's light curve (the window needs only the times).
fn cases() -> BTreeMap<String, LightCurve> {
    let mut times: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for line in POINTS.lines().skip(1) {
        let (case, t) = line.split_once(',').unwrap();
        times
            .entry(case.to_string())
            .or_default()
            .push(t.parse().unwrap());
    }
    times
        .into_iter()
        .map(|(case, t)| {
            let n = t.len();
            let flux = (0..n)
                .map(|i| 1.0 + 1e-3 * f64::from(u32::try_from(i % 3).unwrap()))
                .collect();
            (case, LightCurve::from_days(t, flux, vec![1e-3; n]).unwrap())
        })
        .collect()
}

/// A window peak's frequency and power.
type Peak = (f64, f64);

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (1.0 - self.unit(), self.unit());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// A box transit of `depth` and `duration` every `period` from `t0` at
/// `time`, in Gaussian noise of `sigma`.
fn transits(
    time: Vec<f64>,
    period: f64,
    t0: f64,
    duration: f64,
    depth: f64,
    sigma: f64,
    rng: &mut Random,
) -> LightCurve {
    let half = 0.5 * period;
    let flux = time
        .iter()
        .map(|&t| {
            let dip = ((t - t0 + half).rem_euclid(period) - half).abs() < 0.5 * duration;
            1.0 + sigma * rng.normal() - if dip { depth } else { 0.0 }
        })
        .collect();
    let n = time.len();
    LightCurve::from_days(time, flux, vec![sigma; n]).unwrap()
}

/// Two hours a night (24 points) for `nights` nights, each night starting
/// 0.3 days in plus up to 0.02 days.
fn nightly(nights: u32, rng: &mut Random) -> Vec<f64> {
    (0..nights)
        .flat_map(|d| {
            let start = f64::from(d) + 0.3 + 0.02 * rng.unit();
            (0..24).map(move |i| start + f64::from(i) / 288.0)
        })
        .collect()
}

// ==========================
// Tests
// ==========================

#[test]
fn the_window_against_forty_digits() {
    let cases = cases();
    let mut by_case: BTreeMap<&str, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    for line in VALUES.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        let entry = by_case.entry(f[0]).or_default();
        entry.0.push(f[1].parse().unwrap());
        entry.1.push(f[2].parse().unwrap());
    }
    println!("window, largest error:");
    for (case, (freqs, want)) in by_case {
        let got = spectral_window(&cases[case], &freqs);
        let worst = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0, f64::max);
        println!("  {case:>8}: {worst:.0e}");
        for ((g, w), f) in got.iter().zip(&want).zip(&freqs) {
            // Each phase to a rounding of the cycles, the sum compensated:
            // a few roundings of 1 (the window's scale).
            assert!((g - w).abs() <= 4e-15, "{case} {f}: {g:e} {w:e}");
        }
    }
}

#[test]
fn the_window_peaks_against_forty_digits() {
    let cases = cases();
    let mut by_case: BTreeMap<&str, (f64, Vec<Peak>)> = BTreeMap::new();
    for line in PEAKS.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        let entry = by_case
            .entry(f[0])
            .or_insert((f[1].parse().unwrap(), vec![]));
        entry.1.push((f[2].parse().unwrap(), f[3].parse().unwrap()));
    }
    println!("window peaks, largest errors (frequency, power):");
    for (case, (fmax, want)) in by_case {
        let count = want.len().min(12);
        let got = window_peaks(&cases[case], fmax, count, 0.05);
        assert_eq!(got.len(), count, "{case}");
        let (mut df, mut dp) = (0.0_f64, 0.0_f64);
        for (g, &(f, p)) in got.iter().zip(&want) {
            df = df.max((g.frequency - f).abs() / f);
            dp = dp.max((g.power - p).abs());
            // The derivative's zero to a few roundings of its own scale.
            assert!(
                (g.frequency - f).abs() <= 1e-12 * f,
                "{case}: {g:?} {f} {p}"
            );
            assert!((g.power - p).abs() <= 4e-15, "{case}: {g:?} {f} {p}");
        }
        println!("  {case:>8}: {df:.0e} {dp:.0e}");
    }
}

#[test]
fn the_window_at_zero_mirrored_and_moved() {
    let lc = &cases()["sparse"];
    let w = spectral_window(lc, &[0.0, 0.37, -0.37]);
    assert!((w[0] - 1.0).abs() <= 1e-15);
    assert!((w[1] - w[2]).abs() <= 1e-15);
    // Every time later by 1000.25 days: the same window.
    let later: Vec<f64> = lc.time().iter().map(|t| t.as_days() + 1000.25).collect();
    let moved = LightCurve::from_days(later, lc.flux().to_vec(), lc.flux_err().to_vec()).unwrap();
    for f in [0.1, 1.3, 4.0] {
        let (a, b) = (
            spectral_window(lc, &[f])[0],
            spectral_window(&moved, &[f])[0],
        );
        assert!((a - b).abs() <= 1e-13, "{f}: {a} {b}");
    }
    // Even times 0.02 days apart repeat at 50 per day.
    let even = &cases()["even"];
    assert!((spectral_window(even, &[50.0])[0] - 1.0).abs() <= 1e-13);
    // Nothing asked or nothing to find.
    assert!(window_peaks(lc, 5.0, 0, 0.1).is_empty());
    assert!(window_peaks(lc, -1.0, 3, 0.1).is_empty());
    assert!(window_peaks(lc, f64::NAN, 3, 0.1).is_empty());
    assert!(window_peaks(lc, 5.0, 3, 1.1).is_empty());
}

#[test]
fn a_nightly_alias_points_to_the_true_period() {
    let mut rng = Random(7);
    let lc = transits(nightly(70, &mut rng), 2.7, 0.35, 0.06, 3e-3, 1e-3, &mut rng);
    // The search found 1 / (1 - 1 / 2.7) days.
    let found = Candidate::new(days(1.0 / (1.0 - 1.0 / 2.7)), at(0.35), days(0.06)).unwrap();
    let table = sampling_aliases(&lc, &found, Shape::BOX, SamplingOptions::default()).unwrap();
    assert!((table.window[0].frequency - 1.0).abs() < 1e-3, "{table}");
    let best = table.best().unwrap();
    let alias = best.alias.as_ref().unwrap();
    // As exact as the window's peak, which the two hours of each night
    // tilt below 1 per day: within the light curve's own precision (three
    // transits seen; a period search's step here is 6e-4 days).
    assert!(
        (alias.candidate.period().as_days() - 2.7).abs() < 5e-4,
        "{table}"
    );
    assert_eq!(
        (best.order, alias.delta_chi2 < -50.0),
        (-1, true),
        "{table}"
    );
    // The true period's transits carry the depth.
    assert!(
        (alias.fit.depth - 3e-3).abs() < 4.0 * alias.fit.depth_err,
        "{table}"
    );
    println!("{table}");
    // And from the true period, every alias fits worse.
    let truth = Candidate::new(days(2.7), at(0.35), days(0.06)).unwrap();
    let table = sampling_aliases(&lc, &truth, Shape::BOX, SamplingOptions::default()).unwrap();
    assert!(
        table.best().unwrap().alias.as_ref().unwrap().delta_chi2 > 50.0,
        "{table}"
    );
}

#[test]
fn a_sparse_scanning_alias_points_to_the_true_period() {
    // 400 pairs 0.074 days apart, the pairs 1 to 9 days apart, each on a
    // 0.25-day pattern: the window peaks at 4 per day. A 0.8% dip every
    // 3.3 days, 0.15 days long.
    let mut rng = Random(11);
    let mut time = vec![];
    let mut t = 0.0;
    for _ in 0..400 {
        t += 1.0 + 8.0 * rng.unit();
        let start = 0.25 * (t / 0.25_f64).floor() + 0.01 * rng.unit();
        time.extend([start, start + 0.074]);
    }
    let lc = transits(time, 3.3, 0.5, 0.15, 8e-3, 2e-3, &mut rng);
    let peaks = window_peaks(&lc, 4.5, 3, 0.1);
    assert!((peaks[0].frequency - 4.0).abs() < 1e-3, "{peaks:?}");
    // Found at 1 / (4 - 1 / 3.3) days.
    let f = 4.0 - 1.0 / 3.3;
    let found = Candidate::new(days(1.0 / f), at(0.5), days(0.15)).unwrap();
    let table = sampling_aliases(&lc, &found, Shape::BOX, SamplingOptions::default()).unwrap();
    let best = table.best().unwrap();
    let alias = best.alias.as_ref().unwrap();
    println!("{table}");
    assert!(
        (alias.candidate.period().as_days() - 3.3).abs() < 1e-3,
        "{table}"
    );
    assert!(alias.delta_chi2 < -25.0, "{table}");
}

#[test]
fn options_rows_and_the_table() {
    let mut rng = Random(3);
    let lc = transits(nightly(30, &mut rng), 2.7, 0.35, 0.06, 3e-3, 1e-3, &mut rng);
    let candidate = Candidate::new(days(2.7), at(0.35), days(0.06)).unwrap();
    let one = SamplingOptions::default().with_peaks(1);
    let table = sampling_aliases(&lc, &candidate, Shape::BOX, one).unwrap();
    assert_eq!((table.window.len(), table.rows.len()), (1, 2));
    let two = one.with_orders(2);
    let table = sampling_aliases(&lc, &candidate, Shape::BOX, two).unwrap();
    let orders: Vec<i32> = table.rows.iter().map(|r| r.order).collect();
    assert_eq!(orders, [-2, -1, 1, 2]);
    for row in &table.rows {
        let f = (1.0 / 2.7 + f64::from(row.order) * row.sampling).abs();
        assert!((row.frequency - f).abs() <= 1e-15, "{row:?}");
    }
    let none = SamplingOptions::default().with_peaks(0);
    let table = sampling_aliases(&lc, &candidate, Shape::BOX, none).unwrap();
    assert!(table.rows.is_empty() && table.best().is_none());
    let strict = SamplingOptions::default().with_min_power(0.999_999);
    assert!(
        sampling_aliases(&lc, &candidate, Shape::BOX, strict)
            .unwrap()
            .window
            .is_empty()
    );
    let text = sampling_aliases(&lc, &candidate, Shape::BOX, SamplingOptions::default())
        .unwrap()
        .to_string();
    assert!(text.starts_with("window peaks (c/d: power):"), "{text}");
    assert!(text.contains("candidate 2.700000 d"), "{text}");
    assert!(
        text.contains(" f_s (c/d)    k   period (d)      depth (ppm)"),
        "{text}"
    );
}

#[test]
fn what_cannot_be_measured() {
    let mut rng = Random(5);
    let lc = transits(nightly(30, &mut rng), 0.9, 0.35, 0.2, 3e-3, 1e-3, &mut rng);
    // A transit 0.2 days long every 0.9 days: at 1 / 0.9 + 1 per day the
    // period, 0.47 days, is still longer; at twice that, 0.34 days, too;
    // the row errors where the period reaches the duration.
    let candidate = Candidate::new(days(0.9), at(0.35), days(0.2)).unwrap();
    let options = SamplingOptions::default().with_peaks(1).with_orders(4);
    let table = sampling_aliases(&lc, &candidate, Shape::BOX, options).unwrap();
    let errors: Vec<_> = table
        .rows
        .iter()
        .filter_map(|r| r.alias.as_ref().err().map(|e| (r.order, *e)))
        .collect();
    assert!(
        errors.contains(&(4, VetError::DurationNotShorterThanPeriod)),
        "{errors:?}"
    );
    assert!(
        table
            .to_string()
            .contains("the duration must be shorter than the period")
    );
    // The candidate itself must be measurable.
    let empty = Candidate::new(days(2.7), at(0.0), days(0.01)).unwrap();
    let flat = LightCurve::from_days(vec![0.5, 0.6, 0.7], vec![1.0; 3], vec![1e-3; 3]).unwrap();
    assert!(sampling_aliases(&flat, &empty, Shape::BOX, SamplingOptions::default()).is_err());
}

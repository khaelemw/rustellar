// The exact method on sparse light curves (tens of points over 2000 days):
// at every period the same best box as exact rational arithmetic over every
// box, with and without a minimum number of points in transit.

use std::num::NonZeroUsize;

use rustellar_bls::{Bls, Durations, Method, SearchOptions};
use rustellar_core::{Device, LightCurve, Periods};

// ==========================
// Helper Functions
// ==========================

const POINTS: &str = include_str!("reference/sparse_points.csv");
const POWER: &str = include_str!("reference/sparse_power.csv");

fn rows(csv: &str) -> impl Iterator<Item = Vec<&str>> {
    csv.lines()
        .filter(|line| !line.starts_with('#'))
        .skip(1)
        .map(|line| line.split(',').collect())
}

fn curve(case: &str) -> LightCurve {
    let (mut time, mut flux, mut err) = (vec![], vec![], vec![]);
    for r in rows(POINTS).filter(|r| r[0] == case) {
        time.push(r[1].parse().unwrap());
        flux.push(r[2].parse().unwrap());
        err.push(r[3].parse().unwrap());
    }
    LightCurve::from_days(time, flux, err).unwrap()
}

fn exact(min_in_transit: usize) -> SearchOptions {
    SearchOptions::default()
        .with_method(Method::Exact {
            min_in_transit: NonZeroUsize::new(min_in_transit).unwrap(),
        })
        .with_refine_peaks(0)
}

// ==========================
// Tests
// ==========================

#[test]
fn power_matches_exact_arithmetic() {
    let mut checked = 0;
    for r in rows(POWER) {
        let lc = curve(r[0]);
        let period: f64 = r[1].parse().unwrap();
        let durations =
            Durations::from_days(&[r[2].parse().unwrap(), r[3].parse().unwrap()]).unwrap();
        let min: usize = r[4].parse().unwrap();
        let result = Bls::new(&lc)
            .unwrap()
            .search(
                &Periods::from_days(&[period]).unwrap(),
                &durations,
                &exact(min),
            )
            .unwrap();
        let context = format!("{} at {period} d, {}..{} d, min {min}", r[0], r[2], r[3]);
        if r[5].is_empty() {
            assert_eq!(result.power(), [0.0], "{context}");
            assert!(result.boxes()[0].is_none(), "{context}");
            continue;
        }
        let want: f64 = r[5].parse().unwrap();
        let n_in: usize = r[6].parse().unwrap();
        let found = result.boxes()[0].expect("a box");
        // The fall comes from compensated sums: a few roundings of itself.
        assert!(
            (result.power()[0] / want - 1.0).abs() < 1e-12,
            "{context}: {} vs {want}",
            result.power()[0]
        );
        assert_eq!(found.fit.n_in, n_in, "{context}");
        assert!(found.fit.n_in >= min, "{context}");
        // The box reported holds the points its fit says it does.
        let refit = found.transit.fit(&lc).unwrap();
        assert_eq!(refit.n_in, found.fit.n_in, "{context}");
        assert!((refit.delta_chi2 / want - 1.0).abs() < 1e-9, "{context}");
        // Its duration is within the range searched.
        let d = found.transit.duration().as_days();
        let (lo, hi): (f64, f64) = (r[2].parse().unwrap(), r[3].parse().unwrap());
        assert!(lo <= d && d <= hi, "{context}: duration {d}");
        checked += 1;
    }
    assert!(checked > 100, "only {checked} rows had a box");
}

#[test]
fn same_on_any_number_of_threads_and_any_device() {
    let lc = curve("transit_a");
    let periods: Vec<f64> = (0..500).map(|k| 3.0 + 0.001 * f64::from(k)).collect();
    let periods = Periods::from_days(&periods).unwrap();
    let durations = Durations::from_days(&[0.05, 0.3]).unwrap();
    let bls = Bls::new(&lc).unwrap();
    let one = bls
        .search(
            &periods,
            &durations,
            &exact(3).with_threads(NonZeroUsize::MIN),
        )
        .unwrap();
    for threads in [2, 7] {
        let many = bls
            .search(
                &periods,
                &durations,
                &exact(3).with_threads(NonZeroUsize::new(threads).unwrap()),
            )
            .unwrap();
        assert_eq!(one, many, "{threads} threads");
    }
    // The exact method runs on the CPU whatever the device asked for.
    let gpu = bls
        .search(&periods, &durations, &exact(3).with_device(Device::Gpu(0)))
        .unwrap();
    assert_eq!(gpu.device(), Device::Cpu);
    assert_eq!(gpu.power(), one.power());
}

#[test]
fn refined_peaks_hold_the_minimum_and_beat_the_grid() {
    let lc = curve("transit_a");
    let periods: Vec<f64> = (0..2000).map(|k| 3.1 + 0.0001 * f64::from(k)).collect();
    let periods = Periods::from_days(&periods).unwrap();
    let durations = Durations::from_days(&[0.05, 0.3]).unwrap();
    let result = Bls::new(&lc)
        .unwrap()
        .search(&periods, &durations, &exact(3).with_refine_peaks(3))
        .unwrap();
    assert!(!result.peaks().is_empty());
    for peak in result.peaks() {
        assert!(peak.best.fit.n_in >= 3);
        // The peaks compare by the exact power at their period.
        assert_eq!(peak.grid_objective, result.power()[peak.peak_index]);
        // Refining searches the same boxes and more periods.
        assert!(peak.best.fit.delta_chi2 >= peak.grid_objective * (1.0 - 1e-12));
    }
    // The injected transit holds 3 points; with 2000 trial periods, three
    // noisy points can line up better by chance (a false alarm, not a miss),
    // so only this holds: the best is never below the true box's exact
    // value (sparse_power.csv, transit_a at 3.217 days).
    let best = result.best().unwrap();
    assert!(best.fit.delta_chi2 >= 60.173_456_101_621_89 * (1.0 - 1e-12));
}

#[test]
fn a_box_must_hold_the_minimum() {
    // Five points, one low: with a minimum of 2 the low point must share
    // its box.
    let lc = LightCurve::from_days(
        vec![0.0, 10.1, 20.3, 30.2, 40.6],
        vec![1.0, 1.0, 0.98, 1.0, 1.0],
        vec![1e-3; 5],
    )
    .unwrap();
    let periods = Periods::from_days(&[7.0]).unwrap();
    let durations = Durations::from_days(&[0.1, 3.0]).unwrap();
    let bls = Bls::new(&lc).unwrap();
    let any = bls.search(&periods, &durations, &exact(1)).unwrap();
    assert_eq!(any.boxes()[0].unwrap().fit.n_in, 1);
    let two = bls.search(&periods, &durations, &exact(2)).unwrap();
    assert!(two.boxes()[0].unwrap().fit.n_in >= 2);
    assert!(two.power()[0] < any.power()[0]);
    // No box can hold all five and leave a point out.
    let five = bls.search(&periods, &durations, &exact(5)).unwrap();
    assert!(five.boxes()[0].is_none());
}

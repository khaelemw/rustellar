// The exact method on sparse light curves (tens of points over 2000 days):
// at every period the same best box as exact rational arithmetic over every
// box, with and without a minimum number of points in transit; never below
// Sparse BLS (Panahi & Zucker 2021); a longest box growing with the period;
// and, as a heavy study, injected transits on Ofir's grid.

use std::num::NonZeroUsize;

use rustellar_bls::{
    Bls, BlsError, Durations, LongestScale, Method, OfirPeriod, SearchOptions, TimeDelta,
};
use rustellar_core::{Device, LightCurve, Periods};

// ==========================
// Helper Functions
// ==========================

const POINTS: &str = include_str!("reference/sparse_points.csv");
const POWER: &str = include_str!("reference/sparse_power.csv");
const SBLS: &str = include_str!("reference/sbls_power.csv");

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
    scaled(min_in_transit, None)
}

fn scaled(min_in_transit: usize, scale: Option<f64>) -> SearchOptions {
    SearchOptions::default()
        .with_method(Method::Exact {
            min_in_transit: NonZeroUsize::new(min_in_transit).unwrap(),
            longest_scale: scale.map(|c| LongestScale::new(c).unwrap()),
        })
        .with_refine_peaks(0)
}

/// splitmix64, for the study's injections.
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

/// Visits every 20 to 80 days over 2000 days, each of 1 to 3 points 0.074
/// days apart, as in sparse_points.csv.
fn sparse_times(rng: &mut Rng) -> Vec<f64> {
    let mut times = vec![];
    let mut t = rng.uniform(0.0, 30.0);
    while t < 2000.0 {
        let k = [1, 1, 2, 2, 3][(rng.next() * 5.0) as usize];
        for j in 0..k {
            times.push(t + 0.074 * f64::from(j) + rng.uniform(0.0, 0.002));
        }
        t += rng.uniform(20.0, 80.0);
    }
    times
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

#[test]
fn never_below_sparse_bls() {
    // Sparse BLS's power, SR, is the chi-squared fall over the total weight,
    // with at least 3 points in a box and boxes up to 0.15 P^(1/3) days long.
    // Its boxes end halfway between points and are measured edge to edge;
    // ours hold any run spanning less than the longest, so ours try every
    // box it does and more: never lower, the same where the best box is
    // one it tries.
    for case in ["noise_a", "transit_a"] {
        let lc = curve(case);
        let total: f64 = lc.flux_err().iter().map(|e| 1.0 / (e * e)).sum();
        let (periods, sr): (Vec<f64>, Vec<f64>) = rows(SBLS)
            .filter(|r| r[0] == case)
            .map(|r| (r[1].parse::<f64>().unwrap(), r[2].parse::<f64>().unwrap()))
            .unzip();
        let result = Bls::new(&lc)
            .unwrap()
            .search(
                &Periods::from_days(&periods).unwrap(),
                &Durations::from_days(&[1e-9, 10.0]).unwrap(),
                &scaled(3, Some(0.15)),
            )
            .unwrap();
        let mut same = 0;
        for (k, (&p, &theirs)) in periods.iter().zip(&sr).enumerate() {
            let ours = result.power()[k] / total;
            // SBLS sums in plain doubles: a few 1e-13 of its value.
            assert!(
                ours >= theirs * (1.0 - 1e-10),
                "{case} at {p}: {ours} < {theirs}"
            );
            if theirs > 0.0 && (ours / theirs - 1.0).abs() < 1e-10 {
                same += 1;
            }
        }
        assert!(
            same * 10 >= periods.len() * 8,
            "{case}: {same} of {} the same",
            periods.len()
        );
    }
}

#[test]
fn the_longest_box_grows_with_the_period() {
    let lc = curve("transit_b");
    let days: Vec<f64> = (0..300).map(|k| 0.6 + 0.07 * f64::from(k)).collect();
    let (shortest, longest, c) = (0.01, 0.4, 0.15);
    let bls = Bls::new(&lc).unwrap();
    let together = bls
        .search(
            &Periods::from_days(&days).unwrap(),
            &Durations::from_days(&[shortest, longest]).unwrap(),
            &scaled(3, Some(c)),
        )
        .unwrap();
    // The same as each period searched with its own longest box.
    for (k, &p) in days.iter().enumerate() {
        let own = longest.min(c * p.cbrt());
        let alone = bls
            .search(
                &Periods::from_days(&[p]).unwrap(),
                &Durations::from_days(&[shortest, own]).unwrap(),
                &exact(3),
            )
            .unwrap();
        assert_eq!(together.power()[k], alone.power()[0], "at {p} d");
        if let Some(b) = together.boxes()[k] {
            assert!(b.transit.duration().as_days() <= own, "at {p} d");
        }
    }
    // Refined peaks keep to their own period's longest, to a hair.
    let refined = bls
        .search(
            &Periods::from_days(&days).unwrap(),
            &Durations::from_days(&[shortest, longest]).unwrap(),
            &scaled(3, Some(c)).with_refine_peaks(4),
        )
        .unwrap();
    for peak in refined.peaks() {
        let p = peak.best.transit.period().as_days();
        assert!(peak.best.transit.duration().as_days() <= c * p.cbrt() * (1.0 + 1e-6));
    }
}

#[test]
fn a_scaled_longest_must_fit_its_period() {
    let lc = curve("noise_a");
    let bls = Bls::new(&lc).unwrap();
    let durations = Durations::from_days(&[0.01, 5.0]).unwrap();
    // The longest given is above the shortest period, but scaled it fits.
    let periods = Periods::from_days(&[0.5, 3.0]).unwrap();
    assert!(
        bls.search(&periods, &durations, &scaled(3, Some(0.15)))
            .is_ok()
    );
    // Without the scale it does not.
    assert_eq!(
        bls.search(&periods, &durations, &exact(3)).unwrap_err(),
        BlsError::DurationNotShorterThanPeriod
    );
    // 1.0 * 0.5^(1/3) = 0.79 days is not shorter than 0.5 days.
    assert_eq!(
        bls.search(&periods, &durations, &scaled(3, Some(1.0)))
            .unwrap_err(),
        BlsError::DurationNotShorterThanPeriod
    );
    assert_eq!(
        LongestScale::new(-1.0).unwrap_err(),
        BlsError::NotPositive {
            name: "longest_scale"
        }
    );
    assert_eq!(
        LongestScale::new(f64::INFINITY).unwrap_err(),
        BlsError::NonFinite {
            name: "longest_scale"
        }
    );
}

#[test]
#[ignore = "heavy study: cargo test --release -p rustellar-bls -- --ignored"]
fn sparse_injections_on_ofirs_grid() {
    // Transits of signal to noise 8 to 14 with at least 3 points in them, on
    // sparse curves, searched over 0.5 to 20 days on Ofir's grid: the search
    // never misses the true box's strength (the grid is fine enough), and
    // what it gets wrong are false alarms, a stronger chance alignment.
    let mut rng = Rng(20_261_204);
    let durations = Durations::from_days(&[0.01, 10.0]).unwrap();
    let options = scaled(3, Some(0.15)).with_refine_peaks(5);
    let (n, mut recovered, mut grid_misses) = (100, 0, 0);
    for _ in 0..n {
        let (lc, period) = loop {
            let time = sparse_times(&mut rng);
            let period = rng.uniform(0.5f64.ln(), 20f64.ln()).exp();
            let b = rng.uniform(0.0, 0.7);
            // A Sun-like star's duration, 0.0757 P^(1/3) days across the middle.
            let duration = 0.0757 * period.cbrt() * (1.0 - b * b).sqrt();
            let t0 = rng.uniform(0.0, period);
            let inside: Vec<bool> = time
                .iter()
                .map(|t| {
                    let x = (t - t0) / period;
                    (x - x.round()).abs() * period < 0.5 * duration
                })
                .collect();
            let n_in = inside.iter().filter(|&&x| x).count();
            if n_in < 3 {
                continue;
            }
            let sigma = 1e-3;
            let depth = rng.uniform(8.0, 14.0) * sigma / (n_in as f64).sqrt();
            let flux = inside
                .iter()
                .map(|&i| 1.0 - if i { depth } else { 0.0 } + sigma * rng.gauss())
                .collect();
            let m = time.len();
            break (
                LightCurve::from_days(time, flux, vec![sigma; m]).unwrap(),
                period,
            );
        };
        let grid = OfirPeriod {
            minimum_period: Some(TimeDelta::from_days(0.5).unwrap()),
            maximum_period: Some(TimeDelta::from_days(20.0).unwrap()),
            ..OfirPeriod::default()
        }
        .periods(&lc)
        .unwrap();
        let bls = Bls::new(&lc).unwrap();
        let truth = bls
            .search(
                &Periods::from_days(&[period]).unwrap(),
                &durations,
                &scaled(3, Some(0.15)),
            )
            .unwrap()
            .power()[0];
        let best = *bls
            .search(&grid, &durations, &options)
            .unwrap()
            .best()
            .unwrap();
        if (best.transit.period().as_days() / period - 1.0).abs() < 1e-3 {
            recovered += 1;
        } else if best.fit.delta_chi2 < truth * (1.0 - 1e-9) {
            grid_misses += 1;
        }
    }
    assert_eq!(grid_misses, 0);
    // About half at this signal to noise: the rest are mostly false alarms.
    assert!(recovered >= 40, "{recovered} of {n}");
}

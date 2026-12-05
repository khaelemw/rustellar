//! `rustellar-orbit` against exoplanet-core and PyTransit: Kepler's equation
//! for n mean anomalies evenly over `[-pi, pi)` at one eccentricity, one
//! thread, from the mean anomalies to every anomaly (theirs: the true
//! anomaly's sine and cosine, or the true anomaly).
//!
//! Then the radial-velocity fits of rustellar-orbit's reference test,
//! against scipy fitting exoplanet-core's model from the same guesses.

use std::f64::consts::PI;
use std::fmt::Write;
use std::num::NonZeroUsize;

use std::time::Instant;

use rustellar_orbit::{Kepler, Orbit, RvData, RvFit};

use super::{Reference, best, package, seconds};

/// The sizes: a radial-velocity series, and a dense model grid.
pub const SIZES: [usize; 2] = [100, 1_000_000];
/// The eccentricities.
pub const ECCENTRICITIES: [f64; 4] = [0.1, 0.5, 0.9, 0.999];

/// The references' times, as the script that ran them recorded them.
#[must_use]
pub fn reference() -> &'static str {
    include_str!("../../data/speed_orbit.csv")
}

/// One time: a case (`100 e 0.5`) and seconds.
pub type Timing = (String, f64);

/// Every case timed: the best of `repeats` repeats, each the mean of as
/// many solves as take about 0.2 s.
///
/// # Panics
///
/// Never: every eccentricity is valid.
#[must_use]
pub fn run(repeats: usize) -> Vec<Timing> {
    let mut out = Vec::new();
    for n in SIZES {
        let small = |v: usize| f64::from(u32::try_from(v).expect("small"));
        let m: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI).mul_add(small(i) / small(n), -PI))
            .collect();
        for e in ECCENTRICITIES {
            let kepler = Kepler::new(e).expect("valid");
            let solve = || kepler.anomalies_many(&m, NonZeroUsize::MIN);
            let number = u32::try_from((1_000_000 / n).max(1)).expect("small");
            out.push((format!("{n} e {e}"), best(repeats, number, solve)));
        }
    }
    out
}

/// The README's table: nanoseconds per solve, this crate's and each
/// reference's.
#[must_use]
pub fn report(timings: &[Timing], references: &[Reference]) -> String {
    let exoplanet = package(references, "exoplanet-core");
    let pytransit = package(references, "PyTransit");
    let mut out = format!(
        "| Mean anomalies | e | rustellar-orbit | {exoplanet} | {pytransit} |\n|--:|--:|--:|--:|--:|\n"
    );
    let ns = |s: Option<f64>, n: usize| {
        s.map_or_else(
            || "-".to_owned(),
            |s| {
                format!(
                    "{:.0} ns",
                    s * 1e9 / f64::from(u32::try_from(n).expect("small"))
                )
            },
        )
    };
    for (case, s) in timings {
        let mut parts = case.split(' ');
        let n: usize = parts.next().and_then(|v| v.parse().ok()).unwrap_or(1);
        let e = parts.nth(1).unwrap_or("");
        writeln!(
            out,
            "| {n} | {e} | {} | {} | {} |",
            ns(Some(*s), n),
            ns(seconds(references, "exoplanet-core", case), n),
            ns(seconds(references, "PyTransit", case), n),
        )
        .expect("a string");
    }
    out
}

const RV_CASES: &str = include_str!("../../../rustellar-orbit/tests/reference/rv_cases.csv");
const RV_POINTS: &str = include_str!("../../../rustellar-orbit/tests/reference/rv_points.csv");
const RV_GUESS: &str = include_str!("../../../rustellar-orbit/tests/reference/rv_guess.csv");

/// The references' radial-velocity fits' times, as the script that ran
/// them recorded them.
#[must_use]
pub fn rv_reference() -> &'static str {
    include_str!("../../data/speed_orbit_rv.csv")
}

/// One radial-velocity case of rustellar-orbit's reference test: its name
/// and fit.
pub struct RvCase {
    /// The case's name.
    pub name: String,
    /// The fit, set up from the starting guesses.
    pub fit: RvFit,
}

/// The radial-velocity reference test's cases.
///
/// # Panics
///
/// If the reference files are malformed.
#[must_use]
pub fn rv_cases() -> Vec<RvCase> {
    let rows = |csv: &'static str| {
        csv.lines()
            .skip(1)
            .map(|l| l.split(',').collect::<Vec<_>>())
    };
    let num = |s: &str| -> f64 { s.parse().expect("a number") };
    rows(RV_CASES)
        .map(|c| {
            let datasets: usize = c[2].parse().expect("a count");
            let data = (0..datasets)
                .map(|j| {
                    let points: Vec<Vec<&str>> = rows(RV_POINTS)
                        .filter(|r| r[0] == c[0] && r[1].parse::<usize>().expect("an index") == j)
                        .collect();
                    let col = |i: usize| points.iter().map(|r| num(r[i])).collect::<Vec<f64>>();
                    RvData::new(col(2), col(3), col(4)).expect("valid")
                })
                .collect();
            let guess = rows(RV_GUESS)
                .filter(|r| r[0] == c[0])
                .map(|r| {
                    Orbit::new(num(r[2]), num(r[3]), num(r[4]), num(r[5]), num(r[6]))
                        .expect("valid")
                })
                .collect();
            let mut fit = RvFit::new(data, guess).expect("data");
            if c[3] == "1" {
                fit = fit.with_jitter();
            }
            if !c[4].is_empty() {
                fit = fit.with_trend(num(c[4]));
            }
            RvCase {
                name: format!("rv {}", c[0]),
                fit,
            }
        })
        .collect()
}

/// Every radial-velocity case timed, as the reference script times scipy's.
#[must_use]
pub fn run_rv(cases: &[RvCase], repeats: usize, budget: f64) -> Vec<Timing> {
    cases
        .iter()
        .map(|case| {
            let fit = || case.fit.run().expect("a fit");
            let start = Instant::now();
            let _ = fit();
            let once = start.elapsed().as_secs_f64().max(1e-6);
            #[expect(clippy::cast_possible_truncation, reason = "a small count")]
            #[expect(clippy::cast_sign_loss, reason = "positive")]
            let number = ((budget / once) as u32).max(1);
            (case.name.clone(), best(repeats, number, fit))
        })
        .collect()
}

/// The README's radial-velocity table: each case's fit by this crate and
/// by scipy on exoplanet-core's model.
#[must_use]
pub fn rv_report(timings: &[Timing], references: &[Reference]) -> String {
    let scipy = package(references, "scipy");
    let mut out = format!("| Case | rustellar-orbit | {scipy} |\n|---|--:|--:|\n");
    let ms = |s: Option<f64>| s.map_or_else(|| "-".to_owned(), |s| format!("{:.2} ms", s * 1e3));
    for (case, s) in timings {
        writeln!(
            out,
            "| {} | {} | {} |",
            case.trim_start_matches("rv ").replace('_', " "),
            ms(Some(*s)),
            ms(seconds(references, "scipy", case)),
        )
        .expect("a string");
    }
    out
}

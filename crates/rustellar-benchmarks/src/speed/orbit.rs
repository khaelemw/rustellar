//! `rustellar-orbit` against exoplanet-core and PyTransit: Kepler's equation
//! for n mean anomalies evenly over `[-pi, pi)` at one eccentricity, one
//! thread, from the mean anomalies to every anomaly (theirs: the true
//! anomaly's sine and cosine, or the true anomaly).

use std::f64::consts::PI;
use std::fmt::Write;
use std::num::NonZeroUsize;

use rustellar_orbit::Kepler;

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

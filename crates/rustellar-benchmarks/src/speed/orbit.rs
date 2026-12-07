//! `rustellar-orbit` against exoplanet-core and PyTransit: Kepler's equation
//! for n mean anomalies evenly over `[-pi, pi)` at one eccentricity, one
//! thread, from the mean anomalies to every anomaly (theirs: the true
//! anomaly's sine and cosine, or the true anomaly).
//!
//! Then the radial-velocity fits of rustellar-orbit's reference test,
//! against scipy fitting exoplanet-core's model from the same guesses; and
//! The Joker's marginal likelihoods against thejoker's; and astrometric
//! periodograms against numpy's least squares, and the background fit
//! against htof's; and the astrometric jitter's fits against scipy's.

use std::f64::consts::PI;
use std::fmt::Write;
use std::num::NonZeroUsize;

use std::time::Instant;

use rustellar_orbit::{
    AstrometricPeriodogram, Astrometry, JitterEstimate, Joker, JokerPrior, Kepler, Motion, Orbit,
    RvData, RvFit,
};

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

const JOKER_CASES: &str = include_str!("../../../rustellar-orbit/tests/reference/joker_cases.csv");
const JOKER_POINTS: &str =
    include_str!("../../../rustellar-orbit/tests/reference/joker_points.csv");

/// The prior samples per Joker timing, as the reference script.
pub const JOKER_SAMPLES: usize = 65_536;

/// thejoker's times, as the script that ran them recorded them.
#[must_use]
pub fn joker_reference() -> &'static str {
    include_str!("../../data/speed_orbit_joker.csv")
}

/// The Joker's marginal likelihoods over [`JOKER_SAMPLES`] prior samples
/// on one thread, for the single and trend cases of rustellar-orbit's
/// reference test: the best of `repeats`.
///
/// # Panics
///
/// If the reference files are malformed.
#[must_use]
pub fn run_joker(repeats: usize) -> Vec<Timing> {
    let rows = |csv: &'static str| {
        csv.lines()
            .skip(1)
            .map(|l| l.split(',').collect::<Vec<_>>())
    };
    let num = |s: &str| -> f64 { s.parse().expect("a number") };
    ["single", "trend"]
        .iter()
        .map(|&name| {
            let c = rows(JOKER_CASES).find(|r| r[0] == name).expect("a case");
            let points: Vec<Vec<&str>> = rows(JOKER_POINTS).filter(|r| r[0] == name).collect();
            let col = |i: usize| points.iter().map(|r| num(r[i])).collect::<Vec<f64>>();
            let data = RvData::new(col(2), col(3), col(4)).expect("valid");
            let mut prior = JokerPrior::new(num(c[2]), num(c[3]), num(c[4]), num(c[5]), num(c[6]))
                .expect("valid");
            if !c[7].is_empty() {
                prior = prior.with_trend(num(c[7])).expect("valid");
            }
            let joker = Joker::new(vec![data], prior)
                .expect("data")
                .with_reference_time(0.0)
                .expect("finite");
            let samples = joker.prior_samples(JOKER_SAMPLES, 1);
            let run = || joker.marginal_log_likelihoods(&samples, NonZeroUsize::MIN);
            (format!("joker {name}"), best(repeats, 1, run))
        })
        .collect()
}

/// The README's Joker table: nanoseconds per prior sample.
#[must_use]
pub fn joker_report(timings: &[Timing], references: &[Reference]) -> String {
    let thejoker = package(references, "thejoker");
    let mut out = format!("| Case | rustellar-orbit | {thejoker} |\n|---|--:|--:|\n");
    #[allow(clippy::cast_precision_loss)]
    let per = |s: Option<f64>| {
        s.map_or_else(
            || "-".to_owned(),
            |s| format!("{:.0} ns", s * 1e9 / JOKER_SAMPLES as f64),
        )
    };
    for (case, s) in timings {
        writeln!(
            out,
            "| {} | {} | {} |",
            case.trim_start_matches("joker "),
            per(Some(*s)),
            per(seconds(references, "thejoker", case)),
        )
        .expect("a string");
    }
    out
}

const ASTROMETRY_CASES: &str =
    include_str!("../../../rustellar-orbit/tests/reference/astrometry_cases.csv");
const ASTROMETRY_EPOCHS: &str =
    include_str!("../../../rustellar-orbit/tests/reference/astrometry_epochs.csv");

/// The astrometric periodogram's grid, as the reference script: periods,
/// eccentricities above zero, and times of periastron per eccentricity.
pub const ASTROMETRY_PERIODS: usize = 1000;
const ASTROMETRY_ECCENTRICITIES: [f64; 3] = [0.0, 0.3, 0.6];
const ASTROMETRY_PHASES: usize = 4;
/// Trials per periodogram: the circular orbit and each eccentricity's
/// phases at every period.
pub const ASTROMETRY_TRIALS: usize = ASTROMETRY_PERIODS * (1 + 2 * ASTROMETRY_PHASES);

/// numpy's and htof's times, as the script that ran them recorded them.
#[must_use]
pub fn astrometry_reference() -> &'static str {
    include_str!("../../data/speed_orbit_astrometry.csv")
}

/// Each case of rustellar-orbit's astrometry reference: the periodogram
/// over [`ASTROMETRY_TRIALS`] trials (`astrometry <case>`, seconds for
/// all), and the background's fit (`background <case>`, seconds per fit),
/// one thread.
#[must_use]
pub fn run_astrometry(repeats: usize) -> Vec<Timing> {
    let rows = |csv: &'static str| {
        csv.lines()
            .skip(1)
            .map(|l| l.split(',').collect::<Vec<_>>())
    };
    let num = |s: &str| -> f64 { s.parse().expect("a number") };
    let mut out = Vec::new();
    for c in rows(ASTROMETRY_CASES) {
        let epochs: Vec<Vec<&str>> = rows(ASTROMETRY_EPOCHS).filter(|r| r[0] == c[0]).collect();
        let col = |i: usize| epochs.iter().map(|r| num(r[i])).collect::<Vec<f64>>();
        let mut data = if c[1] == "positions" {
            Astrometry::positions(col(1), &col(2), &col(3), &col(4), &col(5), Some(&col(6)))
        } else {
            Astrometry::along_scan(col(1), &col(7), &col(8), &col(9))
        }
        .expect("valid");
        if !epochs[0][10].is_empty() {
            data = data.with_parallax_factors(col(10), col(11)).expect("valid");
        }
        let motion = if c[2] == "accelerated" {
            Motion::Accelerated
        } else {
            Motion::Linear
        };
        let search = AstrometricPeriodogram::new(data)
            .expect("enough data")
            .with_motion(motion)
            .expect("enough data")
            .with_reference_time(num(c[3]))
            .expect("finite")
            .with_eccentricities(ASTROMETRY_ECCENTRICITIES.to_vec(), ASTROMETRY_PHASES)
            .expect("valid");
        // Log-spaced from 20 to 3000, as numpy's geomspace.
        #[allow(clippy::cast_precision_loss)]
        let periods: Vec<f64> = (0..ASTROMETRY_PERIODS)
            .map(|k| 20.0 * (150.0_f64.ln() * k as f64 / (ASTROMETRY_PERIODS - 1) as f64).exp())
            .collect();
        let run = || search.run(&periods, NonZeroUsize::MIN).expect("runs");
        out.push((format!("astrometry {}", c[0]), best(repeats, 1, run)));
        if c[1] == "positions" {
            let fit = || search.fit_background().expect("fits");
            out.push((format!("background {}", c[0]), best(repeats, 100, fit)));
        }
    }
    out
}

/// The README's astrometry table: nanoseconds per periodogram trial, and
/// microseconds per background fit.
#[must_use]
pub fn astrometry_report(timings: &[Timing], references: &[Reference]) -> String {
    let numpy = package(references, "numpy");
    let htof = package(references, "htof");
    let mut out = format!(
        "| Case | rustellar-orbit | {numpy} | rustellar-orbit, background | {htof}, background |\n\
         |---|--:|--:|--:|--:|\n"
    );
    #[allow(clippy::cast_precision_loss)]
    let per = |s: Option<f64>| {
        s.map_or_else(
            || "-".to_owned(),
            |s| format!("{:.0} ns", s * 1e9 / ASTROMETRY_TRIALS as f64),
        )
    };
    let micro = |s: Option<f64>| s.map_or_else(|| "-".to_owned(), |s| format!("{:.1} µs", s * 1e6));
    for (case, s) in timings.iter().filter(|(c, _)| c.starts_with("astrometry ")) {
        let name = case.trim_start_matches("astrometry ");
        let background = format!("background {name}");
        let ours = timings.iter().find(|(c, _)| *c == background).map(|t| t.1);
        writeln!(
            out,
            "| {name} | {} | {} | {} | {} |",
            per(Some(*s)),
            per(seconds(references, "numpy", case)),
            micro(ours),
            micro(seconds(references, "htof", &background)),
        )
        .expect("a string");
    }
    out
}

const JITTER_CASES: &str =
    include_str!("../../../rustellar-orbit/tests/reference/astrometry_jitter_cases.csv");
const JITTER_EPOCHS: &str =
    include_str!("../../../rustellar-orbit/tests/reference/astrometry_jitter_epochs.csv");

/// scipy's jitter fits, as the script that ran them recorded them.
#[must_use]
pub fn jitter_reference() -> &'static str {
    include_str!("../../data/speed_orbit_jitter.csv")
}

/// Each case of rustellar-orbit's jitter reference, fitted with the
/// background alone and at the true orbit, by maximum likelihood and
/// restricted maximum likelihood (`jitter <case> <background|orbit>
/// <ml|reml>`, seconds per fit), one thread.
#[must_use]
pub fn run_jitter(repeats: usize) -> Vec<Timing> {
    let rows = |csv: &'static str| {
        csv.lines()
            .skip(1)
            .map(|l| l.split(',').collect::<Vec<_>>())
    };
    let num = |s: &str| -> f64 { s.parse().expect("a number") };
    let mut out = Vec::new();
    for c in rows(JITTER_CASES) {
        let epochs: Vec<Vec<&str>> = rows(JITTER_EPOCHS).filter(|r| r[0] == c[0]).collect();
        let col = |i: usize| epochs.iter().map(|r| num(r[i])).collect::<Vec<f64>>();
        let data = if c[1] == "positions" {
            Astrometry::positions(col(1), &col(2), &col(3), &col(4), &col(5), Some(&col(6)))
        } else {
            Astrometry::along_scan(col(1), &col(7), &col(8), &col(9))
        }
        .expect("valid")
        .with_parallax_factors(col(10), col(11))
        .expect("valid");
        let motion = if c[2] == "accelerated" {
            Motion::Accelerated
        } else {
            Motion::Linear
        };
        let search = AstrometricPeriodogram::new(data)
            .expect("enough data")
            .with_motion(motion)
            .expect("enough data")
            .with_reference_time(num(c[3]))
            .expect("finite");
        let (p, e, tp) = (num(c[4]), num(c[5]), num(c[6]));
        for (estimate, label) in [
            (JitterEstimate::MaximumLikelihood, "ml"),
            (JitterEstimate::Restricted, "reml"),
        ] {
            let background = || search.fit_background_with_jitter(estimate).expect("fits");
            out.push((
                format!("jitter {} background {label}", c[0]),
                best(repeats, 200, background),
            ));
            let orbit = || search.fit_with_jitter(p, e, tp, estimate).expect("fits");
            out.push((
                format!("jitter {} orbit {label}", c[0]),
                best(repeats, 200, orbit),
            ));
        }
    }
    out
}

/// The README's jitter table: microseconds per fit, ours and scipy's (BFGS
/// over every parameter; a bounded search in ln s with least squares
/// inside), by maximum likelihood and restricted maximum likelihood.
#[must_use]
pub fn jitter_report(timings: &[Timing], references: &[Reference]) -> String {
    let scipy = package(references, "scipy");
    let mut out = format!(
        "| Case | rustellar-orbit, ML | {scipy} BFGS, ML | {scipy} bounded, ML | rustellar-orbit, REML | {scipy} bounded, REML |\n\
         |---|--:|--:|--:|--:|--:|\n"
    );
    let micro = |s: Option<f64>| s.map_or_else(|| "-".to_owned(), |s| format!("{:.0} µs", s * 1e6));
    let ours = |case: &str| timings.iter().find(|(c, _)| c == case).map(|t| t.1);
    let cases: Vec<&str> = timings
        .iter()
        .filter_map(|(c, _)| c.strip_prefix("jitter ")?.strip_suffix(" ml"))
        .collect();
    for case in cases {
        writeln!(
            out,
            "| {case} | {} | {} | {} | {} | {} |",
            micro(ours(&format!("jitter {case} ml"))),
            micro(seconds(
                references,
                "scipy",
                &format!("jitter bfgs {case} ml")
            )),
            micro(seconds(
                references,
                "scipy",
                &format!("jitter bounded {case} ml")
            )),
            micro(ours(&format!("jitter {case} reml"))),
            micro(seconds(
                references,
                "scipy",
                &format!("jitter bounded {case} reml")
            )),
        )
        .expect("a string");
    }
    out
}

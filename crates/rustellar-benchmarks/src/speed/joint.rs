//! `rustellar-joint` against the same log-probability written with batman
//! (the transit) and exoplanet-core (the velocities), and with numpy (the
//! astrometry, its background marginalised) and exoplanet-core: the time
//! per evaluation, one thread, on the joint posteriors of rustellar-joint's
//! reference tests (a light curve of 400 points and 30 velocities from two
//! instruments; 40 astrometric positions and 40 velocities from two
//! instruments), at the truth and at points about it.

use std::fmt::Write;

use rustellar_core::LightCurve;
use rustellar_joint::{JointParams, JointPosterior};
use rustellar_mcmc::LogProbability;
use rustellar_orbit::{AstrometricPeriodogram, Astrometry, RvData};

use super::{Reference, best, package, seconds};

const LC: &str = include_str!("../../../rustellar-joint/tests/reference/joint_lc.csv");
const RV: &str = include_str!("../../../rustellar-joint/tests/reference/joint_rv.csv");
const LOGLIKE: &str = include_str!("../../../rustellar-joint/tests/reference/joint_loglike.csv");
const AST_RV: &str =
    include_str!("../../../rustellar-joint/tests/reference/joint_astrometry_rv.csv");
const AST_POSITIONS: &str =
    include_str!("../../../rustellar-joint/tests/reference/joint_astrometry_positions.csv");
const AST_LOGLIKE: &str =
    include_str!("../../../rustellar-joint/tests/reference/joint_astrometry_loglike.csv");

/// The evaluations per timing.
pub const EVALUATIONS: u32 = 300;

/// One timing: the case and seconds per evaluation.
pub type Timing = (String, f64);

/// The references' times, as the script that ran them recorded them.
#[must_use]
pub fn reference() -> &'static str {
    include_str!("../../data/speed_joint.csv")
}

/// The references' times for the astrometric posterior.
#[must_use]
pub fn astrometry_reference() -> &'static str {
    include_str!("../../data/speed_joint_astrometry.csv")
}

fn rows(text: &str) -> Vec<Vec<f64>> {
    text.lines()
        .skip(1)
        .map(|l| l.split(',').filter_map(|v| v.parse().ok()).collect())
        .collect()
}

/// The reference test's posterior.
fn posterior() -> JointPosterior {
    let lc = rows(LC);
    let col = |r: &[Vec<f64>], i: usize| r.iter().map(|v| v[i]).collect::<Vec<f64>>();
    let curve = LightCurve::from_days(col(&lc, 0), col(&lc, 1), col(&lc, 2)).expect("valid");
    let rv = rows(RV);
    let dataset = |j: f64| {
        #[allow(clippy::float_cmp)]
        let r: Vec<Vec<f64>> = rv.iter().filter(|v| v[0] == j).cloned().collect();
        RvData::new(col(&r, 1), col(&r, 2), col(&r, 3)).expect("valid")
    };
    JointPosterior::new()
        .with_light_curve(&curve, 0, None)
        .expect("band 0")
        .with_velocities(dataset(0.0), false)
        .expect("valid")
        .with_velocities(dataset(1.0), true)
        .expect("valid")
}

/// Seconds per evaluation: at the truth ("truth"), and over the reference's
/// 300 points about it ("about the truth").
#[must_use]
pub fn run(repeats: usize) -> Vec<Timing> {
    let post = posterior();
    let r: f64 = 0.65;
    let truth = JointParams {
        mid_time: 0.0,
        period: 4.2,
        eccentricity: 0.25,
        argument_of_periastron: 1.1,
        radius_ratio: 0.1,
        semi_major_axis: 12.0,
        impact_parameter: 0.4,
        limb_darkening: vec![(r * r, 0.4 / (2.0 * r))],
        baselines: vec![1.0],
        semi_amplitude: 40.0,
        offsets: vec![10.0, -20.0],
        jitters: vec![0.0, 5.0],
        trend: 0.0,
        ..Default::default()
    };
    let x = post.point(&truth).expect("lengths");
    let at_truth = best(repeats, EVALUATIONS, || post.log_probability(&x));
    let points: Vec<Vec<f64>> = rows(LOGLIKE)
        .into_iter()
        .map(|p| p[..14].to_vec())
        .collect();
    let about = best(repeats, 1, || {
        points.iter().map(|p| post.log_probability(p)).sum::<f64>()
    });
    #[allow(clippy::cast_precision_loss)]
    let per = about / points.len() as f64;
    vec![
        ("truth".to_owned(), at_truth),
        ("about the truth".to_owned(), per),
    ]
}

/// The README's table: microseconds per evaluation.
#[must_use]
pub fn report(timings: &[Timing], references: &[Reference]) -> String {
    let theirs = package(references, "batman");
    let mut out = format!("| Point | rustellar-joint | {theirs} |\n|---|--:|--:|\n");
    let micro = |s: Option<f64>| s.map_or_else(|| "-".to_owned(), |s| format!("{:.1} µs", s * 1e6));
    for (case, s) in timings {
        writeln!(
            out,
            "| {case} | {} | {} |",
            micro(Some(*s)),
            micro(seconds(references, "batman", case)),
        )
        .expect("a string");
    }
    out
}

fn col(r: &[Vec<f64>], i: usize) -> Vec<f64> {
    r.iter().map(|v| v[i]).collect()
}

/// The astrometric reference test's posterior.
fn astrometry_posterior() -> JointPosterior {
    let rv = rows(AST_RV);
    let dataset = |j: f64| {
        #[allow(clippy::float_cmp)]
        let r: Vec<Vec<f64>> = rv.iter().filter(|v| v[0] == j).cloned().collect();
        RvData::new(col(&r, 1), col(&r, 2), col(&r, 3)).expect("valid")
    };
    let a = rows(AST_POSITIONS);
    let data = Astrometry::positions(
        col(&a, 0),
        &col(&a, 1),
        &col(&a, 2),
        &col(&a, 3),
        &col(&a, 4),
        Some(&col(&a, 5)),
    )
    .expect("valid")
    .with_parallax_factors(col(&a, 6), col(&a, 7))
    .expect("valid");
    let likelihood = AstrometricPeriodogram::new(data)
        .expect("enough data")
        .with_reference_time(600.0)
        .expect("finite")
        .likelihood()
        .expect("not degenerate");
    JointPosterior::new()
        .with_velocities(dataset(0.0), false)
        .expect("valid")
        .with_velocities(dataset(1.0), true)
        .expect("valid")
        .with_astrometry(likelihood)
        .expect("no light curves")
}

/// Seconds per evaluation of the astrometric posterior: at the truth
/// ("truth") and over the reference's 300 points about it ("about the
/// truth").
#[must_use]
pub fn run_astrometry(repeats: usize) -> Vec<Timing> {
    let post = astrometry_posterior();
    let points: Vec<Vec<f64>> = rows(AST_LOGLIKE)
        .into_iter()
        .map(|p| p[..11].to_vec())
        .collect();
    let (period, e, k, cos_i) = (300.0, 0.3, 1500.0, -0.4f64);
    let a_sin_i = k * period * 86_400.0 * (1.0f64 - e * e).sqrt() / std::f64::consts::TAU;
    let truth = JointParams {
        mid_time: 600.0,
        period,
        eccentricity: e,
        argument_of_periastron: 2.0,
        semi_amplitude: k,
        offsets: vec![1.0, -5.0],
        jitters: vec![0.0, 4.0],
        astrometric_semi_major_axis: 10.0 * a_sin_i
            / (1.0 - cos_i * cos_i).sqrt()
            / 1.495_978_707e11,
        cos_inclination: cos_i,
        ascending_node: 1.0,
        ..Default::default()
    };
    let x = post.point(&truth).expect("lengths");
    let at_truth = best(repeats, EVALUATIONS, || post.log_probability(&x));
    let about = best(repeats, 1, || {
        points.iter().map(|p| post.log_probability(p)).sum::<f64>()
    });
    #[allow(clippy::cast_precision_loss)]
    let per = about / points.len() as f64;
    vec![
        ("truth".to_owned(), at_truth),
        ("about the truth".to_owned(), per),
    ]
}

/// The README's table for the astrometric posterior: microseconds per
/// evaluation.
#[must_use]
pub fn astrometry_report(timings: &[Timing], references: &[Reference]) -> String {
    let theirs = package(references, "numpy");
    let mut out = format!(
        "| Point | rustellar-joint | {theirs} |
|---|--:|--:|
"
    );
    let micro = |s: Option<f64>| s.map_or_else(|| "-".to_owned(), |s| format!("{:.1} µs", s * 1e6));
    for (case, s) in timings {
        writeln!(
            out,
            "| {case} | {} | {} |",
            micro(Some(*s)),
            micro(seconds(references, "numpy", case)),
        )
        .expect("a string");
    }
    out
}

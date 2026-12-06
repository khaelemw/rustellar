//! The joint posterior of astrometry and radial velocities against
//! references: the log-likelihood at 300 points against the exact value
//! (mpmath at 40 digits: the astrometric orbit from its three-dimensional
//! geometry with the background marginalised, and the velocities), numpy's
//! and exoplanet-core's alongside; and the posterior against zeus on the
//! same log-probability written in numpy, percentile by percentile.

use std::num::NonZeroUsize;

use rustellar_joint::{JointParams, JointPosterior};
use rustellar_mcmc::{Ensemble, Move};
use rustellar_orbit::{AstrometricPeriodogram, Astrometry, RvData};

const RV: &str = include_str!("reference/joint_astrometry_rv.csv");
const POSITIONS: &str = include_str!("reference/joint_astrometry_positions.csv");
const LOGLIKE: &str = include_str!("reference/joint_astrometry_loglike.csv");
const POSTERIOR: &str = include_str!("reference/joint_astrometry_posterior.csv");
const SPREAD: &str = include_str!("reference/joint_astrometry_spread.csv");

/// The reference time of the astrometric background.
const REFERENCE: f64 = 600.0;

fn rows(text: &str) -> Vec<Vec<f64>> {
    text.lines()
        .skip(1)
        .map(|l| l.split(',').filter_map(|v| v.parse().ok()).collect())
        .collect()
}

fn col(r: &[Vec<f64>], i: usize) -> Vec<f64> {
    r.iter().map(|v| v[i]).collect()
}

/// The reference's posterior: both velocity datasets (the second with
/// jitter) and the positions with their parallax factors.
fn posterior() -> JointPosterior {
    let rv = rows(RV);
    let dataset = |j: f64| {
        let r: Vec<Vec<f64>> = rv.iter().filter(|v| v[0] == j).cloned().collect();
        RvData::new(col(&r, 1), col(&r, 2), col(&r, 3)).unwrap()
    };
    let a = rows(POSITIONS);
    let data = Astrometry::positions(
        col(&a, 0),
        &col(&a, 1),
        &col(&a, 2),
        &col(&a, 3),
        &col(&a, 4),
        Some(&col(&a, 5)),
    )
    .unwrap()
    .with_parallax_factors(col(&a, 6), col(&a, 7))
    .unwrap();
    let likelihood = AstrometricPeriodogram::new(data)
        .unwrap()
        .with_reference_time(REFERENCE)
        .unwrap()
        .likelihood()
        .unwrap();
    JointPosterior::new()
        .with_velocities(dataset(0.0), false)
        .unwrap()
        .with_velocities(dataset(1.0), true)
        .unwrap()
        .with_astrometry(likelihood)
        .unwrap()
}

/// The truth: the star's semi-major axis on the sky from `K` at a parallax
/// of 10 mas, as the reference sets it.
fn truth() -> JointParams {
    let (period, e, k, cos_i) = (300.0, 0.3, 1500.0, -0.4f64);
    let a_sin_i = k * period * 86_400.0 * (1.0f64 - e * e).sqrt() / std::f64::consts::TAU;
    let alpha = 10.0 * a_sin_i / (1.0 - cos_i * cos_i).sqrt() / 1.495_978_707e11;
    JointParams {
        mid_time: 600.0,
        period,
        eccentricity: e,
        argument_of_periastron: 2.0,
        semi_amplitude: k,
        offsets: vec![1.0, -5.0],
        jitters: vec![0.0, 4.0],
        astrometric_semi_major_axis: alpha,
        cos_inclination: cos_i,
        ascending_node: 1.0,
        ..Default::default()
    }
}

#[test]
fn log_likelihoods_against_numpy_and_exact() {
    let post = posterior();
    let names: Vec<String> = post.coordinates().iter().map(|c| c.name()).collect();
    let header: Vec<&str> = LOGLIKE.lines().next().unwrap().split(',').collect();
    assert_eq!(names, header[..11]);
    let (mut ours_ast, mut numpy_ast) = (0.0f64, 0.0f64);
    let (mut ours_rv, mut theirs_rv) = (0.0f64, 0.0f64);
    for r in rows(LOGLIKE) {
        let ll = post.log_likelihoods(&r[..11]).unwrap();
        let exact = r[13];
        ours_ast = ours_ast.max((ll.astrometry.unwrap() - exact).abs());
        numpy_ast = numpy_ast.max((r[16] - exact).abs());
        for j in 0..2 {
            let exact = r[11 + j];
            ours_rv = ours_rv.max((ll.velocities[j] - exact).abs() / exact.abs());
            theirs_rv = theirs_rv.max((r[14 + j] - exact).abs() / exact.abs());
        }
    }
    eprintln!(
        "astrometry, worst error in ln L: ours {ours_ast:.2e}, numpy {numpy_ast:.2e}; velocities' relative error: ours {ours_rv:.2e}, exoplanet-core {theirs_rv:.2e}"
    );
    assert!(ours_ast < 2e-13, "{ours_ast}");
    assert!(ours_rv < 1e-13, "{ours_rv}");
}

/// The `q` percentile of `x` (sorted), linear between ranks as numpy's.
fn percentile(sorted: &[f64], q: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let at = q / 100.0 * (sorted.len() - 1) as f64;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let (i, t) = (at.floor() as usize, at.fract());
    if i + 1 < sorted.len() {
        t.mul_add(sorted[i + 1] - sorted[i], sorted[i])
    } else {
        sorted[i]
    }
}

/// Our posterior's percentiles against zeus's: the worst gap in the
/// reference's sigma beyond its own chains' spread, over the 16th to 84th
/// percentiles and over the 2.5th and 97.5th.
fn against_zeus(seed: u64, threads: usize) -> (f64, f64) {
    let post = posterior();
    let centre = post.point(&truth()).unwrap();
    let scale = [0.1, 0.01, 1e-3, 1e-3, 1.0, 0.5, 0.5, 0.5, 1e-3, 1e-3, 1e-3];
    let start = post.walkers(&centre, &scale, 40, seed).unwrap();
    let chain = Ensemble::new(start)
        .unwrap()
        .with_seed(seed + 1)
        .with_threads(NonZeroUsize::new(threads).unwrap())
        .with_moves(vec![
            (Move::differential_evolution(None, 1e-5).unwrap(), 0.8),
            (Move::snooker(1.7).unwrap(), 0.2),
        ])
        .unwrap()
        .run(&post, 20_000)
        .unwrap();
    let d = centre.len();
    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); d + 3];
    for x in chain.samples(5_000) {
        for (c, v) in columns.iter_mut().zip(x) {
            c.push(*v);
        }
        let node = post.params_at(x).unwrap().ascending_node;
        columns[d - 1].pop();
        columns[d - 1].push(node);
        columns[d].push(post.inclination(x).unwrap());
        columns[d + 1].push(post.orbital_parallax(x).unwrap());
        columns[d + 2].push(post.planet_mass(x, 1.0).unwrap());
    }
    let reference = rows(POSTERIOR);
    let spread = rows(SPREAD);
    let names: Vec<&str> = POSTERIOR
        .lines()
        .skip(1)
        .map(|l| l.split(',').next().unwrap())
        .collect();
    let (mut centre_gap, mut tail_gap) = (0.0f64, 0.0f64);
    for (i, mut ours) in columns.into_iter().enumerate() {
        ours.sort_by(f64::total_cmp);
        let theirs = &reference[i];
        let sigma = (theirs[3] - theirs[1]) / 2.0;
        for (j, q) in [2.5, 16.0, 50.0, 84.0, 97.5].into_iter().enumerate() {
            let gap = (((percentile(&ours, q) - theirs[j]) / sigma).abs() - spread[i][j]).max(0.0);
            if gap > 0.3 {
                eprintln!(
                    "  {} p{q}: {} against {} ({gap:.2} sigma beyond zeus's spread)",
                    names[i],
                    percentile(&ours, q),
                    theirs[j]
                );
            }
            if j == 0 || j == 4 {
                tail_gap = tail_gap.max(gap);
            } else {
                centre_gap = centre_gap.max(gap);
            }
        }
    }
    (centre_gap, tail_gap)
}

/// About twice the worst gaps over the seed sweep below (see the README).
const GAPS: (f64, f64) = (0.06, 0.08);

#[test]
fn the_posterior_matches_zeus() {
    let (centre, tail) = against_zeus(11, 8);
    eprintln!("worst gaps in sigma: 16-84th {centre:.3}, 2.5th and 97.5th {tail:.3}");
    assert!(centre < GAPS.0 && tail < GAPS.1, "{centre} {tail}");
}

/// The worst gaps over 20 seeds, from which the tolerances are set:
/// `SWEEP=1 cargo test --release -p rustellar-joint --test astrometry --
/// --ignored --nocapture seed_sweep`.
#[test]
#[ignore = "heavy: with SWEEP set, the worst gaps over 20 seeds"]
fn seed_sweep() {
    if std::env::var_os("SWEEP").is_none() {
        return;
    }
    let (mut c, mut t) = (Vec::new(), Vec::new());
    for seed in 0..20 {
        let (centre, tail) = against_zeus(100 + 7 * seed, 8);
        eprintln!("seed {seed}: {centre:.3} {tail:.3}");
        c.push(centre);
        t.push(tail);
    }
    c.sort_by(f64::total_cmp);
    t.sort_by(f64::total_cmp);
    eprintln!(
        "worst {:.3} {:.3}, median {:.3} {:.3}",
        c[19], t[19], c[10], t[10]
    );
}

//! The joint posterior against references: the log-likelihood at 300
//! points against the exact value (the light curve's from the orbit at 40
//! digits and exoplanet-core's full-precision flux, batman's alongside; the
//! velocities' at 40 digits, exoplanet-core's alongside); and the posterior
//! against zeus with batman and exoplanet-core on the same data, percentile
//! by percentile.

use std::num::NonZeroUsize;

use rustellar_core::LightCurve;
use rustellar_joint::{JointParams, JointPosterior};
use rustellar_mcmc::{Ensemble, Move};
use rustellar_orbit::RvData;

const LC: &str = include_str!("reference/joint_lc.csv");
const RV: &str = include_str!("reference/joint_rv.csv");
const LOGLIKE: &str = include_str!("reference/joint_loglike.csv");
const POSTERIOR: &str = include_str!("reference/joint_posterior.csv");
const SPREAD: &str = include_str!("reference/joint_spread.csv");

fn rows(text: &str) -> Vec<Vec<f64>> {
    text.lines()
        .skip(1)
        .map(|l| l.split(',').filter_map(|v| v.parse().ok()).collect())
        .collect()
}

/// The reference's posterior: the light curve, then both velocity datasets
/// (the second with jitter).
fn posterior() -> JointPosterior {
    let lc = rows(LC);
    let col = |r: &[Vec<f64>], i: usize| r.iter().map(|v| v[i]).collect::<Vec<f64>>();
    let curve = LightCurve::from_days(col(&lc, 0), col(&lc, 1), col(&lc, 2)).unwrap();
    let rv = rows(RV);
    let dataset = |j: f64| {
        let r: Vec<Vec<f64>> = rv.iter().filter(|v| v[0] == j).cloned().collect();
        RvData::new(col(&r, 1), col(&r, 2), col(&r, 3)).unwrap()
    };
    JointPosterior::new()
        .with_light_curve(&curve, 0, None)
        .unwrap()
        .with_velocities(dataset(0.0), false)
        .unwrap()
        .with_velocities(dataset(1.0), true)
        .unwrap()
}

fn truth() -> JointParams {
    let r: f64 = 0.4 + 0.25;
    JointParams {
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
    }
}

#[test]
fn log_likelihoods_against_batman_and_exact() {
    let post = posterior();
    let names: Vec<String> = post.coordinates().iter().map(|c| c.name()).collect();
    let header: Vec<&str> = LOGLIKE.lines().next().unwrap().split(',').collect();
    assert_eq!(names, header[..14]);
    let (mut ours_lc, mut batman_lc) = (0.0f64, 0.0f64);
    let (mut ours_rv, mut theirs_rv) = (0.0f64, 0.0f64);
    for r in rows(LOGLIKE) {
        let ll = post.log_likelihoods(&r[..14]).unwrap();
        let exact_lc = r[19];
        ours_lc = ours_lc.max((ll.light_curves[0] - exact_lc).abs());
        batman_lc = batman_lc.max((r[14] - exact_lc).abs());
        for j in 0..2 {
            let exact = r[15 + j];
            ours_rv = ours_rv.max((ll.velocities[j] - exact).abs() / exact.abs());
            theirs_rv = theirs_rv.max((r[17 + j] - exact).abs() / exact.abs());
        }
    }
    eprintln!(
        "light curve, worst error in ln L: ours {ours_lc:.2e}, batman {batman_lc:.2e}; velocities' relative error: ours {ours_rv:.2e}, exoplanet-core {theirs_rv:.2e}"
    );
    assert!(ours_lc < 1e-9, "{ours_lc}");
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
    let scale = [
        1e-4, 1e-4, 1e-3, 1e-3, 1e-4, 1e-3, 1e-3, 1e-3, 1e-3, 1e-5, 0.1, 0.1, 0.1, 0.1,
    ];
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
    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); d + 2];
    for x in chain.samples(5_000) {
        for (c, v) in columns.iter_mut().zip(x) {
            c.push(*v);
        }
        columns[d].push(post.stellar_density(x).unwrap());
        columns[d + 1].push(post.inclination(x).unwrap());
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
const GAPS: (f64, f64) = (0.15, 0.3);

#[test]
fn the_posterior_matches_zeus() {
    let (centre, tail) = against_zeus(11, 8);
    eprintln!("worst gaps in sigma: 16-84th {centre:.3}, 2.5th and 97.5th {tail:.3}");
    assert!(centre < GAPS.0 && tail < GAPS.1, "{centre} {tail}");
}

/// The worst gaps over 20 seeds, from which the tolerances are set:
/// `SWEEP=1 cargo test --release -p rustellar-joint --test joint --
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

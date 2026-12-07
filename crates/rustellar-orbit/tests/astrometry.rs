//! Astrometric orbits against exact values (mpmath, 50 digits): the fall
//! in chi^2 at 450 trials, numpy's alongside; the linear fit at the truth,
//! numpy's alongside; the background alone, numpy's and htof's alongside;
//! the orbit's offsets, orvara's alongside; and the likelihood's `chi^2` at
//! each trial's best orbit; and the jitter, by maximum likelihood and
//! restricted maximum likelihood, scipy's alongside; and fits with a jerk
//! in the motion, numpy's alongside.

use std::collections::BTreeMap;

use rustellar_orbit::{
    AstrometricOrbit, AstrometricPeriodogram, Astrometry, JitterEstimate, Motion,
};

const EPOCHS: &str = include_str!("reference/astrometry_epochs.csv");
const CASES: &str = include_str!("reference/astrometry_cases.csv");
const TRIALS: &str = include_str!("reference/astrometry_trials.csv");
const FIT: &str = include_str!("reference/astrometry_fit.csv");
const ORVARA: &str = include_str!("reference/astrometry_orvara.csv");
const JITTER_EPOCHS: &str = include_str!("reference/astrometry_jitter_epochs.csv");
const JITTER_CASES: &str = include_str!("reference/astrometry_jitter_cases.csv");
const JITTER: &str = include_str!("reference/astrometry_jitter.csv");
const JERK_EPOCHS: &str = include_str!("reference/astrometry_jerk_epochs.csv");
const JERK_CASES: &str = include_str!("reference/astrometry_jerk_cases.csv");
const JERK_FIT: &str = include_str!("reference/astrometry_jerk_fit.csv");

fn fields(csv: &str) -> impl Iterator<Item = Vec<&str>> {
    csv.lines().skip(1).map(|l| l.split(',').collect())
}

fn num(s: &str) -> f64 {
    s.parse().unwrap()
}

/// Each case's periodogram, with its truth `(P, e, t_p)`.
fn searches() -> BTreeMap<String, (AstrometricPeriodogram, [f64; 3])> {
    searches_of(CASES, EPOCHS)
}

fn searches_of(cases: &str, epochs: &str) -> BTreeMap<String, (AstrometricPeriodogram, [f64; 3])> {
    let mut out = BTreeMap::new();
    for c in fields(cases) {
        let rows: Vec<Vec<&str>> = fields(epochs).filter(|r| r[0] == c[0]).collect();
        let col = |i: usize| rows.iter().map(|r| num(r[i])).collect::<Vec<f64>>();
        let mut data = if c[1] == "positions" {
            Astrometry::positions(col(1), &col(2), &col(3), &col(4), &col(5), Some(&col(6)))
        } else {
            Astrometry::along_scan(col(1), &col(7), &col(8), &col(9))
        }
        .unwrap();
        if !rows[0][10].is_empty() {
            data = data.with_parallax_factors(col(10), col(11)).unwrap();
        }
        let motion = match c[2] {
            "static" => Motion::Static,
            "linear" => Motion::Linear,
            "jerk" => Motion::Jerk,
            _ => Motion::Accelerated,
        };
        let search = AstrometricPeriodogram::new(data)
            .unwrap()
            .with_motion(motion)
            .unwrap()
            .with_reference_time(num(c[3]))
            .unwrap();
        // A case with no orbit has no truth.
        let truth = |i: usize| c[i].parse().unwrap_or(f64::NAN);
        out.insert(c[0].to_owned(), (search, [truth(4), truth(5), truth(6)]));
    }
    out
}

/// `AstrometricLikelihood`'s `chi^2`, the background marginalised, at each
/// trial's best orbit: the exact `chi^2_0` less the exact fall.
#[test]
fn likelihood_chi_squared_against_exact() {
    let searches = searches();
    let likelihoods: BTreeMap<&str, _> = searches
        .iter()
        .map(|(case, (search, _))| (case.as_str(), search.likelihood().unwrap()))
        .collect();
    let mut worst: BTreeMap<&str, f64> = BTreeMap::new();
    for r in fields(TRIALS) {
        let (search, _) = &searches[r[0]];
        let exact = num(r[4]) - num(r[5]);
        let fit = search.fit(num(r[1]), num(r[2]), num(r[3])).unwrap();
        let ours = likelihoods[r[0]].chi_squared(fit.orbit().unwrap());
        let slot = worst.entry(r[0]).or_insert(0.0);
        *slot = slot.max((ours - exact).abs() / exact);
    }
    for (case, error) in &worst {
        eprintln!("likelihood chi^2 at each trial's best orbit, {case}: {error:.2e}");
        assert!(*error < 1e-13, "{case}: {error}");
    }
}

#[test]
fn fall_in_chi_squared_against_exact() {
    let searches = searches();
    // Per case: worst relative error, ours and numpy's; and in units of
    // chi^2_0's rounding.
    let mut worst: BTreeMap<&str, [f64; 4]> = BTreeMap::new();
    for r in fields(TRIALS) {
        let (search, _) = &searches[r[0]];
        let (chi0, exact) = (num(r[4]), num(r[5]));
        let ours = search
            .delta_chi_squared(num(r[1]), num(r[2]), num(r[3]))
            .unwrap();
        let slot = worst.entry(r[0]).or_insert([0.0; 4]);
        slot[0] = slot[0].max((ours - exact).abs() / exact);
        slot[1] = slot[1].max((num(r[6]) - exact).abs() / exact);
        slot[2] = slot[2].max((ours - exact).abs() / (chi0 * f64::EPSILON));
        slot[3] = slot[3].max((num(r[6]) - exact).abs() / (chi0 * f64::EPSILON));
    }
    eprintln!("fall in chi^2: relative error ours, numpy; in eps chi^2_0 ours, numpy");
    for (case, [ours, theirs, ours_eps, theirs_eps]) in &worst {
        eprintln!("{case}: {ours:.2e} {theirs:.2e} {ours_eps:.1} {theirs_eps:.1}");
        assert!(*ours < 1e-12, "{case}: {ours}");
    }
}

#[test]
fn linear_fits_against_exact() {
    let searches = searches();
    // Per case and fit (0 background, 1 orbit at the truth): worst error in
    // standard deviations, ours, numpy's, htof's.
    let mut worst: BTreeMap<(String, u8), [f64; 3]> = BTreeMap::new();
    let mut fits = BTreeMap::new();
    for r in fields(FIT) {
        let (search, [p, e, tp]) = &searches[r[0]];
        let orbit: u8 = r[1].parse().unwrap();
        let fit = fits.entry((r[0], orbit)).or_insert_with(|| {
            if orbit == 0 {
                search.fit_background().unwrap()
            } else {
                search.fit(*p, *e, *tp).unwrap()
            }
        });
        let j: usize = r[2].parse().unwrap();
        let (exact, sd) = (num(r[3]), num(r[4]));
        let ours = fit.value(fit.parameters()[j]).unwrap();
        // The covariance against the exact standard deviation.
        let ours_sd = fit.standard_error(fit.parameters()[j]).unwrap();
        assert!(
            (ours_sd - sd).abs() <= 1e-5 * sd,
            "{} {j}: {ours_sd} {sd}",
            r[0]
        );
        let slot = worst.entry((r[0].to_owned(), orbit)).or_insert([0.0; 3]);
        slot[0] = slot[0].max((ours - exact).abs() / sd);
        slot[1] = slot[1].max((num(r[5]) - exact).abs() / sd);
        if !r[6].is_empty() {
            slot[2] = slot[2].max((num(r[6]) - exact).abs() / sd);
        }
    }
    eprintln!("linear fits, worst error in standard deviations: ours, numpy, htof");
    for ((case, orbit), [ours, theirs, htof]) in &worst {
        eprintln!("{case} {orbit}: {ours:.2e} {theirs:.2e} {htof:.2e}");
        assert!(*ours < 1e-10, "{case} {orbit}: {ours}");
    }
}

#[test]
fn offsets_against_exact_and_orvara() {
    // Per eccentricity: the worst error over a, ours and orvara's.
    let mut worst: BTreeMap<String, [f64; 2]> = BTreeMap::new();
    for r in fields(ORVARA) {
        let v: Vec<f64> = r[1..].iter().map(|s| num(s)).collect();
        let orbit =
            AstrometricOrbit::from_campbell(v[0], v[1], v[2], v[3], v[4], v[5], v[6]).unwrap();
        let (ra, dec) = orbit.offset(v[7]);
        let slot = worst.entry(r[2].to_owned()).or_insert([0.0; 2]);
        slot[0] = slot[0]
            .max((ra - v[12]).abs() / v[3])
            .max((dec - v[13]).abs() / v[3]);
        slot[1] = slot[1]
            .max((v[10] - v[8]).abs() / v[3])
            .max((v[11] - v[9]).abs() / v[3]);
    }
    eprintln!("offsets, worst error over a: ours, orvara");
    for (e, [ours, theirs]) in &worst {
        eprintln!("e {e}: {ours:.2e} {theirs:.2e}");
        assert!(*ours < 2e-15, "e {e}: {ours}");
    }
}

/// The jitter against the exact estimate (mpmath, 50 digits, the slope of
/// the likelihood by numerical differentiation): the jitter within 1e-12
/// relative (0 exactly where it is 0), the log-likelihood at it within
/// 1e-12, the standard error within 1e-10; and better than scipy's
/// estimates (BFGS over every parameter, and a bounded search in ln s).
#[test]
fn jitter_against_exact() {
    let searches = searches_of(JITTER_CASES, JITTER_EPOCHS);
    let (mut ours, mut joint, mut profile) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut likelihood = 0.0_f64;
    // Per case and estimate: the worst of ours, scipy BFGS and scipy bounded.
    let mut table: BTreeMap<String, [f64; 3]> = BTreeMap::new();
    for r in fields(JITTER) {
        let (search, truth) = &searches[r[0]];
        let estimate = if r[2] == "ml" {
            JitterEstimate::MaximumLikelihood
        } else {
            JitterEstimate::Restricted
        };
        let fit = if r[1] == "0" {
            search.fit_background_with_jitter(estimate)
        } else {
            search.fit_with_jitter(truth[0], truth[1], truth[2], estimate)
        }
        .unwrap();
        let exact = num(r[3]);
        let label = format!("{} {} {}", r[0], r[1], r[2]);
        if exact == 0.0 {
            assert_eq!(fit.jitter(), 0.0, "{label}");
            assert_eq!(fit.jitter_standard_error(), None, "{label}");
        } else {
            let error = (fit.jitter() - exact).abs() / exact;
            assert!(error < 1e-12, "{label}: {error:e}");
            ours = ours.max(error);
            let se = num(r[5]);
            let se_error = (fit.jitter_standard_error().unwrap() - se).abs() / se;
            assert!(se_error < 1e-10, "{label}: {se_error:e}");
            let row = table.entry(format!("{} {}", r[0], r[2])).or_default();
            row[0] = row[0].max(error);
            if !r[6].is_empty() {
                let e = (num(r[6]) - exact).abs() / exact;
                joint = joint.max(e);
                row[1] = row[1].max(e);
            }
            let e = (num(r[8]) - exact).abs() / exact;
            profile = profile.max(e);
            row[2] = row[2].max(e);
        }
        let ll = num(r[4]);
        let ll_error = (fit.log_likelihood() - ll).abs() / ll.abs();
        assert!(ll_error < 1e-12, "{label}: {ll_error:e}");
        likelihood = likelihood.max(ll_error);
    }
    for (case, [a, b, c]) in &table {
        eprintln!("{case}: ours {a:.1e}, scipy BFGS {b:.1e}, scipy bounded {c:.1e}");
    }
    eprintln!(
        "jitter, worst relative error: ours {ours:.1e}, scipy BFGS {joint:.1e}, scipy bounded {profile:.1e}; log-likelihood {likelihood:.1e}"
    );
    assert!(ours < joint && ours < profile);
}

/// Fits with a jerk in the motion against the exact fit (mpmath, 50
/// digits): every parameter within 1e-12 of its standard deviation,
/// `chi^2` within 1e-12 relative; numpy's lstsq alongside.
#[test]
fn jerk_against_exact() {
    let searches = searches_of(JERK_CASES, JERK_EPOCHS);
    let (mut ours, mut numpy) = (0.0_f64, 0.0_f64);
    let mut fits = BTreeMap::new();
    for r in fields(JERK_FIT) {
        let (search, truth) = &searches[r[0]];
        let fit = fits.entry((r[0], r[1])).or_insert_with(|| {
            if r[1] == "0" {
                search.fit_background()
            } else {
                search.fit(truth[0], truth[1], truth[2])
            }
            .unwrap()
        });
        let j: usize = r[2].parse().unwrap();
        let parameter = fit.parameters()[j];
        let (exact, sd) = (num(r[3]), num(r[4]));
        let error = (fit.value(parameter).unwrap() - exact).abs() / sd;
        assert!(error < 1e-12, "{} {} {parameter:?}: {error:e}", r[0], r[1]);
        let se = fit.standard_error(parameter).unwrap();
        assert!((se - sd).abs() < 1e-6 * sd, "{} {parameter:?}", r[0]);
        ours = ours.max(error);
        numpy = numpy.max((num(r[5]) - exact).abs() / sd);
        let chi = num(r[6]);
        assert!((fit.chi_squared() - chi).abs() < 1e-12 * chi);
    }
    eprintln!("jerk fits, worst error in standard deviations: ours {ours:.1e}, numpy {numpy:.1e}");
}

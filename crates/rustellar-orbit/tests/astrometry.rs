//! Astrometric orbits against exact values (mpmath, 50 digits): the fall
//! in chi^2 at 450 trials, numpy's alongside; the linear fit at the truth,
//! numpy's alongside; the background alone, numpy's and htof's alongside;
//! the orbit's offsets, orvara's alongside; and the likelihood's `chi^2` at
//! each trial's best orbit.

use std::collections::BTreeMap;

use rustellar_orbit::{AstrometricOrbit, AstrometricPeriodogram, Astrometry, Motion};

const EPOCHS: &str = include_str!("reference/astrometry_epochs.csv");
const CASES: &str = include_str!("reference/astrometry_cases.csv");
const TRIALS: &str = include_str!("reference/astrometry_trials.csv");
const FIT: &str = include_str!("reference/astrometry_fit.csv");
const ORVARA: &str = include_str!("reference/astrometry_orvara.csv");

fn fields(csv: &str) -> impl Iterator<Item = Vec<&str>> {
    csv.lines().skip(1).map(|l| l.split(',').collect())
}

fn num(s: &str) -> f64 {
    s.parse().unwrap()
}

/// Each case's periodogram, with its truth `(P, e, t_p)`.
fn searches() -> BTreeMap<String, (AstrometricPeriodogram, [f64; 3])> {
    let mut out = BTreeMap::new();
    for c in fields(CASES) {
        let rows: Vec<Vec<&str>> = fields(EPOCHS).filter(|r| r[0] == c[0]).collect();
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
            _ => Motion::Accelerated,
        };
        let search = AstrometricPeriodogram::new(data)
            .unwrap()
            .with_motion(motion)
            .unwrap()
            .with_reference_time(num(c[3]))
            .unwrap();
        out.insert(c[0].to_owned(), (search, [num(c[4]), num(c[5]), num(c[6])]));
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

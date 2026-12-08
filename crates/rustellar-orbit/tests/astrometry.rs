//! Astrometric orbits against exact values (mpmath, 50 digits): the fall
//! in chi^2 at 450 trials, numpy's alongside; the linear fit at the truth,
//! numpy's alongside; the background alone, numpy's and htof's alongside;
//! the orbit's offsets, orvara's alongside; and the likelihood's `chi^2` at
//! each trial's best orbit; and the jitter, by maximum likelihood and
//! restricted maximum likelihood, scipy's alongside; and fits with a jerk
//! in the motion, numpy's alongside; and the periodogram's false-alarm
//! probabilities and levels, scipy's alongside; and fits with along-scan
//! parallax factors, numpy's and the factors' projection on the sky
//! alongside; and joint fits of two orbits, one or both known, numpy's
//! alongside.

use std::collections::BTreeMap;

use rustellar_orbit::{
    AstrometricOrbit, AstrometricPeriodogram, Astrometry, JitterEstimate, Motion, Noise,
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
const FAP: &str = include_str!("reference/astrometry_fap.csv");
const SCAN_PARALLAX_EPOCHS: &str = include_str!("reference/astrometry_scan_parallax_epochs.csv");
const SCAN_PARALLAX_CASES: &str = include_str!("reference/astrometry_scan_parallax_cases.csv");
const SCAN_PARALLAX_FIT: &str = include_str!("reference/astrometry_scan_parallax_fit.csv");
const KNOWN_EPOCHS: &str = include_str!("reference/astrometry_known_epochs.csv");
const KNOWN_CASES: &str = include_str!("reference/astrometry_known_cases.csv");
const KNOWN_FIT: &str = include_str!("reference/astrometry_known_fit.csv");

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
    // The jitter's column, in the cases that have one.
    let jitter = cases
        .lines()
        .next()
        .and_then(|h| h.split(',').position(|name| name == "jitter"));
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
        if rows[0].get(12).is_some_and(|f| !f.is_empty()) {
            data = data.with_along_scan_parallax_factors(col(12)).unwrap();
        }
        if let Some(s) = jitter.map(|j| c[j]).filter(|s| !s.is_empty()) {
            data = data.with_jitter(num(s)).unwrap();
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

/// Fits with along-scan parallax factors (with no jitter, and with one
/// fixed) against exact; numpy's alongside, and ours with the factors
/// projected on the sky instead (`ra = f sin(psi)`, `dec = f cos(psi)`).
#[test]
fn along_scan_parallax_against_exact() {
    let searches = searches_of(SCAN_PARALLAX_CASES, SCAN_PARALLAX_EPOCHS);
    // The same data with the factors projected on the sky.
    let projected: BTreeMap<&str, AstrometricPeriodogram> = fields(SCAN_PARALLAX_CASES)
        .map(|c| {
            let rows: Vec<Vec<&str>> = fields(SCAN_PARALLAX_EPOCHS)
                .filter(|r| r[0] == c[0])
                .collect();
            let col = |i: usize| rows.iter().map(|r| num(r[i])).collect::<Vec<f64>>();
            let (psi, f) = (col(9), col(12));
            let ra = psi.iter().zip(&f).map(|(p, f)| f * p.sin()).collect();
            let dec = psi.iter().zip(&f).map(|(p, f)| f * p.cos()).collect();
            let data = Astrometry::along_scan(col(1), &col(7), &col(8), &psi)
                .unwrap()
                .with_parallax_factors(ra, dec)
                .unwrap()
                .with_jitter(num(c[7]))
                .unwrap();
            let search = AstrometricPeriodogram::new(data)
                .unwrap()
                .with_reference_time(num(c[3]))
                .unwrap();
            (c[0], search)
        })
        .collect();
    let (mut ours, mut sky, mut numpy) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut fits = BTreeMap::new();
    for r in fields(SCAN_PARALLAX_FIT) {
        let (search, truth) = &searches[r[0]];
        let fit_of = |s: &AstrometricPeriodogram| {
            if r[1] == "0" {
                s.fit_background()
            } else {
                s.fit(truth[0], truth[1], truth[2])
            }
            .unwrap()
        };
        let (fit, other) = fits
            .entry((r[0], r[1]))
            .or_insert_with(|| (fit_of(search), fit_of(&projected[r[0]])));
        let j: usize = r[2].parse().unwrap();
        let parameter = fit.parameters()[j];
        let (exact, sd) = (num(r[3]), num(r[4]));
        let error = (fit.value(parameter).unwrap() - exact).abs() / sd;
        assert!(error < 1e-12, "{} {} {parameter:?}: {error:e}", r[0], r[1]);
        let se = fit.standard_error(parameter).unwrap();
        assert!((se - sd).abs() < 1e-6 * sd, "{} {parameter:?}", r[0]);
        ours = ours.max(error);
        sky = sky.max((other.value(parameter).unwrap() - exact).abs() / sd);
        numpy = numpy.max((num(r[5]) - exact).abs() / sd);
        let chi = num(r[6]);
        assert!((fit.chi_squared() - chi).abs() < 1e-12 * chi);
    }
    eprintln!(
        "along-scan parallax fits, worst error in standard deviations: ours {ours:.1e}, projected on the sky {sky:.1e}, numpy {numpy:.1e}"
    );
}

/// False-alarm probabilities and levels against the same formulas at 50
/// digits (mpmath; Baluev 2008 with four parameters at one frequency), for
/// probabilities from 0.5 to 1e-40, each noise; scipy's direct evaluation
/// alongside. Each error is over the probability's own sensitivity to
/// rounding the fall (`|d ln FAP / d ln fall|` times the float epsilon,
/// at least 1), in units of that.
#[test]
fn false_alarm_against_exact() {
    let searches = searches_of(JITTER_CASES, JITTER_EPOCHS);
    let (mut probability, mut level, mut scipy) = (0.0_f64, 0.0_f64, 0.0_f64);
    for r in fields(FAP) {
        let (search, _) = &searches[r[0]];
        let noise = if r[1] == "scaled" {
            Noise::Scaled
        } else {
            Noise::Known
        };
        let (p, exact_level, fall, exact) = (num(r[2]), num(r[3]), num(r[4]), num(r[5]));
        let fap = |x: f64| search.false_alarm_probability(x, 0.1, noise).unwrap();
        // The condition number of the probability in the fall.
        let h = 1e-10 * fall;
        let slope = ((fap(fall + h) / fap(fall - h)).ln() / (2.0 * h) * fall).abs();
        let unit = f64::EPSILON * slope.max(1.0);
        let error = (fap(fall) - exact).abs() / exact / unit;
        assert!(slope.is_finite(), "{} {} {p}", r[0], r[1]);
        assert!(error < 4.0, "{} {} {p}: {error}", r[0], r[1]);
        probability = probability.max(error);
        let theirs = (num(r[6]) - exact).abs() / exact / unit;
        scipy = scipy.max(theirs);
        let found = search.false_alarm_level(p, 0.1, noise).unwrap();
        let error = (found - exact_level).abs() / exact_level / f64::EPSILON;
        assert!(error < 4.0, "{} {} {p}: level {error}", r[0], r[1]);
        level = level.max(error);
    }
    eprintln!(
        "false alarms, worst error over its conditioning: ours {probability:.1}, scipy {scipy:.1e}; level {level:.1} eps"
    );
}

/// A small generator for the simulations: splitmix64, and normal deviates
/// by Box-Muller.
struct Gauss(u64);

impl Gauss {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        #[allow(clippy::cast_precision_loss)]
        let u = ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        u
    }

    fn normal(&mut self) -> f64 {
        let (a, b) = (self.uniform(), self.uniform());
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }
}

/// The fraction of `runs` simulations of noise alone whose highest peak's
/// false-alarm probability is at most each of `levels`, for each noise.
fn simulated(positions: bool, runs: usize, levels: &[f64]) -> Vec<(Noise, f64, f64)> {
    let mut rng = Gauss(0x5eed_0046_fa1e_a1a3);
    let n = 100;
    let mut time: Vec<f64> = (0..n).map(|_| 1500.0 * rng.uniform()).collect();
    time.sort_by(f64::total_cmp);
    let angle: Vec<f64> = (0..n)
        .map(|_| std::f64::consts::TAU * rng.uniform())
        .collect();
    let error: Vec<f64> = (0..n).map(|_| 0.05 + 0.1 * rng.uniform()).collect();
    let pa: Vec<f64> = time.iter().map(|t| (t / 58.1).sin()).collect();
    let pd: Vec<f64> = time.iter().map(|t| 0.4 * (t / 58.1).cos()).collect();
    let threads = std::thread::available_parallelism().unwrap();
    let mut found: Vec<(Noise, f64, Vec<f64>)> = Vec::new();
    let mut periods = Vec::new();
    for _ in 0..runs {
        let data = if positions {
            let ra: Vec<f64> = error.iter().map(|e| e * rng.normal()).collect();
            let dec: Vec<f64> = error.iter().map(|e| e * rng.normal()).collect();
            Astrometry::positions(time.clone(), &ra, &dec, &error, &error, None)
        } else {
            let w: Vec<f64> = error.iter().map(|e| e * rng.normal()).collect();
            Astrometry::along_scan(time.clone(), &w, &error, &angle)
        }
        .unwrap()
        .with_parallax_factors(pa.clone(), pd.clone())
        .unwrap();
        let search = AstrometricPeriodogram::new(data).unwrap();
        if periods.is_empty() {
            periods = search.periods(10.0, 3000.0, 5.0).unwrap();
        }
        let result = search.run(&periods, threads).unwrap();
        let peak = result.delta_chi_squared()[result.best()];
        for noise in [Noise::Scaled, Noise::Known] {
            let fap = search.false_alarm_probability(peak, 0.1, noise).unwrap();
            for &p in levels {
                match found.iter_mut().find(|f| f.0 == noise && f.1 == p) {
                    Some(f) => f.2.push(fap),
                    None => found.push((noise, p, vec![fap])),
                }
            }
        }
    }
    found
        .into_iter()
        .map(|(noise, p, faps)| {
            #[allow(clippy::cast_precision_loss)]
            let seen = faps.iter().filter(|&&f| f <= p).count() as f64 / faps.len() as f64;
            (noise, p, seen)
        })
        .collect()
}

/// In simulations of noise alone (100 along-scan measurements or 100
/// positions over 1,500 d, a proper motion and parallax; periods from 10
/// to 3,000 d), the fraction of highest peaks at a false-alarm probability
/// of at most `p` is at most `p` (it is an upper bound) and close to it
/// for small `p`. 3,000 runs each: `cargo test --release -- --ignored`.
#[test]
#[ignore = "slow: 6,000 periodograms"]
fn false_alarm_against_simulated_noise() {
    let runs = 3000;
    for positions in [false, true] {
        for (noise, p, seen) in simulated(positions, runs, &[0.5, 0.1, 0.01]) {
            #[allow(clippy::cast_precision_loss)]
            let sigma = (p * (1.0 - p) / runs as f64).sqrt();
            eprintln!("positions {positions} {noise:?} p {p}: seen {seen:.4} (sigma {sigma:.4})");
            assert!(seen <= p + 3.0 * sigma, "{noise:?} {p}: {seen}");
            assert!(seen >= 0.5 * p, "{noise:?} {p}: {seen}");
        }
    }
}

/// A light version of the above for every run: 150 along-scan runs at 0.5.
#[test]
fn false_alarm_against_a_few_simulations() {
    for (noise, p, seen) in simulated(false, 150, &[0.5]) {
        assert!(seen <= p + 0.13 && seen >= 0.25, "{noise:?} {p}: {seen}");
    }
}

/// Joint fits of two orbits against the exact fit (mpmath, 50 digits):
/// both known and the background alone fitted, or the first known and the
/// second the trial, give every parameter within 1e-12 of its standard
/// deviation and `chi^2` within 1e-12 relative; the orbits the other way
/// round give the same `chi^2`; and the likelihood with the first known
/// gives the fit's `chi^2` at the second's exact orbit. numpy's lstsq
/// alongside.
#[test]
fn known_orbits_against_exact() {
    let searches = searches_of(KNOWN_CASES, KNOWN_EPOCHS);
    let (mut ours, mut numpy) = (0.0_f64, 0.0_f64);
    for c in fields(KNOWN_CASES) {
        let (search, _) = &searches[c[0]];
        let a = (num(c[4]), num(c[5]), num(c[6]));
        let b = (num(c[7]), num(c[8]), num(c[9]));
        let rows: Vec<Vec<&str>> = fields(KNOWN_FIT).filter(|r| r[0] == c[0]).collect();
        let exact: Vec<f64> = rows.iter().map(|r| num(r[2])).collect();
        let sd: Vec<f64> = rows.iter().map(|r| num(r[3])).collect();
        let chi = num(rows[0][5]);
        let both = search
            .clone()
            .with_known_orbits(&[a, b])
            .unwrap()
            .fit_background()
            .unwrap();
        let first = search.clone().with_known_orbits(&[a]).unwrap();
        let trial = first.fit(b.0, b.1, b.2).unwrap();
        for fit in [&both, &trial] {
            assert_eq!(fit.parameters().len(), exact.len(), "{}", c[0]);
            for (j, &parameter) in fit.parameters().iter().enumerate() {
                let error = (fit.value(parameter).unwrap() - exact[j]).abs() / sd[j];
                assert!(error < 1e-12, "{} {parameter:?}: {error:e}", c[0]);
                let se = fit.standard_error(parameter).unwrap();
                assert!((se - sd[j]).abs() < 1e-6 * sd[j], "{} {parameter:?}", c[0]);
                ours = ours.max(error);
            }
            assert!((fit.chi_squared() - chi).abs() < 1e-12 * chi, "{}", c[0]);
        }
        for (j, r) in rows.iter().enumerate() {
            numpy = numpy.max((num(r[4]) - exact[j]).abs() / sd[j]);
        }
        // The fitted orbits are the exact constants.
        let n = exact.len();
        let constants = |k: usize| -> [f64; 4] { std::array::from_fn(|i| exact[k + i]) };
        let (ta, tb) = (constants(n - 8), constants(n - 4));
        for (orbit, truth) in [(&both.known_orbits()[0], ta), (&both.known_orbits()[1], tb)] {
            for (got, want) in orbit.thiele_innes().iter().zip(truth) {
                assert!(
                    (got - want).abs() < 1e-12 * want.abs().max(1e-3),
                    "{}",
                    c[0]
                );
            }
        }
        // The other way round.
        let swapped = search
            .clone()
            .with_known_orbits(&[b])
            .unwrap()
            .fit(a.0, a.1, a.2)
            .unwrap();
        assert!(
            (swapped.chi_squared() - chi).abs() < 1e-12 * chi,
            "{}",
            c[0]
        );
        // The likelihood with the first known, at the second's exact orbit.
        let orbit = AstrometricOrbit::from_thiele_innes(b.0, b.1, b.2, tb).unwrap();
        let at = first.likelihood().unwrap().chi_squared(&orbit);
        assert!(
            (at - chi).abs() < 1e-10 * chi,
            "{}: {at} against {chi}",
            c[0]
        );
    }
    eprintln!(
        "two-orbit fits, worst error in standard deviations: ours {ours:.1e}, numpy {numpy:.1e}"
    );
}

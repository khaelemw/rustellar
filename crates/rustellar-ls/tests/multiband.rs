// The multiband periodogram against the same least squares at 40 digits
// (mpmath, rounded once) on five seeded cases, every mean, model and
// normalisation, with astropy 7.2's LombScargleMultiband measured beside
// it; its peaks and each band's sinusoid against the same; and identities:
// one band is the single-band periodogram, independent bands add their
// powers, and a shared sinusoid never fits better than independent ones.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use rustellar_ls::{
    BandModel, Frequencies, LightCurve, LombScargle, LsError, Mean, Multiband, Normalization,
};

// ==========================
// Helper Functions
// ==========================

const POINTS: &str = include_str!("reference/ls_multiband_points.csv");
const POWERS: &str = include_str!("reference/ls_multiband_powers.csv");
const MODELS: &str = include_str!("reference/ls_multiband_models.csv");

const NORMALIZATIONS: [Normalization; 4] = [
    Normalization::Standard,
    Normalization::Model,
    Normalization::Log,
    Normalization::Psd,
];

/// Each case's bands, in order.
fn cases() -> BTreeMap<String, Vec<LightCurve>> {
    let mut columns: BTreeMap<String, BTreeMap<usize, [Vec<f64>; 3]>> = BTreeMap::new();
    for line in POINTS.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        let entry = columns
            .entry(f[0].to_string())
            .or_default()
            .entry(f[1].parse().unwrap())
            .or_default();
        for (column, v) in entry.iter_mut().zip(&f[2..]) {
            column.push(v.parse().unwrap());
        }
    }
    columns
        .into_iter()
        .map(|(case, bands)| {
            let curves = bands
                .into_values()
                .map(|[t, y, dy]| LightCurve::from_days(t, y, dy).unwrap())
                .collect();
            (case, curves)
        })
        .collect()
}

fn mean(name: &str) -> Mean {
    match name {
        "floating" => Mean::Floating,
        "subtracted" => Mean::Subtracted,
        _ => Mean::Zero,
    }
}

fn model(name: &str) -> BandModel {
    match name {
        "shared" => BandModel::Shared,
        _ => BandModel::Independent,
    }
}

struct Row {
    reduction: f64,
    chi2: f64,
    chi2_ref: f64,
    independence: f64,
    /// astropy's flexible method with its default regularisation and with
    /// none, standard normalisation (NaN where not computed).
    astropy: [f64; 2],
}

/// A (case, mean, model)'s key.
type Key = (String, String, String);

/// Each (case, mean, model)'s grid and rows.
fn rows() -> BTreeMap<Key, (f64, f64, Vec<Row>)> {
    let mut out: BTreeMap<_, (f64, f64, Vec<Row>)> = BTreeMap::new();
    for line in POWERS.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        let num = |k: usize| f[k].parse::<f64>().unwrap();
        let key = (f[0].to_string(), f[1].to_string(), f[2].to_string());
        let entry = out.entry(key).or_insert((num(3), num(4), Vec::new()));
        entry.2.push(Row {
            reduction: num(7),
            chi2: num(8),
            chi2_ref: num(9),
            independence: num(10),
            astropy: [num(11), num(12)],
        });
    }
    out
}

/// The exact power of a row, rounded once.
fn exact(row: &Row, normalization: Normalization) -> f64 {
    match normalization {
        Normalization::Standard => row.reduction / row.chi2_ref,
        Normalization::Model => row.reduction / row.chi2,
        Normalization::Log => (row.reduction / row.chi2).ln_1p(),
        _ => 0.5 * row.reduction,
    }
}

/// How far `got` may be from `want`: ten roundings of the peak, as for one
/// band, however nearly the fit's terms depend on each other (where they
/// do, the fit is made in double-double); for the normalisations that
/// divide by the chi-squared left, also as many roundings of the flux as
/// that is smaller than the reference's.
fn allowed(row: &Row, normalization: Normalization, want: f64, peak: f64) -> f64 {
    let base = 1e-14 * peak;
    match normalization {
        Normalization::Model | Normalization::Log => {
            base + 8.0 * f64::EPSILON * (row.chi2_ref / row.chi2).sqrt() * want
        }
        _ => base,
    }
}

/// Terms that depend on each other to below the kernels' accuracy (about
/// 4e-18): the exact fit there turns on digits no double-double holds.
fn degenerate(row: &Row) -> bool {
    row.independence < 1e-16
}

/// `|a - b|` over `scale`, or over `|b|` if larger; 0 where both are the
/// same infinity or both NaN (an error with no sinusoid to measure).
fn relative(a: f64, b: f64, scale: f64) -> f64 {
    if a == b || (a.is_nan() && b.is_nan()) {
        return 0.0;
    }
    (a - b).abs() / b.abs().max(scale).max(f64::MIN_POSITIVE)
}

/// A seeded light curve: `n` uneven times over `span` days from `start`,
/// a sinusoid of 0.83 cycles per day with `amplitude` and `phase`, noise,
/// and errors varying by a factor of 3.
fn curve(seed: u64, n: usize, start: f64, span: f64, amplitude: f64, phase: f64) -> LightCurve {
    let mut state = seed;
    let mut next = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut time: Vec<f64> = (0..n).map(|_| start + span * next()).collect();
    time.sort_by(f64::total_cmp);
    let flux = time
        .iter()
        .map(|&t| {
            1.0 + amplitude * (std::f64::consts::TAU * 0.83 * t + phase).sin()
                + 1e-3 * (next() - 0.5)
        })
        .collect();
    let err = (0..n).map(|_| 1e-3 * (0.5 + next())).collect();
    LightCurve::from_days(time, flux, err).unwrap()
}

// ==========================
// Tests
// ==========================

#[test]
fn exact_against_forty_digits_and_astropy() {
    let cases = cases();
    let mut skipped = 0;
    println!("max error / peak, standard normalisation, floating mean:");
    println!(
        "{:<8} {:<12} {:>9} {:>16} {:>16}",
        "case", "model", "ours", "astropy default", "astropy none"
    );
    for ((case, mean_name, model_name), (f0, df, rows)) in rows() {
        let mb = Multiband::new(&cases[&case], mean(&mean_name), model(&model_name)).unwrap();
        assert_eq!(mb.bands(), cases[&case].len());
        let want_ref = rows[0].chi2_ref;
        assert!(
            (mb.chi2_ref() - want_ref).abs() <= 1e-15 * want_ref,
            "{case} {mean_name}: {} {want_ref}",
            mb.chi2_ref()
        );
        let grid = Frequencies::uniform(f0, df, rows.len()).unwrap();
        skipped += rows.iter().filter(|r| degenerate(r)).count();
        for normalization in NORMALIZATIONS {
            let p = mb.power(&grid, normalization);
            let want: Vec<f64> = rows.iter().map(|r| exact(r, normalization)).collect();
            let peak = want.iter().copied().fold(0.0, f64::max);
            for (k, row) in rows.iter().enumerate() {
                let (got, want) = (p.power()[k], want[k]);
                if !degenerate(row) {
                    assert!(
                        (got - want).abs() <= allowed(row, normalization, want, peak),
                        "{case} {mean_name} {model_name} {normalization:?} {k}: {got:e} {want:e}"
                    );
                }
            }
            if normalization == Normalization::Standard && mean_name == "floating" {
                let worst = |value: &dyn Fn(usize) -> f64| {
                    (0..rows.len())
                        .filter(|&k| !degenerate(&rows[k]))
                        .map(|k| {
                            let e = (value(k) - want[k]).abs() / peak;
                            if e.is_nan() { f64::INFINITY } else { e }
                        })
                        .fold(0.0, f64::max)
                };
                let ours = worst(&|k| p.power()[k]);
                let theirs = [
                    worst(&|k| rows[k].astropy[0]),
                    worst(&|k| rows[k].astropy[1]),
                ];
                println!(
                    "{case:<8} {model_name:<12} {ours:>9.1e} {:>16.1e} {:>16.1e}",
                    theirs[0], theirs[1]
                );
                assert!(
                    ours <= theirs[0].min(theirs[1]).max(1e-15),
                    "{case} {model_name}"
                );
            }
        }
    }
    // None: even the few case at 2.5 cycles per day, whose terms are
    // independent only to about 1e-15, is fitted in double-double and
    // within ten roundings of the 40-digit power.
    assert_eq!(skipped, 0);
}

#[test]
fn peaks_and_models_against_forty_digits() {
    let cases = cases();
    let powers = rows();
    let mut worst = [0.0_f64; 6];
    let mut groups: BTreeMap<Key, Vec<Vec<&str>>> = BTreeMap::new();
    for line in MODELS.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        groups
            .entry((f[0].to_string(), f[1].to_string(), f[2].to_string()))
            .or_default()
            .push(f);
    }
    for ((case, mean_name, model_name), bands) in &groups {
        let curves = &cases[case];
        let mb = Multiband::new(curves, mean(mean_name), model(model_name)).unwrap();
        let (f0, df, rows) = &powers[&(case.clone(), mean_name.clone(), model_name.clone())];
        let grid = Frequencies::uniform(*f0, *df, rows.len()).unwrap();
        let periodogram = mb.power(&grid, Normalization::Standard);
        let num = |s: &str| s.parse::<f64>().unwrap();
        let (want_f, want_p) = (num(bands[0][4]), num(bands[0][5]));
        let first = curves
            .iter()
            .map(|c| c.time()[0].as_days())
            .fold(f64::INFINITY, f64::min);
        let last = curves
            .iter()
            .map(|c| c.time()[c.len() - 1].as_days())
            .fold(f64::NEG_INFINITY, f64::max);
        let span = last - first;
        let peak = mb
            .peaks(&periodogram, rows.len())
            .into_iter()
            .min_by(|a, b| {
                (a.frequency() - want_f)
                    .abs()
                    .total_cmp(&(b.frequency() - want_f).abs())
            })
            .unwrap();
        let e_f = (peak.frequency() - want_f).abs() * span;
        let e_p = (peak.power() - want_p).abs();
        worst[0] = worst[0].max(e_f);
        worst[1] = worst[1].max(e_p);
        assert!(
            e_f <= 1e-9 && e_p <= 1e-14,
            "{case} {mean_name} {model_name}: {} {want_f}, {} {want_p}",
            peak.frequency(),
            peak.power()
        );
        let fits = mb.models(want_f).unwrap();
        assert_eq!(fits.len(), bands.len());
        for (fit, row) in fits.iter().zip(bands) {
            assert!((fit.reference() - mb.centre()).abs() == 0.0);
            let amplitude = num(row[7]).hypot(num(row[8]));
            let errors = [
                relative(fit.offset(), num(row[6]), 0.0),
                relative(fit.cosine(), num(row[7]), amplitude).max(relative(
                    fit.sine(),
                    num(row[8]),
                    amplitude,
                )),
                relative(fit.offset_error(), num(row[9]), 0.0),
                relative(fit.amplitude_error(), num(row[10]), 0.0).max(relative(
                    fit.phase_error(),
                    num(row[11]),
                    0.0,
                )),
            ];
            for (w, e) in worst[2..].iter_mut().zip(errors) {
                *w = w.max(e);
            }
            assert!(
                errors.iter().all(|&e| e <= 1e-9),
                "{case} {mean_name} {model_name} band {}: {errors:?}",
                row[3]
            );
        }
    }
    println!(
        "peak frequency x T {:.0e}, power {:.0e}; offset {:.0e}, coefficients {:.0e}, \
         offset error {:.0e}, amplitude and phase errors {:.0e}",
        worst[0], worst[1], worst[2], worst[3], worst[4], worst[5]
    );
}

#[test]
fn one_band_is_the_single_band_periodogram() {
    let lc = curve(1, 200, 2_460_000.0, 30.0, 5e-3, 0.4);
    let grid = Frequencies::uniform(0.05, 0.003, 700).unwrap();
    for mean in [Mean::Floating, Mean::Subtracted, Mean::Zero] {
        let single = LombScargle::new(&lc, mean).unwrap();
        for model in [BandModel::Shared, BandModel::Independent] {
            let mb = Multiband::new(std::slice::from_ref(&lc), mean, model).unwrap();
            assert_eq!(mb.centre(), single.centre());
            assert_eq!(mb.chi2_ref(), single.chi2_ref());
            for normalization in NORMALIZATIONS {
                let a = mb.power(&grid, normalization);
                let b = single.power(&grid, normalization);
                assert_eq!(a, b, "{mean:?} {model:?} {normalization:?}");
                assert_eq!(mb.peaks(&a, 3), single.peaks(&b, 3));
            }
            let f = single.peaks(&single.power(&grid, Normalization::Standard), 1)[0].frequency();
            assert_eq!(mb.models(f).unwrap(), vec![single.model(f).unwrap()]);
        }
    }
}

#[test]
fn independent_bands_add_and_shared_never_fits_better() {
    let bands = [
        curve(2, 150, 100.0, 40.0, 4e-3, 0.0),
        curve(3, 60, 103.0, 30.0, 2e-3, 1.5),
        curve(4, 90, 95.0, 50.0, 6e-3, -0.7),
    ];
    let grid = Frequencies::uniform(0.02, 0.002, 900).unwrap();
    for mean in [Mean::Floating, Mean::Subtracted, Mean::Zero] {
        let independent = Multiband::new(&bands, mean, BandModel::Independent)
            .unwrap()
            .power(&grid, Normalization::Psd);
        let shared = Multiband::new(&bands, mean, BandModel::Shared)
            .unwrap()
            .power(&grid, Normalization::Psd);
        // The PSD is in the flux's own units, whatever each set-up's centre
        // and weight scale.
        let singles: Vec<_> = bands
            .iter()
            .map(|lc| {
                LombScargle::new(lc, mean)
                    .unwrap()
                    .power(&grid, Normalization::Psd)
            })
            .collect();
        for k in 0..grid.len() {
            let sum: f64 = singles.iter().map(|p| p.power()[k]).sum();
            let got = independent.power()[k];
            assert!(
                (got - sum).abs() <= 1e-12 * sum.max(1.0),
                "{mean:?} {k}: {got} {sum}"
            );
            assert!(
                shared.power()[k] <= got * (1.0 + 1e-12) + 1e-9,
                "{mean:?} {k}"
            );
        }
    }
}

#[test]
fn the_same_on_any_number_of_threads() {
    let bands = [
        curve(5, 400, 0.0, 60.0, 3e-3, 0.2),
        curve(6, 300, 5.0, 50.0, 2e-3, 0.9),
    ];
    let grid = Frequencies::uniform(0.01, 0.001, 3000).unwrap();
    for model in [BandModel::Shared, BandModel::Independent] {
        let one = Multiband::new(&bands, Mean::Floating, model)
            .unwrap()
            .with_threads(NonZeroUsize::MIN);
        let many = one.clone().with_threads(NonZeroUsize::new(7).unwrap());
        assert_eq!(many.threads().get(), 7);
        assert_eq!(one.model(), model);
        assert_eq!(one.mean(), Mean::Floating);
        for normalization in NORMALIZATIONS {
            assert_eq!(
                one.power(&grid, normalization),
                many.power(&grid, normalization)
            );
        }
    }
}

#[test]
fn errors() {
    assert_eq!(
        Multiband::new(&[], Mean::Floating, BandModel::Shared).unwrap_err(),
        LsError::NoBands
    );
    let flat = |n: usize, level: f64| {
        LightCurve::from_days(
            (0..n)
                .map(|i| f64::from(u32::try_from(i).unwrap()))
                .collect(),
            vec![level; n],
            vec![1e-3; n],
        )
        .unwrap()
    };
    // Each band constant, at different levels: nothing varies about each
    // band's own mean.
    let bands = [flat(10, 1.0), flat(8, 2.0)];
    assert_eq!(
        Multiband::new(&bands, Mean::Floating, BandModel::Shared).unwrap_err(),
        LsError::NoVariation
    );
    // About zero they vary.
    assert!(Multiband::new(&bands, Mean::Zero, BandModel::Shared).is_ok());
    let mb = Multiband::new(
        &[curve(7, 50, 0.0, 10.0, 1e-3, 0.0)],
        Mean::Floating,
        BandModel::Shared,
    )
    .unwrap();
    assert_eq!(
        mb.models(f64::NAN).unwrap_err(),
        LsError::NonFinite { name: "frequency" }
    );
    assert_eq!(
        mb.models(0.0).unwrap_err(),
        LsError::NotPositive { name: "frequency" }
    );
    assert_eq!(LsError::NoBands.to_string(), "at least one band is needed");
}

#[test]
fn fast_within_its_tolerance_of_forty_digits() {
    let cases = cases();
    println!("fast method, max error (standard), floating mean:");
    for ((case, mean_name, model_name), (f0, df, rows)) in rows() {
        let mb = Multiband::new(&cases[&case], mean(&mean_name), model(&model_name)).unwrap();
        let grid = Frequencies::uniform(f0, df, rows.len()).unwrap();
        let peak = rows
            .iter()
            .map(|r| exact(r, Normalization::Standard))
            .fold(0.0, f64::max);
        for tolerance in [1e-4, 1e-8, 1e-12] {
            let mut worst = 0.0_f64;
            for normalization in [Normalization::Standard, Normalization::Psd] {
                let p = mb.power_fast(&grid, normalization, tolerance).unwrap();
                // The tolerance is on the standard power; the PSD's is the
                // same times half the reference chi-squared.
                let scale = match normalization {
                    Normalization::Psd => 0.5 * rows[0].chi2_ref,
                    _ => 1.0,
                };
                for (k, row) in rows.iter().enumerate() {
                    let (got, want) = (p.power()[k], exact(row, normalization));
                    if normalization == Normalization::Standard {
                        worst = worst.max((got - want).abs());
                    }
                    assert!(
                        (got - want).abs()
                            <= tolerance * scale + allowed(row, normalization, want, peak * scale),
                        "{case} {mean_name} {model_name} {tolerance:e} {k}: {got:e} {want:e}"
                    );
                }
            }
            if mean_name == "floating" {
                println!("  {case:>8} {model_name:<12} tolerance {tolerance:e}: {worst:.0e}");
            }
        }
    }
}

#[test]
fn fast_every_mean_and_normalization_against_exact() {
    let bands = [
        curve(11, 700, 0.0, 80.0, 3e-3, 0.2),
        curve(12, 500, 3.0, 70.0, 2e-3, 1.1),
        // A band of one point: it adds nothing about its own offset.
        curve(13, 1, 10.0, 1.0, 2e-3, 0.0),
    ];
    let grid = Frequencies::uniform(0.002, 0.0011, 4001).unwrap();
    for model in [BandModel::Shared, BandModel::Independent] {
        for mean in [Mean::Floating, Mean::Subtracted, Mean::Zero] {
            let mb = Multiband::new(&bands, mean, model).unwrap();
            for tolerance in [1e-3, 1e-7, 1e-11] {
                for n in NORMALIZATIONS {
                    let fast = mb.power_fast(&grid, n, tolerance).unwrap();
                    let exact = mb.power(&grid, n);
                    assert_eq!(fast.frequencies(), exact.frequencies());
                    assert_eq!(fast.normalization(), n);
                    let top = exact.power().iter().copied().fold(0.0, f64::max);
                    // Standard within the tolerance; the others scaled by
                    // their own size.
                    let limit = match n {
                        Normalization::Standard => tolerance,
                        _ => 1e3 * tolerance * top.max(1.0),
                    };
                    for (a, b) in fast.power().iter().zip(exact.power()) {
                        assert!(
                            (a - b).abs() <= limit,
                            "{model:?} {mean:?} {tolerance:e} {n:?}: {a:e} {b:e}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn fast_errors_strict_tolerances_and_threads() {
    let bands = [
        curve(21, 300, 0.0, 40.0, 3e-3, 0.4),
        curve(22, 200, 1.0, 45.0, 2e-3, 0.7),
    ];
    let s = Normalization::Standard;
    let grid = Frequencies::uniform(0.05, 0.003, 2000).unwrap();
    for model in [BandModel::Shared, BandModel::Independent] {
        let mb = Multiband::new(&bands, Mean::Floating, model).unwrap();
        for (tolerance, error) in [
            (f64::NAN, LsError::NonFinite { name: "tolerance" }),
            (f64::INFINITY, LsError::NonFinite { name: "tolerance" }),
            (0.0, LsError::NotPositive { name: "tolerance" }),
            (-1e-6, LsError::NotPositive { name: "tolerance" }),
        ] {
            assert_eq!(mb.power_fast(&grid, s, tolerance).unwrap_err(), error);
        }
        let listed = Frequencies::from_per_day(&[0.1, 0.2, 0.4]).unwrap();
        assert_eq!(
            mb.power_fast(&listed, s, 1e-6).unwrap_err(),
            LsError::NotUniform
        );
        // Below the transforms' reach: every power exact, bit for bit.
        assert_eq!(
            mb.power_fast(&grid, s, 1e-17).unwrap().power(),
            mb.power(&grid, s).power()
        );
        // The lowest frequencies, where the terms nearly coincide.
        let low = Frequencies::uniform(1e-9, 1e-4, 200).unwrap();
        let (fast, exact) = (mb.power_fast(&low, s, 1e-9).unwrap(), mb.power(&low, s));
        for (a, b) in fast.power().iter().zip(exact.power()) {
            assert!((a - b).abs() <= 1e-9, "{model:?}: {a:e} {b:e}");
        }
        // One frequency, and the same on any number of threads.
        let one = Frequencies::uniform(0.83, 0.01, 1).unwrap();
        let (a, b) = (mb.power_fast(&one, s, 1e-8).unwrap(), mb.power(&one, s));
        assert!((a.power()[0] - b.power()[0]).abs() <= 1e-8);
        let all = mb.power_fast(&grid, s, 1e-8).unwrap();
        for threads in [1, 3, 64] {
            let some = mb
                .clone()
                .with_threads(NonZeroUsize::new(threads).unwrap())
                .power_fast(&grid, s, 1e-8)
                .unwrap();
            assert_eq!(some.power(), all.power(), "{model:?} {threads}");
        }
    }
}

#[test]
fn fast_one_band_is_the_single_band_fast_periodogram() {
    let lc = curve(31, 600, 0.0, 50.0, 3e-3, 0.3);
    let grid = Frequencies::uniform(0.01, 0.002, 3000).unwrap();
    let single = LombScargle::new(&lc, Mean::Floating)
        .unwrap()
        .power_fast(&grid, Normalization::Standard, 1e-9)
        .unwrap();
    for model in [BandModel::Shared, BandModel::Independent] {
        let mb = Multiband::new(std::slice::from_ref(&lc), Mean::Floating, model).unwrap();
        let p = mb.power_fast(&grid, Normalization::Standard, 1e-9).unwrap();
        for (a, b) in p.power().iter().zip(single.power()) {
            assert!((a - b).abs() <= 1e-15, "{model:?}: {a:e} {b:e}");
        }
    }
}

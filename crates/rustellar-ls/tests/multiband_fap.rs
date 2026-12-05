// The multiband false-alarm probabilities and levels against the same
// formulas at 40 digits (mpmath: Baluev 2008 for the shared sinusoid, the
// regularised incomplete beta and gamma functions for independent ones),
// on the multiband reference's cases and three bands of 20,000 points;
// identities (one band is the single-band probability, a subtracted mean
// counts as a fitted one); errors; and calibration against simulated
// noise, with the bands far apart in time.

use std::collections::BTreeMap;

use rustellar_ls::{
    BandModel, FalseAlarm, Frequencies, LightCurve, LombScargle, LsError, Mean, Multiband,
    Normalization,
};

// ==========================
// Helper Functions
// ==========================

const POINTS: &str = include_str!("reference/ls_multiband_points.csv");
const FAP: &str = include_str!("reference/ls_multiband_fap.csv");

const NORMALIZATIONS: [Normalization; 4] = [
    Normalization::Standard,
    Normalization::Model,
    Normalization::Log,
    Normalization::Psd,
];

const METHODS: [FalseAlarm; 4] = [
    FalseAlarm::Baluev,
    FalseAlarm::Davies,
    FalseAlarm::Naive,
    FalseAlarm::Single,
];

/// Each case's bands, in order, and "large": three bands of 20,000 even
/// times 0.01 days apart, band `b` 0.003 `b` days later, unit errors.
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
    let mut out: BTreeMap<String, Vec<LightCurve>> = columns
        .into_iter()
        .map(|(case, bands)| {
            let curves = bands
                .into_values()
                .map(|[t, y, dy]| LightCurve::from_days(t, y, dy).unwrap())
                .collect();
            (case, curves)
        })
        .collect();
    let large = (0..3_u32)
        .map(|b| {
            let time = (0..20_000)
                .map(|i| f64::from(i) / 100.0 + 3.0 * f64::from(b) / 1000.0)
                .collect();
            let flux = (0..20_000).map(|i| f64::from(i % 2)).collect();
            LightCurve::from_days(time, flux, vec![1.0; 20_000]).unwrap()
        })
        .collect();
    out.insert("large".into(), large);
    out
}

fn normalization(name: &str) -> Normalization {
    match name {
        "standard" => Normalization::Standard,
        "model" => Normalization::Model,
        "log" => Normalization::Log,
        _ => Normalization::Psd,
    }
}

fn method(name: &str) -> FalseAlarm {
    match name {
        "baluev" => FalseAlarm::Baluev,
        "davies" => FalseAlarm::Davies,
        "naive" => FalseAlarm::Naive,
        _ => FalseAlarm::Single,
    }
}

fn relative(a: f64, b: f64) -> f64 {
    if a == b { 0.0 } else { (a - b).abs() / b.abs() }
}

/// A seeded generator: xorshift64* and the Box-Muller transform.
struct Normal(u64);

impl Normal {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11;
        #[expect(clippy::cast_precision_loss, reason = "53 bits")]
        let u = (bits as f64 + 0.5) / (1_u64 << 53) as f64;
        u
    }

    fn next(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

// ==========================
// Tests
// ==========================

#[test]
fn probabilities_and_levels_against_forty_digits() {
    let cases = cases();
    let mut setups: BTreeMap<(String, String, String), Multiband> = BTreeMap::new();
    // Worst relative errors by model and method: probability, level.
    let mut worst: BTreeMap<String, [f64; 2]> = BTreeMap::new();
    let mut rows = 0;
    for line in FAP.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        let num = |k: usize| f[k].parse::<f64>().unwrap();
        let key = (f[0].to_string(), f[1].to_string(), f[2].to_string());
        let mb = setups.entry(key).or_insert_with(|| {
            let mean = if f[1] == "floating" {
                Mean::Floating
            } else {
                Mean::Zero
            };
            let model = if f[2] == "shared" {
                BandModel::Shared
            } else {
                BandModel::Independent
            };
            Multiband::new(&cases[f[0]], mean, model).unwrap()
        });
        let (n, m, fmax, p) = (normalization(f[3]), method(f[4]), num(5), num(6));
        let (z_exact, z, fap_exact) = (num(7), num(8), num(9));
        let fap = mb.false_alarm_probability(z, n, fmax, m).unwrap();
        let level = mb.false_alarm_level(p, n, fmax, m).unwrap();
        let errors = [relative(fap, fap_exact), relative(level, z_exact)];
        let w = worst.entry(format!("{} {}", f[2], f[4])).or_default();
        w[0] = w[0].max(errors[0]);
        w[1] = w[1].max(errors[1]);
        assert!(
            errors[0] <= 1e-12 && errors[1] <= 1e-13,
            "{line}: {fap:e} {level:e} {errors:?}"
        );
        rows += 1;
    }
    assert!(rows > 1000, "{rows}");
    println!("relative error (probability, level):");
    for (key, w) in &worst {
        println!("  {key:>18}: {:.0e} {:.0e}", w[0], w[1]);
    }
}

#[test]
fn one_band_is_the_single_band_and_subtracted_is_floating() {
    let cases = cases();
    for case in ["shared", "sparse"] {
        let lc = &cases[case][0];
        let single = LombScargle::new(lc, Mean::Floating).unwrap();
        for model in [BandModel::Shared, BandModel::Independent] {
            let mb = Multiband::new(std::slice::from_ref(lc), Mean::Floating, model).unwrap();
            for n in NORMALIZATIONS {
                for m in METHODS {
                    for z in [0.05, 0.3, 2.0] {
                        assert_eq!(
                            mb.false_alarm_probability(z, n, 1.5, m).unwrap(),
                            single.false_alarm_probability(z, n, 1.5, m).unwrap(),
                            "{case} {model:?} {n:?} {m:?} {z}"
                        );
                    }
                    assert_eq!(
                        mb.false_alarm_level(1e-3, n, 1.5, m).unwrap(),
                        single.false_alarm_level(1e-3, n, 1.5, m).unwrap(),
                        "{case} {model:?} {n:?} {m:?}"
                    );
                }
            }
        }
        // A subtracted mean is a parameter of the reference fit, as a
        // fitted one.
        for model in [BandModel::Shared, BandModel::Independent] {
            let floating = Multiband::new(&cases[case], Mean::Floating, model).unwrap();
            let subtracted = Multiband::new(&cases[case], Mean::Subtracted, model).unwrap();
            for n in NORMALIZATIONS {
                let (a, b) = (
                    floating.false_alarm_level(0.01, n, 2.0, FalseAlarm::Naive),
                    subtracted.false_alarm_level(0.01, n, 2.0, FalseAlarm::Naive),
                );
                assert_eq!(a, b, "{case} {model:?} {n:?}");
            }
        }
    }
}

#[test]
fn more_sinusoids_need_more_power() {
    let bands = &cases()["sparse"];
    let shared = Multiband::new(bands, Mean::Floating, BandModel::Shared).unwrap();
    let independent = Multiband::new(bands, Mean::Floating, BandModel::Independent).unwrap();
    for n in NORMALIZATIONS {
        for m in [FalseAlarm::Single, FalseAlarm::Naive] {
            for p in [0.5, 1e-3, 1e-30] {
                let (a, b) = (
                    shared.false_alarm_level(p, n, 2.0, m).unwrap(),
                    independent.false_alarm_level(p, n, 2.0, m).unwrap(),
                );
                assert!(b > a, "{n:?} {m:?} {p}: {a} {b}");
                // Each level's probability is p again.
                let back = independent.false_alarm_probability(b, n, 2.0, m).unwrap();
                assert!(relative(back, p) <= 1e-13, "{n:?} {m:?} {p}: {back}");
            }
        }
        // At the ends.
        for m in [FalseAlarm::Single, FalseAlarm::Naive] {
            assert_eq!(
                independent.false_alarm_probability(0.0, n, 2.0, m).unwrap(),
                1.0
            );
        }
    }
    let s = Normalization::Standard;
    assert_eq!(
        independent
            .false_alarm_probability(1.0, s, 2.0, FalseAlarm::Single)
            .unwrap(),
        0.0
    );
}

#[test]
fn errors() {
    let cases = cases();
    let s = Normalization::Standard;
    let independent =
        Multiband::new(&cases["sparse"], Mean::Floating, BandModel::Independent).unwrap();
    for m in [FalseAlarm::Baluev, FalseAlarm::Davies] {
        let error = independent
            .false_alarm_probability(0.5, s, 1.0, m)
            .unwrap_err();
        assert_eq!(error, LsError::OneSinusoidOnly);
        assert_eq!(
            independent.false_alarm_level(0.5, s, 1.0, m).unwrap_err(),
            LsError::OneSinusoidOnly
        );
    }
    assert_eq!(
        LsError::OneSinusoidOnly.to_string(),
        "the Baluev and Davies methods are for one sinusoid: use Naive or Single with independent bands"
    );
    assert_eq!(
        independent
            .false_alarm_probability(f64::NAN, s, 1.0, FalseAlarm::Naive)
            .unwrap_err(),
        LsError::NonFinite { name: "power" }
    );
    assert_eq!(
        independent
            .false_alarm_level(1.0, s, 1.0, FalseAlarm::Naive)
            .unwrap_err(),
        LsError::NotProbability
    );
    for (fmax, error) in [
        (
            f64::NAN,
            LsError::NonFinite {
                name: "maximum_frequency",
            },
        ),
        (
            -1.0,
            LsError::NotPositive {
                name: "maximum_frequency",
            },
        ),
    ] {
        assert_eq!(
            independent
                .false_alarm_probability(0.5, s, fmax, FalseAlarm::Single)
                .unwrap_err(),
            error
        );
    }
    // A band of one point can't have its own sinusoid fitted, but adds an
    // offset to a shared one.
    let awkward = &cases["awkward"];
    let error = Multiband::new(awkward, Mean::Floating, BandModel::Independent)
        .unwrap()
        .false_alarm_probability(0.5, s, 1.0, FalseAlarm::Single)
        .unwrap_err();
    assert_eq!(error, LsError::TooFewPoints { needed: 3 });
    assert!(
        Multiband::new(awkward, Mean::Floating, BandModel::Shared)
            .unwrap()
            .false_alarm_probability(0.5, s, 1.0, FalseAlarm::Baluev)
            .is_ok()
    );
    // Three bands of three to five points: twelve points, nine parameters
    // with independent sinusoids and offsets; one band of three points
    // leaves none.
    let few = &cases["few"];
    assert!(
        Multiband::new(few, Mean::Floating, BandModel::Independent)
            .unwrap()
            .false_alarm_probability(0.5, s, 1.0, FalseAlarm::Single)
            .is_ok()
    );
    let error = Multiband::new(&few[..1], Mean::Floating, BandModel::Shared)
        .unwrap()
        .false_alarm_probability(0.5, s, 1.0, FalseAlarm::Baluev)
        .unwrap_err();
    assert_eq!(error, LsError::TooFewPoints { needed: 4 });
}

/// The highest standard power over `grid` of `runs` simulations of unit
/// Gaussian noise at `times` (one list per band), and the power at
/// `fixed` in each.
fn simulate(
    times: &[Vec<f64>],
    model: BandModel,
    grid: &Frequencies,
    fixed: f64,
    runs: usize,
    rng: &mut Normal,
) -> (Vec<f64>, Vec<f64>) {
    let n = Normalization::Standard;
    let one = Frequencies::from_per_day(&[fixed]).unwrap();
    let (mut highest, mut at) = (Vec::with_capacity(runs), Vec::with_capacity(runs));
    for _ in 0..runs {
        let bands: Vec<LightCurve> = times
            .iter()
            .map(|t| {
                let flux = t.iter().map(|_| rng.next()).collect();
                LightCurve::from_days(t.clone(), flux, vec![1.0; t.len()]).unwrap()
            })
            .collect();
        let mb = Multiband::new(&bands, Mean::Floating, model).unwrap();
        highest.push(mb.power(grid, n).best().1);
        at.push(mb.power(&one, n).power()[0]);
    }
    (highest, at)
}

#[expect(clippy::cast_precision_loss, reason = "a few thousand")]
fn fraction_above(values: &[f64], level: f64) -> f64 {
    values.iter().filter(|&&v| v >= level).count() as f64 / values.len() as f64
}

#[test]
fn levels_against_simulated_noise() {
    // Two bands of 30 uneven points, 15 days each and 45 days apart: the
    // sinusoid's phase across the gap sets the frequency resolution, so
    // the effective number of frequencies is from all the times'
    // variance. Frequencies to 1.5 per day at a fifth of 1 / T.
    let mut rng = Normal(0x5eed_9876_fedc_ba01);
    let times: Vec<Vec<f64>> = [0.0, 60.0]
        .iter()
        .map(|&start| {
            let mut t: Vec<f64> = (0..30).map(|_| start + 15.0 * rng.uniform()).collect();
            t.sort_by(f64::total_cmp);
            t
        })
        .collect();
    let grid = Frequencies::uniform(0.0027, 0.0027, 555).unwrap();
    let runs = 3000;
    #[expect(clippy::cast_precision_loss, reason = "a few thousand")]
    let sigma = |p: f64| (p * (1.0 - p) / runs as f64).sqrt();
    let n = Normalization::Standard;
    for model in [BandModel::Shared, BandModel::Independent] {
        let (highest, at) = simulate(&times, model, &grid, 0.37, runs, &mut rng);
        // The probabilities depend on the times and errors, not the flux.
        let bands: Vec<LightCurve> = times
            .iter()
            .map(|t| {
                let flux = t.iter().map(|x| x.sin()).collect();
                LightCurve::from_days(t.clone(), flux, vec![1.0; 30]).unwrap()
            })
            .collect();
        let mb = Multiband::new(&bands, Mean::Floating, model).unwrap();
        // The single frequency's probability is exact: within 3 sigma
        // either way.
        for p in [0.5, 0.1, 0.01] {
            let level = mb.false_alarm_level(p, n, 1.5, FalseAlarm::Single).unwrap();
            let seen = fraction_above(&at, level);
            println!(
                "{model:?} single p {p}: seen {seen:.4} (sigma {:.4})",
                sigma(p)
            );
            assert!((seen - p).abs() <= 3.0 * sigma(p), "{model:?} {p}: {seen}");
        }
        let methods: &[FalseAlarm] = match model {
            BandModel::Shared => &[FalseAlarm::Baluev, FalseAlarm::Davies, FalseAlarm::Naive],
            _ => &[FalseAlarm::Naive],
        };
        for &m in methods {
            for p in [0.5, 0.1, 0.01] {
                let level = mb.false_alarm_level(p, n, 1.5, m).unwrap();
                let seen = fraction_above(&highest, level);
                println!(
                    "{model:?} {m:?} p {p}: seen {seen:.4} (sigma {:.4})",
                    sigma(p)
                );
                // Baluev's and Davies's upper bounds; Baluev's within a
                // factor of 2 even across the gap.
                if m != FalseAlarm::Naive {
                    assert!(seen <= p + 3.0 * sigma(p), "{model:?} {m:?} {p}: {seen}");
                }
                if m == FalseAlarm::Baluev {
                    assert!(seen >= 0.5 * p, "{model:?} {p}: {seen}");
                }
            }
        }
        if model == BandModel::Shared {
            // The variance of the times within each band instead (the
            // bands' times laid over each other, so the offsets would take
            // out the gap) is far too small a number of frequencies: the
            // noise beats its level several times too often.
            let overlaid: Vec<LightCurve> = times
                .iter()
                .zip([0.0, 60.0])
                .map(|(t, start)| {
                    let t: Vec<f64> = t.iter().map(|x| x - start).collect();
                    let flux = t.iter().map(|x| x.sin()).collect();
                    LightCurve::from_days(t, flux, vec![1.0; 30]).unwrap()
                })
                .collect();
            let pooled = Multiband::new(&overlaid, Mean::Floating, model).unwrap();
            for p in [0.1, 0.01] {
                let level = pooled
                    .false_alarm_level(p, n, 1.5, FalseAlarm::Baluev)
                    .unwrap();
                let seen = fraction_above(&highest, level);
                println!("within-band variance, p {p}: seen {seen:.4}");
                assert!(seen > p + 3.0 * sigma(p), "{p}: {seen}");
            }
        }
    }
}

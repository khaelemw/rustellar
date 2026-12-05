//! Kepler's equation against an exact oracle (mpmath, 50 digits) and
//! exoplanet-core 0.4.0's solver, on the same inputs: a grid of
//! eccentricities to 1 - 2^-52 and mean anomalies to 1e-300, 20,000
//! random pairs, 4,000 in the corner where e nears 1 and M nears 0, and
//! 200 mean anomalies up to 1e6 in size.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use rustellar_orbit::{Anomalies, Kepler};

const REFERENCE: &str = include_str!("reference/kepler.csv");

struct Row {
    set: String,
    m: f64,
    e: f64,
    /// E, sin E, cos E, sin f, cos f, exactly (to the nearest float).
    exact: [f64; 5],
    /// exoplanet-core's sin f and cos f.
    theirs: [f64; 2],
}

fn rows() -> Vec<Row> {
    REFERENCE
        .lines()
        .skip(1)
        .map(|line| {
            let f: Vec<&str> = line.split(',').collect();
            let n = |i: usize| -> f64 { f[i].parse().unwrap() };
            Row {
                set: f[0].to_owned(),
                m: n(1),
                e: n(2),
                exact: [n(3), n(4), n(5), n(6), n(7)],
                theirs: [n(8), n(9)],
            }
        })
        .collect()
}

/// The spacing of floats at `x`.
fn ulp(x: f64) -> f64 {
    let x = x.abs().max(f64::MIN_POSITIVE);
    f64::from_bits(x.to_bits() + 1) - x
}

fn ours(r: &Row) -> Anomalies {
    Kepler::new(r.e).unwrap().anomalies(r.m)
}

#[test]
fn against_the_oracle_and_exoplanet_core() {
    // Per set: E's worst error in ulps; the sines' and cosines' worst
    // absolute error; sin E's and sin f's worst relative error; and
    // exoplanet-core's true anomaly's worst absolute error.
    let mut worst: BTreeMap<&str, [f64; 4]> = BTreeMap::new();
    let rows = rows();
    for r in &rows {
        let a = ours(r);
        let w = worst.entry(&r.set).or_default();
        let e_err = (a.eccentric() - r.exact[0]).abs() / ulp(r.exact[0]);
        let trig = [
            a.sin_eccentric() - r.exact[1],
            a.cos_eccentric() - r.exact[2],
            a.sin_true() - r.exact[3],
            a.cos_true() - r.exact[4],
        ]
        .iter()
        .fold(0.0f64, |m, d| m.max(d.abs()));
        let relative = [(a.sin_eccentric(), r.exact[1]), (a.sin_true(), r.exact[3])]
            .iter()
            .filter(|(_, x)| *x != 0.0)
            .fold(0.0f64, |m, (o, x)| m.max(((o - x) / x).abs()));
        let theirs = (r.theirs[0] - r.exact[3])
            .abs()
            .max((r.theirs[1] - r.exact[4]).abs());
        assert!(
            e_err <= 2.0,
            "{} m {:e} e {}: E {e_err} ulp",
            r.set,
            r.m,
            r.e
        );
        assert!(trig <= 6e-16, "{} m {:e} e {}: {trig:e}", r.set, r.m, r.e);
        // Relative only where M needs no reducing: reduced, M is rounded
        // to the nearest float in [-pi, pi], and near +-pi, where the sines
        // are small, that rounding is a part in 1e16 of pi, not of them.
        if r.m.abs() <= std::f64::consts::PI {
            assert!(
                relative <= 1e-15,
                "{} m {:e} e {}: {relative:e}",
                r.set,
                r.m,
                r.e
            );
        }
        w[0] = w[0].max(e_err);
        w[1] = w[1].max(trig);
        w[2] = w[2].max(relative);
        w[3] = w[3].max(theirs);
    }
    for (set, [e_err, trig, relative, theirs]) in &worst {
        eprintln!(
            "{set:7} E within {e_err:.0} ulp; sines and cosines within {trig:.1e}, sines {relative:.1e} relative (exoplanet-core's true anomaly within {theirs:.1e})"
        );
        // exoplanet-core is no closer anywhere.
        assert!(*theirs >= *trig, "{set}");
    }
    // Where exoplanet-core falls short: the corner near e = 1, by 1e-8.
    assert!(worst["corner"][3] > 1e-9 && worst["grid"][3] > 1e-7);
}

#[test]
fn same_on_any_number_of_threads() {
    let m: Vec<f64> = rows().iter().map(|r| r.m).collect();
    let kepler = Kepler::new(0.7).unwrap();
    let one = kepler.anomalies_many(&m, NonZeroUsize::MIN);
    let many = kepler.anomalies_many(&m, NonZeroUsize::new(5).unwrap());
    assert_eq!(one, many);
    // From the table or not, as accurate, if not always the same bit.
    for (a, &x) in one.iter().zip(&m) {
        let b = kepler.anomalies(x);
        assert!((a.eccentric() - b.eccentric()).abs() <= 2.0 * ulp(b.eccentric()));
        assert!((a.cos_true() - b.cos_true()).abs() <= 4e-16);
    }
}

/// Many at once, so from the table: each grid eccentricity's mean
/// anomalies, three times over.
#[test]
fn many_at_once_against_the_oracle() {
    let rows = rows();
    let mut by_e: BTreeMap<u64, Vec<&Row>> = BTreeMap::new();
    for r in rows.iter().filter(|r| r.set == "grid") {
        by_e.entry(r.e.to_bits()).or_default().push(r);
    }
    let mut worst = (0.0f64, 0.0f64);
    for (bits, rows) in &by_e {
        let kepler = Kepler::new(f64::from_bits(*bits)).unwrap();
        let m: Vec<f64> = rows
            .iter()
            .cycle()
            .take(3 * rows.len())
            .map(|r| r.m)
            .collect();
        let out = kepler.anomalies_many(&m, NonZeroUsize::MIN);
        for (a, r) in out.iter().zip(rows.iter().cycle()) {
            let e_err = (a.eccentric() - r.exact[0]).abs() / ulp(r.exact[0]);
            let trig = (a.sin_true() - r.exact[3])
                .abs()
                .max((a.cos_true() - r.exact[4]).abs())
                .max((a.sin_eccentric() - r.exact[1]).abs())
                .max((a.cos_eccentric() - r.exact[2]).abs());
            assert!(e_err <= 2.0, "m {:e} e {}: {e_err}", r.m, r.e);
            assert!(trig <= 6e-16, "m {:e} e {}: {trig:e}", r.m, r.e);
            worst = (worst.0.max(e_err), worst.1.max(trig));
        }
    }
    eprintln!(
        "many: E within {:.0} ulp, sines and cosines within {:.1e}",
        worst.0, worst.1
    );
}

#[test]
fn edges() {
    // A circle: every anomaly the mean one.
    let circle = Kepler::new(0.0).unwrap();
    for m in [0.3, -2.0, 3.0] {
        let a = circle.anomalies(m);
        assert_eq!(a.eccentric(), m);
        assert!((a.true_anomaly() - m).abs() < 1e-15);
    }
    let k = Kepler::new(0.9).unwrap();
    assert_eq!(k.eccentricity(), 0.9);
    // Periastron and apastron.
    assert_eq!(k.anomalies(0.0).eccentric(), 0.0);
    assert_eq!(k.anomalies(0.0).cos_true(), 1.0);
    assert!((k.eccentric_anomaly(std::f64::consts::PI) - std::f64::consts::PI).abs() < 1e-15);
    // Odd in M.
    assert_eq!(k.eccentric_anomaly(-1.3), -k.eccentric_anomaly(1.3));
    assert_eq!(k.true_anomaly(-1.3), -k.true_anomaly(1.3));
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(k.eccentric_anomaly(bad).is_nan());
    }
    for bad in [-0.1, 1.0, 1.5, f64::NAN] {
        assert!(Kepler::new(bad).is_err());
    }
}

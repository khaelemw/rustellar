// TCB to TDB and back against the IAU 2006 Resolution B3 formula at 40
// digits (mpmath) for four zero points and dates from 1968 to 2050, with
// astropy 7.2 (ERFA, on two-part Julian dates) beside; periods; whole
// light curves; and the errors.

use rustellar_core::{Epoch, L_B, LightCurve, LightCurveError, TimeDelta, TimeError};

const REFERENCE: &str = include_str!("reference/tcb_tdb.csv");

/// The spacing of the floats at `x`.
fn ulp(x: f64) -> f64 {
    let x = x.abs();
    f64::from_bits(x.to_bits() + 1) - x
}

#[test]
fn every_time_is_the_exact_one_rounded() {
    let (mut ours_off, mut theirs_off, mut rows) = (0, 0, 0);
    let mut theirs_worst = 0.0_f64;
    for line in REFERENCE.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        let (offset, t) = (f[1].parse::<f64>().unwrap(), f[2].parse::<f64>().unwrap());
        // The exact value rounded once (the 25 digits parse to it).
        let want: f64 = f[3].parse().unwrap();
        let astropy: f64 = f[4].parse().unwrap();
        let at = Epoch::from_days(t).unwrap();
        let got = match f[0] {
            "tcb_to_tdb" => at.tcb_to_tdb(offset),
            _ => at.tdb_to_tcb(offset),
        }
        .unwrap()
        .as_days();
        let spacing = ulp(want);
        assert!((got - want).abs() <= spacing, "{line}: {got}");
        ours_off += usize::from(got != want);
        theirs_off += usize::from(astropy != want);
        theirs_worst = theirs_worst.max((astropy - want).abs() / spacing);
        rows += 1;
    }
    println!(
        "{rows} conversions; not the exact value rounded: ours {ours_off}, astropy {theirs_off} \
         (astropy's worst {theirs_worst:.1} spacings)"
    );
    // At most one spacing off, and only where the exact value lies within
    // about 1e-17 days of half-way between two floats.
    assert!(ours_off <= rows / 100, "{ours_off}");
}

#[test]
fn round_trips_and_the_size_of_the_difference() {
    for offset in [0.0, 2_400_000.5, 2_457_000.0] {
        for jd in [2_443_144.5, 2_451_545.0, 2_460_000.5, 2_470_000.0] {
            let t = Epoch::from_days(jd - offset).unwrap();
            let there = t.tcb_to_tdb(offset).unwrap();
            let back = there.tdb_to_tcb(offset).unwrap();
            let spacing = ulp(t.as_days());
            assert!(
                (back.as_days() - t.as_days()).abs() <= spacing,
                "{offset} {jd}"
            );
            // TDB - TCB = -L_B (JD - T_0) + TDB_0, in seconds.
            let want = (-L_B * (jd - 2_443_144.500_372_5) - 6.55e-5 / 86_400.0) * 86_400.0;
            let got = (there.as_days() - t.as_days()) * 86_400.0;
            assert!(
                (got - want).abs() <= spacing * 86_400.0,
                "{offset} {jd}: {got} {want}"
            );
        }
    }
    // At 1977 January 1.0 TAI they differ by TDB_0 only: in days from
    // JD 2443144.5, where the floats resolve it (at a full Julian date
    // their spacing is 40 microseconds).
    let t0 = Epoch::from_days(32.184 / 86_400.0).unwrap();
    let d = (t0.tcb_to_tdb(2_443_144.5).unwrap().as_days() - t0.as_days()) * 86_400.0;
    assert!((d + 6.55e-5).abs() < 1e-12, "{d}");
}

#[test]
fn periods_scale_by_one_less_l_b() {
    for days in [0.5, 3.7, 365.25, 1e4] {
        let p = TimeDelta::from_days(days).unwrap();
        let tdb = p.tcb_to_tdb();
        assert!((tdb.as_days() - days * (1.0 - L_B)).abs() <= f64::EPSILON * days);
        assert!((tdb.tdb_to_tcb().as_days() - days).abs() <= 2.0 * f64::EPSILON * days);
    }
    // A period in TCB days keeps its transits on TDB times: two epochs n
    // periods apart stay n periods apart.
    let (t0, p) = (
        Epoch::from_days(60_000.0).unwrap(),
        TimeDelta::from_days(3.7).unwrap(),
    );
    let later = t0 + p * 1000.0;
    let span = later.tcb_to_tdb(2_400_000.5).unwrap() - t0.tcb_to_tdb(2_400_000.5).unwrap();
    assert!((span.as_days() - (p.tcb_to_tdb() * 1000.0).as_days()).abs() < 2e-11);
}

#[test]
fn whole_light_curves_and_errors() {
    let time = vec![59_000.0, 59_000.25, 60_100.5];
    let lc = LightCurve::from_days(time.clone(), vec![1.0, 0.99, 1.01], vec![1e-3; 3]).unwrap();
    let tdb = lc.tcb_to_tdb(2_400_000.5).unwrap();
    for (a, &t) in tdb.time().iter().zip(&time) {
        let one = Epoch::from_days(t)
            .unwrap()
            .tcb_to_tdb(2_400_000.5)
            .unwrap();
        assert_eq!(*a, one);
    }
    assert_eq!((tdb.flux(), tdb.flux_err()), (lc.flux(), lc.flux_err()));
    let back = tdb.tdb_to_tcb(2_400_000.5).unwrap();
    for (a, &t) in back.time().iter().zip(&time) {
        assert!((a.as_days() - t).abs() <= ulp(t), "{a:?} {t}");
    }
    for offset in [f64::NAN, f64::INFINITY] {
        assert_eq!(
            lc.tcb_to_tdb(offset).unwrap_err(),
            LightCurveError::NonFinite
        );
        assert_eq!(
            lc.tdb_to_tcb(offset).unwrap_err(),
            LightCurveError::NonFinite
        );
        let t = Epoch::from_days(1.0).unwrap();
        assert_eq!(t.tcb_to_tdb(offset).unwrap_err(), TimeError::NonFinite);
        assert_eq!(t.tdb_to_tcb(offset).unwrap_err(), TimeError::NonFinite);
    }
}

use std::f64::consts::PI;

use crate::kepler::{reduce, series};

#[test]
fn series_match_the_direct_forms_where_they_are_accurate() {
    for x in [1e-3, 0.1, 0.5, 0.9, 0.999] {
        let (a, b) = series(x);
        // Away from 0 the direct forms lose only a few digits.
        let (da, db) = (x - x.sin(), 1.0 - x.cos());
        let tol = if x < 0.1 { 1e-6 } else { 1e-13 };
        assert!((a - da).abs() <= tol * da, "{x}: {a} {da}");
        assert!((b - db).abs() <= tol * db, "{x}: {b} {db}");
    }
    // The leading terms where the direct forms are all rounding.
    let (a, b) = series(1e-6);
    assert!((a / 1e-18 - 1.0 / 6.0).abs() < 1e-12);
    assert!((b / 1e-12 - 0.5).abs() < 1e-12);
}

#[test]
fn reduces_to_minus_pi_to_pi() {
    assert_eq!(reduce(1.0), 1.0);
    assert_eq!(reduce(-PI), -PI);
    assert!((reduce(2.0 * PI + 1.0) - 1.0).abs() < 1e-15);
    assert!((reduce(-7.0) - (2.0 * PI - 7.0)).abs() < 1e-15);
    // 1e6: the multiple of 2 pi in two parts keeps it to rounding
    // (exact: 1e6 - 159155 * 2 pi = -0.35756416708573504...).
    let r = reduce(1e6);
    assert!((r + 0.357_564_167_085_735).abs() < 1e-15);
    assert!(reduce(f64::NAN).is_nan());
}

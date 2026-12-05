use crate::sums::{Dd, kernel_dd, phase_dd, split};

/// A time, and the cosine and sine there.
type AtTime = (f64, Dd, Dd);
/// A frequency, a time and its lost rounding, and the cosine and sine.
type AtPhase = (f64, f64, f64, Dd, Dd);

/// `cos` and `sin` of `2 pi 2.5 t` at 50 digits (mpmath), as
/// double-doubles: where the phase is near a quarter cycle, so the small
/// part is all that is left.
const AT_2_5: [AtTime; 5] = [
    (
        0.2,
        (-1.0, 1.520_653_332_425_123_6e-32),
        (-1.743_934_249_004_316e-16, -6.798_155_367_234_454e-33),
    ),
    (
        0.9,
        (-3.487_868_498_008_632e-16, -1.359_631_073_446_890_2e-32),
        (1.0, -6.082_613_329_700_495e-32),
    ),
    (
        1.4,
        (-1.0, 9.732_181_327_520_791e-31),
        (1.395_147_399_203_452_7e-15, 5.438_524_293_787_519e-32),
    ),
    (
        3.0,
        (-1.0, 0.0),
        (-4.188_808_316_395_720_6e-50, -3.766_300_172_334_523e-67),
    ),
    (
        4.1,
        (5.580_589_596_813_811e-15, 2.175_409_717_514_736e-31),
        (1.0, -1.557_149_012_403_326_6e-29),
    ),
];

#[test]
fn phase_in_double_double_near_quarter_cycles() {
    let f = 2.5;
    for (t, cos, sin) in AT_2_5 {
        let (c, s) = phase_dd(f, split(f), t, split(t), 0.0);
        for (got, want) in [(c, cos), (s, sin)] {
            let error = ((got.0 - want.0) + (got.1 - want.1)).abs();
            // mpmath's own rounding at 50 digits: sin(15 pi) is 0.
            assert!(
                error <= 4e-18 * want.0.abs() + 1e-45,
                "{t}: {got:?} {want:?}"
            );
        }
    }
}

/// `cos` and `sin` of `2 pi f (t + t_lo)` at 60 digits (mpmath), as
/// double-doubles: ordinary phases, BJD-sized and tiny times, a phase of
/// whole cycles, and a time's lost rounding.
const GENERIC: [AtPhase; 7] = [
    (
        0.37,
        123.456,
        0.0,
        (-0.433_042_494_115_706, -1.057_616_389_492_759_1e-17),
        (-0.901_373_506_538_798_1, -4.928_976_145_465_62e-18),
    ),
    (
        1.3,
        2_460_123.25,
        0.0,
        (0.156_434_464_362_235_26, -6.109_038_368_110_836e-18),
        (0.987_688_340_702_521_6, 3.130_908_753_622_954e-17),
    ),
    (
        2.5,
        -1.95,
        1.110_223_024_625_156_4e-17,
        (0.707_106_781_186_546_9, 1.223_481_500_618_639e-18),
        (0.707_106_781_186_548_1, 1.312_588_782_736_734_7e-17),
    ),
    (
        1e-6,
        30.1,
        0.0,
        (0.999_999_982_116_079_4, 5.311_858_966_845_922_3e-17),
        (0.000_189_123_876_618_680_1, -9.938_665_348_675_27e-21),
    ),
    (
        7.77,
        -0.003,
        -2e-20,
        (0.989_293_739_221_867_7, 1.846_561_617_115_704_6e-17),
        (-0.145_937_992_093_954_75, 6.619_962_303_498_968e-18),
    ),
    (0.125, 8.0, 0.0, (1.0, 0.0), (0.0, 0.0)),
    (
        3.3,
        0.7123,
        0.0,
        (-0.590_780_296_805_485_5, -3.054_404_674_323_626_7e-18),
        (0.806_832_473_879_443_2, 7.700_630_042_567_466e-18),
    ),
];

#[test]
fn phase_in_double_double_to_1e_31() {
    for (f, t, t_lo, cos, sin) in GENERIC {
        let (c, s) = phase_dd(f, split(f), t, split(t), t_lo);
        for (got, want) in [(c, cos), (s, sin)] {
            let error = ((got.0 - want.0) + (got.1 - want.1)).abs();
            assert!(
                error <= 1e-31 * want.0.abs() + 1e-45,
                "{f} {t}: {got:?} {want:?} {error:e}"
            );
        }
    }
}

#[test]
fn the_kernel_keeps_sin_squared_plus_cos_squared_one() {
    // sin^2 + (1 + v)^2 = 1, so sin^2 + 2 v + v^2 = 0, to about 1e-32.
    for k in 0..=100 {
        let x = std::f64::consts::FRAC_PI_4 * (f64::from(k) / 50.0 - 1.0);
        let (s, v) = kernel_dd((x, 0.0));
        let s2 = crate::sums::dd_mul(s, s);
        let v2 = crate::sums::dd_mul(v, v);
        let sum = crate::sums::dd_add(crate::sums::dd_add(s2, (2.0 * v.0, 2.0 * v.1)), v2);
        assert!((sum.0 + sum.1).abs() <= 4e-32, "{x}: {sum:?}");
    }
}

// ==========================
// The careful fit
// ==========================

use rustellar_core::LightCurve;

use crate::conditioned::{fit, ill};
use crate::periodogram::Buffer;
use crate::{LombScargle, Mean};

fn uneven(n: u32) -> LightCurve {
    let time: Vec<f64> = (0..n)
        .map(|i| 0.37 * f64::from(i) + 0.05 * f64::from(i * i % 7))
        .collect();
    let flux = (0..n)
        .map(|i| 1.0 + 0.01 * f64::from((i * 37) % 11))
        .collect();
    let err = (0..n).map(|i| 0.01 * (1.0 + f64::from(i % 3))).collect();
    LightCurve::from_days(time, flux, err).unwrap()
}

#[test]
fn ill_detects_each_kind_of_dependence() {
    assert!(!ill(1.0, 0.0, 1.0, 0.0, 0.0));
    assert!(!ill(1.0, 0.5, 1.0, 1.0, 1.0));
    // The sine nearly along the cosine.
    assert!(ill(1.0, 0.999, 1.0, 0.0, 0.0));
    // Either nearly constant in each band.
    assert!(ill(1e-3, 0.0, 1.0, 1.0, 0.0));
    assert!(ill(1.0, 0.0, 1e-3, 0.0, 1.0));
    // Nothing to fit at all.
    assert!(ill(0.0, 0.0, 0.0, 0.0, 0.0));
}

#[test]
fn the_same_as_the_normal_equations_where_they_are_well_conditioned() {
    let lc = uneven(200);
    for mean in [Mean::Floating, Mean::Subtracted, Mean::Zero] {
        let ls = LombScargle::new(&lc, mean).unwrap();
        let mut buffer = Buffer::new(lc.len());
        for f in [0.3, 1.7, 4.2] {
            let normal = ls.fit(f, true, false, &mut buffer);
            let careful = fit(&[&ls], f, true);
            let scale = ls.chi2_ref;
            assert!(
                (normal.reduction - careful.reduction).abs() <= 1e-14 * scale,
                "{mean:?} {f}"
            );
            assert!(
                (normal.chi2 - careful.chi2).abs() <= 1e-14 * scale,
                "{mean:?} {f}"
            );
        }
    }
}

#[test]
fn a_term_zero_at_every_point_is_dropped() {
    // Even sampling at its Nyquist frequency: the sine is exactly zero, and
    // the cosine alone is fitted, as the normal equations' rank-one case.
    let time: Vec<f64> = (0..40_u32).map(|i| 0.5 * f64::from(i)).collect();
    let flux = (0..40_u32).map(|i| f64::from((i * 13) % 7)).collect();
    let lc = LightCurve::from_days(time, flux, vec![1.0; 40]).unwrap();
    for mean in [Mean::Floating, Mean::Zero] {
        let ls = LombScargle::new(&lc, mean).unwrap();
        let mut buffer = Buffer::new(lc.len());
        let normal = ls.fit(1.0, true, false, &mut buffer);
        let careful = fit(&[&ls], 1.0, true);
        assert!(careful.reduction > 0.0);
        assert!(
            (normal.reduction - careful.reduction).abs() <= 1e-14 * ls.chi2_ref,
            "{mean:?}"
        );
    }
}

#[test]
fn three_points_and_three_parameters_fit_exactly() {
    // The offset, cosine and sine through three points: nothing is left,
    // at any frequency where the terms are independent at all.
    let lc = LightCurve::from_days(
        vec![0.0, 1.1, 2.9],
        vec![1.0, 1.2, 0.9],
        vec![0.1, 0.1, 0.2],
    )
    .unwrap();
    let ls = LombScargle::new(&lc, Mean::Floating).unwrap();
    for f in [0.05, 0.31, 1.0, 2.5, 7.3] {
        let careful = fit(&[&ls], f, true);
        assert!(
            (careful.reduction - ls.chi2_ref).abs() <= 1e-15 * ls.chi2_ref,
            "{f}: {careful:?}"
        );
        assert!(
            careful.chi2.abs() <= 1e-15 * ls.chi2_ref,
            "{f}: {careful:?}"
        );
    }
}

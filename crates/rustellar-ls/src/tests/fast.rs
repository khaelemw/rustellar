use std::f64::consts::TAU;

use rustellar_core::LightCurve;

use crate::fast::{Grid, Local, fill_exact};
use crate::periodogram::{Buffer, Fit};
use crate::{Frequencies, LombScargle, LsError, Mean};

fn curve(n: u32) -> LightCurve {
    let time: Vec<f64> = (0..n)
        .map(|i| 0.11 * f64::from(i) + 0.03 * f64::from((i * i) % 5))
        .collect();
    let flux = time
        .iter()
        .zip(0..n)
        .map(|(t, i)| 3.0 + 0.4 * (TAU * 0.9 * t).sin() + 0.02 * f64::from((i * 13) % 7))
        .collect();
    let err = (0..n).map(|i| 0.05 + 0.01 * f64::from(i % 4)).collect();
    LightCurve::from_days(time, flux, err).unwrap()
}

#[test]
fn the_grid_puts_its_middle_mode_on_a_frequency() {
    let frequencies = Frequencies::uniform(0.5, 0.01, 1000).unwrap();
    let grid = Grid::new(&frequencies, 1e-6, 2).unwrap();
    assert_eq!(grid.step, 0.01);
    assert!((grid.bound - 2e-8).abs() <= 1e-23);
    // `centre` is a whole number of steps above the first frequency.
    let m = (grid.centre - 0.5) / 0.01;
    assert!((m - m.round()).abs() < 1e-9 && m >= 0.0, "{m}");
    // The transforms never asked for better than near their limit.
    let strict = Grid::new(&frequencies, 1e-20, 2).unwrap();
    assert!((strict.bound - 2e-14).abs() <= 1e-29);
    for (tolerance, error) in [
        (f64::NAN, LsError::NonFinite { name: "tolerance" }),
        (0.0, LsError::NotPositive { name: "tolerance" }),
    ] {
        assert_eq!(Grid::new(&frequencies, tolerance, 2).err(), Some(error));
    }
    let listed = Frequencies::from_per_day(&[0.1, 0.3]).unwrap();
    assert_eq!(Grid::new(&listed, 1e-6, 2).err(), Some(LsError::NotUniform));
}

#[test]
fn each_modes_sums_are_the_exact_ones_within_their_bounds() {
    let lc = curve(400);
    let frequencies = Frequencies::uniform(0.05, 0.013, 700).unwrap();
    for mean in [Mean::Floating, Mean::Zero] {
        let ls = LombScargle::new(&lc, mean).unwrap();
        let grid = Grid::new(&frequencies, 1e-8, 2).unwrap();
        let sums = ls.transforms(&grid, 2);
        let mut buffer = Buffer::new(lc.len());
        for k in [0, 1, 99, 350, 699] {
            let local = ls.local(&sums, k, grid.bound);
            ls.centred(frequencies.get(k), &mut buffer);
            let [cc, cs, ss, yc, ys] = ls.sums(&buffer);
            for (got, want, bound) in [
                (local.cc, cc, local.d_matrix),
                (local.cs, cs, local.d_matrix),
                (local.ss, ss, local.d_matrix),
                (local.yc, yc, local.dy),
                (local.ys, ys, local.dy),
            ] {
                assert!(
                    (got - want).abs() <= bound,
                    "{mean:?} {k}: {got:e} {want:e} {bound:e}"
                );
            }
        }
    }
}

#[test]
fn bounded_solves_only_where_its_error_is_allowed() {
    let local = Local {
        cc: 4.0,
        cs: 1.0,
        ss: 3.0,
        yc: 2.0,
        ys: -1.0,
        d_matrix: 1e-12,
        dy: 1e-12,
    };
    // (beta, gamma) solve [[4, 1], [1, 3]] x = (2, -1): (7, -6) / 11.
    let want = (7.0 * 2.0 + 6.0) / 11.0;
    let got = local.bounded(100.0, 1e-9).unwrap();
    assert!(
        (got - want).abs() <= 4.0 * f64::EPSILON * want,
        "{got} {want}"
    );
    // Error bound 2 (2 |x| dy + |x|^2 dA), |x| = 13 / 11: about 7.5e-12.
    assert_eq!(local.bounded(100.0, 7e-12), None);
    assert!(local.bounded(100.0, 8e-12).is_some());
    // A matrix not known to be positive definite.
    let singular = Local {
        cs: 2.0 * 3f64.sqrt(),
        ..local
    };
    assert_eq!(singular.bounded(100.0, 1.0), None);
    let vague = Local {
        d_matrix: 1.0,
        ..local
    };
    assert_eq!(vague.bounded(100.0, 1e6), None);
    let nan = Local {
        cc: f64::NAN,
        ..local
    };
    assert_eq!(nan.bounded(100.0, 1.0), None);
    // Bands' sums add, field by field.
    let mut total = local;
    total += Local {
        cc: 1.0,
        d_matrix: 2.0,
        dy: 3.0,
        ..Local::default()
    };
    assert_eq!((total.cc, total.cs, total.ss), (5.0, 1.0, 3.0));
    assert_eq!((total.yc, total.ys), (2.0, -1.0));
    assert!((total.d_matrix - 2.0).abs() < 1e-11 && (total.dy - 3.0).abs() < 1e-11);
}

#[test]
fn fill_exact_replaces_only_the_listed_fits() {
    for threads in [1, 4] {
        let mut fits = vec![
            Fit {
                reduction: -1.0,
                chi2: -1.0
            };
            10
        ];
        let indices = [0, 3, 4, 9];
        fill_exact(
            &indices,
            &mut fits,
            threads,
            1 << 20,
            || 0_usize,
            |k, calls| {
                *calls += 1;
                #[expect(clippy::cast_precision_loss, reason = "small")]
                let x = k as f64;
                Fit {
                    reduction: x,
                    chi2: 2.0 * x,
                }
            },
        );
        for (k, fit) in fits.iter().enumerate() {
            #[expect(clippy::cast_precision_loss, reason = "small")]
            let x = k as f64;
            let want = if indices.contains(&k) {
                (x, 2.0 * x)
            } else {
                (-1.0, -1.0)
            };
            assert_eq!((fit.reduction, fit.chi2), want, "{threads} {k}");
        }
        fill_exact(&[], &mut fits, threads, 1, || (), |_, ()| unreachable!());
    }
}

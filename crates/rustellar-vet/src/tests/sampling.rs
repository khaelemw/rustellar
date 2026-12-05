use rustellar_core::LightCurve;

use crate::sampling::{box_phase, centred, scan, window_at};

fn lc(time: Vec<f64>, flux: Vec<f64>) -> LightCurve {
    let n = time.len();
    LightCurve::from_days(time, flux, vec![1e-3; n]).unwrap()
}

#[test]
fn centred_times_keep_what_the_subtraction_rounds() {
    let times = [0.1, 7.3, 2_459_000.3];
    let lc = lc(times.to_vec(), vec![1.0, 2.0, 3.0]);
    let middle = 0.1 + 0.5 * (2_459_000.3 - 0.1);
    for ((hi, lo), t) in centred(&lc).into_iter().zip(times) {
        assert_eq!(hi, t - middle);
        // Fast2Sum, the larger first, gives the same rounding exactly.
        let (a, b) = if t.abs() >= middle {
            (t, -middle)
        } else {
            (-middle, t)
        };
        let z = (a + b) - a;
        assert_eq!(lo, b - z, "{t}");
    }
    // 0.1 less 1229500.2 loses its last digits; 7.3's too.
    assert!(centred(&lc)[0].1 != 0.0 && centred(&lc)[1].1 != 0.0);
}

#[test]
fn the_scan_is_the_exact_window_on_its_grid() {
    let time: Vec<f64> = (0..300)
        .map(|i| 0.37 * f64::from(i) + 0.05 * f64::from((i * i) % 11))
        .collect();
    let lc = lc(time, vec![1.0; 300]);
    let t = centred(&lc);
    let (step, m) = (0.0021, 1000);
    let grid = scan(&t, step, m);
    assert_eq!(grid.len(), m);
    for (k, &w) in grid.iter().enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "a grid index")]
        let exact = window_at(&t, k as f64 * step);
        // The recurrence's rounding over at most 128 steps.
        assert!((w - exact).abs() <= 1e-12, "{k}: {w} {exact}");
    }
    assert!((grid[0] - 1.0).abs() <= 1e-15);
}

#[test]
fn box_phase_finds_the_dip_wherever_it_falls() {
    // A dip at phase 0.9 to 1.1 of a 2-day period: across the fold's wrap.
    let time: Vec<f64> = (0..400).map(|i| 0.05 * f64::from(i)).collect();
    let flux = time
        .iter()
        .map(|&t| {
            if (t - 1.0).rem_euclid(2.0) < 0.2 {
                0.99
            } else {
                1.0
            }
        })
        .collect();
    let lc = lc(time, flux);
    let t0 = box_phase(&lc, 2.0, 0.2).unwrap();
    // The box's middle, 1.1 days after a multiple of 2 (the dip's middle
    // with points at 1.0, 1.05, 1.1, 1.15).
    let phase = (t0 - 1.1).rem_euclid(2.0);
    assert!(phase.min(2.0 - phase) <= 0.03, "{t0}");
    // A flat line has no dip.
    let up = lc.flux().iter().map(|y| 2.0 - y).collect();
    let up = LightCurve::from_days(
        lc.time().iter().map(|t| t.as_days()).collect(),
        up,
        lc.flux_err().to_vec(),
    )
    .unwrap();
    // The best dip in a bump's light curve is away from the bump.
    let t_up = box_phase(&up, 2.0, 0.2).unwrap();
    let away = (t_up - 1.1).rem_euclid(2.0);
    assert!(away.min(2.0 - away) >= 0.2, "{t_up}");
    let flat = LightCurve::from_days(vec![0.0, 1.0, 2.0], vec![1.0; 3], vec![1e-3; 3]).unwrap();
    assert_eq!(box_phase(&flat, 2.0, 0.2), None);
}

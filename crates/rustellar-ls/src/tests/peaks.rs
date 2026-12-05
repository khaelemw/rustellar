use crate::peaks::itp;

#[test]
fn itp_to_the_last_bit() {
    let root = itp(|x| x * x - 2.0, 1.0, 2.0, -1.0, 2.0);
    assert!((root - std::f64::consts::SQRT_2).abs() <= f64::EPSILON * 2.0);
    // Above zero first, and a zero hit exactly.
    let root = itp(|x| 2.0 - x * x, 1.0, 2.0, 1.0, -2.0);
    assert!((root - std::f64::consts::SQRT_2).abs() <= f64::EPSILON * 2.0);
    let root = itp(|x| x - 1.5, 1.0, 2.0, -0.5, 0.5);
    assert!((root - 1.5).abs() <= f64::EPSILON * 2.0);
}

use rustellar_core::LightCurve;

use crate::peaks::{Refine, refined, slope_from};
use crate::periodogram::Buffer;
use crate::{Frequencies, LombScargle, Mean, Normalization, Periodogram};

#[test]
fn slope_from_is_the_reductions_derivative() {
    let time: Vec<f64> = (0..150_u32)
        .map(|i| 0.21 * f64::from(i) + 0.03 * f64::from(i * i % 5))
        .collect();
    let flux = time
        .iter()
        .map(|t| (std::f64::consts::TAU * 0.8 * t).sin() + 0.1 * (t * 3.1).cos())
        .collect();
    let lc = LightCurve::from_days(time, flux, vec![0.1; 150]).unwrap();
    for mean in [Mean::Floating, Mean::Zero] {
        let ls = LombScargle::new(&lc, mean).unwrap();
        let mut buffer = Buffer::new(lc.len());
        for f in [0.5, 0.79, 1.3] {
            let (sums, d) = ls.slope_sums(f, &mut buffer);
            let slope = slope_from(sums, d, 150.0);
            let h = 1e-6;
            let up = ls.fit(f + h, false, false, &mut buffer).reduction;
            let down = ls.fit(f - h, false, false, &mut buffer).reduction;
            let numeric = (up - down) / (2.0 * h) / std::f64::consts::TAU;
            assert!(
                (slope - numeric).abs() <= 1e-6 * numeric.abs().max(1.0),
                "{f}: {slope} {numeric}"
            );
        }
    }
}

/// A parabola with its top at 0.3.
struct Parabola;

impl Refine for Parabola {
    fn slope(&mut self, f: f64) -> f64 {
        0.3 - f
    }
    fn power(&mut self, f: f64) -> f64 {
        1.0 - (f - 0.3) * (f - 0.3)
    }
}

#[test]
fn refined_moves_each_peak_to_the_slopes_zero() {
    let frequencies = Frequencies::uniform(0.1, 0.03, 15).unwrap();
    let power = (0..15)
        .map(|k| Parabola.power(frequencies.get(k)))
        .collect();
    let periodogram = Periodogram {
        frequencies,
        power,
        normalization: Normalization::Standard,
    };
    let peaks = refined(&periodogram, 3, &mut Parabola);
    assert_eq!(peaks.len(), 1);
    assert!((peaks[0].frequency() - 0.3).abs() <= 2.0 * f64::EPSILON);
    assert_eq!(peaks[0].power(), 1.0);
}

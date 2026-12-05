use rustellar_core::LightCurve;

use crate::{BandModel, LombScargle, Mean, Multiband};

fn band(seed: u32, n: u32, shift: f64) -> LightCurve {
    let time: Vec<f64> = (0..n)
        .map(|i| shift + 0.43 * f64::from(i) + 0.07 * f64::from((i * seed) % 9))
        .collect();
    let flux = time
        .iter()
        .map(|t| 2.0 + 0.3 * (std::f64::consts::TAU * 0.61 * t).sin())
        .zip(0..n)
        .map(|(y, i)| y + 0.01 * f64::from((i * 7 + seed) % 5))
        .collect();
    let err = (0..n)
        .map(|i| 0.02 + 0.01 * f64::from((i + seed) % 3))
        .collect();
    LightCurve::from_days(time, flux, err).unwrap()
}

#[test]
fn one_shared_band_is_the_single_band_fit_bit_for_bit() {
    let lc = band(3, 120, 10.0);
    let single = LombScargle::new(&lc, Mean::Floating).unwrap();
    let mb = Multiband::new(std::slice::from_ref(&lc), Mean::Floating, BandModel::Shared).unwrap();
    let mut buffers = mb.buffers();
    let mut buffer = crate::periodogram::Buffer::new(lc.len());
    // Ordinary frequencies and ones below 1 / T, where the careful fit runs.
    for f in [1e-4, 3e-3, 0.2, 0.61, 2.0] {
        for residual in [false, true] {
            let a = mb.fit(f, residual, false, &mut buffers);
            let b = single.fit(f, residual, false, &mut buffer);
            assert_eq!((a.reduction, a.chi2), (b.reduction, b.chi2), "{f}");
        }
        assert_eq!(mb.slope(f, &mut buffers), single.slope(f, &mut buffer));
    }
}

#[test]
fn slopes_are_the_reductions_derivative() {
    let bands = [band(3, 90, 0.0), band(5, 70, 1.3), band(7, 50, -0.4)];
    for model in [BandModel::Shared, BandModel::Independent] {
        let mb = Multiband::new(&bands, Mean::Floating, model).unwrap();
        let mut buffers = mb.buffers();
        for f in [0.3, 0.6, 1.1] {
            let h = 1e-6;
            let up = mb.fit(f + h, false, false, &mut buffers).reduction;
            let down = mb.fit(f - h, false, false, &mut buffers).reduction;
            let numeric = (up - down) / (2.0 * h) / std::f64::consts::TAU;
            let slope = mb.slope(f, &mut buffers);
            assert!(
                (slope - numeric).abs() <= 1e-6 * numeric.abs().max(1.0),
                "{model:?} {f}: {slope} {numeric}"
            );
        }
    }
}

#[test]
fn independent_bands_add_their_own_fits() {
    let bands = [band(3, 90, 0.0), band(5, 70, 1.3)];
    let mb = Multiband::new(&bands, Mean::Subtracted, BandModel::Independent).unwrap();
    let mut buffers = mb.buffers();
    for f in [0.1, 0.61, 1.7] {
        let total = mb.fit(f, true, false, &mut buffers);
        let mut parts = (0.0, 0.0);
        for (b, buffer) in mb.bands.iter().zip(mb.buffers().iter_mut()) {
            let fit = b.fit(f, true, false, buffer);
            parts.0 += fit.reduction;
            parts.1 += fit.chi2;
        }
        assert!((total.reduction - parts.0).abs() <= 1e-15 * parts.0, "{f}");
        assert!((total.chi2 - parts.1).abs() <= 1e-15 * parts.1, "{f}");
    }
}

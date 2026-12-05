use rustellar_core::LightCurve;

use crate::fap::{gamma_ratio, variance};
use crate::{BandModel, Mean, Multiband};

#[test]
#[expect(
    clippy::excessive_precision,
    reason = "40-digit references, rounded once"
)]
fn gamma_ratio_to_a_few_roundings() {
    // G(x + 1/2) / G(x) at 40 digits (mpmath), rounded.
    for (x, want) in [
        (0.5, 0.564_189_583_547_756_286_948_079_5),
        (1.0, 0.886_226_925_452_758_013_649_083_7),
        (2.5, 1.504_505_556_127_350_098_528_212),
        (7.0, 2.598_964_313_608_039_370_105_663),
        (19.5, 4.387_667_120_628_882_278_244_735),
        (20.0, 4.444_275_161_239_915_144_577_549),
        (33.3, 5.748_995_165_713_226_005_899_667),
        (1e3, 31.618_824_001_815_912_821_167_01),
        (5e5, 707.106_604_409_874_324_878_496_7),
    ] {
        let got = gamma_ratio(x);
        assert!(
            (got - want).abs() <= 8.0 * f64::EPSILON * want,
            "{x}: {got} {want}"
        );
    }
}

#[test]
fn variance_of_every_bands_times_about_their_common_mean() {
    // Weights 1 and 4 (errors 1 and 0.5): band 0 at 0, 1, 2 with weight
    // 1; band 1 at 10 and 12 with weight 4. Weighted mean (3 + 88) / 11,
    // and the variance about it.
    let bands = [
        LightCurve::from_days(vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 0.5], vec![1.0; 3]).unwrap(),
        LightCurve::from_days(vec![10.0, 12.0], vec![3.0, 1.0], vec![0.5; 2]).unwrap(),
    ];
    let mb = Multiband::new(&bands, Mean::Floating, BandModel::Shared).unwrap();
    let refs: Vec<_> = mb.bands.iter().collect();
    let (times, weights) = ([0.0, 1.0, 2.0, 10.0, 12.0], [1.0, 1.0, 1.0, 4.0, 4.0]);
    let mean = 91.0 / 11.0;
    let want: f64 = times
        .iter()
        .zip(weights)
        .map(|(t, w)| w * (t - mean) * (t - mean))
        .sum::<f64>()
        / 11.0;
    let got = variance(&refs);
    assert!(
        (got - want).abs() <= 4.0 * f64::EPSILON * want,
        "{got} {want}"
    );
    // One band alone: 0, 1 and 2 equally weighted (measured from the
    // centre of both bands, so to roundings of the span).
    let one = variance(&refs[..1]);
    assert!((one - 2.0 / 3.0).abs() <= 64.0 * f64::EPSILON, "{one}");
}

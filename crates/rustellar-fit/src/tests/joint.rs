use crate::lm::Residuals;
use crate::{
    Epoch, ImpactParameter, JointFit, JointParameter, LightCurve, LimbDarkening, Parameter,
    RadiusRatio, ScaledSemiMajorAxis, TimeDelta, TransitFit, TransitParams,
};

fn params(t0: f64, k: f64, u1: f64) -> TransitParams {
    TransitParams::new(
        Epoch::from_days(t0).unwrap(),
        TimeDelta::from_days(3.0).unwrap(),
        RadiusRatio::new(k).unwrap(),
        ScaledSemiMajorAxis::new(10.0).unwrap(),
        ImpactParameter::new(0.4).unwrap(),
        LimbDarkening::quadratic(u1, 0.2).unwrap(),
    )
    .unwrap()
}

fn curve(first: f64, n: u32) -> LightCurve {
    let time: Vec<f64> = (0..n)
        .map(|i| 0.002f64.mul_add(f64::from(i), first))
        .collect();
    LightCurve::from_days(time, vec![1.0; n as usize], vec![1e-3; n as usize]).unwrap()
}

#[test]
fn layout() {
    let (a, b) = (curve(1.1, 200), curve(4.1, 150));
    let fits = vec![
        TransitFit::new(&a, params(1.3, 0.1, 0.4)).with_fixed(Parameter::Period),
        TransitFit::new(&b, params(1.3, 0.1, 0.4)).with_fixed(Parameter::U2),
    ];
    let joint = JointFit::new(fits.clone()).unwrap();
    let shared = JointParameter::shared;
    let of = JointParameter::of;
    assert_eq!(
        joint.free(),
        [
            shared(Parameter::MidTime),
            shared(Parameter::RadiusRatio),
            shared(Parameter::SemiMajorAxis),
            shared(Parameter::ImpactParameter),
            of(0, Parameter::U1),
            of(0, Parameter::U2),
            of(0, Parameter::Baseline),
            of(1, Parameter::U1),
            of(1, Parameter::Baseline),
        ]
    );
    let separate = JointFit::new(fits)
        .unwrap()
        .with_separate_radius_ratios(true);
    assert_eq!(separate.free()[1], of(0, Parameter::RadiusRatio));
    assert!(separate.free().contains(&of(1, Parameter::RadiusRatio)));
    let (joint, x0, steps) = separate.set_up();
    assert_eq!((joint.len(), x0.len(), steps.len()), (350, 10, 10));
}

/// Each light curve's Jacobian in its rows and columns of the joint one,
/// as differencing the joint residuals gives.
#[test]
fn jacobian_matches_differencing() {
    let (a, b) = (curve(1.1, 200), curve(4.1, 150));
    let fits = vec![
        TransitFit::new(&a, params(1.301, 0.1, 0.4)),
        TransitFit::new(&b, params(1.3, 0.11, 0.3)).with_fixed(Parameter::U2),
    ];
    let separate = JointFit::new(fits)
        .unwrap()
        .with_separate_radius_ratios(true);
    let (mut joint, x, _) = separate.set_up();
    let (m, n) = (joint.len(), x.len());
    // Twice, the second over the first's entries.
    let mut jac = vec![f64::NAN; m * n];
    for _ in 0..2 {
        assert!(joint.jacobian(&x, &mut jac));
    }
    let (mut up, mut down) = (vec![0.0; m], vec![0.0; m]);
    for j in 0..n {
        let h = 1e-7 * x[j].abs().max(0.1);
        let mut xs = x.clone();
        xs[j] = x[j] + h;
        assert!(joint.eval(&xs, &mut up));
        xs[j] = x[j] - h;
        assert!(joint.eval(&xs, &mut down));
        let column = &jac[j * m..(j + 1) * m];
        let scale = column.iter().fold(1.0f64, |s, c| s.max(c.abs()));
        for (i, c) in column.iter().enumerate() {
            let fd = (up[i] - down[i]) / (2.0 * h);
            assert!(
                (c - fd).abs() < 1e-5 * scale,
                "column {j}, row {i}: {c} {fd}"
            );
        }
    }
    // A bound of the second light curve's, in its own column alone.
    let mut on = x.clone();
    let u1 = separate
        .free()
        .iter()
        .position(|&p| p == JointParameter::of(1, Parameter::U1))
        .unwrap();
    on[u1] = 0.8;
    let normals = joint.bounds(&on);
    assert_eq!(normals.len(), 1);
    assert!(
        normals[0]
            .iter()
            .enumerate()
            .all(|(i, &g)| (i == u1) == (g != 0.0))
    );
    // Projected onto it.
    on[u1] = 0.9;
    joint.project(&mut on);
    assert_eq!(on[u1], 0.8);
}

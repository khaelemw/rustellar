use crate::model::covariance;

#[test]
fn covariance_is_the_inverse_in_the_flux_units() {
    // [[2, 1], [1, 3]]^-1 = [[3, -1], [-1, 2]] / 5, over the weights' scale.
    let [aa, ab, bb] = covariance(2.0, 1.0, 3.0, 2.0, 1.0).unwrap();
    assert!((aa - 0.6).abs() < 1e-15 && (ab + 0.2).abs() < 1e-15 && (bb - 0.4).abs() < 1e-15);
    let [aa, ab, bb] = covariance(2.0, 1.0, 3.0, 2.0, 4.0).unwrap();
    assert!((aa - 0.15).abs() < 1e-15 && (ab + 0.05).abs() < 1e-15 && (bb - 0.1).abs() < 1e-15);
}

#[test]
fn no_covariance_where_the_terms_are_the_same_at_the_points() {
    assert_eq!(covariance(1.0, 1.0, 1.0, 10.0, 1.0), None);
    assert_eq!(covariance(0.0, 0.0, 0.0, 10.0, 1.0), None);
}

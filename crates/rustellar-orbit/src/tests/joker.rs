// The marginal likelihood against the dense formula, and the linear
// parameters' draws against their conditional posterior.

use std::f64::consts::TAU;

use crate::rng::Rng;
use crate::{Joker, JokerPrior, Orbit, PriorSample, RvData};

fn setup(trend: bool) -> (Joker, PriorSample) {
    let t1: Vec<f64> = (0..7)
        .map(|i| 13.1 * f64::from(i) + 0.3 * f64::from(i * i))
        .collect();
    let t2: Vec<f64> = (0..4).map(|i| 5.0 + 21.7 * f64::from(i)).collect();
    let truth = Orbit::new(23.0, 4.0, 0.3, 1.0, 2.0).unwrap();
    let v = |t: &[f64], off: f64| {
        t.iter()
            .map(|&x| truth.velocity(x) + off)
            .collect::<Vec<_>>()
    };
    let d1 = RvData::new(t1.clone(), v(&t1, 1.0), vec![0.2; 7]).unwrap();
    let d2 = RvData::new(t2.clone(), v(&t2, -3.0), vec![0.5, 0.4, 0.3, 0.6]).unwrap();
    let mut prior = JokerPrior::new(2.0, 500.0, 10.0, 100.0, 5.0)
        .unwrap()
        .with_offset(1, -2.0, 3.0)
        .unwrap();
    if trend {
        prior = prior.with_trend(0.05).unwrap();
    }
    let joker = Joker::new(vec![d1, d2], prior).unwrap();
    let s = PriorSample {
        period: 22.0,
        eccentricity: 0.25,
        argument_of_periastron: 1.3,
        mean_anomaly: 2.0,
        jitter: 0.15,
    };
    (joker, s)
}

/// The design matrix, the prior means and variances, the velocities and
/// their variances.
type Dense = (Vec<Vec<f64>>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

fn dense(joker: &Joker, s: &PriorSample, trend: bool) -> Dense {
    let tp = joker.reference_time() + s.period * s.mean_anomaly / TAU;
    let shape = Orbit::from_periastron(s.period, 1.0, s.eccentricity, s.argument_of_periastron, tp)
        .unwrap();
    let ksd =
        10.0 * (s.period / 100.0).powf(-1.0 / 3.0) / (1.0 - s.eccentricity * s.eccentricity).sqrt();
    let mut mean = vec![0.0, 0.0, -2.0];
    let mut var = vec![ksd * ksd, 25.0, 9.0];
    if trend {
        mean.push(0.0);
        var.push(0.0025);
    }
    let (mut m, mut y, mut c) = (Vec::new(), Vec::new(), Vec::new());
    for (j, d) in joker.data.iter().enumerate() {
        for i in 0..d.len() {
            let t = d.time()[i];
            let mut row = vec![
                shape.velocity(t),
                f64::from(u8::from(j == 0)),
                f64::from(u8::from(j == 1)),
            ];
            if trend {
                row.push(t - joker.reference_time());
            }
            m.push(row);
            y.push(d.velocity()[i]);
            c.push(d.error()[i] * d.error()[i] + s.jitter * s.jitter);
        }
    }
    (m, mean, var, y, c)
}

/// Cholesky of a symmetric positive-definite matrix (row-major).
fn cholesky(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let sum = a[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            l[i][j] = if i == j { sum.sqrt() } else { sum / l[j][j] };
        }
    }
    l
}

#[test]
fn marginal_likelihood_matches_the_dense_formula() {
    for trend in [false, true] {
        let (joker, s) = setup(trend);
        let (m, mean, var, y, c) = dense(&joker, &s, trend);
        let n = y.len();
        // B = C + M Lambda M^T; ln L = -(r^T B^-1 r + ln det(2 pi B)) / 2.
        let b: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|k| {
                        let mut v: f64 = m[i]
                            .iter()
                            .zip(&m[k])
                            .zip(&var)
                            .map(|((a, b), l)| a * b * l)
                            .sum();
                        if i == k {
                            v += c[i];
                        }
                        v
                    })
                    .collect()
            })
            .collect();
        let r: Vec<f64> = (0..n)
            .map(|i| y[i] - m[i].iter().zip(&mean).map(|(a, b)| a * b).sum::<f64>())
            .collect();
        let l = cholesky(&b);
        let mut z = vec![0.0; n];
        for i in 0..n {
            let mut v = r[i];
            for k in 0..i {
                v -= l[i][k] * z[k];
            }
            z[i] = v / l[i][i];
        }
        let chi: f64 = z.iter().map(|v| v * v).sum();
        let log_det: f64 = (0..n).map(|i| 2.0 * l[i][i].ln() + TAU.ln()).sum();
        let expect = -0.5 * (chi + log_det);
        let ours = joker.marginal_log_likelihood(&s);
        assert!(
            (ours - expect).abs() < 1e-11 * expect.abs().max(1.0),
            "trend {trend}: {ours} {expect}"
        );
    }
    // Outside the support: -inf.
    let (joker, mut s) = setup(false);
    s.eccentricity = 1.0;
    assert_eq!(joker.marginal_log_likelihood(&s), f64::NEG_INFINITY);
}

#[test]
fn linear_draws_follow_their_posterior() {
    let (joker, s) = setup(true);
    let (m, mean, var, y, c) = dense(&joker, &s, true);
    let l = mean.len();
    // The posterior: precision P = Lambda^-1 + M^T C^-1 M, mean P^-1 (Lambda^-1 mu + M^T C^-1 y).
    let mut p = vec![vec![0.0; l]; l];
    let mut rhs = vec![0.0; l];
    for a in 0..l {
        p[a][a] = 1.0 / var[a];
        rhs[a] = mean[a] / var[a];
        for i in 0..y.len() {
            rhs[a] += m[i][a] * y[i] / c[i];
            for b in 0..l {
                p[a][b] += m[i][a] * m[i][b] / c[i];
            }
        }
    }
    let ch = cholesky(&p);
    let solve = |v: &[f64]| {
        let mut z = vec![0.0; l];
        for i in 0..l {
            let mut x = v[i];
            for k in 0..i {
                x -= ch[i][k] * z[k];
            }
            z[i] = x / ch[i][i];
        }
        for i in (0..l).rev() {
            let mut x = z[i];
            for k in i + 1..l {
                x -= ch[k][i] * z[k];
            }
            z[i] = x / ch[i][i];
        }
        z
    };
    let post_mean = solve(&rhs);
    let n = 40_000;
    let mut rng = Rng::new(11);
    let mut sums = vec![0.0; l];
    let mut squares = vec![0.0; l];
    for _ in 0..n {
        let d = joker.posterior(&s, 0.0, &mut rng).unwrap();
        let x = [
            d.orbit().semi_amplitude(),
            d.offsets()[0],
            d.offsets()[1],
            d.trend().unwrap(),
        ];
        for k in 0..l {
            sums[k] += x[k];
            squares[k] += x[k] * x[k];
        }
    }
    for k in 0..l {
        let unit = |i: usize| {
            let mut e = vec![0.0; l];
            e[i] = 1.0;
            e
        };
        let post_var = solve(&unit(k))[k];
        let mean_k = sums[k] / f64::from(n);
        let var_k = squares[k] / f64::from(n) - mean_k * mean_k;
        assert!(
            (mean_k - post_mean[k]).abs() < 5.0 * (post_var / f64::from(n)).sqrt(),
            "{k}: {mean_k} {}",
            post_mean[k]
        );
        assert!(
            (var_k / post_var - 1.0).abs() < 0.04,
            "{k}: {var_k} {post_var}"
        );
    }
}

#[test]
fn prior_samples_follow_the_prior() {
    let (joker, _) = setup(false);
    let s = joker.prior_samples(100_000, 5);
    // ln P uniform on [ln 2, ln 500].
    let lnp: f64 = s.iter().map(|x| x.period.ln()).sum::<f64>() / 1e5;
    let expect = 0.5 * (2.0f64.ln() + 500.0f64.ln());
    assert!((lnp - expect).abs() < 0.01, "{lnp} {expect}");
    let e: f64 = s.iter().map(|x| x.eccentricity).sum::<f64>() / 1e5;
    assert!((e - 0.867 / (0.867 + 3.03)).abs() < 0.003, "{e}");
    let w: f64 = s.iter().map(|x| x.argument_of_periastron).sum::<f64>() / 1e5;
    assert!((w - std::f64::consts::PI).abs() < 0.02);
    assert!(
        s.iter()
            .all(|x| x.jitter == 0.0 && (0.0..TAU).contains(&x.mean_anomaly))
    );
    // The same from the same seed.
    assert_eq!(joker.prior_samples(10, 5), s[..10].to_vec());
}

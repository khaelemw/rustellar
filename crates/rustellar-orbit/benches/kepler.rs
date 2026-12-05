// Speed of Kepler's equation, for the numbers in the README: a million
// mean anomalies at a time, at several eccentricities.
//
// Run with `cargo bench -p rustellar-orbit`.

use std::{f64::consts::PI, hint::black_box, num::NonZeroUsize};

use criterion::{Criterion, criterion_group, criterion_main};
use rustellar_orbit::Kepler;

fn anomalies(c: &mut Criterion) {
    let m: Vec<f64> = (0..1_000_000)
        .map(|i| -PI + 2.0 * PI * f64::from(i) / 1e6)
        .collect();
    let mut group = c.benchmark_group("anomalies");
    for e in [0.1, 0.5, 0.9, 0.999] {
        let kepler = Kepler::new(e).unwrap();
        group.bench_function(format!("e {e}"), |b| {
            b.iter(|| kepler.anomalies_many(black_box(&m), NonZeroUsize::MIN));
        });
    }
    group.finish();
}

criterion_group!(benches, anomalies);
criterion_main!(benches);

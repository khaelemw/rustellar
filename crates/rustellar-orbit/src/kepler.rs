//! Kepler's equation, `M = E - e sin E`, for the eccentric anomaly `E` and
//! from it the true anomaly.

use std::f64::consts::PI;
use std::num::NonZeroUsize;
use std::thread;

use crate::OrbitError;

/// 2 pi in two parts: the leading part as rounded, and the rest.
const TWO_PI_HI: f64 = std::f64::consts::TAU;
const TWO_PI_LO: f64 = 2.449_293_598_294_706_4e-16;

/// Below this eccentric anomaly, for eccentricities above a half, `E -
/// sin E` and `1 - cos E` come from their series, so that `E - e sin E`
/// and `1 - e cos E` lose nothing to cancellation.
const SERIES: f64 = 1.0;

/// A solver of Kepler's equation for one eccentricity.
///
/// The eccentric anomaly is found from Markley's (1995) starter, a
/// closed-form root of a cubic close to the equation, and his fifth-order
/// correction, whose residual `M - (E - e sin E)` is formed without
/// cancellation: as `(1 - e) E + e (E - sin E) - M` from series where `E`
/// is small and `e` near 1, which is where the textbook form loses
/// everything. Where the result could still move, a Newton step follows.
/// The sine and cosine of `E` come from the starter's by the angle-sum
/// formulas, so a solve costs one `sin_cos`.
///
/// The true anomaly follows from `E` with `1 - e cos E` formed as
/// `(1 - e) + e (1 - cos E)` and `sqrt(1 - e^2)` as
/// `sqrt((1 - e) (1 + e))`, so it too keeps its precision as `e` nears 1.
///
/// Any mean anomaly is accepted: it is reduced to `[-pi, pi]` with 2 pi in
/// two parts, exact to rounding for any size up to about `1e15`.
///
/// # Examples
///
/// ```
/// use rustellar_orbit::Kepler;
///
/// let kepler = Kepler::new(0.5)?;
/// let e_anomaly = kepler.eccentric_anomaly(1.0);
/// assert!((e_anomaly - 0.5 * e_anomaly.sin() - 1.0).abs() < 1e-15);
///
/// // An orbit's true anomaly: past periastron, ahead of the mean.
/// let a = kepler.anomalies(1.0);
/// assert!(a.true_anomaly() > e_anomaly && e_anomaly > 1.0);
/// # Ok::<(), rustellar_orbit::OrbitError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Kepler {
    e: f64,
    /// `1 - e`, exact for `e` from a half.
    one_less: f64,
    /// `sqrt((1 - e) (1 + e))`.
    root: f64,
}

/// The anomalies at one mean anomaly: the eccentric anomaly with its sine
/// and cosine, and the true anomaly's sine and cosine.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Anomalies {
    eccentric: f64,
    sin_eccentric: f64,
    cos_eccentric: f64,
    sin_true: f64,
    cos_true: f64,
    /// `1 - cos E`, without cancellation near `E = 0`.
    one_less_cos: f64,
}

impl Anomalies {
    /// The eccentric anomaly `E`, in `[-pi, pi]`.
    #[must_use]
    pub const fn eccentric(self) -> f64 {
        self.eccentric
    }

    /// `sin E`.
    #[must_use]
    pub const fn sin_eccentric(self) -> f64 {
        self.sin_eccentric
    }

    /// `cos E`.
    #[must_use]
    pub const fn cos_eccentric(self) -> f64 {
        self.cos_eccentric
    }

    /// The sine of the true anomaly `f`.
    #[must_use]
    pub const fn sin_true(self) -> f64 {
        self.sin_true
    }

    /// The cosine of the true anomaly `f`.
    #[must_use]
    pub const fn cos_true(self) -> f64 {
        self.cos_true
    }

    /// The true anomaly `f`, in `[-pi, pi]`.
    #[must_use]
    pub fn true_anomaly(self) -> f64 {
        self.sin_true.atan2(self.cos_true)
    }

    /// `1 - cos E`, without cancellation near `E = 0`.
    pub(crate) const fn one_less_cos(self) -> f64 {
        self.one_less_cos
    }
}

impl Kepler {
    /// A solver for eccentricity `e`.
    ///
    /// # Errors
    ///
    /// [`OrbitError::Eccentricity`] unless `0 <= e < 1`.
    pub fn new(e: f64) -> Result<Self, OrbitError> {
        if !(0.0..1.0).contains(&e) {
            return Err(OrbitError::Eccentricity);
        }
        let one_less = 1.0 - e;
        Ok(Self {
            e,
            one_less,
            root: (one_less * (1.0 + e)).sqrt(),
        })
    }

    /// The eccentricity.
    #[must_use]
    pub const fn eccentricity(&self) -> f64 {
        self.e
    }

    /// `1 - e`.
    pub(crate) const fn one_less(&self) -> f64 {
        self.one_less
    }

    /// `sqrt(1 - e^2)`.
    pub(crate) const fn root(&self) -> f64 {
        self.root
    }

    /// `1 - e cos E` from `1 - cos E`, without cancellation.
    pub(crate) fn distance(&self, one_less_cos: f64) -> f64 {
        self.e.mul_add(one_less_cos, self.one_less)
    }

    /// The eccentric anomaly at mean anomaly `m` (radians), in
    /// `[-pi, pi]`; NaN for a NaN or infinite `m`.
    #[must_use]
    pub fn eccentric_anomaly(&self, m: f64) -> f64 {
        self.anomalies(m).eccentric
    }

    /// The true anomaly at mean anomaly `m` (radians), in `[-pi, pi]`.
    #[must_use]
    pub fn true_anomaly(&self, m: f64) -> f64 {
        self.anomalies(m).true_anomaly()
    }

    /// Every anomaly at mean anomaly `m` (radians).
    #[must_use]
    pub fn anomalies(&self, m: f64) -> Anomalies {
        self.anomalies_with(m, None)
    }

    /// Every anomaly at `m`, the starter from `table` if given.
    fn anomalies_with(&self, m: f64, table: Option<&Table>) -> Anomalies {
        let r = reduce(m);
        let negative = r.is_sign_negative();
        let (big_e, s, c, one_less_cos) = self.solve(r.abs(), table);
        // 1 - e cos E and cos E - e, each without cancellation.
        let inv = 1.0 / self.distance(one_less_cos);
        let sin_true = self.root * s * inv;
        let cos_true = (self.one_less - one_less_cos) * inv;
        let sign = if negative { -1.0 } else { 1.0 };
        Anomalies {
            eccentric: sign * big_e,
            sin_eccentric: sign * s,
            cos_eccentric: c,
            sin_true: sign * sin_true,
            cos_true,
            one_less_cos,
        }
    }

    /// Every anomaly at each mean anomaly of `m`, over `threads` threads
    /// (the same to the bit on any number).
    ///
    /// For 64 or more, the starting guesses come from a table
    /// made for this eccentricity first (Taylor series of the inverse of
    /// Kepler's equation about 65 points, as Brandt et al. 2021 tabulate
    /// it), which saves Markley's starter and leaves a third-order step
    /// enough, about halving the time. The results are as accurate either
    /// way, though they may differ in the last bit.
    #[must_use]
    pub fn anomalies_many(&self, m: &[f64], threads: NonZeroUsize) -> Vec<Anomalies> {
        let mut out = vec![Anomalies::default(); m.len()];
        self.anomalies_into(m, &mut out, threads);
        out
    }

    /// As [`anomalies_many`](Self::anomalies_many), into `out`, which is
    /// as long as `m` (or the solves stop at the shorter): for reusing one
    /// buffer over many calls.
    pub fn anomalies_into(&self, m: &[f64], out: &mut [Anomalies], threads: NonZeroUsize) {
        let n = m.len().min(out.len());
        let (m, out) = (&m[..n], &mut out[..n]);
        let table = (n >= TABLE_FROM).then(|| self.table());
        let table = table.as_ref();
        let threads = threads.get().min(n.div_ceil(4096)).max(1);
        if threads == 1 {
            for (o, &x) in out.iter_mut().zip(m) {
                *o = self.anomalies_with(x, table);
            }
            return;
        }
        let chunk = n.div_ceil(threads);
        thread::scope(|scope| {
            for (o, x) in out.chunks_mut(chunk).zip(m.chunks(chunk)) {
                scope.spawn(move || {
                    for (o, &x) in o.iter_mut().zip(x) {
                        *o = self.anomalies_with(x, table);
                    }
                });
            }
        });
    }

    /// `E`, `sin E`, `cos E` and `1 - cos E` for `m` in `[0, pi]`.
    fn solve(&self, m: f64, table: Option<&Table>) -> (f64, f64, f64, f64) {
        if m == 0.0 {
            return (0.0, 0.0, 1.0, 0.0);
        }
        if m.is_nan() {
            return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
        }
        if let Some(x) = table.and_then(|t| t.starter(m)) {
            let terms = self.terms(x, m);
            let step = terms.halley();
            // Halley's step leaves an error of about its cube; the table's
            // starters are within 1e-6 of E, so this holds but for rounding.
            if step.abs() <= 1e-5 * x {
                return terms.finish(x, step);
            }
        }
        let mut x = self.starter(m);
        let mut terms = self.terms(x, m);
        let mut step = terms.markley();
        // Markley's step leaves an error of about its own size to the fifth
        // power, relative to E; where it was large (near e = 1, where the
        // starter is poorest) Newton's steps follow, each leaving about its
        // square.
        let mut limit = 3e-4;
        for _ in 0..64 {
            if step.abs() <= limit * x {
                break;
            }
            x = (x + step).clamp(0.0, PI);
            terms = self.terms(x, m);
            step = terms.newton();
            limit = 1e-8;
        }
        terms.finish(x, step)
    }

    /// The table of starting guesses for this eccentricity.
    fn table(&self) -> Table {
        let e = self.e;
        let mut nodes = Vec::with_capacity(NODES + 1);
        for k in 0..=NODES {
            #[allow(clippy::cast_precision_loss)]
            let x = if k == NODES {
                PI
            } else {
                PI * k as f64 / NODES as f64
            };
            let t = self.terms(x, 0.0);
            // The inverse function's derivatives (Lagrange inversion), from
            // the derivatives of g(E) = E - e sin E: 1 - e cos E, e sin E,
            // e cos E, -e sin E and -e cos E.
            let (g1, g2, g3) = (t.f1, t.f2, t.f3);
            let (g4, g5) = (-g2, -g3);
            let inv = 1.0 / g1;
            let inv2 = inv * inv;
            let c1 = inv;
            let c2 = -g2 * inv2 * inv / 2.0;
            let c3 = 3.0f64.mul_add(g2 * g2, -(g1 * g3)) * inv2 * inv2 * inv / 6.0;
            let c4 = (-15.0 * g2 * g2 * g2 + 10.0 * g1 * g2 * g3 - g1 * g1 * g4)
                * inv2
                * inv2
                * inv2
                * inv
                / 24.0;
            let c5 = (105.0 * g2.powi(4) - 105.0 * g1 * g2 * g2 * g3
                + 10.0 * g1 * g1 * g3 * g3
                + 15.0 * g1 * g1 * g2 * g4
                - g1 * g1 * g1 * g5)
                * inv2.powi(4)
                * inv
                / 120.0;
            nodes.push(Node {
                x,
                m: t.f0,
                c: [c1, c2, c3, c4, c5],
            });
        }
        // A bin is used where its series reaches the next node to 1e-6 (not
        // near e = 1 and M = 0, where the inverse is all but singular).
        let usable = (0..NODES)
            .map(|k| {
                let (a, b) = (&nodes[k], &nodes[k + 1]);
                (a.eval(b.m) - b.x).abs() <= 1e-6 * b.x && e < 1.0
            })
            .collect();
        let lookup = (0..=LOOKUP)
            .map(|j| {
                #[allow(clippy::cast_precision_loss)]
                let at = PI * j as f64 / LOOKUP as f64;
                let k = nodes[..NODES].iter().rposition(|n| n.m <= at).unwrap_or(0);
                u16::try_from(k).unwrap_or(0)
            })
            .collect();
        Table {
            nodes,
            usable,
            lookup,
        }
    }

    /// Markley's (1995) starter for `m` in `(0, pi]`.
    fn starter(&self, m: f64) -> f64 {
        let e = self.e;
        let pi2 = PI * PI;
        let alpha = (1.6 * PI).mul_add((PI - m) / (1.0 + e), 3.0 * pi2) / (pi2 - 6.0);
        let d = 3.0f64.mul_add(self.one_less, alpha * e);
        let q = (2.0 * alpha * d).mul_add(self.one_less, -(m * m));
        let r = (3.0 * alpha * d * (d - self.one_less)).mul_add(m, m * m * m);
        let w = (r.abs() + q.mul_add(q * q, r * r).sqrt()).powf(2.0 / 3.0);
        let x = ((2.0 * r * w) / w.mul_add(w, q.mul_add(w, q * q)) + m) / d;
        x.clamp(0.0, PI)
    }

    /// The residual `E - e sin E - M` at `x` and its derivatives.
    fn terms(&self, x: f64, m: f64) -> Terms {
        let (s, c) = x.sin_cos();
        let e = self.e;
        let (f0, one_less_cos) = if x < SERIES && e > 0.5 {
            let (x_less_sin, one_less_cos) = series(x);
            (
                self.one_less.mul_add(x, e.mul_add(x_less_sin, -m)),
                one_less_cos,
            )
        } else {
            ((-e).mul_add(s, x - m), 1.0 - c)
        };
        Terms {
            f0,
            f1: e.mul_add(one_less_cos, self.one_less),
            f2: e * s,
            f3: e * c,
            s,
            c,
            one_less_cos,
        }
    }
}

/// The residual and its derivatives at a trial anomaly, with its sine and
/// cosine.
struct Terms {
    /// `E - e sin E - M`.
    f0: f64,
    /// `1 - e cos E`.
    f1: f64,
    /// `e sin E`.
    f2: f64,
    /// `e cos E`.
    f3: f64,
    s: f64,
    c: f64,
    one_less_cos: f64,
}

impl Terms {
    /// Markley's fifth-order correction.
    fn markley(&self) -> f64 {
        let Self { f0, f1, f2, f3, .. } = *self;
        let d3 = -f0 / (0.5 * f0).mul_add(-f2 / f1, f1);
        let d4 = -f0 / (d3 * d3 / 6.0).mul_add(f3, (0.5 * d3).mul_add(f2, f1));
        let d42 = d4 * d4;
        -f0 / (d42 * d4 / 24.0).mul_add(-f2, (d42 / 6.0).mul_add(f3, (0.5 * d4).mul_add(f2, f1)))
    }

    /// Halley's step: third order, one division.
    fn halley(&self) -> f64 {
        -self.f0 * self.f1 / self.f1.mul_add(self.f1, -0.5 * self.f0 * self.f2)
    }

    /// Newton's step.
    fn newton(&self) -> f64 {
        -self.f0 / self.f1
    }

    /// `E = x + step`, with its sine, cosine and `1 - cos E` from `x`'s by
    /// the angle-sum formulas.
    fn finish(&self, x: f64, step: f64) -> (f64, f64, f64, f64) {
        let big_e = x + step;
        let h2 = step * step;
        // sin and 1 - cos of the step, from their series (|step| < 1e-3).
        let sin_d = step * (h2 / 6.0).mul_add(-(h2 / 20.0).mul_add(-1.0, 1.0), 1.0);
        let one_less_cos_d = 0.5 * h2 * (h2 / 12.0).mul_add(-1.0, 1.0);
        let (s, c) = (self.s, self.c);
        let sin = c.mul_add(sin_d, s.mul_add(-one_less_cos_d, s));
        let cos = (-s).mul_add(sin_d, c.mul_add(-one_less_cos_d, c));
        let one_less_cos = s.mul_add(
            sin_d,
            self.one_less_cos
                .mul_add(-one_less_cos_d, self.one_less_cos + one_less_cos_d),
        );
        (big_e, sin, cos, one_less_cos)
    }
}

/// Solves at least this many at once start from a table.
const TABLE_FROM: usize = 64;
/// The table's nodes, evenly in `E` over `[0, pi]`, less one.
const NODES: usize = 64;
/// The lookup from `M` to a node, evenly over `[0, pi]`, less one.
const LOOKUP: usize = 256;

/// One node of the table: `E`, `M` there and the inverse's Taylor
/// coefficients about it.
#[derive(Debug, Clone, Copy)]
struct Node {
    x: f64,
    m: f64,
    c: [f64; 5],
}

impl Node {
    /// The series' `E` at `m`.
    fn eval(&self, m: f64) -> f64 {
        let d = m - self.m;
        let [c1, c2, c3, c4, c5] = self.c;
        let p = c5
            .mul_add(d, c4)
            .mul_add(d, c3)
            .mul_add(d, c2)
            .mul_add(d, c1);
        p.mul_add(d, self.x)
    }
}

/// Starting guesses for one eccentricity: Taylor series of `E(M)` about
/// nodes evenly spaced in `E`.
#[derive(Debug, Clone)]
struct Table {
    nodes: Vec<Node>,
    /// Whether each bin's series is close enough to use.
    usable: Vec<bool>,
    /// For `M = pi j / LOOKUP`, the last node at or below it.
    lookup: Vec<u16>,
}

impl Table {
    /// The starting guess at `m` in `(0, pi]`, or `None` in a bin whose
    /// series is not close enough.
    fn starter(&self, m: f64) -> Option<f64> {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let j = ((m * (LOOKUP as f64 / PI)) as usize).min(LOOKUP);
        let mut k = usize::from(self.lookup[j]);
        while k + 1 < NODES && self.nodes[k + 1].m <= m {
            k += 1;
        }
        self.usable[k].then(|| self.nodes[k].eval(m).clamp(0.0, PI))
    }
}

/// `x - sin x` and `1 - cos x` for `0 <= x < 1`, from their Taylor series
/// (to `x^19` and `x^18`), each to about an ulp.
pub(crate) fn series(x: f64) -> (f64, f64) {
    let x2 = x * x;
    let (mut a, mut b) = (0.0_f64, 0.0_f64);
    for (&odd, &even) in SIN_SERIES.iter().zip(&COS_SERIES) {
        a = a.mul_add(x2, odd);
        b = b.mul_add(x2, even);
    }
    (a * x * x2, b * x2)
}

/// `(-1)^(k + 1) / (2k + 1)!` for k from 9 down to 1: `x - sin x` is
/// `x^3` times their polynomial in `x^2`.
const SIN_SERIES: [f64; 9] = [
    1.0 / 121_645_100_408_832_000.0,
    -1.0 / 355_687_428_096_000.0,
    1.0 / 1_307_674_368_000.0,
    -1.0 / 6_227_020_800.0,
    1.0 / 39_916_800.0,
    -1.0 / 362_880.0,
    1.0 / 5_040.0,
    -1.0 / 120.0,
    1.0 / 6.0,
];

/// `(-1)^(k + 1) / (2k)!` for k from 9 down to 1: `1 - cos x` is `x^2`
/// times their polynomial in `x^2`.
const COS_SERIES: [f64; 9] = [
    1.0 / 6_402_373_705_728_000.0,
    -1.0 / 20_922_789_888_000.0,
    1.0 / 87_178_291_200.0,
    -1.0 / 479_001_600.0,
    1.0 / 3_628_800.0,
    -1.0 / 40_320.0,
    1.0 / 720.0,
    -1.0 / 24.0,
    1.0 / 2.0,
];

/// `m` less the multiple of 2 pi nearest it: in `[-pi, pi]`.
pub(crate) fn reduce(m: f64) -> f64 {
    if (-PI..=PI).contains(&m) {
        return m;
    }
    let k = (m / TWO_PI_HI).round();
    let r = (-k).mul_add(TWO_PI_HI, m);
    (-k).mul_add(TWO_PI_LO, r)
}

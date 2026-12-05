//! Sampling aliases: periods whose frequency differs from the candidate's
//! by a frequency the observations themselves repeat at, found from the
//! light curve's own spectral window (Deeming 1975; Roberts, Lehar &
//! Dreher 1987).

use std::f64::consts::TAU;
use std::fmt;
use std::num::NonZeroUsize;
use std::thread;

use rustellar_core::{Epoch, LightCurve, TimeDelta};

use crate::sum::Sum;
use crate::{
    Candidate, Evidence, Fit, Refined, Shape, SignalToNoise, VetError, evidence, refine,
    signal_to_noise,
};

/// Grid points per `1 / T` in the window's search: its peaks are about
/// `1 / T` wide.
const OVERSAMPLE: f64 = 5.0;

/// Window grid points between exact restarts of each point's turn (the
/// recurrence's rounding grows with the steps).
const RESTART: usize = 128;

/// Points per block in the window's scan: a block's turns and steps,
/// four arrays, fit in a core's first-level cache.
const BLOCK: usize = 1024;

/// Golden-section steps refining a window peak where its derivative does
/// not bracket it: the bracket shrinks to `0.618^60`, about `3e-13`, of a
/// grid step.
const GOLDEN: u32 = 60;

/// The spectral window of `lc`'s times at each of `frequencies`, in cycles
/// per day: `|sum_k e^(2 pi i f t_k)|^2 / n^2`, 1 at zero frequency and at
/// any frequency every time repeats at, and near 0 where the times are
/// spread evenly in phase. It depends on the times alone.
///
/// Each point's phase is reduced to cycles from the exact product of the
/// frequency and its time from the light curve's middle (that time kept
/// exactly, in two parts), and the sum is compensated.
///
/// # Examples
///
/// ```
/// use rustellar_vet::{LightCurve, spectral_window};
///
/// // Once a night for 30 nights, a little later each night.
/// let time: Vec<f64> = (0..30).map(|i| f64::from(i) + 0.001 * f64::from(i)).collect();
/// let lc = LightCurve::from_days(time, vec![1.0; 30], vec![1e-3; 30])?;
/// let w = spectral_window(&lc, &[0.0, 1.0 / 1.001, 0.5]);
/// assert!((w[0] - 1.0).abs() < 1e-15 && (w[1] - 1.0).abs() < 1e-12 && w[2] < 1e-3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[must_use]
pub fn spectral_window(lc: &LightCurve, frequencies: &[f64]) -> Vec<f64> {
    let time = centred(lc);
    frequencies.iter().map(|&f| window_at(&time, f)).collect()
}

/// A peak of the spectral window: a frequency the observations repeat at.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct WindowPeak {
    /// The frequency, in cycles per day.
    pub frequency: f64,
    /// The window there, from 0 to 1.
    pub power: f64,
}

/// What [`sampling_aliases`] looks for.
///
/// # Examples
///
/// ```
/// use rustellar_vet::SamplingOptions;
///
/// let options = SamplingOptions::default().with_peaks(3).with_orders(2);
/// assert_eq!((options.peaks, options.orders, options.min_power), (3, 2, 0.1));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SamplingOptions {
    /// The most window peaks used, strongest first (default 5).
    pub peaks: usize,
    /// Each peak's multiples used: aliases at `1 / P + k f_s` for `k` from
    /// `-orders` to `orders`, not 0 (default 1).
    pub orders: u16,
    /// The weakest window peak used (default 0.1).
    pub min_power: f64,
}

impl Default for SamplingOptions {
    fn default() -> Self {
        Self {
            peaks: 5,
            orders: 1,
            min_power: 0.1,
        }
    }
}

impl SamplingOptions {
    /// The same with at most `peaks` window peaks.
    #[must_use]
    pub const fn with_peaks(self, peaks: usize) -> Self {
        Self { peaks, ..self }
    }

    /// The same with each peak's multiples up to `orders`.
    #[must_use]
    pub const fn with_orders(self, orders: u16) -> Self {
        Self { orders, ..self }
    }

    /// The same with window peaks of at least `min_power`.
    #[must_use]
    pub const fn with_min_power(self, min_power: f64) -> Self {
        Self { min_power, ..self }
    }
}

/// The strongest peaks of `lc`'s spectral window between the end of its
/// central peak and `max_frequency`, in cycles per day, of at least
/// `min_power`, strongest first, at most `count`.
///
/// The window is scanned on a grid of a fifth of `1 / T` (`T` the span),
/// on all cores (the same values on any number), from the first minimum
/// after zero frequency; each local maximum is refined to the zero of the
/// window's exact derivative, to the floats' spacing.
///
/// # Examples
///
/// ```
/// use rustellar_vet::{LightCurve, window_peaks};
///
/// // Three points a night, at the same times each night, for 40 nights.
/// let time: Vec<f64> = (0..40)
///     .flat_map(|d| [0.0, 0.05, 0.11].map(|h| f64::from(d) + h))
///     .collect();
/// let lc = LightCurve::from_days(time, vec![1.0; 120], vec![1e-3; 120])?;
/// let peaks = window_peaks(&lc, 2.5, 2, 0.1);
/// // Once a day, and twice: each a little below, where the night's own
/// // pattern of three times tilts the peak.
/// assert!((peaks[0].frequency - 1.0).abs() < 1e-4 && peaks[0].power > 0.9);
/// assert!((peaks[1].frequency - 2.0).abs() < 1e-4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[must_use]
pub fn window_peaks(
    lc: &LightCurve,
    max_frequency: f64,
    count: usize,
    min_power: f64,
) -> Vec<WindowPeak> {
    let time = centred(lc);
    let span = (time[time.len() - 1].0 - time[0].0) + (time[time.len() - 1].1 - time[0].1);
    if count == 0 || span <= 0.0 || max_frequency.is_nan() || max_frequency <= 0.0 {
        return vec![];
    }
    let step = 1.0 / (OVERSAMPLE * span);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a positive grid size, bounded below"
    )]
    let m = ((max_frequency / step).floor() as usize).min(1 << 30) + 1;
    let grid = scan(&time, step, m);
    // The central peak ends at the first minimum.
    let start = (1..m).find(|&k| grid[k] <= grid[k - 1] && (k + 1 >= m || grid[k] <= grid[k + 1]));
    let Some(start) = start else {
        return vec![];
    };
    // The grid's local maxima, highest first; each refined exactly in
    // turn until `count` are, and no grid value left could, refined, beat
    // the weakest of them (a grid point within half a step of a peak of
    // width `1 / T` is within 3% of it, and the window's sidelobes are
    // many where the light curve is long and dense).
    let mut maxima: Vec<usize> = (start + 1..m.saturating_sub(1))
        .filter(|&k| grid[k] > grid[k - 1] && grid[k] >= grid[k + 1])
        .filter(|&k| grid[k] >= 0.5 * min_power)
        .collect();
    maxima.sort_by(|&a, &b| grid[b].total_cmp(&grid[a]).then(a.cmp(&b)));
    let mut peaks: Vec<WindowPeak> = Vec::with_capacity(count);
    for k in maxima {
        if peaks.len() >= count {
            let weakest = peaks.iter().map(|p| p.power).fold(f64::INFINITY, f64::min);
            if grid[k] < 0.9 * weakest {
                break;
            }
        }
        #[expect(clippy::cast_precision_loss, reason = "a grid index")]
        let centre = k as f64 * step;
        let peak = refine_peak(&time, centre - step, centre + step);
        let duplicate = peaks
            .iter()
            .any(|p| (p.frequency - peak.frequency).abs() < 0.5 * step);
        if peak.power >= min_power && peak.frequency <= max_frequency && !duplicate {
            peaks.push(peak);
        }
    }
    peaks.sort_by(|a, b| b.power.total_cmp(&a.power));
    peaks.truncate(count);
    peaks
}

/// A candidate's alias at a sampling frequency: its period searched in
/// phase and refined, with its fit, evidence and signal to noise.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SamplingAlias {
    /// The alias, refined: its mid-transit time and duration the best at
    /// its period, with the fitted depth.
    pub candidate: Candidate,
    /// Its fit.
    pub fit: Fit,
    /// Its evidence transit by transit.
    pub evidence: Evidence,
    /// Its signal to noise.
    pub snr: SignalToNoise,
    /// Its fit's chi-squared less the refined candidate's: below zero when
    /// the alias fits the light curve better.
    pub delta_chi2: f64,
}

/// One row of a [`SamplingAliases`] table: a window peak, a multiple of
/// it, and the alias there, or why there is none.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SamplingAliasRow {
    /// The window peak's frequency `f_s`, in cycles per day.
    pub sampling: f64,
    /// The multiple `k`: the alias's frequency is `|1 / P + k f_s|`.
    pub order: i32,
    /// The alias's frequency, in cycles per day.
    pub frequency: f64,
    /// The alias, or why it could not be measured.
    pub alias: Result<SamplingAlias, VetError>,
}

/// A candidate's sampling aliases side by side: the light curve's window
/// peaks, and which period the light curve supports.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SamplingAliases {
    /// The window's peaks used.
    pub window: Vec<WindowPeak>,
    /// The candidate refined as each alias is, and its fit.
    pub candidate: Refined,
    /// Each alias, by window peak and then multiple.
    pub rows: Vec<SamplingAliasRow>,
}

impl SamplingAliases {
    /// The row whose alias fits best: the lowest chi-squared.
    #[must_use]
    pub fn best(&self) -> Option<&SamplingAliasRow> {
        self.rows
            .iter()
            .filter_map(|r| r.alias.as_ref().ok().map(|a| (r, a.delta_chi2)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(r, _)| r)
    }
}

/// The candidate at each period its frequency could be confused with by
/// the sampling: `1 / |1 / P + k f_s|` for each of the strongest peaks
/// `f_s` of the light curve's own [`spectral_window`] and each multiple
/// `k`, as `options` says.
///
/// A survey that observes on a regular pattern (a night, a scanning law,
/// an orbit) sees a signal at `1 / P` also at `1 / P + k f_s`, nearly as
/// strongly where the window's peak is high; a search then reports either.
/// Here every such period is checked against the light curve: at each
/// alias period the mid-transit time is searched over the whole phase (a
/// box at the candidate's duration, at every point's phase) and then,
/// with the candidate itself, [`refine`]d, so each has the same freedom.
/// Nothing is tied to an instrument: the window is the times' own, up to
/// the frequency where an alias's period would reach the candidate's
/// duration.
///
/// An alias's period is as exact as its window peak's frequency, which
/// the pattern within each repeat (the hours of a night, say) can tilt
/// away from the repeat's own by a small fraction of `1 / T`; run
/// [`search_period`](crate::search_period) on the row that fits best for
/// its period to the light curve's precision.
///
/// # Errors
///
/// As [`refine`] for the candidate itself; each alias's own errors are in
/// its row.
///
/// # Examples
///
/// ```
/// use rustellar_vet::{Candidate, Epoch, LightCurve, SamplingOptions, Shape, TimeDelta, sampling_aliases};
///
/// // Two hours a night for 60 nights; a 0.4% dip every 2.7 days, 0.06
/// // days long, in alternating noise of 1e-3.
/// let time: Vec<f64> = (0..60)
///     .flat_map(|d| (0..24).map(move |i| f64::from(d) + 0.3 + f64::from(i) / 288.0))
///     .collect();
/// let flux = time
///     .iter()
///     .enumerate()
///     .map(|(i, &t)| {
///         let dip = ((t - 0.35 + 1.35).rem_euclid(2.7) - 1.35).abs() < 0.03;
///         let noise = if i % 2 == 0 { 1e-3 } else { -1e-3 };
///         1.0 + noise - if dip { 4e-3 } else { 0.0 }
///     })
///     .collect();
/// let lc = LightCurve::from_days(time, flux, vec![1e-3; 1440])?;
/// // The search found the alias at 1 / (1 - 1 / 2.7) days.
/// let found = Candidate::new(
///     TimeDelta::from_days(1.0 / (1.0 - 1.0 / 2.7))?,
///     Epoch::from_days(0.35)?,
///     TimeDelta::from_days(0.06)?,
/// )?;
/// let table = sampling_aliases(&lc, &found, Shape::BOX, SamplingOptions::default())?;
/// let best = table.best().unwrap();
/// let period = best.alias.as_ref().unwrap().candidate.period().as_days();
/// assert!((period - 2.7).abs() < 1e-4);
/// println!("{table}");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn sampling_aliases(
    lc: &LightCurve,
    candidate: &Candidate,
    shape: Shape,
    options: SamplingOptions,
) -> Result<SamplingAliases, VetError> {
    let own = refine(lc, candidate, shape)?;
    let f0 = 1.0 / candidate.period().as_days();
    let duration = candidate.duration().as_days();
    // An alias of period no longer than the duration is no transit.
    let window = window_peaks(lc, f0 + 1.0 / duration, options.peaks, options.min_power);
    let mut rows = vec![];
    for peak in &window {
        for k in (-i32::from(options.orders)..=i32::from(options.orders)).filter(|&k| k != 0) {
            let frequency = (f0 + f64::from(k) * peak.frequency).abs();
            rows.push(SamplingAliasRow {
                sampling: peak.frequency,
                order: k,
                frequency,
                alias: alias(lc, candidate, shape, frequency, own.fit.chi2),
            });
        }
    }
    Ok(SamplingAliases {
        window,
        candidate: own,
        rows,
    })
}

/// The candidate at frequency `frequency`: its mid-transit time searched
/// over the whole phase, then refined, and compared with `chi2`.
fn alias(
    lc: &LightCurve,
    candidate: &Candidate,
    shape: Shape,
    frequency: f64,
    chi2: f64,
) -> Result<SamplingAlias, VetError> {
    let period = 1.0 / frequency;
    let period = TimeDelta::from_days(period).map_err(|_| VetError::AliasPeriodNotFinite)?;
    let duration = candidate.duration();
    // Checked here, where the period is new.
    Candidate::new(period, candidate.transit_time(), duration)?;
    let t0 =
        box_phase(lc, period.as_days(), duration.as_days()).ok_or(VetError::NoPointsInTransit)?;
    let t0 = Epoch::from_days(t0).map_err(|_| VetError::AliasPeriodNotFinite)?;
    let refined = refine(lc, &Candidate::new(period, t0, duration)?, shape)?;
    let at = refined.candidate;
    Ok(SamplingAlias {
        evidence: evidence(lc, &at, shape)?,
        snr: signal_to_noise(lc, &at, shape)?,
        delta_chi2: refined.fit.chi2 - chi2,
        fit: refined.fit,
        candidate: at,
    })
}

/// The mid-transit time of the box of `duration` at `period` that lowers
/// the chi-squared most with a dip: the points folded and sorted in phase,
/// a box starting at each point's phase (the optimum over every start, as
/// the fit changes only where an edge crosses a point), its fall in
/// chi-squared from its in-transit sums. `None` without such a box.
pub(crate) fn box_phase(lc: &LightCurve, period: f64, duration: f64) -> Option<f64> {
    let origin = lc.time()[0].as_days();
    let mut folded: Vec<(f64, f64, f64)> = lc
        .time()
        .iter()
        .zip(lc.flux())
        .zip(lc.flux_err())
        .map(|((t, &y), &e)| ((t.as_days() - origin).rem_euclid(period), 1.0 / (e * e), y))
        .collect();
    folded.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = folded.len();
    let (mut w_all, mut y_all) = (Sum::default(), Sum::default());
    for &(_, w, y) in &folded {
        w_all.add(w);
        y_all.add(w * y);
    }
    let (w_all, y_all) = (w_all.get(), y_all.get());
    let mean = y_all / w_all;
    // Running in-transit sums over a window of the doubled list, so a box
    // may wrap past the period.
    let at = |j: usize| {
        let (phase, w, y) = folded[j % n];
        (phase + if j >= n { period } else { 0.0 }, w, y)
    };
    let (mut w_in, mut y_in) = (0.0, 0.0);
    let mut end = 0;
    let mut best: Option<(f64, f64)> = None;
    for start in 0..n {
        let (phase, _, _) = at(start);
        if end < start {
            end = start;
            (w_in, y_in) = (0.0, 0.0);
        }
        while end < start + n && at(end).0 < phase + duration {
            let (_, w, y) = at(end);
            w_in += w;
            y_in += w * y;
            end += 1;
        }
        let w_out = w_all - w_in;
        if w_in > 0.0 && w_out > 0.0 && y_in < mean * w_in {
            let excess = y_in - mean * w_in;
            let fall = excess * excess / (w_in * w_out / w_all);
            if best.is_none_or(|(b, _)| fall > b) {
                best = Some((fall, origin + phase + 0.5 * duration));
            }
        }
        let (_, w, y) = at(start);
        w_in -= w;
        y_in -= w * y;
    }
    best.map(|(_, t)| t)
}

/// A time less the light curve's middle, and exactly what that
/// subtraction rounded away.
pub(crate) type Centred = (f64, f64);

/// The light curve's times less its middle, each with its rounding.
pub(crate) fn centred(lc: &LightCurve) -> Vec<Centred> {
    let time = lc.time();
    let (first, last) = (time[0].as_days(), time[time.len() - 1].as_days());
    let middle = first + 0.5 * (last - first);
    time.iter()
        .map(|t| {
            // Knuth's two-sum: `hi + lo` is the difference exactly.
            let (a, b) = (t.as_days(), -middle);
            let hi = a + b;
            let v = hi - a;
            (hi, (a - (hi - v)) + (b - v))
        })
        .collect()
}

/// `f t` in cycles less the nearest whole number, from the exact product
/// with the time's leading part and the product with its rounding.
fn cycles(f: f64, (t, t_lo): Centred) -> f64 {
    let hi = f * t;
    let lo = f.mul_add(t, -hi);
    (hi - hi.round()) + f.mul_add(t_lo, lo)
}

/// The window at `f`, exactly.
pub(crate) fn window_at(time: &[Centred], f: f64) -> f64 {
    let (mut re, mut im) = (Sum::default(), Sum::default());
    for &t in time {
        let (s, c) = (TAU * cycles(f, t)).sin_cos();
        re.add(c);
        im.add(s);
    }
    #[expect(clippy::cast_precision_loss, reason = "a point count")]
    let n = time.len() as f64;
    let (re, im) = (re.get() / n, im.get() / n);
    re.mul_add(re, im * im)
}

/// The window at `k step` for `k` from 0 to `m - 1`, on all cores: each
/// point's turn stepped by complex multiplication, restarted exactly every
/// [`RESTART`] steps.
pub(crate) fn scan(time: &[Centred], step: f64, m: usize) -> Vec<f64> {
    let threads = thread::available_parallelism()
        .map_or(1, NonZeroUsize::get)
        .min(m.div_ceil(RESTART))
        .max(1);
    // Each thread's share starts on a restart, so every value is the same
    // on any number of threads.
    let chunk = m.div_ceil(threads).next_multiple_of(RESTART);
    let mut out = vec![0.0; m];
    thread::scope(|scope| {
        for (j, part) in out.chunks_mut(chunk).enumerate() {
            scope.spawn(move || scan_part(time, step, j * chunk, part));
        }
    });
    out
}

/// [`scan`]'s grid from `k0` into `out`: the points in blocks of
/// [`BLOCK`] (their turns and steps in cache), each block carried through
/// every frequency and its sums added to each frequency's in the blocks'
/// order; within a block, separate cosine and sine arrays summed in four
/// lanes so the loop vectorises. A fixed order, so the same on any
/// machine and number of threads.
fn scan_part(time: &[Centred], step: f64, k0: usize, out: &mut [f64]) {
    let m = out.len();
    let turn = |f: f64, t: Centred| (TAU * cycles(f, t)).sin_cos();
    let (mut re, mut im) = (vec![0.0; m], vec![0.0; m]);
    for block in time.chunks(BLOCK) {
        let b = block.len();
        let (mut rs, mut rc) = (vec![0.0; b], vec![0.0; b]);
        for ((s, c), &t) in rs.iter_mut().zip(rc.iter_mut()).zip(block) {
            (*s, *c) = turn(step, t);
        }
        let (mut zs, mut zc) = (vec![0.0; b], vec![0.0; b]);
        for j in 0..m {
            if j % RESTART == 0 {
                #[expect(clippy::cast_precision_loss, reason = "a grid index")]
                let f = (k0 + j) as f64 * step;
                for ((s, c), &t) in zs.iter_mut().zip(zc.iter_mut()).zip(block) {
                    (*s, *c) = turn(f, t);
                }
            }
            let (mut sum_c, mut sum_s) = ([0.0; 4], [0.0; 4]);
            let lanes = zs
                .chunks_exact_mut(4)
                .zip(zc.chunks_exact_mut(4))
                .zip(rs.chunks_exact(4).zip(rc.chunks_exact(4)));
            for ((s4, c4), (r_s, r_c)) in lanes {
                for l in 0..4 {
                    let (s, c) = (s4[l], c4[l]);
                    sum_c[l] += c;
                    sum_s[l] += s;
                    c4[l] = c * r_c[l] - s * r_s[l];
                    s4[l] = c * r_s[l] + s * r_c[l];
                }
            }
            for i in b - b % 4..b {
                let (s, c) = (zs[i], zc[i]);
                sum_c[0] += c;
                sum_s[0] += s;
                zc[i] = c * rc[i] - s * rs[i];
                zs[i] = c * rs[i] + s * rc[i];
            }
            re[j] += (sum_c[0] + sum_c[1]) + (sum_c[2] + sum_c[3]);
            im[j] += (sum_s[0] + sum_s[1]) + (sum_s[2] + sum_s[3]);
        }
    }
    #[expect(clippy::cast_precision_loss, reason = "a point count")]
    let scale = 1.0 / time.len() as f64;
    for ((w, r), i) in out.iter_mut().zip(re).zip(im) {
        let (r, i) = (r * scale, i * scale);
        *w = r.mul_add(r, i * i);
    }
}

/// The window and its derivative in frequency at `f`, exactly.
fn window_slope(time: &[Centred], f: f64) -> (f64, f64) {
    let (mut re, mut im, mut dre, mut dim) = (
        Sum::default(),
        Sum::default(),
        Sum::default(),
        Sum::default(),
    );
    for &t in time {
        let (s, c) = (TAU * cycles(f, t)).sin_cos();
        re.add(c);
        im.add(s);
        dre.add(-TAU * t.0 * s);
        dim.add(TAU * t.0 * c);
    }
    #[expect(clippy::cast_precision_loss, reason = "a point count")]
    let n = time.len() as f64;
    let (re, im, dre, dim) = (re.get() / n, im.get() / n, dre.get() / n, dim.get() / n);
    (re.mul_add(re, im * im), 2.0 * re.mul_add(dre, im * dim))
}

/// The window's maximum between `a` and `b` (a grid peak's neighbours):
/// the zero of its derivative by bisection, to the floats' spacing, where
/// the derivative rises at `a` and falls at `b`; else golden sections on
/// its values.
fn refine_peak(time: &[Centred], a: f64, b: f64) -> WindowPeak {
    let (mut a, mut b) = (a.max(0.0), b);
    if window_slope(time, a).1 > 0.0 && window_slope(time, b).1 < 0.0 {
        while b - a > 2.0 * f64::EPSILON * b {
            let mid = 0.5 * (a + b);
            if mid <= a || mid >= b {
                break;
            }
            if window_slope(time, mid).1 > 0.0 {
                a = mid;
            } else {
                b = mid;
            }
        }
    } else {
        let r = 0.5 * (5f64.sqrt() - 1.0);
        let (mut c, mut d) = (b - r * (b - a), a + r * (b - a));
        let (mut wc, mut wd) = (window_at(time, c), window_at(time, d));
        for _ in 0..GOLDEN {
            if wc >= wd {
                (b, d, wd) = (d, c, wc);
                c = b - r * (b - a);
                wc = window_at(time, c);
            } else {
                (a, c, wc) = (c, d, wd);
                d = a + r * (b - a);
                wd = window_at(time, d);
            }
        }
    }
    let frequency = 0.5 * (a + b);
    WindowPeak {
        frequency,
        power: window_at(time, frequency),
    }
}

impl fmt::Display for SamplingAliases {
    /// The window's peaks, then the table: each alias's window peak and
    /// multiple, period, depth (ppm), signal to noise white and red,
    /// transits with data of those predicted, odd-even significance, and
    /// chi-squared against the refined candidate's.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "window peaks (c/d: power):")?;
        for p in &self.window {
            write!(f, "  {:.6}: {:.3}", p.frequency, p.power)?;
        }
        writeln!(f)?;
        writeln!(
            f,
            "candidate {:.6} d, depth {:.0} ± {:.0} ppm",
            self.candidate.candidate.period().as_days(),
            self.candidate.fit.depth * 1e6,
            self.candidate.fit.depth_err * 1e6
        )?;
        writeln!(
            f,
            "{:>10}  {:>3}  {:>11}  {:>15}  {:>6}  {:>6}  {:>8}  {:>8}  {:>10}",
            "f_s (c/d)",
            "k",
            "period (d)",
            "depth (ppm)",
            "SNR",
            "red",
            "transits",
            "odd-even",
            "delta chi2"
        )?;
        for row in &self.rows {
            let a = match &row.alias {
                Ok(a) => a,
                Err(e) => {
                    writeln!(f, "{:>10.6}  {:>+3}  {e}", row.sampling, row.order)?;
                    continue;
                }
            };
            let fit = a.fit;
            let depth = format!("{:.0} ± {:.0}", fit.depth * 1e6, fit.depth_err * 1e6);
            let transits = format!("{}/{}", a.evidence.with_data(), a.evidence.transits.len());
            let odd_even = a
                .evidence
                .odd_even
                .map_or_else(|| "-".to_owned(), |o| format!("{:+.1}", o.sigma()));
            writeln!(
                f,
                "{:>10.6}  {:>+3}  {:>11.6}  {:>15}  {:>6.1}  {:>6.1}  {:>8}  {:>8}  {:>10.1}",
                row.sampling,
                row.order,
                a.candidate.period().as_days(),
                depth,
                a.snr.white,
                a.snr.red,
                transits,
                odd_even,
                a.delta_chi2
            )?;
        }
        Ok(())
    }
}

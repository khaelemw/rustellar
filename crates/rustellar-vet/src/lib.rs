//! Vetting transit candidates: the evidence that a search's period is the
//! real one, shown rather than decided.
//!
//! A transit search reports one best period, and sometimes the true period
//! is a simple ratio of it: half (every other predicted transit is empty),
//! double (every other real transit was skipped), or a third, three times,
//! two thirds or three halves. Its chi-squared alone often cannot tell
//! these apart; the evidence transit by transit can. This crate gives, for
//! a candidate and each of its aliases, the fit and that evidence: odd
//! and even depths, how many predicted transits have data, each transit's
//! depth, and the signal to noise.
//!
//! In this crate:
//!
//! - [`Candidate`]: a period, mid-transit time, duration and optional
//!   depth, checked; from `rustellar-bls`'s best box with the `bls`
//!   feature and `rustellar-tls`'s candidate with the `tls` feature.
//! - [`fit_depth`]: the depth at a fixed period, mid-transit time and
//!   duration, for a [`Shape`] (limb-darkened by default, or a box), with
//!   its standard error ([`Fit`]).
//! - [`refine`]: the mid-transit time and duration refined at the
//!   candidate's period, exactly for a box ([`Refined`]);
//!   [`refine_with_threads`] shares a limb-darkened shape's trials among
//!   threads.
//! - [`evidence`]: each predicted transit's points, coverage and depth,
//!   and the odd and even transits' depths compared ([`Evidence`]).
//! - [`signal_to_noise`]: the signal to noise, white and with red noise,
//!   transit by transit, and whether the transits share one depth
//!   ([`SignalToNoise`]).
//! - [`aliases`]: the candidate at a third, half, two thirds, one, three
//!   halves, two and three times its period (or [`aliases_at`] any
//!   [`Ratio`]s), each with its fit, evidence and signal to noise, its
//!   chi-squared against the candidate's, and the depth at the transits
//!   only one of the two periods predicts ([`Aliases`], printed as a
//!   table).
//! - [`secondary`]: a search for a second eclipse away from the transit,
//!   at half the period and at every phase ([`Secondary`]).
//! - [`multiples`]: the transits split `n` ways (every `n` up to a limit),
//!   each group's depth, and the multiple of the period they point to
//!   ([`Multiple`]).
//! - [`ellipsoidal`]: sinusoids once and twice an orbit out of the
//!   eclipses, the signs of a close binary ([`Ellipsoidal`]).
//! - [`sampling_aliases`]: the candidate at each period the sampling could
//!   confuse it with, `1 / |1 / P + k f_s|` for the strongest peaks `f_s`
//!   of the light curve's own [`spectral_window`] ([`window_peaks`]), each
//!   searched in phase and refined, with its fit, evidence and chi-squared
//!   against the candidate's ([`SamplingAliases`], printed as a table).
//! - [`search_period`]: the period searched in a narrow window around a
//!   candidate or one of its aliases ([`PeriodSearch`]).
//! - [`flag_periods`] and [`flag_times`]: the candidate's period matched to
//!   periods the user suspects ([`SuspectPeriod`], at multiples and
//!   fractions of them), and its transits that fall in time windows the
//!   user gives ([`TimeWindow`]). Nothing is built in for any instrument.
//!
//! # Examples
//!
//! ```
//! use rustellar_vet::{Candidate, Epoch, TimeDelta};
//!
//! let candidate = Candidate::new(
//!     TimeDelta::from_days(3.0)?,
//!     Epoch::from_days(1000.0)?,
//!     TimeDelta::from_hours(2.4)?,
//! )?;
//! assert_eq!(candidate.depth(), None);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![cfg_attr(docsrs, feature(doc_cfg))]

mod alias;
mod candidate;
mod ellipsoidal;
mod error;
mod evidence;
mod fit;
mod flags;
mod grouped;
mod multiples;
mod noise;
mod period;
mod refine;
mod sampling;
mod secondary;
mod shape;
mod sum;

#[cfg(test)]
mod tests;

pub use alias::{Alias, AliasRow, Aliases, Depth, Ratio, Split, aliases, aliases_at};
pub use candidate::Candidate;
pub use ellipsoidal::{Ellipsoidal, Harmonic, ellipsoidal};
pub use error::VetError;
pub use evidence::{Evidence, OddEven, Transit, evidence};
pub use fit::{Fit, fit_depth};
pub use flags::{PeriodFlag, SuspectPeriod, TimeFlag, TimeWindow, flag_periods, flag_times};
pub use multiples::{Multiple, multiples};
pub use noise::{Noise, SignalToNoise, TransitSnr, signal_to_noise};
pub use period::{PeriodSearch, search_period};
pub use refine::{Refined, refine, refine_with_threads};
pub use sampling::{
    SamplingAlias, SamplingAliasRow, SamplingAliases, SamplingOptions, WindowPeak,
    sampling_aliases, spectral_window, window_peaks,
};
pub use secondary::{Dip, Secondary, secondary};
pub use shape::Shape;

// Core's types, which this crate's API takes and returns: with them the
// crate works on its own, without listing rustellar-core, and always with
// the core it was built on. The same types, not copies.
#[doc(no_inline)]
pub use rustellar_core::{
    Epoch, FoldedLightCurve, LightCurve, LightCurveError, TimeDelta, TimeError,
};

// The model's types a limb-darkened [`Shape`] is built from, re-exported
// for the same reason.
#[doc(no_inline)]
pub use rustellar_model::{
    ImpactParameter, LimbDarkening, LimbDarkeningError, ParamError, RadiusRatio,
};

// The README's example, compiled and run as a doctest.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

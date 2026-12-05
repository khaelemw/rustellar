//! The Lomb-Scargle periodogram: how well a sinusoid of each trial
//! frequency fits an unevenly sampled series.
//!
//! For each frequency a sinusoid (and, by default, a floating mean) is
//! fitted to the data by weighted least squares, and the power is how much
//! it lowers chi-squared (Lomb 1976; Scargle 1982; Zechmeister & Kurster
//! 2009). It finds rotation periods, pulsations and any other periodic
//! signal in data of any cadence.
//!
//! Frequencies are in cycles per day of the light curve's own time scale.
//! Nothing is tied to an instrument.
//!
//! In this crate:
//!
//! - [`Frequencies`]: the trial frequencies, an even grid or any list,
//!   checked once; [`AutoFrequency`], astropy's automatic grid.
//! - [`LombScargle`]: the light curve set up with a [`Mean`] (floating by
//!   default), and its power at any frequencies in any [`Normalization`],
//!   exactly ([`Periodogram`]); and on an even grid by non-uniform FFTs,
//!   every power within a tolerance ([`LombScargle::power_fast`]).
//! - [`LombScargle::peaks`]: the highest peaks refined off the grid to the
//!   power's maximum ([`Peak`]); [`LombScargle::model`]: the sinusoid
//!   fitted at a frequency, with standard errors ([`Sinusoid`]).
//! - [`LombScargle::false_alarm_probability`] and its inverse
//!   [`LombScargle::false_alarm_level`]: how likely noise alone gives a
//!   peak so high ([`FalseAlarm`]: Baluev 2008, Davies, naive, single).
//! - [`Multiband`]: several bands at once (VanderPlas & Ivezic 2015), one
//!   sinusoid for all or each its own ([`BandModel`]), each band with its
//!   own offset; its power, peaks and each band's sinusoid, exactly, and
//!   its power on an even grid within a tolerance
//!   ([`Multiband::power_fast`]), and its false-alarm probabilities
//!   ([`Multiband::false_alarm_probability`]).
//!
//! # Examples
//!
//! ```
//! use rustellar_ls::{AutoFrequency, LightCurve};
//!
//! let time: Vec<f64> = (0..200).map(|i| 0.05 * f64::from(i)).collect();
//! let lc = LightCurve::from_days(time, vec![1.0; 200], vec![1e-3; 200])?;
//! let grid = AutoFrequency::default().frequencies(&lc)?;
//! assert!(grid.max() > 9.0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod conditioned;
mod error;
mod fap;
mod fast;
mod fft;
mod frequencies;
mod model;
mod multiband;
mod nufft;
mod parallel;
mod peaks;
mod periodogram;
mod sums;

#[cfg(test)]
mod tests;

pub use error::LsError;
pub use fap::FalseAlarm;
pub use frequencies::{AutoFrequency, Frequencies};
pub use model::Sinusoid;
pub use multiband::{BandModel, Multiband};
pub use peaks::Peak;
pub use periodogram::{LombScargle, Mean, Normalization, Periodogram};

// Core's types, which this crate's API takes and returns: with them the
// crate works on its own, without listing rustellar-core, and always with
// the core it was built on. The same types, not copies.
#[doc(no_inline)]
pub use rustellar_core::{Epoch, LightCurve, LightCurveError, TimeDelta, TimeError};

// The README's example, compiled and run as a doctest.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

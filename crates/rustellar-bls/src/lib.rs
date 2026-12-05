//! Box least squares (BLS): a search for a repeating, box-shaped dip in a
//! light curve (Kovacs, Zucker & Mazeh 2002).
//!
//! At each trial period the light curve is folded, and a box (a flat dip of
//! some depth, duration and mid-transit time) is fitted at every position.
//! The best box's improvement in chi-squared over a flat line is the power at
//! that period; the period with the most power is the best candidate.
//!
//! The crate provides:
//!
//! - the checked inputs, [`Durations`] and [`Periods`];
//! - two period grids: astropy's automatic one, [`AutoPeriod`], and Ofir's
//!   (2014) optimal one, [`OfirPeriod`];
//! - one box, [`TransitBox`], and its exact fit to a light curve,
//!   [`BoxFit`];
//! - the exact search at one period and duration,
//!   [`TransitBox::best`], over every mid-transit time ([`BestBox`]);
//! - the search over many periods, [`Bls::search`]: binned at every period,
//!   on all cores, with the highest peaks searched again exactly over every
//!   mid-transit time, a continuous range of durations and periods between
//!   the grid's ([`BlsResult`], [`Peak`]), set up by [`SearchOptions`] and
//!   maximising an [`Objective`];
//! - with the `cuda` feature, the same search with its binned step and its
//!   refinement on an NVIDIA GPU where there is one ([`Device`]): the same
//!   peaks, refined boxes and best box, to the bit.
//!
//! Its accuracy against astropy, transitleastsquares and exact arithmetic,
//! and its speed, are in the README.

mod autoperiod;
mod binned;
mod box_fit;
#[cfg(feature = "cuda")]
mod cuda;
mod error;
mod exact;
mod fap;
mod grid;
mod parallel;
mod refine;
mod search;
mod sums;
#[cfg(any(feature = "cuda", test))]
mod top;
mod totals;
mod whitened;

#[cfg(test)]
mod tests;

pub use autoperiod::AutoPeriod;
pub use box_fit::{BoxFit, TransitBox};
pub use error::BlsError;
pub use exact::BestBox;
pub use fap::{FalseAlarm, FalseAlarmOptions, Gev};
pub use grid::Durations;
pub use search::{Bls, BlsResult, LongestScale, Method, Objective, Peak, SearchOptions};

// Core's types, which this crate's API takes and returns: with them the
// crate works on its own, without listing rustellar-core, and always with
// the core it was built on. The same types, not copies.
#[doc(no_inline)]
pub use rustellar_core::{
    Device, Epoch, FoldedLightCurve, GridError, LightCurve, LightCurveError, OfirPeriod, Periods,
    TimeDelta, TimeError,
};

// The README's example, compiled and run as a doctest.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

//! Ensemble Markov chain Monte Carlo: samples from a posterior given its
//! log-probability, with the diagnostics that say when the chains can be
//! trusted.
//!
//! The sampler is an ensemble of walkers moved together, as Goodman &
//! Weare's (2010) affine-invariant sampler and emcee (Foreman-Mackey et
//! al. 2013). Any log-probability over a vector of reals can be sampled,
//! and the [`transit`] module builds one for a transit fit. Nothing is tied
//! to an instrument.
//!
//! In this crate:
//!
//! - [`LogProbability`]: what is sampled, for any closure
//!   `Fn(&[f64]) -> f64`.
//! - [`Ensemble`]: the walkers' starting points, checked once, a seed and
//!   a number of threads.
//! - [`Ensemble::run`]: the walkers moved in two halves split at random
//!   each step, reproducible from the seed on any number of threads,
//!   giving a [`Chain`] with its acceptance fractions, means and
//!   covariance.
//! - [`Move`]: the stretch and walk moves, differential evolution, the
//!   snooker move and the ensemble slice sampler (along differences of
//!   walkers or Gaussian directions, [`Direction`]), or any mixture.
//! - [`transit`]: the posterior of a transit fit's parameters, with
//!   priors, Kipping's `q1` and `q2`, `sqrt(e) cos w` and `sqrt(e) sin w`,
//!   a stellar density prior and walkers started from the fit.
//! - [`diagnostics`]: the integrated autocorrelation time (as emcee), and
//!   the rank-normalised split-R-hat and bulk and tail effective sample
//!   sizes (as ArviZ), for any chains or per parameter of a [`Chain`].
//!
//! # Examples
//!
//! ```
//! use rustellar_mcmc::{Ensemble, LogProbability};
//!
//! // A standard normal in two dimensions.
//! let target = |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>();
//! assert_eq!(target.log_probability(&[0.0, 0.0]), 0.0);
//!
//! // Four walkers spread about the origin.
//! let start = vec![
//!     vec![0.1, 0.0],
//!     vec![0.0, 0.1],
//!     vec![-0.1, 0.0],
//!     vec![0.0, -0.1],
//! ];
//! let ensemble = Ensemble::new(start)?.with_seed(42);
//! assert_eq!(ensemble.dimensions(), 2);
//! assert_eq!(ensemble.walkers(), 4);
//! ensemble.check(&target)?;
//! # Ok::<(), rustellar_mcmc::McmcError>(())
//! ```

mod chain;
pub mod diagnostics;
mod ensemble;
mod error;
mod fft;
mod joint;
mod moves;
mod normal;
mod pool;
mod probability;
mod rng;
mod run;
mod slice;
pub mod transit;

#[cfg(test)]
mod tests;

pub use chain::Chain;
pub use ensemble::Ensemble;
pub use error::McmcError;
pub use moves::{Direction, Move};
pub use probability::LogProbability;

// The README's example, compiled and run as a doctest.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

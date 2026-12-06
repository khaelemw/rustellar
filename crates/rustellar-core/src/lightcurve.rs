use crate::{Epoch, LightCurveError, TimeDelta};

/// A validated light curve: matching arrays of time, flux, and flux error.
///
/// Every `LightCurve` has at least one point, all values finite, every flux
/// error greater than zero, and time strictly increasing. These are checked once
/// in [`new`](Self::new); the fields are private, so they stay true afterwards.
///
/// Times are [`Epoch`]s, so their time system is fixed. Flux and flux error can
/// be in any unit, as long as both use the same one.
///
/// # Examples
///
/// ```
/// use rustellar_core::LightCurve;
///
/// let lc = LightCurve::from_days(vec![1.0, 2.0], vec![1.0, 0.99], vec![0.01, 0.01])?;
/// assert_eq!(lc.flux(), &[1.0, 0.99]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct LightCurve {
    time: Vec<Epoch>,
    flux: Vec<f64>,
    flux_err: Vec<f64>,
}

impl LightCurve {
    /// Builds a light curve, checking the inputs.
    ///
    /// Time must be strictly increasing: a repeated time is rejected, since in
    /// practice it usually means rows were duplicated upstream.
    /// Flux may be zero or negative (for example after detrending), but each
    /// flux error must be greater than zero.
    ///
    /// # Errors
    ///
    /// The checks run in this order, and the first one that fails is returned:
    ///
    /// 1. [`LengthMismatch`](LightCurveError::LengthMismatch) if the three
    ///    arrays differ in length.
    /// 2. [`Empty`](LightCurveError::Empty) if they have no points.
    /// 3. [`NonFinite`](LightCurveError::NonFinite) if any flux or flux error
    ///    is NaN or infinite.
    /// 4. [`NonPositiveError`](LightCurveError::NonPositiveError) if any flux
    ///    error is zero or negative.
    /// 5. [`NotSorted`](LightCurveError::NotSorted) if a time is not greater
    ///    than the one before it.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustellar_core::{Epoch, LightCurve, LightCurveError};
    ///
    /// let time = vec![Epoch::from_days(1.0)?, Epoch::from_days(2.0)?];
    /// let lc = LightCurve::new(time, vec![1.0, 0.99], vec![0.01, 0.01])?;
    /// assert_eq!(lc.len(), 2);
    ///
    /// let unsorted = vec![Epoch::from_days(2.0)?, Epoch::from_days(1.0)?];
    /// let result = LightCurve::new(unsorted, vec![1.0, 1.0], vec![0.1, 0.1]);
    /// assert_eq!(result, Err(LightCurveError::NotSorted));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        time: Vec<Epoch>,
        flux: Vec<f64>,
        flux_err: Vec<f64>,
    ) -> Result<Self, LightCurveError> {
        if time.len() != flux.len() || flux.len() != flux_err.len() {
            return Err(LightCurveError::LengthMismatch);
        }

        if time.is_empty() {
            return Err(LightCurveError::Empty);
        }

        let flux_finite = flux.iter().all(|f| f.is_finite());
        let flux_err_finite = flux_err.iter().all(|fe| fe.is_finite());

        if !flux_finite || !flux_err_finite {
            return Err(LightCurveError::NonFinite);
        }

        let flux_err_positive = flux_err.iter().all(|&fe| fe > 0.0);

        if !flux_err_positive {
            return Err(LightCurveError::NonPositiveError);
        }

        let time_increasing = time.windows(2).all(|w| w[0] < w[1]);

        if !time_increasing {
            return Err(LightCurveError::NotSorted);
        }

        Ok(Self {
            time,
            flux,
            flux_err,
        })
    }

    /// Builds a light curve from times given as plain numbers of days, on
    /// the data's own time scale (see [`Epoch`]).
    ///
    /// The same as [`new`](Self::new), but takes the times as read from a
    /// file.
    ///
    /// # Errors
    ///
    /// [`NonFinite`](LightCurveError::NonFinite) if any time is NaN or
    /// infinite. This is checked first, before the checks listed on
    /// [`new`](Self::new).
    ///
    /// # Examples
    ///
    /// ```
    /// use rustellar_core::LightCurve;
    ///
    /// let lc = LightCurve::from_days(vec![1.0, 2.0], vec![1.0, 0.99], vec![0.01, 0.01])?;
    /// assert_eq!(lc.time()[1].as_days(), 2.0);
    /// # Ok::<(), rustellar_core::LightCurveError>(())
    /// ```
    pub fn from_days(
        time: Vec<f64>,
        flux: Vec<f64>,
        flux_err: Vec<f64>,
    ) -> Result<Self, LightCurveError> {
        let time = time
            .into_iter()
            .map(Epoch::from_days)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| LightCurveError::NonFinite)?;

        Self::new(time, flux, flux_err)
    }

    /// Number of points. Never zero, because [`new`](Self::new) rejects empty
    /// input.
    ///
    /// # Examples
    ///
    /// ```
    /// # use rustellar_core::LightCurve;
    /// let lc = LightCurve::from_days(vec![1.0, 2.0, 3.0], vec![1.0, 0.99, 1.0], vec![0.01; 3])?;
    /// assert_eq!(lc.len(), 3);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[expect(
        clippy::len_without_is_empty,
        reason = "new() rejects empty input, so a LightCurve is never empty"
    )]
    #[must_use]
    pub fn len(&self) -> usize {
        self.time.len()
    }

    /// Observation times, strictly increasing.
    ///
    /// # Examples
    ///
    /// ```
    /// # use rustellar_core::LightCurve;
    /// let lc = LightCurve::from_days(vec![1.0, 2.0, 3.0], vec![1.0, 0.99, 1.0], vec![0.01; 3])?;
    /// let days: Vec<f64> = lc.time().iter().map(|t| t.as_days()).collect();
    /// assert_eq!(days, [1.0, 2.0, 3.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn time(&self) -> &[Epoch] {
        &self.time
    }

    /// Flux values, one per time.
    ///
    /// # Examples
    ///
    /// ```
    /// # use rustellar_core::LightCurve;
    /// let lc = LightCurve::from_days(vec![1.0, 2.0, 3.0], vec![1.0, 0.99, 1.0], vec![0.01; 3])?;
    /// assert_eq!(lc.flux(), &[1.0, 0.99, 1.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn flux(&self) -> &[f64] {
        &self.flux
    }

    /// Flux errors, one per time, all greater than zero.
    ///
    /// # Examples
    ///
    /// ```
    /// # use rustellar_core::LightCurve;
    /// let lc = LightCurve::from_days(vec![1.0, 2.0, 3.0], vec![1.0, 0.99, 1.0], vec![0.01; 3])?;
    /// assert_eq!(lc.flux_err(), &[0.01, 0.01, 0.01]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn flux_err(&self) -> &[f64] {
        &self.flux_err
    }

    /// The light curve with its times converted from TCB to TDB, each by
    /// [`Epoch::tcb_to_tdb`] with the times' zero at Julian date `offset`
    /// (0 for Julian dates, 2400000.5 for modified ones); flux and errors
    /// unchanged.
    ///
    /// # Errors
    ///
    /// [`LightCurveError::NonFinite`] if `offset` is NaN or infinite, and
    /// [`LightCurveError::NotSorted`] if two times closer than about
    /// `1e-8` of their size become one.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustellar_core::LightCurve;
    ///
    /// let tcb = LightCurve::from_days(vec![60_000.0, 60_000.5], vec![1.0, 0.99], vec![1e-3; 2])?;
    /// let tdb = tcb.tcb_to_tdb(2_400_000.5)?;
    /// assert!((tcb.time()[0].as_days() - tdb.time()[0].as_days()) * 86_400.0 > 20.0);
    /// assert_eq!(tdb.flux(), tcb.flux());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn tcb_to_tdb(&self, offset: f64) -> Result<Self, LightCurveError> {
        self.convert(|t| t.tcb_to_tdb(offset))
    }

    /// The light curve with its times converted from TDB to TCB, the
    /// inverse of [`tcb_to_tdb`](Self::tcb_to_tdb).
    ///
    /// # Errors
    ///
    /// As [`tcb_to_tdb`](Self::tcb_to_tdb).
    pub fn tdb_to_tcb(&self, offset: f64) -> Result<Self, LightCurveError> {
        self.convert(|t| t.tdb_to_tcb(offset))
    }

    fn convert(
        &self,
        f: impl Fn(Epoch) -> Result<Epoch, crate::TimeError>,
    ) -> Result<Self, LightCurveError> {
        let time = self
            .time
            .iter()
            .map(|&t| f(t).map_err(|_| LightCurveError::NonFinite))
            .collect::<Result<Vec<_>, _>>()?;
        Self::new(time, self.flux.clone(), self.flux_err.clone())
    }

    /// Folds the light curve on `period`, with phase 0 at time `t0`.
    ///
    /// Each phase is `((t - t0) / period + 0.5).rem_euclid(1.0) - 0.5`, which
    /// lies in `[-0.5, 0.5)`: a point half a period from `t0` gets `-0.5`,
    /// never `+0.5`. The result is sorted by phase, with each flux and flux
    /// error moved along with its phase. Points with equal phase (from
    /// different orbits) keep their time order.
    ///
    /// # Errors
    ///
    /// [`InvalidPeriod`](LightCurveError::InvalidPeriod) if `period` is zero or
    /// negative.
    ///
    /// # Examples
    ///
    /// ```
    /// use rustellar_core::{TimeDelta, Epoch, LightCurve};
    ///
    /// let lc = LightCurve::from_days(
    ///     vec![0.0, 0.5, 1.0, 1.5],
    ///     vec![10.0, 11.0, 12.0, 13.0],
    ///     vec![0.1, 0.1, 0.1, 0.1],
    /// )?;
    /// let folded = lc.fold(TimeDelta::from_days(2.0)?, Epoch::from_days(0.0)?)?;
    /// assert_eq!(folded.phase(), &[-0.5, -0.25, 0.0, 0.25]);
    /// assert_eq!(folded.flux(), &[12.0, 13.0, 10.0, 11.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn fold(&self, period: TimeDelta, t0: Epoch) -> Result<FoldedLightCurve, LightCurveError> {
        if period.as_days() <= 0.0 {
            return Err(LightCurveError::InvalidPeriod);
        }

        let phase: Vec<f64> = self
            .time
            .iter()
            .map(|&t| ((t - t0) / period + 0.5).rem_euclid(1.0) - 0.5)
            .collect();

        // Sort row indices by phase, then rebuild all three arrays from them in
        // ascending phase order.
        let mut order: Vec<usize> = (0..phase.len()).collect();
        // `sort_by` leaves points with equal phase in their original time order.
        order.sort_by(|&a, &b| phase[a].total_cmp(&phase[b]));

        Ok(FoldedLightCurve {
            phase: order.iter().map(|&i| phase[i]).collect(),
            flux: order.iter().map(|&i| self.flux[i]).collect(),
            flux_err: order.iter().map(|&i| self.flux_err[i]).collect(),
        })
    }
}

/// A light curve folded on a period, from [`LightCurve::fold`].
///
/// Rows are sorted by phase. Row `i` of [`phase`](Self::phase),
/// [`flux`](Self::flux), and [`flux_err`](Self::flux_err) is the same
/// measurement.
///
/// # Examples
///
/// ```
/// use rustellar_core::{Epoch, LightCurve, TimeDelta};
///
/// let lc = LightCurve::from_days(vec![0.0, 0.5, 1.0], vec![1.0, 0.99, 1.0], vec![0.01; 3])?;
/// let folded = lc.fold(TimeDelta::from_days(1.0)?, Epoch::from_days(0.5)?)?;
/// assert_eq!(folded.phase(), &[-0.5, -0.5, 0.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct FoldedLightCurve {
    phase: Vec<f64>,
    flux: Vec<f64>,
    flux_err: Vec<f64>,
}

impl FoldedLightCurve {
    /// Phases in `[-0.5, 0.5)`, in increasing order, with 0 at the fold's `t0`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use rustellar_core::{Epoch, LightCurve, TimeDelta};
    /// # let lc = LightCurve::from_days(vec![0.0, 0.5, 1.0], vec![1.0, 0.99, 1.0], vec![0.01; 3])?;
    /// let folded = lc.fold(TimeDelta::from_days(1.0)?, Epoch::from_days(0.5)?)?;
    /// // Times 0.0 and 1.0 are half a period from t0; 0.5 is at t0.
    /// assert_eq!(folded.phase(), &[-0.5, -0.5, 0.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn phase(&self) -> &[f64] {
        &self.phase
    }

    /// Flux values from the original light curve, in phase order.
    ///
    /// # Examples
    ///
    /// ```
    /// # use rustellar_core::{Epoch, LightCurve, TimeDelta};
    /// # let lc = LightCurve::from_days(vec![0.0, 0.5, 1.0], vec![1.0, 0.99, 1.0], vec![0.01; 3])?;
    /// let folded = lc.fold(TimeDelta::from_days(1.0)?, Epoch::from_days(0.5)?)?;
    /// assert_eq!(folded.flux(), &[1.0, 1.0, 0.99]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn flux(&self) -> &[f64] {
        &self.flux
    }

    /// Flux errors from the original light curve, in phase order.
    ///
    /// # Examples
    ///
    /// ```
    /// # use rustellar_core::{Epoch, LightCurve, TimeDelta};
    /// # let lc = LightCurve::from_days(vec![0.0, 0.5, 1.0], vec![1.0, 0.99, 1.0], vec![0.01; 3])?;
    /// let folded = lc.fold(TimeDelta::from_days(1.0)?, Epoch::from_days(0.5)?)?;
    /// assert_eq!(folded.flux_err(), &[0.01, 0.01, 0.01]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn flux_err(&self) -> &[f64] {
        &self.flux_err
    }
}

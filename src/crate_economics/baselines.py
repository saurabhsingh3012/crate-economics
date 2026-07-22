"""Baseline forecasters.

These are not filler. On a price series that is close to a random walk -- which
vinyl prices are -- the naive method is the *Bayes-optimal* point forecast, and
a substantial fraction of published forecasting work fails to beat it. Shipping
a project that reports only fancy-model errors, with no baseline column, is the
single most common way to overstate a forecasting result.

So the rule in this repo is: every result table shows the baselines, and a
model that cannot beat `Naive` is reported as not beating `Naive`.

`Naive` also anchors the MASE scale. Because MASE divides by the in-sample
seasonal-naive MAE, `SeasonalNaive` with a matching ``season_length`` scores
approximately 1.0 by construction, which is a useful check that the harness is
wired up correctly.
"""

from __future__ import annotations

import numpy as np

from .base import FloatArray, Forecaster

__all__ = ["Naive", "SeasonalNaive", "MovingAverage", "Drift"]


class Naive(Forecaster):
    """Last observed value, carried forward flat.

    Optimal under a driftless random walk. The bar every other model has to
    clear.
    """

    name = "Naive"

    def _fit(self, y: FloatArray) -> None:
        self._last = float(y[-1])

    def _predict(self, h: int) -> FloatArray:
        return np.full(h, self._last, dtype=np.float64)


class SeasonalNaive(Forecaster):
    """Value from ``season_length`` periods ago, repeated forward.

    For weekly vinyl data ``season_length=52`` means "this week last year",
    which is a surprisingly strong forecast for a market with a hard annual
    calendar (Record Store Day, Q4 gifting).

    Requires at least one full season of history. If the series is shorter the
    constructor argument is honoured but ``fit`` raises, rather than silently
    degrading to `Naive` -- a silent degradation would make the model's column
    in the results table a lie about what was actually run.
    """

    def __init__(self, season_length: int = 52) -> None:
        super().__init__()
        if season_length < 1:
            raise ValueError("season_length must be >= 1")
        self.season_length = season_length
        self.name = f"SeasonalNaive(m={season_length})"

    def _fit(self, y: FloatArray) -> None:
        m = self.season_length
        if y.size < m:
            raise ValueError(f"{self.name}: need >= {m} observations, got {y.size}")
        self._season = y[-m:].copy()

    def _predict(self, h: int) -> FloatArray:
        m = self.season_length
        reps = int(np.ceil(h / m))
        return np.tile(self._season, reps)[:h]


class MovingAverage(Forecaster):
    """Flat forecast at the mean of the last ``window`` observations.

    Trades responsiveness for noise suppression. On thinly-traded records --
    where the weekly index is noisy because two people happened to bid on a
    Tuesday -- averaging genuinely helps. On liquid records it mostly adds lag.
    Included partly to show that effect in the by-liquidity breakdown.
    """

    def __init__(self, window: int = 8) -> None:
        super().__init__()
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self.name = f"MovingAverage(w={window})"

    def _fit(self, y: FloatArray) -> None:
        w = min(self.window, y.size)
        self._level = float(np.mean(y[-w:]))

    def _predict(self, h: int) -> FloatArray:
        return np.full(h, self._level, dtype=np.float64)


class Drift(Forecaster):
    """Random walk with drift: extrapolates the average per-period change.

    Equivalent to drawing a straight line through the first and last points of
    the training window and extending it.

    Worth including because the vinyl market has a genuine secular uptrend, so
    a method that extrapolates it should beat flat `Naive` -- and because it
    fails informatively. Drift is fitted on the whole training window, so
    immediately after a repress crash it extrapolates the crash forward and
    produces the worst forecasts in the table. That contrast motivates the
    damped-trend option in Holt-Winters.
    """

    name = "Drift"

    def _fit(self, y: FloatArray) -> None:
        self._last = float(y[-1])
        if y.size < 2:
            self._slope = 0.0
        else:
            self._slope = float((y[-1] - y[0]) / (y.size - 1))

    def _predict(self, h: int) -> FloatArray:
        steps = np.arange(1, h + 1, dtype=np.float64)
        return self._last + self._slope * steps

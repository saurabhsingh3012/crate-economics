"""Forecast accuracy metrics, with MASE as the headline.

Why this module exists as its own thing
---------------------------------------
Choosing the error metric is a modelling decision, not a reporting detail. On a
panel of vinyl releases the price *levels* span roughly two orders of magnitude
-- a common 1980s repress trades around $8, a first-pressing rarity around
$900. Any scale-dependent metric (MAE, RMSE) is therefore dominated by the
expensive records: averaging RMSE across the panel effectively reports "how well
did we forecast the handful of expensive records", not "how good is this model".

The metrics below are all implemented because each answers a different
question, and the evaluation harness reports all four. But the *ranking* of
models is done on MASE. See `mase` for the argument.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "mae",
    "rmse",
    "mape",
    "smape",
    "mase",
    "seasonal_naive_scale",
    "evaluate_all",
]

FloatArray = NDArray[np.float64]


def _as_pair(y_true: object, y_pred: object) -> tuple[FloatArray, FloatArray]:
    """Coerce to matching 1-D float arrays and reject NaNs.

    Silent NaN handling is a common way for a backtest to flatter itself: if a
    model emits NaN on hard origins and the metric drops those rows, the model
    is scored only on the easy cases. We raise instead.
    """
    a = np.asarray(y_true, dtype=np.float64).ravel()
    b = np.asarray(y_pred, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: y_true {a.shape} vs y_pred {b.shape}")
    if a.size == 0:
        raise ValueError("empty input")
    if not np.isfinite(a).all():
        raise ValueError("y_true contains non-finite values")
    if not np.isfinite(b).all():
        raise ValueError("y_pred contains non-finite values (model failed to forecast)")
    return a, b


def mae(y_true: object, y_pred: object) -> float:
    """Mean absolute error. Scale-dependent; in dollars here."""
    a, b = _as_pair(y_true, y_pred)
    return float(np.mean(np.abs(a - b)))


def rmse(y_true: object, y_pred: object) -> float:
    """Root mean squared error. Scale-dependent; in dollars here.

    RMSE penalises large misses quadratically, so on this data it is dominated
    by the repress-crash weeks. That makes it a useful *diagnostic* (a model
    with much worse RMSE than MAE is getting shocks badly wrong) but a poor
    headline number.
    """
    a, b = _as_pair(y_true, y_pred)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mape(y_true: object, y_pred: object) -> float:
    """Mean absolute percentage error, in percent.

    Reported because it is what business stakeholders ask for, but it has two
    well-known defects that matter here:

    1. It is undefined/explosive as ``y_true -> 0``. Vinyl prices are bounded
       away from zero so this is survivable, but low-value records still get
       disproportionate weight.
    2. It is asymmetric: over-forecasting is penalised more heavily than
       under-forecasting, which biases model selection toward models that
       systematically under-predict.

    Raises on any zero in ``y_true`` rather than quietly returning ``inf``.
    """
    a, b = _as_pair(y_true, y_pred)
    if np.any(a == 0.0):
        raise ValueError("MAPE is undefined when y_true contains zeros")
    return float(np.mean(np.abs((a - b) / a)) * 100.0)


def smape(y_true: object, y_pred: object) -> float:
    """Symmetric MAPE, in percent, using the 0-200% convention.

    Fixes MAPE's asymmetry but introduces its own: it is not defined when both
    values are zero, and it is still unstable for small denominators.
    """
    a, b = _as_pair(y_true, y_pred)
    denom = (np.abs(a) + np.abs(b)) / 2.0
    if np.any(denom == 0.0):
        raise ValueError("sMAPE is undefined when y_true and y_pred are both zero")
    return float(np.mean(np.abs(a - b) / denom) * 100.0)


def seasonal_naive_scale(y_train: object, season_length: int = 1) -> float:
    """MASE denominator: in-sample MAE of the seasonal naive forecast.

    This is the piece people get wrong, so it is its own function.

    The scale is computed on the **training data only**. Hyndman & Koehler
    (2006) define it that way for a reason: if you scale by an error computed on
    the test set, the denominator leaks information about the evaluation period
    and MASE stops being comparable across models and origins. In a
    walk-forward backtest the training window changes at every origin, so this
    function is called once per origin with that origin's training slice.

    ``season_length=1`` gives the non-seasonal MASE (denominator = in-sample MAE
    of the random walk). For weekly vinyl data we use ``season_length=52`` where
    there is enough history, because the Record Store Day / Q4 gifting cycle is
    a genuine annual effect and a forecaster should have to beat a method that
    already knows about it.

    Raises if the training series is too short to form a single seasonal
    difference, rather than silently falling back and making the resulting
    MASE incomparable to the others.
    """
    y = np.asarray(y_train, dtype=np.float64).ravel()
    if season_length < 1:
        raise ValueError("season_length must be >= 1")
    if y.size <= season_length:
        raise ValueError(
            f"need more than {season_length} training points to compute a "
            f"seasonal-naive scale, got {y.size}"
        )
    diffs = np.abs(y[season_length:] - y[:-season_length])
    scale = float(np.mean(diffs))
    if scale <= 0.0 or not np.isfinite(scale):
        # A perfectly flat training window. Rare, but it would produce a
        # divide-by-zero and an infinite MASE that poisons any average it
        # lands in.
        raise ValueError("seasonal-naive scale is zero (training series is constant)")
    return scale


def mase(
    y_true: object,
    y_pred: object,
    y_train: object,
    season_length: int = 1,
) -> float:
    """Mean absolute scaled error. The primary metric for this project.

    MASE = MAE(forecast) / MAE(in-sample seasonal naive on the training window).

    Why this is the right headline metric here:

    * **Scale-free by construction.** Each series is divided by its own
      difficulty, so a $900 first pressing and an $8 repress contribute
      comparably to the panel average. Averaging MASE across releases is a
      meaningful operation; averaging RMSE across releases is not.
    * **It has an interpretable threshold.** MASE < 1 means the model beats the
      naive method *on the same series over its own history*. MASE > 1 means
      you should have shipped the one-line baseline. No other metric here comes
      with a free null hypothesis attached.
    * **It is defined when prices are small** and it is symmetric, unlike MAPE.
    * **It removes the "18% RMSE" ambiguity.** RMSE is in the units of the
      series, so "18% RMSE" is only meaningful once you say what it was
      normalised by -- series mean? series range? in-sample naive error? Those
      three normalisations can differ by a factor of several on the same
      forecast. MASE states its denominator in its definition, so a MASE of
      0.82 means exactly one thing to everyone who reads it.

    The known weakness: MASE inherits the naive method's blind spots. On a
    series that is genuinely close to a random walk, the denominator is large,
    so a mediocre model can post a respectable MASE. That is why the harness
    also reports the naive baseline's own MASE (which is ~1 by construction on
    the same season_length) as a sanity anchor.
    """
    a, b = _as_pair(y_true, y_pred)
    scale = seasonal_naive_scale(y_train, season_length=season_length)
    return float(np.mean(np.abs(a - b)) / scale)


def evaluate_all(
    y_true: object,
    y_pred: object,
    y_train: object,
    season_length: int = 1,
) -> dict[str, float]:
    """Compute every metric at once. Used by the backtest harness."""
    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred),
        "MASE": mase(y_true, y_pred, y_train, season_length=season_length),
    }

"""Metric correctness, checked against hand-computed arithmetic.

Every expected value in this file was worked out on paper and is written into
the test as the arithmetic that produces it, not as a magic constant. A test
that asserts ``mase(...) == 0.8163265306122449`` is worthless -- it passes
whatever the function does, as long as it keeps doing it, and it silently
encodes a bug as the specification. Where a literal appears here, the
derivation is in the comment above it.
"""

from __future__ import annotations

import numpy as np
import pytest

from crate_economics.metrics import (
    evaluate_all,
    mae,
    mape,
    mase,
    rmse,
    seasonal_naive_scale,
    smape,
)

# ---------------------------------------------------------------------------
# The hand-computed example, used by several tests below.
# ---------------------------------------------------------------------------
# Training window (8 points):
#     y_train = [10, 12, 11, 13, 12, 14, 13, 15]
# Test actuals and a forecast (4 points):
#     y_true  = [16, 14, 17, 15]
#     y_pred  = [15, 15, 15, 15]
#
# Absolute errors: |16-15|=1, |14-15|=1, |17-15|=2, |15-15|=0  -> sum 4, MAE 1.0
# Squared errors:  1, 1, 4, 0 -> mean 1.5 -> RMSE sqrt(1.5)
Y_TRAIN = np.array([10.0, 12.0, 11.0, 13.0, 12.0, 14.0, 13.0, 15.0])
Y_TRUE = np.array([16.0, 14.0, 17.0, 15.0])
Y_PRED = np.array([15.0, 15.0, 15.0, 15.0])


def test_mae_hand_computed():
    # (1 + 1 + 2 + 0) / 4
    assert mae(Y_TRUE, Y_PRED) == pytest.approx(4.0 / 4.0)


def test_rmse_hand_computed():
    # sqrt((1 + 1 + 4 + 0) / 4) = sqrt(1.5)
    assert rmse(Y_TRUE, Y_PRED) == pytest.approx(np.sqrt(1.5))


def test_rmse_never_below_mae():
    """Jensen's inequality: RMSE >= MAE always, with equality iff all |errors| equal."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        a = rng.normal(100, 20, size=30)
        b = a + rng.normal(0, 5, size=30)
        assert rmse(a, b) >= mae(a, b) - 1e-12


def test_mape_hand_computed():
    # (1/16 + 1/14 + 2/17 + 0/15) / 4 * 100
    expected = (1 / 16 + 1 / 14 + 2 / 17 + 0 / 15) / 4 * 100
    assert mape(Y_TRUE, Y_PRED) == pytest.approx(expected)


def test_smape_hand_computed():
    # denominators are (|a| + |b|) / 2
    expected = (
        (1 / ((16 + 15) / 2) + 1 / ((14 + 15) / 2) + 2 / ((17 + 15) / 2) + 0 / ((15 + 15) / 2))
        / 4
        * 100
    )
    assert smape(Y_TRUE, Y_PRED) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# MASE -- the primary metric, so it gets the most scrutiny
# ---------------------------------------------------------------------------


def test_seasonal_naive_scale_m1_hand_computed():
    """Non-seasonal scale = mean |first difference| of the training window.

    Differences of [10,12,11,13,12,14,13,15]:
        +2, -1, +2, -1, +2, -1, +2   -> absolute: 2,1,2,1,2,1,2 -> sum 11, n 7
    """
    assert seasonal_naive_scale(Y_TRAIN, season_length=1) == pytest.approx(11.0 / 7.0)


def test_seasonal_naive_scale_m2_hand_computed():
    """Seasonal scale at m=2 = mean |y_t - y_{t-2}|.

    [10,12,11,13,12,14,13,15] lagged 2:
        11-10=1, 13-12=1, 12-11=1, 14-13=1, 13-12=1, 15-14=1  -> six 1s
    """
    assert seasonal_naive_scale(Y_TRAIN, season_length=2) == pytest.approx(1.0)


def test_mase_hand_computed():
    """MASE = MAE(forecast) / in-sample seasonal-naive MAE on the TRAINING data.

    MAE = 1.0 (see above); scale at m=1 = 11/7; so MASE = 1 / (11/7) = 7/11.
    """
    assert mase(Y_TRUE, Y_PRED, Y_TRAIN, season_length=1) == pytest.approx(7.0 / 11.0)


def test_mase_changes_with_season_length():
    """Same forecast, different denominator: at m=2 the scale is 1.0, so MASE = 1.0.

    This is the property that makes MASE comparable only when every model in a
    table uses the same season_length, which `BacktestConfig` enforces.
    """
    assert mase(Y_TRUE, Y_PRED, Y_TRAIN, season_length=2) == pytest.approx(1.0)


def test_mase_scale_uses_training_data_only():
    """Changing the test values must not change the denominator.

    This is the leakage guard on the metric itself. If the scale were computed
    on anything but the training window, doubling the test actuals would move
    it, and MASE would stop being comparable across models and origins.
    """
    scale_a = seasonal_naive_scale(Y_TRAIN, season_length=1)
    m1 = mase(Y_TRUE, Y_PRED, Y_TRAIN, season_length=1)
    m2 = mase(Y_TRUE * 3.0, Y_PRED * 3.0, Y_TRAIN, season_length=1)
    # errors tripled, denominator unchanged -> MASE exactly triples
    assert m2 == pytest.approx(3.0 * m1)
    assert seasonal_naive_scale(Y_TRAIN, season_length=1) == pytest.approx(scale_a)


def test_mase_is_scale_free():
    """Multiply the whole problem by 100 and MASE must not move.

    The reason MASE is the headline metric on a panel spanning $8 to $900. MAE
    and RMSE scale linearly with the series; MASE does not move at all.
    """
    k = 100.0
    plain = mase(Y_TRUE, Y_PRED, Y_TRAIN, season_length=1)
    scaled = mase(Y_TRUE * k, Y_PRED * k, Y_TRAIN * k, season_length=1)
    assert scaled == pytest.approx(plain)
    assert mae(Y_TRUE * k, Y_PRED * k) == pytest.approx(k * mae(Y_TRUE, Y_PRED))


def test_one_step_naive_on_a_random_walk_scores_mase_about_one():
    """The interpretable-threshold property, stated where it actually holds.

    MASE ~ 1 for a naive forecast is a **one-step** statement. The denominator
    is the mean absolute one-step change over the training window, so it can
    only cancel a one-step forecast error.
    """
    rng = np.random.default_rng(11)
    scores = []
    for _ in range(300):
        y = 100 + np.cumsum(rng.normal(0, 1, size=300))
        train, actual = y[:250], y[250:251]
        scores.append(mase(actual, train[-1:], train, season_length=1))
    assert float(np.mean(scores)) == pytest.approx(1.0, abs=0.15)


def test_mase_grows_with_horizon_on_a_random_walk():
    """Multi-step MASE is *not* anchored at 1, and pretending otherwise misreads it.

    On a random walk the h-step error grows like sqrt(h) while the denominator
    is fixed at the one-step scale, so an h-step naive forecast scores roughly
    sqrt(h). This is why the results table reports a horizon curve, and why the
    backtest uses season_length=52 -- the benchmark then becomes "the value a
    year ago", which is a fair bar for a 12-week forecast rather than an
    impossible one.
    """
    rng = np.random.default_rng(12)
    by_h = {}
    for h in (1, 4, 16):
        scores = []
        for _ in range(300):
            y = 100 + np.cumsum(rng.normal(0, 1, size=300))
            train, actual = y[:250], y[250 + h - 1 : 250 + h]
            scores.append(mase(actual, train[-1:], train, season_length=1))
        by_h[h] = float(np.mean(scores))
    assert by_h[1] < by_h[4] < by_h[16]
    assert by_h[16] == pytest.approx(np.sqrt(16), rel=0.35)


def test_longer_season_length_gives_a_larger_denominator_on_trending_data():
    """Why the backtest scales by the 52-week naive rather than the 1-week one.

    On a series that drifts, ``|y_t - y_{t-52}|`` is much larger than
    ``|y_t - y_{t-1}|``, so a MASE computed at m=52 is far more forgiving. A
    number below 1 at m=52 therefore means "beats knowing the price a year
    ago", not "beats knowing last week's price". Reporting one and describing
    the other would be the single easiest way to overstate these results.
    """
    rng = np.random.default_rng(13)
    y = 100 + np.cumsum(rng.normal(0.2, 1.0, size=400))
    assert seasonal_naive_scale(y, 52) > 5 * seasonal_naive_scale(y, 1)


# ---------------------------------------------------------------------------
# Failure modes that must be loud rather than silent
# ---------------------------------------------------------------------------


def test_nan_forecast_raises_rather_than_being_dropped():
    """A model that emits NaN must not be quietly scored on its good rows only."""
    bad = np.array([15.0, np.nan, 15.0, 15.0])
    with pytest.raises(ValueError, match="non-finite"):
        mae(Y_TRUE, bad)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape mismatch"):
        mae(Y_TRUE, Y_PRED[:2])


def test_mape_raises_on_zero_actual():
    with pytest.raises(ValueError, match="undefined"):
        mape(np.array([0.0, 1.0]), np.array([1.0, 1.0]))


def test_constant_training_window_raises():
    """A flat training window would give a zero denominator and an infinite MASE."""
    with pytest.raises(ValueError, match="constant"):
        seasonal_naive_scale(np.ones(10), season_length=1)


def test_training_window_shorter_than_season_raises():
    with pytest.raises(ValueError, match="need more than"):
        seasonal_naive_scale(np.arange(5.0), season_length=52)


def test_evaluate_all_agrees_with_individual_metrics():
    got = evaluate_all(Y_TRUE, Y_PRED, Y_TRAIN, season_length=1)
    assert got["MAE"] == pytest.approx(mae(Y_TRUE, Y_PRED))
    assert got["RMSE"] == pytest.approx(rmse(Y_TRUE, Y_PRED))
    assert got["MAPE"] == pytest.approx(mape(Y_TRUE, Y_PRED))
    assert got["sMAPE"] == pytest.approx(smape(Y_TRUE, Y_PRED))
    assert got["MASE"] == pytest.approx(mase(Y_TRUE, Y_PRED, Y_TRAIN, season_length=1))

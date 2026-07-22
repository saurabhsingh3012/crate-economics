"""Baselines and the log-target wrapper.

The baselines are one-liners, which is exactly why they are worth testing: they
are the reference every other model is measured against, so an off-by-one in
`SeasonalNaive` would move every MASE in the results table without ever looking
like a failure.
"""

from __future__ import annotations

import numpy as np
import pytest

from crate_economics.base import Forecaster, as_series
from crate_economics.baselines import Drift, MovingAverage, Naive, SeasonalNaive
from crate_economics.transforms import LogTarget


def test_naive_carries_the_last_value_forward():
    y = np.array([1.0, 5.0, 3.0, 7.0])
    np.testing.assert_array_equal(Naive().fit(y).predict(4), np.full(4, 7.0))


def test_seasonal_naive_repeats_the_last_full_season():
    y = np.arange(1.0, 13.0)  # 1..12
    fc = SeasonalNaive(season_length=4).fit(y).predict(6)
    # last season is [9, 10, 11, 12], tiled
    np.testing.assert_array_equal(fc, [9, 10, 11, 12, 9, 10])


def test_seasonal_naive_horizon_shorter_than_a_season():
    y = np.arange(1.0, 13.0)
    np.testing.assert_array_equal(SeasonalNaive(season_length=4).fit(y).predict(2), [9, 10])


def test_seasonal_naive_refuses_to_degrade_silently():
    """Falling back to Naive would make the results column mislabelled."""
    with pytest.raises(ValueError, match="need >= 52"):
        SeasonalNaive(52).fit(np.arange(30.0))


def test_moving_average_uses_only_the_window():
    y = np.array([100.0, 100.0, 100.0, 1.0, 2.0, 3.0])
    np.testing.assert_allclose(MovingAverage(window=3).fit(y).predict(2), [2.0, 2.0])


def test_moving_average_shrinks_the_window_on_short_series():
    np.testing.assert_allclose(
        MovingAverage(window=50).fit(np.array([2.0, 4.0])).predict(1), [3.0]
    )


def test_drift_extrapolates_the_average_change():
    y = np.array([10.0, 12.0, 14.0, 16.0])  # slope 2 per step
    np.testing.assert_allclose(Drift().fit(y).predict(3), [18.0, 20.0, 22.0])


def test_drift_extrapolates_a_crash_forward():
    """The documented failure mode: this is why damping exists.

    Drift is fitted on the whole window, so immediately after a crash it
    projects the crash onward. The test pins the behaviour so the roadmap item
    about shock-aware forecasting stays honest about what is wrong today.
    """
    y = np.concatenate([np.full(50, 100.0), np.full(10, 40.0)])
    fc = Drift().fit(y).predict(20)
    assert fc[-1] < y[-1]


def test_drift_on_a_single_point_is_flat():
    np.testing.assert_allclose(Drift().fit(np.array([5.0])).predict(3), [5.0, 5.0, 5.0])


# ---------------------------------------------------------------------------
# Interface guardrails
# ---------------------------------------------------------------------------


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError, match="call fit"):
        Naive().predict(3)


def test_zero_horizon_raises():
    with pytest.raises(ValueError, match="horizon must be"):
        Naive().fit(np.arange(5.0)).predict(0)


def test_nan_input_is_rejected():
    with pytest.raises(ValueError, match="NaN"):
        as_series([1.0, np.nan, 3.0])


def test_empty_input_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        as_series([])


def test_predict_shape_is_enforced():
    """A model returning the wrong length must fail loudly, not be broadcast."""

    class Wrong(Forecaster):
        name = "Wrong"

        def _fit(self, y):
            pass

        def _predict(self, h):
            return np.zeros(h + 1)

    with pytest.raises(RuntimeError, match="expected"):
        Wrong().fit(np.arange(5.0)).predict(3)


# ---------------------------------------------------------------------------
# LogTarget
# ---------------------------------------------------------------------------


def test_log_target_round_trips_a_naive_forecast():
    y = np.array([10.0, 20.0, 40.0])
    np.testing.assert_allclose(LogTarget(Naive()).fit(y).predict(2), [40.0, 40.0])


def test_log_target_makes_drift_multiplicative():
    """In log space a constant drift is constant *growth*, not constant dollars."""
    y = np.array([10.0, 20.0, 40.0, 80.0])  # doubling
    fc = LogTarget(Drift()).fit(y).predict(2)
    np.testing.assert_allclose(fc, [160.0, 320.0], rtol=1e-9)


def test_log_target_cannot_produce_a_negative_price():
    rng = np.random.default_rng(1)
    y = np.abs(rng.normal(5, 2, 60)) + 0.5
    assert (LogTarget(Drift()).fit(y).predict(50) > 0).all()


def test_log_target_rejects_non_positive_prices():
    with pytest.raises(ValueError, match="strictly positive"):
        LogTarget(Naive()).fit(np.array([1.0, 0.0, 2.0]))


def test_log_target_clips_an_exploding_trend():
    """One pathological origin must not turn into inf and poison a panel average."""
    y = np.exp(np.linspace(0, 18, 40))
    fc = LogTarget(Drift()).fit(y).predict(200)
    assert np.isfinite(fc).all()
    assert fc.max() <= np.exp(20.0) + 1


def test_bias_correction_raises_the_forecast():
    """exp(m) is the median; exp(m + s^2/2) is the mean. Off by default."""
    rng = np.random.default_rng(2)
    y = np.exp(np.log(100) + rng.normal(0, 0.3, 200))
    plain = LogTarget(Naive(), bias_correct=False).fit(y).predict(1)
    corrected = LogTarget(Naive(), bias_correct=True).fit(y).predict(1)
    assert corrected[0] >= plain[0]


def test_log_target_keeps_the_wrapped_model_name():
    """The results table must name the model, not the wrapper."""
    assert LogTarget(SeasonalNaive(52)).name == "SeasonalNaive(m=52)"

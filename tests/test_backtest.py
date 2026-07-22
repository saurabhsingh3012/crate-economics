"""Walk-forward split correctness. The leakage tests are the important ones.

If `rolling_origin_splits` is wrong, every number this project produces is
wrong in the flattering direction, and nothing else in the test suite would
catch it -- a leaky backtest does not crash, it just reports better accuracy
than the model has. So leakage is tested three ways here:

1. **Structurally** -- no training index is ever >= its origin.
2. **By observation** -- a spy forecaster records the exact values it was
   handed at every origin, and those values are checked against the series.
3. **By counterfactual** -- the future of the series is replaced with garbage
   and every forecast made from an earlier origin must come out bit-identical.

(3) is the one that would survive a rewrite of the harness, because it makes
no assumption about how the splits are represented internally.
"""

from __future__ import annotations

import numpy as np
import pytest

from crate_economics.backtest import (
    BacktestConfig,
    backtest_panel,
    backtest_series,
    rolling_origin_splits,
)
from crate_economics.base import FloatArray, Forecaster
from crate_economics.baselines import Naive


class SpyForecaster(Forecaster):
    """Records every training window it is shown. Forecasts the last value."""

    name = "Spy"

    def __init__(self, log: list[np.ndarray]) -> None:
        super().__init__()
        self.log = log

    def _fit(self, y: FloatArray) -> None:
        self.log.append(y.copy())
        self._last = float(y[-1])

    def _predict(self, h: int) -> FloatArray:
        return np.full(h, self._last, dtype=np.float64)


CFG = BacktestConfig(initial_train=60, horizon=5, step=3, season_length=4)


# ---------------------------------------------------------------------------
# 1. Structural
# ---------------------------------------------------------------------------


def test_splits_are_strictly_causal():
    """Training always ends exactly at the origin; the test block starts there."""
    n = 100
    for start, origin in rolling_origin_splits(n, CFG):
        assert 0 <= start < origin
        assert origin + CFG.horizon <= n


def test_no_partial_final_window():
    """Origins without a full horizon of actuals are dropped, not truncated.

    Truncating them would mix 1-step and 5-step forecasts into the same
    average. Short horizons are easier, so that would quietly improve every
    model's reported error.
    """
    n = 100
    splits = rolling_origin_splits(n, CFG)
    last_origin = splits[-1][1]
    assert last_origin + CFG.horizon <= n
    assert last_origin + CFG.step + CFG.horizon > n


def test_origins_advance_by_step():
    splits = rolling_origin_splits(200, CFG)
    origins = [o for _, o in splits]
    assert origins[0] == CFG.initial_train
    assert all(b - a == CFG.step for a, b in zip(origins, origins[1:]))


def test_expanding_mode_always_starts_at_zero():
    assert all(s == 0 for s, _ in rolling_origin_splits(200, CFG))


def test_sliding_mode_window_is_bounded_and_never_negative():
    cfg = BacktestConfig(
        initial_train=60, horizon=5, step=3, mode="sliding", window=40, season_length=4
    )
    for start, origin in rolling_origin_splits(200, cfg):
        assert start >= 0
        assert origin - start <= cfg.window


def test_no_origins_when_series_too_short():
    assert rolling_origin_splits(CFG.initial_train + CFG.horizon - 1, CFG) == []
    with pytest.raises(ValueError, match="no valid origins"):
        backtest_series(np.arange(50.0) + 1.0, Naive, CFG)


def test_config_rejects_scale_that_cannot_be_computed():
    """initial_train <= season_length would make the MASE scale undefined."""
    with pytest.raises(ValueError, match="initial_train must exceed"):
        BacktestConfig(initial_train=52, season_length=52)


def test_sliding_requires_a_window():
    with pytest.raises(ValueError, match="sliding mode requires"):
        BacktestConfig(mode="sliding", window=None)


# ---------------------------------------------------------------------------
# 2. By observation
# ---------------------------------------------------------------------------


def test_model_only_ever_sees_data_before_its_origin():
    """Values are the indices themselves, so a leak is directly visible.

    y[t] = t + 1. If a model were ever handed an observation from at or after
    its origin, the maximum value in its training window would be >= origin+1.
    """
    n = 100
    y = np.arange(1.0, n + 1.0)
    log: list[np.ndarray] = []
    backtest_series(y, lambda: SpyForecaster(log), CFG)

    origins = [o for _, o in rolling_origin_splits(n, CFG)]
    assert len(log) == len(origins)
    for window, origin in zip(log, origins):
        assert window.size == origin
        assert float(window.max()) == float(origin)  # y[origin-1] = origin
        np.testing.assert_array_equal(window, y[:origin])


def test_each_origin_gets_a_fresh_model_instance():
    """Reusing a fitted model across origins is a silent state-leak channel.

    The instances are held in a list rather than compared by ``id()`` alone:
    CPython recycles the id of a freed object, so an id-only check passes
    trivially when each model is garbage-collected before the next is built.
    """
    instances: list[Forecaster] = []

    class Counting(SpyForecaster):
        def _fit(self, y: FloatArray) -> None:
            instances.append(self)
            super()._fit(y)

    log: list[np.ndarray] = []
    backtest_series(np.arange(1.0, 101.0), lambda: Counting(log), CFG)
    n_origins = len(rolling_origin_splits(100, CFG))
    assert len(instances) == n_origins > 1
    assert len({id(m) for m in instances}) == n_origins


# ---------------------------------------------------------------------------
# 3. By counterfactual -- the definitive test
# ---------------------------------------------------------------------------


def test_corrupting_the_future_cannot_change_earlier_forecasts():
    """Replace everything from week `cut` onward; earlier forecasts must be identical.

    This is the strongest available statement that no information flows
    backwards. It holds regardless of how the splits are implemented, and it
    would fail immediately under a shuffled split, a global standardisation, a
    seasonal decomposition fitted on the full series, or a model that cached
    state between origins.
    """
    rng = np.random.default_rng(4)
    n, cut = 140, 90
    y = 50.0 + np.cumsum(rng.normal(0, 1, n))
    y = np.abs(y) + 10.0

    y_corrupt = y.copy()
    y_corrupt[cut:] = rng.uniform(1_000.0, 5_000.0, n - cut)

    a = backtest_series(y, Naive, CFG, series_id="s")
    b = backtest_series(y_corrupt, Naive, CFG, series_id="s")

    early_a = a[a["origin"] <= cut]
    early_b = b[b["origin"] <= cut]
    assert len(early_a) > 0
    np.testing.assert_array_equal(
        early_a["forecast"].to_numpy(), early_b["forecast"].to_numpy()
    )
    # The MASE denominator is also a training-window quantity, so it must be
    # equally immune.
    np.testing.assert_array_equal(
        early_a["mase_scale"].to_numpy(), early_b["mase_scale"].to_numpy()
    )
    # Sanity: the corruption really did land somewhere the actuals can see it,
    # otherwise this test would pass vacuously.
    assert not np.array_equal(a["actual"].to_numpy(), b["actual"].to_numpy())


def test_mase_scale_matches_the_training_window_not_the_full_series():
    from crate_economics.metrics import seasonal_naive_scale

    rng = np.random.default_rng(5)
    y = 100.0 + np.cumsum(rng.normal(0, 1, 140))
    df = backtest_series(np.abs(y) + 10.0, Naive, CFG, series_id="s")
    arr = np.abs(y) + 10.0
    for origin, g in df.groupby("origin"):
        expected = seasonal_naive_scale(arr[:origin], season_length=CFG.season_length)
        assert g["mase_scale"].iloc[0] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Bookkeeping
# ---------------------------------------------------------------------------


def test_actuals_line_up_with_the_series():
    n = 120
    y = np.arange(1.0, n + 1.0)
    df = backtest_series(y, Naive, CFG, series_id="s")
    for row in df.itertuples():
        assert row.actual == y[row.origin + row.h - 1]


def test_failed_fits_are_recorded_not_skipped():
    """A model that blows up must still occupy its rows, flagged."""

    class Exploding(Forecaster):
        name = "Exploding"

        def _fit(self, y: FloatArray) -> None:
            raise ValueError("nope")

        def _predict(self, h: int) -> FloatArray:  # pragma: no cover
            raise AssertionError("unreachable")

    df = backtest_series(np.arange(1.0, 121.0), Exploding, CFG, series_id="s")
    n_origins = len(rolling_origin_splits(120, CFG))
    assert len(df) == n_origins * CFG.horizon
    assert df["failed"].all()
    assert df["forecast"].isna().all()


def test_panel_gives_every_model_the_same_origins():
    import pandas as pd

    rng = np.random.default_rng(6)
    panel = pd.DataFrame(
        {f"R{i}": 50.0 + np.abs(np.cumsum(rng.normal(0, 1, 120))) for i in range(3)}
    )
    out = backtest_panel(panel, {"naive": Naive, "spy": lambda: SpyForecaster([])}, CFG)
    counts = out.groupby("model").size()
    assert counts.nunique() == 1
    per_model_origins = out.groupby("model")["origin"].apply(lambda s: tuple(sorted(set(s))))
    assert per_model_origins.nunique() == 1

"""Rolling-origin (walk-forward) backtesting.

Why not a random train/test split
---------------------------------
This is the single most important methodological decision in the project, so it
is written out in full.

`sklearn.model_selection.train_test_split` with ``shuffle=True`` is the default
reflex for tabular ML, and applying it to a time series is wrong in at least
four distinct ways:

1. **Direct target leakage through time.** A random split puts week 200 in
   train and week 199 in test. The model is then asked to "predict" week 199
   while having already seen week 200. Since these prices are highly persistent
   (the simulator uses an AR(1) with phi = 0.97), knowing the neighbouring
   weeks essentially gives away the answer. Reported error collapses and means
   nothing.

2. **Autocorrelation makes train and test near-duplicates.** Even without
   direct adjacency, blocks of a persistent series are strongly correlated.
   The independence assumption underneath "held-out test set = unbiased
   estimate of generalisation error" simply does not hold.

3. **It answers the wrong question.** Nobody needs to interpolate the price of
   a record in March 2021 -- that price is known. The only useful question is
   *forward*: given everything up to today, what is it worth next quarter? A
   random split measures interpolation skill and reports it as forecasting
   skill.

4. **It destroys the shock structure, which is the interesting part.** This
   data contains repress crashes: abrupt permanent level shifts. Under a random
   split, post-crash weeks land in the training set while pre-crash weeks land
   in test. The model learns the new price level and then "predicts" the old
   one by regressing toward a mean it should not know. The crash becomes
   retrospectively predictable. A model evaluated this way would look like it
   forecasts repressings, which is precisely the claim the data cannot support.

What is done instead
--------------------
Rolling-origin evaluation. Pick an origin ``t``, train on ``y[:t]`` only,
forecast ``h`` steps, score against ``y[t:t+h]``, then advance the origin and
repeat. Every forecast is made from information strictly available at the time.
This is the standard construction (Tashman 2000; Hyndman & Athanasopoulos ch.
5) and is what production forecasting evaluation actually looks like.

Two window policies are supported:

* ``expanding`` (default) -- training window grows as the origin advances.
  Uses all available history, and matches how a deployed model gets retrained.
* ``sliding`` -- fixed-length window that moves forward. More appropriate when
  old data is actively misleading, which is arguably true after a repressing
  permanently re-levels a record's price. Both are available so the choice can
  be *measured* rather than argued about.

Errors are retained per (origin, horizon step), not just averaged, because
forecast accuracy degrades with horizon and a single averaged number hides
that. The harness reports the horizon curve.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import Forecaster
from .metrics import seasonal_naive_scale

__all__ = ["BacktestConfig", "rolling_origin_splits", "backtest_series", "backtest_panel"]


@dataclass(frozen=True)
class BacktestConfig:
    """Configuration for a rolling-origin backtest.

    Parameters
    ----------
    initial_train:
        Observations before the first origin. Must be large enough for the
        most data-hungry model in the comparison -- seasonal Holt-Winters at
        m=52 needs 104 -- otherwise that model is silently dropped at early
        origins and its column is computed on an easier subset of origins than
        everyone else's. The harness enforces a common origin set to prevent
        exactly that.
    horizon:
        Forecast horizon ``h``. Every origin produces forecasts for steps
        1..h.
    step:
        Origin spacing. ``step=4`` evaluates monthly on weekly data, which
        cuts runtime roughly fourfold at a small cost in origin count.
    mode:
        ``"expanding"`` or ``"sliding"``.
    window:
        Training window length for ``sliding`` mode.
    season_length:
        Seasonal period used for the MASE denominator. Must match across all
        models being compared or the MASE column is not comparable.
    """

    initial_train: int = 156
    horizon: int = 12
    step: int = 4
    mode: str = "expanding"
    window: int | None = None
    season_length: int = 52

    def __post_init__(self) -> None:
        if self.mode not in ("expanding", "sliding"):
            raise ValueError("mode must be 'expanding' or 'sliding'")
        if self.mode == "sliding" and self.window is None:
            raise ValueError("sliding mode requires a window length")
        if self.initial_train <= self.season_length:
            raise ValueError(
                "initial_train must exceed season_length so the MASE scale is "
                "computable at every origin"
            )
        if self.horizon < 1 or self.step < 1:
            raise ValueError("horizon and step must be >= 1")


def rolling_origin_splits(n: int, config: BacktestConfig) -> list[tuple[int, int]]:
    """Return ``(train_start, origin)`` pairs for every valid origin.

    An origin is valid only if a *full* ``horizon`` of actuals exists after it.
    Truncating the final origins to whatever data remains would mix short and
    long horizons into the same average and quietly flatter the models, since
    short horizons are easier.
    """
    origins: list[tuple[int, int]] = []
    origin = config.initial_train
    while origin + config.horizon <= n:
        if config.mode == "expanding":
            start = 0
        else:
            assert config.window is not None
            start = max(0, origin - config.window)
        origins.append((start, origin))
        origin += config.step
    return origins


def backtest_series(
    y: Sequence[float] | np.ndarray,
    model_factory: Callable[[], Forecaster],
    config: BacktestConfig,
    series_id: str = "series",
) -> pd.DataFrame:
    """Walk-forward backtest of one model on one series.

    ``model_factory`` is a zero-argument callable returning a *fresh* model.
    This is deliberate and load-bearing: reusing one fitted model object across
    origins is a subtle way to leak state (cached parameters, retained
    seasonal indices) from later origins into earlier ones. Constructing a new
    model per origin makes leakage structurally impossible rather than
    something to be careful about.

    Returns one row per (origin, horizon step) with the actual, the forecast,
    and the MASE scale for that origin's training window.
    """
    arr = np.asarray(y, dtype=np.float64).ravel()
    n = arr.size
    splits = rolling_origin_splits(n, config)
    if not splits:
        raise ValueError(
            f"no valid origins: series length {n} with initial_train="
            f"{config.initial_train} and horizon={config.horizon}"
        )

    rows: list[dict[str, object]] = []
    for start, origin in splits:
        train = arr[start:origin]
        actual = arr[origin : origin + config.horizon]

        # MASE scale is computed on this origin's training window only -- never
        # on the test slice. See metrics.seasonal_naive_scale.
        try:
            scale = seasonal_naive_scale(train, season_length=config.season_length)
        except ValueError:
            continue

        model = model_factory()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fc = model.fit(train).predict(config.horizon)
            failed = False
        except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError):
            # A failed fit is recorded as a failure, not skipped. Skipping
            # would let a fragile model be scored only on the origins where it
            # happened to work.
            fc = np.full(config.horizon, np.nan)
            failed = True

        for k in range(config.horizon):
            rows.append(
                {
                    "series_id": series_id,
                    "model": model.name,
                    "origin": origin,
                    "h": k + 1,
                    "actual": actual[k],
                    "forecast": fc[k],
                    "mase_scale": scale,
                    "failed": failed,
                }
            )

    return pd.DataFrame(rows)


def backtest_panel(
    panel: pd.DataFrame,
    model_factories: dict[str, Callable[[], Forecaster]],
    config: BacktestConfig,
    series_ids: Iterable[str] | None = None,
    progress: bool = False,
) -> pd.DataFrame:
    """Backtest every model against every series in a wide panel.

    ``panel`` is wide: rows are time, columns are series ids.

    Every model sees exactly the same origins on exactly the same series, which
    is what makes the resulting table a fair comparison. If a model fails on a
    given origin its rows are still present with ``failed=True`` and a NaN
    forecast, so failures show up in the summary instead of vanishing.
    """
    ids = list(panel.columns) if series_ids is None else list(series_ids)
    frames: list[pd.DataFrame] = []
    for i, sid in enumerate(ids):
        series = panel[sid].to_numpy(dtype=np.float64)
        for label, factory in model_factories.items():
            df = backtest_series(series, factory, config, series_id=str(sid))
            df["model"] = label  # label from the registry, not the instance
            frames.append(df)
        if progress and (i + 1) % 10 == 0:
            print(f"  ... {i + 1}/{len(ids)} series", flush=True)
    return pd.concat(frames, ignore_index=True)

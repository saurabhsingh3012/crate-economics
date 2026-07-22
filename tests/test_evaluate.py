"""The evaluation harness itself.

Mostly guardrails against ways a comparison table can quietly stop being a
comparison: different models scored on different origins, a metric averaged in
the wrong order, or an integer count rendered as a float in the README.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crate_economics.backtest import BacktestConfig
from crate_economics.evaluate import (
    MODEL_LABELS,
    build_registry,
    drop_unfair_cells,
    horizon_curve,
    main,
    md_table,
    oracle_rows,
    run_backtest,
    scarcity_breakdown,
    summarise,
)
from crate_economics.simulator import SimulatorConfig, simulate_market

CFG = BacktestConfig(initial_train=110, horizon=4, step=20, season_length=52)
LABELS = ("Naive", "SeasonalNaive(m=52)", "MovingAverage(w=8)")


@pytest.fixture(scope="module")
def panel():
    return simulate_market(SimulatorConfig(n_releases=6, n_weeks=170, seed=42))


@pytest.fixture(scope="module")
def results(panel):
    return run_backtest(panel.price_index, LABELS, CFG, jobs=1, verbose=False)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_every_advertised_model_can_be_built():
    reg = build_registry(MODEL_LABELS)
    assert list(reg) == list(MODEL_LABELS)
    for label, factory in reg.items():
        assert factory() is not factory(), "factories must return fresh instances"


def test_unknown_label_is_rejected():
    with pytest.raises(KeyError, match="unknown model labels"):
        build_registry(["NotAModel"])


# ---------------------------------------------------------------------------
# Fair comparison
# ---------------------------------------------------------------------------


def test_every_model_is_scored_on_identical_cells(results):
    per_model = results.groupby("model")[["series_id", "origin", "h"]].apply(
        lambda d: frozenset(map(tuple, d.to_numpy()))
    )
    assert per_model.nunique() == 1


def test_drop_unfair_cells_removes_the_cell_from_every_model():
    df = pd.DataFrame(
        {
            "series_id": ["A"] * 6,
            "model": ["m1", "m1", "m1", "m2", "m2", "m2"],
            "origin": [10, 20, 30, 10, 20, 30],
            "h": [1, 1, 1, 1, 1, 1],
            "actual": [1.0] * 6,
            "forecast": [1.0, np.nan, 1.0, 1.0, 1.0, 1.0],
            "mase_scale": [1.0] * 6,
            "failed": [False, True, False, False, False, False],
        }
    )
    out = drop_unfair_cells(df, verbose=False)
    # origin 20 must be gone for BOTH models, not just the one that failed
    assert set(out["origin"]) == {10, 30}
    assert out.groupby("model").size().nunique() == 1


def test_drop_unfair_cells_is_a_noop_when_nothing_failed(results):
    assert len(drop_unfair_cells(results, verbose=False)) == len(results)


# ---------------------------------------------------------------------------
# Metric aggregation
# ---------------------------------------------------------------------------


def test_summarise_matches_the_metrics_module(results):
    from crate_economics.metrics import mae, rmse

    table = summarise(results)
    for model, g in results.groupby("model"):
        assert table.loc[model, "MAE"] == pytest.approx(mae(g["actual"], g["forecast"]))
        assert table.loc[model, "RMSE"] == pytest.approx(rmse(g["actual"], g["forecast"]))
        assert table.loc[model, "n"] == len(g)


def test_panel_mase_scales_each_error_before_averaging():
    """The ordering is the whole point of using MASE on a mixed-scale panel.

    Two series, one 100x the other, with identical *relative* error. Scaling
    first then averaging gives the shared relative figure; averaging the raw
    errors first would be dominated by the expensive series.
    """
    df = pd.DataFrame(
        {
            "series_id": ["cheap", "dear"],
            "model": ["m", "m"],
            "origin": [10, 10],
            "h": [1, 1],
            "actual": [10.0, 1000.0],
            "forecast": [11.0, 1100.0],
            "mase_scale": [2.0, 200.0],
            "failed": [False, False],
        }
    )
    # |err|/scale = 1/2 = 0.5 for both -> panel MASE 0.5
    assert summarise(df).loc["m", "MASE"] == pytest.approx(0.5)
    # whereas MAE is (1 + 100)/2 = 50.5, i.e. entirely about the dear one
    assert summarise(df).loc["m", "MAE"] == pytest.approx(50.5)


def test_summarise_respects_the_requested_display_order(results):
    order = ["MovingAverage(w=8)", "Naive", "SeasonalNaive(m=52)"]
    assert list(summarise(results, order=order).index) == order


def test_horizon_curve_covers_every_horizon(results):
    curve = horizon_curve(results)
    assert list(curve.columns) == list(range(1, CFG.horizon + 1))
    assert curve.notna().all().all()


def test_horizon_curve_agrees_with_the_overall_mase(results):
    """The overall MASE must be the mean of the per-horizon values (balanced design)."""
    table = summarise(results)
    curve = horizon_curve(results)
    for model in table.index:
        assert curve.loc[model].mean() == pytest.approx(table.loc[model, "MASE"])


def test_scarcity_breakdown_has_three_groups(results, panel):
    out = scarcity_breakdown(results, panel)
    assert list(out.columns) == ["common", "mid", "scarce"]
    assert out.notna().all().all()


# ---------------------------------------------------------------------------
# Oracle
# ---------------------------------------------------------------------------


def test_oracle_is_a_floor_on_this_panel(results, panel):
    """A forecaster that knows the future latent path should win.

    If it does not, either the calibration is wrong or the observed index has
    drifted from the latent series in a way the harness is not modelling --
    both worth failing a build over, since every MASE in the README is read
    relative to this floor.
    """
    full = pd.concat([results, oracle_rows(panel, results, CFG)], ignore_index=True)
    table = summarise(full)
    oracle = table.loc["[oracle] calibrated latent", "MASE"]
    assert oracle < table.drop(index="[oracle] calibrated latent")["MASE"].min()


def test_oracle_covers_exactly_the_same_cells(results, panel):
    o = oracle_rows(panel, results, CFG)
    one_model = results[results["model"] == "Naive"]
    assert len(o) == len(one_model)
    assert set(map(tuple, o[["series_id", "origin", "h"]].to_numpy())) == set(
        map(tuple, one_model[["series_id", "origin", "h"]].to_numpy())
    )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def test_md_table_keeps_integers_integral():
    """`iterrows` would upcast these to float and print 5,760.000 in the README."""
    df = pd.DataFrame({"n": [5760], "MASE": [0.8123]}, index=["Naive"])
    out = md_table(df, index_name="model")
    assert "| 5,760 |" in out
    assert "0.812" in out


def test_md_table_renders_nan_as_a_dash():
    df = pd.DataFrame({"delay": [float("nan")]}, index=["d"])
    assert "--" in md_table(df)


def test_md_table_has_a_header_separator_of_matching_width():
    df = pd.DataFrame({"a": [1.0], "b": [2.0]}, index=["x"])
    lines = md_table(df, index_name="i").splitlines()
    assert lines[1].count("---") == 3


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


def test_quick_run_completes(capsys):
    """The exact command CI runs. Guards the entry point itself."""
    assert main(["--quick"]) == 0
    out = capsys.readouterr().out
    assert "SYNTHETIC DATA" in out
    assert "Panel comparison" in out
    assert "MASE" in out
    for label in ("Naive", "ARIMA(1,1,1)", "[oracle] calibrated latent"):
        assert label in out


def test_run_is_reproducible():
    """Same seed, same table. The README's numbers depend on this."""
    a = run_backtest(
        simulate_market(SimulatorConfig(n_releases=3, n_weeks=170, seed=5)).price_index,
        LABELS,
        CFG,
        jobs=1,
        verbose=False,
    )
    b = run_backtest(
        simulate_market(SimulatorConfig(n_releases=3, n_weeks=170, seed=5)).price_index,
        LABELS,
        CFG,
        jobs=1,
        verbose=False,
    )
    pd.testing.assert_frame_equal(a, b)


def test_parallel_and_serial_runs_agree(panel):
    """Parallelism is over series with no shared state, so results must be identical."""
    serial = run_backtest(panel.price_index, LABELS, CFG, jobs=1, verbose=False)
    parallel = run_backtest(panel.price_index, LABELS, CFG, jobs=2, verbose=False)
    pd.testing.assert_frame_equal(serial, parallel)

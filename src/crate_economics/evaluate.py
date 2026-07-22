"""Evaluation entry point: simulate a market, backtest every model, print tables.

============================================================================
THE DATA IS SYNTHETIC. Every number this script prints is measured on the
parametric market simulator in `crate_economics.simulator`, not on Discogs,
eBay, Popsike, or any other real marketplace. The results describe how these
forecasters behave on *that simulator*. They are not a claim about the real
vinyl market. See README.md and ROADMAP.md.
============================================================================

Run it::

    python -m crate_economics.evaluate               # full run
    python -m crate_economics.evaluate --quick       # small, for CI
    python -m crate_economics.evaluate --jobs 8      # parallel over releases

What it does, in order:

1. Simulates a panel of releases with weekly transactions.
2. Recovers an NM-equivalent weekly price index from those transactions.
3. Runs every model through the same rolling-origin backtest -- identical
   series, identical origins, identical horizons.
4. Drops any (series, origin) cell where *any* model failed to fit, so every
   column of the results table is computed over exactly the same cells.
5. Prints the comparison table, the horizon curve, a breakdown by scarcity,
   and the change-point detection scores against ground-truth repress dates.

Point 4 deserves emphasis. The usual way a forecasting comparison flatters a
fragile model is by silently skipping the origins where it blew up, leaving it
scored only on the easy ones. The harness records failures rather than
skipping them, and then excludes the affected cells from *every* model so the
comparison stays like-for-like. The number of excluded cells is printed.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .arima import ARIMA, AutoARIMA
from .backtest import BacktestConfig, backtest_series
from .base import Forecaster
from .baselines import Drift, MovingAverage, Naive, SeasonalNaive
from .changepoint import detect_panel, score_detections
from .holt_winters import HoltWinters
from .simulator import MarketPanel, SimulatorConfig, simulate_market
from .transforms import LogTarget

__all__ = [
    "MODEL_LABELS",
    "build_registry",
    "run_backtest",
    "summarise",
    "horizon_curve",
    "scarcity_breakdown",
    "oracle_rows",
    "detector_report",
    "main",
]


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

#: Order matters only for display. Every model is fitted on log prices via
#: `LogTarget` -- see that class for why, and note that this means all models
#: get the same transform, so the comparison is between the models rather than
#: between transform choices.
MODEL_LABELS: tuple[str, ...] = (
    "Naive",
    "SeasonalNaive(m=52)",
    "MovingAverage(w=8)",
    "Drift",
    "HoltWinters(damped)",
    "HoltWinters(damped+seasonal)",
    "ARIMA(1,1,1)",
    "AutoARIMA(p,q<=3)",
)

#: Labels that are cheap enough to be worth running even in --quick mode.
_FAST_LABELS: tuple[str, ...] = (
    "Naive",
    "SeasonalNaive(m=52)",
    "MovingAverage(w=8)",
    "Drift",
    "HoltWinters(damped)",
    "ARIMA(1,1,1)",
)


def build_registry(
    labels: Sequence[str], season_length: int = 52
) -> dict[str, Callable[[], Forecaster]]:
    """Map display labels to zero-argument model factories.

    Factories rather than instances: `backtest_series` builds a fresh model at
    every origin so that no state can survive from one origin to the next. See
    its docstring.
    """
    m = season_length
    table: dict[str, Callable[[], Forecaster]] = {
        "Naive": lambda: LogTarget(Naive()),
        "SeasonalNaive(m=52)": lambda: LogTarget(SeasonalNaive(m)),
        "MovingAverage(w=8)": lambda: LogTarget(MovingAverage(8)),
        "Drift": lambda: LogTarget(Drift()),
        "HoltWinters(damped)": lambda: LogTarget(
            HoltWinters(season_length=m, seasonal=False, trend=True, damped=True)
        ),
        "HoltWinters(damped+seasonal)": lambda: LogTarget(
            HoltWinters(season_length=m, seasonal=True, trend=True, damped=True)
        ),
        "ARIMA(1,1,1)": lambda: LogTarget(ARIMA((1, 1, 1))),
        "AutoARIMA(p,q<=3)": lambda: LogTarget(AutoARIMA(max_p=3, max_q=3)),
    }
    missing = [lab for lab in labels if lab not in table]
    if missing:
        raise KeyError(f"unknown model labels: {missing}")
    return {lab: table[lab] for lab in labels}


# ---------------------------------------------------------------------------
# Backtest driver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Job:
    series_id: str
    y: np.ndarray
    labels: tuple[str, ...]
    config: BacktestConfig


def _run_one_series(job: _Job) -> pd.DataFrame:
    """Backtest every model on one series. Top-level so it can be pickled."""
    registry = build_registry(job.labels, season_length=job.config.season_length)
    frames = []
    for label, factory in registry.items():
        df = backtest_series(job.y, factory, job.config, series_id=job.series_id)
        df["model"] = label
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def run_backtest(
    price_index: pd.DataFrame,
    labels: Sequence[str],
    config: BacktestConfig,
    jobs: int = 1,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run the full panel backtest, optionally across processes.

    Parallelism is over *series*, not over models or origins, which keeps each
    worker's work self-contained and means the result is identical to the
    serial run -- there is no shared state and no ordering dependence. The
    output is sorted before returning so the run is reproducible regardless of
    the order workers happen to finish in.
    """
    work = [
        _Job(str(sid), price_index[sid].to_numpy(dtype=np.float64), tuple(labels), config)
        for sid in price_index.columns
    ]
    frames: list[pd.DataFrame] = []
    t0 = time.time()

    if jobs <= 1:
        for i, job in enumerate(work, 1):
            frames.append(_run_one_series(job))
            if verbose and (i % 10 == 0 or i == len(work)):
                print(f"    {i}/{len(work)} series  ({time.time() - t0:.0f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for i, df in enumerate(pool.map(_run_one_series, work), 1):
                frames.append(df)
                if verbose and (i % 10 == 0 or i == len(work)):
                    print(
                        f"    {i}/{len(work)} series  ({time.time() - t0:.0f}s)",
                        flush=True,
                    )

    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(
        ["series_id", "model", "origin", "h"], kind="stable", ignore_index=True
    )


def drop_unfair_cells(results: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Remove (series, origin) cells where any model failed, from every model.

    Without this the results table is not a comparison: each column would be
    averaged over a different, model-dependent subset of origins, and the most
    fragile model would look best because it only reports the origins it
    survived.
    """
    cells = pd.MultiIndex.from_frame(results[["series_id", "origin"]])
    bad = pd.MultiIndex.from_frame(
        results.loc[results["failed"], ["series_id", "origin"]].drop_duplicates()
    )
    n_cells = cells.nunique()
    if len(bad) == 0:
        if verbose:
            print(f"  no model failed to fit at any of the {n_cells} (series, origin) cells")
        return results
    keep = ~cells.isin(bad)
    if verbose:
        print(
            f"  excluded {len(bad)}/{n_cells} (series, origin) cells where at least "
            f"one model failed to fit, from every model"
        )
    return results.loc[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Oracle floor
# ---------------------------------------------------------------------------


def oracle_rows(
    panel: MarketPanel, results: pd.DataFrame, config: BacktestConfig
) -> pd.DataFrame:
    """Rows for a cheating forecaster that already knows the true latent price.

    Not a model. Labelled as an oracle everywhere it is printed, and only
    constructible at all because the data is synthetic.

    Its job is to put a floor under the MASE column. The observed index is a
    weekly median of a handful of noisy, mixed-grade transactions, so even
    perfect knowledge of the underlying price leaves a residual error that no
    forecaster can remove. Without that floor a reader could conclude from a
    MASE of 0.79 that the models are leaving most of the achievable accuracy on
    the table, when in fact most of the gap is measurement noise.

    The calibration step, and why it is needed
    ------------------------------------------
    The naive version of this -- forecast ``latent[origin + h]`` directly --
    does not work, and the reason is worth stating because it is a real
    property of the pipeline rather than a bug.

    The simulator prices transactions using a *scarcity-compressed* Goldmine
    ladder, but the de-conditioning step divides by the *published* ladder (see
    `simulate_market`, step 4, where the mismatch is deliberate). For a scarce
    release the compression factor is 0.62, so a VG sale is de-conditioned by
    ``exp(log(0.25) * (0.62 - 1))`` ~ 1.69x too high. The observed index
    therefore sits systematically **above** the latent price, by an amount that
    differs per release. Forecasting the raw latent path scores worse than
    `Naive`, because it is forecasting a different quantity.

    So the oracle is calibrated: it multiplies the known future latent path by
    the median observed/latent ratio **over its own training window only**. It
    knows the future shape but has to learn the level offset from history, the
    same way any real de-conditioning step would. That keeps it an upper bound
    on achievable skill without letting it peek at the test period's offset.
    """
    lat = panel.latent.to_numpy(dtype=np.float64)
    index_pos = {str(c): i for i, c in enumerate(panel.latent.columns)}
    obs = panel.price_index.to_numpy(dtype=np.float64)

    cells = results.drop_duplicates(subset=["series_id", "origin", "h"])[
        ["series_id", "origin", "h", "actual", "mase_scale"]
    ].copy()

    ratios: dict[tuple[str, int], float] = {}
    for sid, origin in cells[["series_id", "origin"]].drop_duplicates().itertuples(index=False):
        j = index_pos[str(sid)]
        o = int(origin)
        start = 0 if config.mode == "expanding" else max(0, o - int(config.window or o))
        ratios[(str(sid), o)] = float(np.median(obs[start:o, j] / lat[start:o, j]))

    j_idx = cells["series_id"].astype(str).map(index_pos).to_numpy()
    t_idx = cells["origin"].to_numpy(dtype=int) + cells["h"].to_numpy(dtype=int) - 1
    cal = np.array(
        [
            ratios[(str(s), int(o))]
            for s, o in zip(cells["series_id"], cells["origin"], strict=True)
        ],
        dtype=np.float64,
    )
    cells["forecast"] = lat[t_idx, j_idx] * cal
    cells["model"] = "[oracle] calibrated latent"
    cells["failed"] = False
    return cells[
        ["series_id", "model", "origin", "h", "actual", "forecast", "mase_scale", "failed"]
    ]


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def _metric_frame(df: pd.DataFrame) -> pd.Series:
    """Metrics for one group of (actual, forecast, mase_scale) rows.

    MASE is computed per row as ``|error| / scale`` and then averaged, where
    ``scale`` is that origin's own in-sample seasonal-naive MAE. That ordering
    is the whole point: dividing each error by the difficulty of its own series
    *before* averaging is what makes the panel average meaningful. Averaging
    the raw errors first and dividing at the end would just reproduce MAE with
    extra steps.
    """
    err = df["forecast"].to_numpy() - df["actual"].to_numpy()
    act = df["actual"].to_numpy()
    scale = df["mase_scale"].to_numpy()
    return pd.Series(
        {
            "n": int(len(df)),
            "MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err**2))),
            "MAPE %": float(np.mean(np.abs(err / act)) * 100.0),
            "sMAPE %": float(
                np.mean(np.abs(err) / ((np.abs(act) + np.abs(act + err)) / 2.0)) * 100.0
            ),
            "MASE": float(np.mean(np.abs(err) / scale)),
        }
    )


def summarise(results: pd.DataFrame, order: Sequence[str] | None = None) -> pd.DataFrame:
    """Panel-level comparison table, one row per model."""
    out = results.groupby("model", sort=False).apply(_metric_frame, include_groups=False)
    if order is not None:
        present = [m for m in order if m in out.index]
        present += [m for m in out.index if m not in present]
        out = out.loc[present]
    return out


def horizon_curve(results: pd.DataFrame, order: Sequence[str] | None = None) -> pd.DataFrame:
    """MASE by forecast horizon. Wide: rows = model, columns = h."""
    g = results.groupby(["model", "h"], sort=False).apply(
        lambda d: float(
            np.mean(
                np.abs(d["forecast"].to_numpy() - d["actual"].to_numpy())
                / d["mase_scale"].to_numpy()
            )
        ),
        include_groups=False,
    )
    wide = g.unstack("h")
    if order is not None:
        present = [m for m in order if m in wide.index]
        present += [m for m in wide.index if m not in present]
        wide = wide.loc[present]
    return wide


def scarcity_breakdown(
    results: pd.DataFrame, panel: MarketPanel, order: Sequence[str] | None = None
) -> pd.DataFrame:
    """MASE split by release scarcity tercile.

    Included because the panel average hides the interesting variation. Scarce
    releases trade thinly, so their observed index is noisy and close to a
    random walk; common releases trade constantly and carry a much cleaner
    seasonal signal. A model that helps on one group and not the other is a
    more useful finding than a single averaged number.
    """
    rel = panel.releases.set_index("release_id")
    tercile = pd.qcut(rel["scarcity"], 3, labels=["common", "mid", "scarce"])
    mapping = tercile.to_dict()
    df = results.copy()
    df["group"] = df["series_id"].map(mapping)
    g = df.groupby(["model", "group"], sort=False, observed=True).apply(
        lambda d: float(
            np.mean(
                np.abs(d["forecast"].to_numpy() - d["actual"].to_numpy())
                / d["mase_scale"].to_numpy()
            )
        ),
        include_groups=False,
    )
    wide = g.unstack("group")
    cols = [c for c in ["common", "mid", "scarce"] if c in wide.columns]
    wide = wide[cols]
    if order is not None:
        present = [m for m in order if m in wide.index]
        present += [m for m in wide.index if m not in present]
        wide = wide.loc[present]
    return wide


# ---------------------------------------------------------------------------
# Change-point detection
# ---------------------------------------------------------------------------


def detector_report(panel: MarketPanel, tolerance: int = 4) -> pd.DataFrame:
    """Score both detectors against the simulator's ground-truth repress dates.

    Only repressings are scored, and the detectors are run in ``down``
    direction where they support it, because repressings and demand spikes are
    different events with different meaning to a buyer. Scoring a
    direction-agnostic detector against crash-only truth would count every
    correctly-found demand spike as a false positive, which understates it.

    ``binary_segmentation`` has no direction argument, so its detections are
    filtered post-hoc by the sign of the level change -- stated here because it
    means the two rows are not doing quite the same thing.
    """
    truth = {
        str(rid): sorted(g["week_index"].astype(int).tolist())
        for rid, g in panel.events[panel.events["kind"] == "repress"].groupby("release_id")
    }
    truth = {str(c): truth.get(str(c), []) for c in panel.price_index.columns}

    rows = []
    windowed = detect_panel(
        panel.price_index,
        method="windowed",
        season_length=52,
        window=8,
        threshold=4.0,
        min_distance=8,
        direction="down",
    )
    rows.append(
        {
            "detector": "windowed_level_shift(w=8, t=4.0, down)",
            **score_detections(windowed, truth, tolerance=tolerance).as_row(),
        }
    )

    binseg = detect_panel(
        panel.price_index,
        method="binseg",
        season_length=52,
        penalty_mult=3.0,
        min_size=6,
        max_breaks=8,
    )
    binseg_down = _filter_downward(panel.price_index, binseg, window=8)
    rows.append(
        {
            "detector": "binary_segmentation(pen=3.0, downward only)",
            **score_detections(binseg_down, truth, tolerance=tolerance).as_row(),
        }
    )
    out = pd.DataFrame(rows).set_index("detector")
    for col in ("true events", "detected", "matched"):
        out[col] = out[col].astype(int)
    return out


def _filter_downward(
    price_index: pd.DataFrame, detections: dict[str, list[int]], window: int = 8
) -> dict[str, list[int]]:
    """Keep only detections where the level fell across the break."""
    out: dict[str, list[int]] = {}
    for col, pts in detections.items():
        y = np.log(price_index[col].to_numpy(dtype=np.float64))
        kept = []
        for t in pts:
            lo, hi = max(0, t - window), min(len(y), t + window)
            if lo < t < hi and y[t:hi].mean() < y[lo:t].mean():
                kept.append(t)
        out[col] = kept
    return out


def detector_sweep(panel: MarketPanel, tolerance: int = 4) -> pd.DataFrame:
    """Precision/recall over the detector's threshold grid.

    Reported because a single operating point is not a result -- a detector can
    be made to look good at either end by turning the dial. The sweep shows the
    trade-off and makes the chosen default an argument rather than an
    assertion.
    """
    truth = {
        str(rid): sorted(g["week_index"].astype(int).tolist())
        for rid, g in panel.events[panel.events["kind"] == "repress"].groupby("release_id")
    }
    truth = {str(c): truth.get(str(c), []) for c in panel.price_index.columns}
    rows = []
    for thr in (2.5, 3.0, 3.5, 4.0, 5.0, 6.0):
        det = detect_panel(
            panel.price_index,
            method="windowed",
            season_length=52,
            window=8,
            threshold=thr,
            min_distance=8,
            direction="down",
        )
        s = score_detections(det, truth, tolerance=tolerance)
        rows.append({"threshold": thr, **s.as_row()})
    out = pd.DataFrame(rows).set_index("threshold")
    for col in ("true events", "detected", "matched"):
        out[col] = out[col].astype(int)
    return out


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _fmt(v: object) -> str:
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if np.isnan(f):
            return "--"
        return f"{f:,.3f}" if abs(f) < 1000 else f"{f:,.1f}"
    return str(v)


def md_table(df: pd.DataFrame, index_name: str = "") -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table.

    Used so the console output can be pasted into the README verbatim -- which
    is the mechanism that keeps the README's numbers honest. Nothing in the
    README's result tables is typed by hand.

    Iterates with ``itertuples`` rather than ``iterrows`` deliberately:
    ``iterrows`` builds a Series per row and therefore upcasts an integer
    column to float when any other column is float, which turns a count of 5760
    into ``5760.000``.
    """
    headers = [index_name] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in df.itertuples(index=True, name=None):
        cells = [str(row[0])] + [_fmt(v) for v in row[1:]]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _banner(text: str) -> str:
    return f"\n{text}\n{'=' * len(text)}"


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m crate_economics.evaluate",
        description="Backtest every forecaster on a SYNTHETIC vinyl market panel.",
    )
    ap.add_argument("--releases", type=int, default=120)
    ap.add_argument("--weeks", type=int, default=260)
    ap.add_argument("--seed", type=int, default=20240517)
    ap.add_argument("--initial-train", type=int, default=156)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--step", type=int, default=4)
    ap.add_argument("--season-length", type=int, default=52)
    ap.add_argument("--mode", choices=("expanding", "sliding"), default="expanding")
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument(
        "--quick",
        action="store_true",
        help="small panel and fast models only; what CI runs",
    )
    ap.add_argument("--sweep", action="store_true", help="also print the detector sweep")
    ap.add_argument("--out", type=str, default=None, help="write the raw rows to CSV")
    args = ap.parse_args(list(argv) if argv is not None else None)

    labels: tuple[str, ...] = MODEL_LABELS
    if args.quick:
        args.releases, args.weeks = 8, 180
        args.initial_train, args.horizon, args.step = 110, 8, 12
        labels = _FAST_LABELS

    print(_banner("crate-economics :: forecast evaluation"))
    print(
        "\n*** SYNTHETIC DATA ***\n"
        "Every number below is measured on the parametric simulator in\n"
        "crate_economics/simulator.py. No Discogs, eBay or Popsike data is used\n"
        "anywhere in this project. These are not real-market results.\n"
    )

    sim_cfg = SimulatorConfig(n_releases=args.releases, n_weeks=args.weeks, seed=args.seed)
    bt_cfg = BacktestConfig(
        initial_train=args.initial_train,
        horizon=args.horizon,
        step=args.step,
        mode=args.mode,
        window=args.window,
        season_length=args.season_length,
    )

    t0 = time.time()
    print("simulating market ...", flush=True)
    panel = simulate_market(sim_cfg)
    assert panel.is_synthetic
    n_repress = int((panel.events["kind"] == "repress").sum())
    n_spike = int((panel.events["kind"] == "demand_spike").sum())
    print(
        f"  {args.releases} releases x {args.weeks} weeks, "
        f"{len(panel.transactions):,} transactions, "
        f"{n_repress} repressings, {n_spike} demand spikes"
    )
    lo = float(panel.releases["base_nm_price"].min())
    hi = float(panel.releases["base_nm_price"].max())
    print(f"  price range (base NM): ${lo:,.2f} - ${hi:,.2f}   (ratio {hi / lo:.0f}x)")
    print(
        f"  median weeks with at least one sale: {panel.releases['week_coverage'].median():.1%}"
    )

    from .backtest import rolling_origin_splits

    n_origins = len(rolling_origin_splits(args.weeks, bt_cfg))
    print(
        f"\nbacktesting {len(labels)} models, walk-forward, "
        f"{n_origins} origins x {args.horizon} steps x {args.releases} releases "
        f"= {n_origins * args.horizon * args.releases:,} forecasts per model"
    )
    print(
        f"  mode={bt_cfg.mode}  initial_train={bt_cfg.initial_train}  "
        f"step={bt_cfg.step}  season_length={bt_cfg.season_length}"
    )

    results = run_backtest(panel.price_index, labels, bt_cfg, jobs=args.jobs)
    n_failed_rows = int(results["failed"].sum())
    if n_failed_rows:
        by_model = results[results["failed"]].groupby("model").size()
        print(f"  fit failures (rows): {n_failed_rows}")
        for m, c in by_model.items():
            print(f"    {m}: {c}")
    results = drop_unfair_cells(results)

    results = pd.concat([results, oracle_rows(panel, results, bt_cfg)], ignore_index=True)
    display_order = list(labels) + ["[oracle] calibrated latent"]

    print(_banner("Panel comparison  (SYNTHETIC DATA; lower is better)"))
    table = summarise(results, order=display_order).round(3)
    table["n"] = table["n"].astype(int)
    print()
    print(md_table(table, index_name="model"))
    print(
        "\nMAE/RMSE are in dollars and are dominated by the expensive releases;\n"
        "MASE is scale-free and is the metric models are ranked on.\n"
        "MASE < 1 beats the in-sample seasonal-naive benchmark on the same series."
    )

    print(_banner("MASE by forecast horizon (weeks ahead)"))
    print()
    print(md_table(horizon_curve(results, order=display_order).round(3), index_name="model"))

    print(_banner("MASE by scarcity tercile"))
    print()
    print(
        md_table(
            scarcity_breakdown(results, panel, order=display_order).round(3), index_name="model"
        )
    )

    print(_banner("Change-point detection vs ground-truth repress dates"))
    print()
    print(md_table(detector_report(panel), index_name="detector"))
    print(
        "\nGround truth is available only because the market is simulated. Tolerance = 4 weeks."
    )

    if args.sweep:
        print(_banner("Detector threshold sweep"))
        print()
        print(md_table(detector_sweep(panel), index_name="threshold"))

    if args.out:
        results.to_csv(args.out, index=False)
        print(f"\nraw rows written to {args.out}")

    print(f"\ntotal runtime: {time.time() - t0:.1f}s")
    print(
        "\nReminder: SYNTHETIC DATA. These numbers characterise the models on "
        "this simulator,\nnot on the real vinyl market."
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

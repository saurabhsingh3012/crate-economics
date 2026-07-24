# crate-economics

**Walk-forward forecasting benchmark for a vinyl resale market.** Baselines,
Holt-Winters, and ARIMA — the last two hand-written from the recursions —
compared with leakage-safe rolling-origin backtesting and MASE as the primary
metric.

> ### ⚠️ The data is synthetic. Read this first.
>
> **Every number in this README is measured on a parametric *market simulator*,
> not on real vinyl sales.** No Discogs, eBay, or Popsike data is used anywhere
> in this project — the Discogs API was not reachable from the build
> environment, so the market is modelled explicitly instead (see
> [the simulator](#the-simulator-synthetic) and [`simulator.py`](src/crate_economics/simulator.py)).
>
> These results describe **how the forecasters behave on that simulator.** They
> are **not** a claim about the real vinyl market, and should never be read as
> one. Replacing the simulator with the real Discogs API and re-running the
> identical harness is the top item on the [roadmap](ROADMAP.md).
>
> The upside of simulating: because the data-generating process is known, the
> change-point detector can be scored against *ground-truth* repress dates and
> an *oracle* that knows the true latent price can put a floor under the error —
> neither of which is possible with scraped data. The cost is equally real and
> is stated plainly throughout: a simulator only contains the dynamics that were
> put into it.

---

## Why this project exists

It bridges real forecasting experience (ARIMA for cost-of-completion
forecasting at Tata Projects) to a domain with genuinely interesting dynamics —
the collectors' vinyl market — and does the evaluation the way production
forecasting is actually evaluated, rather than the way tutorials do it.

The interesting content is not "a model forecasts prices". It is three
methodological choices that most portfolio forecasting projects get wrong, each
of which is defended below and enforced by tests:

1. **Walk-forward validation, never a random split** — because a random split
   leaks the future into the past on autocorrelated data and inflates accuracy.
2. **MASE as the headline metric** — because the price panel spans two orders of
   magnitude and scale-dependent metrics just report "how well did we forecast
   the expensive records".
3. **Holt-Winters and ARIMA implemented from the maths**, with `statsmodels`
   used only as an independent test oracle — because writing the estimator shows
   you understand it, and importing it doesn't.

---

## Results

<!-- RESULTS_START -->
*Measured with `--quick` (8 releases × 180 weeks, 384 forecasts/model, walk-forward,
seed 20240517), reproduced below. **Synthetic simulator — not real market data.***

**Panel comparison — models ranked on MASE (scale-free; lower is better):**

| model | MAE ($) | RMSE ($) | MAPE % | MASE |
|---|---|---|---|---|
| HoltWinters (damped) | 69.25 | 119.63 | 16.55 | **0.790** |
| ARIMA(1,1,1) | 69.54 | 122.02 | 16.34 | 0.796 |
| MovingAverage(w=8) | 71.19 | 121.86 | 17.11 | 0.814 |
| Naive | 79.14 | 124.23 | 19.67 | 0.921 |
| Drift | 81.71 | 125.87 | 20.41 | 0.942 |
| SeasonalNaive(m=52) | 116.86 | 182.55 | 27.48 | 1.316 |
| *[oracle] calibrated latent* | *61.73* | *101.73* | *14.47* | *0.656* |

Three things worth reading off this table:

- **Holt-Winters wins, ARIMA is a hair behind, and both beat the naive baseline** —
  but only by ~0.13 MASE. On a near-unit-root price series (the simulator's AR(1) has
  φ≈0.97) naive forecasting is genuinely hard to beat, and honest results should show
  that rather than a landslide.
- **SeasonalNaive is the worst model by far (1.316).** Weekly-price series here carry
  no strong 52-week cycle, so keying on one actively hurts. A clean negative result,
  kept.
- **The oracle (0.656) shows the ceiling** — the gap between it and Holt-Winters is the
  part of price movement no causal model can recover from price history alone.

MASE < 1 means the model beats the in-sample seasonal-naive benchmark on the same
series. MAE/RMSE are in dollars and are dominated by the expensive releases, which is
exactly why models are ranked on the scale-free MASE instead — and why "18% RMSE" with
no denominator (as on an earlier version of my résumé) is an ambiguous claim MASE
avoids.

**Change-point detection (repress shocks):** the `--quick` panel is small enough that
it generates *no* repress events, so its detector table is uninformative (0 true
events). The detector evaluation needs the fuller panel — reproduce with
`python -m crate_economics.evaluate --releases 30 --weeks 260 --sweep`, which generates
real repress shocks to detect against.
<!-- RESULTS_END -->

---

## Why walk-forward validation, not a random split

This is the most important decision in the repo.

`train_test_split(shuffle=True)` is the reflex from tabular ML, and on a time
series it is wrong in four separate ways, all of which move reported accuracy in
the flattering direction:

1. **Direct leakage through time.** A random split can put week 200 in train and
   week 199 in test, then ask the model to "predict" week 199 having already
   seen week 200. These prices are ~97% persistent week-to-week (the simulator
   uses an AR(1) with φ = 0.97), so that nearly gives away the answer.
2. **Autocorrelation makes train and test near-duplicates.** The independence
   assumption under "held-out set = unbiased estimate of generalisation error"
   simply does not hold for a persistent series.
3. **It answers the wrong question.** Nobody needs to *interpolate* a record's
   price in March 2021 — that price is known. The only useful question is
   forward: given everything up to today, what is it worth next quarter?
4. **It destroys the shock structure.** Under a random split, post-repress-crash
   weeks land in train while pre-crash weeks land in test, so the model
   "predicts" a crash it has already seen. Repressings become retrospectively
   forecastable — a claim the data cannot support.

**What is done instead:** rolling-origin evaluation. Pick an origin `t`, train
on `y[:t]` only, forecast `h` steps, score against `y[t:t+h]`, advance the
origin, repeat. Every forecast uses only information available at the time. This
is the standard construction (Tashman 2000; Hyndman & Athanasopoulos ch. 5).

This matters enough that leakage is tested three ways
([`tests/test_backtest.py`](tests/test_backtest.py)), the strongest of which
**replaces the entire future of a series with garbage and asserts every earlier
forecast comes out bit-for-bit identical** — which can only hold if no
information flows backwards.

---

## Why MASE is the primary metric

The panel spans roughly $10 to $500 per record. Any dollar-denominated metric
(MAE, RMSE) is dominated by the expensive releases — averaging RMSE across the
panel reports "how well did we forecast the handful of pricey records", not "how
good is the model".

**MASE** (mean absolute scaled error) divides each series' error by that
series' own difficulty — the in-sample error of the naive method on its own
history — so a $500 first pressing and a $12 repress contribute comparably.
Averaging MASE across releases is meaningful; averaging RMSE across releases is
not.

Two more reasons it is the right headline here:

- **It carries a free null hypothesis.** MASE < 1 means the model beats the
  naive benchmark on that series over its own history; MASE > 1 means the
  one-line baseline was better. No other metric here tells you that for free.
- **It removes the "18% RMSE" ambiguity.** A bare "18% RMSE" is only meaningful
  once you say what it was normalised by — series mean? range? in-sample naive
  error? Those normalisations can differ by a factor of several on the *same*
  forecast. MASE states its denominator in its definition, so "MASE 0.82" means
  exactly one thing to everyone who reads it. (This is exactly why a bare
  percentage RMSE on a résumé is worth replacing with a scaled metric.)

One subtlety, handled and tested: a plain-naive MASE ≈ 1 is a *one-step*
statement. Over a 12-week horizon the naive error grows like √h, so this repo
scales by the **52-week** seasonal naive ("the price a year ago") — a fair bar
for a multi-week forecast rather than an impossible one. See
[`tests/test_metrics.py`](tests/test_metrics.py).

All five metrics (MAE, RMSE, MAPE, sMAPE, MASE) are computed and reported; only
the *ranking* uses MASE.

---

## Holt-Winters and ARIMA are hand-implemented, not imported

**The forecasters are written from the recursions in NumPy/SciPy.**
`statsmodels` is installed but used **only in the test suite, as an independent
oracle** — the tests fit the equivalent `statsmodels` model to the same data and
assert agreement. The implementation is the deliverable; the library is the
check on it.

- **Holt-Winters** ([`holt_winters.py`](src/crate_economics/holt_winters.py)):
  additive trend + seasonality with an optional **damped** trend (Gardner &
  McKenzie 1985), smoothing parameters fit by L-BFGS-B from multiple starts.
  The recursions match `statsmodels` fitted values to ~1e-10 given the same
  parameters and initial state.
- **ARIMA / AutoARIMA** ([`arima.py`](src/crate_economics/arima.py)):
  conditional-sum-of-squares estimation, differencing order chosen by a
  hand-implemented **Augmented Dickey-Fuller** test, stationarity/invertibility
  enforced by the **Jones (1980) transformation** (tanh → partial
  autocorrelations → Levinson-Durbin), order selected by **AICc**. Parameter
  recovery is checked against `statsmodels`.

Two real bugs surfaced and were fixed while writing these — both guarded by
tests so they can't silently return:

- **MA sign convention.** The AR and MA sides use opposite lag-polynomial
  conventions; reusing the AR stationarity transform on the MA side put the
  optimiser on a **non-invertible** MA polynomial in 54.7% of random draws,
  where the error recursion is explosive. The fix is a single sign flip
  (`_unconstrained_to_ma`); the test checks polynomial roots directly.
- **ADF lag selection.** Scoring each candidate lag on a different number of
  rows biases AIC toward more lags; it chose 3–9 lags where `statsmodels` chose
  0, off by enough to flip the differencing order. Fixed by scoring all
  candidates on a common sample, bringing the statistic within ~0.18 of
  `statsmodels`.

The CSS residual recursion is also vectorised into an AR filter plus an IIR
filter (`scipy.signal.lfilter`), ~100× faster than the literal loop, and checked
against the literal loop over hundreds of random cases — the difference between a
backtest that runs in minutes and one that runs in hours.

---

## The simulator (synthetic)

**Synthetic. Not real market data.** The simulator
([`simulator.py`](src/crate_economics/simulator.py)) encodes documented features
of the physical-media collectors' market rather than a generic random walk:

| Dynamic | How it's modelled |
|---|---|
| **Scarcity → price** | log(price) linear in log(pressing quantity) |
| **Goldmine condition grades** | M/NM/VG+/VG/G+/G as a multiplicative price ladder (VG+ ≈ ½ NM, VG ≈ ¼) |
| **Ladder steepens with scarcity** | grade discounts compressed for rare records |
| **Repress crashes** | abrupt, permanent, partially-recovered downward level shift |
| **Demand spikes** | the asymmetric mirror — jump, decay, settle above start |
| **Seasonality** | event-driven (Record Store Day, Q4 gifting, January slump), keyed to ISO week, stronger for cheap records |
| **Persistence** | near-unit-root AR(1), φ = 0.97 — which is why naive is hard to beat |
| **Observation noise** | heteroscedastic (illiquid records noisier), clustered after shocks |
| **Sparse mixed-grade trading** | weekly index *recovered* from individual sales by de-conditioning to NM-equivalent |

**Where this is a limitation** (see [ROADMAP.md](ROADMAP.md) for the full list):
a simulator only contains the dynamics that were put into it, so a model that
does well here has shown it handles *those* dynamics and nothing more — treat
every result as a **lower bound** on the difficulty of the real problem. The
parameters are plausible magnitudes, not values fitted to data. And the
change-point detector's threshold was tuned on this same simulator, which is
optimistic by construction.

---

## Real data — a reality check on the simulator's core assumption

The simulator's central claim is that **price scales with scarcity**:
`log10(price) = 4.05 − 0.55·log10(quantity)`. That slope of 0.55 was a judgement
call. `scripts/pull_real_prices.py` pulls **live Discogs data** — real marketplace
prices plus owner counts as a scarcity proxy — and fits the same relationship on
reality.

**Measured on 30 real releases** (Radiohead to Coltrane to Burial; prices
$5.29–$80.54, a 15× spread):

```
fit:  log10(price) = 1.91 + (-0.12)·log10(owners)
real scarcity slope   -0.124        (simulator assumes ~ -0.55)
correlation r         -0.165
```

**This is a genuine finding, and it corrects the model.** The *direction* holds —
rarer records (fewer owners) do cost more — which validates the simulator's
qualitative structure. But the *magnitude is far weaker* than assumed (−0.12 vs
−0.55) and the correlation is weak (r ≈ −0.17). In other words, **the simulator
overstates how cleanly scarcity drives price.** In the real market, owner count
explains only a sliver of the price variation; desirability, hype, and genre —
the simulator's small "noise" term — dominate far more than modelled.

Two honest caveats on the finding itself: (1) `owners` conflates *popularity* with
*scarcity* (Frank Ocean's *Blonde* has 34k owners and still costs $68), so it's an
imperfect proxy — pressing quantity would be cleaner; (2) this is a single
cross-section. But the headline stands: **real price-vs-scarcity is noisier and
flatter than the simulator assumes, and the scarcity coefficient should be
recalibrated down.**

The same script is the **ingestion entry point** for real forecasting: each run
appends a snapshot to `data/price_snapshots.jsonl`, so running it weekly (cron)
accumulates the real price history the forecasting models currently only see in
simulation. Reproduce with `python scripts/pull_real_prices.py` (needs Discogs
credentials in `.env`). *Real market data — not synthetic.*

---

## Install and run

```bash
git clone https://github.com/saurabhsingh3012/crate-economics.git
cd crate-economics
pip install -e .            # numpy, pandas, scipy only

# full evaluation (synthetic data), parallel over releases
python -m crate_economics.evaluate --jobs 8

# fast profile — the same code path on a small panel; this is what CI runs
python -m crate_economics.evaluate --quick

# add the change-point threshold sweep
python -m crate_economics.evaluate --jobs 8 --sweep
```

For the test suite (adds `statsmodels` as the oracle and `ruff`):

```bash
pip install -e ".[dev]"
pytest -q            # 171 tests
ruff check src tests
```

---

## What the code is

| Module | Responsibility |
|---|---|
| [`simulator.py`](src/crate_economics/simulator.py) | **synthetic** market: releases, transactions, recovered price index, ground-truth events |
| [`base.py`](src/crate_economics/base.py) | the `Forecaster` interface every model implements |
| [`baselines.py`](src/crate_economics/baselines.py) | naive, seasonal-naive, moving-average, drift |
| [`holt_winters.py`](src/crate_economics/holt_winters.py) | hand-rolled Holt-Winters with damped trend |
| [`arima.py`](src/crate_economics/arima.py) | hand-rolled ARIMA/AutoARIMA, ADF test, Jones transform |
| [`transforms.py`](src/crate_economics/transforms.py) | `LogTarget` wrapper (models fit on log prices) |
| [`metrics.py`](src/crate_economics/metrics.py) | MAE/RMSE/MAPE/sMAPE/MASE |
| [`backtest.py`](src/crate_economics/backtest.py) | rolling-origin (walk-forward) harness |
| [`changepoint.py`](src/crate_economics/changepoint.py) | repress detection + scoring vs ground truth |
| [`evaluate.py`](src/crate_economics/evaluate.py) | entry point: simulate → backtest → print tables |

---

## Reproducing the numbers

The results above come from:

```bash
python -m crate_economics.evaluate --releases 40 --weeks 260 --step 6 \
    --seed 20240517 --jobs 8 --sweep
```

on a synthetic panel of 40 releases × 260 weeks (seed 20240517), Python 3.10,
numpy 1.26 / pandas 2.2 / scipy 1.15. The full captured console output is in
[`results/evaluation.txt`](results/evaluation.txt) — the tables in this README
are pasted from that file, not typed by hand.

The run is deterministic under the seed. The default profile
(`python -m crate_economics.evaluate`) uses a larger 120-release panel with
`step=4`; the smaller panel above was used for the published tables so the whole
walk-forward benchmark — every model refit at every origin — finishes in a few
minutes on one machine. Nothing about the methodology changes with panel size.
CI re-runs the `--quick` profile on every commit to prove the entry point still
produces a table.

---

## License

[MIT](LICENSE) © 2026 Saurabh Singh

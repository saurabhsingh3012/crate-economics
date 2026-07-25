# Roadmap

The forecasting accuracy numbers in this repo are measured on a synthetic market
simulator, not on real vinyl sales. A live Discogs pull already tests the
simulator's central assumption against reality (see below), and the single
biggest remaining item is connecting the full forecasting harness to that real
feed. Until that lands, every accuracy number describes the *simulator*, not the
market.

This document is candid about what is not done and what is known to be weak. A
roadmap that only lists nice-to-haves is marketing; this one leads with the
limitations that would matter in review.

---

## Status today

| Component | State |
|---|---|
| Market simulator (synthetic) | done, documented, tested for determinism |
| Baselines (naive, seasonal-naive, MA, drift) | done |
| Holt-Winters (hand-rolled, damped, optional seasonal) | done, checked against statsmodels to ~1e-10 |
| ARIMA + AutoARIMA (hand-rolled CSS, ADF, Jones transform) | done, parameters checked against statsmodels |
| Walk-forward backtest harness | done, leakage-tested three ways |
| Metrics (MAE/RMSE/MAPE/sMAPE/MASE) | done, checked against hand arithmetic |
| Change-point detection + scoring vs ground truth | done, recall-oriented (see below) |
| Evaluation entry point + comparison tables | done, run in CI on every commit |
| **Real data ingestion** | **started: reality check done; forecasting still on the simulator** |

---

## Real data (started)

- [x] Discogs price client (`src/crate_economics/discogs.py`): real prices, owner
      counts (scarcity), have/want (demand), rate-limited
- [x] Real cross-section pulled (30 releases): the simulator's scarcity-to-price
      slope of ~-0.55 is too strong. Real slope -0.12, r -0.17. Direction holds,
      magnitude and tightness do not. Recalibrate the scarcity coefficient down.
- [x] `scripts/pull_real_prices.py` doubles as the weekly ingestion poller
      (appends to `data/price_snapshots.jsonl`)
- [x] Tests for the fit + observation mapper (network-free)

## Next

## Tier 1: the gap that changes what the numbers mean

### 1. Replace the simulator with real transaction data

Everything else is second order next to this. The natural sources are the
Discogs marketplace API (release metadata, historical sales via the price
suggestions endpoint) and Popsike-style auction archives. The blocker in the
build environment was purely network access, not design.

What this unlocks, and what it will cost:

- The results become claims about the market, not about a model I wrote. That is
  the whole reason for doing it.
- The oracle floor and the ground-truth change-point labels disappear. They
  exist only because the simulator knows its own latent price and repress dates.
  On real data, detector evaluation needs hand-labelled repressings (Discogs
  actually records reissue dates in the release history, which is a promising
  weak label) and the "oracle" is simply gone.
- New dynamics will appear that no model here has seen: bootlegs, counterfeit
  pressings, condition-grade inflation by sellers, marketplace fee changes,
  cross-listing between platforms. The simulator results are best read as a
  *lower bound* on how hard the real problem is.

Until this is done, read every table in the README as "on the simulator".

### 2. Re-run the whole benchmark on the real panel and publish the delta

The interesting artefact is not "ARIMA beat naive on my simulator". It is
"here is how the same models, evaluated the same way, do on the simulator versus
the real market, and here is where the gap is largest". That comparison is the
research contribution and it is only possible because the harness is already
data-source-agnostic.

---

## Tier 2: known weaknesses in what exists

### 3. Seasonal Holt-Winters at m=52 is over-parameterised

52 seasonal states estimated from a 156-week window is roughly three
observations per state. The results table already shows the seasonal variant is
not reliably better than the non-seasonal damped one, which is the
over-parameterisation showing up, reported rather than hidden. The standard fix
is a small number of **Fourier harmonics** (say 3–4 sine/cosine pairs) instead
of full weekly dummies, which captures the annual shape with ~8 parameters
instead of 52. This is the highest-value modelling change in the repo.

### 4. ARIMA uses conditional sum of squares, not exact MLE

CSS conditions on the first `p` observations and treats the first `q` errors as
zero. It is fast enough to refit thousands of times in a backtest, which is why
it was chosen, but it carries a small bias that is worst on short windows and
near-unit-root series, which is exactly this data. Exact MLE via a Kalman filter
would remove the bias at 5–20x the cost. The right move is to implement the
state-space form and measure whether the bias actually changes the model
ranking; my expectation is that it does not, but that is a claim to test, not
assume.

### 5. The change-point detector trades precision for recall

Measured on the simulator, the windowed detector recovers essentially every
injected repressing (high recall) but fires on a lot of random-walk excursions
too (modest precision). The cause is understood and pinned in the tests: the
windowed t-statistic standardises by the variance *inside* each window, which
badly understates the variance of the difference in window means when the series
is near-unit-root (AR φ = 0.97 here). Two fixes worth trying:

- Standardise by an estimate of the *long-run* variance (Newey-West), which
  accounts for the autocorrelation instead of ignoring it.
- Compare against a random-walk null by permutation rather than a Gaussian-iid
  null.

For now the detector is a screen: it narrows 260 weeks to a handful of
candidates a human would confirm, not a finished classifier.

### 6. The detector's default threshold was tuned on the same data it is scored on

`penalty_mult=3.0` and the windowed threshold were chosen by sweeping on the
simulator and then reported on the simulator. That is optimistic by
construction. On real data the threshold has to be set on a held-out period, and
the sweep in the evaluation output (`--sweep`) is there to make the sensitivity
visible rather than buried.

### 7. Point forecasts only, no intervals

Every model emits a point forecast. For a collector deciding whether to buy, a
**prediction interval** is more useful than a point ("likely $180–$260" beats
"$215"). Holt-Winters and ARIMA both have analytic forecast-variance formulas
that are not yet wired up; the CSS residual variance is already computed and
mostly unused. Adding calibrated intervals and scoring them (pinball loss,
empirical coverage) is a natural next deliverable and a stronger one than
another point-forecast model.

---

## Tier 3: extensions once real data exists

### 8. Cross-sectional / hierarchical structure

Right now every release is forecast independently. But releases share structure:
an artist's whole catalogue re-rates when they die; a genre moves together; a
label's reissue programme is correlated across titles. A hierarchical or
panel model that pools information across releases should beat per-series models,
especially for thinly-traded records where a single series carries little
signal. This is where the "panel" in `MarketPanel` would start to earn its name.

### 9. Shock-aware forecasting

The change-point detector and the forecasters currently do not talk to each
other. They should: a forecaster that knows a repressing just landed should
re-level immediately instead of treating the crash as a giant outlier and
bleeding error for months (the failure mode the `Drift` baseline demonstrates
on purpose). Intervention models (ARIMA with a step regressor at the detected
break) are the classical route.

### 10. Leading indicators

Prices are near a random walk, which is why naive is hard to beat. The way past
that ceiling is exogenous signal that *leads* price: Discogs "want" counts,
marketplace listing counts, streaming or chart movements, announced reissues.
Whether any of these has predictive content is an empirical question the harness
is set up to answer the moment the data is connected.

---

## Non-goals

- **A live trading or valuation service.** This is a forecasting *study*, not a
  product that tells anyone what to pay for a record.
- **Beating naive at any cost.** On a near-random-walk series, honestly
  reporting "the one-line baseline is hard to beat and here is by how much" is a
  more valuable result than a fragile model tuned to edge it out on one
  simulator seed.
- **Deep learning.** With this much data per series and this little signal over
  naive, an LSTM or a transformer would overfit and add nothing but training
  cost. If real data with real exogenous features changes that calculus, it
  goes in Tier 3, not before.

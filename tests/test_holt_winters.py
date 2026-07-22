"""Holt-Winters, with statsmodels as an independent oracle.

The key test is `test_recursions_match_statsmodels_exactly`: with the same
smoothing parameters and the same initial state, the hand-written recursions
must reproduce statsmodels' fitted values to floating-point precision. That is
a much stronger statement than "the forecasts look reasonable", and it is the
justification for shipping a hand-rolled implementation at all.
"""

from __future__ import annotations

import numpy as np
import pytest

from crate_economics.holt_winters import HoltWinters, _run, _seasonal_init

pytest.importorskip("statsmodels", reason="oracle library")


def _seasonal_series(n=120, m=12, slope=0.3, amp=2.0, noise=0.2, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return 10 + slope * t + amp * np.sin(2 * np.pi * t / m) + rng.normal(0, noise, n)


# ---------------------------------------------------------------------------
# Oracle comparison
# ---------------------------------------------------------------------------


def test_recursions_match_statsmodels_exactly():
    """Same parameters, same initial state, same fitted values."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    m = 4
    y = _seasonal_series(n=40, m=m, slope=0.3, amp=2.0, noise=0.2, seed=3)
    alpha, beta, gamma, phi = 0.4, 0.1, 0.2, 0.9
    level0, trend0 = 10.0, 0.3
    season0 = np.array([0.5, 1.0, -0.5, -1.0])

    ours, _, _, _ = _run(
        y,
        alpha,
        beta,
        gamma,
        phi,
        m,
        seasonal=True,
        trend=True,
        level0=level0,
        trend0=trend0,
        season0=season0.copy(),
    )
    theirs = (
        ExponentialSmoothing(
            y,
            trend="add",
            damped_trend=True,
            seasonal="add",
            seasonal_periods=m,
            initialization_method="known",
            initial_level=level0,
            initial_trend=trend0,
            initial_seasonal=season0,
        )
        .fit(
            smoothing_level=alpha,
            smoothing_trend=beta,
            smoothing_seasonal=gamma,
            damping_trend=phi,
            optimized=False,
        )
        .fittedvalues
    )
    np.testing.assert_allclose(ours, theirs, rtol=1e-10, atol=1e-10)


def test_non_seasonal_recursions_match_statsmodels():
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = _seasonal_series(n=60, m=12, amp=0.0, seed=5)
    alpha, beta, phi = 0.5, 0.2, 0.85
    ours, _, _, _ = _run(
        y,
        alpha,
        beta,
        0.0,
        phi,
        1,
        seasonal=False,
        trend=True,
        level0=float(y[0]),
        trend0=float(y[1] - y[0]),
        season0=np.zeros(1),
    )
    theirs = (
        ExponentialSmoothing(
            y,
            trend="add",
            damped_trend=True,
            seasonal=None,
            initialization_method="known",
            initial_level=float(y[0]),
            initial_trend=float(y[1] - y[0]),
        )
        .fit(smoothing_level=alpha, smoothing_trend=beta, damping_trend=phi, optimized=False)
        .fittedvalues
    )
    np.testing.assert_allclose(ours, theirs, rtol=1e-10, atol=1e-10)


def test_fitted_model_beats_statsmodels_with_a_comparable_initialisation():
    """Like-for-like: both sides use a fixed, non-optimised initial state.

    statsmodels' ``legacy-heuristic`` is the closest match to this
    implementation's classical-decomposition initialisation. On the same series
    our optimiser reaches a lower SSE.
    """
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = _seasonal_series(n=120, m=12, seed=8)
    ours = HoltWinters(season_length=12, seasonal=True, trend=True, damped=True).fit(y)
    theirs = ExponentialSmoothing(
        y,
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=12,
        initialization_method="legacy-heuristic",
    ).fit()
    assert ours.sse_ < float(np.sum((y - theirs.fittedvalues) ** 2))


def test_estimated_initial_states_would_fit_better_and_we_do_not_do_that():
    """Pins a known limitation instead of leaving it for a reader to discover.

    statsmodels' ``initialization_method="estimated"`` optimises the initial
    level, trend and all m seasonal states jointly with the smoothing
    parameters -- 14 extra free parameters at m=12. It therefore reaches a much
    lower in-sample SSE (here roughly 5 against our 39).

    That is a fair description of the gap, not a bug: lower in-sample SSE from
    14 extra parameters fitted on 120 points is exactly the kind of thing that
    need not survive to out-of-sample accuracy, and the walk-forward backtest
    is what would settle it. Estimating the initial states is on the roadmap;
    until it is measured, the limitation is recorded here.
    """
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = _seasonal_series(n=120, m=12, seed=8)
    ours = HoltWinters(season_length=12, seasonal=True, trend=True, damped=True).fit(y)
    theirs = ExponentialSmoothing(
        y,
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=12,
        initialization_method="estimated",
    ).fit()
    assert float(np.sum((y - theirs.fittedvalues) ** 2)) < ours.sse_


# ---------------------------------------------------------------------------
# Damping -- the reason the model is hand-rolled
# ---------------------------------------------------------------------------


def test_damped_trend_reaches_its_closed_form_limit():
    """The h-step trend term is a geometric sum converging to phi/(1-phi) * b_T.

    Parameters are fixed rather than fitted so the limit is exact. With a
    *fitted* phi the optimiser often lands near its upper bound of 0.999, where
    the geometric sum needs thousands of steps to converge and this assertion
    would be about the horizon rather than the maths.
    """
    y = _seasonal_series(n=100, m=12, slope=0.5, amp=0.0, seed=9)
    m = HoltWinters(seasonal=False, trend=True, damped=True, params=(0.4, 0.1, 0.0, 0.9)).fit(y)
    fc = m.predict(400)
    limit = m._level + (0.9 / (1.0 - 0.9)) * m._trend
    assert fc[-1] == pytest.approx(limit, rel=1e-6)


def test_damped_trend_flattens_out_instead_of_running_away():
    """With a fitted phi, the forecast increments must shrink with horizon.

    This is the property that matters on this data: an undamped linear trend
    extrapolated a year past a repress crash produces absurd prices.
    """
    y = _seasonal_series(n=100, m=12, slope=0.5, amp=0.0, seed=9)
    fc = HoltWinters(seasonal=False, trend=True, damped=True).fit(y).predict(400)
    steps = np.diff(fc)
    assert abs(steps[-1]) < abs(steps[0])
    assert np.all(np.diff(np.abs(steps)) <= 1e-12)


def test_undamped_trend_is_linear():
    y = _seasonal_series(n=100, m=12, slope=0.5, amp=0.0, seed=10)
    fc = HoltWinters(seasonal=False, trend=True, damped=False).fit(y).predict(50)
    steps = np.diff(fc)
    np.testing.assert_allclose(steps, np.full(49, steps[0]), rtol=1e-9)


def test_level_only_model_is_flat():
    y = _seasonal_series(n=80, m=12, slope=0.4, seed=11)
    fc = HoltWinters(seasonal=False, trend=False, damped=False).fit(y).predict(20)
    np.testing.assert_allclose(fc, np.full(20, fc[0]), rtol=1e-12)


# ---------------------------------------------------------------------------
# Seasonality
# ---------------------------------------------------------------------------


def test_seasonal_forecast_repeats_with_the_right_period():
    y = _seasonal_series(n=144, m=12, slope=0.0, amp=3.0, noise=0.01, seed=12)
    fc = (
        HoltWinters(season_length=12, seasonal=True, trend=True, damped=True).fit(y).predict(36)
    )
    np.testing.assert_allclose(
        fc[:12] - fc[:12].mean(), fc[12:24] - fc[12:24].mean(), atol=0.25
    )


def test_seasonal_model_beats_non_seasonal_on_strongly_seasonal_data():
    """If this fails the seasonal component is not doing anything."""
    m = 12
    y = _seasonal_series(n=180, m=m, slope=0.05, amp=5.0, noise=0.2, seed=13)
    train, test = y[:150], y[150:]
    seas = HoltWinters(season_length=m, seasonal=True).fit(train).predict(30)
    flat = HoltWinters(season_length=m, seasonal=False).fit(train).predict(30)
    assert np.mean(np.abs(test - seas)) < np.mean(np.abs(test - flat))


def test_seasonal_init_centres_the_indices():
    """Seasonal indices must carry no level, or they contaminate the level state."""
    y = _seasonal_series(n=48, m=12, seed=14)
    _, _, seasonal = _seasonal_init(y, 12)
    assert seasonal.mean() == pytest.approx(0.0, abs=1e-12)
    assert seasonal.size == 12


def test_seasonal_model_requires_two_full_seasons():
    """Silently degrading to a non-seasonal fit would make the results table a lie."""
    y = _seasonal_series(n=60, m=52, seed=15)
    with pytest.raises(ValueError, match="needs >= 104"):
        HoltWinters(season_length=52, seasonal=True).fit(y)


# ---------------------------------------------------------------------------
# Fitting mechanics
# ---------------------------------------------------------------------------


def test_optimised_parameters_stay_in_bounds():
    y = _seasonal_series(n=150, m=12, seed=16)
    m = HoltWinters(season_length=12, seasonal=True, trend=True, damped=True).fit(y)
    assert 0.0 < m.alpha_ < 1.0
    assert 0.0 <= m.beta_ < 1.0
    assert 0.0 <= m.gamma_ < 1.0
    assert 0.60 <= m.phi_ <= 0.999


def test_fixed_parameters_are_honoured():
    y = _seasonal_series(n=100, m=12, seed=17)
    m = HoltWinters(season_length=12, params=(0.3, 0.05, 0.1, 0.9)).fit(y)
    assert (m.alpha_, m.beta_, m.gamma_, m.phi_) == (0.3, 0.05, 0.1, 0.9)


def test_optimiser_beats_an_arbitrary_fixed_parameterisation():
    y = _seasonal_series(n=150, m=12, seed=18)
    fitted = HoltWinters(season_length=12).fit(y)
    fixed = HoltWinters(season_length=12, params=(0.9, 0.9, 0.9, 0.99)).fit(y)
    assert fitted.sse_ < fixed.sse_


def test_damping_without_trend_is_rejected():
    with pytest.raises(ValueError, match="damping applies to the trend"):
        HoltWinters(trend=False, damped=True)


def test_nan_input_is_rejected_at_fit_time():
    y = _seasonal_series(n=100, m=12, seed=19)
    y[10] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        HoltWinters(season_length=12).fit(y)

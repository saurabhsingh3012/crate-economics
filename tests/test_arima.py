"""ARIMA internals, with statsmodels as an independent oracle.

The division of labour: the implementation in `crate_economics.arima` is the
deliverable, and statsmodels is the check on it. Where a statsmodels
equivalent exists it is fitted to the same data and the parameters are required
to agree; where one does not (the Jones transform, the fast CSS path) the
property being relied on is tested directly.
"""

from __future__ import annotations

import numpy as np
import pytest

from crate_economics.arima import (
    ARIMA,
    AutoARIMA,
    _css_residuals,
    _css_residuals_reference,
    _integrate,
    _unconstrained_to_ar,
    _unconstrained_to_ma,
    adf_test,
    pacf_to_ar,
    select_d,
)

statsmodels = pytest.importorskip("statsmodels", reason="oracle library")


def _arma11(n=500, phi=0.6, theta=0.4, seed=7, sigma=1.0):
    """Simulate ARMA(1,1) in the ``+theta`` convention, with burn-in."""
    rng = np.random.default_rng(seed)
    burn = 200
    e = rng.normal(0, sigma, n + burn)
    z = np.zeros(n + burn)
    for t in range(1, n + burn):
        z[t] = phi * z[t - 1] + e[t] + theta * e[t - 1]
    return z[burn:]


# ---------------------------------------------------------------------------
# Jones transformation
# ---------------------------------------------------------------------------


def _roots_outside_unit_circle(poly_coeffs_ascending: np.ndarray) -> bool:
    """True if every root of the polynomial (given ascending in B) is outside."""
    r = np.roots(poly_coeffs_ascending[::-1])
    return bool(r.size == 0 or np.all(np.abs(r) > 1.0))


@pytest.mark.parametrize("p", [1, 2, 3, 4])
def test_ar_transform_is_always_stationary(p):
    """Every point the optimiser can reach must be a valid stationary model."""
    rng = np.random.default_rng(0)
    for _ in range(500):
        phi = _unconstrained_to_ar(rng.normal(scale=2.0, size=p))
        # AR polynomial is 1 - phi_1 B - ... - phi_p B^p
        assert _roots_outside_unit_circle(np.concatenate([[1.0], -phi]))


@pytest.mark.parametrize("q", [1, 2, 3, 4])
def test_ma_transform_is_invertible(q):
    """The sign flip in `_unconstrained_to_ma` is what makes this pass.

    Without it, over half of these draws land on a non-invertible MA
    polynomial, the CSS error recursion becomes explosive, and the optimiser is
    searching the wrong set. See `_unconstrained_to_ma` for the derivation.
    """
    rng = np.random.default_rng(1)
    for _ in range(500):
        theta = _unconstrained_to_ma(rng.normal(scale=2.0, size=q))
        # MA polynomial is 1 + theta_1 B + ... + theta_q B^q
        assert _roots_outside_unit_circle(np.concatenate([[1.0], theta]))


@pytest.mark.parametrize("q", [2, 3, 4])
def test_unsigned_transform_would_have_been_wrong(q):
    """Documents the bug this guards against, so the sign is never 'tidied up'."""
    rng = np.random.default_rng(2)
    bad = sum(
        not _roots_outside_unit_circle(
            np.concatenate([[1.0], _unconstrained_to_ar(rng.normal(scale=2.0, size=q))])
        )
        for _ in range(500)
    )
    assert bad > 100, "expected the un-negated transform to be non-invertible often"


def test_pacf_to_ar_matches_levinson_durbin_by_hand_at_order_2():
    """phi_1 = k_1(1 - k_2), phi_2 = k_2."""
    k = np.array([0.5, -0.3])
    phi = pacf_to_ar(k)
    assert phi[0] == pytest.approx(0.5 * (1 - (-0.3)))
    assert phi[1] == pytest.approx(-0.3)


# ---------------------------------------------------------------------------
# Fast CSS path vs the reference recursion
# ---------------------------------------------------------------------------


def test_fast_css_matches_the_reference_recursion():
    """The optimisation must not change a single residual.

    `_css_residuals` replaces an interpreted loop with an AR filter plus an IIR
    filter. That is a ~100x speedup and exactly the kind of change that
    silently alters results, so it is checked against the literal transcription
    over random orders and random parameters.
    """
    rng = np.random.default_rng(3)
    for _ in range(300):
        p, q = int(rng.integers(0, 4)), int(rng.integers(0, 4))
        z = rng.normal(size=int(rng.integers(20, 260)))
        phi = _unconstrained_to_ar(rng.normal(scale=1.5, size=p))
        theta = _unconstrained_to_ma(rng.normal(scale=1.5, size=q))
        mu = float(rng.normal())
        ref = _css_residuals_reference(z, mu, phi, theta)
        fast = _css_residuals(z, mu, phi, theta)
        assert ref.shape == fast.shape
        np.testing.assert_allclose(fast, ref, rtol=1e-7, atol=1e-8)


def test_css_residuals_of_a_pure_ar_are_the_ar_prediction_errors():
    """Hand-checkable case: AR(1), no MA, no mean."""
    z = np.array([1.0, 2.0, 3.0, 5.0])
    phi = np.array([0.5])
    got = _css_residuals(z, 0.0, phi, np.zeros(0))
    # e_1 = 2 - 0.5*1 = 1.5 ; e_2 = 3 - 0.5*2 = 2.0 ; e_3 = 5 - 0.5*3 = 3.5
    np.testing.assert_allclose(got, [1.5, 2.0, 3.5])


# ---------------------------------------------------------------------------
# Differencing / integration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d", [1, 2])
def test_integrate_inverts_differencing(d):
    rng = np.random.default_rng(4)
    y = np.cumsum(rng.normal(size=60)) + 100.0
    z = y.copy()
    for _ in range(d):
        z = np.diff(z)
    # "forecast" the values that actually follow, then integrate them back
    full = y.copy()
    head, tail = full[:50], full[50:]
    z_head = head.copy()
    for _ in range(d):
        z_head = np.diff(z_head)
    z_full = full.copy()
    for _ in range(d):
        z_full = np.diff(z_full)
    fc_diff = z_full[len(z_head) :]
    np.testing.assert_allclose(_integrate(fc_diff, head, d), tail, atol=1e-9)


# ---------------------------------------------------------------------------
# ADF test
# ---------------------------------------------------------------------------


def test_adf_calls_a_random_walk_non_stationary():
    rng = np.random.default_rng(5)
    rejects = sum(adf_test(np.cumsum(rng.normal(size=300))).stationary for _ in range(40))
    # A 5% test on true unit roots should reject rarely.
    assert rejects <= 6


def test_adf_calls_a_mean_reverting_series_stationary():
    rng = np.random.default_rng(6)
    hits = 0
    for _ in range(40):
        y = np.zeros(300)
        e = rng.normal(size=300)
        for t in range(1, 300):
            y[t] = 0.5 * y[t - 1] + e[t]
        hits += adf_test(y).stationary
    assert hits >= 36


def test_adf_agrees_with_statsmodels():
    """Statistic and selected lag order both track statsmodels closely.

    The tolerance here is tight on purpose. It was loose enough to pass while
    lag selection was comparing AIC across different sample sizes, which made
    this implementation choose k = 3, 9, 4 where statsmodels chose 0. Holding
    the selection sample fixed (see `adf_test`) closed the gap from ~1.4 to
    ~0.18 in the statistic.
    """
    from statsmodels.tsa.stattools import adfuller

    rng = np.random.default_rng(8)
    worst = 0.0
    disagreements = 0
    for _ in range(40):
        y = np.cumsum(rng.normal(size=250))
        ours = adf_test(y)
        theirs = adfuller(y, regression="c", autolag="AIC")
        worst = max(worst, abs(ours.statistic - theirs[0]))
        disagreements += ours.stationary != (theirs[1] < 0.05)
    assert worst < 0.25
    # Borderline series can land either side of the 5% line; more than a couple
    # would mean the critical values or the statistic are wrong.
    assert disagreements <= 2


def test_adf_lag_selection_matches_statsmodels_on_random_walks():
    """The regression that catches the sample-size bug directly."""
    from statsmodels.tsa.stattools import adfuller

    rng = np.random.default_rng(88)
    same = 0
    for _ in range(25):
        y = np.cumsum(rng.normal(size=250))
        same += adf_test(y).n_lags == adfuller(y, regression="c", autolag="AIC")[2]
    assert same >= 20


def test_select_d_returns_one_for_a_random_walk():
    rng = np.random.default_rng(9)
    assert select_d(np.cumsum(rng.normal(size=400))) == 1


def test_select_d_returns_zero_for_a_stationary_series():
    rng = np.random.default_rng(10)
    y = np.zeros(400)
    e = rng.normal(size=400)
    for t in range(1, 400):
        y[t] = 0.4 * y[t - 1] + e[t]
    assert select_d(y) == 0


def test_adf_rejects_a_series_that_is_too_short():
    with pytest.raises(ValueError, match="at least 12"):
        adf_test(np.arange(8.0))


# ---------------------------------------------------------------------------
# Parameter recovery, against statsmodels
# ---------------------------------------------------------------------------


def test_arma11_parameters_agree_with_statsmodels():
    """Independent check on the whole estimator: transform, CSS, optimiser."""
    from statsmodels.tsa.arima.model import ARIMA as SM

    z = _arma11(n=500, phi=0.6, theta=0.4, seed=7)
    ours = ARIMA((1, 0, 1), with_mean=True).fit(z)
    theirs = SM(z, order=(1, 0, 1), trend="c").fit(method="statespace")
    sm = dict(zip(theirs.param_names, theirs.params))

    assert ours.phi_[0] == pytest.approx(sm["ar.L1"], abs=0.05)
    assert ours.theta_[0] == pytest.approx(sm["ma.L1"], abs=0.05)
    assert ours.sigma2_ == pytest.approx(sm["sigma2"], rel=0.1)


def test_arma11_recovers_the_true_parameters():
    z = _arma11(n=2000, phi=0.6, theta=0.4, seed=17)
    ours = ARIMA((1, 0, 1), with_mean=True).fit(z)
    assert ours.phi_[0] == pytest.approx(0.6, abs=0.08)
    assert ours.theta_[0] == pytest.approx(0.4, abs=0.08)


def test_ar1_parameter_recovery():
    rng = np.random.default_rng(23)
    y = np.zeros(1500)
    e = rng.normal(size=1500)
    for t in range(1, 1500):
        y[t] = 0.75 * y[t - 1] + e[t]
    assert ARIMA((1, 0, 0), with_mean=True).fit(y).phi_[0] == pytest.approx(0.75, abs=0.05)


def test_ma1_parameter_recovery():
    rng = np.random.default_rng(24)
    e = rng.normal(size=2000)
    y = e[1:] + 0.6 * e[:-1]
    assert ARIMA((0, 0, 1), with_mean=True).fit(y).theta_[0] == pytest.approx(0.6, abs=0.08)


# ---------------------------------------------------------------------------
# Forecasting behaviour
# ---------------------------------------------------------------------------


def test_arima_010_forecast_is_the_last_value():
    """ARIMA(0,1,0) without a mean is exactly the naive forecast."""
    rng = np.random.default_rng(11)
    y = np.cumsum(rng.normal(size=200)) + 100
    fc = ARIMA((0, 1, 0), with_mean=False).fit(y).predict(5)
    np.testing.assert_allclose(fc, np.full(5, y[-1]), atol=1e-8)


def test_stationary_ar1_forecast_decays_toward_the_mean():
    rng = np.random.default_rng(12)
    y = np.zeros(500)
    e = rng.normal(size=500)
    for t in range(1, 500):
        y[t] = 10.0 + 0.7 * (y[t - 1] - 10.0) + e[t]
    fc = ARIMA((1, 0, 0), with_mean=True).fit(y).predict(60)
    assert abs(fc[-1] - 10.0) < abs(fc[0] - 10.0)
    assert fc[-1] == pytest.approx(10.0, abs=0.6)


def test_forecast_shape_and_finiteness():
    z = _arma11(n=300, seed=13)
    fc = ARIMA((2, 1, 1)).fit(z).predict(12)
    assert fc.shape == (12,)
    assert np.isfinite(fc).all()


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError, match="call fit"):
        ARIMA((1, 1, 1)).predict(3)


def test_series_too_short_for_the_order_raises():
    with pytest.raises(ValueError, match="too short"):
        ARIMA((3, 1, 3)).fit(np.arange(8.0))


# ---------------------------------------------------------------------------
# AutoARIMA
# ---------------------------------------------------------------------------


def test_autoarima_selects_a_sensible_order_on_a_known_arma():
    z = _arma11(n=800, phi=0.6, theta=0.4, seed=19)
    m = AutoARIMA(max_p=3, max_q=3).fit(z)
    p, d, q = m.selected_order_
    assert d == 0
    assert p + q >= 1
    assert m.predict(10).shape == (10,)


def test_autoarima_differences_a_random_walk():
    rng = np.random.default_rng(20)
    y = np.cumsum(rng.normal(size=400)) + 500
    assert AutoARIMA(max_p=2, max_q=2).fit(y).selected_order_[1] == 1


def test_autoarima_is_deterministic():
    """Exhaustive search rather than stepwise, precisely so this holds."""
    z = _arma11(n=400, seed=21)
    a = AutoARIMA(max_p=2, max_q=2).fit(z)
    b = AutoARIMA(max_p=2, max_q=2).fit(z)
    assert a.selected_order_ == b.selected_order_
    np.testing.assert_allclose(a.predict(8), b.predict(8))

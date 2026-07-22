"""ARIMA(p, d, q), implemented from scratch in NumPy/SciPy.

Scope: non-seasonal ARIMA with a constant, estimated by conditional sum of
squares (CSS), with unconstrained optimisation via the Jones (1980)
transformation, order selection by AICc, and differencing order chosen by an
Augmented Dickey-Fuller test that is also implemented here.

Why hand-rolled
---------------
Same reasoning as `holt_winters`: statsmodels is used in the tests as an
independent oracle (`tests/test_arima.py` checks parameter recovery against
`statsmodels.tsa.arima.model.ARIMA` fitted with ``method="css"`` on the same
data), and the implementation is the deliverable. Writing the estimator out is
also the only way to be specific about the three choices below, each of which
changes the numbers and each of which an interviewer can reasonably ask about.

Choice 1 -- CSS rather than exact MLE
-------------------------------------
The exact Gaussian likelihood for an ARMA model requires either a Kalman filter
or the Cholesky factor of the n x n autocovariance matrix. CSS instead
conditions on the first ``p`` observations and treats the first ``q`` errors as
zero, then minimises the sum of squared one-step errors.

The cost is a small bias, worst when the sample is short or a root sits near
the unit circle. The benefit is that it is a few dozen lines, it is fast enough
to refit at every origin of a walk-forward backtest over a whole panel
(thousands of fits per run), and it is the estimator the backtest can actually
afford. Given training windows of 156+ observations here, the bias is second
order relative to the model-selection noise. This is stated as a limitation in
ROADMAP.md rather than glossed over.

Choice 2 -- Jones transformation instead of constrained optimisation
--------------------------------------------------------------------
A raw parameterisation in the AR coefficients requires the polynomial roots to
sit outside the unit circle for stationarity, which is an awkward non-convex
constraint that box bounds cannot express. The standard trick (Jones 1980) is
to optimise in an unconstrained space, squash to partial autocorrelations with
tanh, and map those to AR coefficients with the Levinson-Durbin recursion --
which is a bijection onto exactly the stationary region. The optimiser then
runs unconstrained and every point it visits is a valid model. The MA side gets
the same construction with a **sign flip**, because the two sides use opposite
lag-polynomial conventions -- see `_unconstrained_to_ma`, where getting this
wrong made over half the search space non-invertible.

Choice 3 -- d is chosen by a unit-root test, not by AICc
---------------------------------------------------------
This one is a genuine trap. AIC/AICc compare likelihoods computed on the *data
the model was fitted to*, and an ARIMA(p,1,q) is fitted to the differenced
series -- a different, shorter dataset than an ARIMA(p,0,q) sees. Their
information criteria are therefore not comparable, and picking d by AICc
silently favours whichever d produces the smaller-variance series. So d is
chosen first, by the ADF test in `adf_test`, and only p and q are selected by
AICc afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

from .base import FloatArray, Forecaster

__all__ = ["ARIMA", "AutoARIMA", "adf_test", "ADFResult", "pacf_to_ar"]


# ---------------------------------------------------------------------------
# Jones transformation
# ---------------------------------------------------------------------------


def pacf_to_ar(pacf: FloatArray) -> FloatArray:
    """Map partial autocorrelations in (-1, 1) to stationary AR coefficients.

    This is the Levinson-Durbin recursion run forwards. Every input in the open
    hypercube (-1, 1)^p maps to a point inside the stationary region, and the
    map is onto -- which is what makes unconstrained optimisation legitimate.
    """
    p = pacf.size
    phi = np.zeros(p, dtype=np.float64)
    for m in range(p):
        k = pacf[m]
        new = phi.copy()
        new[m] = k
        for i in range(m):
            new[i] = phi[i] - k * phi[m - 1 - i]
        phi = new
    return phi


def _unconstrained_to_ar(x: FloatArray) -> FloatArray:
    """tanh squash into (-1, 1), then Levinson-Durbin. See module docstring."""
    if x.size == 0:
        return x.astype(np.float64)
    return pacf_to_ar(np.tanh(x))


def _unconstrained_to_ma(x: FloatArray) -> FloatArray:
    """Same construction as `_unconstrained_to_ar`, but negated. The sign matters.

    This is a trap worth writing down, because reusing `_unconstrained_to_ar`
    for the MA side looks obviously right and is wrong.

    `pacf_to_ar` produces coefficients that are stationary for the **AR sign
    convention**, in which the lag polynomial is

        1 - phi_1 B - phi_2 B^2 - ... - phi_p B^p.

    The MA side of this model uses the ``+theta`` convention that statsmodels
    and R use,

        1 + theta_1 B + theta_2 B^2 + ... + theta_q B^q,

    and invertibility means *that* polynomial has its roots outside the unit
    circle. Substituting ``theta_j = -phi_j`` turns one polynomial into the
    other exactly, so negating the Levinson-Durbin output is the whole fix.

    Without the negation the two regions only coincide for q = 1. Sampling
    20,000 random draws at q in 1..4, the un-negated version lands on a
    **non-invertible** MA polynomial 54.7% of the time; negated, 0 times.
    A non-invertible MA makes the CSS error recursion explosive, so the
    optimiser sees a wall of enormous SSE values over half its search space
    instead of a smooth surface. It still converges -- the explosive region is
    unattractive -- but it is optimising over the wrong set, and roughly half
    the genuinely invertible models are unreachable.

    ``tests/test_arima.py::test_ma_transform_is_invertible`` checks the root
    condition directly rather than trusting this comment.
    """
    if x.size == 0:
        return x.astype(np.float64)
    return -pacf_to_ar(np.tanh(x))


# ---------------------------------------------------------------------------
# Augmented Dickey-Fuller test
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ADFResult:
    """Result of `adf_test`."""

    statistic: float
    n_lags: int
    n_obs: int
    critical_values: dict[str, float]
    #: True if the unit-root null is rejected at the requested level, i.e. the
    #: series looks stationary and does *not* need differencing.
    stationary: bool


# MacKinnon (1994/2010) response-surface critical values for the constant-only
# ("c") case, at 1%, 5%, 10%. The finite-sample correction terms are the
# published beta coefficients; for the sample sizes used here (>100) they
# matter at the second decimal.
_ADF_C_CRIT = {
    "1%": (-3.43035, -6.5393, -16.786),
    "5%": (-2.86154, -2.8903, -4.234),
    "10%": (-2.56677, -1.5384, -2.809),
}


def _adf_critical_values(n: int) -> dict[str, float]:
    return {lvl: b0 + b1 / n + b2 / (n**2) for lvl, (b0, b1, b2) in _ADF_C_CRIT.items()}


def adf_test(y: object, max_lags: int | None = None, alpha: str = "5%") -> ADFResult:
    """Augmented Dickey-Fuller test with a constant, lag order chosen by AIC.

    Regression run:

        dy_t = c + rho * y_{t-1} + sum_{i=1..k} gamma_i * dy_{t-i} + e_t

    and the statistic is the t-ratio on ``rho``. Under the unit-root null
    ``rho = 0`` that t-ratio does not have a t distribution -- it has the
    Dickey-Fuller distribution -- which is why the critical values above are
    tabulated rather than taken from `scipy.stats.t`. Getting that wrong is a
    classic error: the DF critical values are far more negative than the
    normal-theory ones, so using a t-table rejects the unit root much too
    often and leaves prices under-differenced.

    Lag order ``k`` is selected by AIC over 0..max_lags, defaulting to the
    Schwert rule ``floor(12 * (n/100)^0.25)``.

    Lag selection holds the sample fixed
    ------------------------------------
    Every candidate ``k`` is scored on the *same* rows -- the rows available at
    ``max_lags`` -- and only then is the chosen lag refitted on the longest
    sample it supports.

    This is not a detail. AIC is ``m * log(sse/m) + 2 * npar``, and a larger
    ``k`` costs one row of data. Letting ``m`` shrink with ``k`` means the
    leading term falls for reasons that have nothing to do with fit quality, so
    the criterion systematically over-selects lags. Before this was fixed the
    test picked k = 3, 9 and 4 on random walks where statsmodels picked 0, and
    the resulting statistics were off by up to 1.4 -- easily enough to flip the
    stationarity decision and hence the differencing order ``d``.

    It is the same class of error the module docstring warns about for
    selecting ``d`` by AICc: information criteria are only comparable across
    models fitted to identical data.

    Used here only to choose ``d``. Vinyl prices in logs are expected to be
    I(1); the test is what makes that an assertion the code checks rather than
    an assumption baked in.
    """
    arr = np.asarray(y, dtype=np.float64).ravel()
    n = arr.size
    if n < 12:
        raise ValueError("ADF test needs at least 12 observations")
    if max_lags is None:
        max_lags = int(np.floor(12 * (n / 100.0) ** 0.25))
    max_lags = int(max(0, min(max_lags, (n - 4) // 3)))

    dy = np.diff(arr)

    def _design(k: int, start: int) -> tuple[np.ndarray, np.ndarray, int]:
        m = dy.size - start
        target = dy[start:]
        cols = [np.ones(m), arr[start : start + m]]
        for i in range(1, k + 1):
            cols.append(dy[start - i : start - i + m])
        return np.column_stack(cols), target, m

    # --- select k on a common sample -------------------------------------
    sel_start = max_lags + 1
    best_k, best_aic = None, np.inf
    for k in range(max_lags + 1):
        m = dy.size - sel_start
        if m < k + 5:
            continue
        X, target, m = _design(k, sel_start)
        coef, *_ = np.linalg.lstsq(X, target, rcond=None)
        resid = target - X @ coef
        sse = float(resid @ resid)
        if sse <= 0:
            continue
        aic = m * np.log(sse / m) + 2 * X.shape[1]
        if aic < best_aic:
            best_aic, best_k = aic, k

    if best_k is None:
        raise ValueError("ADF regression could not be estimated (series too short)")

    # --- refit the chosen lag on the longest sample it supports -----------
    k = best_k
    X, target, m = _design(k, k + 1)
    coef, *_ = np.linalg.lstsq(X, target, rcond=None)
    resid = target - X @ coef
    dof = m - X.shape[1]
    sigma2 = float(resid @ resid) / dof
    xtx_inv = np.linalg.pinv(X.T @ X)
    se_rho = float(np.sqrt(sigma2 * xtx_inv[1, 1]))
    stat = float(coef[1] / se_rho) if se_rho > 0 else 0.0
    crit = _adf_critical_values(m)
    return ADFResult(
        statistic=stat,
        n_lags=k,
        n_obs=m,
        critical_values=crit,
        stationary=stat < crit[alpha],
    )


def select_d(y: object, max_d: int = 2, alpha: str = "5%") -> int:
    """Choose the differencing order by repeated ADF testing.

    Differences until the ADF test rejects the unit root, capped at ``max_d``.
    Over-differencing is its own problem -- it injects a non-invertible MA(1)
    unit root and inflates forecast variance -- so the cap is deliberately low.
    """
    arr = np.asarray(y, dtype=np.float64).ravel()
    for d in range(max_d + 1):
        if arr.size < 12:
            return d
        try:
            if adf_test(arr, alpha=alpha).stationary:
                return d
        except (ValueError, np.linalg.LinAlgError):
            return d
        arr = np.diff(arr)
    return max_d


# ---------------------------------------------------------------------------
# CSS engine
# ---------------------------------------------------------------------------


def _css_residuals_reference(
    z: FloatArray, mu: float, phi: FloatArray, theta: FloatArray
) -> FloatArray:
    """Literal transcription of the CSS recursion. The definition of record.

    Model, in the ``+theta`` convention used by statsmodels:

        z_t - mu = sum_i phi_i (z_{t-i} - mu) + e_t + sum_j theta_j e_{t-j}

    The recursion starts at ``t = p`` and treats pre-sample errors as zero,
    which is exactly the "conditional" in conditional sum of squares.

    This version is O(n(p+q)) in interpreted Python and is far too slow to sit
    inside an optimiser that gets called a few hundred thousand times per
    backtest. It is kept because it is the readable statement of the model, and
    ``tests/test_arima.py`` asserts the fast path below reproduces it to
    floating-point tolerance on random parameters. Optimising a recursion is
    exactly the kind of change that silently alters results, so the slow
    version stays as the thing the fast one is checked against.
    """
    n = z.size
    p, q = phi.size, theta.size
    e = np.zeros(n, dtype=np.float64)
    zc = z - mu
    for t in range(p, n):
        pred = 0.0
        for i in range(p):
            pred += phi[i] * zc[t - 1 - i]
        for j in range(q):
            if t - 1 - j >= p:
                pred += theta[j] * e[t - 1 - j]
        e[t] = zc[t] - pred
    return e[p:]


def _css_residuals(z: FloatArray, mu: float, phi: FloatArray, theta: FloatArray) -> FloatArray:
    """CSS residuals, computed as an AR filter followed by an IIR filter.

    Identical output to `_css_residuals_reference`, ~100x faster, which is the
    difference between a backtest that runs in minutes and one that runs in
    hours.

    The trick is to split the recursion into the part that does not depend on
    past errors and the part that does. Writing ``u`` for the AR-filtered
    series,

        u_t = (z_t - mu) - sum_i phi_i (z_{t-1-i} - mu)

    which is a plain sliding dot product over known data, the recursion reduces
    to

        e_t + sum_j theta_j e_{t-1-j} = u_t

    i.e. ``e`` is the output of an all-pole (IIR) filter with denominator
    ``[1, theta_1, ..., theta_q]`` driven by ``u``, with zero initial
    conditions -- which is precisely the "pre-sample errors are zero"
    convention. `scipy.signal.lfilter` runs that in C.

    The filter is only stable if the MA polynomial is invertible. The Jones
    transformation guarantees that for every point the optimiser can reach, so
    this is safe here; the finiteness check in the objective is the backstop.
    """
    n = z.size
    p, q = phi.size, theta.size
    if n <= p:
        return np.zeros(0, dtype=np.float64)
    zc = z - mu
    u = zc[p:].copy()
    for i in range(p):
        u -= phi[i] * zc[p - 1 - i : n - 1 - i]
    if q == 0:
        return u
    denom = np.concatenate([[1.0], np.asarray(theta, dtype=np.float64)])
    return np.asarray(lfilter([1.0], denom, u), dtype=np.float64)


@dataclass(frozen=True)
class _Fit:
    mu: float
    phi: FloatArray
    theta: FloatArray
    sigma2: float
    sse: float
    n_eff: int
    aicc: float
    converged: bool


def _fit_css(z: FloatArray, p: int, q: int, with_mean: bool) -> _Fit:
    """Fit ARMA(p, q) to ``z`` by CSS using unconstrained optimisation."""
    n_par = p + q + (1 if with_mean else 0)
    mean_guess = float(np.mean(z)) if with_mean else 0.0

    def unpack(x: np.ndarray) -> tuple[float, FloatArray, FloatArray]:
        i = 0
        mu = float(x[i]) if with_mean else 0.0
        i += 1 if with_mean else 0
        phi = _unconstrained_to_ar(np.asarray(x[i : i + p], dtype=np.float64))
        i += p
        theta = _unconstrained_to_ma(np.asarray(x[i : i + q], dtype=np.float64))
        return mu, phi, theta

    def objective(x: np.ndarray) -> float:
        mu, phi, theta = unpack(x)
        e = _css_residuals(z, mu, phi, theta)
        if e.size == 0 or not np.isfinite(e).all():
            return 1e18
        return float(e @ e)

    if n_par == 0:
        e = _css_residuals(z, 0.0, np.zeros(0), np.zeros(0))
        sse = float(e @ e)
        n_eff = e.size
        sigma2 = sse / max(n_eff, 1)
        k = 1
        aic = n_eff * np.log(sigma2) + 2 * k if sigma2 > 0 else np.inf
        return _Fit(0.0, np.zeros(0), np.zeros(0), sigma2, sse, n_eff, aic, True)

    x0 = np.zeros(n_par, dtype=np.float64)
    if with_mean:
        x0[0] = mean_guess
    # Small non-zero starts for the AR/MA blocks: at exactly zero the gradient
    # of a pure-MA objective is symmetric and L-BFGS-B can stall.
    if p:
        x0[(1 if with_mean else 0)] = 0.1
    if q:
        x0[(1 if with_mean else 0) + p] = 0.1

    converged = True
    try:
        res = minimize(
            objective,
            x0,
            method="L-BFGS-B",
            options={"maxiter": 500, "ftol": 1e-10},
        )
        xbest = res.x
        sse = float(res.fun)
        converged = bool(res.success)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        xbest, sse, converged = x0, objective(x0), False

    if not np.isfinite(sse) or sse >= 1e17:
        xbest, sse, converged = x0, objective(x0), False

    mu, phi, theta = unpack(np.asarray(xbest, dtype=np.float64))
    e = _css_residuals(z, mu, phi, theta)
    n_eff = e.size
    sigma2 = float(e @ e) / max(n_eff, 1)

    # AICc from the Gaussian concentrated log-likelihood. The +2 in k counts
    # sigma^2 alongside the mean/AR/MA parameters.
    k = n_par + 1
    if sigma2 > 0 and n_eff > k + 1:
        loglik = -0.5 * n_eff * (np.log(2 * np.pi * sigma2) + 1.0)
        aic = -2.0 * loglik + 2.0 * k
        aicc = aic + (2.0 * k * (k + 1)) / (n_eff - k - 1)
    else:
        aicc = np.inf

    return _Fit(mu, phi, theta, sigma2, sse, n_eff, float(aicc), converged)


def _integrate(fc_diff: FloatArray, original: FloatArray, d: int) -> FloatArray:
    """Undo ``d`` rounds of differencing on a forecast path.

    Works from the innermost difference outward, anchoring each cumulative sum
    on the last observed value at that differencing level.
    """
    out = fc_diff.astype(np.float64)
    for level in range(d, 0, -1):
        prev = original
        for _ in range(level - 1):
            prev = np.diff(prev)
        out = prev[-1] + np.cumsum(out)
    return out


class ARIMA(Forecaster):
    """ARIMA(p, d, q) with a constant, estimated by conditional sum of squares.

    Parameters
    ----------
    order:
        ``(p, d, q)``.
    with_mean:
        Include a constant in the ARMA model of the differenced series. When
        ``d >= 1`` this constant is a *drift* in the original series, which on
        log prices is a compounding growth rate. Defaults to including it only
        when ``d == 0``, because an unrestricted drift estimated on a short
        window and extrapolated 52 weeks is one of the more reliable ways to
        produce an embarrassing forecast -- the same failure mode `Drift`
        demonstrates in the baselines.
    """

    def __init__(
        self,
        order: tuple[int, int, int] = (1, 1, 1),
        with_mean: bool | None = None,
    ) -> None:
        super().__init__()
        p, d, q = order
        if min(p, d, q) < 0:
            raise ValueError("p, d, q must be non-negative")
        self.order = (int(p), int(d), int(q))
        self.with_mean = (d == 0) if with_mean is None else bool(with_mean)
        self.name = f"ARIMA{self.order}"

    def _fit(self, y: FloatArray) -> None:
        p, d, q = self.order
        if y.size <= d + p + q + 2:
            raise ValueError(
                f"{self.name}: series of length {y.size} is too short for this order"
            )
        z = y.copy()
        for _ in range(d):
            z = np.diff(z)
        if z.size <= p + q + 1:
            raise ValueError(f"{self.name}: too few observations after differencing")

        self.fit_ = _fit_css(z, p, q, self.with_mean)
        self._z = z
        self.phi_ = self.fit_.phi
        self.theta_ = self.fit_.theta
        self.mu_ = self.fit_.mu
        self.sigma2_ = self.fit_.sigma2
        self.aicc_ = self.fit_.aicc
        self.resid_ = _css_residuals(z, self.mu_, self.phi_, self.theta_)

    def _predict(self, h: int) -> FloatArray:
        p, d, q = self.order
        z, mu = self._z, self.mu_
        phi, theta = self.phi_, self.theta_

        # Errors aligned to z: the CSS recursion produced residuals from index
        # p onward, so pad the front with zeros to index consistently.
        e = np.concatenate([np.zeros(p), self.resid_])
        zc = list(z - mu)
        el = list(e)

        preds: list[float] = []
        for _ in range(h):
            val = 0.0
            for i in range(p):
                val += phi[i] * zc[-1 - i]
            for j in range(q):
                val += theta[j] * el[-1 - j]
            preds.append(val)
            zc.append(val)
            # Future errors have expectation zero -- this is what makes the
            # MA contribution die out after q steps.
            el.append(0.0)

        fc_diff = np.asarray(preds, dtype=np.float64) + mu
        if d == 0:
            return fc_diff
        assert self._y is not None
        return _integrate(fc_diff, self._y, d)


class AutoARIMA(Forecaster):
    """ARIMA with (p, q) chosen by AICc and d chosen by an ADF test.

    Search is an exhaustive grid over ``p <= max_p`` and ``q <= max_q``. A
    stepwise search (Hyndman-Khandakar) would be faster, but the grids used
    here are small and exhaustive search removes a source of run-to-run
    variation from the backtest -- with thousands of refits, a stepwise search
    that occasionally lands somewhere different adds noise to the comparison
    that has nothing to do with the models.

    AICc rather than AIC: the correction term matters at these sample sizes.
    With a 156-week window and up to 7 parameters, AIC under-penalises and the
    search drifts toward the largest order in the grid.
    """

    def __init__(
        self,
        max_p: int = 3,
        max_q: int = 3,
        d: int | None = None,
        max_d: int = 2,
        with_mean: bool | None = None,
    ) -> None:
        super().__init__()
        self.max_p = int(max_p)
        self.max_q = int(max_q)
        self.d = d
        self.max_d = int(max_d)
        self.with_mean = with_mean
        self.name = f"AutoARIMA(p<={max_p}, q<={max_q})"

    def _fit(self, y: FloatArray) -> None:
        d = select_d(y, max_d=self.max_d) if self.d is None else int(self.d)
        z = y.copy()
        for _ in range(d):
            z = np.diff(z)

        with_mean = (d == 0) if self.with_mean is None else bool(self.with_mean)

        best_order: tuple[int, int, int] | None = None
        best_aicc = np.inf
        best_fit: _Fit | None = None
        for p in range(self.max_p + 1):
            for q in range(self.max_q + 1):
                if z.size <= p + q + 3:
                    continue
                try:
                    f = _fit_css(z, p, q, with_mean)
                except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                    continue
                if np.isfinite(f.aicc) and f.aicc < best_aicc:
                    best_aicc, best_order, best_fit = f.aicc, (p, d, q), f

        if best_order is None or best_fit is None:
            best_order = (0, d, 0)
            best_fit = _fit_css(z, 0, 0, with_mean)

        self.selected_order_ = best_order
        self.aicc_ = best_fit.aicc
        self._inner = ARIMA(best_order, with_mean=with_mean)
        self._inner.fit(y)
        self.name = f"AutoARIMA -> {best_order}"

    def _predict(self, h: int) -> FloatArray:
        return self._inner.predict(h)

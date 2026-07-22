"""Holt-Winters exponential smoothing, implemented from scratch in NumPy.

Why hand-rolled when statsmodels is installed
---------------------------------------------
statsmodels *is* available here and is used in the test suite as an independent
oracle -- `tests/test_holt_winters.py` fits the equivalent statsmodels model to
the same data and asserts the fitted values agree. That is the useful division
of labour: the implementation below is the deliverable, and the library is the
check on it.

Writing the recursions out has a practical payoff beyond the exercise. It makes
the damped-trend parameter and the seasonal initialisation explicit and
tweakable, and both matter on this data: an undamped linear trend extrapolated
52 weeks past a repress crash produces genuinely absurd forecasts, and the
seasonal initialisation is the difference between a usable and a useless
seasonal model on short training windows.

The model
---------
Additive trend, additive seasonality, optional damping. Applied to *log* prices
by the harness (see `transforms.LogTarget`), which makes the additive
components multiplicative in dollar space -- the right structure, since
seasonality and shocks in this market are proportional effects, not fixed
dollar amounts.

State recursions (Hyndman & Athanasopoulos, *Forecasting: Principles and
Practice*, ch. 8), with damping parameter phi:

    l_t = alpha * (y_t - s_{t-m}) + (1 - alpha) * (l_{t-1} + phi * b_{t-1})
    b_t = beta  * (l_t - l_{t-1}) + (1 - beta)  * phi * b_{t-1}
    s_t = gamma * (y_t - l_{t-1} - phi * b_{t-1}) + (1 - gamma) * s_{t-m}

Forecast h steps ahead:

    y_hat = l_T + (phi + phi^2 + ... + phi^h) * b_T + s_{T+h-m*ceil(h/m)}

With phi = 1 the damped sum collapses to h * b_T and this is standard
Holt-Winters. With phi < 1 the trend contribution converges to
phi/(1-phi) * b_T as h grows, so the forecast flattens out instead of running
away. Gardner & McKenzie (1985) introduced this and it is consistently one of
the strongest simple methods in forecasting competitions.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .base import FloatArray, Forecaster

__all__ = ["HoltWinters"]

# Parameters are optimised in the open interval, not [0, 1]: at exactly 0 or 1
# the recursions become degenerate (a gamma of exactly 0 freezes the seasonal
# state at its initialisation forever) and the SSE surface develops flat
# regions that L-BFGS-B reports as convergence.
_EPS = 1e-4


def _seasonal_init(y: FloatArray, m: int) -> tuple[float, float, FloatArray]:
    """Initialise level, trend and seasonal state from the first two seasons.

    Uses the classical decomposition-style initialisation: seasonal indices are
    the average deviation of each within-season position from its own season's
    mean, and the initial trend is the change between the first two season
    means, spread over m periods.

    Why two full seasons and not one: with a single season the seasonal indices
    are exactly the residuals of that season, so the model starts with zero
    in-sample seasonal error and the optimiser is handed a degenerate problem.
    It also leaves no information to estimate an initial slope.
    """
    n_seasons = y.size // m
    if n_seasons < 2:
        raise ValueError(
            f"seasonal Holt-Winters needs >= 2 full seasons ({2 * m} points), got {y.size}"
        )
    blocks = y[: n_seasons * m].reshape(n_seasons, m)
    season_means = blocks.mean(axis=1)
    seasonal = (blocks - season_means[:, None]).mean(axis=0)
    # Centre so the seasonal component carries no level, keeping it separable
    # from the level state.
    seasonal = seasonal - seasonal.mean()
    level0 = float(season_means[0])
    trend0 = float((season_means[1] - season_means[0]) / m)
    return level0, trend0, seasonal


def _run(
    y: FloatArray,
    alpha: float,
    beta: float,
    gamma: float,
    phi: float,
    m: int,
    seasonal: bool,
    trend: bool,
    level0: float,
    trend0: float,
    season0: FloatArray,
) -> tuple[FloatArray, float, float, FloatArray]:
    """Run the smoothing recursions; return one-step fitted values and end state.

    Separated from the class so the optimiser can call it without object
    overhead, and so the test suite can exercise the recursions directly with
    known parameters.
    """
    n = y.size
    fitted = np.empty(n, dtype=np.float64)
    s = season0.copy() if seasonal else np.zeros(1, dtype=np.float64)
    lvl = level0
    b = trend0 if trend else 0.0

    for t in range(n):
        s_idx = t % m if seasonal else 0
        s_t = s[s_idx] if seasonal else 0.0
        prev_trend = phi * b if trend else 0.0
        fitted[t] = lvl + prev_trend + s_t

        resid_level = y[t] - s_t
        new_lvl = alpha * resid_level + (1.0 - alpha) * (lvl + prev_trend)
        if trend:
            b = beta * (new_lvl - lvl) + (1.0 - beta) * prev_trend
        if seasonal:
            s[s_idx] = gamma * (y[t] - lvl - prev_trend) + (1.0 - gamma) * s_t
        lvl = new_lvl

    return fitted, lvl, b, s


class HoltWinters(Forecaster):
    """Holt-Winters exponential smoothing with optional damped trend.

    Parameters
    ----------
    season_length:
        Seasonal period ``m``. 52 for weekly data with an annual cycle.
    seasonal:
        Include the seasonal component. Requires ``2 * m`` observations.
    trend:
        Include the trend component.
    damped:
        Estimate a damping parameter ``phi`` in (0, 1). Strongly recommended
        here -- see the module docstring.
    params:
        Optionally fix ``(alpha, beta, gamma, phi)`` instead of optimising.
        Used by the tests to check the recursions against known values.

    A note on the seasonal variant at m=52
    --------------------------------------
    Seasonal Holt-Winters carries ``m`` seasonal states. At m=52 on a weekly
    series with a 156-week training window, that is 52 states estimated from
    three observations each. This is a real over-parameterisation risk, and the
    backtest in this repo measures it rather than assuming it away: the
    non-seasonal damped variant is evaluated alongside the seasonal one and the
    results table reports both. The standard fix in practice is Fourier terms
    with a small number of harmonics instead of full seasonal dummies; that is
    on the roadmap, not in this version.
    """

    def __init__(
        self,
        season_length: int = 52,
        seasonal: bool = True,
        trend: bool = True,
        damped: bool = True,
        params: tuple[float, float, float, float] | None = None,
    ) -> None:
        super().__init__()
        if season_length < 1:
            raise ValueError("season_length must be >= 1")
        if seasonal and season_length < 2:
            raise ValueError("seasonal model needs season_length >= 2")
        if damped and not trend:
            raise ValueError("damping applies to the trend; set trend=True")
        self.season_length = season_length
        self.seasonal = seasonal
        self.trend = trend
        self.damped = damped
        self.fixed_params = params

        bits = []
        bits.append("damped" if damped else ("trend" if trend else "level"))
        if seasonal:
            bits.append(f"seas m={season_length}")
        self.name = f"HoltWinters({', '.join(bits)})"

        self.alpha_: float = float("nan")
        self.beta_: float = float("nan")
        self.gamma_: float = float("nan")
        self.phi_: float = float("nan")
        self.sse_: float = float("nan")

    def _init_state(self, y: FloatArray) -> tuple[float, float, FloatArray]:
        m = self.season_length
        if self.seasonal:
            return _seasonal_init(y, m)
        level0 = float(y[0])
        trend0 = float(y[1] - y[0]) if (self.trend and y.size > 1) else 0.0
        return level0, trend0, np.zeros(m, dtype=np.float64)

    def _sse(self, packed: np.ndarray, y: FloatArray, state: tuple) -> float:
        alpha, beta, gamma, phi = self._unpack(packed)
        level0, trend0, season0 = state
        fitted, _, _, _ = _run(
            y,
            alpha,
            beta,
            gamma,
            phi,
            self.season_length,
            self.seasonal,
            self.trend,
            level0,
            trend0,
            season0,
        )
        resid = y - fitted
        if not np.isfinite(resid).all():
            return 1e18
        return float(resid @ resid)

    def _free_slots(self) -> list[str]:
        slots = ["alpha"]
        if self.trend:
            slots.append("beta")
        if self.seasonal:
            slots.append("gamma")
        if self.damped:
            slots.append("phi")
        return slots

    def _unpack(self, packed: np.ndarray) -> tuple[float, float, float, float]:
        vals = {"alpha": 0.1, "beta": 0.0, "gamma": 0.0, "phi": 1.0}
        for key, v in zip(self._free_slots(), packed, strict=False):
            vals[key] = float(v)
        return vals["alpha"], vals["beta"], vals["gamma"], vals["phi"]

    def _fit(self, y: FloatArray) -> None:
        m = self.season_length
        if self.seasonal and y.size < 2 * m:
            raise ValueError(f"{self.name}: needs >= {2 * m} observations, got {y.size}")
        state = self._init_state(y)

        if self.fixed_params is not None:
            self.alpha_, self.beta_, self.gamma_, self.phi_ = self.fixed_params
            self.sse_ = self._sse(
                np.array(
                    [
                        {
                            "alpha": self.alpha_,
                            "beta": self.beta_,
                            "gamma": self.gamma_,
                            "phi": self.phi_,
                        }[s]
                        for s in self._free_slots()
                    ]
                ),
                y,
                state,
            )
        else:
            slots = self._free_slots()
            bounds = [(_EPS, 1.0 - _EPS) if s != "phi" else (0.60, 0.999) for s in slots]
            # phi is bounded below at 0.60 rather than 0: values much under
            # ~0.8 damp the trend away within a handful of steps, at which
            # point the parameter is unidentified and the optimiser wanders.

            # Several starting points. The Holt-Winters SSE surface is not
            # convex and a single start from a bad corner is a known way to
            # land in a poor local optimum -- particularly with a seasonal
            # component, where alpha and gamma trade off against each other.
            starts = []
            for a in (0.15, 0.45, 0.80):
                s0 = {"alpha": a, "beta": 0.05, "gamma": 0.10, "phi": 0.95}
                starts.append(np.array([s0[s] for s in slots]))

            best, best_sse = None, np.inf
            for x0 in starts:
                try:
                    res = minimize(
                        self._sse,
                        x0,
                        args=(y, state),
                        method="L-BFGS-B",
                        bounds=bounds,
                        options={"maxiter": 300, "ftol": 1e-10},
                    )
                except (ValueError, FloatingPointError):
                    continue
                if res.fun < best_sse and np.isfinite(res.fun):
                    best, best_sse = res.x, float(res.fun)

            if best is None:
                # Fall back to a safe, defensible parameterisation rather than
                # raising: in a walk-forward backtest a single pathological
                # origin should not abort the whole run. The fallback is
                # recorded in sse_ so it is visible.
                best = np.array(
                    [{"alpha": 0.3, "beta": 0.05, "gamma": 0.1, "phi": 0.95}[s] for s in slots]
                )
                best_sse = self._sse(best, y, state)

            self.alpha_, self.beta_, self.gamma_, self.phi_ = self._unpack(best)
            self.sse_ = best_sse

        fitted, lvl, b, s = _run(
            y,
            self.alpha_,
            self.beta_,
            self.gamma_,
            self.phi_,
            m,
            self.seasonal,
            self.trend,
            *state,
        )
        self.fitted_ = fitted
        self._level = lvl
        self._trend = b
        self._season = s
        self._n = y.size

    def _predict(self, h: int) -> FloatArray:
        steps = np.arange(1, h + 1, dtype=np.float64)
        if self.trend:
            if self.damped and self.phi_ < 1.0:
                # Geometric sum phi + phi^2 + ... + phi^k, evaluated in closed
                # form. This is what makes the long-horizon forecast converge
                # to a finite level rather than diverging linearly.
                phi = self.phi_
                damp = phi * (1.0 - phi**steps) / (1.0 - phi)
            else:
                damp = steps
            trend_part = damp * self._trend
        else:
            trend_part = np.zeros(h, dtype=np.float64)

        if self.seasonal:
            m = self.season_length
            idx = (self._n + np.arange(h)) % m
            season_part = self._season[idx]
        else:
            season_part = np.zeros(h, dtype=np.float64)

        return self._level + trend_part + season_part

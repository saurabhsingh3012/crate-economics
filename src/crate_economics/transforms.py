"""Target transformations, wrapped so any forecaster can use them.

`LogTarget` wraps a `Forecaster` and fits it on log prices instead of prices.
The wrapper pattern -- rather than a `log=True` flag on every model -- keeps the
transform in exactly one place, which matters because the back-transform is
easy to get subtly wrong (see below) and I would rather get it wrong or right
once than six times.
"""

from __future__ import annotations

import numpy as np

from .base import FloatArray, Forecaster

__all__ = ["LogTarget"]


class LogTarget(Forecaster):
    """Fit the wrapped forecaster on ``log(y)``, forecast, then exponentiate.

    Why model log prices
    --------------------
    Three reasons, all of which apply to this data:

    1. **The dynamics are multiplicative.** A repressing takes 40% off the
       price, not $60 off. Record Store Day adds a few percent, not a few
       dollars. Additive models in log space express exactly that; additive
       models in dollar space have to fake it.
    2. **Variance is proportional to level.** Expensive records move in bigger
       dollar increments. Logging stabilises the variance, which is the
       assumption every least-squares-flavoured estimator in this repo makes.
    3. **Prices are positive.** An unconstrained linear model on dollars can
       and does forecast a negative price for a cheap record after a crash.
       Exponentiating makes that structurally impossible.

    The back-transform subtlety
    ---------------------------
    If ``log(y)`` has forecast distribution ``Normal(m, s^2)``, then
    ``exp(m)`` is the **median** of ``y``, not the mean -- the mean is
    ``exp(m + s^2/2)``. Naively exponentiating therefore produces a forecast
    that is biased low *as an estimate of the mean*.

    That is usually described as a bug to fix. Here it is mostly the right
    thing, and deliberately left as the default:

    * The headline metrics in this project are MAE and MASE, both of which are
      **absolute-error** metrics, and the quantity that minimises expected
      absolute error is the **median**, not the mean. So ``exp(m)`` is the
      optimal point forecast for the metric being reported.
    * RMSE is minimised by the mean, so the un-corrected forecast is slightly
      pessimistic on the RMSE column specifically.

    Setting ``bias_correct=True`` applies the ``exp(s^2/2)`` correction using
    the in-sample residual variance, for when the mean genuinely is the target.
    The default is off, and the reason is written down here rather than left
    for a reader to reverse-engineer from the numbers.
    """

    def __init__(self, model: Forecaster, bias_correct: bool = False) -> None:
        super().__init__()
        self.model = model
        self.bias_correct = bias_correct
        self.name = model.name

    def _fit(self, y: FloatArray) -> None:
        if np.any(y <= 0):
            raise ValueError(
                "LogTarget requires strictly positive values; got a non-positive "
                "price. Check the de-conditioning step."
            )
        ly = np.log(y)
        self.model.fit(ly)
        if self.bias_correct:
            fitted = getattr(self.model, "fitted_", None)
            if fitted is not None and len(fitted) == len(ly):
                resid = ly - np.asarray(fitted, dtype=np.float64)
            else:
                resid = np.asarray(getattr(self.model, "resid_", np.zeros(1)), dtype=np.float64)
            self._sigma2 = float(np.var(resid)) if resid.size > 1 else 0.0
        else:
            self._sigma2 = 0.0

    def _predict(self, h: int) -> FloatArray:
        log_fc = self.model.predict(h)
        # Guard against an exploding trend producing an overflow before the
        # metrics ever see it. exp(20) is ~$485m per record; anything past
        # that is a broken fit, and clipping keeps one pathological origin
        # from turning into inf and poisoning a panel-level average.
        log_fc = np.clip(log_fc, -20.0, 20.0)
        return np.exp(log_fc + 0.5 * self._sigma2)

    def __repr__(self) -> str:
        return f"<LogTarget {self.model!r} bias_correct={self.bias_correct}>"

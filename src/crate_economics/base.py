"""The forecaster interface every model in this project implements.

Kept deliberately tiny -- ``fit(y)`` then ``predict(h)`` -- because the whole
point of the backtest harness is that models are interchangeable. Anything the
harness needs to know about a model has to be expressible through this
interface, which stops model-specific special-casing leaking into the
evaluation code and quietly advantaging one model over another.
"""

from __future__ import annotations

import abc

import numpy as np
from numpy.typing import NDArray

__all__ = ["Forecaster", "as_series"]

FloatArray = NDArray[np.float64]


def as_series(y: object) -> FloatArray:
    """Coerce input to a finite 1-D float array.

    Fitting on a series containing NaN is a silent-failure mode: several of the
    recursions below propagate NaN to every subsequent value and the model then
    "forecasts" NaN, which the metrics would have to either crash on or drop.
    Rejecting it here means the failure surfaces at fit time with a clear cause.
    """
    arr = np.asarray(y, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("empty series")
    if not np.isfinite(arr).all():
        raise ValueError("series contains NaN or inf; clean or interpolate first")
    return arr


class Forecaster(abc.ABC):
    """Abstract base for all forecasters.

    Subclasses implement ``_fit`` and ``_predict``. The base class handles
    input validation, horizon validation, and the fitted-state check, so every
    model gets identical guardrails.
    """

    name: str = "forecaster"

    def __init__(self) -> None:
        self._y: FloatArray | None = None
        self._fitted: bool = False

    @abc.abstractmethod
    def _fit(self, y: FloatArray) -> None: ...

    @abc.abstractmethod
    def _predict(self, h: int) -> FloatArray: ...

    def fit(self, y: object) -> Forecaster:
        arr = as_series(y)
        self._y = arr
        self._fit(arr)
        self._fitted = True
        return self

    def predict(self, h: int) -> FloatArray:
        if not self._fitted:
            raise RuntimeError(f"{self.name}: call fit() before predict()")
        if h < 1:
            raise ValueError("horizon must be >= 1")
        out = np.asarray(self._predict(h), dtype=np.float64).ravel()
        if out.shape != (h,):
            raise RuntimeError(
                f"{self.name}: _predict returned shape {out.shape}, expected ({h},)"
            )
        return out

    def fit_predict(self, y: object, h: int) -> FloatArray:
        return self.fit(y).predict(h)

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r} fitted={self._fitted}>"

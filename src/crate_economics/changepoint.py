"""Change-point detection for repress shocks.

The problem
-----------
A repressing is an abrupt, permanent, downward **level shift** in a record's
price. That structure is what makes it detectable and also what makes it
awkward for the forecasters: an ARIMA fitted across a crash sees the level
shift as a giant outlier and inflates its error variance for months afterwards.
Flagging shocks is therefore useful in its own right (a collector wants to know
a repressing landed) and as a precursor to shock-aware forecasting, which is on
the roadmap.

Detecting a level shift is *not* the same as outlier detection. A one-week
price glitch and a permanent re-levelling look identical if you only look at
the size of the week-on-week move. Every method here compares the level
*before* to the level *after*, which is what distinguishes the two.

Two detectors are implemented because they fail differently:

* `binary_segmentation` -- global, minimises a Gaussian mean-shift cost with a
  BIC-style penalty. Good at finding the strongest shifts in a series. Its
  weakness is that a slow trend or a long random-walk excursion looks like a
  sequence of small level shifts, so it over-segments trending data.

* `windowed_level_shift` -- local, a Welch-style t-statistic between adjacent
  windows. Because it only ever compares a few months either side, a slow drift
  barely registers. Its weakness is the opposite: it has a blind spot for
  shifts smaller than the local noise, and the window length hard-codes an
  assumption about how fast a shift must happen.

Both are scored against the simulator's ground-truth repress dates by
`score_detections`, and the measured result is in the README. Being able to
score a detector against known truth is the main methodological benefit of
working with a simulator, and it is used here rather than asserted.

All detectors operate on **log** prices, so a "level shift" is a proportional
move -- a 40% crash is the same size event on a $30 record and a $600 one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import FloatArray, as_series

__all__ = [
    "robust_sigma",
    "deseasonalize",
    "binary_segmentation",
    "windowed_level_shift",
    "DetectionScore",
    "score_detections",
    "detect_panel",
]


def robust_sigma(y: FloatArray) -> float:
    """Estimate the innovation scale from the median absolute first difference.

    Using the sample standard deviation here would be self-defeating: the level
    shifts we are trying to find are exactly what inflates it, so the detection
    threshold would scale with the signal and the strongest shifts would hide
    themselves. The median of ``|diff|`` is unaffected by a handful of large
    jumps.

    The ``0.6745 * sqrt(2)`` divisor converts a median absolute difference of
    iid normals back to a standard deviation.
    """
    d = np.abs(np.diff(y))
    if d.size == 0:
        return 0.0
    mad = float(np.median(d))
    return mad / (0.6745 * np.sqrt(2.0))


def deseasonalize(y: FloatArray, period: int) -> FloatArray:
    """Remove an additive seasonal component by classical decomposition.

    Detrends with a centred moving average, averages the residual by position
    in the cycle, centres those indices, and subtracts them.

    Applied before detection because the annual calendar (Record Store Day, the
    December run-up, the January slump) produces recurring level movements that
    a mean-shift detector will happily report as change points. They are real
    movements, but they are not repressings.
    """
    n = y.size
    if period < 2 or n < 2 * period:
        return y.copy()
    # Centred moving average of length `period` (even-length handled by the
    # standard 2xM average so the window stays centred).
    if period % 2 == 0:
        w = np.concatenate([[0.5], np.ones(period - 1), [0.5]]) / period
    else:
        w = np.ones(period) / period
    trend = np.convolve(y, w, mode="same")
    half = len(w) // 2
    # Edges of a 'same' convolution are biased by zero-padding; fall back to
    # the nearest valid value rather than letting the bias look like a shift.
    if n > 2 * half:
        trend[:half] = trend[half]
        trend[n - half :] = trend[n - half - 1]
    detr = y - trend
    idx = np.arange(n) % period
    seasonal = np.zeros(period, dtype=np.float64)
    for k in range(period):
        vals = detr[idx == k]
        seasonal[k] = float(np.median(vals)) if vals.size else 0.0
    seasonal -= seasonal.mean()
    return y - seasonal[idx]


def binary_segmentation(
    y: object,
    penalty_mult: float = 3.0,
    min_size: int = 6,
    max_breaks: int = 8,
) -> list[int]:
    """Detect level shifts by recursive binary segmentation (Gaussian cost).

    At each step the algorithm finds the split point that most reduces the
    within-segment sum of squares, and accepts it only if the reduction beats
    ``penalty_mult * sigma^2 * log(n)`` -- a BIC-flavoured penalty where sigma
    is the robust scale from `robust_sigma`. It then recurses into both halves.

    ``penalty_mult`` is the precision/recall dial. Higher means fewer, more
    confident detections. The default of 3.0 was chosen by running
    `score_detections` over a grid on the simulator (see
    `scripts/tune_detector.py` output reproduced in the README) rather than
    picked by eye -- but note that tuning a detector on the same simulator it
    is then evaluated on is optimistic, and that is flagged in ROADMAP.md.

    Returns sorted indices of the first observation *after* each shift.
    """
    arr = as_series(y)
    n = arr.size
    if n < 2 * min_size:
        return []
    sigma = robust_sigma(arr)
    if sigma <= 0:
        return []
    penalty = penalty_mult * (sigma**2) * np.log(n)

    # Prefix sums make each candidate split O(1) instead of O(n), which turns
    # the search from O(n^2) into O(n) per segment.
    csum = np.concatenate([[0.0], np.cumsum(arr)])
    csum2 = np.concatenate([[0.0], np.cumsum(arr**2)])

    def sse(a: int, b: int) -> float:
        m = b - a
        if m <= 0:
            return 0.0
        s = csum[b] - csum[a]
        s2 = csum2[b] - csum2[a]
        return float(s2 - s * s / m)

    def best_split(a: int, b: int) -> tuple[float, int]:
        if b - a < 2 * min_size:
            return -np.inf, -1
        taus = np.arange(a + min_size, b - min_size + 1)
        m_l = taus - a
        m_r = b - taus
        s_l = csum[taus] - csum[a]
        s_r = csum[b] - csum[taus]
        sse_l = (csum2[taus] - csum2[a]) - s_l**2 / m_l
        sse_r = (csum2[b] - csum2[taus]) - s_r**2 / m_r
        gains = sse(a, b) - (sse_l + sse_r)
        k = int(np.argmax(gains))
        return float(gains[k]), int(taus[k])

    breaks: list[int] = []
    segments: list[tuple[int, int]] = [(0, n)]
    while segments and len(breaks) < max_breaks:
        candidates = []
        for a, b in segments:
            g, tau = best_split(a, b)
            if tau > 0 and g > penalty:
                candidates.append((g, tau, a, b))
        if not candidates:
            break
        g, tau, a, b = max(candidates)
        breaks.append(tau)
        segments.remove((a, b))
        segments.extend([(a, tau), (tau, b)])
    return sorted(breaks)


def windowed_level_shift(
    y: object,
    window: int = 8,
    threshold: float = 4.0,
    min_distance: int = 8,
    direction: str = "both",
) -> list[int]:
    """Detect level shifts with a Welch-style t-statistic between windows.

    For each candidate ``t`` compares the mean of ``y[t-w:t]`` with the mean of
    ``y[t:t+w]``, standardised by the pooled standard error. Peaks above
    ``threshold`` are kept, with non-maximum suppression inside
    ``min_distance`` so one shock produces one detection rather than a cluster.

    ``direction`` filters by sign: ``"down"`` finds repressings (price
    crashes), ``"up"`` finds demand spikes, ``"both"`` finds either. Being able
    to ask only for crashes matters -- repressings and demand spikes have
    genuinely different downstream meaning, and a detector that lumps them
    together is much less useful to someone deciding whether to buy.
    """
    arr = as_series(y)
    n = arr.size
    if direction not in ("both", "up", "down"):
        raise ValueError("direction must be 'both', 'up' or 'down'")
    if n < 2 * window + 1:
        return []

    stats = np.zeros(n, dtype=np.float64)
    for t in range(window, n - window + 1):
        before = arr[t - window : t]
        after = arr[t : t + window]
        diff = after.mean() - before.mean()
        var = (before.var(ddof=1) + after.var(ddof=1)) / 2.0
        se = np.sqrt(max(var, 1e-12) * 2.0 / window)
        stats[t] = diff / se

    if direction == "down":
        score = -stats
    elif direction == "up":
        score = stats
    else:
        score = np.abs(stats)

    detections: list[int] = []
    order = np.argsort(-score)
    for t in order:
        if score[t] < threshold:
            break
        if all(abs(int(t) - d) >= min_distance for d in detections):
            detections.append(int(t))
    return sorted(detections)


@dataclass(frozen=True)
class DetectionScore:
    """Precision/recall for a change-point detector against known truth."""

    n_true: int
    n_detected: int
    n_matched: int
    precision: float
    recall: float
    f1: float
    median_delay: float
    tolerance: int

    def as_row(self) -> dict[str, object]:
        return {
            "true events": self.n_true,
            "detected": self.n_detected,
            "matched": self.n_matched,
            "precision": round(self.precision, 3),
            "recall": round(self.recall, 3),
            "F1": round(self.f1, 3),
            "median delay (wk)": self.median_delay,
        }


def score_detections(
    detected: dict[str, list[int]],
    truth: dict[str, list[int]],
    tolerance: int = 4,
) -> DetectionScore:
    """Match detections to true change points and compute precision/recall.

    A detection matches a true event if it falls within ``tolerance`` periods.
    Matching is greedy by absolute distance and one-to-one: a single detection
    cannot claim credit for two nearby events, and two detections near one
    event count as one true positive and one false positive. Without that
    constraint a detector could inflate its recall by firing continuously.

    ``tolerance=4`` weeks reflects that the simulator's crash is not
    instantaneous in the *observed* index -- thin trading means the price
    takes a couple of weeks to visibly re-level -- so demanding exact-week
    accuracy would understate a detector that is working fine.

    Detection delay is reported separately and signed: negative means the
    detector fired before the event. A detector that only ever fires late is
    still useful for measurement but useless for acting on.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")
    n_true = sum(len(v) for v in truth.values())
    n_det = sum(len(v) for v in detected.values())
    matched = 0
    delays: list[int] = []

    for key, true_pts in truth.items():
        dets = sorted(detected.get(key, []))
        used: set[int] = set()
        for e in sorted(true_pts):
            best, best_d = None, tolerance + 1
            for i, d in enumerate(dets):
                if i in used:
                    continue
                dist = abs(d - e)
                if dist <= tolerance and dist < best_d:
                    best, best_d = i, dist
            if best is not None:
                used.add(best)
                matched += 1
                delays.append(dets[best] - e)

    precision = matched / n_det if n_det else 0.0
    recall = matched / n_true if n_true else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return DetectionScore(
        n_true=n_true,
        n_detected=n_det,
        n_matched=matched,
        precision=precision,
        recall=recall,
        f1=f1,
        median_delay=float(np.median(delays)) if delays else float("nan"),
        tolerance=tolerance,
    )


def detect_panel(
    price_index: pd.DataFrame,
    method: str = "windowed",
    season_length: int = 52,
    **kwargs: object,
) -> dict[str, list[int]]:
    """Run a detector across every column of a wide price panel.

    Deseasonalises each series first (see `deseasonalize`) and works on log
    prices throughout.
    """
    out: dict[str, list[int]] = {}
    for col in price_index.columns:
        y = np.log(price_index[col].to_numpy(dtype=np.float64))
        y = deseasonalize(y, season_length)
        if method == "windowed":
            out[str(col)] = windowed_level_shift(y, **kwargs)  # type: ignore[arg-type]
        elif method == "binseg":
            out[str(col)] = binary_segmentation(y, **kwargs)  # type: ignore[arg-type]
        else:
            raise ValueError("method must be 'windowed' or 'binseg'")
    return out

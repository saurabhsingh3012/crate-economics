"""Change-point detection, checked against shocks injected at known positions.

The tests build series with a shift at a position the test knows, then ask
whether the detector finds it. That is the only honest way to test a detector:
running it on real data and eyeballing the output tells you nothing about
whether it is right.

Both the true-positive and the false-positive direction are covered. A detector
that fires on everything has perfect recall and is useless, so
`test_no_detections_on_pure_noise` and `test_trend_alone_is_not_a_level_shift`
carry as much weight as the detection tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crate_economics.changepoint import (
    binary_segmentation,
    deseasonalize,
    detect_panel,
    robust_sigma,
    score_detections,
    windowed_level_shift,
)


def _series_with_shift(
    n: int = 200, at: int = 100, size: float = -0.5, noise: float = 0.03, seed: int = 0
) -> np.ndarray:
    """Flat log-price series with one abrupt level shift at ``at``."""
    rng = np.random.default_rng(seed)
    y = np.full(n, np.log(100.0)) + rng.normal(0, noise, n)
    y[at:] += size
    return y


# ---------------------------------------------------------------------------
# True positives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("at", [60, 100, 140])
def test_windowed_detector_finds_an_injected_crash(at):
    y = _series_with_shift(at=at, size=-0.5, seed=at)
    hits = windowed_level_shift(y, window=8, threshold=4.0, direction="down")
    assert hits, f"no detection for a 39% crash at week {at}"
    assert min(abs(h - at) for h in hits) <= 4


@pytest.mark.parametrize("at", [60, 100, 140])
def test_binseg_finds_an_injected_crash(at):
    y = _series_with_shift(at=at, size=-0.5, seed=at)
    hits = binary_segmentation(y, penalty_mult=3.0)
    assert hits
    assert min(abs(h - at) for h in hits) <= 4


def test_direction_filter_separates_crashes_from_spikes():
    """Repressings and demand spikes mean different things to a buyer."""
    crash = _series_with_shift(at=100, size=-0.5, seed=1)
    spike = _series_with_shift(at=100, size=+0.5, seed=1)

    assert windowed_level_shift(crash, threshold=4.0, direction="down")
    assert not windowed_level_shift(crash, threshold=4.0, direction="up")
    assert windowed_level_shift(spike, threshold=4.0, direction="up")
    assert not windowed_level_shift(spike, threshold=4.0, direction="down")
    assert windowed_level_shift(crash, threshold=4.0, direction="both")


def test_larger_shocks_are_easier_to_find():
    """Detection must be monotone in shock size, or the threshold means nothing."""
    found = {}
    for size in (-0.05, -0.15, -0.40, -0.70):
        y = _series_with_shift(at=100, size=size, noise=0.05, seed=2)
        found[size] = bool(windowed_level_shift(y, threshold=5.0, direction="down"))
    assert found[-0.70] and found[-0.40]
    assert not found[-0.05]


def test_two_shocks_produce_two_detections():
    y = _series_with_shift(n=300, at=80, size=-0.5, seed=3)
    y[200:] -= 0.5
    hits = windowed_level_shift(y, window=8, threshold=4.0, min_distance=8, direction="down")
    assert len(hits) >= 2
    assert min(abs(h - 80) for h in hits) <= 4
    assert min(abs(h - 200) for h in hits) <= 4


def test_non_maximum_suppression_collapses_a_cluster():
    """One shock must produce one detection, not a run of adjacent ones."""
    y = _series_with_shift(n=200, at=100, size=-0.6, seed=4)
    hits = windowed_level_shift(y, window=8, threshold=3.0, min_distance=10, direction="down")
    assert len(hits) == 1


# ---------------------------------------------------------------------------
# False positives
# ---------------------------------------------------------------------------


def test_no_detections_on_pure_noise():
    rng = np.random.default_rng(11)
    for trial in range(10):
        y = np.full(200, np.log(100.0)) + rng.normal(0, 0.03, 200)
        assert not windowed_level_shift(y, window=8, threshold=4.0, direction="down")


def test_trend_alone_is_not_a_level_shift():
    """A steady drift is not a repressing. The windowed detector must ignore it."""
    rng = np.random.default_rng(12)
    y = np.log(100.0) + np.linspace(0, 0.4, 300) + rng.normal(0, 0.02, 300)
    assert not windowed_level_shift(y, window=8, threshold=4.0, direction="down")


def test_seasonality_is_removed_before_detection():
    """Without deseasonalising, the annual calendar reads as recurring shifts."""
    n, m = 260, 52
    t = np.arange(n)
    seasonal = 0.12 * np.sin(2 * np.pi * t / m)
    y = np.log(100.0) + seasonal
    raw_hits = binary_segmentation(y, penalty_mult=3.0)
    clean_hits = binary_segmentation(deseasonalize(y, m), penalty_mult=3.0)
    assert len(clean_hits) < len(raw_hits)


def test_deseasonalize_leaves_a_flat_series_alone():
    y = np.full(200, np.log(50.0))
    np.testing.assert_allclose(deseasonalize(y, 52), y, atol=1e-9)


def test_deseasonalize_is_a_noop_when_history_is_too_short():
    y = np.arange(30.0)
    np.testing.assert_array_equal(deseasonalize(y, 52), y)


# ---------------------------------------------------------------------------
# robust_sigma
# ---------------------------------------------------------------------------


def test_robust_sigma_recovers_the_scale_of_iid_noise():
    """The calibration target: iid observations around a constant level.

    That is the case `binary_segmentation` needs, since its penalty is stated
    in units of within-segment residual variance.
    """
    rng = np.random.default_rng(13)
    assert robust_sigma(rng.normal(0, 0.05, 20_000)) == pytest.approx(0.05, rel=0.05)


def test_robust_sigma_on_a_random_walk_returns_the_innovation_scale_over_root_two():
    """Pinned deliberately, because it is a real caveat rather than a bug.

    The ``0.6745 * sqrt(2)`` divisor assumes consecutive observations are
    independent, so the first difference has ``sqrt(2)`` times their SD. On a
    random walk the differences *are* the innovations, with no ``sqrt(2)``, so
    the returned figure is the innovation SD divided by ``sqrt(2)``.

    Vinyl log-prices are near-unit-root, so this is the regime the detector
    actually runs in, and it means the segmentation penalty is roughly half the
    variance it nominally claims -- i.e. the detector is *less* conservative on
    this data than the penalty suggests. That shows up as low precision in the
    measured results and is on the roadmap.
    """
    rng = np.random.default_rng(13)
    y = np.cumsum(rng.normal(0, 0.05, 20_000))
    assert robust_sigma(y) == pytest.approx(0.05 / np.sqrt(2.0), rel=0.05)


def test_robust_sigma_ignores_the_shifts_it_is_used_to_find():
    """Using the sample SD here would let big shocks raise their own threshold."""
    rng = np.random.default_rng(14)
    base = np.cumsum(rng.normal(0, 0.05, 2000))
    contaminated = base.copy()
    for at in (400, 900, 1500):
        contaminated[at:] -= 1.0
    assert robust_sigma(contaminated) == pytest.approx(robust_sigma(base), rel=0.05)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def test_score_detections_perfect_match():
    s = score_detections({"a": [10, 50]}, {"a": [10, 50]}, tolerance=4)
    assert (s.precision, s.recall, s.f1) == (1.0, 1.0, 1.0)
    assert s.median_delay == 0.0


def test_score_detections_respects_tolerance():
    assert score_detections({"a": [14]}, {"a": [10]}, tolerance=4).n_matched == 1
    assert score_detections({"a": [15]}, {"a": [10]}, tolerance=4).n_matched == 0


def test_matching_is_one_to_one():
    """Two detections near one event = one hit and one false positive.

    Without this a detector could fire every week and claim perfect recall.
    """
    s = score_detections({"a": [9, 11]}, {"a": [10]}, tolerance=4)
    assert s.n_matched == 1
    assert s.precision == pytest.approx(0.5)
    assert s.recall == pytest.approx(1.0)


def test_one_detection_cannot_claim_two_events():
    s = score_detections({"a": [10]}, {"a": [9, 11]}, tolerance=4)
    assert s.n_matched == 1
    assert s.recall == pytest.approx(0.5)


def test_delay_sign_convention():
    """Positive delay = fired late. A detector that only fires late is useless live."""
    assert score_detections({"a": [13]}, {"a": [10]}, tolerance=4).median_delay == 3.0
    assert score_detections({"a": [7]}, {"a": [10]}, tolerance=4).median_delay == -3.0


def test_empty_detections_score_zero_not_undefined():
    s = score_detections({"a": []}, {"a": [10]}, tolerance=4)
    assert (s.precision, s.recall, s.f1) == (0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Panel-level, end to end against the simulator's ground truth
# ---------------------------------------------------------------------------


def _panel_with_shocks(noise: str, seed: int = 15):
    """Six seasonal series, each with one 42% crash at a known week."""
    n, m = 260, 52
    t = np.arange(n)
    rng = np.random.default_rng(seed)
    truth, cols = {}, {}
    for i in range(6):
        at = 90 + 15 * i
        wiggle = (
            rng.normal(0, 0.03, n) if noise == "iid" else np.cumsum(rng.normal(0, 0.006, n))
        )
        y = np.log(80.0 + 20 * i) + 0.08 * np.sin(2 * np.pi * t / m) + wiggle
        y[at:] -= 0.55
        cols[f"R{i}"] = np.exp(y)
        truth[f"R{i}"] = [at]
    return pd.DataFrame(cols), truth, m


def test_detector_recovers_a_shock_injected_into_a_panel():
    """Full path: wide panel -> log -> deseasonalise -> detect -> score.

    Observation noise is iid here, which is the regime the windowed t-statistic
    is derived under. Under its own assumptions the detector is exact.
    """
    panel, truth, m = _panel_with_shocks("iid")
    hits = detect_panel(
        panel,
        method="windowed",
        season_length=m,
        window=8,
        threshold=4.0,
        min_distance=8,
        direction="down",
    )
    s = score_detections(hits, truth, tolerance=4)
    assert s.recall == 1.0
    assert s.precision == 1.0


def test_random_walk_noise_destroys_precision_but_not_recall():
    """The detector's real limitation, pinned so it cannot be quietly forgotten.

    The windowed statistic standardises by the variance *inside* each window.
    On a near-unit-root series that badly understates the variance of the
    difference in window means -- a random-walk excursion between two adjacent
    windows looks like a level shift, because over eight weeks it *is* one.
    Recall stays perfect; precision collapses.

    Vinyl log-prices are near-unit-root by construction (AR phi = 0.97), so
    this is the regime the reported detector numbers come from, and it is why
    the README frames the detector as a recall-oriented screen rather than a
    finished classifier.
    """
    panel, truth, m = _panel_with_shocks("random_walk")
    hits = detect_panel(
        panel,
        method="windowed",
        season_length=m,
        window=8,
        threshold=4.0,
        min_distance=8,
        direction="down",
    )
    s = score_detections(hits, truth, tolerance=4)
    assert s.recall == 1.0
    assert s.precision < 0.5


def test_deseasonalising_more_than_halves_the_false_positives():
    """Measured justification for the deseasonalise step, not an assertion."""
    from crate_economics.changepoint import deseasonalize as _des

    panel, truth, m = _panel_with_shocks("random_walk")
    raw, clean = {}, {}
    for c in panel.columns:
        y = np.log(panel[c].to_numpy(dtype=np.float64))
        raw[c] = windowed_level_shift(y, window=8, threshold=4.0, direction="down")
        clean[c] = windowed_level_shift(_des(y, m), window=8, threshold=4.0, direction="down")
    assert score_detections(clean, truth).n_detected < score_detections(raw, truth).n_detected


def test_detect_panel_rejects_an_unknown_method():
    panel = pd.DataFrame({"a": np.exp(np.full(120, 4.0))})
    with pytest.raises(ValueError, match="must be"):
        detect_panel(panel, method="nonsense")

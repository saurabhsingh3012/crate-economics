"""Tests for the real-price client's pure logic (no network).

The network call itself isn't tested (CI has none, live data is
non-deterministic); what's tested is the log-log fit used to compare the real
scarcity->price slope against the simulator's assumption, and the observation
mapper's derived fields.
"""

from __future__ import annotations

import math

from crate_economics.discogs import PriceObservation, fit_loglog


def test_fit_loglog_recovers_a_known_line() -> None:
    # y = 2 - 0.5 x exactly; fit must recover it with r = -1
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [2.0 - 0.5 * xi for xi in x]
    intercept, slope, r = fit_loglog(x, y)
    assert math.isclose(slope, -0.5, abs_tol=1e-9)
    assert math.isclose(intercept, 2.0, abs_tol=1e-9)
    assert math.isclose(r, -1.0, abs_tol=1e-9)


def test_fit_loglog_zero_slope_for_flat_data() -> None:
    intercept, slope, r = fit_loglog([1, 2, 3, 4], [5, 5, 5, 5])
    assert math.isclose(slope, 0.0, abs_tol=1e-9)
    assert math.isclose(intercept, 5.0, abs_tol=1e-9)
    assert r == 0.0  # no variance in y -> correlation undefined, returned as 0


def test_fit_loglog_degenerate_input() -> None:
    assert fit_loglog([], []) == (0.0, 0.0, 0.0)
    assert fit_loglog([1.0], [2.0]) == (0.0, 0.0, 0.0)


def test_price_observation_want_have_ratio() -> None:
    o = PriceObservation(
        release_id=1,
        title="X",
        artist="Y",
        year=2007,
        lowest_price=75.0,
        num_for_sale=17,
        have=100,
        want=40,
    )
    assert math.isclose(o.want_have_ratio, 0.4)


def test_price_observation_ratio_none_when_no_owners() -> None:
    o = PriceObservation(
        release_id=1,
        title="X",
        artist="Y",
        year=None,
        lowest_price=None,
        num_for_sale=None,
        have=0,
        want=5,
    )
    assert o.want_have_ratio is None


def test_price_observation_as_row_roundtrips_fields() -> None:
    o = PriceObservation(
        release_id=42,
        title="Kind of Blue",
        artist="Miles Davis",
        year=1959,
        lowest_price=22.73,
        num_for_sale=9,
        have=2349,
        want=1867,
    )
    row = o.as_row()
    assert row["release_id"] == 42
    assert row["lowest_price"] == 22.73
    assert row["have"] == 2349
    assert math.isclose(row["want_have_ratio"], 1867 / 2349)

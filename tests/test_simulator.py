"""Simulator determinism and structure.

SYNTHETIC DATA throughout -- that is the point of the module under test.

Determinism matters more here than it looks. Every headline number in the
README is measured on the output of `simulate_market(SimulatorConfig(seed=...))`
and is therefore only reproducible if that call is reproducible. If a stray
``np.random`` call or a dict-ordering dependency crept in, the README would
quietly stop matching the code and there would be no signal that it had.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crate_economics.simulator import (
    GOLDMINE_GRADES,
    GOLDMINE_MULTIPLIERS,
    SimulatorConfig,
    seasonal_profile,
    simulate_market,
)

SMALL = SimulatorConfig(n_releases=10, n_weeks=120, seed=1234)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_same_seed_reproduces_every_output_exactly():
    a = simulate_market(SMALL)
    b = simulate_market(SMALL)
    pd.testing.assert_frame_equal(a.price_index, b.price_index)
    pd.testing.assert_frame_equal(a.latent, b.latent)
    pd.testing.assert_frame_equal(a.releases, b.releases)
    pd.testing.assert_frame_equal(a.transactions, b.transactions)
    pd.testing.assert_frame_equal(a.events, b.events)


def test_same_seed_reproduces_across_a_fresh_config_object():
    """A new but equal config must give the same market.

    Guards against state living on the config object rather than in the seed.
    """
    a = simulate_market(SimulatorConfig(n_releases=6, n_weeks=110, seed=99))
    b = simulate_market(SimulatorConfig(n_releases=6, n_weeks=110, seed=99))
    np.testing.assert_array_equal(a.price_index.to_numpy(), b.price_index.to_numpy())


def test_different_seeds_give_different_markets():
    a = simulate_market(SimulatorConfig(n_releases=10, n_weeks=120, seed=1))
    b = simulate_market(SimulatorConfig(n_releases=10, n_weeks=120, seed=2))
    assert not np.allclose(a.price_index.to_numpy(), b.price_index.to_numpy())


def test_intervening_global_random_calls_do_not_affect_output():
    """The simulator must use its own Generator, not the legacy global state."""
    a = simulate_market(SMALL)
    np.random.seed(0)
    np.random.normal(size=1000)
    b = simulate_market(SMALL)
    np.testing.assert_array_equal(a.price_index.to_numpy(), b.price_index.to_numpy())


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------


def test_panel_is_labelled_synthetic():
    """Downstream code must be able to assert this programmatically."""
    assert simulate_market(SMALL).is_synthetic is True


def test_shapes_and_index():
    p = simulate_market(SMALL)
    assert p.price_index.shape == (SMALL.n_weeks, SMALL.n_releases)
    assert p.latent.shape == (SMALL.n_weeks, SMALL.n_releases)
    assert len(p.releases) == SMALL.n_releases
    assert list(p.price_index.columns) == list(p.latent.columns)
    assert p.price_index.index.equals(p.latent.index)


def test_price_index_is_positive_and_finite_everywhere():
    """A NaN or a non-positive price would break LogTarget and every model."""
    v = simulate_market(SMALL).price_index.to_numpy()
    assert np.isfinite(v).all()
    assert (v > 0).all()


def test_transactions_use_only_goldmine_grades():
    tx = simulate_market(SMALL).transactions
    assert set(tx["grade"].unique()) <= set(GOLDMINE_GRADES)
    assert (tx["price"] > 0).all()


def test_deconditioning_uses_the_published_ladder():
    """nm_equivalent must be price / published multiplier, exactly."""
    tx = simulate_market(SMALL).transactions
    mult = tx["grade"].map(GOLDMINE_MULTIPLIERS).astype(float).to_numpy()
    np.testing.assert_allclose(
        tx["nm_equivalent"].to_numpy(), tx["price"].to_numpy() / mult, rtol=1e-12
    )


def test_grade_ladder_is_monotone_in_condition():
    """VG+ must be worth less than NM, and so on down the ladder."""
    vals = [GOLDMINE_MULTIPLIERS[g] for g in GOLDMINE_GRADES]
    assert vals == sorted(vals, reverse=True)


def test_scarcity_drives_price_and_liquidity_in_the_expected_direction():
    """Rarer pressings are dearer and trade less. The core economic assumption.

    Correlated in **logs**, because that is the form the relationship is
    modelled in: ``log10(price) = a - b * log10(qty)``. The raw Pearson
    correlation is only about -0.48, which says nothing bad about the model --
    it says a log-linear relationship is not a linear one.
    """
    r = simulate_market(SimulatorConfig(n_releases=80, n_weeks=60, seed=7)).releases
    log_corr = np.corrcoef(
        np.log10(r["pressing_qty"].to_numpy()), np.log10(r["base_nm_price"].to_numpy())
    )[0, 1]
    assert log_corr < -0.85
    assert r["scarcity"].corr(r["sales_per_week"]) < -0.5


def test_events_are_ground_truth_with_valid_indices():
    p = simulate_market(SimulatorConfig(n_releases=60, n_weeks=260, seed=3))
    ev = p.events
    assert set(ev["kind"].unique()) <= {"repress", "demand_spike"}
    assert ev["week_index"].between(0, p.config.n_weeks - 1).all()
    assert set(ev["release_id"]) <= set(p.price_index.columns)
    # repressings are price crashes, spikes are jumps -- signs must be right,
    # otherwise the change-point scoring is testing the wrong thing
    assert (ev.loc[ev["kind"] == "repress", "magnitude"] < 0).all()
    assert (ev.loc[ev["kind"] == "demand_spike", "magnitude"] > 0).all()


def test_only_expensive_releases_get_repressed():
    """Labels reissue records that are expensive because they are scarce."""
    p = simulate_market(SimulatorConfig(n_releases=80, n_weeks=260, seed=21))
    rep = p.events[p.events["kind"] == "repress"]["release_id"].unique()
    if len(rep) == 0:
        pytest.skip("no repressings drawn at this seed")
    prices = p.releases.set_index("release_id")["base_nm_price"]
    threshold = float(np.percentile(prices.to_numpy(), p.config.repress_eligible_pctile))
    assert (prices.loc[rep] >= threshold).all()


# ---------------------------------------------------------------------------
# Seasonality
# ---------------------------------------------------------------------------


def test_seasonal_profile_is_mean_centred():
    """Otherwise seasonality would be partly confounded with the trend."""
    prof = seasonal_profile()
    assert prof[1:].mean() == pytest.approx(0.0, abs=1e-12)


def test_seasonal_profile_peaks_and_troughs_land_on_the_right_weeks():
    """RSD (wk 16) and December (wk ~50) up; January (wk 3) down."""
    prof = seasonal_profile()
    assert prof[16] > 0
    assert prof[50] > 0
    assert prof[3] < 0
    assert prof[3] == min(prof[1:])


def test_seasonal_profile_uses_circular_distance():
    """December and January are neighbours, not 51 weeks apart.

    Tested differentially against a linear-distance version of the same
    construction, because the absolute size of the week-52-to-week-1 step is
    *not* a useful check: that transition runs from the December peak straight
    into the January slump, so it is legitimately the steepest gradient in the
    year. The meaningful question is whether it is steeper than it needs to be,
    which is what a non-circular implementation would cause.
    """
    prof = seasonal_profile()
    weeks = np.arange(1, 54, dtype=float)

    def linear_bump(centre, width, height):
        return height * np.exp(-0.5 * (np.abs(weeks - centre) / width) ** 2)

    linear = (
        linear_bump(16.0, 1.6, 0.055)
        + linear_bump(47.0, 1.2, 0.050)
        + linear_bump(50.5, 2.0, 0.065)
        + linear_bump(3.0, 2.5, -0.055)
        + linear_bump(30.0, 4.0, -0.030)
    )
    linear = linear - linear.mean()
    assert abs(prof[1] - prof[52]) < abs(linear[0] - linear[51])

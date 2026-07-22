"""Synthetic vinyl resale market simulator.

============================================================================
EVERYTHING THIS MODULE PRODUCES IS SYNTHETIC. IT IS NOT REAL MARKET DATA.
No Discogs, eBay, or Popsike data is used anywhere in this project. Every
price, sale, and shock below is generated from the parametric model in this
file. Any accuracy number measured on this data describes how the forecasters
behave on *this simulator*, not on the real vinyl market.
============================================================================

Why simulate at all
-------------------
The Discogs API is the natural data source and it is not reachable from this
environment. Rather than ship a project with no measured results, the market is
modelled explicitly. That has a real methodological upside and a real cost, and
both are stated plainly:

Upside -- the data-generating process is known. That makes it possible to score
the change-point detector against *ground-truth* repress dates (see
``MarketPanel.events``), to check that a forecaster recovers a known trend, and
to know exactly which dynamics each model is and is not capturing. With real
scraped data none of that is available.

Cost -- the simulator cannot surprise you. It contains the dynamics I chose to
put in it, so a model that does well here has demonstrated that it handles
*those* dynamics, and nothing more. Real markets contain regime changes nobody
parameterised. Results here are a lower bound on the difficulty of the real
problem. See ROADMAP.md for the plan to re-run this against real data.

The dynamics modelled, and why each one is in here
--------------------------------------------------
Each of the following is a documented feature of the physical-media collectors'
market, not an arbitrary modelling choice:

1. **Scarcity sets the price level.** Pressing quantity is the dominant driver
   of a record's floor. The relationship is roughly log-linear -- a record
   pressed 1,000 times is not 100x the price of one pressed 100,000 times, it
   is more like 8-15x -- so the model is linear in log(price) vs log(quantity).

2. **Condition grading creates a multiplicative price ladder.** The Goldmine
   Standard is the grading vocabulary the entire US collectors' market prices
   in. Its long-quoted rules of thumb put VG+ at roughly half of Near Mint and
   VG at roughly a quarter. Because the ladder is *multiplicative*, it becomes
   an additive offset in log space, which is one of two reasons this simulator
   works in logs.

3. **The condition ladder steepens with scarcity.** For a common record a
   beaten-up copy is nearly worthless because a clean one is one click away.
   For a genuine rarity, condition matters proportionally *less* at the bottom
   -- a VG copy of something with 12 known copies still sells. Modelled by
   compressing the grade discounts for scarce releases.

4. **Repressings crash the price of the original.** This is the single most
   violent regular event in the market. A label reissues a title that had been
   trading at $200 and within weeks the original is at $90. Two details matter:
   the drop is abrupt (a level shift, not a trend), and it is *partially*
   recovered, because collectors re-establish a premium for the original
   pressing over the following months. It never returns to the old level.

5. **Demand spikes are asymmetric to repress crashes.** An artist dies, a song
   lands in a prestige-TV sync, an anniversary hits. Price jumps within days,
   then decays over weeks -- but settles *above* where it started, because the
   event permanently expanded the buyer pool. Modelled as a jump with
   exponential decay to a positive permanent component.

6. **Annual seasonality is real and event-driven.** Record Store Day (April),
   RSD Black Friday (late November), and Q4 gifting all lift prices; January
   is a slump as gift recipients resell and buyers are broke; summer is soft.
   This is a 52-week cycle keyed to ISO week number, not a generic sinusoid.

7. **Seasonality is stronger for cheap records than rare ones.** Common records
   are gift purchases and follow the retail calendar. A $600 first pressing
   sells whenever a copy surfaces, to a buyer who has been waiting a year.
   Modelled by scaling seasonal amplitude down with price level.

8. **Prices are highly persistent -- close to a random walk.** Implemented as a
   near-unit-root AR(1) around the trend. This is why the naive baseline in
   this project is genuinely hard to beat, and any honest reading of the
   results has to start there.

9. **Noise is heteroscedastic.** A record that trades 40 times a week has a
   tight, well-discovered price. One that trades twice a month is priced by
   whoever happened to be bidding, and its observed price is far noisier.
   Volatility therefore scales with illiquidity. Volatility also *clusters*:
   it is elevated for some weeks after a shock, while the market re-prices.

10. **Trading is sparse and grade-mixed.** Observations are individual
    transactions at assorted grades, not a clean price series. Recovering a
    comparable weekly series from that is part of the problem, and is done by
    de-conditioning each sale to an NM-equivalent price before aggregating --
    which is essentially what a real price guide does.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray

__all__ = [
    "GOLDMINE_GRADES",
    "GOLDMINE_MULTIPLIERS",
    "SimulatorConfig",
    "MarketPanel",
    "simulate_market",
    "seasonal_profile",
]

FloatArray = NDArray[np.float64]

#: Goldmine Standard grades, best to worst. "M" (Mint) in practice means
#: still-sealed or indistinguishable from it; most graders will not award it.
GOLDMINE_GRADES: tuple[str, ...] = ("M", "NM", "VG+", "VG", "G+", "G")

#: Price multipliers relative to Near Mint (NM = 1.00).
#:
#: These follow the rules of thumb the Goldmine price guides have used for
#: decades: VG+ at about half of NM, VG at about a quarter, Good at roughly a
#: tenth. They are approximations of a convention, not measurements -- the real
#: ladder varies by genre and by how badly the buyer wants the record. They are
#: used here both to *generate* transaction prices and to *de-condition* them
#: back to an NM-equivalent index, which mirrors how a real price guide
#: normalises mixed-grade sales.
GOLDMINE_MULTIPLIERS: dict[str, float] = {
    "M": 1.35,
    "NM": 1.00,
    "VG+": 0.50,
    "VG": 0.25,
    "G+": 0.15,
    "G": 0.10,
}

#: Empirical-ish mix of grades among records that actually change hands.
#: Sealed Mint copies are rare; most trade is NM/VG+. Beaten copies of anything
#: common rarely sell at all, which is why G is thin.
_GRADE_MIX: dict[str, float] = {
    "M": 0.04,
    "NM": 0.30,
    "VG+": 0.38,
    "VG": 0.19,
    "G+": 0.06,
    "G": 0.03,
}


def seasonal_profile(n_weeks_iso: int = 53) -> FloatArray:
    """Annual seasonal effect in log points, indexed by ISO week number.

    Returned array has length ``n_weeks_iso + 1``; index 0 is unused so that
    ISO week ``w`` can be looked up directly as ``profile[w]``.

    Built from named calendar events rather than a generic sinusoid, because
    the real seasonality in this market is spiky and event-driven -- a smooth
    sine wave would understate Record Store Day and overstate the shoulders.
    Each event is a Gaussian bump on the circular week axis so the profile is
    continuous rather than blocky.

    The profile is mean-centred so it contributes no net drift over a year;
    otherwise it would be partially confounded with the secular trend.
    """
    weeks = np.arange(1, n_weeks_iso + 1, dtype=np.float64)

    def bump(centre: float, width: float, height: float) -> FloatArray:
        # Circular distance on a 52-week year, so December and January are
        # neighbours rather than 51 weeks apart.
        d = np.abs(weeks - centre)
        d = np.minimum(d, 52.0 - d)
        return height * np.exp(-0.5 * (d / width) ** 2)

    effect = (
        # Record Store Day, third Saturday of April. Foot traffic in shops
        # spikes and the secondary market follows.
        bump(centre=16.0, width=1.6, height=0.055)
        # RSD Black Friday.
        + bump(centre=47.0, width=1.2, height=0.050)
        # December gifting.
        + bump(centre=50.5, width=2.0, height=0.065)
        # January: buyers are broke and gift recipients are reselling.
        + bump(centre=3.0, width=2.5, height=-0.055)
        # Summer doldrums.
        + bump(centre=30.0, width=4.0, height=-0.030)
    )
    profile = np.zeros(n_weeks_iso + 1, dtype=np.float64)
    profile[1:] = effect - effect.mean()
    return profile


@dataclass(frozen=True)
class SimulatorConfig:
    """Parameters for the synthetic market. Defaults produce ~5 years weekly.

    Every default here is a judgement call about plausible magnitudes, not a
    fitted value. They are grouped and commented so a reader can see which
    number drives which dynamic and change it.
    """

    n_releases: int = 120
    n_weeks: int = 260  # 5 years of weekly observations
    start_date: str = "2019-01-07"  # a Monday
    seed: int = 20240517

    # --- price level / scarcity ------------------------------------------
    # log10(pressing quantity) ranges over roughly 2.7 (500 copies) to 5.3
    # (200k copies).
    log10_qty_min: float = 2.7
    log10_qty_max: float = 5.3
    # log10(NM price) = intercept - slope * log10(qty). slope ~0.55 gives an
    # order-of-magnitude price spread across the quantity range, which matches
    # the rough shape of real price-vs-scarcity behaviour.
    price_intercept: float = 4.05
    price_slope: float = 0.55
    price_noise_sd: float = 0.16  # unexplained desirability (artist, genre, hype)

    # --- trend ------------------------------------------------------------
    # Secular vinyl-revival drift, annualised log growth. Mean positive, but
    # heterogeneous: some titles cool off.
    trend_mean_annual: float = 0.045
    trend_sd_annual: float = 0.070

    # --- persistence / stochastic component -------------------------------
    # AR(1) coefficient on the deviation from trend. 0.97 weekly is highly
    # persistent (half-life ~23 weeks) without being an exact unit root.
    ar_phi: float = 0.97
    ar_sigma_base: float = 0.020

    # --- seasonality ------------------------------------------------------
    # Multiplier on the seasonal profile for the cheapest release; scaled down
    # toward `seasonal_amp_rare` for the most expensive.
    seasonal_amp_common: float = 1.35
    seasonal_amp_rare: float = 0.35

    # --- repress shocks ---------------------------------------------------
    # Only releases above this price percentile are worth repressing -- labels
    # reissue records that are expensive because they are scarce.
    repress_eligible_pctile: float = 55.0
    repress_hazard_per_week: float = 0.0022  # ~1 in 3.5 years for eligible titles
    repress_drop_min: float = 0.25  # 25% crash
    repress_drop_max: float = 0.55  # 55% crash
    repress_recovery_frac: float = 0.40  # fraction of the drop clawed back
    repress_recovery_halflife_wk: float = 14.0

    # --- demand spikes ----------------------------------------------------
    spike_hazard_per_week: float = 0.0030
    spike_jump_min: float = 0.15
    spike_jump_max: float = 0.80
    spike_permanent_frac: float = 0.28  # artist deaths re-rate a catalogue for good
    spike_decay_halflife_wk: float = 7.0

    # --- liquidity and observation noise ----------------------------------
    # Expected weekly sales scale with pressing quantity: common records trade
    # constantly, rarities occasionally.
    sales_per_week_min: float = 0.9
    sales_per_week_max: float = 26.0
    # Per-transaction log-price noise. Illiquid records are noisier.
    obs_noise_liquid: float = 0.055
    obs_noise_illiquid: float = 0.175
    # Volatility clustering after a shock.
    shock_vol_multiplier: float = 2.1
    shock_vol_halflife_wk: float = 6.0

    # --- grading ----------------------------------------------------------
    # Grade discounts are compressed for scarce records (see module docstring
    # point 3). 1.0 = full Goldmine ladder, lower = compressed toward NM.
    grade_compression_rare: float = 0.62
    grade_compression_common: float = 1.0


@dataclass
class MarketPanel:
    """Output of :func:`simulate_market`.

    Attributes
    ----------
    releases:
        One row per release: id, artist/title labels, pressing quantity,
        base NM price, liquidity, and the seasonal/grade parameters used.
    transactions:
        Long-format individual sales: ``date``, ``release_id``, ``grade``,
        ``price``. This is the closest analogue to raw scraped sales data.
    price_index:
        Wide DataFrame (rows = week, columns = release_id) of the
        **NM-equivalent** weekly price index recovered from ``transactions``
        by de-conditioning each sale. This is what the forecasters consume.
    latent:
        Wide DataFrame of the *true* latent NM price with no observation
        noise. Available only because this is synthetic; used for diagnostics
        and to compute an oracle error floor. Never given to a forecaster.
    events:
        Ground-truth shocks: ``release_id``, ``date``, ``week_index``,
        ``kind`` ("repress" or "demand_spike"), ``magnitude`` (signed, in log
        points). Used to score the change-point detector.
    config:
        The `SimulatorConfig` used.
    """

    releases: pd.DataFrame
    transactions: pd.DataFrame
    price_index: pd.DataFrame
    latent: pd.DataFrame
    events: pd.DataFrame
    config: SimulatorConfig = field(repr=False)

    @property
    def is_synthetic(self) -> bool:
        """Always True. Present so downstream code can assert on it.

        Any pipeline that ends up reporting these numbers should be able to
        check, programmatically, that they came from the simulator.
        """
        return True


_ARTIST_WORDS_A = (
    "Velvet",
    "Crimson",
    "Neon",
    "Paper",
    "Iron",
    "Glass",
    "Silver",
    "Hollow",
    "Golden",
    "Quiet",
    "Electric",
    "Marble",
    "Ash",
    "Wild",
    "Sable",
    "Bitter",
)
_ARTIST_WORDS_B = (
    "Cathedral",
    "Orchestra",
    "Divide",
    "Union",
    "Circuit",
    "Harbour",
    "Choir",
    "Foundry",
    "Signal",
    "Machine",
    "Parade",
    "Cartel",
    "Bloom",
    "Society",
)
_TITLE_WORDS = (
    "Nightshift",
    "Slow Burn",
    "Blue Hour",
    "After Rain",
    "Loose Ends",
    "Static",
    "Northbound",
    "Long Division",
    "Small Hours",
    "Undertow",
    "Firebreak",
    "Second Sun",
    "Low Tide",
    "Paper Cities",
    "Dust and Wire",
)


def _make_labels(rng: np.random.Generator, n: int) -> tuple[list[str], list[str]]:
    """Human-readable fake artist/title labels.

    Deliberately invented word-pairs rather than real artists and albums: a
    synthetic dataset that carries real album names invites someone to read the
    prices as real. These are obviously fictional.
    """
    artists = [f"{rng.choice(_ARTIST_WORDS_A)} {rng.choice(_ARTIST_WORDS_B)}" for _ in range(n)]
    titles = [str(rng.choice(_TITLE_WORDS)) for _ in range(n)]
    return artists, titles


def _shock_path(
    n_weeks: int,
    onset: int,
    magnitude: float,
    permanent_frac: float,
    halflife_wk: float,
) -> FloatArray:
    """Additive log-price path for one shock: jump then exponential relaxation.

    At ``onset`` the level moves by ``magnitude`` (signed, log points). It then
    relaxes exponentially toward ``permanent_frac * magnitude``, which is the
    part that never comes back.

    This shape is shared by repressings (magnitude negative, a chunk of the
    crash is permanent) and demand spikes (magnitude positive, a chunk of the
    gain is permanent). The asymmetry between the two is in the *parameters*,
    not the functional form -- repressings retain more of their move
    (``1 - recovery_frac``) than spikes do, because added supply is permanent
    whereas attention is not.
    """
    path = np.zeros(n_weeks, dtype=np.float64)
    if onset >= n_weeks:
        return path
    t = np.arange(n_weeks - onset, dtype=np.float64)
    decay = 0.5 ** (t / halflife_wk)
    permanent = permanent_frac * magnitude
    path[onset:] = permanent + (magnitude - permanent) * decay
    return path


def simulate_market(config: SimulatorConfig | None = None) -> MarketPanel:
    """Generate a synthetic panel of vinyl releases with weekly transactions.

    SYNTHETIC DATA. See the module docstring. Nothing here is measured from a
    real marketplace.

    The generative process, in order:

    1. Draw release characteristics (pressing quantity -> base NM price ->
       liquidity -> seasonal amplitude -> grade compression).
    2. Build the latent log NM price path per release as
       ``level + trend + seasonality + AR(1) deviation + shock paths``.
    3. Draw a Poisson number of weekly transactions, each at a Goldmine grade,
       each priced at the latent level times the grade multiplier times
       heteroscedastic lognormal noise.
    4. Recover a weekly NM-equivalent index from those transactions by
       dividing out the grade multiplier and taking the weekly median.

    Step 4 is the only part a real pipeline would also have to do, and it is
    done with the *published* Goldmine multipliers rather than the (slightly
    different, scarcity-compressed) ones used to generate the data. That
    mismatch is intentional: in the real market you never know the true
    condition ladder for a given record, so the de-conditioning step is
    itself a source of error, and the forecasters should have to live with it.
    """
    cfg = config if config is not None else SimulatorConfig()
    rng = np.random.default_rng(cfg.seed)
    n_r, n_w = cfg.n_releases, cfg.n_weeks

    dates = pd.date_range(start=cfg.start_date, periods=n_w, freq="7D")
    iso_weeks = np.array([d.isocalendar()[1] for d in dates], dtype=int)
    profile = seasonal_profile()
    season_base = profile[iso_weeks]  # length n_w

    # ---- 1. release characteristics -------------------------------------
    log10_qty = rng.uniform(cfg.log10_qty_min, cfg.log10_qty_max, size=n_r)
    pressing_qty = np.round(10.0**log10_qty).astype(int)

    log10_price = (
        cfg.price_intercept
        - cfg.price_slope * log10_qty
        + rng.normal(0.0, cfg.price_noise_sd, size=n_r)
    )
    base_nm_price = 10.0**log10_price

    # Scarcity score in [0, 1]: 1 = rarest. Drives seasonality damping, grade
    # compression, liquidity and noise together, because in the real market
    # these all co-move with scarcity.
    scarcity = (cfg.log10_qty_max - log10_qty) / (cfg.log10_qty_max - cfg.log10_qty_min)
    scarcity = np.clip(scarcity, 0.0, 1.0)

    # Liquidity: common records trade a lot. Log-interpolated on scarcity.
    sales_lambda = cfg.sales_per_week_max ** (1.0 - scarcity) * (
        cfg.sales_per_week_min**scarcity
    )

    seasonal_amp = cfg.seasonal_amp_common + scarcity * (
        cfg.seasonal_amp_rare - cfg.seasonal_amp_common
    )
    grade_compression = cfg.grade_compression_common + scarcity * (
        cfg.grade_compression_rare - cfg.grade_compression_common
    )
    obs_noise = cfg.obs_noise_liquid + scarcity * (
        cfg.obs_noise_illiquid - cfg.obs_noise_liquid
    )
    ar_sigma = cfg.ar_sigma_base * (0.6 + 1.1 * scarcity)

    trend_weekly = rng.normal(cfg.trend_mean_annual, cfg.trend_sd_annual, size=n_r) / 52.0

    artists, titles = _make_labels(rng, n_r)
    release_ids = [f"R{i:04d}" for i in range(n_r)]

    # ---- 2. latent log price paths --------------------------------------
    latent_log = np.zeros((n_w, n_r), dtype=np.float64)
    shock_vol = np.zeros((n_w, n_r), dtype=np.float64)
    event_rows: list[dict[str, object]] = []

    price_threshold = float(np.percentile(base_nm_price, cfg.repress_eligible_pctile))
    t_grid = np.arange(n_w, dtype=np.float64)

    for j in range(n_r):
        level = np.log(base_nm_price[j])
        trend = trend_weekly[j] * t_grid
        season = seasonal_amp[j] * season_base

        # Near-unit-root AR(1) deviation. Generated recursively rather than
        # with a closed form because the innovations are also used to set the
        # observation-noise clustering below.
        dev = np.zeros(n_w, dtype=np.float64)
        eps = rng.normal(0.0, ar_sigma[j], size=n_w)
        for t in range(1, n_w):
            dev[t] = cfg.ar_phi * dev[t - 1] + eps[t]

        shocks = np.zeros(n_w, dtype=np.float64)
        vol_bump = np.zeros(n_w, dtype=np.float64)

        # Repressings: only plausible for titles expensive enough to be worth
        # reissuing. Arrivals are Bernoulli per week (a discrete hazard).
        if base_nm_price[j] >= price_threshold:
            hits = rng.random(n_w) < cfg.repress_hazard_per_week
            for onset in np.flatnonzero(hits):
                drop = -rng.uniform(cfg.repress_drop_min, cfg.repress_drop_max)
                mag = float(np.log1p(drop))  # convert % crash to log points
                shocks += _shock_path(
                    n_w,
                    int(onset),
                    mag,
                    permanent_frac=1.0 - cfg.repress_recovery_frac,
                    halflife_wk=cfg.repress_recovery_halflife_wk,
                )
                vol_bump += _shock_path(n_w, int(onset), 1.0, 0.0, cfg.shock_vol_halflife_wk)
                event_rows.append(
                    {
                        "release_id": release_ids[j],
                        "week_index": int(onset),
                        "date": dates[int(onset)],
                        "kind": "repress",
                        "magnitude": mag,
                    }
                )

        # Demand spikes: any release can catch fire.
        hits = rng.random(n_w) < cfg.spike_hazard_per_week
        for onset in np.flatnonzero(hits):
            jump = rng.uniform(cfg.spike_jump_min, cfg.spike_jump_max)
            mag = float(np.log1p(jump))
            shocks += _shock_path(
                n_w,
                int(onset),
                mag,
                permanent_frac=cfg.spike_permanent_frac,
                halflife_wk=cfg.spike_decay_halflife_wk,
            )
            vol_bump += _shock_path(n_w, int(onset), 1.0, 0.0, cfg.shock_vol_halflife_wk)
            event_rows.append(
                {
                    "release_id": release_ids[j],
                    "week_index": int(onset),
                    "date": dates[int(onset)],
                    "kind": "demand_spike",
                    "magnitude": mag,
                }
            )

        latent_log[:, j] = level + trend + season + dev + shocks
        shock_vol[:, j] = np.clip(vol_bump, 0.0, 1.0)

    latent_price = np.exp(latent_log)

    # ---- 3. transactions -------------------------------------------------
    grades = np.array(GOLDMINE_GRADES)
    grade_probs = np.array([_GRADE_MIX[g] for g in GOLDMINE_GRADES], dtype=np.float64)
    grade_probs = grade_probs / grade_probs.sum()
    # log multiplier per grade, before scarcity compression
    log_mult = np.array(
        [np.log(GOLDMINE_MULTIPLIERS[g]) for g in GOLDMINE_GRADES], dtype=np.float64
    )

    # Demand is itself seasonal: more sales happen at RSD and in December, not
    # just higher prices. Scaled off the same profile.
    demand_mult = np.exp(1.8 * season_base)

    tx_dates: list[np.datetime64] = []
    tx_release: list[str] = []
    tx_grade: list[str] = []
    tx_price: list[float] = []

    for j in range(n_r):
        counts = rng.poisson(sales_lambda[j] * demand_mult)
        total = int(counts.sum())
        if total == 0:
            continue
        week_of = np.repeat(np.arange(n_w), counts)
        g_idx = rng.choice(len(grades), size=total, p=grade_probs)
        # Compressed grade ladder for scarce records.
        eff_log_mult = log_mult[g_idx] * grade_compression[j]
        sigma = obs_noise[j] * (1.0 + (cfg.shock_vol_multiplier - 1.0) * shock_vol[week_of, j])
        noise = rng.normal(0.0, sigma)
        prices = np.exp(latent_log[week_of, j] + eff_log_mult + noise)

        tx_dates.append(dates.values[week_of])
        tx_release.extend([release_ids[j]] * total)
        tx_grade.extend(grades[g_idx].tolist())
        tx_price.append(prices)

    transactions = pd.DataFrame(
        {
            "date": np.concatenate(tx_dates),
            "release_id": tx_release,
            "grade": pd.Categorical(tx_grade, categories=list(GOLDMINE_GRADES)),
            "price": np.round(np.concatenate(tx_price), 2),
        }
    ).sort_values(["release_id", "date"], kind="stable", ignore_index=True)

    # ---- 4. de-condition to an NM-equivalent weekly index ----------------
    # Divide out the *published* Goldmine multiplier (not the scarcity-adjusted
    # one actually used above) -- see the function docstring for why the
    # mismatch is deliberate.
    published_mult = transactions["grade"].map(GOLDMINE_MULTIPLIERS).astype(float)
    transactions["nm_equivalent"] = transactions["price"] / published_mult.to_numpy()

    # Median, not mean: a single mis-graded or wildly optimistic sale should not
    # move the index. Real price guides use robust central tendency for the same
    # reason.
    wide = (
        transactions.pivot_table(
            index="date",
            columns="release_id",
            values="nm_equivalent",
            aggfunc="median",
        )
        .reindex(index=dates)
        .reindex(columns=release_ids)
    )

    # Weeks with no sales are genuinely missing, not zero. Interpolate linearly
    # in log space and forward/back fill the edges: a flat carry-forward is what
    # a price guide does, and log-space interpolation keeps the series positive.
    filled = np.log(wide)
    filled = filled.interpolate(method="linear", limit_direction="both", axis=0)
    price_index = np.exp(filled)
    price_index.index.name = "date"
    price_index.columns.name = "release_id"

    latent = pd.DataFrame(latent_price, index=dates, columns=release_ids)
    latent.index.name = "date"
    latent.columns.name = "release_id"

    coverage = wide.notna().mean(axis=0).to_numpy()

    releases = pd.DataFrame(
        {
            "release_id": release_ids,
            "artist": artists,
            "title": titles,
            "pressing_qty": pressing_qty,
            "base_nm_price": np.round(base_nm_price, 2),
            "scarcity": np.round(scarcity, 4),
            "sales_per_week": np.round(sales_lambda, 2),
            "seasonal_amp": np.round(seasonal_amp, 3),
            "obs_noise_sd": np.round(obs_noise, 4),
            "trend_annual": np.round(trend_weekly * 52.0, 4),
            "week_coverage": np.round(coverage, 4),
        }
    )

    events = pd.DataFrame(
        event_rows,
        columns=["release_id", "week_index", "date", "kind", "magnitude"],
    )
    if not events.empty:
        events = events.sort_values(
            ["release_id", "week_index"], kind="stable", ignore_index=True
        )

    return MarketPanel(
        releases=releases,
        transactions=transactions,
        price_index=price_index,
        latent=latent,
        events=events,
        config=cfg,
    )

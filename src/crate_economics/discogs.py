"""Discogs marketplace client — real price and scarcity signals.

The simulator (simulator.py) assumes a specific relationship between a record's
scarcity and its price: log10(price) = intercept - slope * log10(quantity), with
slope ~0.55. That number was a judgement call. This client exists to *check it
against reality* — to pull real Discogs prices and scarcity proxies for a basket
of releases and see whether the assumed relationship actually holds.

It also doubles as the ingestion layer for real forecasting: run it weekly
(cron) and each snapshot appends a real price observation, building the time
series the forecasting models currently only see in simulation.

Auth: Discogs consumer key + secret (app-level; no user authorization needed for
public release + marketplace data). Rate limit: 60 req/min authenticated, so the
client sleeps ~1s between calls.

Scarcity proxy: Discogs `community.have` (how many users own the record). Fewer
owners ≈ rarer ≈ pricier, which is exactly the relationship the simulator
encodes. `num_for_sale` is current *listings* (liquidity), a noisier proxy, so
`have` is the primary axis and `num_for_sale` is reported alongside.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

API = "https://api.discogs.com"


@dataclass
class PriceObservation:
    """One real release's price + scarcity signals at pull time."""

    release_id: int
    title: str
    artist: str
    year: int | None
    lowest_price: float | None  # marketplace lowest, USD
    num_for_sale: int | None  # current listings (liquidity)
    have: int | None  # owners (scarcity proxy: fewer = rarer)
    want: int | None  # wanters (demand)

    @property
    def want_have_ratio(self) -> float | None:
        if self.have and self.want is not None and self.have > 0:
            return self.want / self.have
        return None

    def as_row(self) -> dict:
        return {
            "release_id": self.release_id,
            "title": self.title,
            "artist": self.artist,
            "year": self.year,
            "lowest_price": self.lowest_price,
            "num_for_sale": self.num_for_sale,
            "have": self.have,
            "want": self.want,
            "want_have_ratio": self.want_have_ratio,
        }


class DiscogsPrices:
    def __init__(
        self,
        consumer_key: str,
        consumer_secret: str,
        user_agent: str,
        min_interval: float = 1.05,
    ) -> None:
        self._auth = {"key": consumer_key, "secret": consumer_secret}
        self._ua = user_agent
        self._min_interval = min_interval
        self._last = 0.0

    def _get(self, path: str, params: dict | None = None) -> dict:
        # rate limit
        elapsed = time.monotonic() - self._last
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        url = f"{API}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode({**params, **self._auth})}"
        else:
            url = f"{url}?{urllib.parse.urlencode(self._auth)}"
        req = urllib.request.Request(url, headers={"User-Agent": self._ua})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    self._last = time.monotonic()
                    return json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                if e.code == 429 or 500 <= e.code < 600:
                    time.sleep(2.0**attempt)
                    continue
                raise
        raise RuntimeError(f"GET {path} failed")

    def find_release_id(self, query: str) -> int | None:
        data = self._get("/database/search", {"q": query, "type": "release", "per_page": 1})
        results = data.get("results", [])
        return results[0]["id"] if results else None

    def observe(self, release_id: int) -> PriceObservation:
        """Pull real price + scarcity + demand for a release."""
        rel = self._get(f"/releases/{release_id}")
        community = rel.get("community") or {}
        artists = rel.get("artists") or []

        lowest = rel.get("lowest_price")
        # marketplace/stats can carry a fresher lowest price
        try:
            stats = self._get(f"/marketplace/stats/{release_id}")
            sp = stats.get("lowest_price")
            if isinstance(sp, dict) and sp.get("value") is not None:
                lowest = sp["value"]
        except Exception:  # noqa: BLE001 -- stats is best-effort enrichment
            pass

        return PriceObservation(
            release_id=release_id,
            title=rel.get("title", ""),
            artist=artists[0]["name"] if artists else "",
            year=rel.get("year") or None,
            lowest_price=float(lowest) if lowest else None,
            num_for_sale=rel.get("num_for_sale"),
            have=community.get("have"),
            want=community.get("want"),
        )


def fit_loglog(x: list[float], y: list[float]) -> tuple[float, float, float]:
    """Least-squares fit of y = a + b*x. Returns (intercept, slope, pearson_r).

    A two-variable OLS done by hand -- keeping it dependency-free and auditable,
    since the whole point is to compare a real slope against the simulator's
    assumed one, and that comparison should be inspectable line by line.
    """
    import math

    n = len(x)
    if n < 2:
        return 0.0, 0.0, 0.0
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((xi - mx) ** 2 for xi in x)
    sxy = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y, strict=True))
    syy = sum((yi - my) ** 2 for yi in y)
    slope = sxy / sxx if sxx else 0.0
    intercept = my - slope * mx
    r = sxy / math.sqrt(sxx * syy) if sxx and syy else 0.0
    return intercept, slope, r

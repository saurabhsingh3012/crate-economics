"""Pull REAL Discogs prices and test the simulator's core assumption.

The simulator assumes price scales with scarcity as
    log10(price) = intercept - slope * log10(quantity),  slope ~= 0.55.
This script pulls a real cross-section of releases and fits the same log-log
relationship on real data -- using owner count (`have`) as the scarcity proxy --
to see whether the assumed slope is anywhere near reality.

It is also the ingestion entry point: each run appends a timestamped snapshot to
data/price_snapshots.jsonl, so running it weekly (cron) accumulates the real
price history the forecasting models currently only see in simulation.

Run:  python scripts/pull_real_prices.py
Needs DISCOGS_CONSUMER_KEY / DISCOGS_CONSUMER_SECRET in the environment or .env.
Writes under data/ (gitignored). Prints the real calibration result.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crate_economics.discogs import DiscogsPrices, fit_loglog  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# A basket spanning the scarcity range: ubiquitous reissues through scarcer
# titles. Deliberately diverse so real price-vs-scarcity has range to fit.
BASKET = [
    "Radiohead In Rainbows",
    "Pink Floyd Dark Side of the Moon",
    "Miles Davis Kind of Blue",
    "Fleetwood Mac Rumours",
    "Daft Punk Discovery",
    "Bjork Homogenic",
    "Nirvana Nevermind",
    "The Velvet Underground Nico",
    "Radiohead OK Computer",
    "Kendrick Lamar To Pimp a Butterfly",
    "Amy Winehouse Back to Black",
    "Bon Iver For Emma Forever Ago",
    "Michael Jackson Thriller",
    "The Beatles Abbey Road",
    "Led Zeppelin IV",
    "David Bowie Low",
    "Joy Division Unknown Pleasures",
    "Aphex Twin Selected Ambient Works",
    "My Bloody Valentine Loveless",
    "Boards of Canada Music Has the Right",
    "Portishead Dummy",
    "Massive Attack Mezzanine",
    "Talking Heads Remain in Light",
    "Stevie Wonder Songs in the Key of Life",
    "John Coltrane A Love Supreme",
    "Sufjan Stevens Illinois",
    "Frank Ocean Blonde",
    "Tame Impala Currents",
    "Burial Untrue",
    "Four Tet Rounds",
]


def _load_dotenv() -> None:
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip())


def main() -> int:
    _load_dotenv()
    key = os.environ.get("DISCOGS_CONSUMER_KEY")
    secret = os.environ.get("DISCOGS_CONSUMER_SECRET")
    if not (key and secret):
        print("Set DISCOGS_CONSUMER_KEY / DISCOGS_CONSUMER_SECRET (see .env.example).")
        return 1

    client = DiscogsPrices(key, secret, "crate-economics/0.1 (github.com/saurabhsingh3012)")
    DATA.mkdir(exist_ok=True)

    print(f"Pulling real Discogs prices for {len(BASKET)} releases (rate-limited, ~1-2 min)...")
    obs = []
    for q in BASKET:
        try:
            rid = client.find_release_id(q)
            if rid is None:
                print(f"  [miss] {q}")
                continue
            o = client.observe(rid)
            obs.append(o)
            print(
                f"  [ok] {o.artist[:20]:<20} {o.title[:28]:<29} "
                f"${o.lowest_price} have={o.have} want={o.want}"
            )
        except Exception as e:  # noqa: BLE001
            print(f"  [err] {q}: {str(e)[:50]}")

    # append snapshot (JSONL, one run per line-group) for time-series building
    with (DATA / "price_snapshots.jsonl").open("a") as f:
        for o in obs:
            f.write(json.dumps(o.as_row()) + "\n")

    # calibration: real price vs scarcity (owners), log-log
    usable = [o for o in obs if o.lowest_price and o.have and o.have > 0]
    print("\n" + "=" * 68)
    print("REAL DATA -- does price scale with scarcity as the simulator assumes?")
    print("=" * 68)
    print(f"  releases with price + owner data   {len(usable)} / {len(obs)}")
    if len(usable) >= 5:
        prices = [o.lowest_price for o in usable]
        log_have = [math.log10(o.have) for o in usable]
        log_price = [math.log10(o.lowest_price) for o in usable]
        intercept, slope, r = fit_loglog(log_have, log_price)
        print(
            f"  real price range                   "
            f"${min(prices):.2f} - ${max(prices):.2f} "
            f"({max(prices) / min(prices):.1f}x spread)"
        )
        print(f"  fit: log10(price) = {intercept:.2f} + ({slope:.2f}) * log10(owners)")
        print(f"  scarcity slope (real)              {slope:+.3f}")
        print(f"  correlation r                      {r:+.3f}")
        print("\n  Simulator assumes price FALLS with pressing quantity at slope")
        print("  ~-0.55 (rarer = pricier). Owner count is a scarcity proxy, so a")
        print(f"  NEGATIVE real slope here (got {slope:+.3f}) supports the simulator's")
        print("  direction; the magnitude is the thing to calibrate against.")
        print("\n  NOTE: this is a cross-section at one moment. Real *forecasting*")
        print("  needs history -- re-run weekly (cron) to accumulate it in")
        print("  data/price_snapshots.jsonl.")
        (DATA / "calibration.json").write_text(
            json.dumps(
                {
                    "n": len(usable),
                    "intercept": intercept,
                    "slope": slope,
                    "r": r,
                    "price_min": min(prices),
                    "price_max": max(prices),
                },
                indent=2,
            )
        )
    else:
        print("  too few usable observations to fit -- try a larger basket")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

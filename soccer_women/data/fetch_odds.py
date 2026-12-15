"""
Optional: pull Women's World Cup odds from The Odds API
(sport key `soccer_fifa_world_cup_womens`), reusing the men's client.

Not registered in data_jobs/odds_api/config.SUPPORTED_SPORTS on purpose, so
the twice-daily NFL/NBA job doesn't spend free-tier quota on it. Run by hand
(1 request per market). Writes soccer_women/data/odds/<UTC date>.json.

Usage:
    ODDS_API_KEY=... python -m soccer_women.data.fetch_odds [--markets h2h] [--outrights]
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from data_jobs.odds_api.client import BASE_URL, OddsAPIClient

SPORT_KEY = "soccer_fifa_world_cup_womens"
OUTRIGHT_KEY = "soccer_fifa_world_cup_womens_winner"
OUT_DIR = Path(__file__).resolve().parent / "odds"


def fetch(client: OddsAPIClient, sport_key: str, markets: str, regions: str = "us,uk,eu") -> list:
    resp = client._request_with_retry(
        f"{BASE_URL}/sports/{sport_key}/odds/",
        {"apiKey": client.api_key, "regions": regions, "markets": markets,
         "oddsFormat": "decimal", "dateFormat": "iso"},
    )
    print(f"{sport_key}: {len(resp.json())} events, "
          f"{resp.headers.get('x-requests-remaining', '?')} requests left")
    return resp.json()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", default="h2h")
    ap.add_argument("--outrights", action="store_true",
                    help=f"also try {OUTRIGHT_KEY} (exists only if the API lists it)")
    args = ap.parse_args()
    client = OddsAPIClient()
    payload = {"fetchedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "matches": fetch(client, SPORT_KEY, args.markets)}
    if args.outrights:
        try:
            payload["outrights"] = fetch(client, OUTRIGHT_KEY, "outrights")
        except Exception as exc:  # the outright key may not exist yet
            payload["outrights_error"] = str(exc)
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"{payload['fetchedAt'][:10]}.json"
    out.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()

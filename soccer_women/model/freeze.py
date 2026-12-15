"""
Freeze the current 2027 Women's World Cup forecast so it can be graded later.

Appends a labelled snapshot (ratings, goal model, title odds, group-match
W/D/L) to web/public/data/soccer/womens_wc_2027_frozen.json. A label is
written once and never overwritten, so a frozen forecast can't drift.

Snapshots:
- "post-draw": the forecast after the 11 Dec 2026 draw.
- "pre-tournament": taken automatically by `--auto` on the first run on or
  after 23 Jun 2027 (the day before the opener), and graded against results.

Usage:
    python -m soccer_women.model.freeze --label post-draw
    python -m soccer_women.model.freeze --auto
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from soccer_women.model.simulate import HOST, OUT as FORECAST

FROZEN = FORECAST.parent / "womens_wc_2027_frozen.json"
PRE_TOURNAMENT_DATE = "2027-06-23"


def load_frozen(path: Path = FROZEN) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"tournament": "FIFA Women's World Cup 2027", "snapshots": []}


def freeze(label: str, forecast_path: Path = FORECAST, path: Path = FROZEN) -> bool:
    frozen = load_frozen(path)
    if any(s["label"] == label for s in frozen["snapshots"]):
        print(f"Snapshot {label!r} already frozen; leaving it.")
        return False
    fc = json.loads(forecast_path.read_text())
    frozen["snapshots"].append({
        "label": label,
        "frozenAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "forecastGeneratedAt": fc["generatedAt"],
        "data_through": fc["data_through"],
        "host": HOST,
        "home_advantage": fc["elo_config"]["home_advantage"],
        "goal_model": {k: fc["goal_model"][k] for k in ("a", "b", "rho")},
        "elo": {t["team"]: t["elo"] for t in fc["teams"]},
        "teams": [{k: t[k] for k in ("team", "group", "p_qualify", "p_r16", "p_qf", "p_sf",
                                      "p_final", "p_champion", "market_espn", "market_kalshi")}
                  for t in fc["teams"]],
        "group_matches": fc["group_matches"],
    })
    path.write_text(json.dumps(frozen, ensure_ascii=False, indent=1) + "\n")
    print(f"Froze {label!r} ({fc['data_through']} data) -> {path}")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--label")
    g.add_argument("--auto", action="store_true",
                   help=f"freeze 'pre-tournament' if today (UTC) >= {PRE_TOURNAMENT_DATE}")
    args = ap.parse_args()
    if args.label:
        freeze(args.label)
    elif datetime.now(timezone.utc).date().isoformat() >= PRE_TOURNAMENT_DATE:
        freeze("pre-tournament")
    else:
        print(f"Before {PRE_TOURNAMENT_DATE}; nothing to freeze.")


if __name__ == "__main__":
    main()

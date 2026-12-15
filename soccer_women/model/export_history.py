"""
Month-by-month Elo for every 2027 Women's World Cup team (and the play-off
sides) since December 2018, for the ratings-over-time chart on
/soccer/womens. Each point is the team's rating entering the 1st of that
month, plus a final point at the latest result.

Writes web/public/data/soccer/womens_elo_history.json.

Usage:
    python -m soccer_women.model.export_history [--since 2018-12-01]
"""

import argparse
import json
from datetime import date, datetime, timezone

from soccer_women.model.elo import run_history
from soccer_women.model.simulate import OUT as FORECAST, load_inputs
from soccer_women.model.tuned import tuned_config

HISTORY = FORECAST.parent / "womens_elo_history.json"


def month_starts(since: str, until: str):
    y, m = int(since[:4]), int(since[5:7])
    out = []
    while f"{y:04d}-{m:02d}-01" <= until:
        out.append(f"{y:04d}-{m:02d}-01")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2018-12-01")
    args = ap.parse_args()

    fx, _, _ = load_inputs()
    teams = [m for g in fx["groups"].values() for m in g if m not in fx["playoffs"]]
    teams += [t for po in fx["playoffs"].values() for t in po["teams"]]

    cfg = tuned_config()
    eng, hist, _ = run_history(cfg)
    last = hist["date"].max()
    dates = month_starts(args.since, last)
    _, _, snaps = run_history(cfg, snapshot_dates=dates)

    series = []
    for t in teams:
        pts = [[d, round(snaps[d][t]["elo"], 1)] for d in dates if t in snaps[d]]
        pts.append([last, round(eng.ratings[t], 1)])
        series.append({"team": t, "points": pts})
    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "since": args.since, "data_through": last,
        "note": "Rating entering the 1st of each month, plus the latest rating.",
        "series": series,
    }
    HISTORY.write_text(json.dumps(payload, ensure_ascii=False) + "\n")
    print(f"{len(series)} teams x {len(dates) + 1} points -> {HISTORY}")
    top = sorted(series, key=lambda s: -s["points"][-1][1])[:8]
    for s in top:
        p = dict(s["points"])
        print(f"  {s['team']:<16} 2018-12 {p.get('2018-12-01', float('nan')):7.0f}  "
              f"2022-12 {p.get('2022-12-01', float('nan')):7.0f}  now {s['points'][-1][1]:7.0f}")


if __name__ == "__main__":
    main()

"""Backtest the season forecast: run it backdated at several points of a
finished season and compare with what happened.

    python -m nba.daily.backtest --season 2026

Writes data/nba/backtests/season_forecast_{season}.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nba.daily import simulate, sources
from nba.daily.config import CACHE, DATA_DIR, ELO_FIRST_SEASON, SEASON_SIMS
from nba.daily.state import current_ratings
from nba.model import data
from nba.model import forest as FO

DATES = {2026: ["2025-10-21", "2025-12-01", "2026-01-15", "2026-03-01", "2026-04-01"]}


def actual(schedule: pd.DataFrame, spine: pd.DataFrame, season: int) -> dict:
    wins = simulate.records(spine, season).set_index("team")["wins"].to_dict()
    post = schedule[(schedule["season"] == season) & (schedule["season_type"] == 3)
                    & schedule["status_type_completed"].astype(bool)].sort_values("game_date_time")
    teams = sorted({data.team_name(t) for t in pd.concat([post["home_display_name"], post["away_display_name"]])})
    last = post.iloc[-1]
    champ = last["home_display_name"] if last["home_score"] > last["away_score"] else last["away_display_name"]
    return {"wins": wins, "playoff_teams": teams, "champion": data.team_name(champ)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--sims", type=int, default=SEASON_SIMS)
    args = parser.parse_args(argv)
    schedule = data.schedules(range(ELO_FIRST_SEASON, args.season + 1), args.cache)
    full = data.build_spine(schedule)
    truth = actual(schedule, full, args.season)
    params = FO.elo_params()
    rows = []
    for day in DATES[args.season]:
        raw = sources.as_of({"schedule": schedule, "box": pd.DataFrame(), "team_box": pd.DataFrame(),
                             "shots": pd.DataFrame(), "reports": pd.DataFrame()}, day)
        spine = data.build_spine(raw["schedule"])
        f = simulate.simulate(spine, params, current_ratings(spine, params, args.season), args.season, args.sims)
        t = pd.DataFrame(f["teams"]).set_index("team")
        won = pd.Series(truth["wins"]).reindex(t.index)
        made = t.index.isin(truth["playoff_teams"]).astype(float)
        inside = ((won >= t["wins_p10"]) & (won <= t["wins_p90"])).mean()
        rows.append({
            "date": day, "games_played": f["played_games"], "games_left": f["remaining_games"],
            "wins_mae": round(float((t["exp_wins"] - won).abs().mean()), 2),
            "wins_correlation": round(float(np.corrcoef(t["exp_wins"], won)[0, 1]), 3),
            "share_inside_10_90": round(float(inside), 3),
            "playoff_brier": round(float(((t["p_playoffs"] - made) ** 2).mean()), 4),
            "playoff_teams_in_top16_by_odds": int(len(set(t["p_playoffs"].nlargest(16).index) & set(truth["playoff_teams"]))),
            "champion_title_odds": float(t.loc[truth["champion"], "p_title"]),
            "champion_rank_by_title_odds": int(t["p_title"].rank(ascending=False, method="min")[truth["champion"]]),
            "favourite": t["p_title"].idxmax(), "favourite_title_odds": float(t["p_title"].max()),
            "checks": simulate.check(f),
        })
        print(rows[-1], flush=True)
    out = DATA_DIR / "backtests"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"season_forecast_{args.season}.json").write_text(json.dumps(
        {"season": args.season, "champion": truth["champion"], "sims": args.sims, "dates": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Grade sheet for the playoff field: every expected starter, unit averages and
who is out, for each contender's next game.

    python -m NFL.daily.playoff_grades [--qb PIT=Allar ...]

Writes data/nfl/playoff_starters.csv, data/nfl/playoff_units.csv and the
site's web/public/data/nfl/starter_grades.json. It is a report and changes no
pick. The NFL daily job runs it last.

When a coach has named a starting quarterback and the schedule file has not
caught up, put him in data/nfl/qb_overrides.json under the game id, or pass
`--qb`. Both match on the end of the name.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from common import roster_tracker as rt
from NFL.elo import teams as nfl_teams
from NFL.daily import simulate
from NFL.daily.state import build_state
from NFL.data.player_grades import UNITS
from NFL.elo.engine import REPO_ROOT, load_games
from NFL.model import eval_grades as eg

STARTERS = REPO_ROOT / "data" / "nfl" / "playoff_starters.csv"
TEAMS = REPO_ROOT / "data" / "nfl" / "playoff_units.csv"
SITE = REPO_ROOT / "web" / "public" / "data" / "nfl" / "starter_grades.json"
OVERRIDES = REPO_ROOT / "data" / "nfl" / "qb_overrides.json"
MIN_CHANCE = 0.01
# The site's label. 75 is only the best sixth of starters; 80 is about 1 in 12.
SITE_STAR = 80.0


def set_quarterbacks(d: pd.DataFrame, named: dict[str, str]) -> pd.DataFrame:
    d = d.copy()
    for team, name in named.items():
        qb = d["team"].eq(team) & d["unit"].eq("QB")
        him = qb & d["full_name"].str.endswith(name)
        if him.groupby(d["game_id"]).sum()[d.loc[qb, "game_id"].unique()].ne(1).any():
            raise ValueError(f"--qb {team}={name}: need exactly one match")
        d.loc[qb, "starter"] = him
    return d


def next_games(games: pd.DataFrame, teams: list[str]) -> dict[str, str]:
    """Each team's first game after its last completed week."""
    g = games[(games["season"] == games["season"].max()) & ~games["completed"].astype(bool)].sort_values("date")
    out = {}
    for t in teams:
        mine = g[g["home_team"].eq(t) | g["away_team"].eq(t)]
        if len(mine):
            out[t] = mine["game_id"].iloc[0]
    return out


def sheet(d: pd.DataFrame, chance: dict[str, float], upcoming: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = d[[upcoming.get(t) == g for t, g in zip(d["team"], d["game_id"])]]
    order = {u: i for i, u in enumerate(UNITS)}
    lost = d["first_choice"] & ~d["starter"] & d["out"]
    p = d[d["starter"] | lost].copy()
    p["status"] = np.where(p["starter"], np.where(p["first_choice"], "starter", "fill-in"), "out")
    p["chance"], p["o"] = p["team"].map(chance), p["unit"].map(order)
    p = p.sort_values(["chance", "team", "o", "starter", "grade"], ascending=[False, True, True, False, False])
    for c in ("reputation", "performance", "trust"):
        p[c] = (65 + 10 * p[c]).round(1)
    units = eg.add_rest(eg.unit_table(d), d).reset_index()
    units = units.assign(chance=units["team"].map(chance)).sort_values(["chance", "team"], ascending=[False, True])
    cols = ["team", "game_id", "chance", "QB_mean", "REST_mean", "REST_bad", "REST_star"] + [f"{u}_mean" for u in UNITS if u != "QB"] + ["OL_bad", "ALL_drop"]
    return (p[["team", "game_id", "unit", "full_name", "status", "grade", "reputation", "performance", "trust"]],
            units[cols].round(1).assign(chance=units["chance"].round(3)))


def site_payload(starters: pd.DataFrame, units: pd.DataFrame, today: str) -> dict:
    teams = []
    for u in units.itertuples():
        mine = starters[starters["team"].eq(u.team)]
        on = mine[mine["status"].ne("out") & mine["unit"].ne("QB")]["grade"]
        season, week, away, home = u.game_id.split("_")
        teams.append({"team": u.team, "name": nfl_teams.name(u.team), "p_playoffs": u.chance, "week": int(week),
                      "opponent": home if away == u.team else away, "home": home == u.team,
                      "qb": u.QB_mean, "rest": u.REST_mean, "line": u.OL_mean,
                      "weak": int((on < eg.BAD).sum()), "stars": int((on >= SITE_STAR).sum()),
                      "players": mine[["unit", "full_name", "status", "grade"]].rename(columns={"full_name": "name"}).to_dict("records")})
    return {"as_of": today, "weak_below": eg.BAD, "star_from": SITE_STAR, "teams": teams}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qb", nargs="*", default=[], metavar="TEAM=NAME")
    named = dict(x.split("=", 1) for x in ap.parse_args(argv).qb)
    games = load_games()
    sim = simulate.simulate_season(build_state(games), n_sims=20000)
    chance = {t["team"]: t["p_playoffs"] for t in sim["teams"] if t["p_playoffs"] >= MIN_CHANCE}
    upcoming = next_games(games, list(chance))
    if not upcoming:
        print("no contender has a game left; the committed sheet stays")
        return 0
    announced = json.loads(OVERRIDES.read_text()) if OVERRIDES.exists() else {}
    named = {t: q for g in upcoming.values() for t, q in announced.get(g, {}).items() if upcoming.get(t) == g} | named
    d = eg.load_grades(games)
    d = d[d["game_id"].isin(set(upcoming.values()))]
    starters, units = sheet(set_quarterbacks(d, named), chance, upcoming)
    rt.write_csv(starters, STARTERS)
    rt.write_csv(units, TEAMS)
    today = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
    SITE.write_text(json.dumps(site_payload(starters, units, today), ensure_ascii=False, allow_nan=False) + "\n")
    print(units.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

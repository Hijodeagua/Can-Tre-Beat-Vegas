"""
Grade sheet for the playoff field: every expected starter, unit averages and
who is out, for each contender's next game.

    python -m NFL.daily.playoff_grades [--qb PIT=Allar ...]

Writes data/nfl/playoff_starters.csv and data/nfl/playoff_units.csv. It is a
report. It changes no pick, and nothing scheduled runs it.

`--qb` names a starting quarterback the coach has announced when the schedule
file has not caught up; it matches on the end of the name.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from common import roster_tracker as rt
from NFL.daily import simulate
from NFL.daily.state import build_state
from NFL.data.player_grades import UNITS
from NFL.elo.engine import REPO_ROOT, load_games
from NFL.model import eval_grades as eg

STARTERS = REPO_ROOT / "data" / "nfl" / "playoff_starters.csv"
TEAMS = REPO_ROOT / "data" / "nfl" / "playoff_units.csv"
MIN_CHANCE = 0.01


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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qb", nargs="*", default=[], metavar="TEAM=NAME")
    named = dict(x.split("=", 1) for x in ap.parse_args(argv).qb)
    games = load_games()
    sim = simulate.simulate_season(build_state(games), n_sims=20000)
    chance = {t["team"]: t["p_playoffs"] for t in sim["teams"] if t["p_playoffs"] >= MIN_CHANCE}
    upcoming = next_games(games, list(chance))
    d = eg.load_grades(games)
    d = d[d["game_id"].isin(set(upcoming.values()))]
    starters, units = sheet(set_quarterbacks(d, named), chance, upcoming)
    rt.write_csv(starters, STARTERS)
    rt.write_csv(units, TEAMS)
    print(units.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

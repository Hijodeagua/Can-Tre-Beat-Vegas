"""
The two starter grades the live NFL model reads, one row per team-game:

    python -m NFL.data.unit_grades      # writes data/nfl/unit_grades.csv

- `qb_grade`: the starting quarterback's grade
- `rest_grade`: the average grade of the other 21 expected starters

2018 onward, unplayed games of the current season included. The NFL daily job
runs this before the forecast. If it fails, the committed file is used, so the
grades are a day old and not missing. How a grade works: docs/PLAYER_GRADES.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from common import roster_tracker as rt
from NFL.elo.engine import REPO_ROOT, load_games

UNIT_GRADES = REPO_ROOT / "data" / "nfl" / "unit_grades.csv"
OVERRIDES = REPO_ROOT / "data" / "nfl" / "qb_overrides.json"
COLUMNS = ["game_id", "season", "week", "team", "qb_grade", "rest_grade"]


def set_quarterbacks(d: pd.DataFrame, named: dict[str, str]) -> pd.DataFrame:
    """`named` is {team: name}, matched on the end of the name."""
    d = d.copy()
    for team, name in named.items():
        qb = d["team"].eq(team) & d["unit"].eq("QB")
        him = qb & d["full_name"].str.endswith(name)
        if not qb.any() or him.groupby(d["game_id"]).sum()[d.loc[qb, "game_id"].unique()].ne(1).any():
            raise ValueError(f"quarterback {team}={name}: need exactly one match")
        d.loc[qb, "starter"] = him
    return d


def apply_overrides(d: pd.DataFrame, path: Path = OVERRIDES) -> pd.DataFrame:
    """The file is {game_id: {team: name}}. A name that matches nobody is
    reported and skipped, so a typo cannot stop the daily job."""
    for game, named in (json.loads(path.read_text()) if path.exists() else {}).items():
        here = d["game_id"].eq(game)
        if not here.any():
            continue
        try:
            d = pd.concat([d[~here], set_quarterbacks(d[here], named)]).sort_index()
        except ValueError as exc:
            print(f"::warning::{path.name}: {exc}")
    return d


def table(d: pd.DataFrame) -> pd.DataFrame:
    s = d[d["starter"]]
    key = ["game_id", "season", "week", "team"]
    qb = s[s["unit"].eq("QB")].groupby(key)["grade"].mean()
    rest = s[s["unit"].ne("QB")].groupby(key)["grade"].mean()
    out = pd.concat([qb.rename("qb_grade"), rest.rename("rest_grade")], axis=1).round(2)
    return out.reset_index().sort_values(key)[COLUMNS]


def load(path: Path = UNIT_GRADES) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def main() -> int:
    from NFL.model.eval_grades import load_grades
    out = table(apply_overrides(load_grades(load_games())))
    rt.write_csv(out, UNIT_GRADES)
    print(f"wrote {UNIT_GRADES}: {len(out)} team-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Do the two starter grades belong in the live forest?

    python -m NFL.model.eval_grade_inputs     # about 6 minutes on 4 cores

Each season from 2019 is predicted by a forest fit on 2002 through the season
before, with and without `advanced.GRADE_FEATURES`. The grades are trained on
final injury reports, as live. They are tested on those, and on what is known
on a Tuesday, when the week's official pick locks: last week's roster and
injury report, with the right starting quarterback named or only guessed.

Writes data/nfl/grade_inputs_eval.json.
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from common import evaluate, signal_eval
from NFL.data import player_grades as pg
from NFL.data import unit_grades as ug
from NFL.data.pbp import load_team_games
from NFL.elo.engine import REPO_ROOT, load_games, replay
from NFL.model import advanced as adv
from NFL.model import eval_grades as eg
from NFL.model.v2 import squad

OUT_JSON = REPO_ROOT / "data" / "nfl" / "grade_inputs_eval.json"
WINDOWS = {"2019-23": (2019, 2023), "2024-26": (2024, 2026)}


def tuesday(raw: dict) -> dict:
    """The feeds as they stood before the week's own roster moves and reports."""
    r = raw["roster_weekly"].assign(week=lambda x: x["week"].astype(int))
    i = raw["injuries"].dropna(subset=["week"]).drop(columns=["date_modified"], errors="ignore")
    return {**raw, "roster_weekly": pd.concat([r.assign(week=r["week"] + 1), r[r["week"] == 1]], ignore_index=True),
            "injuries": i.assign(week=i["week"].astype(int) + 1)}


def main() -> int:
    games = load_games()
    last = int(games["season"].max())
    raw, tg, awards = pg.load_raw(pg.fetch(2018, last), 2018, last), load_team_games(), squad.load_awards()
    early = pg.build(tuesday(raw), games, tg, awards)
    lineups = {"final reports": eg.use_announced_qb(pg.build(raw, games, tg, awards), games),
               "Tuesday, starting QB known": eg.use_announced_qb(early, games), "Tuesday, QB guessed": early}
    _, history = replay(games)
    t = adv.build_game_table(history, tg)
    t = t[(t["season"] >= 2002) & (t["home_win"] != 0.5)].assign(y=lambda x: (x["home_win"] == 1.0).astype(int))
    graded = {k: adv.add_grades(t, ug.table(d)) for k, d in lineups.items()}
    inside = t["season"] >= WINDOWS["2019-23"][0]
    base = signal_eval._walk_forward("forest", t, {"x": t[inside]}, adv.PRODUCTION_FEATURES, 2002)["x"]
    got = signal_eval._walk_forward("forest", graded["final reports"], {k: g[inside] for k, g in graded.items()},
                                    adv.PRODUCTION_FEATURES + list(adv.GRADE_FEATURES), 2002)
    t = t[inside]
    masks = {w: t["season"].between(*y).to_numpy() for w, y in WINDOWS.items()} | {"playoffs": t["playoff"].astype(bool).to_numpy()}
    out = {}
    for w, m in masks.items():
        y = t["y"].to_numpy()[m]
        ref = evaluate.score_binary(y, base[m])
        out[w] = {"games": int(m.sum()), "without grades": {"log_loss": round(ref.log_loss, 4), "accuracy": round(float(((base[m] > 0.5) == y).mean()), 3)}}
        for k, p in got.items():
            s = evaluate.score_binary(y, p[m])
            out[w][k] = {"log_loss": round(s.log_loss, 4), "se": round(float(evaluate.paired_se(ref, s)), 2),
                         "accuracy": round(float(((p[m] > 0.5) == y).mean()), 3)}
    OUT_JSON.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Every input of the live NFL model, what it is worth, and what the model does
without it.

    python -m NFL.model.explain            # about two hours on 4 cores
    python -m NFL.model.explain --part elo # one part: elo, importance, one, mixes

Writes data/nfl/model_explorer.json, one key per part. Nothing here changes a
pick. Needs `shap`, which the daily jobs do not install.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product

import numpy as np
import pandas as pd

from common import model_explorer as mx
from NFL.daily.run import eastern_today
from NFL.daily.state import build_state
from NFL.data import unit_grades
from NFL.elo.engine import NflEloEngine, REPO_ROOT, load_games, load_params, mov_multiplier, replay
from NFL.model import advanced as adv

OUT = REPO_ROOT / "data" / "nfl" / "model_explorer.json"
FIRST, START, RECENT = 2019, 2002, 2024

GROUPS = {
    "elo": adv.ELO + adv.RAW_ELO,
    "qb": ["qb_grade_net"],
    "rest": ["rest_grade_net"],
    "efficiency": adv.CORE_EPA + adv.CORE_EWM + adv.SUCCESS,
    "splits": adv.SPLITS,
    "drives": adv.DRIVE,
    "redzone": adv.RED_ZONE_THIRD,
    "pace": adv.PACE_ST,
}
FEATURES = [f for g in GROUPS.values() for f in g]
# The tuned playoff multiplier is 1.0, so there is nothing to switch off.
ELO_PARTS = ["margin", "regression", "home", "rest"]


def elo_params(on: dict[str, bool], margin_scale: float) -> dict:
    """The tuned engine with parts switched off. Without the margin every win
    counts as one point, with K scaled up so ratings move as much on average."""
    p = load_params()
    if not on["margin"]:
        p.update(margin_cap=1.0, k=p["k"] * margin_scale)
    if not on["regression"]:
        p["season_regression"] = 0.0
    if not on["home"]:
        p["home_advantage"] = 0.0
    if not on["rest"]:
        p["rest_bonus"] = 0.0
    return p


def margin_scale(history: pd.DataFrame) -> float:
    h, cap = history[(history["season"] < RECENT) & (history["margin"] != 0)], load_params()["margin_cap"]
    diff = np.where(h["margin"] > 0, h["elo_diff"], -h["elo_diff"])
    with_margin = [mov_multiplier(min(abs(m), cap), d) for m, d in zip(h["margin"], diff)]
    return float(np.mean(with_margin) / np.mean([mov_multiplier(1.0, d) for d in diff]))


def elo_mixes(games: pd.DataFrame, history: pd.DataFrame) -> dict:
    """Elo on its own, for every on/off mix of its four parts."""
    scale, got = margin_scale(history), {}
    for on in product([True, False], repeat=len(ELO_PARTS)):
        _, h = replay(games, NflEloEngine(**elo_params(dict(zip(ELO_PARTS, on)), scale)))
        h = h[(h["season"] >= FIRST) & (h["home_win"] != 0.5)]
        got[mx._key(on)] = h["p_home"].to_numpy()
    y, masks = (h["home_win"] == 1.0).astype(int).to_numpy(), mx.windows(h, FIRST, RECENT)
    full = got["1" * len(ELO_PARTS)]
    return {"parts": ELO_PARTS, "params": load_params(), "mixes": {k: mx.score(y, p, full, masks) for k, p in got.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=["elo", "importance", "one", "mixes"], action="append")
    parts = ap.parse_args(argv).part or ["elo", "importance", "one", "mixes"]
    games = load_games()
    _, history = replay(games)
    t = adv.add_grades(adv.build_game_table(history), unit_grades.load())
    t = t[(t["season"] >= START) & (t["home_win"] != 0.5)].assign(y=lambda x: (x["home_win"] == 1.0).astype(int))
    args = (FIRST, START, RECENT)
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out["about"] = {"groups": GROUPS, "trained_games": len(t), "through": str(history["date"].max()),
                    "games": {w: int(m.sum()) for w, m in mx.windows(t, FIRST, RECENT).items()}}
    if "elo" in parts:
        out["elo"] = elo_mixes(games, history)
    if "importance" in parts:
        out["importance"] = mx.importance(t, FEATURES, *args)
    if "one" in parts:
        out["one"] = mx.one_feature(t, FEATURES, GROUPS["elo"], *args)
    if "mixes" in parts:
        state = build_state(games)
        todo = games[~games["completed"].astype(bool) & (games["date"] >= eastern_today())]
        todo = todo[(todo["season"] == todo["season"].min())]
        todo = todo[todo["week"] == todo["week"].min()]
        rows, keep = [], []
        for g in todo.itertuples():
            eh, ea, p = state.engine.pregame(g.home_team, g.away_team, bool(g.neutral), g.home_rest, g.away_rest)
            row = state.second_stage.feature_row(g.home_team, g.away_team, p, int(g.season), int(g.week), eh, ea)
            if row is not None:
                rows.append(row)
                keep.append({"home": g.home_team, "away": g.away_team, "week": int(g.week)})
        live = [g for g in GROUPS if g not in ("qb", "rest")]
        out["mixes"] = mx.combinations(t, GROUPS, live, *args, upcoming=pd.DataFrame(rows).reindex(columns=FEATURES))
        out["upcoming"] = keep
    OUT.write_text(json.dumps(out) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Does the roster tracker improve the NFL models?

    fit      2018-2023
    test     2024-2025, reported once
    live     2026, reported separately

1. Two Elo penalties, each with every other parameter fixed and its value
   picked on 2018-2023 only: per regular lineman out (0 to 40 in steps of
   5) and per top-five quarterback out (0 to 150 in steps of 10).
2. Each tracker column on its own, then all together, on top of the Elo and
   on top of the production forest (`common/signal_eval.py`). Best players
   out is also split into quarterbacks and everyone else.

The Elo logistic is fit on 2018-2023. The forest is refit for each test
season on every season from 2002 to the one before it, as the live forest
is. The tracker starts in 2018, so earlier seasons carry no signal (0).

3. What the shadow ledgers log: that forest's probability, moved by each
   chosen penalty the way `NFL/daily/shadow.py` moves the shipped one.

Betting lines are not an input anywhere. Nothing here changes a live pick.

    python -m NFL.model.eval_availability
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import evaluate, shadow, signal_eval
from NFL.data.availability import load_tracker
from NFL.elo.engine import NflEloEngine, load_games, load_params, replay
from NFL.model import advanced as adv

OUT = Path(__file__).resolve().parent / "artifacts" / "availability_eval.json"
GRID = [5.0 * i for i in range(9)]
QB_GRID = [10.0 * i for i in range(16)]
FOREST_FROM = 2002            # first season the live forest trains on
FIT, TEST, LIVE = (2018, 2023), (2024, 2025), (2026, 2026)
SIGNALS = ["ol_out", "ol_returning_starters", "young_snap_share", "young_snap_share_ol",
           "young_quality", "stars_out", "stars_out_qb", "stars_out_non_qb", "star_score_missing", "star_score_available"]


# "all together" leaves the split out: the two halves add up to `stars_out`.
TOGETHER = [s for s in SIGNALS if s not in ("stars_out_qb", "stars_out_non_qb")]


def out_counts(tracker: pd.DataFrame, column: str) -> dict[tuple[str, str], float]:
    t = tracker.dropna(subset=[column])
    return {(g, k): float(v) for g, k, v in zip(t["game_id"], t["team"], t[column])}


def penalty_sweep(games: pd.DataFrame, counts: dict, grid: list[float]) -> dict:
    """Log loss by penalty in every window, and the 2018-2023 choice. The
    engine's `ol_out_penalty` is Elo per player in `counts`, so the same
    switch tests quarterbacks when it is handed quarterback counts."""
    runs = {}
    for pen in grid:
        _, h = replay(games, NflEloEngine(**{**load_params(), "ol_out_penalty": pen}), ol_out=counts)
        runs[pen] = h
    windows = {"fit_2005_23": (2005, 2023), "fit_2018_23": FIT, "test_2024_25": TEST, "live_2026": LIVE}

    def score(h, w):
        s = h[h["season"].between(*w)]
        # Ties score both halves, as the tuner does.
        y, p = s["home_win"].to_numpy(), s["p_home"].clip(1e-6, 1 - 1e-6).to_numpy()
        loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        return evaluate.Scores(float(loss.mean()), float(((p - y) ** 2).mean()), float("nan"), len(y), loss)

    table = []
    for pen, h in runs.items():
        row = {"penalty": pen}
        for name, w in windows.items():
            sc, base = score(h, w), score(runs[0.0], w)
            row[name] = round(sc.log_loss, 5)
            row[f"{name}_brier"] = round(sc.brier, 5)
            row[f"{name}_se"] = round(evaluate.paired_se(base, sc), 2) if pen else None
        table.append(row)
    best = min(table, key=lambda r: r["fit_2018_23"])
    return {"table": table, "chosen": best["penalty"]}


def shadow_check(table: pd.DataFrame, games: pd.DataFrame, tracker: pd.DataFrame, chosen: dict[str, float]) -> list[dict]:
    """The shadow forecast itself, backtested. `chosen` is {tracker column:
    Elo per player out}. A game with an unknown count is left unmoved."""
    tests = {name: table[table["season"].between(*w)] for name, w in (("test_2024_25", TEST), ("live_2026", LIVE))}
    forest = signal_eval._walk_forward("forest", table, tests, adv.PRODUCTION_FEATURES, FOREST_FROM)
    plain = replay(games)[1].set_index("game_id")["p_home"]
    rows = []
    for column, pen in chosen.items():
        engine = NflEloEngine(**{**load_params(), "ol_out_penalty": pen})
        moved = replay(games, engine, ol_out=out_counts(tracker, column))[1].set_index("game_id")["p_home"]
        known = tracker.dropna(subset=[column]).groupby("game_id").size().eq(2)
        for name, t in tests.items():
            p = [shadow.shift(f, moved[g], plain[g]) if known.get(g, False) else f
                 for f, g in zip(forest[name], t["game_id"])]
            y = t["y"].to_numpy()
            ref, got = evaluate.score_binary(y, forest[name]), evaluate.score_binary(y, np.array(p))
            rows.append({"adjustment": column, "penalty": pen, "window": name, "n": got.n,
                         "forest_log_loss": round(ref.log_loss, 5), "forest_brier": round(ref.brier, 5),
                         "log_loss": round(got.log_loss, 5), "brier": round(got.brier, 5),
                         "gain": round(ref.log_loss - got.log_loss, 5),
                         "gain_se": round(evaluate.paired_se(ref, got), 2)})
    return rows


def main() -> None:
    games, tracker = load_games(), load_tracker()
    sweeps = {}
    for column, grid in (("ol_out", GRID), ("stars_out_qb", QB_GRID)):
        sweeps[column] = sweep = penalty_sweep(games, out_counts(tracker, column), grid)
        print(pd.DataFrame(sweep["table"])[["penalty", "fit_2005_23", "fit_2018_23", "fit_2018_23_se",
                                            "test_2024_25", "test_2024_25_se", "live_2026", "live_2026_se"]]
              .to_string(index=False))
        print(f"{column}, chosen on 2018-2023: {sweep['chosen']:g} Elo per player\n")

    _, history = replay(games)
    table = adv.build_game_table(history)
    table = table[(table["season"] >= FOREST_FROM) & (table["home_win"] != 0.5)].copy()
    table["y"] = (table["home_win"] == 1.0).astype(int)
    tracker["stars_out_non_qb"] = tracker["stars_out"] - tracker["stars_out_qb"]
    table = signal_eval.attach(table, tracker, SIGNALS)
    res = signal_eval.compare(table, SIGNALS, {"elo": adv.ELO, "forest": adv.PRODUCTION_FEATURES},
                              [("test_2024_25", FIT, TEST), ("live_2026", FIT, LIVE)],
                              together=TOGETHER, walk_from={"forest": FOREST_FROM})
    print(res.to_string(index=False))
    check = shadow_check(table, games, tracker, {c: s["chosen"] for c, s in sweeps.items()})
    print(pd.DataFrame(check).to_string(index=False))
    tried = (f"{len(SIGNALS)} signals and one combination, each on 2 bases, plus penalty grids of "
             f"{len(GRID)} (linemen) and {len(QB_GRID)} (quarterbacks) steps")
    print("tried:", tried)
    OUT.write_text(json.dumps({"fit": FIT, "test": TEST, "live": LIVE, "through": str(history["date"].max()),
                               "forest_fit": f"{FOREST_FROM} to the season before each test season",
                               "tried": tried, "ol_out_penalty": sweeps["ol_out"],
                               "qb_out_penalty": sweeps["stars_out_qb"],
                               "shadow_check": check,
                               "signals": json.loads(res.to_json(orient="records"))}, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

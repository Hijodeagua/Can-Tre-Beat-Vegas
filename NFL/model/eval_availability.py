"""
Does the roster tracker improve the NFL models?

    fit      2018-2023
    test     2024-2025, reported once
    live     2026, reported separately

1. `ol_out_penalty` in the Elo engine, 0 to 40 Elo in steps of 5, every
   other parameter fixed. The value is picked on 2018-2023 only.
2. Each tracker column on its own, then all together, on top of the Elo and
   on top of the production forest (`common/signal_eval.py`).

Betting lines are not an input anywhere. Nothing here changes a live pick.

    python -m NFL.model.eval_availability
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import evaluate, signal_eval
from NFL.data.availability import load_tracker
from NFL.elo.engine import NflEloEngine, load_games, load_params, replay
from NFL.model import advanced as adv

OUT = Path(__file__).resolve().parent / "artifacts" / "availability_eval.json"
GRID = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]
FIT, TEST, LIVE = (2018, 2023), (2024, 2025), (2026, 2026)
SIGNALS = ["ol_out", "ol_returning_starters", "young_snap_share", "young_snap_share_ol",
           "young_quality", "stars_out", "star_score_missing", "star_score_available"]


def ol_counts(tracker: pd.DataFrame) -> dict[tuple[str, str], float]:
    t = tracker.dropna(subset=["ol_out"])
    return {(g, k): float(v) for g, k, v in zip(t["game_id"], t["team"], t["ol_out"])}


def penalty_sweep(games: pd.DataFrame, counts: dict) -> dict:
    """Log loss by penalty in every window, and the 2018-2023 choice."""
    runs = {}
    for pen in GRID:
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


def main() -> None:
    games, tracker = load_games(), load_tracker()
    sweep = penalty_sweep(games, ol_counts(tracker))
    print(pd.DataFrame(sweep["table"])[["penalty", "fit_2005_23", "fit_2018_23", "fit_2018_23_se",
                                        "test_2024_25", "test_2024_25_se", "live_2026", "live_2026_se"]]
          .to_string(index=False))
    print(f"chosen on 2018-2023: {sweep['chosen']:g} Elo per lineman")

    _, history = replay(games)
    table = adv.build_game_table(history)
    table = table[(table["season"] >= FIT[0]) & (table["home_win"] != 0.5)].copy()
    table["y"] = (table["home_win"] == 1.0).astype(int)
    table = signal_eval.attach(table, tracker, SIGNALS)
    res = signal_eval.compare(table, SIGNALS, {"elo": adv.ELO, "forest": adv.PRODUCTION_FEATURES},
                              [("test_2024_25", FIT, TEST), ("live_2026", FIT, LIVE)])
    print(res.to_string(index=False))
    tried = f"{len(SIGNALS)} signals and their combination, each on 2 bases, plus a 9-step penalty grid"
    print("tried:", tried)
    OUT.write_text(json.dumps({"fit": FIT, "test": TEST, "live": LIVE, "through": str(history["date"].max()),
                               "tried": tried, "ol_out_penalty": sweep,
                               "signals": json.loads(res.to_json(orient="records"))}, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

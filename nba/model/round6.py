"""Round 6: what an early injury report costs, and whether the star
play model can stand in for a late one.

    python -m nba.model.round6 complete --cache <dir>   # how complete the report is by time of day
    python -m nba.model.round6 arms     --cache <dir>   # the six timing arms and their matched twins
    python -m nba.model.round6 stars    --cache <dir>   # the star table as of 10 PM the night before
    python -m nba.model.round6 play     --cache <dir>   # weekly walk-forward play models on it
    python -m nba.model.round6 game     --cache <dir>   # the sub-model arms, every arm scored
    python -m nba.model.round6 leak     --cache <dir>   # leak checks
    python -m nba.model.round6 report   --cache <dir>   # charts and INJURY_TIMING_REPORT.md

Needs round 2's frame (`python -m nba.model.tournament prepare`) and
round 5's base tables, play models and swing settings (`python -m
nba.model.round5 base`, `play`, `swing`) in the same cache. Every step
writes to disk, so a stopped run picks up where it was.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from . import forest as FO
from . import night_before as NB
from . import report_timing as RT
from . import round5 as R5


def paths(cache: Path) -> dict[str, Path]:
    d = cache / "round6"
    (d / "play").mkdir(parents=True, exist_ok=True)
    return {"dir": d, "complete": d / "completeness.json", "arms": d / "arms.pkl", "stars": d / "stars.parquet",
            "members": d / "members.parquet", "swing": d / "swing.parquet", "play": d / "play",
            "team": d / "team_features.parquet", "game": d / "game.pkl", "results": d / "results.json",
            "leak": d / "leak.json", "play_scores": d / "play_scores.json"}


def test_games(out: Path) -> pd.DataFrame:
    return R5.test_games(out)


def phase_complete(cache: Path, out: Path) -> None:
    p = paths(cache)
    inp = RT.load_inputs(cache)
    sub = inp["sub"]
    games = test_games(out)
    played = sub[sub["played"] & sub["season"].isin(FO.TEST)]
    res = {"both_seasons_to_date": RT.completeness(inp["reports"], played),
           "test_games": RT.completeness(inp["reports"], sub[sub["game_id"].isin(set(games["game_id"]))]),
           "games_to_date": int(len(played)), "last_game": str(played["date"].max().date())}
    res["official_report_rates"] = RT.report_rates(inp, set(games["game_id"]))
    RT.dump(p["complete"], res)
    RT.dump(out / "round6_official_report_rates.json", {
        "what": "How wrong the official NBA injury report was on the 1,511 test games, by time of day. "
                "The live tracker compares ESPN's feed with these.",
        "rows": res["official_report_rates"]})
    for row in res["official_report_rates"]:
        print(f"{row['label']:32s} Out who played {row['out_played_share']:.2%}  top-8 unlisted sat "
              f"{row['rotation_sat_unlisted_share']:.2%}  top-3 unlisted sat {row['top3_sat_unlisted_share']:.2%}")
    for row in res["both_seasons_to_date"]:
        print(f"{row['label']:32s} filed {row['filed']:.1%}  Out already Out {row['out_already_out']:.1%}  "
              f"statuses matching {row['status_matches_final']:.1%}  a later Out in {row['team_games_with_a_later_out']:.1%}")


def phase_arms(cache: Path, out: Path, jobs: int) -> None:
    p = paths(cache)
    t0 = time.time()
    inp = RT.load_inputs(cache)
    frame, games, ref = RT.load_frame(cache), test_games(out), RT.reference_columns(out)
    probs, cols, check = RT.timing_arms(frame, games, inp, ref, jobs)
    pickle.dump({"probs": probs, "cols": cols, "check": check}, p["arms"].open("wb"))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


def phase_stars(cache: Path) -> None:
    p = paths(cache)
    t0 = time.time()
    base = R5.load_base(cache)
    dur = pd.read_parquet(R5.paths(cache)["durability"])
    table, mem = NB.build(base, dur)
    table.to_parquet(p["stars"], index=False)
    mem.to_parquet(p["members"], index=False)
    NB.swing_rows(base, mem, NB.load_tuned(cache)).to_parquet(p["swing"], index=False)
    old = pd.read_parquet(R5.paths(cache)["stars"])
    key = ["game_id", "team", "athlete_id"]
    both = table[key].merge(old[key], on=key, how="outer", indicator=True)["_merge"].value_counts()
    print(f"{len(table)} star rows as of the night before; {int(both['both'])} are round 5's rows, "
          f"{int(both['left_only'])} only here, {int(both['right_only'])} only in round 5; "
          f"{(time.time() - t0) / 60:.1f} min")


def phase_play(cache: Path, jobs: int) -> None:
    p = paths(cache)
    t0 = time.time()
    NB.walk(p["stars"], p["play"], jobs)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


def phase_game(cache: Path, out: Path, jobs: int) -> None:
    p = paths(cache)
    arms = pickle.load(p["arms"].open("rb"))
    frame, games, ref = RT.load_frame(cache), test_games(out), RT.reference_columns(out)
    table = pd.read_parquet(p["stars"])
    chance, choice = NB.chances(table, p["play"])
    scores = NB.play_scores(table, chance, set(games["game_id"]))
    scores["choice"] = choice
    RT.dump(p["play_scores"], scores)
    feats = NB.team_features(table, chance, pd.read_parquet(p["swing"]))
    feats.to_parquet(p["team"], index=False)
    r5 = R5.paths(cache)["team"]
    probs = dict(arms["probs"])
    probs.update(NB.game_arms(frame, games, ref, arms["cols"], feats,
                              pd.read_parquet(r5) if r5.exists() else None, jobs))
    _, test = RT.split(frame, games)
    res = {"arms": RT.results(test, probs), "check": arms["check"], "test_games": int(len(test)),
           "lined_games": int(test["p_close"].notna().sum()),
           "saved_round2": {"log_loss": RT.SG.log_loss(test["home_win"].to_numpy(float), test["p_r2"].to_numpy()),
                            "refit_max_abs_gap": float(np.abs(probs[RT.BASELINE] - test["p_r2"].to_numpy()).max())},
           "seeds": RT.SEEDS, "trees": FO.TREES_FINAL}
    RT.dump(p["results"], res)
    RT.write_games(out / "round6_timing_games.csv", test, probs)
    pickle.dump({"probs": probs}, p["game"].open("wb"))
    for name, r in res["arms"].items():
        a = r["all"]
        print(f"{name:18s} {a['log_loss']:.4f} ({a['log_loss_vs_base']:+.4f} ± {a['log_loss_vs_base_se']:.4f})  "
              f"Brier {a['brier']:.4f}  acc {a['accuracy']:.1%}  lined {r['lined']['log_loss']:.4f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase")
    parser.add_argument("--cache", type=Path, default=data.CACHE)
    parser.add_argument("--out", type=Path, default=data.ARTIFACTS)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.phase == "complete":
        phase_complete(args.cache, args.out)
    elif args.phase == "arms":
        phase_arms(args.cache, args.out, args.jobs)
    elif args.phase == "stars":
        phase_stars(args.cache)
    elif args.phase == "play":
        phase_play(args.cache, args.jobs)
    elif args.phase == "game":
        phase_game(args.cache, args.out, args.jobs)
    elif args.phase == "leak":
        from . import timing_leak
        timing_leak.run(args.cache, args.out)
    elif args.phase == "report":
        from . import timing_report
        timing_report.run(args.cache, args.out)
    else:
        parser.error(f"unknown phase {args.phase}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

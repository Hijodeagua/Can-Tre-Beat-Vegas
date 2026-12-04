"""Round 5: the star absence sub-model.

    python -m nba.model.round5 base    --cache <dir>   # raw files -> rosters, star rows, inputs
    python -m nba.model.round5 play    --cache <dir>   # weekly walk-forward play models
    python -m nba.model.round5 swing   --cache <dir>   # what an absence costs, team features
    python -m nba.model.round5 game    --cache <dir>   # the game-model arms
    python -m nba.model.round5 leak    --cache <dir>   # leak checks
    python -m nba.model.round5 report  --cache <dir>   # charts, CSVs, STAR_ABSENCE_REPORT.md

`--rule impact` reruns everything with stars chosen by rating times
minutes (my side run); the default `rating` is the brief's rule. Every
step writes to disk as it goes, so a stopped run picks up where it was.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from . import data
from . import star_data as SD
from . import star_inputs as SI
from . import star_play as SP

RULES = ("rating", "impact")


def paths(cache: Path, rule: str = "rating") -> dict[str, Path]:
    d = cache / "round5"
    r = d / rule
    (r / "play").mkdir(parents=True, exist_ok=True)
    return {"dir": d, "base": d / "base.pkl", "members": d / "members.parquet",
            "durability": d / "durability.parquet", "rule": r, "stars": r / "stars.parquet",
            "play": r / "play", "swing": r / "swing.parquet", "team": r / "team_features.parquet",
            "frame": r / "game_frame.parquet", "game": r / "game"}


def test_games(out: Path = data.ARTIFACTS) -> pd.DataFrame:
    """The 1,511 test games of every earlier round, with the traits and
    the earlier models' probabilities round 4 saved."""
    return pd.read_csv(out / "round4_games.csv")


def load_base(cache: Path) -> dict:
    return pickle.load(paths(cache)["base"].open("rb"))


def phase_base(cache: Path, out: Path, rule: str) -> None:
    p = paths(cache, rule)
    t0 = time.time()
    if p["base"].exists():
        base = load_base(cache)
    else:
        base = SD.build_base(SD.load_raw(cache))
        pickle.dump(base, p["base"].open("wb"))
    if p["members"].exists():
        mem = pd.read_parquet(p["members"])
    else:
        mem = SD.members(base["tg"], SD.evidence(base))
        mem.to_parquet(p["members"], index=False)
    if p["durability"].exists():
        dur = pd.read_parquet(p["durability"])
    else:
        dur = SI.durability_timeline(base)
        dur.to_parquet(p["durability"], index=False)
    stars = SD.star_rows(base, mem, rule=rule)
    lines, teams = SD.game_reports(base["reports"], base["tg"])
    table = SI.build(stars, base, lines, teams, dur)
    table.to_parquet(p["stars"], index=False)
    _, source = SD.star_ratings(base)
    labelled = table[table["played"].notna()]
    info = {"rule": rule, "rating_source": source, "rows": int(len(table)), "labelled": int(len(labelled)),
            "by_season": {str(s): {"rows": int(len(g)), "play_rate": float(g["played"].mean())}
                          for s, g in labelled.groupby("season")},
            "inputs": len(SI.ALL_INPUTS), "minutes": round((time.time() - t0) / 60, 2)}
    (p["rule"] / "base.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def phase_play(cache: Path, rule: str, jobs: int) -> None:
    p = paths(cache, rule)
    todo = [s for s in SP.specs(count_study=(rule == "rating"))
            if not (p["play"] / (s["id"].replace("/", "__") + ".parquet")).exists()]
    if rule != "rating":
        todo = [s for s in todo if s["scope"] == "pooled" and s["version"] in ("report", "history", "full")]
    todo.sort(key=lambda s: -len(s["cols"]))
    print(f"{len(todo)} walk-forward runs to do", flush=True)
    t0 = time.time()
    # Each run writes its own file when it finishes, so a stopped phase resumes.
    Parallel(n_jobs=jobs)(delayed(SP.run_spec)(s, str(p["stars"]), str(p["play"])) for s in todo)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase")
    parser.add_argument("--cache", type=Path, default=data.CACHE)
    parser.add_argument("--out", type=Path, default=data.ARTIFACTS)
    parser.add_argument("--rule", default="rating", choices=RULES)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.phase == "base":
        phase_base(args.cache, args.out, args.rule)
    elif args.phase == "play":
        phase_play(args.cache, args.rule, args.jobs)
    elif args.phase == "swing":
        from . import star_swing
        star_swing.run(args.cache, args.out, args.rule)
    elif args.phase == "game":
        from . import star_game
        star_game.run(args.cache, args.out, args.rule, args.jobs)
    elif args.phase == "leak":
        from . import star_leak
        star_leak.run(args.cache, args.out)
    elif args.phase == "report":
        from . import star_report
        star_report.run(args.cache, args.out)
    else:
        parser.error(f"unknown phase {args.phase}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Round 3: back to 1996-97 with a learned play-likelihood model.

    python -m nba.model.round3 base     --cache <dir>   # raw files -> base tables, candidates, inputs
    python -m nba.model.round3 play     --cache <dir> --kind logistic|boosting   # weekly walk-forward
    python -m nba.model.round3 frame    --cache <dir>   # pick the play model, score it, build the game frame
    python -m nba.model.round3 reference --cache <dir>  # report-based against report-free availability
    python -m nba.model.round3 windows  --cache <dir>   # phase C: how many seasons help
    python -m nba.model.round3 grid     --cache <dir>   # phase D: the family grid again
    python -m nba.model.round3 refit    --cache <dir>
    python -m nba.model.round3 export   --cache <dir>

Every fitted model is logged as it finishes, so a stopped run resumes.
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
from . import history as H
from . import playmodel as PM

PLAY_KINDS = ("logistic", "boosting")
FIRST_PREDICTED = H.FIRST + H.WARMUP          # 1999: the first season with play probabilities


def paths(cache: Path) -> dict[str, Path]:
    d = cache / "round3"
    d.mkdir(parents=True, exist_ok=True)
    return {"dir": d, "base": d / "base.pkl", "box": d / "box.parquet",
            "cand": d / "candidates.parquet", "frame": d / "frame.parquet",
            "play": d / "play", "durability": d / "durability.json"}


# --------------------------------------------------------------------------
# base tables and the play model's inputs
# --------------------------------------------------------------------------
def build_candidates(base: dict, box: pd.DataFrame, tuned: dict | None = None) -> tuple[pd.DataFrame, dict]:
    c = PM.candidates(base["spine"], box)
    c = PM.add_inputs(c, box, base["spine"], base["sched"], base["elo"], base["bios"], base["ratings"])
    info = {}
    if tuned is None:
        best, table = PM.tune_durability(c, max(FO.TRAIN))
        tuned = {"k": best["k"], "b2b_mult": best["b2b_mult"]}
        info = {"chosen": best, "grid": table, "tuned_through_season": max(FO.TRAIN)}
    c["durability"] = PM.durability(c["athlete_id"].to_numpy(), c["played"].to_numpy(),
                                    c["b2b"].to_numpy(), tuned["k"], tuned["b2b_mult"])
    c["week"] = PM.week_of(c["date"])
    c["tier"] = PM.tiers(c)
    return c, info | tuned


def phase_base(cache: Path, out: Path) -> None:
    p = paths(cache)
    raw = H.load_raw(cache)
    base = H.build_base(raw)
    audit = H.audit(raw, base)
    box = raw["box"][["game_id", "season", "season_type", "athlete_id", "athlete_display_name",
                      "team_display_name", "minutes"]]
    box.to_parquet(p["box"], index=False)
    c, info = build_candidates(base, box)
    c.to_parquet(p["cand"], index=False)
    pickle.dump(base, p["base"].open("wb"))
    p["durability"].write_text(json.dumps(info, indent=1))
    reg = raw["box"][(raw["box"]["season_type"] == 2)
                     & (pd.to_numeric(raw["box"]["minutes"], errors="coerce") > 0)
                     & raw["box"]["game_id"].astype("int64").isin(set(base["spine"]["game_id"]))]
    checks = [("Michael Jordan", 1998, 82), ("Allen Iverson", 2001, 71), ("Tim Duncan", 2003, 81),
              ("Kobe Bryant", 2006, 80), ("LeBron James", 2013, 76), ("Stephen Curry", 2016, 79),
              ("Nikola Jokic", 2024, 79)]
    mapped = set(base["ids"].values())
    athletes = reg.groupby("athlete_id").size()
    (out / "round3_data.json").write_text(json.dumps({
        "audit": audit.to_dict(orient="records"),
        "games_total": int(base["spine"]["played"].sum()),
        "first_season": {"schedules and scores": 1997, "team box scores": 1997, "player box scores": 1997,
                         "rosters, birth dates and experience": 1997, "player impact (box plus-minus)": 1997,
                         "shot locations and types": H.SHOTS_FIRST, "All-Star box scores": min(base["stars"]),
                         "NBA to ESPN id crosswalk": H.SHOTS_FIRST},
        "spot_checks": [{"player": n, "season": s, "official": want,
                         "ours": int(((reg["athlete_display_name"] == n) & (reg["season"] == s)).sum())}
                        for n, s, want in checks],
        "ids": {"players_with_minutes": int(len(athletes)),
                "share_matched": float(athletes.index.astype(int).isin(mapped).mean()),
                "share_of_player_games_matched": float(athletes[athletes.index.astype(int).isin(mapped)].sum()
                                                       / athletes.sum())},
        "candidates": {"rows": int(len(c)), "per_team_game": float(c.groupby(["game_id", "team"]).size().mean()),
                       "play_rate": float(c["played"].mean()),
                       "rule": f"played for the team in its last {PM.ROSTER_GAMES} games, and his last game anywhere was for it"},
        "durability": info}, indent=1, default=str))
    print(audit.to_string())


def phase_play(cache: Path, kind: str) -> None:
    p = paths(cache)
    c = pd.read_parquet(p["cand"])
    out_dir = p["play"] / kind
    out_dir.mkdir(parents=True, exist_ok=True)
    x, y, week = c[PM.PLAY_F].to_numpy(float), c["played"].to_numpy(float), c["week"].to_numpy()
    t0 = time.time()
    for season in range(FIRST_PREDICTED, H.LAST + 1):
        target = out_dir / f"{season}.parquet"
        if target.exists():
            continue
        rows = (c["season"] == season).to_numpy()
        weeks = np.unique(week[rows])
        pred = PM.walk_forward(x, y, week, weeks, lambda: PM.make_model(kind))
        # A week can straddle two seasons only in theory; keep this season's rows.
        pd.DataFrame({"row": np.flatnonzero(rows), "p": pred[rows]}).to_parquet(target, index=False)
        print(f"{kind} {season}: {len(weeks)} weeks, {(time.time() - t0) / 60:.1f} min", flush=True)


def play_predictions(cache: Path, kind: str, n: int) -> np.ndarray:
    out = np.full(n, np.nan)
    for f in sorted((paths(cache)["play"] / kind).glob("*.parquet")):
        part = pd.read_parquet(f)
        out[part["row"].to_numpy()] = part["p"].to_numpy()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase")
    parser.add_argument("--cache", type=Path, default=data.CACHE)
    parser.add_argument("--out", type=Path, default=data.ARTIFACTS)
    parser.add_argument("--kind", default="boosting")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.phase == "base":
        phase_base(args.cache, args.out)
    elif args.phase == "play":
        phase_play(args.cache, args.kind)
    else:
        from . import round3_models
        return round3_models.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

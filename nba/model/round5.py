"""Round 5: the star absence sub-model.

    python -m nba.model.round5 base    --cache <dir>   # raw files -> rosters, star rows, inputs
    python -m nba.model.round5 verify  --cache <dir>   # earlier rounds' numbers, recomputed
    python -m nba.model.round5 play    --cache <dir>   # weekly walk-forward play models
    python -m nba.model.round5 scores  --cache <dir>   # play-model scores, importance, count study
    python -m nba.model.round5 swing   --cache <dir>   # what an absence costs, team features
    python -m nba.model.round5 game    --cache <dir>   # the game-model arms
    python -m nba.model.round5 leak    --cache <dir>   # leak checks
    python -m nba.model.round5 tests   --cache <dir>   # run the test suite, keep the counts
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

import numpy as np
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
        todo = [s for s in todo if s["scope"] == "pooled" and s["version"] in ("report", "history", "full", "tonight")]
    todo.sort(key=lambda s: -len(s["cols"]))
    print(f"{len(todo)} walk-forward runs to do", flush=True)
    t0 = time.time()
    # Each run writes its own file when it finishes, so a stopped phase resumes.
    Parallel(n_jobs=jobs)(delayed(SP.run_spec)(s, str(p["stars"]), str(p["play"])) for s in todo)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


def phase_verify(cache: Path, out: Path) -> None:
    """The checks the brief asks for before building: the earlier rounds'
    numbers, recomputed from their own files and code."""
    from . import features as F
    from . import forest as FO
    p = paths(cache)
    games = test_games(out)
    y = games["home_win"].to_numpy(float)
    lined = games["p_closing_line"].notna().to_numpy()
    res: dict = {"test_games": int(len(games)), "by_season": {str(k): int(v) for k, v in games.groupby("season").size().items()},
                 "lined_games": int(lined.sum())}
    models = {"round 2 best forest": "p_single_ref_r2_best", "round 4 best blend": "p_greedy_all",
              "closing line": "p_closing_line"}

    def ll(q, m):
        q = np.clip(q[m], 1e-6, 1 - 1e-6)
        return float(-np.mean(y[m] * np.log(q) + (1 - y[m]) * np.log(1 - q)))

    res["log_loss"] = {name: {"all": None if name == "closing line" else ll(games[col].to_numpy(float), np.ones(len(y), bool)),
                              "lined": ll(games[col].to_numpy(float), lined)} for name, col in models.items()}
    hits = []
    for group, g in games[lined].groupby("trait_star_out"):
        row = {"group": group, "games": int(len(g))}
        for name, col in models.items():
            row[name] = float(np.mean((g[col] >= 0.5) == (g["home_win"] > 0.5)))
        hits.append(row)
    res["star_out_hit_rates"] = hits

    # The README's status table, with the code that made it, on the same test games.
    raw = SD.load_raw(cache)
    base = load_base(cache)
    spine = base["spine"]
    sub = spine[spine["season"].isin(FO.FEATURE_SEASONS)].reset_index(drop=True)
    box = raw["box"][raw["box"]["season"].isin(FO.FEATURE_SEASONS)]
    ids = F.id_map({s: raw["crosswalk"][s] for s in FO.FEATURE_SEASONS})
    cand = F.candidates(sub, F.player_games(box, sub), F.last_reports(raw["reports"], sub, ids), {}, {},
                        F.schedule_features(sub))
    table = F.status_table(cand[cand["game_id"].isin(set(games["game_id"]))])
    res["readme_status_table"] = [{"status": s, "played_share": float(r["played_share"]), "n": int(r["n"])}
                                  for s, r in table.iterrows()]
    stars = pd.read_parquet(p["stars"])
    stars = stars[stars["game_id"].isin(set(games["game_id"])) & stars["played"].notna()]
    res["star_rows_status_table"] = [{"status": s, "played_share": float(g["played"].mean()), "n": int(len(g))}
                                     for s, g in stars.groupby("status")]
    res["fringe_share_of_star_rows"] = float((stars["mpg10"] < 20).mean())
    res["fringe_share_by_rank"] = {str(int(r)): float((g["mpg10"] < 20).mean()) for r, g in stars.groupby("rank")}
    (p["rule"] / "verify.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def load_play(cache: Path, rule: str) -> tuple[pd.DataFrame, dict]:
    """The star table and every walk-forward run's chances, by run id."""
    p = paths(cache, rule)
    table = pd.read_parquet(p["stars"])
    return table, SP.load_predictions(p["play"], len(table), [s["id"] for s in SP.specs()])


def phase_scores(cache: Path, out: Path, rule: str) -> None:
    """Part C: score the play models, explain them, rank the counts."""
    p = paths(cache, rule)
    table, preds = load_play(cache, rule)
    games = set(test_games(out)["game_id"])
    res = SP.analyse(table, preds, games)
    res["rule"] = rule
    if rule == "rating":
        res["importance"] = {v: SP.importance(table, games, v) for v in ("full", "history")}
        res["team_label"] = SP.team_label_check(table)
    (p["rule"] / "play_results.json").write_text(json.dumps(res, indent=1, default=float))
    for row in res["scores"]:
        if row["part"] == "test" and row["version"] in SP.MAIN:
            print(f"{row['label']:14s} {row['model']:14s} {row['rows']:14s} {row['learner']:9s} n={row['n']:5d} "
                  f"log loss {row['log_loss']:.4f}  Brier {row['brier']:.4f}")


def phase_swing(cache: Path, out: Path, rule: str) -> None:
    """Part D: swing estimates, predicted against actual, team features."""
    from . import star_swing as SW
    p = paths(cache, rule)
    base = load_base(cache)
    mem = pd.read_parquet(p["members"])
    rows = SW.build_rows(base, mem, rule)
    seg = SW.segments(rows)
    tuned = SW.tune(seg)
    est = SW.estimate(rows, seg, tuned["decay"], tuned["k"])
    games = set(test_games(out)["game_id"])
    stars = SW.by_star(est, games, base["names"])
    groups = SW.by_group(stars)
    keep = ["game_id", "team", "athlete_id", "season", "rank", "value", "mpg_recent", "rating_swing", "scale", "prior",
            "raw", "n_swing", "swing", "sat_before", "played_before", "adj", "on", "valid"]
    star_rows = est[(est["rank"] <= SD.STARS) & (est["season"] >= SD.ROW_FIRST)][keep]
    star_rows.to_parquet(p["swing"], index=False)
    stars.to_csv(p["rule"] / "swing_stars.csv", index=False)
    groups.to_csv(p["rule"] / "swing_groups.csv", index=False)
    tuned["points_per_elo"] = rows.attrs["points_per_elo"]
    tuned["test_scale"] = {str(int(y)): float(v) for y, v in est.groupby("season")["scale"].first().items() if y >= 2023}
    (p["rule"] / "swing_tune.json").write_text(json.dumps(tuned, indent=1))
    print(f"decay {tuned['decay']}, k {tuned['k']}, loss {tuned['loss']:.3f}; baselines "
          + ", ".join(f"{k} {v:.3f}" for k, v in tuned["baselines"].items()))
    print(groups.round(2).to_string())

    table, preds = load_play(cache, rule)
    chances, choice = SP.chosen(table, preds)
    need = {"full", "history", "report"}
    if need <= set(chances):
        feats = SW.team_features(table, {v: chances[v] for v in need}, star_rows)
        feats.to_parquet(p["team"], index=False)
        print(f"team features for {len(feats)} games: {[c for c in feats.columns if c.startswith('home_')]}")
    else:
        print("play models not finished; team features not written")


def phase_tests(cache: Path) -> None:
    """Run the round 5 tests and the full suite, and keep the counts for the report."""
    import re
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[2]
    res = {}
    for name, target in (("round 5 tests", ["tests/test_nba_round5.py"]), ("full suite", [])):
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *target], cwd=root,
                           capture_output=True, text=True)
        tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
        counts = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|error|errors|skipped|xfailed|deselected)", tail)}
        res[name] = {"summary": tail.strip("= "), "exit_code": r.returncode, **counts}
        print(name, "->", tail)
    (cache / "round5" / "tests.json").write_text(json.dumps(res, indent=1))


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
    elif args.phase == "verify":
        phase_verify(args.cache, args.out)
    elif args.phase == "scores":
        phase_scores(args.cache, args.out, args.rule)
    elif args.phase == "swing":
        phase_swing(args.cache, args.out, args.rule)
    elif args.phase == "game":
        from . import star_game
        star_game.run(args.cache, args.out, args.rule, args.jobs)
    elif args.phase == "leak":
        from . import star_leak
        star_leak.run(args.cache, args.out)
    elif args.phase == "tests":
        phase_tests(args.cache)
    elif args.phase == "report":
        from . import star_report
        star_report.run(args.cache, args.out)
    else:
        parser.error(f"unknown phase {args.phase}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

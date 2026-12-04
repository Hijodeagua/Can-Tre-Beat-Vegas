"""
Build the NBA model's dataset and score it.

    python -m nba.model.run            # downloads what it needs, writes artifacts/

What it does, in order:

1. Builds the regular-season spine for 2014-15 to now and tunes the Elo
   (K, home advantage, carry-over) by log loss on 2015-16 to 2024-25. The
   two evaluation seasons are never seen by the tuner.
2. Builds schedule/travel, roster and availability features. The
   play-probability model is fitted on 2023-24 and 2024-25 only.
3. Scores a logistic model on last season plus this season (2025-26 and
   2026-27, regular season), for four nested feature sets, three ways:
   a shuffled 60/20/20 train/validation/test split of the two seasons
   mixed together, a repeated 5-fold cross-validation of the same pool,
   and a forward test (train on last season, test on this one).

Every game-model feature is a pre-game value. The two Elo ratings go in
raw, as two columns.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from common import learners
from common.evaluate import score_binary
from nba.model import advanced, data, elo, features as F, form, interactions

ELO_FIRST = 2015                 # first season in the spine (burn-in)
ELO_TUNE = list(range(2016, 2026))
PLAY_TRAIN = [2024, 2025]        # seasons the play-probability model learns from
EVAL = [2026, 2027]              # "last year and this year"
SEED = 2026
C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
CV_REPEATS = 10

SIDES = ("home", "away")
ELO_F = ["home_elo", "away_elo"]
SCHED_F = ([f"{s}_{k}" for s in SIDES for k in ("rest", "b2b", "games_6d", "miles", "miles_7d")]
           + ["away_b2b_road"])
ROSTER_F = [f"{s}_{k}" for s in SIDES for k in ("veterans", "all_stars")]
AVAIL_F = [f"{s}_{k}" for s in SIDES for k in ("all_stars_exp", "avail")]
BASE_F = ELO_F + SCHED_F + ROSTER_F + AVAIL_F
ALL_F = BASE_F + advanced.FEATURES
ELO_ONLY = "Elo only (home Elo, away Elo)"
FULL = "+ advanced team stats"
FEATURE_SETS = {
    ELO_ONLY: ELO_F,
    "+ schedule and travel": ELO_F + SCHED_F,
    "+ veterans and All-Stars": ELO_F + SCHED_F + ROSTER_F,
    "+ likelihood of playing": BASE_F,
    FULL: ALL_F,
}
# (label, feature set, learner). The logistic rows are nested, so each one
# shows what the next family of features adds; the boosted-tree rows get
# the same columns and are free to find interactions between them.
# Every stat at every look-back (3, 5, 7, 10, 20 games, season, 365 days).
EVERYTHING_F = BASE_F + [c for tag in advanced.WINDOWS for c in advanced.window_columns(tag)]
GBM_ALL = "Boosted trees, all features"
MODELS = [(name, cols, "logistic") for name, cols in FEATURE_SETS.items()] + [
    ("+ every form window (logistic)", EVERYTHING_F, "logistic"),
    ("Boosted trees, without advanced stats", BASE_F, "gbm"),
    (GBM_ALL, ALL_F, "gbm"),
    ("Boosted trees, every form window", EVERYTHING_F, "gbm"),
]
GBM_GRID = [(rounds, leaves) for rounds in (60, 120, 250) for leaves in (4, 8)]


def grid(kind: str) -> list:
    return C_GRID if kind == "logistic" else GBM_GRID


def make(kind: str, hp):
    if kind == "logistic":
        return learners.make("logistic", C=hp)
    rounds, leaves = hp
    return learners.make("gbm", max_iter=rounds, max_leaf_nodes=leaves, min_samples_leaf=30)


def build(cache: Path, last_season: int) -> dict:
    """Everything up to the modelling frame."""
    seasons = range(ELO_FIRST, last_season + 1)
    schedule = data.schedules(seasons, cache)
    spine = data.build_spine(schedule)
    params, table = elo.tune(spine, ELO_TUNE)
    ratings = elo.run(spine, params)
    sched = F.schedule_features(spine)

    feat_seasons = list(range(min(PLAY_TRAIN) - 1, last_season + 1))
    box = data.player_boxes(feat_seasons, cache)
    stars = data.all_stars(box, schedule)
    sub = spine[spine["season"].isin(feat_seasons)].reset_index(drop=True)
    rosters = {y: data.fetch("espn_nba_rosters", f"rosters_{y}.parquet", cache) for y in feat_seasons}
    cross = {y: data.fetch("nba_crosswalk", f"nba_player_crosswalk_{y}.parquet", cache)
             for y in feat_seasons}
    reports = [r for y in feat_seasons
               if (r := data.fetch("nba_stats_injury_report", f"injury_report_{y}.parquet", cache))
               is not None]
    # A season with no roster file borrows the next season's, a year younger.
    exp = F.experience(rosters)
    for y in feat_seasons:
        if rosters.get(y) is None and rosters.get(y + 1) is not None:
            exp.update({(y, a): max(0.0, v - 1) for (s_, a), v in list(exp.items()) if s_ == y + 1})
    listed = F.last_reports(pd.concat(reports, ignore_index=True), sub, F.id_map(cross))
    cand = F.candidates(sub, F.player_games(box, sub), listed, exp, stars, sched)

    play = F.PlayModel.fit(cand[cand["season"].isin(PLAY_TRAIN)])
    team = F.team_features(cand, play.predict(cand))
    tg = advanced.load_team_games(feat_seasons, sub, cache)
    tg = tg.merge(sub[["game_id", "season"]], on="game_id")
    adv = advanced.rolling_features(tg, sub)
    windows = advanced.window_features(tg, sub)
    frame = (spine.merge(ratings, on="game_id").merge(sched, on="game_id")
             .merge(team, on="game_id", how="left").merge(adv, on="game_id", how="left")
             .merge(windows, on="game_id", how="left"))
    return {"frame": frame, "spine": spine, "team_games": tg, "windows": windows, "sub": sub, "elo": params, "elo_table": table,
            "play": play, "cand": cand, "stars": stars, "listed": listed}


def fit_score(train, test, cols, hp, kind="logistic"):
    model = make(kind, hp).fit(train[cols], train["home_win"].astype(int))
    return score_binary(test["home_win"].to_numpy(), model.predict_proba(test[cols])[:, 1]), model


def evaluate(frame: pd.DataFrame) -> dict:
    pool = frame[frame["season"].isin(EVAL) & frame["played"]].reset_index(drop=True)
    y = pool["home_win"].to_numpy()
    out: dict = {"games": {str(s): int((pool["season"] == s).sum()) for s in EVAL},
                 "home_win_rate": round(float(y.mean()), 4)}

    # ---- 1. shuffled 60/20/20, both seasons mixed -------------------------
    train, rest = train_test_split(pool, test_size=0.4, random_state=SEED, stratify=pool["season"])
    val, test = train_test_split(rest, test_size=0.5, random_state=SEED, stratify=rest["season"])
    split = {"n": {"train": len(train), "validation": len(val), "test": len(test)}, "rows": []}
    base = float(train["home_win"].mean())
    for name, part in (("validation", val), ("test", test)):
        yy = part["home_win"].to_numpy()
        split.setdefault("baselines", {})[name] = {
            "always_home": score_binary(yy, np.full(len(yy), base)).row("home-court rate only"),
            "elo_engine": score_binary(yy, part["elo_prob"].to_numpy()).row("Elo engine's own probability"),
        }
    chosen = {}
    for label, cols, kind in MODELS:
        best = min(grid(kind), key=lambda hp: fit_score(train, val, cols, hp, kind)[0].log_loss)
        chosen[label] = best
        tr = fit_score(train, train, cols, best, kind)[0]
        va = fit_score(train, val, cols, best, kind)[0]
        te, model = fit_score(train, test, cols, best, kind)
        split["rows"].append({"model": label, "learner": kind, "setting": best, "features": len(cols),
                              "train": tr.row(label), "validation": va.row(label), "test": te.row(label)})
        if label == FULL:
            coef = model.named_steps["clf"].coef_[0]
            out["coefficients"] = sorted(
                ({"feature": c, "std_coef": round(float(w), 3)} for c, w in zip(cols, coef)),
                key=lambda r: -abs(r["std_coef"]))
    out["mixed_split"] = split
    out["chosen"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in chosen.items()}

    # ---- 2. repeated 5-fold CV on the same pool ---------------------------
    rkf = RepeatedStratifiedKFold(n_splits=5, n_repeats=CV_REPEATS, random_state=SEED)
    strat = pool["season"].astype(str) + "_" + pool["home_win"].astype(int).astype(str)
    labels = [m[0] for m in MODELS]
    per_repeat: dict[str, list] = {k: [] for k in labels}
    acc: dict[str, list] = {k: [] for k in labels}
    folds = list(rkf.split(pool, strat))
    for rep in range(CV_REPEATS):
        loss = {k: np.zeros(len(pool)) for k in labels}
        hit = {k: np.zeros(len(pool)) for k in labels}
        for tr_idx, te_idx in folds[rep * 5:(rep + 1) * 5]:
            tr, te = pool.iloc[tr_idx], pool.iloc[te_idx]
            for label, cols, kind in MODELS:
                s, m = fit_score(tr, te, cols, chosen[label], kind)
                loss[label][te_idx] = s.per_row_loss
                hit[label][te_idx] = (m.predict_proba(te[cols])[:, 1] >= 0.5) == (te["home_win"] > 0.5)
        for label in labels:
            per_repeat[label].append(loss[label].mean())
            acc[label].append(hit[label].mean())
    ref = np.array(per_repeat[ELO_ONLY])
    out["cross_validation"] = {
        "scheme": f"5-fold, {CV_REPEATS} repeats, stratified by season and result", "repeats": CV_REPEATS,
        "rows": [{"model": k,
                  "log_loss": round(float(np.mean(v)), 5), "log_loss_sd": round(float(np.std(v)), 5),
                  "accuracy": round(float(np.mean(acc[k])), 4),
                  "vs_elo_only": round(float(np.mean(np.array(v) - ref)), 5),
                  "better_in_repeats": int(np.sum(np.array(v) < ref))}
                 for k, v in per_repeat.items()],
        "elo_engine": score_binary(y, pool["elo_prob"].to_numpy()).row("Elo engine's own probability"),
        "always_home": score_binary(y, np.full(len(y), y.mean())).row("home-court rate only"),
    }

    # ---- 3. forward: last season -> this season ---------------------------
    a, b = pool[pool["season"] == EVAL[0]], pool[pool["season"] == EVAL[1]]
    fwd = {"n": {"train": len(a), "test": len(b)}, "rows": []}
    if len(b):
        yb = b["home_win"].to_numpy()
        fwd["rows"].append(score_binary(yb, np.full(len(yb), a["home_win"].mean())).row("home-court rate only"))
        fwd["rows"].append(score_binary(yb, b["elo_prob"].to_numpy()).row("Elo engine's own probability"))
        for label, cols, kind in MODELS:
            fwd["rows"].append(fit_score(a, b, cols, chosen[label], kind)[0].row(label))
    out["forward"] = fwd
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=data.CACHE)
    parser.add_argument("--out", type=Path, default=data.ARTIFACTS)
    parser.add_argument("--last-season", type=int, default=max(EVAL))
    args = parser.parse_args()

    built = build(args.cache, args.last_season)
    frame, play, cand = built["frame"], built["play"], built["cand"]
    results = evaluate(frame)
    results["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    results["elo"] = {"params": built["elo"].to_dict(), "tuned_on": f"{ELO_TUNE[0] - 1}-{str(ELO_TUNE[0])[-2:]} to {ELO_TUNE[-1] - 1}-{str(ELO_TUNE[-1])[-2:]}",
                      "top_of_grid": built["elo_table"][:5]}
    ev = cand[cand["season"].isin(EVAL) & cand["played"].notna()]
    p = play.predict(ev)
    results["play_model"] = {
        "trained_on": PLAY_TRAIN, "rows_trained": int(cand["season"].isin(PLAY_TRAIN).sum()),
        "coefficients": play.coefficients(),
        "holdout": score_binary(ev["played"].to_numpy(), p).row("P(play), evaluation seasons"),
        "played_share_by_status": {
            s: {"played_share": round(float(r["played_share"]), 3), "n": int(r["n"])}
            for s, r in F.status_table(ev).iterrows()},
        "b2b_all_stars": {
            "second_night_played": round(float(ev[(ev.all_star == 1) & (ev.b2b == 1)]["played"].mean()), 3),
            "other_nights_played": round(float(ev[(ev.all_star == 1) & (ev.b2b == 0)]["played"].mean()), 3),
            "n_second_night": int(((ev.all_star == 1) & (ev.b2b == 1)).sum())},
    }
    pool = frame[frame["season"].isin(EVAL) & frame["played"]]
    results["coverage"] = {
        "all_stars_by_season": {str(k): len(v) for k, v in built["stars"].items()},
        "games_with_injury_report": round(float(np.mean(
            [(g, h) in built["listed"] or (g, a) in built["listed"]
             for g, h, a in zip(pool["game_id"], pool["home"], pool["away"])])), 4),
        "feature_non_null_min": round(float(pool[ALL_F].notna().mean().min()), 4),
    }

    eval_pool = frame[frame["season"].isin(EVAL) & frame["played"]].reset_index(drop=True)
    stab = form.stability(built["team_games"], built["windows"], built["sub"], EVAL)
    results["form_windows"] = form.summarise(stab, form.win_value(eval_pool, SEED))
    results["interactions"] = interactions.analyse(
        eval_pool, ALL_F, tuple(results["chosen"][GBM_ALL]), args.out, SEED)
    results["feature_counts"] = {label: len(cols) for label, cols, _ in MODELS}

    args.out.mkdir(parents=True, exist_ok=True)
    # The forest model (forest.py) keeps its summary in this file too; a
    # rerun of this pipeline must not drop it.
    previous = args.out / "results.json"
    if previous.exists():
        kept = json.loads(previous.read_text()).get("forest_v1")
        if kept is not None:
            results["forest_v1"] = kept
    (args.out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    keep = (["game_id", "season", "date", "home", "away", "home_score", "away_score", "home_win",
             "elo_prob"] + ALL_F)
    table = frame[frame["season"].isin(EVAL)][keep]
    numeric = table.select_dtypes("number").columns
    table.assign(**{c: table[c].round(4) for c in numeric}).to_csv(
        args.out / "games_features.csv", index=False)
    from nba.model import report
    report.write(results, args.out.parent / "README.md")
    print(f"wrote {args.out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

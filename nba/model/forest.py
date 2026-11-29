"""
NBA model v1: one random forest on everything, then trimmed.

    python -m nba.model.forest            # full run, writes artifacts/ and FINDINGS.md

A single `RandomForestRegressor` predicts the home margin from every
pre-game feature there is. The margin becomes a home win probability
through a normal CDF (spread = the forest's out-of-bag residual spread on
the training games) and is then Platt-calibrated on the same out-of-bag
predictions. Out-of-bag predictions are out-of-fold by construction: each
training game is predicted only by trees that never saw it.

Seasons (named by the year they end): train on 2022-23 to 2024-25, test
on 2025-26 plus 2026-27 to date. The test games are never used to choose
anything.

Backward elimination runs inside the training seasons only, with
forward-chained folds (fit 2022-23, score 2023-24; fit 2022-23 and
2023-24, score 2024-25). Each round every remaining feature is removed in
turn and the model re-scored; the feature whose removal hurts least is
dropped for good. While more than `FAST_ABOVE` features remain, the three
weakest go per round to keep the loop near an hour. It stops at
`FLOOR` features.

The existing logistic pipeline (`run.py`) is untouched; this module only
reuses its feature builders.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression

from nba.model import advanced as A
from nba.model import data, elo, features as F, odds, player_value as PV, shotstats as SS
from nba.model.run import AVAIL_F, ELO_F, ROSTER_F, SCHED_F

TRAIN = [2023, 2024, 2025]
TEST = [2026, 2027]
FEATURE_SEASONS = list(range(2022, 2028))     # 2021-22 is warm-up for the rolling stats
ELO_FIRST = 2015
SEED = 2026
FLOOR = 10
FAST_ABOVE = 30
FAST_DROP = 3
TREES_SEARCH = 100
TREES_FINAL = 500
MIN_LEAF = 15
MAX_FEATURES = 0.33
TAGS = ("season", "g10")
LEAK_GAMES = 4
PREFIX = "bpm"                                 # the stand-in rating; "darko" once supplied

BASE_F = ELO_F + SCHED_F + ROSTER_F + AVAIL_F
TEAM_STATS = A.STATS + SS.STATS
TEAM_F = [f"{side}_{s}_{tag}" for tag in TAGS for side in ("home", "away") for s in TEAM_STATS]
MATCHUPS = {
    # name: (home-side column stem, away-side column stem, how they combine)
    "m_3pa_home": ("home_fg3_rate", "away_opp_fg3_rate", "product"),
    "m_3pa_away": ("away_fg3_rate", "home_opp_fg3_rate", "product"),
    "m_orb_home": ("home_oreb_pct", "away_opp_oreb_pct", "product"),
    "m_orb_away": ("away_oreb_pct", "home_opp_oreb_pct", "product"),
    "m_rim_home": ("home_rim_rate", "away_opp_rim_rate", "product"),
    "m_rim_away": ("away_rim_rate", "home_opp_rim_rate", "product"),
    "m_rtg_home": ("home_off_rtg", "away_def_rtg", "mean"),
    "m_rtg_away": ("away_off_rtg", "home_def_rtg", "mean"),
}
MATCH_F = [f"{name}_{tag}" for tag in TAGS for name in MATCHUPS]
PV_F = PV.columns(PREFIX)
ALL_F = BASE_F + TEAM_F + MATCH_F + PV_F


# --------------------------------------------------------------------------
# frame
# --------------------------------------------------------------------------
def add_matchups(frame: pd.DataFrame) -> pd.DataFrame:
    """Matchup columns: one side's tendency against what the other allows."""
    out = {}
    for tag in TAGS:
        def col(stem: str) -> pd.Series:
            side, stat = stem.split("_", 1)
            if stat in ("rim_rate", "opp_rim_rate"):
                opp = "opp_" if stat.startswith("opp_") else ""
                return frame[f"{side}_{opp}layup_rate_{tag}"] + frame[f"{side}_{opp}dunk_rate_{tag}"]
            return frame[f"{stem}_{tag}"]
        for name, (a, b, how) in MATCHUPS.items():
            out[f"{name}_{tag}"] = col(a) * col(b) if how == "product" else (col(a) + col(b)) / 2
    return pd.concat([frame, pd.DataFrame(out, index=frame.index)], axis=1)


def experience_table(seasons, cross, cache) -> dict[tuple[int, int], float]:
    """Years of experience per (season, ESPN athlete). ESPN's roster file
    where it exists; otherwise the stats.nba.com roster for that season
    (`exp`, "R" for a rookie) mapped through the id crosswalk."""
    rosters = {y: data.fetch("espn_nba_rosters", f"rosters_{y}.parquet", cache) for y in seasons}
    exp = F.experience(rosters)
    ids = F.id_map(cross)
    for y in seasons:
        if rosters[y] is not None:
            continue
        nba = data.fetch("nba_stats_rosters", f"rosters_{y}.parquet", cache)
        if nba is None:
            continue
        years = pd.to_numeric(nba["exp"].replace("R", 0), errors="coerce")
        for pid, v in zip(pd.to_numeric(nba["player_id"], errors="coerce"), years):
            athlete = ids.get((y, int(pid))) if pd.notna(pid) else None
            if athlete is not None and pd.notna(v):
                exp[(y, athlete)] = float(v)
    return exp


def play_probabilities(cand: pd.DataFrame) -> np.ndarray:
    """P(play) for every roster row, never fitted on the season it is
    applied to: each training season is predicted by a model fitted on the
    other two, and every other season by a model fitted on all three."""
    p = np.full(len(cand), np.nan)
    season = cand["season"].to_numpy()
    for s in TRAIN:
        model = F.PlayModel.fit(cand[cand["season"].isin([t for t in TRAIN if t != s])])
        mask = season == s
        p[mask] = model.predict(cand[mask])
    rest = ~np.isin(season, TRAIN)
    if rest.any():
        p[rest] = F.PlayModel.fit(cand[cand["season"].isin(TRAIN)]).predict(cand[rest])
    return p


def elo_params() -> elo.EloParams:
    """The parameters already tuned by run.py; this module does not retune."""
    path = data.ARTIFACTS / "results.json"
    if path.exists():
        p = json.loads(path.read_text())["elo"]["params"]
        return elo.EloParams(p["k"], p["home_adv"], p["carry"])
    return elo.EloParams(16.0, 55.0, 0.7)


def build(cache: Path, hide_game: int | None = None) -> pd.DataFrame:
    """The modelling frame: one row per regular-season game, 2021-22 on.

    `hide_game` rebuilds the frame as if that game had not been played
    (no score, no box score, no shots). It exists for the leak check: the
    game's own feature row must come out identical."""
    spine = data.build_spine(data.schedules(range(ELO_FIRST, max(FEATURE_SEASONS) + 1), cache))
    schedule = data.schedules(FEATURE_SEASONS, cache)
    box = data.player_boxes(FEATURE_SEASONS, cache)
    team_box = pd.concat([f for y in FEATURE_SEASONS if (f := data.fetch(
        "espn_nba_team_boxscores", f"team_box_{y}.parquet", cache)) is not None], ignore_index=True)
    shots = pd.concat([f for y in FEATURE_SEASONS if (f := data.fetch(
        "espn_nba_shots", f"shots_{y}.parquet", cache)) is not None], ignore_index=True)
    if hide_game is not None:
        hit = spine["game_id"] == hide_game
        spine.loc[hit, ["home_score", "away_score", "home_win"]] = np.nan
        spine.loc[hit, "played"] = False
        box = box[box["game_id"].astype("int64") != hide_game]
        team_box = team_box[team_box["game_id"].astype("int64") != hide_game]
        shots = shots[shots["game_id"].astype("int64") != hide_game]

    ratings = elo.run(spine, elo_params())
    sub = spine[spine["season"].isin(FEATURE_SEASONS)].reset_index(drop=True)
    sched = F.schedule_features(sub)

    cross = {y: data.fetch("nba_crosswalk", f"nba_player_crosswalk_{y}.parquet", cache)
             for y in FEATURE_SEASONS}
    ids = F.id_map(cross)
    reports = pd.concat([r for y in FEATURE_SEASONS if (r := data.fetch(
        "nba_stats_injury_report", f"injury_report_{y}.parquet", cache)) is not None],
        ignore_index=True)
    stars = data.all_stars(box, schedule)
    cand = F.candidates(sub, F.player_games(box, sub), F.last_reports(reports, sub, ids),
                        experience_table(FEATURE_SEASONS, cross, cache), stars, sched)
    p_play = play_probabilities(cand)
    team = F.team_features(cand, p_play)

    impact = {y: data.fetch("nba_player_impact", f"nba_player_impact_{y}.parquet", cache)
              for y in FEATURE_SEASONS}
    starts = {int(s): g["date"].min() for s, g in sub.groupby("season")}
    dated = PV.as_of(PV.prior_season_bpm(impact, ids, starts), sub["date"])
    values = PV.team_values(cand, p_play, dated, sub[["game_id", "date"]], PREFIX)

    tg = A.team_games(team_box, shots, sub).merge(
        SS.team_games(shots, team_box, sub), on=["game_id", "team"], how="left")
    tg = tg.merge(sub[["game_id", "season"]], on="game_id")
    windows = A.window_features(tg, sub, tags=TAGS, stats=TEAM_STATS)

    frame = (sub.merge(ratings, on="game_id").merge(sched, on="game_id")
             .merge(team, on="game_id", how="left").merge(values, on="game_id", how="left")
             .merge(windows, on="game_id", how="left"))
    frame = add_matchups(frame)
    frame["margin"] = frame["home_score"] - frame["away_score"]
    return frame


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def forest(trees: int, jobs: int = 1, seed: int = SEED) -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=trees, min_samples_leaf=MIN_LEAF,
                                 max_features=MAX_FEATURES, oob_score=True, bootstrap=True,
                                 n_jobs=jobs, random_state=seed)


class MarginModel:
    """Forest on margin -> normal CDF -> Platt calibration, all from the
    training games' out-of-bag predictions."""

    def __init__(self, cols: list[str], trees: int, jobs: int = 1, seed: int = SEED):
        self.cols, self.rf = list(cols), forest(trees, jobs, seed)

    def fit(self, train: pd.DataFrame) -> "MarginModel":
        y = train["margin"].to_numpy(float)
        self.rf.fit(train[self.cols], y)
        oob = self.rf.oob_prediction_
        self.sd = float(np.std(y - oob))
        self.platt = LogisticRegression(C=1e6, max_iter=1000).fit(
            self._logit(oob).reshape(-1, 1), (y > 0).astype(int))
        return self

    def _logit(self, margin: np.ndarray) -> np.ndarray:
        p = np.clip(norm.cdf(margin / self.sd), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def predict_margin(self, frame: pd.DataFrame) -> np.ndarray:
        return self.rf.predict(frame[self.cols])

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.platt.predict_proba(self._logit(self.predict_margin(frame)).reshape(-1, 1))[:, 1]


def metrics(y_win: np.ndarray, p: np.ndarray, margin: np.ndarray | None = None,
            pred_margin: np.ndarray | None = None) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    out = {"log_loss": float(-np.mean(y_win * np.log(p) + (1 - y_win) * np.log(1 - p))),
           "accuracy": float(np.mean((p >= 0.5) == (y_win > 0.5))), "n": int(len(y_win))}
    if margin is not None and pred_margin is not None:
        out["margin_mae"] = float(np.mean(np.abs(margin - pred_margin)))
    return out


def folds(train: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Forward-chained, blocked by season: every fold scores a season
    using only earlier ones."""
    seasons = sorted(train["season"].unique())
    return [(np.flatnonzero(train["season"].isin(seasons[:i]).to_numpy()),
             np.flatnonzero((train["season"] == seasons[i]).to_numpy()))
            for i in range(1, len(seasons))]


def cv_score(train: pd.DataFrame, cols: list[str], trees: int | None = None,
             seed: int = SEED) -> dict:
    """Pooled out-of-fold metrics over the forward folds."""
    trees = trees or TREES_SEARCH
    p, m, idx = [], [], []
    for tr, va in folds(train):
        model = MarginModel(cols, trees, seed=seed).fit(train.iloc[tr])
        part = train.iloc[va]
        p.append(model.predict_proba(part))
        m.append(model.predict_margin(part))
        idx.append(va)
    idx = np.concatenate(idx)
    part = train.iloc[idx]
    return metrics(part["home_win"].to_numpy(), np.concatenate(p),
                   part["margin"].to_numpy(float), np.concatenate(m))


def test_score(train: pd.DataFrame, test: pd.DataFrame, cols: list[str],
               trees: int | None = None, jobs: int = -1) -> tuple[dict, MarginModel, np.ndarray]:
    model = MarginModel(cols, trees or TREES_FINAL, jobs).fit(train)
    p = model.predict_proba(test)
    return (metrics(test["home_win"].to_numpy(), p, test["margin"].to_numpy(float),
                    model.predict_margin(test)), model, p)


# --------------------------------------------------------------------------
# backward elimination
# --------------------------------------------------------------------------
def step_size(n: int, floor: int = FLOOR, fast_above: int = FAST_ABOVE,
              fast_drop: int = FAST_DROP) -> int:
    """How many features to drop this round: several while the set is
    large, one at a time below `fast_above`, never past `floor`."""
    if n <= floor:
        return 0
    if n > fast_above:
        return min(fast_drop, n - fast_above)
    return 1


def eliminate(train: pd.DataFrame, cols: list[str], score=cv_score, jobs: int = 4,
              floor: int = FLOOR, log=print) -> list[dict]:
    """The elimination curve: one entry per feature count, each with the
    CV metrics of that set, the set itself, and what was dropped to reach
    the next one. Removal is judged only by dropping and re-scoring."""
    current = list(cols)
    curve = []
    while True:
        here = score(train, current)
        # `n` is the feature count; the scorer's own `n` (rows scored) is kept as `rows`.
        entry = {**here, "rows": here.get("n"), "n": len(current),
                 "features": list(current), "dropped": []}
        curve.append(entry)
        k = step_size(len(current), floor)
        if k == 0:
            break
        trial = Parallel(n_jobs=jobs)(
            delayed(score)(train, [c for c in current if c != f]) for f in current)
        # Lowest log loss after removal = the feature the model misses least.
        order = np.argsort([t["log_loss"] for t in trial])
        drop = [current[i] for i in order[:k]]
        entry["dropped"] = drop
        entry["log_loss_without"] = {current[i]: round(trial[i]["log_loss"], 5) for i in order[:k]}
        current = [c for c in current if c not in drop]
        log(f"  {entry['n']:3d} features  cv log loss {here['log_loss']:.4f}  dropped {', '.join(drop)}")
    return curve


def choose(curve: list[dict], noise: float) -> dict:
    """The smallest feature set within `noise` of the best CV log loss."""
    best = min(c["log_loss"] for c in curve)
    return min((c for c in curve if c["log_loss"] <= best + noise), key=lambda c: c["n"])


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------
def leak_check(cache: Path, frame: pd.DataFrame, cols: list[str], games: list[int]) -> list[dict]:
    """Rebuild the frame with each game hidden (no result, no box score)
    and confirm its feature row does not change."""
    out = []
    base = frame.set_index("game_id")
    for gid in games:
        alt = build(cache, hide_game=gid).set_index("game_id")
        a, b = base.loc[gid, cols].to_numpy(float), alt.loc[gid, cols].to_numpy(float)
        same = np.isclose(a, b, rtol=0, atol=1e-9, equal_nan=True)
        diff = np.nan_to_num(np.abs(a - b), nan=0.0)
        out.append({"game_id": int(gid), "season": int(base.loc[gid, "season"]),
                    "features_checked": len(cols),
                    "changed": [c for c, ok in zip(cols, same) if not ok],
                    "max_abs_change": float(diff.max())})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=data.CACHE)
    parser.add_argument("--out", type=Path, default=data.ARTIFACTS)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--skip-elimination", action="store_true",
                        help="reuse the curve already in forest_results.json")
    args = parser.parse_args()
    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "forest_results.json"
    prior = json.loads(out_path.read_text()) if out_path.exists() else {}

    frame = build(args.cache)
    played = frame[frame["played"]]
    train = played[played["season"].isin(TRAIN)].reset_index(drop=True)
    test = played[played["season"].isin(TEST)].reset_index(drop=True)
    y_test = test["home_win"].to_numpy()
    print(f"frame built in {time.time() - t0:.0f}s: train {len(train)}, test {len(test)}, "
          f"{len(ALL_F)} features")

    res: dict = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "train_seasons": TRAIN, "test_seasons": TEST,
        "games": {"train": len(train), "test": len(test),
                  "test_by_season": {str(s): int((test["season"] == s).sum()) for s in TEST}},
        "model": {"learner": "RandomForestRegressor on home margin", "trees_final": TREES_FINAL,
                  "trees_search": TREES_SEARCH, "min_samples_leaf": MIN_LEAF,
                  "max_features": MAX_FEATURES, "rating_prefix": PREFIX},
        "feature_counts": {"existing": len(BASE_F), "team_stats": len(TEAM_F),
                           "matchups": len(MATCH_F), "player_value": len(PV_F), "all": len(ALL_F)},
        "feature_non_null_min": {"train": round(float(train[ALL_F].notna().mean().min()), 4),
                                 "test": round(float(test[ALL_F].notna().mean().min()), 4)},
    }

    # ---- reproduce the existing Elo number on the same games --------------
    elo_engine = metrics(y_test, test["elo_prob"].to_numpy())
    res["elo_engine_test"] = elo_engine
    old = json.loads((args.out / "results.json").read_text()) if (args.out / "results.json").exists() else {}
    res["reproduction"] = {
        "expected_games": sum(old.get("games", {}).values()) or None,
        "expected_elo_log_loss": old.get("cross_validation", {}).get("elo_engine", {}).get("log_loss"),
        "games": len(test), "elo_log_loss": round(elo_engine["log_loss"], 5)}
    print("reproduction:", res["reproduction"])

    # ---- all-in, Elo only ---------------------------------------------------
    res["cv"] = {"all_in": cv_score(train, ALL_F), "elo_only": cv_score(train, ELO_F)}
    all_in, all_model, p_all = test_score(train, test, ALL_F)
    elo_only, _, p_elo = test_score(train, test, ELO_F)
    res["test"] = {"all_in": all_in, "elo_only_forest": elo_only}
    print("all-in test:", all_in, "| elo-only forest:", elo_only)

    # ---- backward elimination (training seasons only) ----------------------
    if args.skip_elimination and "elimination" in prior:
        curve = prior["elimination"]["curve"]
    else:
        t1 = time.time()
        curve = eliminate(train, ALL_F, jobs=args.jobs)
        print(f"elimination took {(time.time() - t1) / 60:.1f} min")
    best = min(curve, key=lambda c: c["log_loss"])
    seeds = [cv_score(train, best["features"], seed=SEED + i)["log_loss"] for i in range(1, 6)]
    noise = 2 * float(np.std(seeds))
    picked = choose(curve, noise)
    res["elimination"] = {
        "curve": curve, "best_n": best["n"], "best_log_loss": best["log_loss"],
        "seed_sd": float(np.std(seeds)), "noise": noise, "picked_n": picked["n"],
        "picked_features": picked["features"], "picked_cv": {k: picked[k] for k in
                                                              ("log_loss", "accuracy", "margin_mae")},
        "schedule": f"drop {FAST_DROP} per round above {FAST_ABOVE} features, then 1; floor {FLOOR}",
    }
    trimmed, trim_model, p_trim = test_score(train, test, picked["features"])
    res["test"]["trimmed"] = trimmed
    floor_set = next(c for c in curve if c["n"] == min(x["n"] for x in curve))
    res["test"]["floor"], _, _ = test_score(train, test, floor_set["features"])
    res["elimination"]["floor_features"] = floor_set["features"]
    print("trimmed test:", trimmed)

    # ---- player-value stack-up ---------------------------------------------
    rest = [c for c in ALL_F if c not in PV_F]
    variants = {"no player value": rest}
    for v in PV.VERSIONS:
        variants[f"{v} only"] = rest + PV.columns(PREFIX, (v,))
    variants["all four"] = rest + PV.columns(PREFIX, tuple(PV.VERSIONS))
    variants["all four + gaps"] = ALL_F
    res["player_value_stack"] = {
        name: {"cv": cv_score(train, cols), "test": test_score(train, test, cols)[0],
               "features": len(cols)}
        for name, cols in variants.items()}

    # ---- closing line -------------------------------------------------------
    close = odds.closing(odds.load_snapshots(), test)
    priced = test.merge(close, on="game_id")
    yp = priced["home_win"].to_numpy()
    pos = {g: i for i, g in enumerate(test["game_id"])}
    rows = np.array([pos[g] for g in priced["game_id"]])
    res["benchmark"] = {
        "games_with_closing_line": len(priced), "test_games": len(test),
        "median_hours_before_tip": round(float(priced["hours_before_tip"].median()), 2),
        "rows": {
            "Closing line (no vig)": metrics(yp, priced["close_prob"].to_numpy()),
            "Elo engine's own probability": metrics(yp, priced["elo_prob"].to_numpy()),
            "Forest, Elo only": metrics(yp, p_elo[rows]),
            "Forest, all in": metrics(yp, p_all[rows]),
            "Forest, trimmed": metrics(yp, p_trim[rows]),
        }}

    # ---- interactions -------------------------------------------------------
    from nba.model import forest_plots
    res["interactions"] = {
        "all_in": forest_plots.interactions(all_model, train, ALL_F, args.out, "all_in", SEED),
        "trimmed": forest_plots.interactions(trim_model, train, picked["features"], args.out,
                                             "trimmed", SEED)}
    forest_plots.elimination_curve(curve, picked["n"], args.out / "elimination_curve.png")

    # ---- leak check ---------------------------------------------------------
    sample = (test.sample(LEAK_GAMES - 1, random_state=SEED)["game_id"].tolist()
              + [int(train["game_id"].iloc[700])])
    res["leak_check"] = leak_check(args.cache, frame, ALL_F, sample)
    print("leak check:", [(c["game_id"], len(c["changed"])) for c in res["leak_check"]])

    res["minutes"] = round((time.time() - t0) / 60, 1)
    out_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    # Keep the main results file in step without touching what run.py wrote.
    main_path = args.out / "results.json"
    if main_path.exists():
        merged = json.loads(main_path.read_text())
        merged["forest_v1"] = {k: res[k] for k in ("generated_at", "games", "test", "cv", "benchmark",
                                                    "feature_counts")}
        merged["forest_v1"]["picked_features"] = picked["features"]
        main_path.write_text(json.dumps(merged, indent=1), encoding="utf-8")
        from nba.model import report
        report.write(merged, args.out.parent / "README.md")
    from nba.model import findings
    findings.write(res, args.out.parent / "FINDINGS.md")
    print(f"done in {res['minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

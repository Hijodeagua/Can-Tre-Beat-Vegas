"""Round 5: do the star features help the game model?

The round 2 best forest (43 features, trained on 2022-23 to 2024-25) is
refitted with the new team features added in several ways ("arms"), and
each arm is scored on the same 1,511 test games as every earlier round.

Arms the brief asks for: play chances only, expected points lost only,
both, both with the availability family replaced, and expected points
lost from a plain doubled rating swing. Arms of mine are labelled as
such: points lost against recent form, home-minus-away columns, the
day-before and report-only versions, and a straight-line correction of
the round 2 forest's margin.

The arm called "the new model" is the one with the lowest forward-chained
log loss on the TRAINING seasons. The test games choose nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, LogisticRegression

from . import forest as FO
from . import playmodel as PM
from . import tournament as T

FAMILIES = ("elo", "efficiency", "availability", "player_value", "matchup")     # round 2 best
SEEDS = [FO.SEED + i for i in range(5)]
BOOT = 2000
EPS = 1e-6
SEASON_LABEL = {2026: "2025-26", 2027: "2026-27"}
GROUPS = ["no star out", "home star out", "away star out", "both sides"]
GROUP_LABEL = {"no star out": "No star out", "home star out": "Home star out",
               "away star out": "Away star out", "both sides": "Stars out on both sides"}
MIN_SAT = 5                                  # round 4's floor for a player's on-off swing


def sides(*names: str) -> list[str]:
    return [f"{side}_{n}" for side in ("home", "away") for n in names]


def reference_columns(out: Path) -> list[str]:
    champs = json.loads((out / "tournament_champions.json").read_text())
    return [c for f in FAMILIES for c in champs[f]["features"]]


def availability_columns(out: Path) -> list[str]:
    return list(json.loads((out / "tournament_champions.json").read_text())["availability"]["features"])


def arms(out: Path) -> dict[str, dict]:
    ref = reference_columns(out)
    no_avail = [c for c in ref if c not in set(availability_columns(out))]
    play, epl = sides("p_top1", "p_top2"), sides("epl")
    return {
        "r2_refit": {"label": "Round 2 best, refitted here", "cols": ref, "source": "reference"},
        "play": {"label": "+ play chances", "cols": ref + play, "source": "brief"},
        "epl": {"label": "+ expected points lost", "cols": ref + epl, "source": "brief"},
        "both": {"label": "+ play chances and points lost", "cols": ref + play + epl, "source": "brief"},
        "replace": {"label": "Both, replacing the availability family", "cols": no_avail + play + epl, "source": "brief"},
        "epl_rating": {"label": "+ points lost from doubled rating swing", "cols": ref + sides("epl_rating"),
                       "source": "brief"},
        "both_rating": {"label": "+ play chances and doubled-rating points lost",
                        "cols": ref + play + sides("epl_rating"), "source": "brief"},
        "epl_rel": {"label": "+ points lost against recent form", "cols": ref + sides("epl_rel"), "source": "mine"},
        "all_three": {"label": "+ play chances, points lost, and against recent form",
                      "cols": ref + play + epl + sides("epl_rel"), "source": "mine"},
        "diff": {"label": "+ home-minus-away play chances and points lost",
                 "cols": ref + ["diff_p_top1", "diff_p_top2", "diff_epl"], "source": "mine"},
        "day_before": {"label": "+ both, from the history-only play model",
                       "cols": ref + sides("p_top1_history", "p_top2_history", "epl_history"), "source": "mine"},
        "report": {"label": "+ points lost, from the report-only play model", "cols": ref + sides("epl_report"),
                   "source": "mine"},
        "adjust_epl": {"label": "Round 2 margin, corrected for points lost", "cols": ref,
                       "adjust": ["diff_epl"], "source": "mine"},
        "adjust_rel": {"label": "Round 2 margin, corrected for points lost against recent form", "cols": ref,
                       "adjust": ["diff_epl_rel"], "source": "mine"},
        "adjust_both": {"label": "Round 2 margin, corrected for both", "cols": ref,
                        "adjust": ["diff_epl", "diff_epl_rel"], "source": "mine"},
    }


class Adjusted:
    """The forest's margin plus a straight-line correction. The line is
    fitted to the forest's out-of-bag misses on the training games, so it
    only picks up what the forest left on the table."""

    def __init__(self, cols: list[str], extra: list[str], trees: int, jobs: int = 1, seed: int = FO.SEED):
        self.base, self.extra = FO.MarginModel(cols, trees, jobs, seed), list(extra)

    def fit(self, train: pd.DataFrame) -> "Adjusted":
        self.base.fit(train)
        y = train["margin"].to_numpy(float)
        oob = self.base.rf.oob_prediction_
        self.line = LinearRegression().fit(train[self.extra].to_numpy(float), y - oob)
        fixed = oob + self.line.predict(train[self.extra].to_numpy(float))
        self.sd = float(np.std(y - fixed))
        self.platt = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(fixed).reshape(-1, 1), (y > 0).astype(int))
        return self

    def _logit(self, margin: np.ndarray) -> np.ndarray:
        p = np.clip(norm.cdf(margin / self.sd), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def predict_margin(self, frame: pd.DataFrame) -> np.ndarray:
        return self.base.predict_margin(frame) + self.line.predict(frame[self.extra].to_numpy(float))

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.platt.predict_proba(self._logit(self.predict_margin(frame)).reshape(-1, 1))[:, 1]


def make(arm: dict, trees: int, jobs: int, seed: int):
    if arm.get("adjust"):
        return Adjusted(arm["cols"], arm["adjust"], trees, jobs, seed)
    return FO.MarginModel(arm["cols"], trees, jobs, seed)


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))) if len(y) else np.nan


def paired(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, seed: int = 1) -> tuple[float, float]:
    """Log loss of a minus log loss of b on the same games: (difference, standard error)."""
    def ll(p):
        p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    d = ll(pa) - ll(pb)
    if not len(d):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    return float(d.mean()), float(d[rng.integers(0, len(d), size=(BOOT, len(d)))].mean(axis=1).std())


def paired_hits(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, seed: int = 1) -> tuple[float, float]:
    """Hit rate of a minus hit rate of b on the same games: (difference, standard error)."""
    d = ((pa >= 0.5) == (y > 0.5)).astype(float) - ((pb >= 0.5) == (y > 0.5)).astype(float)
    if not len(d):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    return float(d.mean()), float(d[rng.integers(0, len(d), size=(BOOT, len(d)))].mean(axis=1).std())


def cross_validate(train: pd.DataFrame, arm: dict, trees: int, jobs: int, seed: int) -> dict:
    """Forward-chained by season on the training seasons (``forest.folds``)."""
    p, idx = [], []
    for tr, va in FO.folds(train):
        model = make(arm, trees, jobs, seed).fit(train.iloc[tr])
        p.append(model.predict_proba(train.iloc[va]))
        idx.append(va)
    idx, p = np.concatenate(idx), np.concatenate(p)
    y = train["home_win"].to_numpy(float)[idx]
    return {"log_loss": log_loss(y, p), "accuracy": float(np.mean((p >= 0.5) == (y > 0.5))), "n": int(len(y)),
            "p": p, "idx": idx}


def test_row(test: pd.DataFrame, p: np.ndarray) -> dict:
    y = test["home_win"].to_numpy(float)
    row = {"test_games": int(len(y)), "test_log_loss": log_loss(y, p), "test_brier": float(np.mean((p - y) ** 2)),
           "test_accuracy": float(np.mean((p >= 0.5) == (y > 0.5)))}
    for season, label in SEASON_LABEL.items():
        m = (test["season"] == season).to_numpy()
        row[f"accuracy_{label.replace('-', '_')}"] = float(np.mean((p[m] >= 0.5) == (y[m] > 0.5)))
        row[f"log_loss_{label.replace('-', '_')}"] = log_loss(y[m], p[m])
    lined = test["p_close"].notna().to_numpy()
    row["lined_games"] = int(lined.sum())
    row["lined_log_loss"] = log_loss(y[lined], p[lined])
    row["lined_accuracy"] = float(np.mean((p[lined] >= 0.5) == (y[lined] > 0.5)))
    d, se = paired(y, p, test["p_r2"].to_numpy())
    row["vs_round2"], row["vs_round2_se"] = d, se
    d, se = paired(y[lined], p[lined], test["p_r2"].to_numpy()[lined])
    row["vs_round2_lined"], row["vs_round2_lined_se"] = d, se
    d, se = paired(y[lined], p[lined], test["p_close"].to_numpy()[lined])
    row["vs_closing_line"], row["vs_closing_line_se"] = d, se
    return row


def star_out_table(test: pd.DataFrame, models: dict[str, np.ndarray], new: str) -> pd.DataFrame:
    """Hit rate and log loss by round 4's star-out group, on the games
    with a closing line, for every model in `models`; plus the paired
    difference of each model against round 2 best and the closing line."""
    lined = test["p_close"].notna().to_numpy()
    y_all = test["home_win"].to_numpy(float)
    rows = []
    for group in GROUPS + ["any star out", "all games"]:
        if group == "any star out":
            m = lined & (test["trait_star_out"] != "no star out").to_numpy()
        elif group == "all games":
            m = lined
        else:
            m = lined & (test["trait_star_out"] == group).to_numpy()
        y = y_all[m]
        for name, p_all in models.items():
            p = p_all[m]
            hit = float(np.mean((p >= 0.5) == (y > 0.5)))
            row = {"group": group, "model": name, "games": int(m.sum()), "hit_rate": hit,
                   "hit_rate_se": float(np.sqrt(hit * (1 - hit) / max(m.sum(), 1))), "log_loss": log_loss(y, p)}
            for other, tag in (("round2", "vs_round2"), ("closing", "vs_closing_line")):
                if name != other:
                    row[f"log_loss_{tag}"], row[f"log_loss_{tag}_se"] = paired(y, p, models[other][m])
                    row[f"hit_rate_{tag}"], row[f"hit_rate_{tag}_se"] = paired_hits(y, p, models[other][m])
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# round 4's swing check, for any margin model
# --------------------------------------------------------------------------
def round4_candidates(base: dict) -> pd.DataFrame:
    """Round 3's candidate rows with its tiers ("star" = the 24 best
    ratings of a season): the players round 4's star-out trait and swing
    study were about. Rebuilt with the earlier rounds' own code."""
    box = base["box"][base["box"]["season_type"] == 2].rename(columns={"team": "team_display_name"})
    box = box[["game_id", "season", "season_type", "athlete_id", "team_display_name", "minutes"]]
    c = PM.candidates(base["spine"], box)
    c = PM.add_inputs(c, box, base["spine"], base["sched"], base["elo"], base["bios"], base["ratings"])
    c["tier"] = PM.tiers(c)
    return c[["game_id", "season", "team", "side", "athlete_id", "played", "value", "tier"]]


def implied_swing(cand: pd.DataFrame, test: pd.DataFrame, margins: dict[str, np.ndarray]) -> pd.DataFrame:
    """Round 4's player study: per player, the model's expected team
    margin in the games he plays minus the games he sits, against the
    actual difference; then per tier, weighted by games sat."""
    c = cand[cand["game_id"].isin(set(test["game_id"])) & cand["played"].notna()]
    frame = test[["game_id", "margin"]].copy()
    for name, m in margins.items():
        frame[f"m_{name}"] = m
    c = c.merge(frame, on="game_id")
    sign = np.where(c["side"] == "home", 1.0, -1.0)
    c["team_margin"] = sign * c["margin"]
    for name in margins:
        c[f"t_{name}"] = sign * c[f"m_{name}"]
    rows = []
    for a, g in c.groupby("athlete_id"):
        play, sit = g[g["played"] == 1], g[g["played"] == 0]
        if len(play) < MIN_SAT or len(sit) < MIN_SAT:
            continue
        row = {"athlete_id": int(a), "tier": g["tier"].iloc[0], "games_sat": len(sit), "games_played": len(play),
               "actual": float(play["team_margin"].mean() - sit["team_margin"].mean()),
               "se": float(np.sqrt(play["team_margin"].var() / len(play) + sit["team_margin"].var() / len(sit)))}
        for name in margins:
            row[name] = float(play[f"t_{name}"].mean() - sit[f"t_{name}"].mean())
        rows.append(row)
    players = pd.DataFrame(rows)
    out = []
    for tier, label in (("star", "Stars (top 24 by rating)"), ("rotation", "Other starters and rotation (next 126)")):
        g = players[players["tier"] == tier]
        if g.empty:
            continue
        w = g["games_sat"]
        row = {"group": label, "players": int(len(g)), "games_sat": int(w.sum()),
               "actual": float(np.average(g["actual"], weights=w)),
               "actual_se": float(np.sqrt(np.sum((w * g["se"]) ** 2)) / w.sum())}
        for name in margins:
            row[name] = float(np.average(g[name], weights=w))
        out.append(row)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------
def load_frame(cache: Path, team_features: Path, games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, test): round 2's frame with the star features joined on.
    Test is exactly the games in ``round4_games.csv``, carrying the saved
    round 2 best and best-blend probabilities, the closing line and
    round 4's star-out trait."""
    frame = pd.read_parquet(T.frame_path(cache)).merge(pd.read_parquet(team_features), on="game_id", how="left")
    train = frame[frame["season"].isin(FO.TRAIN)].reset_index(drop=True)
    keep = games[["game_id", "trait_star_out", "p_single_ref_r2_best", "p_greedy_all", "p_closing_line"]].rename(
        columns={"p_single_ref_r2_best": "p_r2", "p_greedy_all": "p_blend", "p_closing_line": "p_close"})
    test = frame.merge(keep, on="game_id", how="inner").sort_values(["date", "game_id"]).reset_index(drop=True)
    return train, test


def run(cache: Path, out: Path, rule: str = "rating", jobs: int = 4) -> dict:
    from . import round5 as R5
    paths = R5.paths(cache, rule)
    paths["game"].mkdir(parents=True, exist_ok=True)
    games = R5.test_games(out)
    train, test = load_frame(cache, paths["team"], games)
    spec = arms(out)
    new_cols = sorted({c for a in spec.values() for c in a["cols"] + a.get("adjust", [])} - set(reference_columns(out)))
    assert len(test) == len(games), (len(test), len(games))
    for part in (train, test):
        missing = part[new_cols].isna().sum()
        assert not missing.any(), missing[missing > 0].to_dict()
    y = test["home_win"].to_numpy(float)

    rows, preds, margins, cv_p = [], {"game_id": test["game_id"].to_numpy()}, {}, {}
    for name, arm in spec.items():
        cvs = [cross_validate(train, arm, FO.TREES_FINAL, jobs, s) for s in SEEDS]
        seeds = []
        for s in SEEDS:
            model = make(arm, FO.TREES_FINAL, jobs, s).fit(train)
            p = model.predict_proba(test)
            seeds.append(log_loss(y, p))
            if s == FO.SEED:
                preds[f"p_{name}"], margins[name] = p, model.predict_margin(test)
                extra = {"line": dict(zip(arm["adjust"], model.line.coef_.tolist()))} if arm.get("adjust") else {}
        cv_p[name] = np.mean([c["p"] for c in cvs], axis=0)
        row = {"model": name, "label": arm["label"], "source": arm["source"], "features": len(arm["cols"]),
               "added": [c for c in arm["cols"] + arm.get("adjust", []) if c not in set(reference_columns(out))],
               "cv_log_loss": float(np.mean([c["log_loss"] for c in cvs])),
               "cv_log_loss_seed_sd": float(np.std([c["log_loss"] for c in cvs])),
               "cv_accuracy": float(np.mean([c["accuracy"] for c in cvs])), "cv_games": cvs[0]["n"],
               **test_row(test, preds[f"p_{name}"]),
               "test_log_loss_seed_mean": float(np.mean(seeds)), "test_log_loss_seed_sd": float(np.std(seeds)), **extra}
        rows.append(row)
        print(f"{name:12s} cv {row['cv_log_loss']:.4f}  test {row['test_log_loss']:.4f} "
              f"(seeds {row['test_log_loss_seed_mean']:.4f} +/- {row['test_log_loss_seed_sd']:.4f})  "
              f"lined {row['lined_log_loss']:.4f}  vs r2 {row['vs_round2']:+.4f} +/- {row['vs_round2_se']:.4f}", flush=True)

    # Paired difference on the training seasons' out-of-fold games, each arm against the refitted reference.
    idx = cross_validate(train, spec["r2_refit"], 10, jobs, FO.SEED)["idx"]
    y_cv = train["home_win"].to_numpy(float)[idx]
    for row in rows:
        row["cv_vs_refit"], row["cv_vs_refit_se"] = paired(y_cv, cv_p[row["model"]], cv_p["r2_refit"])

    candidates = [r for r in rows if r["model"] != "r2_refit"]
    brief = [r for r in candidates if r["source"] == "brief"]
    new = min(candidates, key=lambda r: r["cv_log_loss"])["model"]
    new_brief = min(brief, key=lambda r: r["cv_log_loss"])["model"]

    saved = {"round2": test["p_r2"].to_numpy(), "blend": test["p_blend"].to_numpy(),
             "closing": test["p_close"].to_numpy()}
    refs = []
    for name, label in (("round2", "Round 2 best forest (saved in round 4)"), ("blend", "Round 4 best blend (saved)")):
        refs.append({"model": name, "label": label, "source": "earlier round", **test_row(test, saved[name])})
    lined = test["p_close"].notna().to_numpy()
    refs.append({"model": "closing", "label": "Closing line", "source": "market", "lined_games": int(lined.sum()),
                 "lined_log_loss": log_loss(y[lined], saved["closing"][lined]),
                 "lined_accuracy": float(np.mean((saved["closing"][lined] >= 0.5) == (y[lined] > 0.5)))})

    models = {"round2": saved["round2"], "new": preds[f"p_{new}"], "closing": saved["closing"], "blend": saved["blend"]}
    for name in dict.fromkeys([new_brief, "both", "replace", "adjust_both"]):
        if name != new:
            models[name] = preds[f"p_{name}"]
    star_out = star_out_table(test, models, new)

    base = R5.load_base(cache)
    cand = round4_candidates(base)
    swing = implied_swing(cand, test, {"r2_refit": margins["r2_refit"], **{n: margins[n] for n in dict.fromkeys(
        [new, new_brief, "both", "replace", "adjust_both"])}})
    stars_out = cand[cand["game_id"].isin(set(test["game_id"])) & (cand["tier"] == "star") & (cand["played"] == 0)]
    by = stars_out.groupby(["game_id", "side"]).size().unstack("side").reindex(columns=["home", "away"]).fillna(0)
    by = test[["game_id"]].merge(by, left_on="game_id", right_index=True, how="left").fillna(0)
    trait = np.select([(by["home"] > 0) & (by["away"] > 0), by["home"] > 0, by["away"] > 0],
                      ["both sides", "home star out", "away star out"], "no star out")

    pd.DataFrame(preds).assign(**{f"margin_{k}": v for k, v in margins.items()}).to_parquet(
        paths["game"] / "predictions.parquet", index=False)
    star_out.to_csv(paths["game"] / "star_out.csv", index=False)
    result = {"rows": rows, "references": refs, "new_model": new, "new_model_brief": new_brief,
              "train_games": int(len(train)), "test_games": int(len(test)), "seeds": SEEDS, "trees": FO.TREES_FINAL,
              "new_columns": new_cols, "implied_swing": json.loads(swing.to_json(orient="records")),
              "trait_rebuilt_matches_round4": float(np.mean(trait == test["trait_star_out"].to_numpy())),
              "refit_vs_saved_max_abs": float(np.abs(preds["p_r2_refit"] - saved["round2"]).max())}
    (paths["game"] / "results.json").write_text(json.dumps(result, indent=1))
    print(f"new model: {new} (brief arms only: {new_brief}); trait match {result['trait_rebuilt_matches_round4']:.4f}")
    print(swing.round(2).to_string())
    print(star_out[star_out["model"].isin(["round2", "new", "closing"])].round(4).to_string())
    return result

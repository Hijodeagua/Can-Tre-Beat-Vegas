"""Round 3 game models: the frame, the training-window study (phase C),
the family grid on the long history (phase D), the report-based
reference row and the leak check. Driven by ``nba.model.round3``."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeRegressor

from . import forest as FO
from . import history as H
from . import odds
from . import player_value as PV
from . import playmodel as PM
from . import round3 as R
from . import tournament as T

WINDOWS = [3, 5, 8, 11, 15, 20, "all"]
HALF_LIVES = [2, 4, 8]
VALIDATION = [2024, 2025]            # scored to choose a window and arm; the test games are not
CV_SEASONS = 5                       # season-forward folds in phase D
TREES_WINDOWS = 200
TREES_GRID = 60
GRID_ROW_SHARE = 0.3                 # each grid tree is grown on this share of the training games
TREES_FULL = FO.TREES_FINAL
TREES_REFIT = 300                    # the phase D refits: every game, six fits per model on 27 seasons
TOP_REFIT = 20
LEAK_GAMES = 3


# --------------------------------------------------------------------------
# families and feature sets on the long history
# --------------------------------------------------------------------------
def families() -> dict[str, list[str]]:
    """The ten families of round 2, with availability replaced by the
    report-free columns."""
    fam = T.families()
    fam["availability"] = list(PM.AVL_F)
    return fam


ALL3 = [c for f in families().values() for c in f]


def champions(out: Path) -> dict:
    """Round 2's champion variant of every family; availability is the
    whole new report-free family."""
    champs = json.loads((out / "tournament_champions.json").read_text())
    champs["availability"] = {"variant": "report-free, all six parts", "features": list(PM.AVL_F)}
    return champs


def model_sets(out: Path) -> dict[str, list[str]]:
    champs, fam = champions(out), families()
    best = ["elo", "efficiency", "availability", "player_value", "matchup"]
    return {"Elo only": list(FO.ELO_F),
            "Round 2 best": [c for f in best for c in champs[f]["features"]],
            "Five strong families": [c for f in best for c in fam[f]],
            "All in": list(ALL3)}


def arm_columns(cols: list[str], arm: str) -> list[str]:
    return H.era_relative(cols) if arm.startswith("era") else list(cols)


def window_seasons(last: int, window) -> list[int]:
    first = R.FIRST_PREDICTED if window == "all" else max(R.FIRST_PREDICTED, last - int(window) + 1)
    return list(range(first, last + 1))


def decay_weights(seasons: np.ndarray, half_life: float | None) -> np.ndarray | None:
    """Sample weights that halve every `half_life` seasons back from the
    newest training season."""
    if not half_life:
        return None
    return 0.5 ** ((seasons.max() - seasons) / float(half_life))


# --------------------------------------------------------------------------
# the frame
# --------------------------------------------------------------------------
def phase_frame(cache: Path, out: Path) -> None:
    p = R.paths(cache)
    c = pd.read_parquet(p["cand"])
    base = pickle.load(p["base"].open("rb"))
    pred = {k: R.play_predictions(cache, k, len(c)) for k in R.PLAY_KINDS}
    y = c["played"].to_numpy(float)
    week = c["week"].to_numpy()
    weeks = np.unique(week[(c["season"] >= R.FIRST_PREDICTED).to_numpy()])
    c = pd.concat([c, PM.baselines(c, week, weeks)], axis=1)
    for k in R.PLAY_KINDS:
        c[f"p_{k}"] = pred[k]
    cols = {"logistic": "p_logistic", "boosting": "p_boosting", "base": "p_base", "rule": "p_rule"}
    ok = (~np.isnan(y)) & c[list(cols.values())].notna().all(axis=1).to_numpy()
    scores = {k: PM.score(y[ok], c.loc[ok, v].to_numpy()) for k, v in cols.items()}
    winner = min(R.PLAY_KINDS, key=lambda k: scores[k]["log_loss"])
    hard = c.loc[ok, "played_last"].to_numpy()
    by_season = []
    for season, g in c[ok].groupby("season"):
        row = {"season": int(season), "players": len(g), "play_rate": float(g["played"].mean())}
        for k, v in cols.items():
            row[f"log_loss_{k}"] = PM.log_loss(g["played"].to_numpy(), g[v].to_numpy())
        by_season.append(row)
    play = {"winner": winner, "rows_scored": int(ok.sum()), "weeks": int(len(weeks)),
            "first_predicted_season": R.FIRST_PREDICTED, "inputs": PM.PLAY_F,
            "scores": scores,
            "rule_as_hard_call": {"accuracy": float(np.mean(hard == y[ok]))},
            "calibration": PM.calibration(y[ok], c.loc[ok, cols[winner]].to_numpy()),
            "splits": PM.splits(c, cols), "by_season": by_season,
            "durability": json.loads(p["durability"].read_text())}
    PM.weekly_scores(c, cols).to_csv(out / "round3_play_weekly.csv", index=False)

    scored = c[c[cols[winner]].notna()].reset_index(drop=True)
    prob = scored[cols[winner]].to_numpy()
    avl = PM.team_rollup(scored, prob, (scored["tier"] == "star").to_numpy(float))
    roster = PM.roster_features(scored, base["stars"])
    spine = base["spine"]
    values = PV.team_values(scored[["game_id", "side", "athlete_id"]].assign(mpg=scored["mpg10"]),
                            prob, PV.as_of(base["ratings"], spine["date"]),
                            spine[["game_id", "date"]], FO.PREFIX)
    frame = H.assemble(base, avl.merge(roster, on="game_id", how="outer"), values)
    frame = frame[frame["played"] & (frame["season"] >= R.FIRST_PREDICTED)].reset_index(drop=True)
    close = odds.closing(odds.load_snapshots(), frame[frame["season"].isin(FO.TEST)])
    frame = frame.merge(close[["game_id", "close_prob"]], on="game_id", how="left")
    keep = (["game_id", "season", "date", "margin", "home_win", "elo_prob", "close_prob", "elo_diff"]
            + ALL3 + H.TEAM_REL_F + [H.rel_name(c) for c in H.RTG_PRODUCTS])
    frame = frame[keep].copy()
    frame["home_win"] = frame["home_win"].astype(float)
    frame.to_parquet(p["frame"], index=False)
    test = frame[frame["season"].isin(FO.TEST)]
    play["frame"] = {"games": int(len(frame)), "seasons": int(frame["season"].nunique()),
                     "test_games": int(len(test)),
                     "test_by_season": {str(s): int((test["season"] == s).sum()) for s in FO.TEST},
                     "elo_engine_test_log_loss": FO.metrics(test["home_win"].to_numpy(),
                                                            test["elo_prob"].to_numpy())["log_loss"],
                     "features_all_in": len(ALL3),
                     "coverage": {f: float(frame[cols_].notna().all(axis=1).mean())
                                  for f, cols_ in families().items()}}
    (out / "round3_play.json").write_text(json.dumps(play, indent=1))
    print(json.dumps({"winner": winner, "scores": scores, "frame": play["frame"]}, indent=1))


# --------------------------------------------------------------------------
# fitting and scoring one game model
# --------------------------------------------------------------------------
class WeightedTrees:
    """A random forest that takes sample weights the classic way: every
    tree draws its bootstrap sample uniformly, and the weights only enter
    the split search. (scikit-learn's forest now draws heavy rows more
    often instead, which leaves the newest games almost never out-of-bag
    and makes the out-of-bag calibration useless under time decay.) Same
    leaf size and feature share as the v1 forest."""

    def __init__(self, trees: int, seed: int = FO.SEED, share: float | None = None):
        self.trees, self.seed, self.share, self.models = trees, seed, share, []

    def fit(self, x, y: np.ndarray, weight: np.ndarray) -> "WeightedTrees":
        x = np.asarray(x, dtype=float)
        rng = np.random.default_rng(self.seed)
        n = len(y)
        total, seen = np.zeros(n), np.zeros(n)
        for _ in range(self.trees):
            counts = np.bincount(rng.integers(0, n, int(n * self.share) if self.share else n), minlength=n)
            used = counts > 0
            tree = DecisionTreeRegressor(min_samples_leaf=FO.MIN_LEAF, max_features=FO.MAX_FEATURES,
                                         random_state=int(rng.integers(2 ** 31 - 1)))
            tree.fit(x[used], y[used], sample_weight=(counts * weight)[used])
            total[~used] += tree.predict(x[~used])
            seen[~used] += 1
            self.models.append(tree)
        self.oob_prediction_ = total / np.maximum(seen, 1)
        return self

    def predict(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return np.mean([m.predict(x) for m in self.models], axis=0)


class WeightedMargin(FO.MarginModel):
    """The v1 forest with optional sample weights. With no weights it IS
    `forest.MarginModel`; with weights the forest is `WeightedTrees` and
    the spread and calibration are weighted the same way."""

    def fit(self, train: pd.DataFrame, weight: np.ndarray | None = None) -> "WeightedMargin":
        if weight is None:
            return super().fit(train)
        y = train["margin"].to_numpy(float)
        self.rf = WeightedTrees(self.rf.n_estimators, self.rf.random_state,
                                self.rf.max_samples).fit(train[self.cols], y, weight)
        oob = self.rf.oob_prediction_
        err = y - oob
        self.sd = float(np.sqrt(np.average(err ** 2, weights=weight) - np.average(err, weights=weight) ** 2))
        self.platt = LogisticRegression(C=1e6, max_iter=1000).fit(
            self._logit(oob).reshape(-1, 1), (y > 0).astype(int), sample_weight=weight)
        return self


_FRAMES: dict[str, pd.DataFrame] = {}


def load(path: str) -> pd.DataFrame:
    if path not in _FRAMES:
        _FRAMES[path] = pd.read_parquet(path)
    return _FRAMES[path]


def _fit(frame, cols, seasons, half_life, trees, seed, share=None):
    fit = frame[frame["season"].isin(seasons)]
    model = WeightedMargin(cols, trees, seed=seed)
    if share:                       # a lighter forest: each tree sees a share of the rows
        model.rf.set_params(max_samples=share)
    return model.fit(fit, decay_weights(fit["season"].to_numpy(), half_life)), len(fit)


def _score(model, held) -> dict:
    return FO.metrics(held["home_win"].to_numpy(), model.predict_proba(held),
                      held["margin"].to_numpy(float), model.predict_margin(held))


def fit_score(spec: dict) -> dict:
    """One model: fitted on `train` seasons and scored on the test games;
    optionally also fitted on each list in `validation` (train seasons,
    scored season) for a score that never touches the test games."""
    frame = load(spec["frame"])
    cols, trees, hl = spec["cols"], spec["trees"], spec.get("half_life")
    seed, share = spec.get("seed", FO.SEED), spec.get("row_share")
    row = {k: v for k, v in spec.items() if k not in ("frame", "cols", "train", "validation")}
    row.update(n_features=len(cols), features=" ".join(cols),
               train_first=min(spec["train"]), train_last=max(spec["train"]),
               train_seasons=len(spec["train"]))
    if spec.get("validation"):
        p, m, held_rows = [], [], []
        for fit_seasons, score_seasons in spec["validation"]:
            model, _ = _fit(frame, cols, fit_seasons, hl, trees, seed, share)
            held = frame[frame["season"].isin(score_seasons)]
            p.append(model.predict_proba(held)); m.append(model.predict_margin(held)); held_rows.append(held)
        held = pd.concat(held_rows)
        v = FO.metrics(held["home_win"].to_numpy(), np.concatenate(p),
                       held["margin"].to_numpy(float), np.concatenate(m))
        row.update(cv_log_loss=v["log_loss"], cv_accuracy=v["accuracy"], cv_margin_mae=v["margin_mae"],
                   cv_games=v["n"], cv_folds=len(spec["validation"]))
    model, n = _fit(frame, cols, spec["train"], hl, trees, seed, share)
    test = frame[frame["season"].isin(FO.TEST)].reset_index(drop=True)
    prob = model.predict_proba(test)
    row.update(train_games=n, **T.test_metrics(test, prob, model.predict_margin(test)))
    row["_p"] = np.asarray(prob, dtype=np.float32)
    return row


def spec(frame: Path, id_: str, phase: str, cols, trees: int, train, **extra) -> dict:
    return {"id": id_, "phase": phase, "frame": str(frame), "cols": list(cols), "trees": trees,
            "train": list(train), **extra}


# --------------------------------------------------------------------------
# phase C: how many seasons help
# --------------------------------------------------------------------------
def arms(model: str) -> list[tuple[str, float | None]]:
    """(arm, half-life) pairs. Elo only has no team stats, so its
    era-relative arms would be the same model twice."""
    out = [("raw", None)] + [("raw + decay", h) for h in HALF_LIVES]
    if model != "Elo only":
        out += [("era-relative", None)] + [("era-relative + decay", h) for h in HALF_LIVES]
    return out


def window_specs(frame: Path, out: Path) -> list[dict]:
    last, v_last = max(FO.TRAIN), max(VALIDATION)
    specs = []
    for name, cols in model_sets(out).items():
        for w in WINDOWS:
            train = window_seasons(last, w)
            # the same recipe one step earlier: fit to the season before
            # each validation season, with the same window length
            folds = [(window_seasons(v - 1, w if w == "all" else w), [v]) for v in VALIDATION]
            for arm, hl in arms(name):
                specs.append(spec(frame, f"c/{name}/{w}/{arm}/{hl}", "C windows", arm_columns(cols, arm),
                                  TREES_WINDOWS, train, model=name, window=str(w), arm=arm,
                                  half_life=hl, validation=folds))
    return sorted(specs, key=lambda s: len(s["cols"]) * len(s["train"]))


def choose(rows: list[dict]) -> dict:
    """The window and arm for phase D: lowest validation log loss averaged
    over the three models that have team stats. The test games play no part."""
    d = pd.DataFrame([r for r in rows if r["phase"] == "C windows" and r["model"] != "Elo only"])
    d["half_life"] = d["half_life"].fillna(0)
    mean = d.groupby(["window", "arm", "half_life"])["cv_log_loss"].mean().sort_values()
    w, arm, hl = mean.index[0]
    return {"window": w, "arm": arm, "half_life": (float(hl) or None),
            "mean_validation_log_loss": float(mean.iloc[0]),
            "runner_up": {"window": mean.index[1][0], "arm": mean.index[1][1],
                          "half_life": float(mean.index[1][2]) or None,
                          "mean_validation_log_loss": float(mean.iloc[1])}}


# --------------------------------------------------------------------------
# phase D: the family grid on the long history
# --------------------------------------------------------------------------
def cv_folds(train: list[int], window) -> list[tuple[list[int], list[int]]]:
    """Season-forward folds: each of the last CV_SEASONS training seasons
    is scored by a model fitted on the window of seasons before it."""
    return [(window_seasons(v - 1, window), [v]) for v in train[-CV_SEASONS:]
            if v - 1 >= R.FIRST_PREDICTED]


def grid_specs(frame: Path, out: Path, choice: dict, trees: int = TREES_GRID,
               phase: str = "D grid", prefix: str = "d", row_share: float | None = GRID_ROW_SHARE) -> list[dict]:
    champs = champions(out)
    window = choice["window"] if choice["window"] == "all" else int(choice["window"])
    train = window_seasons(max(FO.TRAIN), window)
    folds = cv_folds(train, window)
    specs = []
    for combo in T.combos(T.FAMILY_ORDER):
        if not combo:
            continue
        cols = arm_columns([c for f in combo for c in champs[f]["features"]], choice["arm"])
        specs.append(spec(frame, f"{prefix}/{'+'.join(combo)}", phase, cols, trees, train,
                          families="+".join(combo), n_families=len(combo), has_elo="elo" in combo,
                          window=str(choice["window"]), arm=choice["arm"],
                          half_life=choice["half_life"], validation=folds, row_share=row_share))
    return sorted(specs, key=lambda s: len(s["cols"]))


def refit_specs(frame: Path, out: Path, choice: dict, rows: list[dict], grid_phase: str = "D grid",
                phase: str = "D refit", prefix: str = "dfull") -> list[dict]:
    grid = sorted([r for r in rows if r["phase"] == grid_phase], key=lambda r: r["cv_log_loss"])
    keep = {r["families"] for r in grid[:TOP_REFIT]}
    keep |= {r["families"] for r in [g for g in grid if not g["has_elo"]][:5]} | {"elo"}
    full = [s for s in grid_specs(frame, out, choice, TREES_REFIT, phase, prefix, None) if s["families"] in keep]
    window = choice["window"] if choice["window"] == "all" else int(choice["window"])
    train = window_seasons(max(FO.TRAIN), window)
    extra = [spec(frame, f"{prefix}/all_in", phase, arm_columns(ALL3, choice["arm"]), TREES_REFIT, train,
                  families="all in (full families)", has_elo=True, n_families=10,
                  window=str(choice["window"]), arm=choice["arm"], half_life=choice["half_life"],
                  validation=cv_folds(train, window)),
             spec(frame, f"{prefix}/elo_raw", phase, list(FO.ELO_F), TREES_REFIT, train,
                  families="Elo only (raw home and away)", has_elo=True, n_families=1,
                  window=str(choice["window"]), arm=choice["arm"], half_life=choice["half_life"],
                  validation=cv_folds(train, window))]
    return full + extra


# --------------------------------------------------------------------------
# the report-based reference row
# --------------------------------------------------------------------------
def reference_specs(cache: Path, out: Path) -> list[dict]:
    """On round 2's own frame and split (train 2022-23 to 2024-25), the
    same models with report-based availability and with the report-free
    family in its place. Only the availability columns differ."""
    p = R.paths(cache)
    old = pd.read_parquet(T.frame_path(cache))
    new = pd.read_parquet(p["frame"], columns=["game_id"] + PM.AVL_F)
    merged = old.merge(new, on="game_id", how="left")
    path = p["dir"] / "reference_frame.parquet"
    merged.to_parquet(path, index=False)
    champs = json.loads((out / "tournament_champions.json").read_text())
    best = ["elo", "efficiency", "player_value", "matchup"]
    core = [c for f in best for c in champs[f]["features"]]
    rest = [c for c in FO.ALL_F if c not in FO.AVAIL_F]
    sets = {"Availability alone": [], "Elo + availability": list(FO.ELO_F),
            "Round 2 best": core, "All in": rest}
    specs = []
    for name, other in sets.items():
        for label, avail in (("report-based (4 columns)", list(FO.AVAIL_F)),
                             ("report-free (12 columns)", list(PM.AVL_F)),
                             ("no availability", [])):
            if not other and not avail:
                continue
            specs.append(spec(path, f"ref/{name}/{label}", "reference", other + avail, TREES_FULL,
                              FO.TRAIN, model=name, availability=label))
    return specs


# --------------------------------------------------------------------------
# leak check
# --------------------------------------------------------------------------
def phase_leak(cache: Path, out: Path) -> None:
    p = R.paths(cache)
    base = pickle.load(p["base"].open("rb"))
    cand = pd.read_parquet(p["cand"])
    tuned = json.loads(p["durability"].read_text())
    raw = H.load_raw(cache)
    box = pd.read_parquet(p["box"])
    spine = base["spine"]
    rng = np.random.default_rng(FO.SEED)
    test_games = spine[spine["played"] & spine["season"].isin(FO.TEST)]["game_id"].to_numpy()
    old_games = spine[spine["played"] & spine["season"].between(2003, 2015)]["game_id"].to_numpy()
    games = list(rng.choice(test_games, LEAK_GAMES - 1, replace=False)) + [int(rng.choice(old_games))]
    results = []
    for g in map(int, games):
        hidden = H.build_base(H.hide(raw, g))
        changed = []
        for key in ("elo", "sched", "windows"):
            a = base[key][base[key]["game_id"] == g].drop(columns="game_id").iloc[0]
            b = hidden[key][hidden[key]["game_id"] == g].drop(columns="game_id").iloc[0]
            same = np.isclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True, atol=1e-9)
            changed += list(a.index[~same])
        row = spine[spine["game_id"] == g].iloc[0]
        lg_a = base["league"][(base["league"]["season"] == row["season"]) & (base["league"]["date"] == row["date"])]
        lg_b = hidden["league"][(hidden["league"]["season"] == row["season"]) & (hidden["league"]["date"] == row["date"])]
        if len(lg_a) and len(lg_b):
            same = np.isclose(lg_a.iloc[0, 2:].to_numpy(float), lg_b.iloc[0, 2:].to_numpy(float), equal_nan=True)
            changed += [f"league_{c}" for c in lg_a.columns[2:][~same]]
        # play-model inputs: drop the game's box score and rebuild them
        c2, _ = R.build_candidates(base, box[box["game_id"].astype("int64") != g],
                                   {"k": tuned["k"], "b2b_mult": tuned["b2b_mult"]})
        a = cand[cand["game_id"] == g].set_index(["team", "athlete_id"])[PM.PLAY_F].sort_index()
        b = c2[c2["game_id"] == g].set_index(["team", "athlete_id"])[PM.PLAY_F].sort_index()
        same_rows = a.index.equals(b.index)
        diff = (~np.isclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True, atol=1e-9)).sum() if same_rows else -1
        results.append({"game_id": g, "season": int(row["season"]),
                        "game_features_checked": int(sum(len(base[k].columns) - 1 for k in ("elo", "sched", "windows"))),
                        "game_features_changed": changed,
                        "play_rows": int(len(a)), "play_rows_same_players": bool(same_rows),
                        "play_inputs_changed": int(diff),
                        "play_labels_blank_when_hidden": bool(c2.loc[c2["game_id"] == g, "played"].isna().all())})
        print(results[-1], flush=True)
    (out / "round3_leak.json").write_text(json.dumps(results, indent=1))


# --------------------------------------------------------------------------
# results file
# --------------------------------------------------------------------------
COLUMNS = {
    "id": "Unique model id; the prefix is the phase.",
    "phase": "C windows, D grid, D refit, D refit era (the refitted models again on era-relative stats) or reference.",
    "model": "Phase C and reference: which feature set.",
    "window": "Training seasons before the test seasons (a count, or 'all').",
    "arm": "raw, era-relative, raw + decay or era-relative + decay.",
    "half_life": "Seasons after which a training game counts half as much; blank = every game equal.",
    "availability": "Reference rows: report-based, report-free or none.",
    "families": "Phase D: the families in the model, joined by +.",
    "n_families": "Phase D: number of families.",
    "has_elo": "Phase D: whether Elo is in the model.",
    "n_features": "Number of input columns.",
    "trees": "Trees in the forest.",
    "row_share": "Phase D grid: share of the training games each tree is grown on (blank = all of them).",
    "train_first": "First training season (end year).",
    "train_last": "Last training season (end year).",
    "train_seasons": "Number of training seasons.",
    "train_games": "Number of training games.",
    "cv_log_loss": "SELECTION. Phase C: log loss on 2023-24 and 2024-25, each predicted by the same recipe fitted to the seasons before it. Phase D: pooled over five season-forward folds (2020-21 to 2024-25). Never the test games.",
    "cv_accuracy": "Accuracy on the same held-out training seasons.",
    "cv_margin_mae": "Margin error on the same held-out training seasons, points.",
    "cv_games": "Games behind the selection score.",
    "cv_folds": "Folds behind the selection score.",
    "test_log_loss": "REPORT ONLY. Log loss on the 1,511 test games.",
    "test_brier": "REPORT ONLY. Brier score on the test games.",
    "test_margin_mae": "REPORT ONLY. Mean absolute margin error on the test games, points.",
    "test_accuracy": "REPORT ONLY. Accuracy on the test games.",
    "acc_2025_26": "REPORT ONLY. Accuracy on 2025-26.",
    "acc_2026_27": "REPORT ONLY. Accuracy on 2026-27 to date.",
    "close_subset_log_loss": "REPORT ONLY. Log loss on the test games with a closing line.",
    "closing_line_log_loss": "The closing line's own log loss on those games. Never a feature.",
    "close_subset_games": "Test games with a closing line.",
    "features": "The input columns, space separated.",
}


def export(store: T.Store, out: Path) -> pd.DataFrame:
    table = pd.DataFrame(store.rows())
    if table.empty:
        return table
    table = table[[c for c in COLUMNS if c in table.columns]]
    table.to_csv(out / "round3_results.csv", index=False)
    weekly = ["week: the Monday that starts the week", "season: end year",
              "players: candidate player-games scored that week", "play_rate: share who played",
              "log_loss_*, brier_*, accuracy_*: for logistic, boosting, base (league base rate so far) "
              "and rule (played-last-game rates so far), each fitted only on earlier weeks"]
    lines = ["# Columns of round3_results.csv", "",
             "One row per game model fitted in round 3. SELECTION columns chose things; REPORT ONLY columns never did.",
             "", "| Column | Meaning |", "|---|---|"]
    lines += [f"| `{c}` | {COLUMNS[c]} |" for c in table.columns]
    lines += ["", "# Columns of round3_play_weekly.csv", "",
              "One row per week of the play model's walk-forward.", ""] + [f"- {w}" for w in weekly]
    (out / "round3_columns.md").write_text("\n".join(lines) + "\n")
    return table


def run(args) -> int:
    p = R.paths(args.cache)
    store = T.Store(p["dir"])
    choice_path = args.out / "round3_choice.json"
    if args.phase == "frame":
        phase_frame(args.cache, args.out)
    elif args.phase == "leak":
        phase_leak(args.cache, args.out)
    elif args.phase == "reference":
        T.run_specs(store, reference_specs(args.cache, args.out), args.jobs, fn=fit_score)
    elif args.phase == "windows":
        T.CHUNK = 16
        T.run_specs(store, window_specs(p["frame"], args.out), args.jobs, fn=fit_score)
        choice_path.write_text(json.dumps(choose(store.rows()), indent=1))
    elif args.phase == "grid":
        choice = json.loads(choice_path.read_text())
        T.run_specs(store, grid_specs(p["frame"], args.out, choice), args.jobs, fn=fit_score)
    elif args.phase == "refit":
        choice = json.loads(choice_path.read_text())
        T.CHUNK = 8
        T.run_specs(store, refit_specs(p["frame"], args.out, choice, store.rows()), args.jobs, fn=fit_score)
    elif args.phase == "refit_era":
        # My addition: raw and era-relative tied on validation, so the
        # models refitted from the grid are fitted again on era-relative stats.
        choice = json.loads(choice_path.read_text()) | {"arm": "era-relative", "half_life": None}
        T.CHUNK = 8
        T.run_specs(store, refit_specs(p["frame"], args.out, choice, store.rows(), "D grid",
                                       "D refit era", "efull"), args.jobs, fn=fit_score)
    elif args.phase != "export":
        raise SystemExit(f"unknown phase {args.phase}")
    table = export(store, args.out)
    print(f"{len(table)} rows in round3_results.csv")
    return 0

"""Round 4: blending separate models instead of pooling features.

Members are fitted three times each: twice walking forward inside the
training seasons (fit to 2022-23 ... predict 2023-24; fit through 2023-24
... predict 2024-25), which gives out-of-fold predictions for 2,460
training games, and once on every training season to predict the test
games. Blend weights, stack coefficients and the greedy selection are
learned from the out-of-fold predictions only; a blend that has to learn
anything is scored on validation by cross-fitting between the two
out-of-fold seasons. The test games never choose anything, and the
closing line is never a member.

    python -m nba.model.blend members --cache <dir>     # fit members, save predictions
    python -m nba.model.blend blends  --cache <dir>     # build and score every blend
"""

from __future__ import annotations

import argparse
import json
import re
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data
from . import forest as FO
from . import history as H
from . import round3 as R
from . import round3_models as M
from . import tournament as T

OOF_SEASONS = [2024, 2025]            # training seasons with out-of-fold predictions
TREES = FO.TREES_FINAL                # 500
TOP_N = [5, 10, 20, 50]
WEIGHT_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
STACK_C = 1.0
GREEDY_MAX = 40
BOOT = 2000
EPS = 1e-6


def paths(cache: Path) -> dict[str, Path]:
    d = cache / "round4"
    (d / "members").mkdir(parents=True, exist_ok=True)
    return {"dir": d, "members": d / "members", "r2": T.frame_path(cache),
            "r3": R.paths(cache)["frame"]}


# --------------------------------------------------------------------------
# blending maths
# --------------------------------------------------------------------------
def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def average(probs: np.ndarray, weights=None) -> np.ndarray:
    """Weighted mean of member probabilities. `probs` is members x games.
    One member comes back unchanged."""
    probs = np.atleast_2d(np.asarray(probs, float))
    if weights is None:
        weights = np.ones(len(probs))
    w = np.asarray(weights, float)
    return (w[:, None] * probs).sum(axis=0) / w.sum()


def best_weight(pa: np.ndarray, pb: np.ndarray, y: np.ndarray, grid=WEIGHT_GRID) -> float:
    """The weight on `pa` (the rest on `pb`) with the lowest log loss."""
    return float(min(grid, key=lambda w: log_loss(y, w * pa + (1 - w) * pb)))


class Stack:
    """A small logistic model on the members' log-odds: how much to trust each."""

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "Stack":
        self.model = LogisticRegression(C=STACK_C, max_iter=2000).fit(logit(probs).T, y.astype(int))
        self.weights = self.model.coef_[0].copy()
        self.intercept = float(self.model.intercept_[0])
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(logit(probs).T)[:, 1]


def greedy(probs: np.ndarray, y: np.ndarray, max_steps: int = GREEDY_MAX) -> np.ndarray:
    """Start from the best single member, then keep adding whichever
    member (repeats allowed) lowers the blend's log loss most, until none
    does. Returns how many times each member was picked."""
    counts = np.zeros(len(probs))
    total = np.zeros(probs.shape[1])
    best = np.inf
    for step in range(max_steps):
        scores = [log_loss(y, (total + p) / (step + 1)) for p in probs]
        pick = int(np.argmin(scores))
        if scores[pick] >= best - 1e-9:
            break
        best, total = scores[pick], total + probs[pick]
        counts[pick] += 1
    return counts


def crossfit(fit_predict, probs: np.ndarray, y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Validation predictions for a blend that has to learn something:
    for each fold, `fit_predict(train probs, train y, held probs)` is fitted
    on the OTHER folds' out-of-fold predictions only."""
    out = np.full(probs.shape[1], np.nan)
    for f in np.unique(fold):
        held = fold == f
        out[held] = fit_predict(probs[:, ~held], y[~held], probs[:, held])
    return out


def bootstrap(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, seed: int = 1) -> tuple[float, float]:
    """Paired bootstrap of log loss(a) - log loss(b): (difference, standard error)."""
    def ll(p):
        p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    d = ll(pa) - ll(pb)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(BOOT, len(d)))].mean(axis=1)
    return float(d.mean()), float(means.std())


# --------------------------------------------------------------------------
# members
# --------------------------------------------------------------------------
def r3_columns(families: str, out: Path, arm: str = "raw") -> list[str]:
    champs = M.champions(out)
    return M.arm_columns([c for f in families.split("+") for c in champs[f]["features"]], arm)


def member_specs(out: Path) -> list[dict]:
    """Every model a blend can draw on."""
    champs2 = json.loads((out / "tournament_champions.json").read_text())
    t2 = pd.read_csv(out / "tournament_results.csv", usecols=["phase", "families", "cv_log_loss"])
    t3 = pd.read_csv(out / "round3_results.csv", usecols=["phase", "families", "cv_log_loss"])
    playoff = json.loads((out / "tournament_summary.json").read_text())["playoff"]
    specs = []

    def add(id_, group, frame, cols, learner="forest", **extra):
        specs.append({"id": id_, "group": group, "frame": frame, "cols": list(cols),
                      "learner": learner, **extra})

    def r2_cols(fams: str) -> list[str]:
        return [c for f in fams.split("+") for c in champs2[f]["features"]]

    g2 = t2[(t2["phase"] == "2 grid") & t2["families"].notna()].sort_values("cv_log_loss")
    for rank, fams in enumerate(g2["families"].head(max(TOP_N)), 1):
        add(f"r2/{fams}", "round 2 grid", "r2", r2_cols(fams), rank=rank, families=fams)
    g3 = t3[t3["phase"] == "D grid"].sort_values("cv_log_loss")
    for rank, fams in enumerate(g3["families"].head(max(TOP_N)), 1):
        add(f"r3/{fams}", "round 3 grid", "r3", r3_columns(fams, out), rank=rank, families=fams)

    best2 = "elo+efficiency+availability+player_value+matchup"
    best3 = "elo+efficiency+rebounding+schedule+roster+availability"
    best3e = "elo+efficiency+rebounding+schedule+availability+player_value"
    add("ref/r2_best", "reference", "r2", r2_cols(best2), label="Round 2 best", families=best2)
    add("ref/r2_all_in", "reference", "r2", FO.ALL_F, label="Round 2 all-in")
    add("ref/r2_elo", "reference", "r2", FO.ELO_F, label="Elo only")
    add("ref/r3_best", "reference", "r3", r3_columns(best3, out), label="Round 3 best", families=best3)
    add("ref/r3_best_era", "reference", "r3", r3_columns(best3e, out, "era-relative"),
        label="Round 3 best, era-relative", families=best3e)
    add("ref/r3_all_in", "reference", "r3", M.ALL3, label="Round 3 all-in")
    add("ref/r3_all_in_era", "reference", "r3", M.arm_columns(M.ALL3, "era-relative"),
        label="Round 3 all-in, era-relative")

    for fam in T.FAMILY_ORDER:
        variants = T.variants(fam)
        for rank, row in enumerate(playoff[fam][:5], 1):
            add(f"spec/{fam}/{rank}", "specialist", "r2", variants[row["variant"]], family=fam,
                variant=row["variant"], rank=rank)

    for name, frame, cols in (("r2_best", "r2", r2_cols(best2)), ("r3_best", "r3", r3_columns(best3, out))):
        add(f"learn/{name}/boost", "learner", frame, cols, "boost", label=f"{name} boosted")
        add(f"learn/{name}/logit", "learner", frame, cols, "logit", label=f"{name} logistic")
    return specs


def make_learner(kind: str):
    if kind == "boost":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=8,
                                              min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    if kind == "logit":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(C=0.1, max_iter=2000))
    raise ValueError(kind)


def train_seasons(frame: str, last: int) -> list[int]:
    """Round 2 members train on the injury-report seasons; round 3
    members on everything from 1998-99."""
    first = min(FO.TRAIN) if frame == "r2" else R.FIRST_PREDICTED
    return list(range(first, last + 1))


def folds(frame: str) -> list[tuple[list[int], list[int]]]:
    """(fit seasons, predicted seasons): the two walk-forward folds, then
    the final fit for the test games. No fold predicts a season it saw."""
    return ([(train_seasons(frame, s - 1), [s]) for s in OOF_SEASONS]
            + [(train_seasons(frame, max(FO.TRAIN)), list(FO.TEST))])


def _safe(id_: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.+-]", "__", id_)


def fit_member(spec: dict, frame_path: str, target: str, trees: int = TREES) -> str:
    frame = M.load(frame_path)
    cols, kind = spec["cols"], spec["learner"]
    out = {}
    for fit_seasons, held_seasons in folds(spec["frame"]):
        fit = frame[frame["season"].isin(fit_seasons)]
        held = frame[frame["season"].isin(held_seasons)].sort_values("game_id")
        assert not set(fit["game_id"]) & set(held["game_id"])
        if kind == "forest":
            model = FO.MarginModel(cols, trees).fit(fit)
            p, m = model.predict_proba(held), model.predict_margin(held)
        else:
            model = make_learner(kind).fit(fit[cols].to_numpy(float), fit["home_win"].to_numpy())
            p, m = model.predict_proba(held[cols].to_numpy(float))[:, 1], np.full(len(held), np.nan)
        key = "test" if held_seasons == list(FO.TEST) else str(held_seasons[0])
        out[f"p_{key}"], out[f"m_{key}"], out[f"g_{key}"] = p, m, held["game_id"].to_numpy()
    np.savez_compressed(target, **out)
    return spec["id"]


def run_members(cache: Path, out: Path, jobs: int, only: str | None = None) -> None:
    p = paths(cache)
    specs = member_specs(out)
    if only:
        specs = [s for s in specs if s["group"] == only or s["id"].startswith(only)]
    todo = [s for s in specs if not (p["members"] / f"{_safe(s['id'])}.npz").exists()]
    todo.sort(key=lambda s: len(s["cols"]) * (27 if s["frame"] == "r3" else 3))
    print(f"{len(specs)} members, {len(todo)} to fit", flush=True)
    t0 = time.time()
    for i in range(0, len(todo), 8):
        Parallel(n_jobs=jobs)(delayed(fit_member)(s, str(p[s["frame"]]),
                                                  str(p["members"] / f"{_safe(s['id'])}.npz"))
                              for s in todo[i:i + 8])
        print(f"  {min(i + 8, len(todo))}/{len(todo)}  {(time.time() - t0) / 60:.1f} min", flush=True)


class Pool:
    """Saved member predictions, aligned to one game order."""

    def __init__(self, cache: Path, out: Path):
        p = paths(cache)
        frame = pd.read_parquet(p["r3"], columns=["game_id", "season", "date", "home_win", "margin",
                                                  "elo_prob", "close_prob"])
        self.oof = frame[frame["season"].isin(OOF_SEASONS)].sort_values(["season", "game_id"]).reset_index(drop=True)
        self.test = frame[frame["season"].isin(FO.TEST)].sort_values("game_id").reset_index(drop=True)
        self.specs = {s["id"]: s for s in member_specs(out)}
        self.oof_p, self.test_p, self.oof_m, self.test_m = {}, {}, {}, {}
        for id_ in self.specs:
            f = p["members"] / f"{_safe(id_)}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            games = np.concatenate([z[f"g_{s}"] for s in OOF_SEASONS])
            assert np.array_equal(games, self.oof["game_id"].to_numpy()), id_
            assert np.array_equal(z["g_test"], self.test["game_id"].to_numpy()), id_
            self.oof_p[id_] = np.concatenate([z[f"p_{s}"] for s in OOF_SEASONS])
            self.oof_m[id_] = np.concatenate([z[f"m_{s}"] for s in OOF_SEASONS])
            self.test_p[id_], self.test_m[id_] = z["p_test"], z["m_test"]
        self.y_oof = self.oof["home_win"].to_numpy(float)
        self.y_test = self.test["home_win"].to_numpy(float)
        self.fold = self.oof["season"].to_numpy()

    def ids(self, group: str) -> list[str]:
        return [i for i, s in self.specs.items() if s["group"] == group and i in self.oof_p]

    def stack_of(self, ids: list[str], which: str) -> np.ndarray:
        src = self.oof_p if which == "oof" else self.test_p
        return np.vstack([src[i] for i in ids])


# --------------------------------------------------------------------------
# blends
# --------------------------------------------------------------------------
def test_stats(pool: Pool, p: np.ndarray) -> dict:
    y, t = pool.y_test, pool.test
    priced = t["close_prob"].notna().to_numpy()
    out = {"test_log_loss": log_loss(y, p), "test_brier": float(np.mean((p - y) ** 2)),
           "test_accuracy": float(np.mean((p >= 0.5) == (y > 0.5))),
           "close_subset_log_loss": log_loss(y[priced], p[priced]),
           "closing_line_log_loss": log_loss(y[priced], t["close_prob"].to_numpy()[priced])}
    for s, label in T.SEASON_LABEL.items():
        mask = (t["season"] == s).to_numpy()
        out[f"acc_{label}"] = float(np.mean((p[mask] >= 0.5) == (y[mask] > 0.5)))
    return out


class Book:
    """Collects blends: their validation and test predictions and a row each."""

    def __init__(self, pool: Pool):
        self.pool, self.rows, self.val, self.test = pool, [], {}, {}

    def add(self, id_: str, kind: str, label: str, members: list[str], weights, val_p: np.ndarray,
            test_p: np.ndarray, learned: str = "nothing", **extra) -> None:
        pool = self.pool
        self.val[id_], self.test[id_] = val_p, test_p
        self.rows.append({"id": id_, "kind": kind, "label": label, "n_members": len(members),
                          "members": "; ".join(members),
                          "weights": "; ".join(f"{w:.4f}" for w in np.atleast_1d(weights)),
                          "learned": learned, "val_log_loss": log_loss(pool.y_oof, val_p),
                          "val_accuracy": float(np.mean((val_p >= 0.5) == (pool.y_oof > 0.5))),
                          **test_stats(pool, test_p), **extra})

    def single(self, id_: str, label: str) -> None:
        self.add(f"single/{id_}", "single model", label, [id_], [1.0], self.pool.oof_p[id_],
                 self.pool.test_p[id_])

    def mean(self, id_: str, kind: str, label: str, members: list[str], **extra) -> None:
        pool = self.pool
        self.add(id_, kind, label, members, np.full(len(members), 1 / len(members)),
                 average(pool.stack_of(members, "oof")), average(pool.stack_of(members, "test")), **extra)

    def learned(self, id_: str, kind: str, label: str, members: list[str], fit, what: str, **extra) -> dict:
        """`fit(probs, y)` returns (weights for the record, predict function)."""
        pool = self.pool
        oof, test = pool.stack_of(members, "oof"), pool.stack_of(members, "test")

        def fit_predict(train_p, train_y, held_p):
            return fit(train_p, train_y)[1](held_p)

        val = crossfit(fit_predict, oof, pool.y_oof, pool.fold)
        weights, predict = fit(oof, pool.y_oof)
        test_p = predict(test)
        weights = np.atleast_1d(weights)
        if what == "members and weights":            # a selection: record only what was picked
            keep = weights > 0
            members, weights = [m for m, k in zip(members, keep) if k], weights[keep]
        self.add(id_, kind, label, members, weights, val, test_p, learned=what, **extra)
        return {"members": members, "weights": [float(w) for w in weights]}


def fit_two(probs, y):
    w = best_weight(probs[0], probs[1], y)
    return [w, 1 - w], lambda held: w * held[0] + (1 - w) * held[1]


def fit_stack(probs, y):
    """The recorded weight is the coefficient times the spread of that
    member's log-odds: how far the member actually moves the blend. A raw
    coefficient is not comparable between a member that barely leaves
    50% and one that ranges widely."""
    s = Stack().fit(probs, y)
    return s.weights * logit(probs).std(axis=1), s.predict


def fit_greedy(probs, y):
    counts = greedy(probs, y)
    return counts / counts.sum(), lambda held: average(held, counts)


def build(pool: Pool) -> tuple[Book, dict]:
    book, notes = Book(pool), {}
    spec = pool.specs
    for id_ in pool.ids("reference"):
        book.single(id_, spec[id_]["label"])

    for rnd, group in (("r2", "round 2 grid"), ("r3", "round 3 grid")):
        ranked = sorted(pool.ids(group), key=lambda i: spec[i]["rank"])
        for n in TOP_N:
            book.mean(f"avg/{rnd}/top{n}", "simple average", f"Round {rnd[1]} top {n}", ranked[:n], top_n=n, source=rnd)
    r2 = sorted(pool.ids("round 2 grid"), key=lambda i: spec[i]["rank"])
    r3 = sorted(pool.ids("round 3 grid"), key=lambda i: spec[i]["rank"])
    for n in TOP_N:
        book.mean(f"avg/both/top{n}", "simple average", f"Both rounds top {n} each", r2[:n] + r3[:n],
                  top_n=n, source="both")

    for name, a, b in (("best", "ref/r2_best", "ref/r3_best_era"), ("all_in", "ref/r2_all_in", "ref/r3_all_in_era")):
        title = "best models" if name == "best" else "all-in models"
        book.mean(f"pair/{name}/equal", "round 2 + round 3", f"Round 2 + round 3 {title}, equal", [a, b])
        notes[f"pair/{name}"] = book.learned(f"pair/{name}/weighted", "round 2 + round 3",
                                             f"Round 2 + round 3 {title}, weighted", [a, b], fit_two, "one weight")

    # family specialists: the five variants of a family, averaged
    specialists = {}
    for fam in T.FAMILY_ORDER:
        members = sorted([i for i in pool.ids("specialist") if spec[i]["family"] == fam],
                         key=lambda i: spec[i]["rank"])
        id_ = f"specialist/{fam}"
        book.mean(id_, "family specialist", f"{T.FAMILY_LABEL[fam]} specialist", members, family=fam)
        specialists[fam] = id_
        pool.oof_p[id_], pool.test_p[id_] = book.val[id_], book.test[id_]
    notes["specialists"] = specialists
    every = [specialists[f] for f in T.FAMILY_ORDER]
    no_elo = [specialists[f] for f in T.FAMILY_ORDER if f != "elo"]
    notes["stack"] = book.learned("stack/all", "stack", "Stack of ten specialists", every, fit_stack, "stack weights")
    notes["stack_no_elo"] = book.learned("stack/no_elo", "stack", "Stack without Elo", no_elo, fit_stack, "stack weights")
    book.mean("specialists/all", "specialist average", "Ten specialists, equal", every)
    book.mean("specialists/no_elo", "specialist average", "Nine specialists, no Elo", no_elo)
    for a, b in combinations(T.FAMILY_ORDER, 2):
        book.mean(f"pairs/{a}+{b}", "specialist pair", f"{T.FAMILY_LABEL[a]} + {T.FAMILY_LABEL[b]}",
                  [specialists[a], specialists[b]], family=a, family_b=b)

    for name, title in (("r2_best", "Round 2 best"), ("r3_best", "Round 3 best")):
        trio = [f"ref/{name}", f"learn/{name}/boost", f"learn/{name}/logit"]
        book.single(trio[1], f"{title}, boosted")
        book.single(trio[2], f"{title}, logistic")
        book.mean(f"learners/{name}", "mixed learners", f"{title}: forest + boosted + logistic", trio)
        notes[f"learners/{name}"] = book.learned(f"learners/{name}/stack", "mixed learners",
                                                 f"{title}: three learners, stacked", trio, fit_stack, "stack weights")

    # my additions
    singles = [i for i in pool.oof_p if not i.startswith("specialist/")]
    notes["greedy"] = book.learned("greedy/all", "greedy (my addition)", "Greedy blend", singles, fit_greedy,
                                   "members and weights")
    notes["greedy"]["picked"] = dict(zip(notes["greedy"]["members"], notes["greedy"]["weights"]))
    notes["greedy"]["candidates"] = len(singles)
    refs = ["ref/r2_best", "ref/r2_all_in", "ref/r3_best_era", "ref/r3_all_in_era"]
    book.mean("refs/four", "reference average (my addition)", "Four reference models, equal", refs)
    notes["stack_refs"] = book.learned("refs/stack", "reference average (my addition)", "Four reference models, stacked",
                                       refs, fit_stack, "stack weights")
    return book, notes


COLUMNS = {
    "id": "Unique blend id.",
    "kind": "single model, simple average, round 2 + round 3, family specialist, stack, specialist average, specialist pair, mixed learners, or one of my additions.",
    "label": "Short name used in the charts.",
    "n_members": "Models in the blend.",
    "members": "Member ids, separated by '; '. r2/ and r3/ are grid models, ref/ reference models, spec/<family>/<rank> a family variant, specialist/<family> the average of that family's five variants, learn/ the boosted and logistic versions.",
    "weights": "Weight on each member, same order. Stack rows give each member's influence: its logistic coefficient times the spread (standard deviation) of its log-odds.",
    "learned": "What the blend had to learn from the out-of-fold predictions: nothing, one weight, stack weights, or members and weights.",
    "val_log_loss": "SELECTION. Log loss on the 2,460 training games of 2023-24 and 2024-25, from out-of-fold member predictions. Blends that learn something are cross-fitted between the two seasons, so no game scores a blend it helped fit.",
    "val_accuracy": "Accuracy on the same games.",
    "test_log_loss": "REPORT ONLY. Log loss on the 1,511 test games.",
    "test_brier": "REPORT ONLY. Brier score on the test games.",
    "test_accuracy": "REPORT ONLY. Accuracy on the test games.",
    "acc_2025_26": "REPORT ONLY. Accuracy on 2025-26.",
    "acc_2026_27": "REPORT ONLY. Accuracy on 2026-27 to date.",
    "close_subset_log_loss": "REPORT ONLY. Log loss on the test games with a closing line.",
    "closing_line_log_loss": "The closing line's own log loss on those games. Never a member of any blend.",
    "vs_best_single": "Test log loss minus the best single model's (best by validation), paired bootstrap. Negative = the blend is better.",
    "vs_best_single_se": "Standard error of that difference.",
    "vs_closing_line": "Log loss minus the closing line's on the games with a line. Negative = better than the line.",
    "vs_closing_line_se": "Standard error of that difference.",
    "top_n": "Simple averages: models taken from each grid.",
    "source": "Simple averages: r2, r3 or both.",
    "family": "Specialist rows: the family (first family of a pair).",
    "family_b": "Specialist pairs: the second family.",
}


def run_blends(cache: Path, out: Path) -> pd.DataFrame:
    pool = Pool(cache, out)
    book, notes = build(pool)
    table = pd.DataFrame(book.rows)
    singles = table[table["kind"] == "single model"].sort_values("val_log_loss")
    best_single = singles.iloc[0]["id"]
    blends = table[~table["kind"].isin(["single model", "family specialist", "specialist pair"])]
    best_blend = blends.sort_values("val_log_loss").iloc[0]["id"]
    priced = pool.test["close_prob"].notna().to_numpy()
    close = pool.test["close_prob"].to_numpy(float)
    rows = []
    for r in book.rows:
        p = book.test[r["id"]]
        d, se = bootstrap(pool.y_test, p, book.test[best_single])
        dc, sec = bootstrap(pool.y_test[priced], p[priced], close[priced])
        rows.append(r | {"vs_best_single": d, "vs_best_single_se": se, "vs_closing_line": dc, "vs_closing_line_se": sec})
    table = pd.DataFrame(rows)
    table = table[[c for c in COLUMNS if c in table.columns]]
    table.to_csv(out / "round4_blends.csv", index=False)
    lines = ["# Columns of round4_blends.csv", "", "One row per blend (and per single reference model).",
             "SELECTION columns chose the best blend; REPORT ONLY columns never chose anything.", "",
             "| Column | Meaning |", "|---|---|"] + [f"| `{c}` | {COLUMNS[c]} |" for c in table.columns]
    (out / "round4_columns.md").write_text("\n".join(lines) + "\n")
    p4 = paths(cache)
    np.savez_compressed(p4["dir"] / "blend_predictions.npz",
                        ids=np.array(list(book.test)), test=np.vstack(list(book.test.values())),
                        val=np.vstack(list(book.val.values())))
    members = [{"id": i, **{k: v for k, v in s.items() if k != "cols"}, "n_features": len(s["cols"]),
                "val_log_loss": log_loss(pool.y_oof, pool.oof_p[i]), "test_log_loss": log_loss(pool.y_test, pool.test_p[i]),
                "test_accuracy": float(np.mean((pool.test_p[i] >= 0.5) == (pool.y_test > 0.5)))}
               for i, s in pool.specs.items() if i in pool.oof_p]
    (out / "round4_notes.json").write_text(json.dumps(
        {"best_single": best_single, "best_blend": best_blend, "notes": notes, "members": members,
         "oof_games": int(len(pool.oof)), "test_games": int(len(pool.test)), "trees": TREES,
         "oof_seasons": OOF_SEASONS}, indent=1, default=str))
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase")
    parser.add_argument("--cache", type=Path, default=data.CACHE)
    parser.add_argument("--out", type=Path, default=data.ARTIFACTS)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--only", default=None)
    args = parser.parse_args()
    if args.phase == "members":
        run_members(args.cache, args.out, args.jobs, args.only)
    elif args.phase == "blends":
        t = run_blends(args.cache, args.out)
        print(t.sort_values("val_log_loss")[["label", "n_members", "val_log_loss", "test_log_loss"]].head(25).to_string())
    else:
        parser.error(args.phase)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
What a forest leans on, and what happens when inputs go in or out.

Any model whose second stage is `learners.make("random_forest")` on a game
table can use this. The caller supplies the table (`season`, `y`, `playoff`
and the features), the features in named groups, and optionally the feature
rows of upcoming games. Everything is scored walk-forward: a season's games
are predicted by a forest fit on the seasons before it.

- `combinations`: every on/off mix of the groups, retrained
- `one_feature`: each feature taken out of the full set, and added to a base set
- `importance`: SHAP and permutation scores of the full set

A shuffled or removed feature can look worthless because a similar one covers
for it. Read single-feature numbers next to the group ones.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import evaluate, learners

SEED = 0


def _fit(train: pd.DataFrame, features: list[str], trees: int, seed: int = SEED):
    return learners.make("random_forest", n_estimators=trees, n_jobs=1, random_state=seed).fit(train[features], train["y"])


def _p(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def _losses(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _shuffled(X: pd.DataFrame, cols: list[str], rng) -> pd.DataFrame:
    """The columns move together, so a group keeps its own inner pattern."""
    X = X.copy()
    X[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
    return X


def _walk(table: pd.DataFrame, features: list[str], first: int, start: int, trees: int, seed: int = SEED,
          groups: dict[str, list[str]] | None = None, repeats: int = 3,
          upcoming: pd.DataFrame | None = None) -> dict:
    """Out-of-sample probabilities from `first` on; with `groups`, also the
    per-game loss added by shuffling each; with `upcoming`, those games'
    probabilities from a fit on everything."""
    test = table[table["season"] >= first]
    p = np.full(len(test), np.nan)
    hurt = {g: np.zeros(len(test)) for g in groups or {}}
    for season in sorted(test["season"].unique()):
        m = _fit(table[table["season"].between(start, season - 1)], features, trees, seed)
        here = (test["season"] == season).to_numpy()
        X, y = test.loc[here, features], test.loc[here, "y"].to_numpy()
        p[here] = _p(m, X)
        rng = np.random.default_rng(int(season))
        for g, cols in (groups or {}).items():
            hurt[g][here] = np.mean([_losses(y, _p(m, _shuffled(X, cols, rng))) for _ in range(repeats)], axis=0) - _losses(y, p[here])
    out = {"p": p, "hurt": hurt}
    if upcoming is not None and len(upcoming):
        out["upcoming"] = _p(_fit(table[table["season"] >= start], features, trees, seed), upcoming[features])
    return out


def windows(table: pd.DataFrame, first: int, recent: int) -> dict[str, np.ndarray]:
    t = table[table["season"] >= first]
    return {"all": np.ones(len(t), bool), "early": (t["season"] < recent).to_numpy(),
            "recent": (t["season"] >= recent).to_numpy(), "playoffs": t["playoff"].astype(bool).to_numpy()}


def score(y: np.ndarray, p: np.ndarray, ref: np.ndarray, masks: dict[str, np.ndarray]) -> dict:
    """Log loss, accuracy and gain over `ref` in standard errors."""
    out = {}
    for w, m in masks.items():
        a, b = evaluate.score_binary(y[m], ref[m]), evaluate.score_binary(y[m], p[m])
        se = 0.0 if np.allclose(ref[m], p[m]) else float(evaluate.paired_se(a, b))
        out[w] = {"loss": round(b.log_loss, 5), "acc": round(float(((p[m] > 0.5) == y[m]).mean()), 4), "se": round(se, 2)}
    return out


def _key(on: list[bool]) -> str:
    return "".join("1" if x else "0" for x in on)


def combinations(table, groups, live_groups, first, start, recent, trees=300, upcoming=None, jobs=4) -> dict:
    """{"1011...": scores}, one digit per group in order. `live_groups` names
    the mix every other one is compared with."""
    names = list(groups)
    mixes = [on for on in product([True, False], repeat=len(names)) if any(on)]

    def run(on):
        used = {n: groups[n] for n, x in zip(names, on) if x}
        return _key(on), _walk(table, [f for g in used.values() for f in g], first, start, trees, groups=used, upcoming=upcoming)

    got = dict(Parallel(n_jobs=jobs, verbose=1)(delayed(run)(on) for on in mixes))
    y, masks = table.loc[table["season"] >= first, "y"].to_numpy(), windows(table, first, recent)
    ref = got[_key([n in live_groups for n in names])]["p"]
    return {k: {"scores": score(y, r["p"], ref, masks),
                "lean": {g: [round(float(h[masks[w]].mean()), 5) for w in masks] for g, h in r["hurt"].items()},
                **({"upcoming": np.round(r["upcoming"], 3).tolist()} if "upcoming" in r else {})}
            for k, r in got.items()}


def one_feature(table, features, base, first, start, recent, trees=600, jobs=4) -> dict:
    """Change in log loss from each feature. Positive means it helps. The
    full and base sets are the average of six forests that differ only in
    random seed, or one lucky seed would make every feature look useful.
    `noise` is one standard deviation of what the seed alone does."""
    seeds = range(6)
    work = ([(f"{n}{s}", fs, s) for n, fs in (("full", features), ("base", base)) for s in seeds]
            + [(f"drop:{f}", [x for x in features if x != f], SEED) for f in features]
            + [(f"add:{f}", base + [f], SEED) for f in features if f not in base])
    got = dict(Parallel(n_jobs=jobs, verbose=1)(
        delayed(lambda n, fs, s: (n, _walk(table, fs, first, start, trees, s)["p"]))(*w) for w in work))
    y, masks = table.loc[table["season"] >= first, "y"].to_numpy(), windows(table, first, recent)
    loss = {n: {w: float(_losses(y[m], p[m]).mean()) for w, m in masks.items()} for n, p in got.items()}
    return seed_adjusted(loss, features, base, seeds)


def seed_adjusted(loss: dict, features: list[str], base: list[str], seeds) -> dict:
    ws = list(loss["full0"])
    runs = {n: {w: [loss[f"{n}{s}"][w] for s in seeds] for w in ws} for n in ("full", "base")}
    mean = {n: {w: float(np.mean(v)) for w, v in r.items()} for n, r in runs.items()}
    noise = {n: {w: round(float(np.std(v, ddof=1) * (1 + 1 / len(v)) ** 0.5), 5) for w, v in r.items()} for n, r in runs.items()}
    return {"noise": {"drop": noise["full"], "add": noise["base"]},
            "drop": {f: {w: round(loss[f"drop:{f}"][w] - mean["full"][w], 5) for w in ws} for f in features},
            "add": {f: {w: round(mean["base"][w] - loss[f"add:{f}"][w], 5) for w in ws} for f in features if f not in base}}


def importance(table, features, first, start, recent, trees=500, repeats=10, sample=400, jobs=4) -> dict:
    """SHAP is in win-probability points. `perm_sd` is the spread across shuffles."""
    import shap

    test = table[table["season"] >= first]

    def run(season):
        m = _fit(table[table["season"].between(start, season - 1)], features, trees)
        t = test[test["season"] == season]
        X, y = t[features], t["y"].to_numpy()
        v = shap.TreeExplainer(m[-1]).shap_values(m[0].transform(X))
        v = v[..., 1] if np.ndim(v) == 3 else v[1]
        rng, base = np.random.default_rng(int(season)), _losses(y, _p(m, X))
        h = np.stack([[_losses(y, _p(m, _shuffled(X, [f], rng))) - base for _ in range(repeats)] for f in features])
        return v, h                                       # games x features, features x repeats x games

    parts = Parallel(n_jobs=jobs, verbose=1)(delayed(run)(s) for s in sorted(test["season"].unique()))
    sv, hurt = np.vstack([a for a, _ in parts]), np.concatenate([b for _, b in parts], axis=2)
    test = pd.concat([test[test["season"] == s] for s in sorted(test["season"].unique())])
    masks = windows(test, first, recent)
    pick = np.sort(np.random.default_rng(SEED).choice(len(test), min(sample, len(test)), replace=False))
    out = {}
    for j, f in enumerate(features):
        x, s = test[f].to_numpy(dtype=float), sv[:, j]
        ok = ~np.isnan(x)
        out[f] = {"shap": {w: round(float(np.abs(s[m]).mean()) * 100, 3) for w, m in masks.items()},
                  "perm": {w: round(float(hurt[j][:, m].mean()), 5) for w, m in masks.items()},
                  "perm_sd": {w: round(float(hurt[j][:, m].mean(axis=1).std(ddof=1)), 5) for w, m in masks.items()},
                  "direction": round(float(pd.Series(x[ok]).corr(pd.Series(s[ok]), method="spearman")), 2),
                  "dots": [[round(float(x[i]), 3), round(float(s[i]) * 100, 2)] for i in pick if ok[i]]}
    return out

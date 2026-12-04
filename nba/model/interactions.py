"""
How the model's features relate to each other and to the result.

Four views, all on the two evaluation seasons:

* **Correlations** between features, and between each feature and the
  home team winning (`correlations.png`, plus the strongest pairs).
* **Permutation importance** of each feature in the boosted-tree model:
  how much out-of-fold log loss worsens when that one column is shuffled.
  Unlike a coefficient, it counts whatever the trees do with the feature,
  interactions included.
* **Pairwise interaction strength** (Friedman's H) among the most
  important features: the share of two features' joint effect on the
  prediction that is *not* the sum of their separate effects. 0 is purely
  additive.
* **Two-way tables** of the actual home win rate for a few pairs that
  have an obvious basketball reading.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from common import learners

TOP_FOR_H = 10
H_SAMPLE = 150


def correlations(pool: pd.DataFrame, cols: list[str]) -> dict:
    c = pool[cols + ["home_win"]].corr()
    with_win = c["home_win"].drop("home_win").sort_values(key=abs, ascending=False)
    pairs = [(a, b, float(c.loc[a, b])) for a, b in combinations(cols, 2)]
    pairs.sort(key=lambda t: -abs(t[2]))
    return {"matrix": c,
            "with_home_win": {k: round(float(v), 3) for k, v in with_win.items()},
            "strongest_pairs": [{"a": a, "b": b, "r": round(r, 3)} for a, b, r in pairs[:15]]}


def heatmap(matrix: pd.DataFrame, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(matrix)
    fig, ax = plt.subplots(figsize=(0.33 * n + 3, 0.33 * n + 2.4))
    im = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n), matrix.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(n), matrix.index, fontsize=7)
    ax.set_title(title, fontsize=11, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="correlation")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def permutation_importance(pool: pd.DataFrame, cols: list[str], make, seed: int,
                           repeats: int = 5) -> dict[str, float]:
    """Mean rise in out-of-fold log loss when a column is shuffled."""
    rng = np.random.default_rng(seed)
    y = pool["home_win"].astype(int).to_numpy()
    rise = {c: [] for c in cols}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(pool, y):
        model = make().fit(pool.iloc[tr][cols], y[tr])
        x = pool.iloc[te][cols].reset_index(drop=True)
        loss = lambda frame: _log_loss(y[te], model.predict_proba(frame)[:, 1])   # noqa: E731
        base = loss(x)
        for c in cols:
            for _ in range(repeats):
                shuffled = x.copy()
                shuffled[c] = rng.permutation(shuffled[c].to_numpy())
                rise[c].append(loss(shuffled) - base)
    out = {c: float(np.mean(v)) for c, v in rise.items()}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def h_statistics(model, x: pd.DataFrame, features: list[str], seed: int) -> list[dict]:
    """Friedman's H for every pair in `features`, on a sample of rows."""
    sample = x.sample(min(H_SAMPLE, len(x)), random_state=seed).reset_index(drop=True)
    n = len(sample)

    def logit(frame):
        p = np.clip(model.predict_proba(frame)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def partial(cols: list[str]) -> np.ndarray:
        """Partial dependence at each sample row's own values of `cols`."""
        grid = pd.concat([sample] * n, ignore_index=True)
        for c in cols:
            grid[c] = np.repeat(sample[c].to_numpy(), n)
        pd_vals = logit(grid).reshape(n, n).mean(axis=1)
        return pd_vals - pd_vals.mean()

    single = {f: partial([f]) for f in features}
    out = []
    for a, b in combinations(features, 2):
        joint = partial([a, b])
        denom = float(np.sum(joint ** 2))
        h2 = float(np.sum((joint - single[a] - single[b]) ** 2)) / denom if denom > 0 else 0.0
        out.append({"a": a, "b": b, "h": round(float(np.sqrt(max(h2, 0.0))), 3)})
    return sorted(out, key=lambda r: -r["h"])


def two_way(pool: pd.DataFrame, a: str, b: str, bins: int = 3) -> dict:
    """Actual home win rate by low/mid/high of two features."""
    def cut(col):
        s = pool[col]
        if s.nunique() <= bins:
            return s.astype(int).astype(str)
        return pd.qcut(s, bins, labels=["low", "mid", "high"][:bins], duplicates="drop").astype(str)
    t = pool.assign(_a=cut(a), _b=cut(b)).groupby(["_a", "_b"])["home_win"].agg(["mean", "size"])
    return {"rows": a, "cols": b,
            "cells": [{"a": i[0], "b": i[1], "home_win": round(float(r["mean"]), 3), "n": int(r["size"])}
                      for i, r in t.iterrows()]}


TABLES = [("home_off_rtg", "away_def_rtg"), ("home_avail", "away_avail"),
          ("away_b2b", "away_avail"), ("home_fg3_rate", "away_opp_fg3_rate"),
          ("home_oreb_pct", "away_opp_oreb_pct"), ("home_elo", "away_elo")]


def analyse(pool: pd.DataFrame, cols: list[str], gbm_setting, out_dir: Path, seed: int) -> dict:
    rounds, leaves = gbm_setting
    make = lambda: learners.make("gbm", max_iter=rounds, max_leaf_nodes=leaves,   # noqa: E731
                                 min_samples_leaf=30)
    corr = correlations(pool, cols)
    home = [c for c in cols if c.startswith("home_")] + ["home_win"]
    out_dir.mkdir(parents=True, exist_ok=True)
    heatmap(corr["matrix"].loc[home, home], out_dir / "correlations.png",
            "Home-side features and the result: correlations, 2025-26 and 2026-27")
    importance = permutation_importance(pool, cols, make, seed)
    top = list(importance)[:TOP_FOR_H]
    model = make().fit(pool[cols], pool["home_win"].astype(int))
    return {
        "with_home_win": corr["with_home_win"],
        "strongest_pairs": corr["strongest_pairs"],
        "permutation_importance": {k: round(v, 5) for k, v in importance.items()},
        "h_statistics": h_statistics(model, pool[cols], top, seed)[:15],
        "two_way": [two_way(pool, a, b) for a, b in TABLES if a in pool and b in pool],
    }

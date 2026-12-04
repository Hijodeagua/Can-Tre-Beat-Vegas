"""The five best feature sets from the elimination curve, side by side.

Reads the curve in ``artifacts/forest_results.json`` (nothing is
re-searched), refits the five sets with the best cross-validated log
loss, scores each on the test games by season, and measures feature
importance by permutation:

* per model: rise in test log loss when one column is shuffled;
* across the whole curve: every feature set the search visited is
  refitted on 2022-23 and 2023-24 and shuffled on 2024-25 (training
  seasons only), then averaged, counting a feature as 0 in the sets it
  had already been dropped from.

    python -m nba.model.forest_top5 --cache <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import data
from . import forest as F
from .findings import _families

TOP = 5
REPEATS_TOP = 5
REPEATS_ALL = 3
TREES_ALL = 200
SHOWN = 15
SHOWN_ALL = 25
BLUE, INK, MUTED, GRID = "#2f6fd0", "#1f2328", "#6b7280", "#e5e7eb"
SEASON_LABEL = {2026: "2025-26", 2027: "2026-27"}


def perm_log_loss(model: F.MarginModel, frame: pd.DataFrame, repeats: int, seed: int) -> dict[str, float]:
    """Rise in log loss on `frame` when each column is shuffled."""
    rng = np.random.default_rng(seed)
    y = frame["home_win"].to_numpy()
    base = F.metrics(y, model.predict_proba(frame))["log_loss"]
    out = {}
    for c in model.cols:
        rise = []
        for _ in range(repeats):
            shuffled = frame.copy()
            shuffled[c] = rng.permutation(shuffled[c].to_numpy())
            rise.append(F.metrics(y, model.predict_proba(shuffled))["log_loss"] - base)
        out[c] = float(np.mean(rise))
    return out


def _one_set(fit: pd.DataFrame, val: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    model = F.MarginModel(cols, TREES_ALL, jobs=1).fit(fit)
    return perm_log_loss(model, val, REPEATS_ALL, F.SEED)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
    return plt


def _bars(ax, names: list[str], values: list[float], notes: list[str] | None = None) -> None:
    pos = np.arange(len(names))[::-1]
    ax.barh(pos, values, height=0.62, color=BLUE)
    ax.set_yticks(pos, names)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    if notes:
        span = max(values) - min(0, min(values))
        for p, v, n in zip(pos, values, notes):
            ax.text(max(v, 0) + span * 0.015, p, n, va="center", ha="left", color=MUTED, fontsize=8.5)
        ax.set_xlim(right=max(values) + span * 0.16)


def plot_top5(models: list[dict], path: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 6.2))
    for ax, m in zip(axes, models):
        imp = sorted(m["importance"].items(), key=lambda kv: -kv[1])[:SHOWN]
        _bars(ax, [k for k, _ in imp], [v for _, v in imp])
        more = f", top {SHOWN} shown" if m["n"] > SHOWN else ""
        ax.set_title(f"{m['n']} features{more}\ntest log loss {m['test']['log_loss']:.4f}",
                     loc="left", fontsize=10.5)
        ax.set_xlabel("rise in test log loss when shuffled")
    fig.suptitle("Feature importance in each of the five best feature sets",
                 x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_aggregate(rows: list[dict], sets: int, path: Path) -> None:
    plt = _plt()
    rows = rows[:SHOWN_ALL]
    fig, ax = plt.subplots(figsize=(9.5, 8))
    _bars(ax, [r["feature"] for r in rows], [r["mean_all"] for r in rows],
          [f"in {r['sets']} of {sets}" for r in rows])
    ax.set_title(f"Feature importance across all {sets} feature sets the search visited",
                 loc="left", fontsize=13)
    ax.set_xlabel("mean rise in 2024-25 log loss when shuffled (0 where already dropped); "
                  "label = sets the feature was still in")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=data.CACHE)
    parser.add_argument("--out", type=Path, default=data.ARTIFACTS)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    curve = json.loads((args.out / "forest_results.json").read_text())["elimination"]["curve"]

    frame = F.build(args.cache)
    played = frame[frame["played"]]
    train = played[played["season"].isin(F.TRAIN)].reset_index(drop=True)
    test = played[played["season"].isin(F.TEST)].reset_index(drop=True)

    best = sorted(curve, key=lambda c: c["log_loss"])[:TOP]
    models = []
    for c in best:
        score, model, p = F.test_score(train, test, c["features"], jobs=args.jobs)
        by_season = {}
        for s in F.TEST:
            mask = (test["season"] == s).to_numpy()
            by_season[SEASON_LABEL[s]] = F.metrics(test["home_win"].to_numpy()[mask], p[mask])
        models.append({"n": c["n"], "features": c["features"],
                       "cv": {k: c[k] for k in ("log_loss", "accuracy", "margin_mae")},
                       "test": score, "test_by_season": by_season,
                       "importance": perm_log_loss(model, test, REPEATS_TOP, F.SEED)})
        print(f"{c['n']:>4} features  cv {c['log_loss']:.4f}  test {score['log_loss']:.4f}", flush=True)
    by_size = sorted(models, key=lambda m: m["n"])
    for i, m in enumerate(by_size):
        smaller = set(by_size[i - 1]["features"]) if i else set()
        extra = [f for f in m["features"] if f not in smaller]
        m["adds_over_next_smaller"] = extra if i else []
        m["adds_families"] = _families(extra) if i else {}

    last = max(F.TRAIN)
    fit, val = train[train["season"] < last], train[train["season"] == last]
    per_set = Parallel(n_jobs=args.jobs)(delayed(_one_set)(fit, val, c["features"]) for c in curve)
    agg = []
    for f in F.ALL_F:
        vals = [imp[f] for imp in per_set if f in imp]
        agg.append({"feature": f, "sets": len(vals), "mean_all": float(sum(vals) / len(curve)),
                    "mean_when_present": float(np.mean(vals)), "median_when_present": float(np.median(vals))})
    agg.sort(key=lambda r: -r["mean_all"])

    plot_top5(models, args.out / "top5_importance.png")
    plot_aggregate(agg, len(curve), args.out / "aggregate_importance.png")
    (args.out / "forest_top5.json").write_text(json.dumps(
        {"top5": models, "aggregate": {"sets": len(curve), "validation_season": int(last),
                                       "trees": TREES_ALL, "features": agg}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

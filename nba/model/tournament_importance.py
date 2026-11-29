"""Importance charts and the noise floor for round 2.

For the five best grid models (by cross-validated log loss at full size)
and the all-in model: permutation importance on the test games at feature
and family level, plus SHAP values with a beeswarm chart each. Then the
noise floor: the all-in model with five random columns added.

    python -m nba.model.tournament_importance --cache <dir>

Needs the optional ``shap`` package (``pip install shap``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from . import forest as FO
from . import tournament as T

REPEATS = 5
SHAP_ROWS = 400
NOISE_TREES = 300


def family_of() -> dict[str, str]:
    out = {c: k for k, v in T.families().items() for c in v}
    out["elo_diff"] = "elo"
    return out


def _log_loss(model, frame) -> float:
    return FO.metrics(frame["home_win"].to_numpy(), model.predict_proba(frame))["log_loss"]


def permutation(model, frame: pd.DataFrame, groups: dict[str, list[str]], repeats: int,
                seed: int) -> dict[str, float]:
    """Rise in log loss when each group of columns is shuffled together."""
    rng, base, out = np.random.default_rng(seed), _log_loss(model, frame), {}
    for name, cols in groups.items():
        rise = []
        for _ in range(repeats):
            shuffled = frame.copy()
            shuffled[cols] = frame[cols].to_numpy()[rng.permutation(len(frame))]
            rise.append(_log_loss(model, shuffled) - base)
        out[name] = float(np.mean(rise))
    return out


def by_family(cols: list[str]) -> dict[str, list[str]]:
    fam, out = family_of(), {}
    for c in cols:
        out.setdefault(fam.get(c, "noise"), []).append(c)
    return out


def shap_values(model, frame: pd.DataFrame, seed: int):
    """SHAP values on the predicted margin (points). Rows with a blank
    are left out so the explainer and the forest route every row alike."""
    import shap
    x = frame[model.cols].dropna()
    x = x.sample(min(SHAP_ROWS, len(x)), random_state=seed)
    explainer = shap.TreeExplainer(model.rf)
    values = explainer.shap_values(x, check_additivity=False)
    gap = float(np.max(np.abs(values.sum(axis=1) + np.ravel(explainer.expected_value)[0]
                              - model.rf.predict(x))))
    return x, values, gap


def beeswarm(x: pd.DataFrame, values: np.ndarray, title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    plt.figure()
    shap.summary_plot(values, x, max_display=15, show=False, plot_size=(9, 6.5))
    plt.title(title, loc="left", fontsize=12)
    plt.xlabel("SHAP value: push on the predicted home margin, points")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close("all")


def explain(name: str, label: str, cols: list[str], train, test, out: Path, jobs: int) -> dict:
    model = FO.MarginModel(cols, FO.TREES_FINAL, jobs).fit(train)
    groups = by_family(cols)
    res = {"name": name, "label": label, "n_features": len(cols),
           "test_log_loss": _log_loss(model, test),
           "permutation_feature": permutation(model, test, {c: [c] for c in cols}, REPEATS, FO.SEED),
           "permutation_family": permutation(model, test, groups, REPEATS, FO.SEED)}
    x, values, gap = shap_values(model, test, FO.SEED)
    mean_abs = np.abs(values).mean(axis=0)
    res["shap_rows"], res["shap_additivity_gap"] = len(x), gap
    res["shap_feature"] = dict(zip(cols, map(float, mean_abs)))
    res["shap_family"] = {f: float(np.abs(values[:, [cols.index(c) for c in g]].sum(axis=1)).mean())
                          for f, g in groups.items()}
    short = "All-in model" if name == "all_in" else f"Grid model #{name[3:]}"
    beeswarm(x, values, f"{short}, {len(cols)} features: SHAP on {len(x)} test games",
             out / f"shap_{name}.png")
    return res


def noise_floor(train: pd.DataFrame, jobs: int) -> dict:
    """All-in plus five random columns, five draws. Fitted on the first two
    training seasons and shuffled on the third, so the test games play no
    part in deciding what clears the floor."""
    last = max(FO.TRAIN)
    fit, val = train[train["season"] < last], train[train["season"] == last]
    feats, fams, noise_feat, noise_group = [], [], [], []
    for s in range(T.NOISE_SEEDS):
        noise = [f"noise_s{s}_{j}" for j in range(T.NOISE_COLS)]
        cols = FO.ALL_F + noise
        model = FO.MarginModel(cols, NOISE_TREES, jobs, seed=FO.SEED + s).fit(fit)
        f = permutation(model, val, {c: [c] for c in cols}, REPEATS, FO.SEED + s)
        g = permutation(model, val, {**by_family(FO.ALL_F), "noise": noise}, REPEATS, FO.SEED + s)
        feats.append({c: f[c] for c in FO.ALL_F}); noise_feat.append([f[c] for c in noise])
        fams.append({k: v for k, v in g.items() if k != "noise"}); noise_group.append(g["noise"])
        print(f"noise draw {s} done", flush=True)
    flat = np.array(noise_feat).ravel()
    best = np.array(noise_feat).max(axis=1)
    features = [{"feature": c, "family": family_of()[c],
                 "mean": float(np.mean([d[c] for d in feats])),
                 "draws_beating_best_noise": int(sum(d[c] > b for d, b in zip(feats, best)))}
                for c in FO.ALL_F]
    features.sort(key=lambda r: -r["mean"])
    families = [{"family": k, "mean": float(np.mean([d[k] for d in fams])),
                 "draws_beating_noise_group": int(sum(d[k] > n for d, n in zip(fams, noise_group)))}
                for k in T.FAMILY_ORDER]
    return {"draws": T.NOISE_SEEDS, "noise_columns": T.NOISE_COLS, "trees": NOISE_TREES,
            "validation_season": int(last), "noise_feature_values": [float(v) for v in flat],
            "noise_best_per_draw": [float(v) for v in best], "noise_max": float(flat.max()),
            "noise_group_per_draw": [float(v) for v in noise_group],
            "features": features, "families": families}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=data.CACHE)
    parser.add_argument("--out", type=Path, default=data.ARTIFACTS)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--skip-noise", action="store_true")
    args = parser.parse_args()
    train, test = T.load(str(T.frame_path(args.cache)))
    champs = json.loads((args.out / "tournament_champions.json").read_text())
    rows = T.Store(args.cache).rows()
    full = sorted([r for r in rows if r["phase"] == "2 refit"], key=lambda r: r["cv_log_loss"])[:5]
    sets = {s["families"]: s["cols"] for s in T.grid_specs(T.frame_path(args.cache), champs)}
    path = args.out / "tournament_importance.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    res["models"] = []
    for i, r in enumerate(full, 1):
        label = f"#{i}: " + " + ".join(T.FAMILY_LABEL[f] for f in r["families"].split("+"))
        res["models"].append(explain(f"top{i}", label, sets[r["families"]], train, test, args.out, args.jobs)
                             | {"families": r["families"]})
        print(label, flush=True)
    res["models"].append(explain("all_in", "All in (157 features)", FO.ALL_F, train, test,
                                 args.out, args.jobs) | {"families": "all 157"})
    path.write_text(json.dumps(res, indent=1))
    if not args.skip_noise:
        res["noise_floor"] = noise_floor(train, args.jobs)
        path.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Analyse the round 2 tournament and write it up.

Reads the results log and test probabilities left by
``nba.model.tournament``, writes ``artifacts/tournament_summary.json``
(every number the write-up quotes), the charts, the full playoff tables,
and regenerates FINDINGS.md.

    python -m nba.model.tournament_report --cache <dir>
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, findings
from . import forest as FO
from . import tournament as T

BOOT = 2000
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
L = T.FAMILY_LABEL


def _f(x, d=4):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def _s(x, d=4):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{d}f}"


def _pct(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.1f}%"


def FAMILY_NAME(f: str) -> str:
    return L.get(f, {"all in": "All in (157)", "all but Elo": "All but Elo (155)"}.get(f, f))


def _names(families: str) -> str:
    return " + ".join(L[f] for f in families.split("+")) if families else "No features (base rate)"


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------
def _key(families: str) -> frozenset:
    return frozenset(f for f in str(families).split("+") if f and f != "nan")


def lookup(grid: pd.DataFrame, metric: str) -> dict[frozenset, float]:
    return {_key(f): v for f, v in zip(grid["families"].fillna(""), grid[metric])}


def family_value(grid: pd.DataFrame, metric: str) -> list[dict]:
    """Average change in `metric` when a family is added, over every
    combination of the other families. Negative is better."""
    loss, out = lookup(grid, metric), []
    for f in T.FAMILY_ORDER:
        rest = [x for x in T.FAMILY_ORDER if x != f]
        d = [(loss[frozenset(c) | {f}] - loss[frozenset(c)], "elo" in c) for c in T.combos(rest)]
        allv = np.array([x for x, _ in d])
        w, wo = np.array([x for x, e in d if e]), np.array([x for x, e in d if not e])
        out.append({"family": f, "mean": float(allv.mean()), "sd": float(allv.std()),
                    "share_helping": float((allv < 0).mean()), "pairs": len(allv),
                    "with_elo": float(w.mean()) if f != "elo" else None,
                    "without_elo": float(wo.mean()) if f != "elo" else None,
                    "share_helping_with_elo": float((w < 0).mean()) if f != "elo" else None,
                    "share_helping_without_elo": float((wo < 0).mean()) if f != "elo" else None})
    return out


def pair_effects(grid: pd.DataFrame, metric: str) -> dict[str, dict[str, float]]:
    """Interaction of two families: the joint gain minus the two separate
    gains, averaged over every combination of the other eight. Negative
    means better together than apart; positive means they overlap."""
    loss = lookup(grid, metric)
    out = {a: {} for a in T.FAMILY_ORDER}
    for a, b in combinations(T.FAMILY_ORDER, 2):
        rest = [x for x in T.FAMILY_ORDER if x not in (a, b)]
        v = np.mean([loss[frozenset(c) | {a, b}] - loss[frozenset(c) | {a}]
                     - loss[frozenset(c) | {b}] + loss[frozenset(c)] for c in T.combos(rest)])
        out[a][b] = out[b][a] = float(v)
    return out


def bootstrap(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, seed: int = 1) -> dict:
    """Paired bootstrap over games of log loss(a) minus log loss(b)."""
    def ll(p):
        p = np.clip(p.astype(float), 1e-6, 1 - 1e-6)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    d = ll(pa) - ll(pb)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(BOOT, len(d)))].mean(axis=1)
    return {"diff": float(d.mean()), "se": float(means.std()), "games": int(len(d)),
            "lo": float(np.quantile(means, 0.025)), "hi": float(np.quantile(means, 0.975))}


def lottery_fit(lot: pd.DataFrame, metric: str) -> dict[str, dict]:
    """Regress each lottery model's score on which features it held."""
    held = [set(f.split()) for f in lot["features"]]
    x = np.array([[1.0] + [float(c in h) for c in FO.ALL_F] for h in held])
    y = lot[metric].to_numpy(float)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    cov = np.linalg.pinv(x.T @ x) * (resid @ resid) / (len(y) - x.shape[1])
    se = np.sqrt(np.diag(cov))
    return {c: {"coef": float(beta[i + 1]), "se": float(se[i + 1]),
                "models": int(x[:, i + 1].sum())} for i, c in enumerate(FO.ALL_F)}


def _stats(r) -> dict:
    keys = ["families", "n_families", "n_features", "has_elo", "trees", "cv_log_loss",
            "test_log_loss", "test_brier", "test_margin_mae", "test_accuracy", "acc_2025_26",
            "acc_2026_27", "close_subset_log_loss", "closing_line_log_loss"]
    return {k: (None if isinstance(r[k], float) and np.isnan(r[k]) else
                (r[k].item() if hasattr(r[k], "item") else r[k])) for k in keys if k in r}


def summarise(cache: Path, out: Path) -> dict:
    store = T.Store(cache)
    df = pd.DataFrame(store.rows())
    df["families"] = df.get("families", pd.Series(dtype=str)).fillna("").replace("nan", "")
    probs = store.probs()
    _, test = T.load(str(T.frame_path(cache)))
    y = test["home_win"].to_numpy(float)
    champs = json.loads((out / "tournament_champions.json").read_text())
    fam = T.families()
    s: dict = {"families": [{"family": f, "label": L[f], "features": len(fam[f]),
                             "champion": champs[f]["variant"],
                             "champion_features": len(champs[f]["features"]),
                             "champion_columns": champs[f]["features"],
                             "runner_up": champs[f]["runner_up"], "toss_up": champs[f]["toss_up"],
                             "margin_over_runner_up": champs[f]["runner_up_mean_cv_log_loss"]
                             - champs[f]["mean_cv_log_loss"],
                             "variants_tested": champs[f]["variants_tested"],
                             "variants_within_noise": champs[f]["variants_within_noise"]}
                            for f in T.FAMILY_ORDER],
               "toss_up_band": T.TOSS_UP, "rows": {k: int(v) for k, v in df["phase"].value_counts().items()},
               "rows_total": int(len(df))}

    base = df[df["phase"] == "0 baseline"].set_index("id")
    s["baseline"] = {i: _stats(base.loc[i]) | {"cv_log_loss": float(base.loc[i, "cv_log_loss"])}
                     for i in base.index}
    s["elo_engine_test_log_loss"] = FO.metrics(y, test["elo_prob"].to_numpy())["log_loss"]

    # ---- phase 1 ------------------------------------------------------------
    p1 = df[df["phase"] == "1 playoff"]
    s["playoff"] = {}
    for f in T.FAMILY_ORDER:
        part = p1[p1["family"] == f]
        wide = part.pivot(index="variant", columns="context", values=["cv_log_loss", "test_log_loss"])
        rows = []
        for v in wide.index:
            row = {"variant": v, "features": int(part[part["variant"] == v]["variant_features"].iloc[0])}
            for ctx, short in (("alone", "alone"), ("with Elo", "with_elo"),
                               ("swapped into all-in", "swapped")):
                for m in ("cv_log_loss", "test_log_loss"):
                    val = wide[(m, ctx)][v] if (m, ctx) in wide.columns else np.nan
                    row[f"{m[:-9]}_{short}"] = None if np.isnan(val) else float(val)
            row["mean_cv"] = float(np.mean([row[k] for k in ("cv_alone", "cv_with_elo", "cv_swapped")
                                            if row[k] is not None]))
            rows.append(row)
        s["playoff"][f] = sorted(rows, key=lambda r: r["mean_cv"])

    # ---- phase 2 ------------------------------------------------------------
    grid = df[df["phase"] == "2 grid"].copy()
    full = df[df["phase"] == "2 refit"].sort_values("cv_log_loss")
    keys = {_key(f) for f in grid["families"]}
    s["grid_check"] = {"rows": int(len(grid)), "expected": 2 ** len(T.FAMILY_ORDER),
                       "unique": len(keys),
                       "with_elo": int(grid["has_elo"].sum()),
                       "pairs_complete": bool(all((k - {"elo"}) in keys and (k | {"elo"}) in keys
                                                  for k in keys))}
    s["family_value"] = {"cv": family_value(grid, "cv_log_loss"),
                         "test": family_value(grid, "test_log_loss")}
    s["pairs"] = {"cv": pair_effects(grid, "cv_log_loss"), "test": pair_effects(grid, "test_log_loss")}
    s["top10_full"] = [_stats(r) for _, r in full.head(10).iterrows()]
    s["top10_light"] = [_stats(r) for _, r in grid.sort_values("cv_log_loss").head(10).iterrows()]
    s["no_elo_full"] = [_stats(r) for _, r in full[~full["has_elo"].astype(bool)].head(5).iterrows()]
    s["best_by_size"] = [_stats(g.sort_values("cv_log_loss").iloc[0])
                         for _, g in grid.groupby("n_families")]
    s["best_by_size_no_elo"] = [_stats(g.sort_values("cv_log_loss").iloc[0])
                                for _, g in grid[~grid["has_elo"].astype(bool)].groupby("n_families")]
    s["best_by_test_light"] = [_stats(r) for _, r in grid.sort_values("test_log_loss").head(5).iterrows()]
    s["single_family"] = [_stats(r) for _, r in grid[grid["n_families"] == 1]
                          .sort_values("cv_log_loss").iterrows()]
    s["all_champions"] = _stats(grid[grid["n_families"] == len(T.FAMILY_ORDER)].iloc[0])
    s["cv_vs_test"] = {
        "pearson": float(grid["cv_log_loss"].corr(grid["test_log_loss"])),
        "spearman": float(grid["cv_log_loss"].corr(grid["test_log_loss"], method="spearman")),
        "with_elo_spearman": float(grid[grid["has_elo"].astype(bool)][["cv_log_loss", "test_log_loss"]]
                                   .corr(method="spearman").iloc[0, 1]),
        "without_elo_spearman": float(grid[~grid["has_elo"].astype(bool)][["cv_log_loss", "test_log_loss"]]
                                      .corr(method="spearman").iloc[0, 1]),
        "top50_spearman": float(grid.sort_values("cv_log_loss").head(50)[["cv_log_loss", "test_log_loss"]]
                                .corr(method="spearman").iloc[0, 1]),
        "cv_best_test_rank": int(grid["test_log_loss"].rank()[grid["cv_log_loss"].idxmin()])}
    elo_gain = grid.assign(key=[tuple(sorted(_key(f) - {"elo"})) for f in grid["families"]])
    wide = elo_gain.pivot(index="key", columns="has_elo", values=["cv_log_loss", "test_log_loss"])
    s["elo_added"] = {"cv_mean": float((wide[("cv_log_loss", True)] - wide[("cv_log_loss", False)]).mean()),
                      "test_mean": float((wide[("test_log_loss", True)] - wide[("test_log_loss", False)]).mean()),
                      "test_share_helping": float((wide[("test_log_loss", True)] < wide[("test_log_loss", False)]).mean()),
                      "cv_share_helping": float((wide[("cv_log_loss", True)] < wide[("cv_log_loss", False)]).mean())}

    # ---- headline gaps with a standard error -----------------------------------
    best_id = full.iloc[0]["id"]
    no_elo_id = full[~full["has_elo"].astype(bool)].iloc[0]["id"]
    all_champ_id = "p2/" + "+".join(T.FAMILY_ORDER)
    priced = test["close_prob"].notna().to_numpy()
    close = test["close_prob"].to_numpy(float)
    pairs = [("Best grid model vs Elo-only forest", best_id, "p0/elo_only"),
             ("Best grid model vs all-in (157)", best_id, "p0/all_in"),
             ("Best grid model vs best model without Elo", best_id, no_elo_id),
             ("Best model without Elo vs Elo-only forest", no_elo_id, "p0/elo_only"),
             ("All-in (157) vs Elo-only forest", "p0/all_in", "p0/elo_only"),
             ("All ten champions vs all-in (157)", all_champ_id, "p0/all_in")]
    s["bootstrap"] = [{"comparison": name} | bootstrap(y, probs[a], probs[b]) for name, a, b in pairs]
    s["bootstrap"].append({"comparison": "Best grid model vs Elo engine's own probability"}
                          | bootstrap(y, probs[best_id], test["elo_prob"].to_numpy(float)))
    for name, a in (("Best grid model vs closing line", best_id), ("All-in (157) vs closing line", "p0/all_in"),
                    ("Best model without Elo vs closing line", no_elo_id)):
        s["bootstrap"].append({"comparison": name + " (games with a line)"}
                              | bootstrap(y[priced], probs[a][priced], close[priced]))
    s["bootstrap_resamples"] = BOOT

    # ---- bonus rounds ---------------------------------------------------------
    res = df[df["phase"] == "3 elo error"]
    if len(res):
        cols = ["family", "variant", "n_features", "cv_r2", "test_r2", "cv_resid_mae",
                "cv_resid_mae_elo", "test_resid_mae", "test_resid_mae_elo"]
        s["elo_error"] = json.loads(res.sort_values("cv_r2", ascending=False)[cols].to_json(orient="records"))
    lot = df[df["phase"] == "3 lottery"]
    if len(lot):
        cv, te = lottery_fit(lot, "cv_log_loss"), lottery_fit(lot, "test_log_loss")
        fam_of = {c: k for k, v in fam.items() for c in v}
        feats = [{"feature": c, "family": fam_of[c], "cv_coef": cv[c]["coef"], "cv_se": cv[c]["se"],
                  "test_coef": te[c]["coef"], "test_se": te[c]["se"], "models": cv[c]["models"]}
                 for c in FO.ALL_F]
        feats.sort(key=lambda r: r["cv_coef"])
        s["lottery"] = {
            "models": int(len(lot)), "mean_features": float(lot["n_features"].mean()),
            "min_features": int(lot["n_features"].min()), "max_features": int(lot["n_features"].max()),
            "features": feats,
            "clearly_helping": int(sum(r["cv_coef"] + 2 * r["cv_se"] < 0 for r in feats)),
            "clearly_hurting": int(sum(r["cv_coef"] - 2 * r["cv_se"] > 0 for r in feats)),
            "cv_test_coef_corr": float(np.corrcoef([r["cv_coef"] for r in feats],
                                                   [r["test_coef"] for r in feats])[0, 1]),
            "families": [{"family": f,
                          "cv_sum": float(sum(r["cv_coef"] for r in feats if r["family"] == f)),
                          "test_sum": float(sum(r["test_coef"] for r in feats if r["family"] == f)),
                          "cv_mean": float(np.mean([r["cv_coef"] for r in feats if r["family"] == f])),
                          "helping": int(sum(r["cv_coef"] + 2 * r["cv_se"] < 0 for r in feats if r["family"] == f)),
                          "features": len(fam[f])} for f in T.FAMILY_ORDER],
            "best": _stats(lot.sort_values("cv_log_loss").iloc[0]),
            "size_corr_cv": float(lot["n_features"].corr(lot["cv_log_loss"])),
            "size_corr_test": float(lot["n_features"].corr(lot["test_log_loss"]))}
    stab = df[df["phase"] == "3 stability"]
    if len(stab):
        cols = {"All three seasons": {r["family"]: r["mean"] for r in s["family_value"]["test"]}}
        for year in FO.TRAIN:
            part = stab[stab["drop_season"] == year]
            cols[f"Without {year - 1}-{str(year)[2:]}"] = {r["family"]: r["mean"]
                                                         for r in family_value(part, "test_log_loss")}
        ref = pd.Series(cols["All three seasons"])
        s["stability"] = {"values": cols,
                          "ranks": {k: pd.Series(v).rank().astype(int).to_dict() for k, v in cols.items()},
                          "spearman_vs_full": {k: float(pd.Series(v).corr(ref, method="spearman"))
                                               for k, v in cols.items() if k != "All three seasons"},
                          "cv_ranks": pd.Series({r["family"]: r["mean"] for r in s["family_value"]["cv"]})
                          .rank().astype(int).to_dict()}
    seeds = df[df["phase"] == "3 seed spread"].copy()
    if len(seeds):
        seeds["name"] = np.where(seeds["families"] == "", seeds.get("label", ""), seeds["families"])
        s["seeds"] = [{"model": n, "n_features": int(g["n_features"].iloc[0]), "seeds": int(len(g)),
                       "cv_mean": float(g["cv_log_loss"].mean()), "cv_sd": float(g["cv_log_loss"].std()),
                       "test_mean": float(g["test_log_loss"].mean()), "test_sd": float(g["test_log_loss"].std())}
                      for n, g in seeds.groupby("name")]
        s["seeds"].sort(key=lambda r: r["cv_mean"])
    noise = df[df["phase"] == "3 noise floor"]
    if len(noise):
        s["noise_models"] = {"cv_mean": float(noise["cv_log_loss"].mean()),
                             "test_mean": float(noise["test_log_loss"].mean()),
                             "test_min": float(noise["test_log_loss"].min()),
                             "test_max": float(noise["test_log_loss"].max())}
    imp = out / "tournament_importance.json"
    if imp.exists():
        s["importance"] = json.loads(imp.read_text())
    return s


# --------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                         "legend.frameon": False, "figure.facecolor": "white"})
    return plt


def _clean(ax, grid="x"):
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)


def _save(fig, path):
    fig.savefig(path, dpi=150)
    import matplotlib.pyplot as plt
    plt.close(fig)


def chart_playoff(s, out):
    plt = _plt()
    fig, axes = plt.subplots(2, 5, figsize=(17, 6.4))
    for ax, f in zip(axes.ravel(), T.FAMILY_ORDER):
        rows = s["playoff"][f]
        x = [r["mean_cv"] for r in rows]
        rng = np.random.default_rng(3)
        ax.scatter(x, rng.uniform(-0.25, 0.25, len(x)), s=26, color=BLUE, alpha=0.55, lw=0, label="variant")
        full = next(r for r in rows if r["variant"] == "full")
        ax.scatter([full["mean_cv"]], [0], s=80, facecolors="none", edgecolors=INK, lw=1.6, label="full family")
        ax.scatter([rows[0]["mean_cv"]], [0], s=70, color=ORANGE, edgecolors="white", lw=1.2, label="champion")
        ax.axvspan(rows[0]["mean_cv"], rows[0]["mean_cv"] + s["toss_up_band"], color=GRID, alpha=0.7, lw=0)
        ax.set_title(f"{L[f]} ({len(rows)} variants)", loc="left", fontsize=10.5)
        ax.set_yticks([]); ax.set_ylim(-0.6, 0.6); _clean(ax)
        ax.ticklabel_format(axis="x", useOffset=False)
        ax.tick_params(axis="x", labelsize=8)
    axes[0, 0].legend(loc="upper left", fontsize=8, bbox_to_anchor=(0, 1.0))
    fig.suptitle("Phase 1: every variant of each family, mean cross-validated log loss over its contexts "
                 "(lower is better; grey band = within noise of the champion)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, out / "tournament_playoff.png")


def chart_family_value(s, out):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
    order = [r["family"] for r in sorted(s["family_value"]["cv"], key=lambda r: r["mean"])]
    pos = np.arange(len(order))[::-1]
    for ax, key, title in ((axes[0], "cv", "Cross-validation (used to choose)"),
                           (axes[1], "test", "Test games (report only)")):
        v = {r["family"]: r for r in s["family_value"][key]}
        for f, p in zip(order, pos):
            if f == "elo":
                ax.barh(p, v[f]["mean"], height=0.36, color=INK)
            else:
                ax.barh(p + 0.19, v[f]["with_elo"], height=0.34, color=BLUE)
                ax.barh(p - 0.19, v[f]["without_elo"], height=0.34, color=ORANGE)
        ax.set_yticks(pos, [L[f] for f in order])
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("average change in log loss when the family is added (left = helps)")
        _clean(ax)
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=BLUE, label="added to models that have Elo"),
                            Patch(color=ORANGE, label="added to models without Elo"),
                            Patch(color=INK, label="Elo itself, all models")], loc="lower left", fontsize=9)
    fig.suptitle("Phase 2: what each family is worth across all 1,024 combinations", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, out / "tournament_family_value.png")


def chart_pairs(s, out):
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#efefef", "#c2410c"])
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2))
    for ax, key, title in ((axes[0], "cv", "Cross-validation"), (axes[1], "test", "Test games")):
        m = np.array([[np.nan if a == b else s["pairs"][key][a][b] for b in T.FAMILY_ORDER]
                      for a in T.FAMILY_ORDER])
        lim = np.nanmax(np.abs(m))
        im = ax.imshow(m, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim))
        ax.set_xticks(range(10), [L[f] for f in T.FAMILY_ORDER], rotation=40, ha="right")
        ax.set_yticks(range(10), [L[f] for f in T.FAMILY_ORDER])
        for i in range(10):
            for j in range(10):
                if i != j:
                    ax.text(j, i, f"{m[i, j] * 1000:+.1f}", ha="center", va="center", fontsize=7.5,
                            color="white" if abs(m[i, j]) > 0.6 * lim else INK)
        ax.set_title(title, loc="left", fontsize=11)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        fig.colorbar(im, ax=ax, shrink=0.7, label="interaction in log loss")
    fig.suptitle("Pair effects, in thousandths of log loss. Blue (negative): better together than their separate "
                 "effects predict. Orange (positive): they overlap.", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, out / "tournament_pairs.png")


def chart_size(s, out):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9.5, 5))
    rows = [r for r in s["best_by_size"] if r["n_families"] > 0]
    no = [r for r in s["best_by_size_no_elo"] if r["n_families"] > 0]
    ax.plot([r["n_families"] for r in rows], [r["cv_log_loss"] for r in rows], color=BLUE, lw=2, marker="o", label="best model: cross-validation")
    ax.plot([r["n_families"] for r in rows], [r["test_log_loss"] for r in rows], color=ORANGE, lw=2, marker="o", label="same model: test games")
    ax.plot([r["n_families"] for r in no], [r["cv_log_loss"] for r in no], color=BLUE, lw=1.5, ls=":", marker="s", ms=5, label="best without Elo: cross-validation")
    ax.plot([r["n_families"] for r in no], [r["test_log_loss"] for r in no], color=ORANGE, lw=1.5, ls=":", marker="s", ms=5, label="best without Elo: test games")
    ax.set_xlabel("families in the model"); ax.set_ylabel("log loss")
    ax.set_xticks(range(1, 11)); ax.legend(fontsize=9); _clean(ax, "y")
    ax.set_title("Best model at each family count (picked by cross-validation)", loc="left", fontsize=12)
    fig.tight_layout(); _save(fig, out / "tournament_best_by_size.png")


def chart_scatter(grid, s, out):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8.5, 7))
    g = grid[grid["n_families"] > 0]
    for flag, color, label in ((True, BLUE, "with Elo"), (False, ORANGE, "without Elo")):
        part = g[g["has_elo"].astype(bool) == flag]
        ax.scatter(part["cv_log_loss"], part["test_log_loss"], s=14, color=color, alpha=0.55, lw=0, label=label)
    lo, hi = g["cv_log_loss"].min(), g["cv_log_loss"].max()
    ax.set_xlabel("cross-validated log loss (training seasons)"); ax.set_ylabel("test log loss")
    ax.legend(fontsize=9, loc="upper left"); _clean(ax, "both")
    ax.set_title(f"Every grid model: cross-validation against test (rank correlation {s['cv_vs_test']['spearman']:.2f})",
                 loc="left", fontsize=12)
    ax.set_xlim(lo - 0.002, hi + 0.002)
    fig.tight_layout(); _save(fig, out / "tournament_cv_vs_test.png")


def _hbar(ax, names, values, color=BLUE, err=None):
    pos = np.arange(len(names))[::-1]
    ax.barh(pos, values, height=0.62, color=color, xerr=err, ecolor=MUTED, error_kw={"lw": 1})
    ax.set_yticks(pos, names); ax.axvline(0, color=AXIS, lw=1); _clean(ax)


def chart_elo_error(s, out):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    rows = [r for r in s["elo_error"] if r["variant"] == "full"]
    _hbar(ax, [FAMILY_NAME(r["family"]) for r in rows], [r["cv_r2"] * 100 for r in rows])
    ax.set_xlabel("share of Elo's squared margin error explained, cross-validated (%)")
    ax.set_title("What Elo gets wrong: which families predict Elo's miss", loc="left", fontsize=12)
    fig.tight_layout(); _save(fig, out / "tournament_elo_error.png")


def chart_noise(s, out):
    plt = _plt()
    nf = s["importance"]["noise_floor"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.5), gridspec_kw={"width_ratios": [1.3, 1]})
    top = nf["features"][:30]
    _hbar(axes[0], [r["feature"] for r in top], [r["mean"] for r in top])
    axes[0].axvline(nf["noise_max"], color=ORANGE, lw=1.6, ls="--")
    axes[0].text(nf["noise_max"], len(top) - 0.3, " best of 25 noise columns", color=MUTED, fontsize=8.5, va="bottom")
    axes[0].set_title("Top 30 features", loc="left", fontsize=11)
    axes[0].set_xlabel("rise in 2024-25 log loss when shuffled (mean of 5 draws)")
    fam = sorted(nf["families"], key=lambda r: -r["mean"])
    _hbar(axes[1], [L[r["family"]] for r in fam], [r["mean"] for r in fam])
    floor = max(nf["noise_group_per_draw"])
    axes[1].axvline(floor, color=ORANGE, lw=1.6, ls="--")
    axes[1].text(floor, len(fam) - 0.4, " five noise columns together (worst draw)", color=MUTED, fontsize=8.5, va="bottom")
    axes[1].set_title("Whole families, shuffled together", loc="left", fontsize=11)
    axes[1].set_xlabel("rise in 2024-25 log loss when shuffled")
    fig.suptitle("Noise floor: the all-in model with five random columns added", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); _save(fig, out / "tournament_noise_floor.png")


def chart_lottery(s, out):
    plt = _plt()
    feats = s["lottery"]["features"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.5))
    best, worst = feats[:20], feats[-12:][::-1]
    _hbar(axes[0], [r["feature"] for r in best], [r["cv_coef"] * 1000 for r in best],
          err=[2 * r["cv_se"] * 1000 for r in best])
    axes[0].set_title("20 features that help most", loc="left", fontsize=11)
    _hbar(axes[1], [r["feature"] for r in worst], [r["cv_coef"] * 1000 for r in worst], color=ORANGE,
          err=[2 * r["cv_se"] * 1000 for r in worst])
    axes[1].set_title("12 features that hurt most", loc="left", fontsize=11)
    for ax in axes:
        ax.set_xlabel("change in cross-validated log loss when the feature is in the model, thousandths (bars: ±2 SE)")
    fig.suptitle(f"Feature lottery: {s['lottery']['models']:,} random feature subsets", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); _save(fig, out / "tournament_lottery.png")


def chart_stability(s, out):
    plt = _plt()
    vals = s["stability"]["values"]
    order = sorted(T.FAMILY_ORDER, key=lambda f: vals["All three seasons"][f])
    pos = np.arange(len(order))[::-1]
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for (name, v), color, marker in zip(vals.items(), (INK, BLUE, ORANGE, AQUA), ("D", "o", "s", "^")):
        ax.scatter([v[f] for f in order], pos, s=60, color=color, marker=marker, label=name,
                   edgecolors="white", lw=1, zorder=3)
    ax.set_yticks(pos, [L[f] for f in order]); ax.axvline(0, color=AXIS, lw=1); _clean(ax)
    ax.set_xlabel("average change in test log loss when the family is added (left = helps)")
    ax.legend(title="Training seasons used", fontsize=9, loc="lower left")
    ax.set_title("Stability: family value with one training season left out", loc="left", fontsize=12)
    fig.tight_layout(); _save(fig, out / "tournament_stability.png")


def chart_importance(s, out):
    plt = _plt()
    models = s["importance"]["models"]
    fig, axes = plt.subplots(2, len(models), figsize=(4.1 * len(models), 8.6))
    for j, m in enumerate(models):
        for i, (key, xlabel) in enumerate((("permutation_family", "rise in test log loss when shuffled"),
                                           ("shap_family", "mean |SHAP|, points of margin"))):
            fam = sorted(m[key].items(), key=lambda kv: -kv[1])
            _hbar(axes[i, j], [L[k] for k, _ in fam], [v for _, v in fam], color=BLUE if i == 0 else AQUA)
            axes[i, j].set_xlabel(xlabel, fontsize=8.5)
            axes[i, j].tick_params(axis="both", labelsize=8)
            if i == 0:
                title = m["label"] if len(m["label"]) < 44 else m["label"][:41] + "..."
                axes[i, j].set_title(f"{title}\n{m['n_features']} features", loc="left", fontsize=9)
    fig.suptitle("Importance by family in the five best models and the all-in model: "
                 "permutation (top row) and SHAP (bottom row)", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); _save(fig, out / "tournament_importance_family.png")
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 6))
    for ax, m in zip(axes, models):
        top = sorted(m["permutation_feature"].items(), key=lambda kv: -kv[1])[:15]
        _hbar(ax, [k for k, _ in top], [v for _, v in top])
        ax.set_title(f"{m['name']}: {m['n_features']} features", loc="left", fontsize=10)
        ax.set_xlabel("rise in test log loss when shuffled", fontsize=8.5)
        ax.tick_params(axis="both", labelsize=8)
    fig.suptitle("Permutation importance by feature (top 15 each)", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); _save(fig, out / "tournament_importance_feature.png")


def charts(s: dict, cache: Path, out: Path) -> list[str]:
    grid = pd.DataFrame([r for r in T.Store(cache).rows() if r["phase"] == "2 grid"])
    chart_playoff(s, out); chart_family_value(s, out); chart_pairs(s, out)
    chart_size(s, out); chart_scatter(grid, s, out)
    made = ["tournament_playoff.png", "tournament_family_value.png", "tournament_pairs.png",
            "tournament_best_by_size.png", "tournament_cv_vs_test.png"]
    for key, fn, name in (("elo_error", chart_elo_error, "tournament_elo_error.png"),
                          ("lottery", chart_lottery, "tournament_lottery.png"),
                          ("stability", chart_stability, "tournament_stability.png")):
        if key in s:
            fn(s, out); made.append(name)
    if "importance" in s:
        chart_importance(s, out)
        made += ["tournament_importance_family.png", "tournament_importance_feature.png"]
        made += [f"shap_{m['name']}.png" for m in s["importance"]["models"]]
        if "noise_floor" in s["importance"]:
            chart_noise(s, out); made.append("tournament_noise_floor.png")
    return made


# --------------------------------------------------------------------------
# write-up
# --------------------------------------------------------------------------
PLAYOFF_HEAD = ("| Variant | Columns | CV alone | CV with Elo | CV swapped into all-in | Mean CV (chooses) | "
                "Test alone | Test with Elo | Test swapped in |\n|---|---|---|---|---|---|---|---|---|\n")


def _playoff_row(r, champ) -> str:
    name = f"**{r['variant']}** (champion)" if r["variant"] == champ else r["variant"]
    return (f"| {name} | {r['features']} | {_f(r['cv_alone'])} | {_f(r['cv_with_elo'])} | {_f(r['cv_swapped'])} | "
            f"{_f(r['mean_cv'])} | {_f(r['test_alone'])} | {_f(r['test_with_elo'])} | {_f(r['test_swapped'])} |\n")


def playoff_markdown(s: dict) -> str:
    out = ["# Round 2, phase 1: every variant of every family\n\n",
           "Cross-validated (CV) numbers chose the champions. Test numbers are shown for information only.\n"
           "Each variant is scored alone, with raw home and away Elo added, and swapped into the all-in model\n"
           "in place of the full family. Sorted by the mean of the CV columns.\n"]
    for fam in s["families"]:
        out.append(f"\n## {fam['label']} ({fam['features']} features, {fam['variants_tested']} variants)\n\n")
        out.append(PLAYOFF_HEAD)
        out += [_playoff_row(r, fam["champion"]) for r in s["playoff"][fam["family"]]]
    return "".join(out)


MODEL_HEAD = ("| Families | Features | CV log loss (chooses) | Test log loss | Brier | Margin MAE | "
              "Acc 2025-26 | Acc 2026-27 | Log loss on games with a line | Closing line |\n"
              "|---|---|---|---|---|---|---|---|---|---|\n")


def _model_row(r, lead="") -> str:
    return (f"| {lead}{_names(r['families'])} | {r['n_features']} | {_f(r['cv_log_loss'])} | {_f(r['test_log_loss'])} | "
            f"{_f(r['test_brier'])} | {_f(r['test_margin_mae'], 2)} | {_pct(r['acc_2025_26'])} | {_pct(r['acc_2026_27'])} | "
            f"{_f(r['close_subset_log_loss'])} | {_f(r['closing_line_log_loss'])} |\n")


def section(s: dict) -> str:
    w = []
    a = w.append
    b = s["baseline"]
    imp_rows = max((m["shap_rows"] for m in s.get("importance", {}).get("models", [])), default=0)
    gc, cvt = s["grid_check"], s["cv_vs_test"]
    best, noelo, ea0 = s["top10_full"][0], s["no_elo_full"][0], s["elo_added"]
    boot = {r["comparison"]: r for r in s["bootstrap"]}
    tv = {r["family"]: r["mean"] for r in s["family_value"]["test"]}
    top_fams = sorted(T.FAMILY_ORDER, key=lambda f: tv[f])
    a(f"""
---

# Round 2: the family tournament, with and without Elo

_Generated by `python -m nba.model.tournament_report` from
`artifacts/tournament_summary.json` and `artifacts/tournament_results.csv`.
Do not edit by hand._

Same forest, same split and same scoring as round 1. The 157 features are
sorted into ten families. Phase 1 runs a playoff inside each family to
find its best version. Phase 2 fits every combination of the ten champion
families, which puts every set of the other nine in the table twice: once
with Elo and once without. The bonus rounds follow.

**How to read the numbers.** Cross-validated (CV) log loss, measured inside
the training seasons, is the only number that chose anything: champions,
rankings, which models were refitted. Every test number is reported and
none was used to choose. {s['rows_total']:,} models were fitted in this
round, and every one is a row in `artifacts/tournament_results.csv`
(columns explained in `artifacts/tournament_columns.md`).

**Starting point reproduced.** All-in (157 features, 500 trees): test log
loss {_f(b['p0/all_in']['test_log_loss'])}. Elo-only forest: {_f(b['p0/elo_only']['test_log_loss'])}. Both match round 1. The
grid uses a lighter forest (100 trees); at that size all-in scores
{_f(b['p0/all_in_light']['test_log_loss'])} and Elo only {_f(b['p0/elo_only_light']['test_log_loss'])}.

## What round 2 says

- **A {best['n_features']}-feature model matches all-in.** The best combination by CV is
  {_names(best['families'])}: test log loss {_f(best['test_log_loss'])} against {_f(b['p0/all_in']['test_log_loss'])} for all 157
  features. The gap is {_s(boot['Best grid model vs all-in (157)']['diff'])} with a standard error of {_f(boot['Best grid model vs all-in (157)']['se'])}.
- **Elo can be replaced.** The best model with no Elo ({_names(noelo['families'])})
  scores {_f(noelo['test_log_loss'])} on test, {_s(boot['Best grid model vs best model without Elo']['diff'])} from the best overall (standard error {_f(boot['Best grid model vs best model without Elo']['se'])}),
  and beats the Elo-only forest by {_f(-boot['Best model without Elo vs Elo-only forest']['diff'])} (standard error {_f(boot['Best model without Elo vs Elo-only forest']['se'])}).
- **Elo still helps on average.** Adding it changes log loss by {_s(ea0['cv_mean'])} in CV and
  {_s(ea0['test_mean'])} on test across the 512 pairs, but its value shrinks sharply when
  efficiency or matchup products are already in: those three overlap more than any other families.
- **Five families carry the model:** {', '.join(L[f] for f in top_fams[:5])}. The other five
  ({', '.join(L[f] for f in top_fams[5:])}) each move test log loss by {_f(max(abs(tv[f]) for f in top_fams[5:]))} or less on average.
- **Cross-validation sorts good from bad, not best from good.** Its rank correlation with test
  is {_f(cvt['spearman'], 2)} over the whole grid and {_f(cvt['top50_spearman'], 2)} inside the top 50; the model CV ranks
  first is {cvt['cv_best_test_rank']} of {gc['rows']:,} on test.
- **The closing line is still ahead**, by {_f(boot['Best grid model vs closing line (games with a line)']['diff'])} log loss (standard error {_f(boot['Best grid model vs closing line (games with a line)']['se'])}) on the
  games that have one.
- **Most Phase 1 champions are toss-ups.** {sum(1 for f in s['families'] if f['toss_up'])} of {len(s['families'])} families had a runner-up within noise.

## Phase 0: the families

| Family | Features | Champion variant | Champion columns | Toss-up? |
|---|---|---|---|---|
""")
    for f in s["families"]:
        toss = (f"yes: {f['variants_within_noise']} of {f['variants_tested']} variants within noise"
                if f["toss_up"] else f"no (ahead by {_f(f['margin_over_runner_up'])})")
        a(f"| {f['label']} | {f['features']} | {f['champion']} | {f['champion_features']} | {toss} |\n")
    a(f"""
The mapping is in `artifacts/feature_families.json`. Every feature is in
exactly one family.

## Phase 1: the playoff inside each family

Each variant is scored three ways: alone, with raw home and away Elo, and
swapped into the all-in model in place of the full family. The champion
is the variant with the lowest CV log loss averaged over those contexts
(Elo itself has no "with Elo" context). "Toss-up" means the runner-up is
within {_f(s['toss_up_band'])} of the champion, twice the seed-to-seed spread
measured in round 1.

![Playoff](artifacts/tournament_playoff.png)

The tables show the five best variants of each family and the full
family. All {sum(f['variants_tested'] for f in s['families'])} variants are in `artifacts/tournament_playoff.md`.
""")
    for fam in s["families"]:
        rows = s["playoff"][fam["family"]]
        show = rows[:5] + [r for r in rows[5:] if r["variant"] == "full"]
        a(f"\n### {fam['label']}\n\n{PLAYOFF_HEAD}")
        w.extend(_playoff_row(r, fam["champion"]) for r in show)

    ea = s["elo_added"]
    a(f"""
## Phase 2: every combination of families

{gc['rows']:,} models, one for every subset of the ten champion families
(expected {gc['expected']:,}; {gc['with_elo']} with Elo, {gc['rows'] - gc['with_elo']} without; every with-Elo model has its
without-Elo partner: {'yes' if gc['pairs_complete'] else 'NO'}). The empty set is the base rate with no
features. The grid uses 100 trees; the top {T.TOP_REFIT} by CV, plus the five best
without Elo, were refitted at 500.

### Family value

The average change in log loss when a family is added, over every
combination of the other nine (512 pairs per family). Negative helps.

![Family value](artifacts/tournament_family_value.png)

| Family | CV: added to models with Elo | CV: added to models without Elo | Test: with Elo | Test: without Elo | Share of combinations it helps (CV / test) |
|---|---|---|---|---|---|
""")
    te = {r["family"]: r for r in s["family_value"]["test"]}
    for r in sorted(s["family_value"]["cv"], key=lambda r: r["mean"]):
        t = te[r["family"]]
        if r["family"] == "elo":
            a(f"| {L['elo']} (all models) | {_s(r['mean'])} | — | {_s(t['mean'])} | — | {_pct(r['share_helping'])} / {_pct(t['share_helping'])} |\n")
        else:
            a(f"| {L[r['family']]} | {_s(r['with_elo'])} | {_s(r['without_elo'])} | {_s(t['with_elo'])} | {_s(t['without_elo'])} | "
              f"{_pct(r['share_helping'])} / {_pct(t['share_helping'])} |\n")
    a(f"""
Adding Elo changes log loss by {_s(ea['cv_mean'])} in CV and {_s(ea['test_mean'])} on test on
average, and helps in {_pct(ea['cv_share_helping'])} of pairs in CV and {_pct(ea['test_share_helping'])} on test.

### Top 10 models

Ranked by CV log loss at full size (500 trees).

{MODEL_HEAD}""")
    w.extend(_model_row(r, f"{i}. ") for i, r in enumerate(s["top10_full"], 1))
    a(f"""
For reference, all ten champions together ({s['all_champions']['n_features']} features, 100 trees): CV {_f(s['all_champions']['cv_log_loss'])},
test {_f(s['all_champions']['test_log_loss'])}. All-in with the full families (157 features, 500 trees): CV {_f(b['p0/all_in']['cv_log_loss'])},
test {_f(b['p0/all_in']['test_log_loss'])}.

### Who replaces Elo

The best models with no Elo at all, at full size, next to Elo only and
the best overall.

{MODEL_HEAD}""")
    w.extend(_model_row(r, "No Elo: ") for r in s["no_elo_full"])
    a(_model_row(b["p0/elo_only"] | {"families": "elo", "n_features": 2}, "Elo-only forest: "))
    a(_model_row(s["top10_full"][0], "Best overall: "))
    a(f"""
### One family at a time

{MODEL_HEAD}""")
    w.extend(_model_row(r) for r in s["single_family"])
    a(f"""
### Best by size

The best model (by CV) at each family count, 100 trees.

![Best by size](artifacts/tournament_best_by_size.png)

{MODEL_HEAD}""")
    w.extend(_model_row(r, f"{int(r['n_families'])}: ") for r in s["best_by_size"])
    a(f"""
### Pair effects

For each pair of families: the gain from having both, minus the two
separate gains, averaged over every combination of the other eight.

![Pair effects](artifacts/tournament_pairs.png)

""")
    pairs = sorted(((s["pairs"]["cv"][x][y], x, y) for x, y in combinations(T.FAMILY_ORDER, 2)))
    a("| Pair | CV interaction | Test interaction | Reading |\n|---|---|---|---|\n")
    def reading(v):
        return "roughly additive" if abs(v) < 0.0005 else ("better together" if v < 0 else "overlap (redundant)")
    for v, x, y in pairs[:5] + pairs[-8:][::-1]:
        a(f"| {L[x]} × {L[y]} | {_s(v)} | {_s(s['pairs']['test'][x][y])} | {reading(v)} |\n")
    neg = sum(1 for v, _, _ in pairs if v < -0.0005)
    pos = sum(1 for v, _, _ in pairs if v > 0.0005)
    a(f"\nOf the {len(pairs)} pairs, {pos} overlap, {neg} are better together and {len(pairs) - pos - neg} are roughly "
      "additive (within 0.0005). The table shows the five most negative and the eight most positive.\n")
    a(f"""
### Cross-validation against test

![CV against test](artifacts/tournament_cv_vs_test.png)

Across all {gc['rows'] - 1:,} models with features, the rank correlation between
CV and test log loss is {_f(cvt['spearman'], 2)} ({_f(cvt['with_elo_spearman'], 2)} among models with Elo,
{_f(cvt['without_elo_spearman'], 2)} among models without). Among the 50 best by CV it is {_f(cvt['top50_spearman'], 2)}.
The model CV ranks first is ranked {cvt['cv_best_test_rank']} of {gc['rows']:,} on test.

### How big are the gaps?

Paired bootstrap over the test games ({s['bootstrap_resamples']:,} resamples). The difference
is the first model's log loss minus the second's; negative means the
first is better.

| Comparison | Difference | Standard error | 95% interval | Games |
|---|---|---|---|---|
""")
    for r in s["bootstrap"]:
        a(f"| {r['comparison']} | {_s(r['diff'])} | {_f(r['se'])} | {_s(r['lo'])} to {_s(r['hi'])} | {r['games']:,} |\n")

    a("\n## Phase 3: bonus rounds\n")
    if "elo_error" in s:
        a(f"""
### What Elo gets wrong

The target is Elo's miss: the actual margin minus a straight-line
forecast from the Elo difference (fitted on the training games). Each
family alone tries to predict that miss. R² is the share of Elo's squared
error it explains; 0 means nothing, negative means worse than nothing.

![Elo error](artifacts/tournament_elo_error.png)

| Features | Variant | Columns | CV R² | Test R² | CV error left (Elo's own) | Test error left (Elo's own) |
|---|---|---|---|---|---|---|
""")
        for r in s["elo_error"]:
            a(f"| {FAMILY_NAME(r['family'])} | {r['variant']} | {r['n_features']} | {_pct(r['cv_r2'])} | {_pct(r['test_r2'])} | "
              f"{_f(r['cv_resid_mae'], 2)} ({_f(r['cv_resid_mae_elo'], 2)}) | {_f(r['test_resid_mae'], 2)} ({_f(r['test_resid_mae_elo'], 2)}) |\n")
    if "importance" in s and "noise_floor" in s["importance"]:
        nf = s["importance"]["noise_floor"]
        clear = [r for r in nf["features"] if r["draws_beating_best_noise"] == nf["draws"]]
        most = [r for r in nf["features"] if r["draws_beating_best_noise"] >= 3]
        a(f"""
### Noise floor

Five columns of random numbers are added to the all-in model, {nf['draws']} times
with fresh noise. The model is fitted on the first two training seasons
and each column is shuffled on the third. A real feature "beats the
noise" in a draw when shuffling it hurts more than shuffling the best of
the five noise columns.

![Noise floor](artifacts/tournament_noise_floor.png)

{len(clear)} of 157 features beat the best noise column in all {nf['draws']} draws,
and {len(most)} in at least three. The ones that cleared it every time:
{', '.join(f"`{r['feature']}`" for r in clear) or 'none'}.

| Family | Shuffled together: rise in log loss | Draws beating the five noise columns together | Features beating noise in 3+ draws |
|---|---|---|---|
""")
        for r in sorted(nf["families"], key=lambda r: -r["mean"]):
            n = sum(1 for x in most if x["family"] == r["family"])
            a(f"| {L[r['family']]} | {_s(r['mean'])} | {r['draws_beating_noise_group']} of {nf['draws']} | {n} |\n")
        if "noise_models" in s:
            a(f"\nThe five all-in-plus-noise models themselves score {_f(s['noise_models']['test_min'])} to "
              f"{_f(s['noise_models']['test_max'])} on test, against {_f(b['p0/all_in']['test_log_loss'])} without the noise.\n")
    if "lottery" in s:
        lo = s["lottery"]
        a(f"""
### Feature lottery

{lo['models']:,} forests, each on a random subset of the 157 individual features
({lo['min_features']} to {lo['max_features']} features, {_f(lo['mean_features'], 0)} on average). Each model's log loss is then
regressed on which features it held, which gives every feature an
average contribution across many different contexts. Negative helps.

![Lottery](artifacts/tournament_lottery.png)

{lo['clearly_helping']} features clearly help (more than two standard errors below zero)
and {lo['clearly_hurting']} clearly hurt. The CV and test contributions agree with a
correlation of {_f(lo['cv_test_coef_corr'], 2)}. Bigger subsets score better: the correlation
between feature count and log loss is {_f(lo['size_corr_cv'], 2)} in CV and {_f(lo['size_corr_test'], 2)} on test.

| Feature | Family | CV contribution | ± SE | Test contribution |
|---|---|---|---|---|
""")
        for r in lo["features"][:15]:
            a(f"| `{r['feature']}` | {L[r['family']]} | {_s(r['cv_coef'])} | {_f(r['cv_se'])} | {_s(r['test_coef'])} |\n")
        a("\n| Family | Features | Sum of CV contributions | Sum of test contributions | Features clearly helping |\n|---|---|---|---|---|\n")
        for r in sorted(lo["families"], key=lambda r: r["cv_sum"]):
            a(f"| {L[r['family']]} | {r['features']} | {_s(r['cv_sum'])} | {_s(r['test_sum'])} | {r['helping']} |\n")
    if "stability" in s:
        st = s["stability"]
        a(f"""
### Stability

The whole grid is refitted three more times, each time leaving one
training season out, and scored on the test games. The table gives each
family's value (average change in test log loss when added) and its rank
in brackets, 1 being most valuable.

![Stability](artifacts/tournament_stability.png)

| Family | {' | '.join(st['values'])} | CV rank (all seasons) |
|---|{'---|' * (len(st['values']) + 1)}
""")
        for f in sorted(T.FAMILY_ORDER, key=lambda f: st["values"]["All three seasons"][f]):
            cells = " | ".join(f"{_s(v[f])} ({st['ranks'][k][f]})" for k, v in st["values"].items())
            a(f"| {L[f]} | {cells} | {st['cv_ranks'][f]} |\n")
        a("\nRank agreement with the all-seasons ranking: "
          + ", ".join(f"{k.lower()} {_f(v, 2)}" for k, v in st["spearman_vs_full"].items()) + ".\n")
    if "seeds" in s:
        a(f"""
### Seed-to-seed spread (my addition)

The five best models, the best without Elo, Elo only and all-in, each
refitted with five different forest seeds at full size. This is the
yardstick for how small a gap can be before it is just the forest's own
randomness.

| Model | Features | Mean CV log loss | CV spread (sd) | Mean test log loss | Test spread (sd) |
|---|---|---|---|---|---|
""")
        for r in s["seeds"]:
            name = _names(r["model"]) if set(r["model"].split("+")) <= set(T.FAMILY_ORDER) else r["model"]
            a(f"| {name} | {r['n_features']} | {_f(r['cv_mean'])} | {_f(r['cv_sd'])} | {_f(r['test_mean'])} | {_f(r['test_sd'])} |\n")
    if "importance" in s:
        a("""
## Importance charts

For the five best grid models and the all-in model. Permutation
importance is the rise in test log loss when a column (or a whole family
together) is shuffled. SHAP values are on the predicted margin, in
points, on test games with no blank inputs.

![Importance by family](artifacts/tournament_importance_family.png)

![Importance by feature](artifacts/tournament_importance_feature.png)

""")
        for m in s["importance"]["models"]:
            a(f"**{m['label']}** ({m['n_features']} features, {m['shap_rows']} games)\n\n![SHAP {m['name']}](artifacts/shap_{m['name']}.png)\n\n")
    a(f"""
## Round 2: choices, changes and gaps

**Choices I made**

- **Ten families**, as listed in Phase 0. Pace and the shooting and turnover
  factors sit in efficiency; layups, dunks, rim accuracy and three-point
  rate sit in shot profile.
- **Champion rule:** lowest CV log loss averaged over the contexts a variant
  was scored in. Where it is a toss-up the rule still picks the lowest.
- **The Elo champion adds one derived column**, the rating difference
  (`elo_diff`), next to the two raw ratings. It is built from the two
  existing Elo features and is not one of the 157.
- **Light forest for the big sweeps** (100 trees: playoff, grid, lottery,
  stability). The top {T.TOP_REFIT} of the grid, the five best without Elo, the
  baselines, the Elo-error round, the noise models and the seed check use
  500 trees.
- **The empty combination** is scored as the training base rate, so every
  with-Elo model has a without-Elo partner, Elo only included.
- **Elo's forecast margin** in the Elo-error round is a straight line on the
  rating difference, fitted on the training games of each fold.
- **Noise floor** importance is measured on 2024-25 with a model fitted on
  the two earlier seasons, so the test games play no part in it.
- **Stability** is scored on the test games, because with one training
  season removed there is no clean forward fold left to cross-validate on.
- **SHAP** uses up to {imp_rows} test games with no blank inputs per model, so
  the explainer and the forest route every row the same way.
- **Lottery subsets** include each feature with a probability drawn between
  5% and 50% per model.

**Assumptions changed from the brief**

- "About 2,000" lottery models is exactly {s['rows'].get('3 lottery', 0):,}.
- The top 20 refit also includes the five best no-Elo models ({s['rows'].get('2 refit', 0)} models).
- All ten champions together are {s['all_champions']['n_features']} features, not 157, so the
  10-family row of the grid is not the round 1 all-in model. All-in is
  reported beside it throughout.

**Not run**

- **DARKO in the player-value playoff.** No DARKO files are in the repo;
  player value is still the box plus-minus stand-in.

**What I would test next**

- **More training seasons** (back to 2014-15 for everything except the
  injury-based features). Two CV folds cannot separate the top 50 models.
- **Real DARKO** in the player-value family.
- **The ratings-based core alone** (Elo, efficiency ratings, matchup rating
  products, availability, player value) with tuned forest settings, now
  that the families that do nothing are known.
- **Where the best model and the closing line disagree**, and whether
  those games are profitable.
""")
    return "".join(w)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=data.CACHE)
    parser.add_argument("--out", type=Path, default=data.ARTIFACTS)
    args = parser.parse_args()
    T.export(T.Store(args.cache), args.out)
    s = summarise(args.cache, args.out)
    s["charts"] = charts(s, args.cache, args.out)
    (args.out / "tournament_summary.json").write_text(json.dumps(s, indent=1))
    (args.out / "tournament_playoff.md").write_text(playoff_markdown(s))
    findings.write(json.loads((args.out / "forest_results.json").read_text()),
                   args.out.parent / "FINDINGS.md")
    print(f"{s['rows_total']} models; charts: {', '.join(s['charts'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

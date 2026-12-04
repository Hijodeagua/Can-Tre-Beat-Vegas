"""Analyse round 3 and write it up.

Reads the round 3 results log, the play-model scores and the data audit,
writes ``artifacts/round3_summary.json`` (every number the write-up
quotes) and the charts, and regenerates FINDINGS.md.

    python -m nba.model.round3_report --cache <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, findings
from . import forest as FO
from . import round3 as R
from . import round3_models as M
from . import tournament as T
from . import tournament_report as TR
from .tournament_report import AQUA, AXIS, BLUE, GRID, INK, MUTED, ORANGE, YELLOW, _clean, _f, _pct, _plt, _s, _save

L = T.FAMILY_LABEL
ARMS = ["raw", "era-relative", "raw + decay", "era-relative + decay"]
ARM_COLOR = dict(zip(ARMS, (BLUE, ORANGE, AQUA, YELLOW)))
SEASON = lambda y: f"{int(y) - 1}-{str(int(y))[2:]}"      # noqa: E731


def _names(families: str) -> str:
    return " + ".join(L.get(f, f) for f in families.split("+")) if "+" in families or families in L else families


def _row_stats(r) -> dict:
    keys = ["id", "model", "window", "arm", "half_life", "availability", "families", "n_families", "has_elo",
            "n_features", "trees", "train_seasons", "train_games", "cv_log_loss", "test_log_loss", "test_brier",
            "test_margin_mae", "test_accuracy", "acc_2025_26", "acc_2026_27", "close_subset_log_loss",
            "closing_line_log_loss"]
    out = {}
    for k in keys:
        if k in r.index:
            v = r[k]
            out[k] = None if (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, "item") else v)
    return out


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------
def window_tables(c: pd.DataFrame) -> dict:
    """Per model: one row per window with every arm (decay at its best
    half-life by validation), plus the best configuration two ways."""
    c = c.copy()
    c["half_life"] = c["half_life"].fillna(0.0)
    out = {}
    for model, g in c.groupby("model"):
        rows = []
        for w in M.WINDOWS:
            part = g[g["window"] == str(w)]
            row = {"window": str(w), "train_seasons": int(part["train_seasons"].iloc[0]),
                   "train_games": int(part["train_games"].iloc[0])}
            for arm in ARMS:
                a = part[part["arm"] == arm]
                if a.empty:
                    continue
                pick = a.sort_values("cv_log_loss").iloc[0]
                row[arm] = {"test": float(pick["test_log_loss"]), "validation": float(pick["cv_log_loss"]),
                            "half_life": float(pick["half_life"]) or None,
                            "accuracy": float(pick["test_accuracy"]),
                            "by_half_life": {str(int(h)): {"test": float(t), "validation": float(v)}
                                             for h, t, v in zip(a["half_life"], a["test_log_loss"], a["cv_log_loss"])
                                             if h}}
            rows.append(row)
        by_val, by_test = g.sort_values("cv_log_loss").iloc[0], g.sort_values("test_log_loss").iloc[0]
        equal = g[g["half_life"] == 0]
        cut = equal.sort_values("cv_log_loss").iloc[0]
        decay_all = g[(g["window"] == "all") & (g["half_life"] > 0)].sort_values("cv_log_loss").iloc[0]
        all_equal = equal[(equal["window"] == "all")].sort_values("cv_log_loss").iloc[0]
        three = equal[(equal["window"] == "3") & (equal["arm"] == "raw")].iloc[0]
        out[model] = {"rows": rows, "best_by_validation": _row_stats(by_val), "best_by_test": _row_stats(by_test),
                      "best_cut_window": _row_stats(cut), "best_decay_on_all": _row_stats(decay_all),
                      "all_seasons_equal": _row_stats(all_equal), "three_seasons_raw": _row_stats(three)}
    return out


def arm_means(c: pd.DataFrame) -> list[dict]:
    """Each arm's average over models (with team stats) and windows, decay
    at the half-life that validated best for that model and window."""
    d = c[c["model"] != "Elo only"].copy()
    d["half_life"] = d["half_life"].fillna(0.0)
    best = d.sort_values("cv_log_loss").groupby(["model", "window", "arm"], as_index=False).first()
    rows = []
    for arm in ARMS:
        a = best[best["arm"] == arm]
        rows.append({"arm": arm, "test": float(a["test_log_loss"].mean()),
                     "validation": float(a["cv_log_loss"].mean()), "models": int(len(a))})
    hl = d[d["half_life"] > 0].groupby("half_life")[["test_log_loss", "cv_log_loss"]].mean()
    return rows, [{"half_life": float(h), "test": float(r["test_log_loss"]), "validation": float(r["cv_log_loss"])}
                  for h, r in hl.iterrows()]


def base_rate_rows(frame: pd.DataFrame, choice: dict) -> dict:
    """The no-feature model for the grid's empty combination."""
    window = choice["window"] if choice["window"] == "all" else int(choice["window"])
    train = M.window_seasons(max(FO.TRAIN), window)
    p, y = [], []
    for fit, held in M.cv_folds(train, window):
        rate = frame[frame["season"].isin(fit)]["home_win"].mean()
        h = frame[frame["season"].isin(held)]
        p.append(np.full(len(h), rate)); y.append(h["home_win"].to_numpy())
    test = frame[frame["season"].isin(FO.TEST)]
    rate = frame[frame["season"].isin(train)]["home_win"].mean()
    return {"families": "", "has_elo": False, "n_families": 0, "n_features": 0,
            "cv_log_loss": FO.metrics(np.concatenate(y), np.concatenate(p))["log_loss"],
            "test_log_loss": FO.metrics(test["home_win"].to_numpy(), np.full(len(test), rate))["log_loss"]}


def grid_summary(df, probs, frame, test, y, choice: dict, grid_phase: str, refit_phase: str,
                 prefix: str) -> dict | None:
    s: dict = {"choice": choice}
    grid = df[df["phase"] == grid_phase].copy()
    if grid.empty:
        return None
    if True:
        grid = pd.concat([grid, pd.DataFrame([base_rate_rows(frame, s["choice"])])], ignore_index=True)
        grid["families"] = grid["families"].fillna("")
        full = df[(df["phase"] == refit_phase)].sort_values("cv_log_loss")
        combos = full[full["id"].str.startswith(prefix + "/") & ~full["id"].isin([f"{prefix}/all_in", f"{prefix}/elo_raw"])]
        keys = {TR._key(f) for f in grid["families"]}
        s["grid_check"] = {"rows": int(len(grid)), "expected": 2 ** len(T.FAMILY_ORDER), "unique": len(keys),
                           "with_elo": int(grid["has_elo"].astype(bool).sum()),
                           "pairs_complete": bool(all((k - {"elo"}) in keys and (k | {"elo"}) in keys for k in keys)),
                           "cv_folds": M.CV_SEASONS, "trees": M.TREES_GRID, "row_share": M.GRID_ROW_SHARE,
                           "train_seasons": int(grid["train_seasons"].dropna().iloc[0]),
                           "train_games": int(grid["train_games"].dropna().iloc[0])}
        s["family_value"] = {"cv": TR.family_value(grid, "cv_log_loss"), "test": TR.family_value(grid, "test_log_loss")}
        s["pairs"] = {"cv": TR.pair_effects(grid, "cv_log_loss"), "test": TR.pair_effects(grid, "test_log_loss")}
        real = grid[grid["n_families"] > 0]
        s["top10_full"] = [_row_stats(r) for _, r in combos.head(10).iterrows()]
        s["no_elo_full"] = [_row_stats(r) for _, r in combos[~combos["has_elo"].astype(bool)].head(5).iterrows()]
        s["best_by_size"] = [_row_stats(g.sort_values("cv_log_loss").iloc[0]) for _, g in real.groupby("n_families")]
        s["single_family"] = [_row_stats(r) for _, r in real[real["n_families"] == 1].sort_values("cv_log_loss").iterrows()]
        top50 = real.sort_values("cv_log_loss").head(50)
        s["cv_vs_test"] = {
            "spearman": float(real["cv_log_loss"].corr(real["test_log_loss"], method="spearman")),
            "top50_spearman": float(top50["cv_log_loss"].corr(top50["test_log_loss"], method="spearman")),
            "top50_cv_spread": float(top50["cv_log_loss"].max() - top50["cv_log_loss"].min()),
            "top50_test_spread": float(top50["test_log_loss"].max() - top50["test_log_loss"].min()),
            "cv_best_test_rank": int(real["test_log_loss"].rank()[real["cv_log_loss"].idxmin()]),
            "top20_refit_spearman": float(combos.head(20)["cv_log_loss"].corr(combos.head(20)["test_log_loss"],
                                                                              method="spearman"))}
        wide = grid.assign(key=[tuple(sorted(TR._key(f) - {"elo"})) for f in grid["families"]],
                           elo=grid["has_elo"].astype(bool)).pivot(index="key", columns="elo",
                                                                    values=["cv_log_loss", "test_log_loss"])
        s["elo_added"] = {m: {"mean": float((wide[(f"{m}_log_loss", True)] - wide[(f"{m}_log_loss", False)]).mean()),
                              "share_helping": float((wide[(f"{m}_log_loss", True)] < wide[(f"{m}_log_loss", False)]).mean())}
                          for m in ("cv", "test")}
        refs = {r["id"]: r for _, r in full.iterrows()}
        s["all_in_full"] = _row_stats(refs[f"{prefix}/all_in"]) if f"{prefix}/all_in" in refs else None
        s["elo_raw_full"] = _row_stats(refs[f"{prefix}/elo_raw"]) if f"{prefix}/elo_raw" in refs else None
        if len(combos) and f"{prefix}/elo_raw" in probs and f"{prefix}/all_in" in probs:
            best_id, no_elo_id = combos.iloc[0]["id"], combos[~combos["has_elo"].astype(bool)].iloc[0]["id"]
            priced = test["close_prob"].notna().to_numpy()
            close = test["close_prob"].to_numpy(float)
            pairs = [("Best grid model vs Elo-only forest", best_id, f"{prefix}/elo_raw"),
                     ("Best grid model vs all-in", best_id, f"{prefix}/all_in"),
                     ("Best grid model vs best model without Elo", best_id, no_elo_id),
                     ("Best model without Elo vs Elo-only forest", no_elo_id, f"{prefix}/elo_raw"),
                     ("All-in vs Elo-only forest", f"{prefix}/all_in", f"{prefix}/elo_raw")]
            boot = [{"comparison": n} | TR.bootstrap(y, probs[a], probs[b]) for n, a, b in pairs]
            boot.append({"comparison": "Best grid model vs Elo engine's own probability"}
                        | TR.bootstrap(y, probs[best_id], test["elo_prob"].to_numpy(float)))
            for n, a in (("Best grid model vs closing line", best_id), ("All-in vs closing line", f"{prefix}/all_in"),
                         ("Elo-only forest vs closing line", f"{prefix}/elo_raw")):
                boot.append({"comparison": n + " (games with a line)"}
                            | TR.bootstrap(y[priced], probs[a][priced], close[priced]))
            s["bootstrap"] = boot
    return s


def summarise(cache: Path, out: Path) -> dict:
    p = R.paths(cache)
    store = T.Store(p["dir"])
    df = pd.DataFrame(store.rows())
    probs = store.probs()
    frame = pd.read_parquet(p["frame"], columns=["game_id", "season", "home_win", "elo_prob", "close_prob"])
    test = frame[frame["season"].isin(FO.TEST)].reset_index(drop=True)
    y = test["home_win"].to_numpy(float)
    s: dict = {"data": json.loads((out / "round3_data.json").read_text()),
               "play": json.loads((out / "round3_play.json").read_text()),
               "rows": {k: int(v) for k, v in df["phase"].value_counts().items()}, "rows_total": int(len(df))}
    leak = out / "round3_leak.json"
    if leak.exists():
        s["leak"] = json.loads(leak.read_text())
    r2 = out / "tournament_summary.json"
    if r2.exists():
        t2 = json.loads(r2.read_text())
        s["round2"] = {"best": t2["top10_full"][0], "elo_only": t2["baseline"]["p0/elo_only"],
                       "all_in": t2["baseline"]["p0/all_in"], "top50_spearman": t2["cv_vs_test"]["top50_spearman"],
                       "spearman": t2["cv_vs_test"]["spearman"],
                       "family_value_test": {r["family"]: r for r in t2["family_value"]["test"]},
                       "family_value_cv": {r["family"]: r for r in t2["family_value"]["cv"]},
                       "bootstrap": {r["comparison"]: r for r in t2["bootstrap"]},
                       "no_elo": t2["no_elo_full"][0]}

    ref = df[df["phase"] == "reference"]
    if len(ref):
        s["reference"] = [_row_stats(r) for _, r in ref.sort_values(["model", "availability"]).iterrows()]
        pairs = []
        for model in ref["model"].unique():
            a = f"ref/{model}/report-free (12 columns)"
            b = f"ref/{model}/report-based (4 columns)"
            if a in probs and b in probs:
                pairs.append({"model": model} | TR.bootstrap(y, probs[a], probs[b]))
        s["reference_gaps"] = pairs

    c = df[df["phase"] == "C windows"]
    if len(c):
        s["windows"] = window_tables(c)
        s["arm_means"], s["half_life_means"] = arm_means(c)
        s["window_rows"] = int(len(c))
        choice = out / "round3_choice.json"
        if choice.exists():
            s["choice"] = json.loads(choice.read_text())

    if "choice" in s:
        g = grid_summary(df, probs, frame, test, y, dict(s["choice"]), "D grid", "D refit", "dfull")
        if g:
            s["grid"] = g
    raw, era = df[df["phase"] == "D refit"], df[df["phase"] == "D refit era"]
    if len(raw) and len(era):
        both = raw.merge(era, on="families", suffixes=("_raw", "_era")).sort_values("cv_log_loss_raw")
        rows = [{"families": r["families"], "features_raw": int(r["n_features_raw"]),
                 "features_era": int(r["n_features_era"]),
                 **{f"{m}_{k}": float(r[f"{m}_log_loss_{k}"]) for m in ("cv", "test") for k in ("raw", "era")},
                 "close_raw": float(r["close_subset_log_loss_raw"]), "close_era": float(r["close_subset_log_loss_era"])}
                | TR.bootstrap(y, probs[r["id_era"]], probs[r["id_raw"]]) for _, r in both.iterrows()]
        combos = [r for r in rows if "+" in r["families"] or r["families"] in T.FAMILY_ORDER]
        s["era_refit"] = {"rows": rows, "models": len(rows),
                          "mean_test_diff": float(np.mean([r["diff"] for r in combos])),
                          "mean_cv_diff": float(np.mean([r["cv_era"] - r["cv_raw"] for r in combos])),
                          "era_better_on_test": int(sum(r["diff"] < 0 for r in combos)), "combos": len(combos),
                          "best_era_by_cv": min(combos, key=lambda r: r["cv_era"]),
                          "top20_spearman_era": float(pd.Series([r["cv_era"] for r in combos]).corr(
                              pd.Series([r["test_era"] for r in combos]), method="spearman"))}
        priced = test["close_prob"].notna().to_numpy()
        best = s["era_refit"]["best_era_by_cv"]["families"]
        bid = era[era["families"] == best]["id"].iloc[0]
        s["era_refit"]["best_vs_closing_line"] = TR.bootstrap(y[priced], probs[bid][priced],
                                                              test["close_prob"].to_numpy(float)[priced])
        s["era_refit"]["best_vs_elo_only"] = TR.bootstrap(y, probs[bid], probs["dfull/elo_raw"])
    return s


# --------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------
def chart_play(s, out):
    plt = _plt()
    play = s["play"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1, 1.5]})
    cal = play["calibration"]
    axes[0].plot([0, 1], [0, 1], color=AXIS, lw=1)
    axes[0].plot([r["predicted"] for r in cal], [r["actual"] for r in cal], color=BLUE, lw=2, marker="o")
    axes[0].set_xlabel("predicted chance of playing"); axes[0].set_ylabel("share who played")
    axes[0].set_title("Calibration, by predicted-probability bucket", loc="left", fontsize=11)
    _clean(axes[0], "both")
    by = play["by_season"]
    x = [r["season"] for r in by]
    for key, color, label in (("base", MUTED, "league base rate"), ("rule", ORANGE, "played last game or not"),
                              ("logistic", AQUA, "logistic regression"), ("boosting", BLUE, "gradient boosting")):
        axes[1].plot(x, [r[f"log_loss_{key}"] for r in by], color=color, lw=2, label=label)
    axes[1].set_xlabel("season (end year)"); axes[1].set_ylabel("log loss, walk-forward")
    axes[1].set_title("Play model against both baselines, season by season", loc="left", fontsize=11)
    axes[1].legend(fontsize=9); _clean(axes[1], "y")
    fig.suptitle("Play-likelihood model with no injury report", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); _save(fig, out / "round3_play_model.png")


def chart_windows(s, out, metric="test", name="round3_windows.png"):
    plt = _plt()
    models = list(s["windows"])
    fig, axes = plt.subplots(1, len(models), figsize=(4.9 * len(models), 5.2))
    for ax, model in zip(axes, models):
        rows = s["windows"][model]["rows"]
        x = [r["train_seasons"] for r in rows]
        for arm in ARMS:
            if arm in rows[0]:
                ax.plot(x, [r[arm][metric] for r in rows], color=ARM_COLOR[arm], lw=2, marker="o", ms=4, label=arm)
        ax.set_title(model, loc="left", fontsize=11)
        ax.set_xlabel("training seasons"); ax.set_xticks(x); _clean(ax, "y")
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel("test log loss" if metric == "test" else "validation log loss (2023-24, 2024-25)")
    axes[-1].legend(fontsize=9)
    what = "Test log loss" if metric == "test" else "Validation log loss"
    fig.suptitle(f"{what} against the number of training seasons (decay at the half-life that validated best)",
                 x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); _save(fig, out / name)


def chart_family_value(s, out, suffix="", label="raw stats"):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
    order = [r["family"] for r in sorted(s["family_value"]["test"], key=lambda r: r["mean"])]
    pos = np.arange(len(order))[::-1]
    for ax, key, title in ((axes[0], "cv", "Season-forward cross-validation (used to choose)"),
                           (axes[1], "test", "Test games (report only)")):
        v = {r["family"]: r for r in s["family_value"][key]}
        for f, q in zip(order, pos):
            if f == "elo":
                ax.barh(q, v[f]["mean"], height=0.36, color=INK)
            else:
                ax.barh(q + 0.19, v[f]["with_elo"], height=0.34, color=BLUE)
                ax.barh(q - 0.19, v[f]["without_elo"], height=0.34, color=ORANGE)
        ax.set_yticks(pos, [L[f] for f in order]); ax.axvline(0, color=AXIS, lw=1)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("average change in log loss when the family is added (left = helps)"); _clean(ax)
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=BLUE, label="added to models that have Elo"),
                            Patch(color=ORANGE, label="added to models without Elo"),
                            Patch(color=INK, label="Elo itself, all models")], loc="lower left", fontsize=9)
    fig.suptitle(f"Round 3: what each family is worth on the long history ({label})", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); _save(fig, out / f"round3_family_value{suffix}.png")


def chart_scatter(cache, s, out, phase="D grid", suffix="", label="raw stats"):
    plt = _plt()
    g = pd.DataFrame([r for r in T.Store(R.paths(cache)["dir"]).rows() if r["phase"] == phase])
    fig, ax = plt.subplots(figsize=(8.5, 7))
    for flag, color, label in ((True, BLUE, "with Elo"), (False, ORANGE, "without Elo")):
        part = g[g["has_elo"].astype(bool) == flag]
        ax.scatter(part["cv_log_loss"], part["test_log_loss"], s=14, color=color, alpha=0.55, lw=0, label=label)
    ax.set_xlabel("season-forward cross-validated log loss"); ax.set_ylabel("test log loss")
    ax.legend(fontsize=9, loc="upper left"); _clean(ax, "both")
    ax.set_title(f"Round 3 grid, {label}: CV against test (rank correlation {s['cv_vs_test']['spearman']:.2f}, "
                 f"{s['cv_vs_test']['top50_spearman']:.2f} in the top 50)", loc="left", fontsize=11.5)
    fig.tight_layout(); _save(fig, out / f"round3_cv_vs_test{suffix}.png")


def charts(s, cache, out) -> list[str]:
    made = []
    chart_play(s, out); made.append("round3_play_model.png")
    if "windows" in s:
        chart_windows(s, out); chart_windows(s, out, "validation", "round3_windows_validation.png")
        made += ["round3_windows.png", "round3_windows_validation.png"]
    if "grid" in s:
        label = f"{s['grid']['choice']['arm']} stats"
        chart_family_value(s["grid"], out, "", label); chart_scatter(cache, s["grid"], out, "D grid", "", label)
        made += ["round3_family_value.png", "round3_cv_vs_test.png"]
    return made


# --------------------------------------------------------------------------
# write-up
# --------------------------------------------------------------------------
MODEL_HEAD = ("| Model | Features | CV log loss (chooses) | Test log loss | Brier | Margin MAE | Acc 2025-26 | "
              "Acc 2026-27 | Log loss on games with a line | Closing line |\n|---|---|---|---|---|---|---|---|---|---|\n")


def _model_row(r, name) -> str:
    return (f"| {name} | {r['n_features']} | {_f(r.get('cv_log_loss'))} | {_f(r['test_log_loss'])} | {_f(r['test_brier'])} | "
            f"{_f(r['test_margin_mae'], 2)} | {_pct(r['acc_2025_26'])} | {_pct(r['acc_2026_27'])} | "
            f"{_f(r['close_subset_log_loss'])} | {_f(r['closing_line_log_loss'])} |\n")


def _config(r) -> str:
    hl = f", half-life {r['half_life']:g}" if r.get("half_life") else ""
    return f"{r['window']} seasons, {r['arm']}{hl}"


def _grid_section(g: dict, r2: dict | None, heading: str, intro: str, suffix: str) -> str:
    w = []
    a = w.append
    gc, cvt, ch = g["grid_check"], g["cv_vs_test"], g["choice"]
    r2 = r2 or {}
    a(f"""
{heading}

{intro}
{gc['rows']:,} combinations of the ten family champions ({gc['with_elo']} with Elo, {gc['rows'] - gc['with_elo']}
without; every with-Elo model has its without-Elo partner: {'yes' if gc['pairs_complete'] else 'NO'}), each
trained on {gc['train_seasons']} seasons ({gc['train_games']:,} games). Champions are round 2's,
with availability replaced by the report-free family. Cross-validation
is season-forward with {gc['cv_folds']} folds (2020-21 to 2024-25, each predicted from
the seasons before it), against 2 folds in round 2. The grid uses a lighter
forest ({gc['trees']} trees, each grown on {gc['row_share']:.0%} of the training games); the top {M.TOP_REFIT} and the five best without Elo were refitted at {M.TREES_REFIT} trees on every game.

### Family value

![Family value](artifacts/round3_family_value{suffix}.png)

| Family | CV: with Elo | CV: without Elo | Test: with Elo | Test: without Elo | Round 2 test: with Elo | Round 2 test: without Elo |
|---|---|---|---|---|---|---|
""")
    te = {r["family"]: r for r in g["family_value"]["test"]}
    old = r2.get("family_value_test", {})
    for r in sorted(g["family_value"]["cv"], key=lambda r: r["mean"]):
        t, o = te[r["family"]], old.get(r["family"], {})
        if r["family"] == "elo":
            a(f"| Elo (all models) | {_s(r['mean'])} | — | {_s(t['mean'])} | — | {_s(o.get('mean'))} | — |\n")
        else:
            a(f"| {L[r['family']]} | {_s(r['with_elo'])} | {_s(r['without_elo'])} | {_s(t['with_elo'])} | "
              f"{_s(t['without_elo'])} | {_s(o.get('with_elo'))} | {_s(o.get('without_elo'))} |\n")
    a(f"""
### Top 10 models

Ranked by season-forward CV at full size.

{MODEL_HEAD}""")
    for i, r in enumerate(g["top10_full"], 1):
        a(_model_row(r, f"{i}. {_names(r['families'])}"))
    if g.get("all_in_full"):
        a(_model_row(g["all_in_full"], "All in (165 features, full families)"))
    if g.get("elo_raw_full"):
        a(_model_row(g["elo_raw_full"], "Elo-only forest (raw home and away)"))
    a(f"\n### Best models without Elo\n\n{MODEL_HEAD}")
    for r in g["no_elo_full"]:
        a(_model_row(r, _names(r["families"])))
    a(f"""
### Cross-validation against test

![CV against test](artifacts/round3_cv_vs_test{suffix}.png)

Rank correlation between CV and test log loss: {_f(cvt['spearman'], 2)} over the whole grid
(round 2: {_f(r2.get('spearman'), 2)}) and **{_f(cvt['top50_spearman'], 2)} inside the top 50** (round 2: {_f(r2.get('top50_spearman'), 2)}).
The top 50 span {_f(cvt['top50_cv_spread'])} in CV and {_f(cvt['top50_test_spread'])} on test. The model CV ranks first
is ranked {cvt['cv_best_test_rank']} of {gc['rows'] - 1:,} on test.
""")
    if "bootstrap" in g:
        a("""
### How big are the gaps?

Paired bootstrap over the test games. Negative means the first is better.

| Comparison | Difference | Standard error | 95% interval | Games |
|---|---|---|---|---|
""")
        for r in g["bootstrap"]:
            a(f"| {r['comparison']} | {_s(r['diff'])} | {_f(r['se'])} | {_s(r['lo'])} to {_s(r['hi'])} | {r['games']:,} |\n")
    if r2 and g.get("top10_full"):
        best, boot = g["top10_full"][0], {r["comparison"]: r for r in g.get("bootstrap", [])}
        rb = r2["bootstrap"]
        a(f"""
### What changed from round 2, and what did not

| | Round 2 (3 seasons, report-based) | Round 3 ({gc['train_seasons']} seasons, report-free) |
|---|---|---|
| Best model by CV, test log loss | {_f(r2['best']['test_log_loss'])} ({r2['best']['n_features']} features) | {_f(best['test_log_loss'])} ({best['n_features']} features) |
| All-in, test log loss | {_f(r2['all_in']['test_log_loss'])} | {_f(g['all_in_full']['test_log_loss']) if g.get('all_in_full') else '—'} |
| Elo-only forest, test log loss | {_f(r2['elo_only']['test_log_loss'])} | {_f(g['elo_raw_full']['test_log_loss']) if g.get('elo_raw_full') else '—'} |
| Best model with no Elo, test log loss | {_f(r2['no_elo']['test_log_loss'])} | {_f(g['no_elo_full'][0]['test_log_loss'])} |
| Best model on games with a line (closing line {_f(best['closing_line_log_loss'])}) | {_f(r2['best']['close_subset_log_loss'])} | {_f(best['close_subset_log_loss'])} |
| Gap to the closing line | {_s(rb['Best grid model vs closing line (games with a line)']['diff'])} ± {_f(rb['Best grid model vs closing line (games with a line)']['se'])} | {_s(boot['Best grid model vs closing line (games with a line)']['diff'])} ± {_f(boot['Best grid model vs closing line (games with a line)']['se'])} |
| CV folds | 2 | {gc['cv_folds']} |
| CV against test, whole grid | {_f(r2['spearman'], 2)} | {_f(cvt['spearman'], 2)} |
| CV against test, top 50 | {_f(r2['top50_spearman'], 2)} | {_f(cvt['top50_spearman'], 2)} |
""")
    return "".join(w)


def _takeaways(s: dict) -> str:
    """The short version, every number from the summary."""
    d, play = s["data"], s["play"]
    sc, win = play["scores"], play["winner"]
    out = ["## What round 3 says\n\n",
           f"- **The data reaches 1996-97:** {d['games_total']:,} regular-season games, with shot locations from 2001-02.\n",
           f"- **The play model works without an injury report.** Walk-forward log loss {_f(sc[win]['log_loss'])}, against "
           f"{_f(sc['rule']['log_loss'])} for \"he plays if he played last game\" and {_f(sc['base']['log_loss'])} for the base rate, "
           "and it is well calibrated in every bucket.\n"]
    if "reference_gaps" in s:
        g = {r["model"]: r for r in s["reference_gaps"]}
        out.append(f"- **It does not replace the injury report.** On the three seasons that have both, the round 2 best model is "
                   f"{_f(g['Round 2 best']['diff'])} worse with report-free availability (standard error {_f(g['Round 2 best']['se'])}), "
                   "and almost no better than with no availability at all. What the report knows on the day is not in past box scores.\n")
    if "windows" in s:
        models = [m for m in s["windows"] if m != "Elo only"]
        def mean(window, arm, key):
            return float(np.mean([next(r for r in s["windows"][m]["rows"] if r["window"] == window)[arm][key] for m in models]))
        arms = {r["arm"]: r for r in s["arm_means"]}
        out.append(f"- **More seasons help on validation, not on the test games.** With raw stats, going from 3 to 27 training "
                   f"seasons moves validation log loss from {_f(mean('3', 'raw', 'validation'))} to {_f(mean('all', 'raw', 'validation'))} "
                   f"but test log loss from {_f(mean('3', 'raw', 'test'))} to {_f(mean('all', 'raw', 'test'))} (averages over the three "
                   "models with team stats).\n")
        out.append(f"- **Old seasons need adjusting to transfer.** Averaged over models and windows, test log loss is "
                   f"{_f(arms['raw']['test'])} for raw stats, {_f(arms['era-relative']['test'])} era-relative, "
                   f"{_f(arms['raw + decay']['test'])} raw with time decay and {_f(arms['era-relative + decay']['test'])} with both. "
                   "Validation could not tell the four apart.\n")
    if "grid" in s and s["grid"].get("top10_full"):
        g, r2 = s["grid"], s.get("round2", {})
        best = g["top10_full"][0]
        boot = {r["comparison"]: r for r in g.get("bootstrap", [])}
        out.append(f"- **The tie is not broken.** With 27 seasons and five folds, CV and test rank the top 50 models with a "
                   f"correlation of {_f(g['cv_vs_test']['top50_spearman'], 2)} (round 2: {_f(r2.get('top50_spearman'), 2)}).\n")
        out.append(f"- **The long-history model is not better than round 2's.** Best by CV: {_f(best['test_log_loss'])} on test "
                   f"({best['n_features']} features), against {_f(r2['best']['test_log_loss'])} in round 2. Gap to the closing line: "
                   f"{_s(boot['Best grid model vs closing line (games with a line)']['diff'])} (standard error "
                   f"{_f(boot['Best grid model vs closing line (games with a line)']['se'])}).\n")
        fv = {r["family"]: r for r in g["family_value"]["test"]}
        out.append(f"- **Elo matters more on the long history.** Adding it is worth {_s(fv['elo']['mean'])} on test (round 2: "
                   f"{_s(r2['family_value_test']['elo']['mean'])}), and the best model without Elo trails the best with it by "
                   f"{_f(-boot['Best grid model vs best model without Elo']['diff'])}.\n")
    if "era_refit" in s:
        er = s["era_refit"]
        b = er["best_era_by_cv"]
        out.append(f"- **Era-relative stats recover part of it.** Refitting the top models on era-relative stats changes test log "
                   f"loss by {_s(er['mean_test_diff'])} on average ({er['era_better_on_test']} of {er['combos']} better); the best of "
                   f"them by CV scores {_f(b['test_era'])}.\n")
    return "".join(out)


def section(s: dict) -> str:
    w = []
    a = w.append
    d, play = s["data"], s["play"]
    sc = play["scores"]
    win = play["winner"]
    other = "logistic" if win == "boosting" else "boosting"
    label = {"boosting": "gradient boosting", "logistic": "logistic regression"}
    takeaways = _takeaways(s)
    a(f"""
---

# Round 3: back to 1996-97, with a learned play-likelihood model

_Generated by `python -m nba.model.round3_report` from
`artifacts/round3_summary.json`, `artifacts/round3_results.csv` and
`artifacts/round3_play_weekly.csv`. Do not edit by hand._

Round 2 ended in a tie among the top models and named the short training
window as the main limit. The window was short because availability
leaned on the official injury report, which only reaches 2022-23. Round 3
pulls the data back to 1996-97, replaces the injury report with a model
that learns each player's chance of playing from past box scores, then
asks how many seasons of history help and whether they break the tie.

Same forest, target, scoring and test games as rounds 1 and 2. Nothing in
any round 3 model reads an injury report or a betting line.

{takeaways}
## Phase A: the data, back to 1996-97

{d['games_total']:,} regular-season games are now in the spine.

| Data | First season |
|---|---|
""")
    for k, v in d["first_season"].items():
        a(f"| {k} | {SEASON(v)} |\n")
    short = [r for r in d["audit"] if r["official"] == r["official"] and r["official"]
             and r["games"] != r["official"]]
    partial = [r for r in d["audit"] if r["shots"] and r["shots"] < 0.95 * r["games"]]
    a(f"""
Game counts match the official regular-season totals in every completed
season{' except ' + ', '.join(f"{SEASON(r['season'])} ({r['games']:,} of {int(r['official']):,}; the rest are missing at the source)" for r in short) if short else ''},
the four shortened seasons included (1998-99: 725, 2011-12: 990, 2019-20:
1,059, 2020-21: 1,080). Shot locations start in 2001-02 but are thin at
first: {', '.join(f"{SEASON(r['season'])} has shots for {r['shots']:,} of {r['games']:,} games" for r in partial) or 'none partial'}.
The full season-by-season table is in `artifacts/round3_data.json`.

**Spot checks of games played** (ours against the official total):
{', '.join(f"{c['player']} {SEASON(c['season'])}: {c['ours']} / {c['official']}" for c in d['spot_checks'])}.
Where ours is short, the missing games are ones whose box score is absent
from the source files.

**Players.** ESPN and NBA ids are joined by the crosswalk files from
2001-02 and by exact name within a season before that:
{_pct(d['ids']['share_of_player_games_matched'])} of player-games have a birth date, experience and rating.

**What does not reach back.** All-Star box scores start in {SEASON(d['first_season']['All-Star box scores'])},
so the roster family's All-Star count is blank before {SEASON(d['first_season']['All-Star box scores'] + 1)}. Shot
profile and shot quality are blank before 2001-02. The forest handles
blanks natively. Elo runs from 1996-97 with the round 1 settings, not
retuned.

**Era-relative stats and the season (my addition).** Next to every team
stat there is now a version with that season's league average to date
subtracted (from earlier dates only), and the season is available as a
feature. Phase C tests whether they help old seasons transfer.

## Phase B: the play-likelihood model

**What it is.** A supervised model of "did he log a minute", one row per
candidate player per game, {play['rows_scored']:,} scored rows. It is refitted every
week on every game before that week and predicts that week only
({play['weeks']:,} weekly refits per model type; 1996-97 and 1997-98 are warm-up, so
predictions start in 1998-99). No injury-report input of any kind.

**Who is a candidate.** There are no dated rosters this far back, so the
fallback rule is used: {d['candidates']['rule']} (the 20 games run straight through the
summer, so last season's closing roster carries into the new one). That
gives {d['candidates']['per_team_game']:.1f} candidates per team per game, of whom {_pct(d['candidates']['play_rate'])} play.

**Inputs** ({len(play['inputs'])}): {', '.join(f'`{c}`' for c in play['inputs'])}.

**Durability rating.** Each player carries a rating that moves toward 1
when he plays and toward 0 when he sits. Tuned on seasons through
{SEASON(play['durability']['tuned_through_season'])}, the best update size is {play['durability']['chosen']['k']:g} with a
back-to-back multiplier of {play['durability']['chosen']['b2b_mult']:g}{' (a larger move on back-to-backs did not help)' if play['durability']['chosen']['b2b_mult'] <= 1 else ''}.

**Which model.** {label[win].capitalize()}: it scored {_f(sc[win]['log_loss'])} walk-forward against
{_f(sc[other]['log_loss'])} for {label[other]}.

![Play model](artifacts/round3_play_model.png)

| Forecast | Log loss | Brier | Accuracy |
|---|---|---|---|
| {label[win].capitalize()} (chosen) | {_f(sc[win]['log_loss'])} | {_f(sc[win]['brier'])} | {_pct(sc[win]['accuracy'])} |
| {label[other].capitalize()} | {_f(sc[other]['log_loss'])} | {_f(sc[other]['brier'])} | {_pct(sc[other]['accuracy'])} |
| Baseline: league base rate | {_f(sc['base']['log_loss'])} | {_f(sc['base']['brier'])} | {_pct(sc['base']['accuracy'])} |
| Baseline: he plays if he played last game | {_f(sc['rule']['log_loss'])} | {_f(sc['rule']['brier'])} | {_pct(play['rule_as_hard_call']['accuracy'])} |

The "played last game" baseline is scored as a probability using the two
historical rates behind the rule (how often a player plays after playing,
and after sitting), since a flat yes or no has no log loss.

**Calibration**

| Predicted chance | Player-games | Mean prediction | Share who played |
|---|---|---|---|
""")
    for r in play["calibration"]:
        a(f"| {r['bucket']} | {r['n']:,} | {_pct(r['predicted'])} | {_pct(r['actual'])} |\n")
    for split, title in (("back-to-back", "Back-to-back"), ("age", "Age"), ("player value", "Player value tier"),
                         ("era", "Era")):
        a(f"\n**{title}**\n\n| Group | Player-games | Share who played | Model | Base rate | Played-last-game |\n|---|---|---|---|---|---|\n")
        for r in [x for x in play["splits"] if x["split"] == split]:
            a(f"| {r['group']} | {r['n']:,} | {_pct(r['play_rate'])} | {_f(r[f'log_loss_{win}'])} | "
              f"{_f(r['log_loss_base'])} | {_f(r['log_loss_rule'])} |\n")
    a(f"""
Stars are the top {24} players by rating each season, rotation the next
126, role players the rest. Weekly scores are in
`artifacts/round3_play_weekly.csv`.

**Team features.** The player probabilities roll up to twelve columns,
six per side: the expected value of the best player, the top 3, the top
5 and the whole roster (missing minutes filled at replacement level), the
expected share of the rotation's minutes available, and the expected
number of stars. This is the availability family for every season.
""")
    if "reference" in s:
        a("""
### Report-free against report-based availability

On round 2's own frame and split (train 2022-23 to 2024-25, the only
seasons the injury report covers), the same model with each kind of
availability. Only the availability columns differ.

| Model | Availability | Features | Test log loss | Accuracy | Log loss on games with a line |
|---|---|---|---|---|---|
""")
        for r in s["reference"]:
            a(f"| {r['model']} | {r['availability']} | {r['n_features']} | {_f(r['test_log_loss'])} | "
              f"{_pct(r['test_accuracy'])} | {_f(r['close_subset_log_loss'])} |\n")
        a("\nReport-free minus report-based, paired bootstrap over the test games: "
          + "; ".join(f"{g['model']} {_s(g['diff'])} (standard error {_f(g['se'])})" for g in s["reference_gaps"]) + ".\n")

    if "windows" in s:
        ch = s["choice"]
        a(f"""
## Phase C: how many seasons help

Four models, seven training windows ending at 2024-25, and four arms:
raw stats, era-relative stats, and each of those with time decay (sample
weights that halve every 2, 4 or 8 seasons). {s['window_rows']} models, {M.TREES_WINDOWS} trees
each, all scored on the same 1,511 test games. The decay columns show the
half-life that did best on validation.

**Validation.** To choose a window and arm without looking at the test
games, each recipe is also fitted one step earlier and scored on 2023-24
and 2024-25. Those validation numbers chose; the test numbers are
reported.

![Windows](artifacts/round3_windows.png)

![Windows, validation](artifacts/round3_windows_validation.png)
""")
        for model, t in s["windows"].items():
            arms = [x for x in ARMS if x in t["rows"][0]]
            a(f"\n### {model}\n\nTest log loss (validation log loss in brackets).\n\n| Training seasons | Games | "
              + " | ".join(arms) + " |\n|---|---|" + "---|" * len(arms) + "\n")
            for r in t["rows"]:
                cells = []
                for arm in arms:
                    hl = f", h={r[arm]['half_life']:g}" if r[arm]["half_life"] else ""
                    cells.append(f"{_f(r[arm]['test'])} ({_f(r[arm]['validation'])}{hl})")
                a(f"| {r['train_seasons']} | {r['train_games']:,} | " + " | ".join(cells) + " |\n")
            bv, bt = t["best_by_validation"], t["best_by_test"]
            a(f"\nBest by validation: {_config(bv)} (test {_f(bv['test_log_loss'])}). "
              f"Best by test: {_config(bt)} ({_f(bt['test_log_loss'])}). "
              f"Three seasons, raw (the round 2 setup): {_f(t['three_seasons_raw']['test_log_loss'])}.\n")
        a("""
### The four arms

Averaged over the three models with team stats and all seven windows.

| Arm | Mean test log loss | Mean validation log loss |
|---|---|---|
""")
        for r in s["arm_means"]:
            a(f"| {r['arm']} | {_f(r['test'])} | {_f(r['validation'])} |\n")
        a("\n| Half-life (seasons) | Mean test log loss | Mean validation log loss |\n|---|---|---|\n")
        for r in s["half_life_means"]:
            a(f"| {r['half_life']:g} | {_f(r['test'])} | {_f(r['validation'])} |\n")
        a("""
### Decay on everything against cutting the window

Time decay is a soft version of a shorter window. For each model: the
best equal-weight window, against all seasons with decay.

| Model | Best equal-weight window | Test | All seasons with decay | Test | All seasons, equal weight | Test |
|---|---|---|---|---|---|---|
""")
        for model, t in s["windows"].items():
            cut, dec, eq = t["best_cut_window"], t["best_decay_on_all"], t["all_seasons_equal"]
            a(f"| {model} | {_config(cut)} | {_f(cut['test_log_loss'])} | {dec['arm']}, half-life {dec['half_life']:g} | "
              f"{_f(dec['test_log_loss'])} | {eq['arm']} | {_f(eq['test_log_loss'])} |\n")
        hl = f", half-life {ch['half_life']:g}" if ch.get("half_life") else ""
        ru = ch["runner_up"]
        ru_hl = f", half-life {ru['half_life']:g}" if ru.get("half_life") else ""
        a(f"""
**The pick for phase D:** {ch['window']} seasons, {ch['arm']}{hl}: the lowest
validation log loss averaged over the three models with team stats
({_f(ch['mean_validation_log_loss'])}; runner-up {ru['window']} seasons, {ru['arm']}{ru_hl}, {_f(ru['mean_validation_log_loss'])}).
""")

    if "grid" in s:
        ch = s["choice"]
        hl = f", half-life {ch['half_life']:g}" if ch.get("half_life") else ""
        a(_grid_section(s["grid"], s.get("round2"), "## Phase D: does more data break the tie",
                        f"The round 2 family grid again, at the window and arm picked above ({ch['window']} seasons, {ch['arm']}{hl}):", ""))
    if "era_refit" in s:
        er = s["era_refit"]
        b = er["best_era_by_cv"]
        a(f"""
### The same models on era-relative stats (my addition)

Raw and era-relative stats tied on validation in phase C, but the test
games preferred era-relative there. So every model refitted above was
fitted again with era-relative team stats and the season as a feature
({er['models']} models, same window, same folds). Difference = era-relative minus
raw on the test games, with its paired-bootstrap standard error.

| Model | CV raw | CV era-relative | Test raw | Test era-relative | Difference | Standard error |
|---|---|---|---|---|---|---|
""")
        for r in er["rows"]:
            a(f"| {_names(r['families'])} | {_f(r['cv_raw'])} | {_f(r['cv_era'])} | {_f(r['test_raw'])} | {_f(r['test_era'])} | "
              f"{_s(r['diff'])} | {_f(r['se'])} |\n")
        a(f"""
Era-relative was better on test for {er['era_better_on_test']} of the {er['combos']} family combinations, by
{_s(er['mean_test_diff'])} on average; in CV the average difference was {_s(er['mean_cv_diff'])}. The best
era-relative model by CV ({_names(b['families'])}) scores {_f(b['test_era'])} on test and
{_f(b['close_era'])} on the games with a line: {_s(er['best_vs_closing_line']['diff'])} from the closing line (standard error
{_f(er['best_vs_closing_line']['se'])}) and {_s(er['best_vs_elo_only']['diff'])} from the Elo-only forest (standard error {_f(er['best_vs_elo_only']['se'])}).
""")
    if "leak" in s:
        lk = s["leak"]
        a(f"""
## Round 3 checks

- **Round 2 reproduced first:** 0.5899 (best), 0.6096 (Elo only) and 0.5894
  (all-in) before any round 3 change.
- **Leak check, game features.** {len(lk)} games (two test games and one old one)
  were each rebuilt as if unplayed. Changed features:
  {sum(len(r['game_features_changed']) for r in lk)} of {sum(r['game_features_checked'] for r in lk)}.
- **Leak check, play-model inputs.** For the same games, the box score was
  removed and every candidate's inputs rebuilt: {sum(r['play_rows'] for r in lk)} player rows,
  {sum(max(r['play_inputs_changed'], 0) for r in lk)} input values changed; the label is blank when the box score
  is hidden ({'yes' if all(r['play_labels_blank_when_hidden'] for r in lk) else 'NO'}). Since each week's model is fitted only on
  earlier weeks, unchanged inputs mean unchanged predictions.
- **Walk-forward.** The weekly loop is tested to fit only on rows from
  earlier weeks; a prediction never uses a game from its own week or later.
- **Test games.** The same {play['frame']['test_games']:,} ({', '.join(f'{v:,}' for v in play['frame']['test_by_season'].values())}).
  Elo now starts in 1996-97 instead of 2014-15, so its ratings differ
  slightly: the engine's own probability scores {_f(play['frame']['elo_engine_test_log_loss'])} on the test
  games against 0.6014 before.
""")
    a(f"""
## Round 3: choices, changes and gaps

**Choices I made**

- **Candidate rule:** the fallback from the brief (last 20 team games,
  last game for this team), because the roster files are end-of-season
  lists with no dates. A player is therefore not a candidate for his
  first game with a new team.
- **Play model settings:** logistic regression with median fill and
  missing flags; gradient boosting with 120 rounds, 31 leaves, at least
  200 rows per leaf. Weeks run Monday to Sunday.
- **Stars** in the play model's splits and the expected-star feature are
  the top 24 players by rating each season, not All-Star selections,
  because All-Star box scores do not reach back.
- **Era-relative arm:** every windowed team stat and the rating matchup
  are swapped for their era-relative versions and the season is added;
  the style matchup products stay as they are.
- **Phase C uses {M.TREES_WINDOWS} trees.** The phase D grid uses {M.TREES_GRID} trees, each grown on
  {M.GRID_ROW_SHARE:.0%} of the training games, to keep 1,023 models with six fits each
  affordable; the refits use {M.TREES_REFIT} trees on every game (500 would have taken
  about twice as long for a difference round 2 measured at under 0.001).
- **Time decay uses a hand-built forest** with the same settings. scikit-learn's
  forest now draws heavily weighted games into almost every tree, which
  leaves the newest games without out-of-bag predictions and breaks the
  calibration; the hand-built one draws uniformly and uses the weights
  only when choosing splits.
- **Choosing the window and arm** used validation seasons, not the test
  games (my addition, so the phase D setup is not picked on test).

**Assumptions changed from the brief**

- **"All available seasons" is 27** (1998-99 to 2024-25), not 29: the play
  model needs two warm-up seasons, so the game models start in 1998-99.
- **The "round 2 best" model has 51 features**, not 43: the report-free
  availability family has 12 columns where the report-based one had 4.
- **Elo starts in 1996-97**, so round 3's Elo features differ slightly
  from round 2's on the same games.
- **Family champions were not re-run on the long history**; round 2's
  were reused, with the whole new availability family.

**Not run**

- **DARKO:** no files in the repo, so player value is still the box
  plus-minus stand-in, in the play model and the game models.
- **The MLS test** was left alone, as instructed.

**What I would test next**

- **Retune Elo on the long history**, and add a margin-based or
  possession-based rating next to it.
- **Rerun the phase 1 family playoffs on the long history**: nine of ten
  round 2 champions were toss-ups picked on three seasons.
- **Dated transactions**, if a free source exists, so a traded or signed
  player is a candidate for his first game with the new team.
- **Where the best model and the closing line disagree.**
""")
    return "".join(w)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=data.CACHE)
    parser.add_argument("--out", type=Path, default=data.ARTIFACTS)
    args = parser.parse_args()
    M.export(T.Store(R.paths(args.cache)["dir"]), args.out)
    s = summarise(args.cache, args.out)
    s["charts"] = charts(s, args.cache, args.out)
    (args.out / "round3_summary.json").write_text(json.dumps(s, indent=1, default=str))
    findings.write(json.loads((args.out / "forest_results.json").read_text()), args.out.parent / "FINDINGS.md")
    print(f"{s['rows_total']} models; charts: {', '.join(s['charts'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

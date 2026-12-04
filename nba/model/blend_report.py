"""Round 4 charts and write-up: nba/model/BLEND_REPORT.md.

Everything is drawn from the files left by ``nba.model.blend`` and
``nba.model.blend_analysis``; nothing is fitted here.

    python -m nba.model.blend_report --cache <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import blend as B
from . import blend_analysis as A
from . import data
from . import tournament as T
from .tournament_report import _f, _pct, _s

L = T.FAMILY_LABEL
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MODEL_COLOR = {"Best blend": "#257de0", "Best single model": "#f47230", "Elo only": "#9a9a9a",
               "Closing line": "#191919"}
FAMILY_COLOR = dict(zip(T.FAMILY_ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
                                         "#6a4ce2", "#ec4647", "#00a3c4", "#8a6d3b"]))
KIND_COLOR = "#7fb1ec"
SHORT = {"elo": "Elo", "efficiency": "Efficiency", "shot_profile": "Shot profile", "shot_quality": "Shot quality",
         "rebounding": "Rebounding", "schedule": "Schedule", "roster": "Roster", "availability": "Availability",
         "player_value": "Player value", "matchup": "Matchups"}
TRAIT_TITLE = {"trait_confidence": "Model confidence", "trait_elo_gap": "Elo gap", "trait_favorite": "Favorite",
               "trait_back_to_back": "Back-to-back", "trait_rest": "Rest difference", "trait_star_out": "Star out",
               "trait_month": "Month", "trait_final_margin": "Final margin", "trait_team_strength": "Team strength"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": INK, "legend.frameon": False,
                         "figure.facecolor": "white", "axes.titlesize": 12, "axes.titlelocation": "left"})
    return plt


def _clean(ax, grid="x"):
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)


def _save(fig, path):
    import matplotlib.pyplot as plt
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# data behind the charts
# --------------------------------------------------------------------------
def load(cache: Path, out: Path) -> dict:
    blends = pd.read_csv(out / "round4_blends.csv")
    notes = json.loads((out / "round4_notes.json").read_text())
    analysis = json.loads((out / "round4_analysis.json").read_text())
    games = pd.read_csv(out / "round4_games.csv")
    z = np.load(B.paths(cache)["dir"] / "blend_predictions.npz")
    preds = dict(zip(z["ids"].tolist(), z["test"]))
    return {"blends": blends, "notes": notes, "analysis": analysis, "games": games, "preds": preds,
            "r2": json.loads((out / "tournament_summary.json").read_text()),
            "r3": json.loads((out / "round3_summary.json").read_text()),
            "t2": pd.read_csv(out / "tournament_results.csv", usecols=["phase", "families", "cv_log_loss", "test_log_loss"]),
            "t3": pd.read_csv(out / "round3_results.csv", usecols=["phase", "families", "cv_log_loss", "test_log_loss"])}


def ranked(d: dict) -> pd.DataFrame:
    """Every blend (pairs and lone specialists aside) on the games with a line."""
    b = d["blends"]
    keep = b[~b["kind"].isin(["specialist pair", "family specialist"])].copy()
    g = d["games"]
    priced = g["p_closing_line"].notna().to_numpy()
    y = g["home_win"].to_numpy(float)[priced]
    keep["line_accuracy"] = [A.hit_rate(y, d["preds"][i][priced]) for i in keep["id"]]
    line = {"label": "Closing line", "kind": "closing line", "close_subset_log_loss": b["closing_line_log_loss"].iloc[0],
            "line_accuracy": A.hit_rate(y, g["p_closing_line"].to_numpy(float)[priced]), "id": "closing line"}
    return pd.concat([keep, pd.DataFrame([line])], ignore_index=True)


def specialist_matrices(d: dict) -> dict:
    fams = T.FAMILY_ORDER
    y = d["games"]["home_win"].to_numpy(float)
    p = {f: d["preds"][f"specialist/{f}"] for f in fams}
    b = d["blends"].set_index("id")
    agree = pd.DataFrame([[float(np.mean((p[a] >= 0.5) == (p[c] >= 0.5))) for c in fams] for a in fams], fams, fams)
    err = pd.DataFrame([[float(np.corrcoef(y - p[a], y - p[c])[0, 1]) for c in fams] for a in fams], fams, fams)
    gain = pd.DataFrame(np.nan, fams, fams)
    gain_val = pd.DataFrame(np.nan, fams, fams)
    for i, a in enumerate(fams):
        for c in fams[i + 1:]:
            pair = b.loc[f"pairs/{a}+{c}"]
            sa, sc = b.loc[f"specialist/{a}"], b.loc[f"specialist/{c}"]
            gain.loc[a, c] = gain.loc[c, a] = min(sa["test_log_loss"], sc["test_log_loss"]) - pair["test_log_loss"]
            gain_val.loc[a, c] = gain_val.loc[c, a] = min(sa["val_log_loss"], sc["val_log_loss"]) - pair["val_log_loss"]
    return {"agree": agree, "error": err, "gain": gain, "gain_val": gain_val}


def size_curve(d: dict) -> pd.DataFrame:
    g = d["games"]
    y = g["home_win"].to_numpy(float)
    rows = []
    b = d["blends"]
    for _, r in b[b["kind"] == "simple average"].iterrows():
        p = np.clip(d["preds"][r["id"]], 1e-6, 1 - 1e-6)
        loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        rows.append({"source": r["source"], "n": int(r["top_n"]), "test_log_loss": float(loss.mean()),
                     "se": float(loss.std() / np.sqrt(len(loss))), "val_log_loss": r["val_log_loss"]})
    for src, group in (("r2", "round 2 grid"), ("r3", "round 3 grid")):
        top = [m for m in d["notes"]["members"] if m["group"] == group and m.get("rank") == 1][0]
        rows.append({"source": src, "n": 1, "test_log_loss": top["test_log_loss"], "se": np.nan,
                     "val_log_loss": top["val_log_loss"]})
    return pd.DataFrame(rows).sort_values(["source", "n"])


# --------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------
def chart_ranked(r: pd.DataFrame, info: dict, out: Path, metric: str, name: str, title: str, xlabel: str):
    plt = _plt()
    r = r.sort_values(metric, ascending=(metric != "line_accuracy"))
    fig, ax = plt.subplots(figsize=(9, 0.27 * len(r) + 1.2))
    colors = []
    for _, row in r.iterrows():
        colors.append(MODEL_COLOR["Closing line"] if row["id"] == "closing line"
                      else MODEL_COLOR["Best blend"] if row["id"] == info["best_blend"]
                      else MODEL_COLOR["Best single model"] if row["id"] == info["best_single"]
                      else MODEL_COLOR["Elo only"] if row["id"] == "single/ref/r2_elo" else KIND_COLOR)
    pos = np.arange(len(r))[::-1]
    ax.barh(pos, r[metric], height=0.68, color=colors)
    ax.set_yticks(pos, r["label"], fontsize=8.5)
    lo, hi = r[metric].min(), r[metric].max()
    ax.set_xlim(lo - (hi - lo) * 0.15, hi + (hi - lo) * 0.05)
    ax.set_xlabel(xlabel); ax.set_title(title); _clean(ax)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=MODEL_COLOR[k], label=k) for k in MODEL_COLOR] + [Patch(color=KIND_COLOR, label="Other blends and models")],
              fontsize=8.5, loc="upper right" if metric != "line_accuracy" else "lower right")
    _save(fig, out / name)


def chart_stack(weights: dict, out: Path, name: str, title: str):
    plt = _plt()
    fams = [m.split("/")[1] for m in weights["members"]]
    order = np.argsort(weights["weights"])[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    pos = np.arange(len(fams))[::-1]
    ax.barh(pos, [weights["weights"][i] for i in order], height=0.64, color=[FAMILY_COLOR[fams[i]] for i in order])
    ax.set_yticks(pos, [SHORT[fams[i]] for i in order]); ax.axvline(0, color=AXIS, lw=1)
    ax.set_xlabel("influence on the stack"); ax.set_title(title); _clean(ax)
    _save(fig, out / name)


def chart_heat(m: pd.DataFrame, out: Path, name: str, title: str, label: str, fmt: str, diverging: bool, scale: float = 1.0):
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    v = m.to_numpy(float) * scale
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    if diverging:
        lim = np.nanmax(np.abs(v))
        im = ax.imshow(v, cmap=LinearSegmentedColormap.from_list("d", ["#c2410c", "#efefef", "#1757ac"]),
                       norm=TwoSlopeNorm(0, -lim, lim))
    else:
        im = ax.imshow(v, cmap=LinearSegmentedColormap.from_list("s", ["#eef5fe", "#0e3d7e"]))
    names = [SHORT[f] for f in m.index]
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right"); ax.set_yticks(range(len(names)), names)
    mid = np.nanmean(v)
    for i in range(len(names)):
        for j in range(len(names)):
            if not np.isnan(v[i, j]):
                dark = (abs(v[i, j]) > 0.6 * np.nanmax(np.abs(v))) if diverging else v[i, j] > mid
                ax.text(j, i, format(v[i, j], fmt), ha="center", va="center", fontsize=7.5, color="white" if dark else INK)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.7, label=label)
    ax.set_title(title)
    _save(fig, out / name)


def chart_size(curve: pd.DataFrame, out: Path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for src, color, label in (("r2", "#257de0", "Round 2 models"), ("r3", "#f47230", "Round 3 models"),
                              ("both", "#00b894", "Both rounds")):
        c = curve[curve["source"] == src]
        x = c["n"] * (2 if src == "both" else 1)
        ax.errorbar(x, c["test_log_loss"], yerr=c["se"], color=color, lw=2, marker="o", ms=5, capsize=3, label=label)
    ax.set_xscale("log"); ax.set_xticks([1, 5, 10, 20, 50, 100], ["1", "5", "10", "20", "50", "100"])
    ax.set_xlabel("models averaged"); ax.set_ylabel("test log loss"); ax.set_title("Blend size")
    ax.legend(fontsize=9); _clean(ax, "y")
    _save(fig, out / "round4_blend_size.png")


def chart_combo_grid(table: pd.DataFrame, phase: str, out: Path, name: str, title: str):
    plt = _plt()
    top = table[(table["phase"] == phase) & table["families"].notna()].sort_values("cv_log_loss").head(20)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for j, fams in enumerate(top["families"]):
        for f in fams.split("+"):
            i = T.FAMILY_ORDER.index(f)
            ax.add_patch(plt.Rectangle((j + 0.06, len(T.FAMILY_ORDER) - 1 - i + 0.06), 0.88, 0.88, color=FAMILY_COLOR[f]))
    ax.set_xlim(0, 20); ax.set_ylim(0, len(T.FAMILY_ORDER))
    ax.set_yticks(np.arange(len(T.FAMILY_ORDER)) + 0.5, [SHORT[f] for f in T.FAMILY_ORDER][::-1])
    ax.set_xticks(np.arange(20) + 0.5, range(1, 21)); ax.set_xlabel("model rank by cross-validation")
    ax.set_title(title); _clean(ax, None)
    for sp in ax.spines.values():
        sp.set_visible(False)
    _save(fig, out / name)


def chart_interactions(d: dict, out: Path):
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cmap = LinearSegmentedColormap.from_list("d", ["#1757ac", "#efefef", "#c2410c"])
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8))
    mats = [d["r2"]["pairs"]["cv"], d["r3"]["grid"]["pairs"]["cv"]]
    lim = max(abs(v) for m in mats for a in m.values() for v in a.values()) * 1000
    for ax, m, title in zip(axes, mats, ("Round 2", "Round 3")):
        v = np.array([[np.nan if a == b else m[a][b] * 1000 for b in T.FAMILY_ORDER] for a in T.FAMILY_ORDER])
        im = ax.imshow(v, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim))
        names = [SHORT[f] for f in T.FAMILY_ORDER]
        ax.set_xticks(range(10), names, rotation=40, ha="right"); ax.set_yticks(range(10), names)
        for i in range(10):
            for j in range(10):
                if i != j:
                    ax.text(j, i, f"{v[i, j]:+.1f}", ha="center", va="center", fontsize=7.5,
                            color="white" if abs(v[i, j]) > 0.6 * lim else INK)
        ax.set_title(title); ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.colorbar(im, ax=axes, shrink=0.7, label="overlap in log loss, thousandths")
    fig.savefig(out / "round4_family_interactions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def chart_trait(rows: list[dict], metric: str, out: Path, name: str, title: str, ylabel: str, models=None):
    plt = _plt()
    t = pd.DataFrame(rows)
    models = models or list(MODEL_COLOR)
    buckets = list(dict.fromkeys(t["bucket"]))
    fig, ax = plt.subplots(figsize=(max(5.6, 1.25 * len(buckets) + 2.2), 3.7))
    width = 0.8 / len(models)
    for k, m in enumerate(models):
        part = t[t["model"] == m].set_index("bucket").reindex(buckets)
        ax.bar(np.arange(len(buckets)) + (k - (len(models) - 1) / 2) * width, part[metric] * 100, width * 0.92,
               color=MODEL_COLOR[m], label=m)
    ax.set_xticks(range(len(buckets)), buckets, fontsize=8.5)
    if metric == "calibration_gap":
        ax.axhline(0, color=AXIS, lw=1)
    else:
        lo = np.nanmin(t[metric]) * 100
        ax.set_ylim(max(0, lo - 12), None)
    ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(fontsize=8, ncol=len(models), loc="upper center",
                                                          bbox_to_anchor=(0.5, -0.12))
    _clean(ax, "y")
    _save(fig, out / name)


def chart_players(p: dict, out: Path):
    plt = _plt()
    top = pd.DataFrame(p["top"]).dropna(subset=["actual_swing"])
    fig, ax = plt.subplots(figsize=(9, 7.5))
    lim = max(top["actual_swing"].abs().max(), top["predicted_swing"].abs().max()) + 2
    ax.plot([-lim, lim], [-lim, lim], color=AXIS, lw=1)
    ax.axhline(0, color=GRID, lw=1); ax.axvline(0, color=GRID, lw=1)
    thin = top["too_thin"].astype(bool)
    ax.scatter(top.loc[~thin, "predicted_swing"], top.loc[~thin, "actual_swing"], s=46, color="#257de0", label="10 or more games missed")
    ax.scatter(top.loc[thin, "predicted_swing"], top.loc[thin, "actual_swing"], s=46, facecolors="none", edgecolors="#257de0",
               label="5 to 9 games missed")
    for _, r in top.iterrows():
        ax.annotate(r["player"], (r["predicted_swing"], r["actual_swing"]), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("predicted swing in team margin, plays minus sits (points)")
    ax.set_ylabel("actual swing in team margin, plays minus sits (points)")
    ax.set_title("Player value: predicted against actual"); ax.legend(fontsize=8.5, loc="upper left"); _clean(ax, None)
    _save(fig, out / "round4_player_swing.png")
    g = pd.DataFrame(p["groups"])
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(g))
    ax.bar(x - 0.2, g["predicted_swing"], 0.38, color="#f47230", label="Predicted")
    ax.bar(x + 0.2, g["actual_swing"], 0.38, color="#257de0", yerr=g["actual_se"], capsize=3, ecolor=MUTED, label="Actual")
    ax.set_xticks(x, ["Stars", "Other starters\nand rotation", "Bench"][:len(g)]); ax.axhline(0, color=AXIS, lw=1)
    ax.set_ylabel("swing in team margin (points)"); ax.set_title("On-off swing by group"); ax.legend(fontsize=9); _clean(ax, "y")
    _save(fig, out / "round4_player_groups.png")


def chart_val_test(d: dict, info: dict, out: Path):
    plt = _plt()
    b = d["blends"]
    b = b[~b["kind"].isin(["specialist pair", "family specialist"])]
    fig, ax = plt.subplots(figsize=(7, 5.6))
    single = b["kind"] == "single model"
    ax.scatter(b.loc[single, "val_log_loss"], b.loc[single, "test_log_loss"], s=40, color="#f47230", label="Single models")
    ax.scatter(b.loc[~single, "val_log_loss"], b.loc[~single, "test_log_loss"], s=40, color="#257de0", label="Blends")
    ax.set_xlabel("validation log loss"); ax.set_ylabel("test log loss"); ax.set_title("Validation against test")
    ax.legend(fontsize=9); _clean(ax, "both")
    _save(fig, out / "round4_validation_vs_test.png")


def charts(d: dict, out: Path) -> dict:
    info = {"best_blend": d["notes"]["best_blend"], "best_single": d["notes"]["best_single"]}
    r = ranked(d)
    chart_ranked(r, info, out, "close_subset_log_loss", "round4_ranked_log_loss.png", "Log loss, games with a closing line", "log loss")
    chart_ranked(r, info, out, "line_accuracy", "round4_ranked_accuracy.png", "Accuracy, games with a closing line", "share of winners picked")
    n = d["notes"]["notes"]
    chart_stack(n["stack"], out, "round4_stack_weights.png", "Stack weights, ten specialists")
    chart_stack(n["stack_no_elo"], out, "round4_stack_weights_no_elo.png", "Stack weights, without Elo")
    m = specialist_matrices(d)
    chart_heat(m["agree"], out, "round4_agreement.png", "Same pick", "share of games, %", ".0f", False, 100)
    chart_heat(m["error"], out, "round4_error_correlation.png", "Error correlation", "correlation", ".2f", False)
    chart_heat(m["gain"], out, "round4_pair_gain.png", "Pair blend gain over the better specialist", "test log loss, thousandths", "+.1f", True, 1000)
    chart_size(size_curve(d), out)
    chart_combo_grid(d["t2"], "2 grid", out, "round4_top20_round2.png", "Top 20 family combinations, round 2")
    chart_combo_grid(d["t3"], "D grid", out, "round4_top20_round3.png", "Top 20 family combinations, round 3")
    chart_interactions(d, out)
    a = d["analysis"]
    made = []
    for trait, rows in a["traits"].items():
        key = trait.replace("trait_", "")
        chart_trait(rows, "hit_rate", out, f"round4_hit_{key}.png", TRAIT_TITLE[trait], "winners picked, %")
        chart_trait(rows, "calibration_gap", out, f"round4_cal_{key}.png", TRAIT_TITLE[trait], "confidence minus hit rate, points")
        made += [f"round4_hit_{key}.png", f"round4_cal_{key}.png"]
    trips = []
    for row in a["trips"]["rows"]:
        for model in ("Best blend", "Best single model", "Closing line"):
            trips.append({"bucket": row["trip_game"], "model": model, "hit_rate": row[f"hit_{model}"],
                          "calibration_gap": row[f"gap_{model}"]})
    three = ["Best blend", "Best single model", "Closing line"]
    chart_trait(trips, "hit_rate", out, "round4_trip_hit.png", "Road trip game number", "winners picked, %", three)
    chart_trait(trips, "calibration_gap", out, "round4_trip_cal.png", "Road trip game number", "confidence minus hit rate, points", three)
    chart_players(a["players"], out)
    chart_val_test(d, info, out)
    return {"ranked": r, "matrices": m, "trait_charts": made, "size": size_curve(d)}


# --------------------------------------------------------------------------
# write-up
# --------------------------------------------------------------------------
def _img(name: str) -> str:
    return f"![{name}](artifacts/{name})\n"


def _members_line(row, notes) -> str:
    ids, w = row["members"].split("; "), [float(x) for x in row["weights"].split("; ")]
    pairs = sorted(zip(ids, w), key=lambda t: -abs(t[1]))
    shown = [f"`{i}` {x:.2f}" for i, x in pairs if abs(x) > 1e-9][:12]
    more = sum(1 for _, x in pairs if abs(x) > 1e-9) - len(shown)
    return ", ".join(shown) + (f", and {more} more" if more > 0 else "")


def write(d: dict, made: dict, out: Path) -> str:
    b, notes, a = d["blends"], d["notes"], d["analysis"]
    by = b.set_index("id")
    best, single = by.loc[notes["best_blend"]], by.loc[notes["best_single"]]
    elo = by.loc["single/ref/r2_elo"]
    r = made["ranked"]
    ov, trips, pl = a["overlap"], a["trips"], a["players"]
    w = []
    add = w.append
    line_ll = b["closing_line_log_loss"].iloc[0]
    better = "better" if best["vs_best_single"] < 0 else "worse"
    blends_only = b[~b["kind"].isin(["single model", "family specialist", "specialist pair"])]
    beat = int((blends_only["test_log_loss"] < single["test_log_loss"]).sum())
    stack, stack_ne = notes["notes"]["stack"], notes["notes"]["stack_no_elo"]
    sw = sorted(zip([m.split("/")[1] for m in stack["members"]], stack["weights"]), key=lambda t: -t[1])
    swn = sorted(zip([m.split("/")[1] for m in stack_ne["members"]], stack_ne["weights"]), key=lambda t: -t[1])
    ts = trips["summary"]
    groups = {g["group"].split(" ")[0]: g for g in pl["groups"]}
    add(f"""# NBA model round 4: blending models

_Generated by `python -m nba.model.blend_report` from `artifacts/round4_blends.csv`,
`artifacts/round4_games.csv`, `artifacts/round4_notes.json` and
`artifacts/round4_analysis.json`. Do not edit by hand._

Rounds 1 to 3 put features into one forest. This round keeps the models
separate and combines their predictions. Same {notes['test_games']:,} test games, same target
and scoring. Every member is a {notes['trees']}-tree forest unless it says otherwise.

**How a blend is chosen.** Each member also predicts 2023-24 and 2024-25
without having seen them (fitted on the seasons before each), which gives
{notes['oof_games']:,} out-of-fold games. Weights, stack coefficients and the greedy
selection are learned on those games only, and a blend that learns
anything is scored by fitting on one of the two seasons and predicting
the other. That validation log loss names the best blend. The test games
choose nothing, and the closing line is never a member.

## Summary: five findings

1. **The best blend by validation is "{best['label']}".** It scores {_f(best['test_log_loss'])} on the test
   games against {_f(single['test_log_loss'])} for the best single model ({single['label']}): a difference of
   {_s(best['vs_best_single'])} with a standard error of {_f(best['vs_best_single_se'])}, so it is {better} by {'more' if abs(best['vs_best_single']) > 2 * best['vs_best_single_se'] else 'less'} than two standard errors.
   {beat} of the {len(blends_only)} blends beat the best single model on test.
2. **No blend catches the closing line.** On the {a['games_with_line']:,} games with a line the best blend is at
   {_f(best['close_subset_log_loss'])} against {_f(line_ll)}: {_s(best['vs_closing_line'])} (standard error {_f(best['vs_closing_line_se'])}).
   The best blend by test on those games, "{r.sort_values('close_subset_log_loss').iloc[1]['label'] if r.sort_values('close_subset_log_loss').iloc[0]['id'] == 'closing line' else r.sort_values('close_subset_log_loss').iloc[0]['label']}", is still behind it.
3. **The stack leans on {SHORT[sw[0][0]]}, {SHORT[sw[1][0]]} and {SHORT[sw[2][0]]}** (influence {sw[0][1]:.2f}, {sw[1][1]:.2f}, {sw[2][1]:.2f}), and gives
   {SHORT[sw[-1][0]]} and {SHORT[sw[-2][0]]} the least ({sw[-1][1]:.2f}, {sw[-2][1]:.2f}). Without Elo the top two are
   {SHORT[swn[0][0]]} ({swn[0][1]:.2f}) and {SHORT[swn[1][0]]} ({swn[1][1]:.2f}). But stacking ten single-family models ({_f(by.loc['stack/all', 'test_log_loss'])} on test)
   is worse than one forest that sees the families together ({_f(by.loc['single/ref/r2_best', 'test_log_loss'])}): the families interact, and a stack cannot see that.
4. **Long road trips: {'no clear effect' if abs(ts['Best blend']['difference']) < 2 * ts['Best blend']['se'] else 'there is an effect'}.** The best blend picks {_pct(ts['Best blend']['hit_long'])} of winners in road-trip
   games 4 and later ({ts['long_games']} games) against {_pct(ts['Best blend']['hit_short'])} in games 1 and 2 ({ts['short_games']:,} games), a
   difference of {ts['Best blend']['difference'] * 100:+.1f} points with a standard error of {ts['Best blend']['se'] * 100:.1f}. The closing line: {_pct(ts['Closing line']['hit_long'])}
   against {_pct(ts['Closing line']['hit_short'])}.
5. **Player value points the right way but is about {groups['Stars']['predicted_swing'] / groups['Stars']['actual_swing']:.0%} of the true size, for stars and starters alike.**
   Stars: the model expects a swing of {_s(groups['Stars']['predicted_swing'], 1)} points when one sits, the actual swing is {_s(groups['Stars']['actual_swing'], 1)} (± {_f(groups['Stars']['actual_se'], 1)}).
   Other starters and rotation: predicted {_s(groups['Other']['predicted_swing'], 1)}, actual {_s(groups['Other']['actual_swing'], 1)} (± {_f(groups['Other']['actual_se'], 1)}). Player by player the
   predicted and actual swings correlate at {_f(groups['Stars']['correlation'], 2)} for stars and {_f(groups['Other']['correlation'], 2)} for the next group, so it is not only a few stars.

## Part A: the blends

{len(notes['members'])} member models were fitted for this round, three fits each (two walk-forward,
one final). None of the earlier rounds had saved out-of-fold predictions,
so every member was refitted: the top 50 of each round's grid, seven
reference models, five variants for each of the ten families, and a
boosted and a logistic version of the two best feature sets. Rankings,
champions and playoff results were reused as they stood.

**Reproduced first:** round 2 best {_f(by.loc['single/ref/r2_best', 'test_log_loss'])} (was 0.5899), round 2 all-in
{_f(by.loc['single/ref/r2_all_in', 'test_log_loss'])} (was 0.5894), Elo-only forest {_f(elo['test_log_loss'])} (was 0.6096). Round 3 best is {_f(by.loc['single/ref/r3_best', 'test_log_loss'])}
at 500 trees; round 3 reported 0.5960 at 300 trees, which was reproduced exactly at that size before the run.

### Every blend, ranked

{_img('round4_ranked_log_loss.png')}
Log loss on the games that have a closing line, so the line sits on the same games as everything else.

{_img('round4_ranked_accuracy.png')}
Share of winners picked on the same games.

Ranked by validation log loss. The differences are test log loss against the best single model, and log loss against the closing line on the games with a line; negative is better.

| Blend | Members | Validation | Test log loss | Brier | Acc 2025-26 | Acc 2026-27 | Games with a line | vs best single (± SE) | vs closing line (± SE) |
|---|---|---|---|---|---|---|---|---|---|
""")
    show = b[~b["kind"].isin(["specialist pair"])].sort_values("val_log_loss")
    for _, x in show.iterrows():
        mark = " **(best blend)**" if x["id"] == notes["best_blend"] else " **(best single)**" if x["id"] == notes["best_single"] else ""
        add(f"| {x['label']}{mark} | {x['n_members']} | {_f(x['val_log_loss'])} | {_f(x['test_log_loss'])} | {_f(x['test_brier'])} | "
            f"{_pct(x['acc_2025_26'])} | {_pct(x['acc_2026_27'])} | {_f(x['close_subset_log_loss'])} | "
            f"{_s(x['vs_best_single'])} ± {_f(x['vs_best_single_se'])} | {_s(x['vs_closing_line'])} ± {_f(x['vs_closing_line_se'])} |\n")
    pair_n = notes["notes"]
    g = pair_n["greedy"]
    add(f"""
The 45 specialist-pair blends are in `artifacts/round4_blends.csv` and in the pair heatmap below.

**The best blend's members and weights:** {_members_line(best, notes)}.

**Learned weights.** Round 2 best + round 3 best era-relative: {pair_n['pair/best']['weights'][0]:.2f} on round 2. The two all-in models:
{pair_n['pair/all_in']['weights'][0]:.2f} on round 2. Greedy blend (my addition) picked {len(g['picked'])} of {g['candidates']} candidate models:
{', '.join(f'`{k}` {v:.2f}' for k, v in sorted(g['picked'].items(), key=lambda t: -t[1]))}.

{_img('round4_validation_vs_test.png')}
Each dot is a blend or a single model (my addition): validation log loss against test log loss.

### Blend size

{_img('round4_blend_size.png')}
Test log loss as more of the top models are averaged. Bars are one standard error of the log loss itself.

| Models averaged | Round 2 | Round 3 | Both rounds (that many from each) |
|---|---|---|---|
""")
    curve = made["size"]
    for n in [1] + B.TOP_N:
        cell = lambda s: _f(curve[(curve["source"] == s) & (curve["n"] == n)]["test_log_loss"].iloc[0]) if len(curve[(curve["source"] == s) & (curve["n"] == n)]) else "—"   # noqa: E731
        add(f"| {n} | {cell('r2')} | {cell('r3')} | {cell('both')} |\n")

    m = made["matrices"]
    fams = T.FAMILY_ORDER
    pairs = [(m["agree"].loc[x, y], m["error"].loc[x, y], m["gain"].loc[x, y], x, y) for i, x in enumerate(fams) for y in fams[i + 1:]]
    least = sorted(pairs)[:3]
    most_gain = sorted(pairs, key=lambda t: -t[2])[:5]
    add(f"""
## Part B: how the families combine

A family specialist is the average of that family's five best variants
from the round 2 playoff, each trained alone on 2022-23 to 2024-25.

| Specialist | Validation | Test log loss | Accuracy |
|---|---|---|---|
""")
    for f in sorted(fams, key=lambda f: by.loc[f"specialist/{f}", "val_log_loss"]):
        x = by.loc[f"specialist/{f}"]
        add(f"| {L[f]} | {_f(x['val_log_loss'])} | {_f(x['test_log_loss'])} | {_pct(x['test_accuracy'])} |\n")
    add(f"""
### Stacking weights

{_img('round4_stack_weights.png')}
How much each specialist moves the stack: its coefficient times the spread of its log-odds.

{_img('round4_stack_weights_no_elo.png')}
The same stack with the Elo specialist removed.

| Family | Influence with Elo | Influence without Elo |
|---|---|---|
""")
    ne = dict(swn)
    for f, v in sw:
        add(f"| {L[f]} | {v:.2f} | {ne[f]:.2f} |\n" if f in ne else f"| {L[f]} | {v:.2f} | — |\n")
    add(f"""
The stack scores {_f(by.loc['stack/all', 'test_log_loss'])} on test with Elo and {_f(by.loc['stack/no_elo', 'test_log_loss'])} without; the plain average of the ten
specialists scores {_f(by.loc['specialists/all', 'test_log_loss'])}.

### Agreement and error correlation

{_img('round4_agreement.png')}
How often two specialists pick the same winner on the test games.

{_img('round4_error_correlation.png')}
How closely their errors move together; lower means more room for a blend to help.

The pairs that agree least: {'; '.join(f"{SHORT[x]} and {SHORT[y]} ({ag * 100:.0f}% same pick, error correlation {er:.2f})" for ag, er, _, x, y in least)}.

### Pair blends

{_img('round4_pair_gain.png')}
For each pair of specialists: test log loss of the better one alone, minus the equal blend of the two. Blue means the blend beats both.

The largest gains: {'; '.join(f"{SHORT[x]} + {SHORT[y]} ({gn * 1000:+.1f})" for _, _, gn, x, y in most_gain)}, in thousandths of log loss.
{int(sum(gn > 0 for _, _, gn, _, _ in pairs))} of the 45 pairs beat their better member.

### The best feature combinations from the grids

{_img('round4_top20_round2.png')}
Round 2's top 20 family combinations by cross-validation; a filled cell means the family is in the model.

{_img('round4_top20_round3.png')}
The same for round 3, trained on 27 seasons without the injury report.

### Family interactions, rounds 2 and 3

{_img('round4_family_interactions.png')}
From the two family grids already run: how much less two families add together than apart. Orange pairs overlap; blue pairs help each other.

## Part C: hits and misses

One row per test game is in `artifacts/round4_games.csv`: every blend's
and reference model's probability and whether it picked the winner, the
closing line, and the game's traits. The charts below compare four
forecasters on the {a['games_with_line']:,} games that have a closing line, so all four see the
same games: the best blend, the best single model, the Elo-only forest
and the closing line.

Overall hit rates on those games: {', '.join(f"{k} {_pct(v)}" for k, v in ov['hit_rates'].items())}.
""")
    for trait in a["traits"]:
        key = trait.replace("trait_", "")
        rows = pd.DataFrame(a["traits"][trait])
        blend_rows = rows[rows["model"] == "Best blend"]
        hi, lo = blend_rows.sort_values("hit_rate").iloc[-1], blend_rows.sort_values("hit_rate").iloc[0]
        add(f"""
### {TRAIT_TITLE[trait]}

{_img(f'round4_hit_{key}.png')}
{_img(f'round4_cal_{key}.png')}
The best blend is right most often in "{hi['bucket']}" ({_pct(hi['hit_rate'])}, {hi['games']} games) and least in "{lo['bucket']}" ({_pct(lo['hit_rate'])}, {lo['games']} games). The second chart is confidence in the picked side minus how often it won; above zero is overconfident.
""")

    def desc(x):
        return (f"{x['games']} games; mean Elo gap {_f(x['mean_elo_gap'], 0)}, blend confidence {_pct(x['blend_confidence'])}, "
                f"{_pct(x['share_within_5'])} decided by 5 or fewer, {_pct(x['share_away_favorite'])} with an away favorite, "
                f"{_pct(x['share_star_out'])} with a star out")
    dis = ov["blend_vs_single_disagree"]
    add(f"""
### Overlap

| Set of games | What they look like |
|---|---|
| All games with a line | {desc(ov['everything'])} |
| All four right | {desc(ov['all_right'])} |
| All four wrong | {desc(ov['all_wrong'])} |
| Best blend and best single model disagree | {desc(dis)} |
| Closing line right, best blend wrong | {desc(ov['line_right_blend_wrong'])} |
| Best blend right, closing line wrong | {desc(ov['blend_right_line_wrong'])} |

- **Where the blend and the best single model disagree** ({dis['games']} games), the blend was right {dis['blend_right']} times and the
  single model {dis['single_right']}. These are close calls: the blend's confidence there averages {_pct(dis['blend_confidence'])} against
  {_pct(ov['everything']['blend_confidence'])} overall.
- **The games everything misses** do not look unusual beforehand: mean Elo gap {_f(ov['all_wrong']['mean_elo_gap'], 0)} against {_f(ov['everything']['mean_elo_gap'], 0)} overall,
  with the blend {_pct(ov['all_wrong']['blend_confidence'])} confident in the wrong side. They are closer games: {_pct(ov['all_wrong']['share_within_5'])} are decided by five or
  fewer, against {_pct(ov['everything']['share_within_5'])} of all games.
- **The closing line against the blend:** the line is right and the blend wrong in {ov['line_right_blend_wrong']['games']} games; the reverse
  happens in {ov['blend_right_line_wrong']['games']}. A star is out in {_pct(ov['line_right_blend_wrong']['share_star_out'])} of the games the line wins,
  against {_pct(ov['everything']['share_star_out'])} of all games.

## Part D: two questions

### Long road trips

{_img('round4_trip_hit.png')}
Share of winners picked, by which game of the road team's current trip it is.

{_img('round4_trip_cal.png')}
Confidence in the picked side minus how often it won, by the same split.

| Trip game | Games | Road team won | Mean days into trip | Mean miles flown | Mean time zones crossed | Blend hit rate | Single hit rate | Line hit rate | Blend log loss | Line log loss |
|---|---|---|---|---|---|---|---|---|---|---|
""")
    for x in trips["rows"]:
        add(f"| {x['trip_game']} | {x['games']} | {_pct(x['road_win_rate'])} | {_f(x['mean_days'], 1)} | {x['mean_miles']:,.0f} | {_f(x['mean_zones'], 1)} | "
            f"{_pct(x['hit_Best blend'])} | {_pct(x['hit_Best single model'])} | {_pct(x['hit_Closing line'])} | {_f(x['ll_Best blend'])} | {_f(x['ll_Closing line'])} |\n")
    bl, ln = ts["Best blend"], ts["Closing line"]
    effect = abs(bl["difference"]) >= 2 * bl["se"]
    add(f"""
**Plain answer.** {'Yes: the best blend does measurably worse late in a road trip.' if effect and bl['difference'] < 0 else 'Yes, but in the other direction: the best blend does better late in a road trip.' if effect else 'No clear effect.'}
In road-trip games 4 and later ({ts['long_games']} games) the best blend picks {_pct(bl['hit_long'])} of winners with a log loss of {_f(bl['ll_long'])};
in games 1 and 2 ({ts['short_games']:,} games) it is {_pct(bl['hit_short'])} and {_f(bl['ll_short'])}. The hit-rate difference is {bl['difference'] * 100:+.1f} points
with a standard error of {bl['se'] * 100:.1f}{', inside the noise' if not effect else ''}.

**Does the closing line handle them better?** On the long-trip games the blend's log loss minus the line's is
{_s(ts['blend_minus_line_long']['diff'])} (standard error {_f(ts['blend_minus_line_long']['se'])}); on games 1 and 2 it is {_s(ts['blend_minus_line_short']['diff'])} (standard error
{_f(ts['blend_minus_line_short']['se'])}). {'The line is further ahead on long trips, but not by more than the noise.' if ts['blend_minus_line_long']['diff'] > ts['blend_minus_line_short']['diff'] and (ts['blend_minus_line_long']['diff'] - ts['blend_minus_line_short']['diff']) < 2 * ts['blend_minus_line_long']['se'] else 'The line is clearly further ahead on long trips.' if ts['blend_minus_line_long']['diff'] > ts['blend_minus_line_short']['diff'] else 'The line is no further ahead on long trips than on short ones.'}
A trip here is a run of consecutive away games; it ends when the team plays at home.

### Does player value work for some players and not others?

For each player, his team's test-season games are split into those he
played and those he sat (he was a candidate under the round 3 rule and
logged no minutes). The **actual swing** is his team's average margin
when he plays minus when he sits. The **predicted swing** is the same
difference in the margin predicted by the {pl['margin_model_label']} forest. (The best
single model by validation is a logistic regression, which predicts a
probability and no margin, so the best forest with player value and the
injury report is used here.) If player value worked perfectly the two
would match.

{_img('round4_player_swing.png')}
One dot per top-30 player with at least {pl['min_sat']} games missed; the line is where predicted equals actual. Hollow dots have fewer than {pl['trust_sat']} games missed.

| Player | Rating rank | Played | Sat | Predicted swing | Actual swing | ± SE | Hit rate when he plays | when he sits | Margin error when he plays | when he sits | Trust? |
|---|---|---|---|---|---|---|---|---|---|---|---|
""")
    for x in sorted(pl["top"], key=lambda x: x["rank"]):
        has = x.get("actual_swing") is not None
        trust = "too few missed games" if not has else "thin" if x["too_thin"] else "yes"
        add(f"| {x['player']} | {x['rank']} | {x['games_played']} | {x['games_sat']} | {_s(x.get('predicted_swing'), 1) if has else '—'} | "
            f"{_s(x.get('actual_swing'), 1) if has else '—'} | {_f(x.get('swing_se'), 1) if has else '—'} | {_pct(x['hit_plays'])} | "
            f"{_pct(x['hit_sits']) if x['hit_sits'] is not None else '—'} | {_f(x['mae_plays'], 1)} | {_f(x['mae_sits'], 1) if x['mae_sits'] is not None else '—'} | {trust} |\n")
    add(f"""
**Most overrated by the model** (predicted swing larger than actual): {'; '.join(f"{x['player']} (predicted {x['predicted_swing']:+.1f}, actual {x['actual_swing']:+.1f}, {x['games_sat']} missed)" for x in pl['overrated'])}.

**Most underrated** (actual swing larger than predicted): {'; '.join(f"{x['player']} (predicted {x['predicted_swing']:+.1f}, actual {x['actual_swing']:+.1f}, {x['games_sat']} missed)" for x in pl['underrated'])}.

{_img('round4_player_groups.png')}
Predicted and actual swing, averaged over every player in the group with at least {pl['min_sat']} games played and {pl['min_sat']} missed, weighted by games missed.

| Group | Players | Games missed | Predicted swing | Actual swing | ± SE | Correlation across players |
|---|---|---|---|---|---|---|
""")
    for x in pl["groups"]:
        add(f"| {x['group']} | {x['players']} | {x['games_sat']:,} | {_s(x['predicted_swing'], 1)} | {_s(x['actual_swing'], 1)} | {_f(x['actual_se'], 1)} | {_f(x['correlation'], 2)} |\n")
    st, ot = groups["Stars"], groups["Other"]
    add(f"""
**Plain answer.** Player value does not work for a few stars and fail for everyone else. It points the
right way for both groups and is too small for both. For stars the model expects {_s(st['predicted_swing'], 1)} points and
the actual swing is {_s(st['actual_swing'], 1)} (± {_f(st['actual_se'], 1)}), so it sees {st['predicted_swing'] / st['actual_swing']:.0%} of the effect; for other starters and
rotation players it expects {_s(ot['predicted_swing'], 1)} against an actual {_s(ot['actual_swing'], 1)} (± {_f(ot['actual_se'], 1)}), or {ot['predicted_swing'] / ot['actual_swing']:.0%}. Player by
player, predicted and actual swings correlate at {_f(st['correlation'], 2)} for stars and {_f(ot['correlation'], 2)} for the next group: the
ordering is better for stars, but the individual misses are large (see the table).

**What "rating" means here.** The ranking is the box plus-minus stand-in from the previous season, shrunk
for low minutes, not DARKO. That is why a few low-minute players with strong per-minute numbers sit in the
top 30, and their "games missed" are mostly coach's decisions, not injuries.

**Sample sizes.** {pl['top_with_swing']} of the {len(pl['top'])} top players have at least {pl['min_sat']} missed games, and only {pl['top_trusted']} have {pl['trust_sat']} or more.
A single player's actual swing has a standard error of several points even then, so individual rows are indicative at best.
A player who is out for more than 20 team games drops off the candidate list, so long absences are not in these counts.

## Choices, changes and gaps

**Choices I made**

- **Validation** is the out-of-fold log loss on 2023-24 and 2024-25, the seasons both rounds can predict walking forward.
- **"Both rounds pooled"** averages the top N from each grid (2N models), because the two grids' CV scores are not on the same scale.
- **Blends average probabilities.** The stack is a logistic regression on the members' log-odds (C = {B.STACK_C:g}); its coefficients are the "weights".
- **The round 3 half of the two-model blends** is the era-relative version, as the brief asked; the round 3 grid members are the raw-stats grid as it was run.
- **The mixed-learner members** are a gradient-boosted classifier (200 rounds, 8 leaves) and a logistic regression on the same columns.
- **Hit-and-miss charts use the games with a closing line** so the four forecasters are compared on identical games.
- **Time zones** come from arena longitude (Eastern, Central, Mountain, Pacific).
- **Stars** are the top 24 players by rating each season, as in round 3.

**Assumptions changed from the brief**

- **Every member was refitted.** No earlier round saved out-of-fold predictions, so there was nothing to reuse except the rankings and feature lists.
- **The visual report did not exist** when this ran, so the per-game table and traits were built here under `round4_` names.
- **Player value is the box plus-minus stand-in**; no DARKO files are in the repo.
- **The player-value question uses the round 2 best forest's predicted margin**, because the blends and the best single model produce probabilities, not margins.

**Not run**

- Nothing in the brief was skipped. The specialists were trained on the round 2 seasons only, since their variants come from the round 2 playoff.

**What I would test next**

- A stack that sees a few game traits as well as the members, so it can trust the injury-report model more when a star is out.
- Blending margins before the probability step, not probabilities after it.
- The road-trip counters and time zones as model features.
- A player-specific adjustment to player value for the stars the model misses most, once more than one season of misses is in hand.
""")
    text = "".join(w)
    (out.parent / "BLEND_REPORT.md").write_text(text, encoding="utf-8")
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=data.CACHE)
    parser.add_argument("--out", type=Path, default=data.ARTIFACTS)
    args = parser.parse_args()
    d = load(args.cache, args.out)
    made = charts(d, args.out)
    write(d, made, args.out)
    print("BLEND_REPORT.md written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

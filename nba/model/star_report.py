"""Round 5 charts, tables and write-up: nba/model/STAR_ABSENCE_REPORT.md.

Everything is drawn from the files the other phases left on disk;
nothing is fitted here.

    python -m nba.model.round5 report --cache <dir>

Chart rules: one metric per chart, a short title, readable labels, no
notes on the plot, and one colour per model wherever it appears.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import star_data as SD
from . import star_game as SG
from . import star_inputs as SI
from . import star_play as SP

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PLAY_COLOR = {"report": "#257de0", "history": "#f47230", "full": "#00b894"}
PLAY_LABEL = {"report": "Report only", "history": "History only", "full": "Full"}
GAME_COLOR = {"round2": "#6a4ce2", "new": "#008a17", "closing": INK}
GAME_LABEL = {"round2": "Round 2 best", "new": "New model", "closing": "Closing line"}
SWING_COLOR, ACTUAL_COLOR, OTHER_COLOR = "#e24d8b", "#9a9a9a", "#c9c9c9"
RANKS = ["Top player", "Second player", "Third player"]
PREFIX = "round5_"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": INK, "legend.frameon": False,
                         "figure.facecolor": "white", "axes.titlesize": 12, "axes.titlelocation": "left"})
    return plt


def _clean(ax, grid="y"):
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)


def _save(fig, out: Path, name: str) -> str:
    import matplotlib.pyplot as plt
    fig.tight_layout()
    fig.savefig(out / f"{PREFIX}{name}.png", dpi=150)
    plt.close(fig)
    return f"{PREFIX}{name}.png"


def _legend(ax, n: int, below: float = -0.16):
    ax.legend(fontsize=8.5, ncol=n, loc="upper center", bbox_to_anchor=(0.5, below))


# --------------------------------------------------------------------------
# play-model charts
# --------------------------------------------------------------------------
def chart_calibration(cal: dict, rows: str, out: Path, name: str, title: str) -> str:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1)
    for v, color in PLAY_COLOR.items():
        t = pd.DataFrame(cal[v][rows])
        ax.plot(t["predicted"], t["actual"], color=color, lw=2, marker="o", ms=6, label=PLAY_LABEL[v])
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
    ax.set_xlabel("predicted chance of playing"); ax.set_ylabel("share who played")
    ax.set_title(title); _legend(ax, 3); _clean(ax, "both")
    return _save(fig, out, name)


def chart_versions(table: pd.DataFrame, groups: list[str], group_col: str, value: str, out: Path, name: str,
                   title: str, ylabel: str, versions=("report", "history", "full"), labels=None, colors=None) -> str:
    """Grouped bars: one group per entry of `groups`, one bar per version."""
    plt = _plt()
    labels, colors = labels or PLAY_LABEL, colors or PLAY_COLOR
    fig, ax = plt.subplots(figsize=(max(5.6, 1.25 * len(groups) + 2.2), 3.8))
    width = 0.8 / len(versions)
    t = table.set_index(group_col)
    for k, v in enumerate(versions):
        col = value.format(v=v)
        vals = [t.loc[g, col] if g in t.index else np.nan for g in groups]
        ax.bar(np.arange(len(groups)) + (k - (len(versions) - 1) / 2) * width, vals, width * 0.92,
               color=colors[v], label=labels[v])
    ax.set_xticks(range(len(groups)), groups, fontsize=9)
    ax.set_ylabel(ylabel); ax.set_title(title); _legend(ax, len(versions)); _clean(ax)
    return _save(fig, out, name)


def chart_bars(labels: list[str], values: list[float], out: Path, name: str, title: str, xlabel: str,
               color: str, errors=None, colors=None, legend=None, zero_line: bool = False) -> str:
    """Ranked horizontal bars, largest on top."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.6, max(2.6, 0.2 * len(labels) + 1.2)))
    pos = np.arange(len(labels))[::-1]
    ax.barh(pos, values, height=0.7, color=colors or color, xerr=errors, ecolor=MUTED,
            error_kw={"lw": 1, "capsize": 2} if errors is not None else None)
    ax.set_yticks(pos, labels, fontsize=8.5 if len(labels) < 40 else 7.5)
    ax.set_ylim(-0.7, len(labels) - 0.3)
    if zero_line:
        ax.axvline(0, color=AXIS, lw=1)
    ax.set_xlabel(xlabel); ax.set_title(title); _clean(ax, "x")
    if legend:
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=c, label=l) for l, c in legend.items()], fontsize=8.5, loc="lower right")
    return _save(fig, out, name)


def chart_months(monthly: pd.DataFrame, out: Path) -> str:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(monthly))
    for v, color in PLAY_COLOR.items():
        ax.plot(x, monthly[v], color=color, lw=2, marker="o", ms=4, label=PLAY_LABEL[v])
    step = max(1, len(monthly) // 12)
    ax.set_xticks(x[::step], monthly["month"].iloc[::step], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("log loss"); ax.set_title("Play-model log loss by month"); _legend(ax, 3, -0.3); _clean(ax)
    return _save(fig, out, "play_by_month")


# --------------------------------------------------------------------------
# swing charts
# --------------------------------------------------------------------------
def chart_swing(stars: pd.DataFrame, out: Path, shown: int = 45) -> str:
    plt = _plt()
    top = stars.sort_values("weight", ascending=False).head(shown)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    lo = min(top["actual"].min(), top["predicted"].min()) - 1.5
    hi = max(top["actual"].max(), top["predicted"].max()) + 1.5
    ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1)
    ax.axhline(0, color=GRID, lw=1); ax.axvline(0, color=GRID, lw=1)
    ax.scatter(top["predicted"], top["actual"], s=46, color=SWING_COLOR, edgecolors="white", linewidths=1)
    for _, r in top.iterrows():
        ax.annotate(r["player"], (r["predicted"], r["actual"]), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
    ax.set_xlim(min(lo, -1), max(top["predicted"].max() + 2.5, 6)); ax.set_ylim(lo, hi)
    ax.set_xlabel("predicted swing in team margin when he sits (points)")
    ax.set_ylabel("actual swing in team margin, plays minus sits (points)")
    ax.set_title("Swing when a star sits: predicted against actual"); _clean(ax, None)
    return _save(fig, out, "swing")


def chart_swing_groups(groups: pd.DataFrame, out: Path) -> str:
    plt = _plt()
    g = groups.set_index("group").reindex(RANKS + ["All three"]).reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(g))
    ax.bar(x - 0.2, g["predicted"], 0.38, color=SWING_COLOR, label="Predicted")
    ax.bar(x + 0.2, g["actual"], 0.38, color=ACTUAL_COLOR, yerr=g["actual_se"], capsize=3, ecolor=MUTED, label="Actual")
    ax.set_xticks(x, g["group"]); ax.axhline(0, color=AXIS, lw=1)
    ax.set_ylabel("swing in team margin (points)"); ax.set_title("Swing when a star sits, by rank on the team")
    _legend(ax, 2); _clean(ax)
    return _save(fig, out, "swing_groups")


def chart_swing_tuning(tuned: dict, out: Path) -> str:
    plt = _plt()
    grid = pd.DataFrame(tuned["grid"])
    shades = ["#cce3fd", "#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for (decay, part), color in zip(grid.groupby("decay"), shades):
        part = part.sort_values("k")
        ax.plot(np.arange(len(part)), part["loss"], color=color, lw=2, marker="o", ms=5, label=f"decay {decay:g}")
    ks = sorted(grid["k"].unique())
    ax.set_xticks(range(len(ks)), [f"{k:g}" for k in ks])
    ax.set_xlabel("games the rating prior counts for (k)"); ax.set_ylabel("weighted squared error")
    ax.set_title("Choosing the shrinkage on seasons up to 2024-25"); _legend(ax, 4, -0.2); _clean(ax)
    return _save(fig, out, "swing_tuning")


def chart_implied(swing: list[dict], new: str, out: Path) -> str:
    plt = _plt()
    g = pd.DataFrame(swing)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(g))
    ax.bar(x - 0.27, g["r2_refit"], 0.26, color=GAME_COLOR["round2"], label="Round 2 best expects")
    ax.bar(x, g[new], 0.26, color=GAME_COLOR["new"], label="New model expects")
    ax.bar(x + 0.27, g["actual"], 0.26, color=ACTUAL_COLOR, yerr=g["actual_se"], capsize=3, ecolor=MUTED, label="Actual")
    ax.set_xticks(x, ["Stars\n(top 24 by rating)", "Other starters\nand rotation"][:len(g)])
    ax.axhline(0, color=AXIS, lw=1); ax.set_ylabel("swing in team margin, plays minus sits (points)")
    ax.set_title("What the game model expects when a player sits"); _legend(ax, 3, -0.2); _clean(ax)
    return _save(fig, out, "implied_swing")


# --------------------------------------------------------------------------
# game-model charts
# --------------------------------------------------------------------------
def chart_star_out(star_out: pd.DataFrame, value: str, scale: float, out: Path, name: str, title: str,
                   ylabel: str, floor: float | None = None) -> str:
    plt = _plt()
    t = star_out[star_out["model"].isin(GAME_COLOR)]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    width = 0.8 / 3
    for k, m in enumerate(GAME_COLOR):
        part = t[t["model"] == m].set_index("group").reindex(SG.GROUPS)
        ax.bar(np.arange(4) + (k - 1) * width, part[value] * scale, width * 0.92, color=GAME_COLOR[m], label=GAME_LABEL[m])
    ax.set_xticks(range(4), [SG.GROUP_LABEL[g] for g in SG.GROUPS], fontsize=9)
    if floor is not None:
        ax.set_ylim(floor, None)
    ax.set_ylabel(ylabel); ax.set_title(title); _legend(ax, 3); _clean(ax)
    return _save(fig, out, name)


def chart_arms(rows: pd.DataFrame, value: str, out: Path, name: str, title: str, xlabel: str) -> str:
    r = rows.dropna(subset=[value]).sort_values(value)
    colors = [GAME_COLOR.get(k, OTHER_COLOR) for k in r["key"]]
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8.6, 0.3 * len(r) + 1.4))
    pos = np.arange(len(r))[::-1]
    ax.barh(pos, r[value], height=0.68, color=colors)
    ax.set_yticks(pos, r["label"], fontsize=8.5)
    lo, hi = r[value].min(), r[value].max()
    ax.set_xlim(lo - 0.35 * (hi - lo) - 1e-4, hi + 0.08 * (hi - lo) + 1e-4)
    ax.set_xlabel(xlabel); ax.set_title(title); _clean(ax, "x")
    from matplotlib.patches import Patch
    present = [k for k in GAME_COLOR if k in set(r["key"])]
    ax.legend(handles=[Patch(color=GAME_COLOR[k], label=GAME_LABEL[k]) for k in present]
              + [Patch(color=OTHER_COLOR, label="Other arms")], fontsize=8.5, loc="lower right")
    return _save(fig, out, name)


def chart_cv_test(rows: pd.DataFrame, out: Path) -> str:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 5))
    r = rows[rows["cv_log_loss"].notna()]
    other = ~r["key"].isin(GAME_COLOR)
    ax.scatter(r.loc[other, "cv_log_loss"], r.loc[other, "test_log_loss"], s=46, color=OTHER_COLOR, label="Other arms")
    for key in ("new",):
        part = r[r["key"] == key]
        ax.scatter(part["cv_log_loss"], part["test_log_loss"], s=60, color=GAME_COLOR[key], label=GAME_LABEL[key])
    ref = r[r["model"] == "r2_refit"]
    ax.scatter(ref["cv_log_loss"], ref["test_log_loss"], s=60, color=GAME_COLOR["round2"], label="Round 2 best, refitted")
    ax.set_xlabel("log loss on the training seasons (forward-chained)"); ax.set_ylabel("log loss on the test games")
    ax.set_title("Training-season score against test score"); ax.legend(fontsize=8.5, loc="best"); _clean(ax, "both")
    return _save(fig, out, "game_cv_vs_test")


# --------------------------------------------------------------------------
# data behind the report
# --------------------------------------------------------------------------
def load(cache: Path, out: Path, rule: str = "rating") -> dict:
    from . import round5 as R5
    p = R5.paths(cache, rule)
    table, preds = R5.load_play(cache, rule)
    d = {"paths": p, "table": table, "preds": preds, "games": R5.test_games(out),
         "base_info": json.loads((p["rule"] / "base.json").read_text()),
         "play": json.loads((p["rule"] / "play_results.json").read_text()),
         "tuned": json.loads((p["rule"] / "swing_tune.json").read_text()),
         "swing_stars": pd.read_csv(p["rule"] / "swing_stars.csv"),
         "swing_groups": pd.read_csv(p["rule"] / "swing_groups.csv"),
         "swing": pd.read_parquet(p["swing"]),
         "game": json.loads((p["game"] / "results.json").read_text()),
         "star_out": pd.read_csv(p["game"] / "star_out.csv"),
         "game_preds": pd.read_parquet(p["game"] / "predictions.parquet"),
         "names": R5.load_base(cache)["names"]}
    leak = p["rule"] / "leak.json"
    d["leak"] = json.loads(leak.read_text()) if leak.exists() else None
    d["chances"], _ = SP.chosen(table, preds)
    d["test"] = SP.test_rows(table, set(d["games"]["game_id"]))
    return d


def monthly(d: dict) -> pd.DataFrame:
    """Walk-forward log loss of the three versions by calendar month, 2022-23 on."""
    t = d["table"]
    ok = (t["played"].notna() & (t["season"] >= min(SP.TRAIN_SEASONS))).to_numpy()
    y = t["played"].to_numpy(float)
    month = t["date"].dt.to_period("M").astype(str).to_numpy()
    rows = []
    for m in sorted(set(month[ok])):
        pick = ok & (month == m)
        if pick.sum() < 200:
            continue
        rows.append({"month": m, "n": int(pick.sum()),
                     **{v: SP.log_loss(y[pick], d["chances"][v][pick]) for v in PLAY_COLOR}})
    return pd.DataFrame(rows)


def play_rows(d: dict) -> list[dict]:
    """One row per walk-forward play model, scored on the test rows of each rank."""
    t, test = d["table"], d["test"]
    y, rank = t["played"].to_numpy(float), t["rank"].to_numpy()
    train = (t["season"].isin(SP.TRAIN_SEASONS) & t["played"].notna()).to_numpy()
    choice = d["play"]["choice"]
    rows = []
    for spec in SP.specs():
        p = d["preds"].get(spec["id"])
        if p is None:
            continue
        row = {"stage": "play model", "model": spec["id"], "source": "brief" if spec["version"] in SP.MAIN else "mine",
               "label": (f"{SP.VERSION_LABEL[spec['version']]}, {spec['kind']}, "
                         f"{'pooled over ranks 1-3' if spec['scope'] == 'pooled' else spec['scope'] + ' player only'}")
               if spec["version"] != "counts" else
               f"History only without counts{'' if spec['count'] == 'none' else ' + ' + SI.LABELS[spec['count']]}, boosting, pooled",
               "learner": spec["kind"], "inputs": len(spec["cols"]) + (30 if spec.get("team") else 0),
               "chosen": bool(spec["scope"] == "pooled" and choice.get(spec["version"], {}).get("kind") == spec["kind"])}
        ok = train & ~np.isnan(p)
        row["selection_log_loss"] = SP.log_loss(y[ok], p[ok])
        for name, r in (("top", 1), ("second", 2), ("third", 3)):
            m = test & (rank == r) & ~np.isnan(p)
            if m.any():
                s = SP.score(y[m], p[m])
                row[f"n_{name}"], row[f"log_loss_{name}"], row[f"brier_{name}"] = s["n"], s["log_loss"], s["brier"]
        m = test & ~np.isnan(p)
        s = SP.score(y[m], p[m])
        row["test_n"], row["test_log_loss"], row["test_brier"], row["test_accuracy"] = (
            s["n"], s["log_loss"], s["brier"], s["accuracy"])
        rows.append(row)
    return rows


def game_rows(d: dict) -> list[dict]:
    g = d["game"]
    rows = []
    for r in g["references"] + g["rows"]:
        row = {"stage": "game model", "model": r["model"], "label": r["label"], "source": r["source"],
               "learner": "random forest" if r["source"] in ("brief", "mine", "reference", "earlier round") else "",
               "inputs": r.get("features"), "chosen": r["model"] == g["new_model"],
               "selection_log_loss": r.get("cv_log_loss"), "selection_seed_sd": r.get("cv_log_loss_seed_sd"),
               "selection_vs_refit": r.get("cv_vs_refit"), "selection_vs_refit_se": r.get("cv_vs_refit_se"),
               "test_n": r.get("test_games"), "test_log_loss": r.get("test_log_loss"), "test_brier": r.get("test_brier"),
               "test_accuracy": r.get("test_accuracy"), "accuracy_2025_26": r.get("accuracy_2025_26"),
               "accuracy_2026_27": r.get("accuracy_2026_27"), "lined_games": r.get("lined_games"),
               "lined_log_loss": r.get("lined_log_loss"), "lined_accuracy": r.get("lined_accuracy"),
               "vs_round2": r.get("vs_round2"), "vs_round2_se": r.get("vs_round2_se"),
               "vs_round2_lined": r.get("vs_round2_lined"), "vs_round2_lined_se": r.get("vs_round2_lined_se"),
               "vs_closing_line": r.get("vs_closing_line"), "vs_closing_line_se": r.get("vs_closing_line_se"),
               "test_log_loss_seed_mean": r.get("test_log_loss_seed_mean"),
               "test_log_loss_seed_sd": r.get("test_log_loss_seed_sd")}
        rows.append(row)
    return rows


RESULT_COLUMNS = [
    ("stage", "play model or game model."),
    ("model", "Model id. Play models: version/learner/rows it was fitted on (`counts/...` are the count study). Game models: the arm."),
    ("label", "Plain-language name."),
    ("source", "brief = asked for in the brief; mine = an addition of mine; reference, earlier round, market = comparison rows."),
    ("learner", "logistic, boosting, or random forest."),
    ("inputs", "Number of input columns."),
    ("chosen", "Play models: the learner the training seasons preferred for that version (pooled model). Game models: the arm named \"the new model\"."),
    ("selection_log_loss", "SELECTION. Play models: walk-forward log loss on 2022-23 to 2024-25. Game models: forward-chained log loss on the same seasons (mean of five forest seeds)."),
    ("selection_seed_sd", "Game models: spread of that number over the five seeds."),
    ("selection_vs_refit", "Game models: training-season log loss minus the refitted round 2 best, paired. Negative = better."),
    ("selection_vs_refit_se", "Standard error of that difference."),
    ("test_n", "REPORT ONLY. Rows scored: star rows of the 1,511 test games (play), or test games (game)."),
    ("test_log_loss", "REPORT ONLY. Log loss on them."),
    ("test_brier", "REPORT ONLY. Brier score."),
    ("test_accuracy", "REPORT ONLY. Share called right at 50%."),
    ("n_top", "Play models: test rows of the team's top player."),
    ("log_loss_top", "Play models: log loss on those rows."),
    ("brier_top", "Play models: Brier score on those rows."),
    ("n_second", "Play models: test rows of the second player."),
    ("log_loss_second", "Play models: log loss on those rows."),
    ("brier_second", "Play models: Brier score on those rows."),
    ("n_third", "Play models: test rows of the third player."),
    ("log_loss_third", "Play models: log loss on those rows."),
    ("brier_third", "Play models: Brier score on those rows."),
    ("accuracy_2025_26", "Game models: accuracy on the 1,230 games of 2025-26."),
    ("accuracy_2026_27", "Game models: accuracy on the 281 games of 2026-27 to date."),
    ("lined_games", "Game models: test games with a closing line."),
    ("lined_log_loss", "Game models: log loss on those games."),
    ("lined_accuracy", "Game models: accuracy on those games."),
    ("vs_round2", "Game models: test log loss minus the round 2 best forest's (as saved in round4_games.csv), paired bootstrap. Negative = better."),
    ("vs_round2_se", "Standard error of that difference."),
    ("vs_round2_lined", "The same on the games with a line."),
    ("vs_round2_lined_se", "Standard error of that difference."),
    ("vs_closing_line", "Game models: log loss minus the closing line's on the games with a line. Negative = better than the line."),
    ("vs_closing_line_se", "Standard error of that difference."),
    ("test_log_loss_seed_mean", "Game models: mean test log loss over five forest seeds (the headline number is the seed every earlier round used)."),
    ("test_log_loss_seed_sd", "Spread over those seeds."),
]

STAR_GAME_COLUMNS = [
    ("game_id", "ESPN game id."), ("date", "US-eastern date of the game."), ("season", "Season by end year (2026 = 2025-26)."),
    ("team", "The star's team."), ("opponent", "The other team."), ("home", "1 if his team is at home."),
    ("athlete_id", "ESPN athlete id."), ("player", "Name."),
    ("rank", "His rank on the team that night by rating: 1, 2 or 3."),
    ("rating", "The rating he was ranked on, as of the first of the month."),
    ("status", "Tonight's status in the last report at least an hour before tip; None = not listed."),
    ("reason", "The report's reason text, when listed."),
    ("body_part", "Body part read from the reason."),
    ("played", "TARGET. 1 if he logged a minute, 0 if not; blank for a game not played yet."),
    ("in_test", "1 if the game is one of the 1,511 test games."),
    ("p_report", "Chance he plays, report-only model (weekly walk-forward)."),
    ("p_history", "Chance he plays, history-only model: nothing from tonight's report."),
    ("p_full", "Chance he plays, full model."),
    ("p_day_before", "Mine: history plus the previous day's report."),
    ("p_tonight", "Mine: everything on tonight's report and no history."),
    ("swing", "Points of team margin his absence is estimated to cost (shrunk on/off swing), from earlier games only."),
    ("rating_swing", "The same from the rating alone: rating above replacement times his share of a game."),
    ("swing_games", "Games the on/off evidence behind `swing` is worth."),
]


def write_csvs(d: dict, out: Path) -> dict:
    results = pd.DataFrame(play_rows(d) + game_rows(d))
    results = results[[c for c, _ in RESULT_COLUMNS]]
    results.to_csv(out / f"{PREFIX}results.csv", index=False)

    t = d["table"]
    keep = (t["season"] >= min(SP.TRAIN_SEASONS)).to_numpy()
    sg = pd.DataFrame({
        "game_id": t["game_id"], "date": t["date"].dt.strftime("%Y-%m-%d"), "season": t["season"], "team": t["team"],
        "opponent": t["opp"], "home": (t["side"] == "home").astype(int), "athlete_id": t["athlete_id"],
        "rank": t["rank"].astype(int), "rating": t["value"].round(3), "status": t["status"],
        "reason": t["reason_text"], "body_part": t["body_part"], "played": t["played"],
        "in_test": t["game_id"].isin(set(d["games"]["game_id"])).astype(int)})
    for v in ("report", "history", "full", "day_before", "tonight"):
        sg[f"p_{v}"] = np.round(d["chances"][v], 5)
    sw = d["swing"][["game_id", "team", "athlete_id", "swing", "rating_swing", "n_swing"]].rename(
        columns={"n_swing": "swing_games"})
    sg = sg.merge(sw, on=["game_id", "team", "athlete_id"], how="left").merge(d["names"], on="athlete_id", how="left")
    for c in ("swing", "rating_swing", "swing_games"):
        sg[c] = sg[c].round(3)
    sg = sg[keep][[c for c, _ in STAR_GAME_COLUMNS]]
    sg.to_csv(out / f"{PREFIX}star_games.csv", index=False)

    d["star_out"].to_csv(out / f"{PREFIX}star_out.csv", index=False)
    d["swing_stars"].to_csv(out / f"{PREFIX}swing_stars.csv", index=False)

    lines = ["# Columns of the round 5 files", "",
             "SELECTION columns chose a learner or an arm; REPORT ONLY columns never chose anything.", "",
             "## round5_results.csv", "", "One row per model: every walk-forward play model, then every game-model arm "
             "with the earlier rounds' reference rows.", "", "| Column | Meaning |", "|---|---|"]
    lines += [f"| `{c}` | {m} |" for c, m in RESULT_COLUMNS]
    lines += ["", "## round5_star_games.csv", "", f"One row per star per team game from 2022-23 on ({len(sg):,} rows). "
              "Every chance is from a model fitted on earlier weeks only.", "", "| Column | Meaning |", "|---|---|"]
    lines += [f"| `{c}` | {m} |" for c, m in STAR_GAME_COLUMNS]
    lines += ["", "## round5_star_out.csv", "", "One row per star-out group per model, on the test games with a closing line.",
              "", "| Column | Meaning |", "|---|---|",
              "| `group` | Round 4's `trait_star_out` (a top-24 player by rating sat), plus `any star out` and `all games`. |",
              "| `model` | round2 = round 2 best forest, new = this round's new model, closing = closing line, blend = round 4 best blend, others = named arms. |",
              "| `games` | Games in the group. |", "| `hit_rate` | Share of winners picked. |",
              "| `hit_rate_se` | Its standard error. |", "| `log_loss` | Log loss in the group. |",
              "| `log_loss_vs_round2`, `log_loss_vs_round2_se` | Log loss minus round 2 best's on the same games, paired bootstrap, and its standard error. |",
              "| `hit_rate_vs_round2`, `hit_rate_vs_round2_se` | The same for the hit rate. |",
              "| `log_loss_vs_closing_line`, `hit_rate_vs_closing_line` (+ `_se`) | The same against the closing line. |",
              "", "## round5_swing_stars.csv", "", "One row per star with test games both played and sat.",
              "", "| Column | Meaning |", "|---|---|",
              "| `athlete_id`, `player`, `team` | Who, and the team he had most of those games with. |",
              "| `rank` | His usual rank on the team in those games. |",
              "| `games_played`, `games_sat` | Test games he played and sat while one of the team's three stars. |",
              "| `weight` | Games his on/off difference is worth: played x sat / (played + sat), summed over team-seasons. |",
              "| `actual` | Team's adjusted margin when he played minus when he sat, inside each team-season. |",
              "| `actual_se` | Rough standard error of `actual`. |",
              "| `predicted` | The shrunk swing as it stood at his first test game of each team-season. |",
              "| `predicted_when_sat` | Mean of the estimate over the games he sat (it updates through a season). |",
              "| `predicted_prior` | The scaled rating swing alone. |",
              "| `predicted_rating` | The plain rating swing (unscaled). |",
              "| `predicted_raw` | His raw on/off swing from earlier seasons, unshrunk. |"]
    (out / f"{PREFIX}columns.md").write_text("\n".join(lines) + "\n")
    return {"results": len(results), "star_games": len(sg)}

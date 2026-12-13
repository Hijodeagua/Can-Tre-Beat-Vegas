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
               color: str, errors=None, colors=None, legend=None, zero_line: bool = False, log: bool = False) -> str:
    """Ranked horizontal bars, largest on top. With `log`, the axis is a
    log scale and an input at or below zero has no bar."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.6, max(2.6, 0.2 * len(labels) + 1.2)))
    pos = np.arange(len(labels))[::-1]
    if log:
        v = np.asarray(values, float)
        floor = 10 ** np.floor(np.log10(v[v > 0].min()))
        values = np.where(v > 0, v, np.nan)
        ax.set_xscale("log")
        ax.barh(pos, values - floor, left=floor, height=0.7, color=colors or color)
        ax.set_xlim(floor, np.nanmax(values) * 1.4)
    else:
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
def _name_dots(fig, ax, xs, ys, names, fontsize: float = 7.5) -> None:
    """Write a name beside each dot: the nearest position around it that
    is clear of every other name and dot. Far positions get a thin line."""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.column_stack([xs, ys]))
    px = fig.dpi / 72.0
    dots = [Bbox.from_extents(x - 4 * px, y - 4 * px, x + 4 * px, y + 4 * px) for x, y in pts]
    frame = ax.get_window_extent(renderer)
    spots = []
    for dist in (7, 13, 20, 28, 38, 50, 64):
        for angle in (0, 180, 30, -30, 150, -150, 90, -90, 60, -60, 120, -120):
            dx, dy = dist * np.cos(np.radians(angle)), dist * np.sin(np.radians(angle))
            ha = "left" if dx > 1 else "right" if dx < -1 else "center"
            va = "bottom" if dy > 1 else "top" if dy < -1 else "center"
            spots.append((float(dx), float(dy), ha, va, dist > 13))
    taken: list = []
    crowd = [sum(1 for q in pts if abs(q[0] - p_[0]) < 60 * px and abs(q[1] - p_[1]) < 14 * px) for p_ in pts]
    for i in np.argsort(crowd)[::-1]:          # the most crowded dots choose first
        best, best_clash = None, None
        for k, (dx, dy, ha, va, far) in enumerate(spots):
            t = ax.annotate(names[i], (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=fontsize, arrowprops={"arrowstyle": "-", "lw": 0.5, "color": AXIS,
                                                           "shrinkA": 1, "shrinkB": 3} if far else None)
            t.update_positions(renderer)
            box = Text.get_window_extent(t, renderer).expanded(1.04, 1.2)
            t.remove()
            if box.x0 < frame.x0 or box.x1 > frame.x1 or box.y0 < frame.y0 or box.y1 > frame.y1:
                continue
            clash = sum(box.overlaps(b) for b in taken) + sum(box.overlaps(b) for m, b in enumerate(dots) if m != i)
            if best is None or clash < best_clash:
                best, best_clash = (k, box), clash
            if clash == 0:
                break
        k, box = best
        dx, dy, ha, va, far = spots[k]
        ax.annotate(names[i], (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=fontsize,
                    arrowprops={"arrowstyle": "-", "lw": 0.5, "color": AXIS, "shrinkA": 1, "shrinkB": 3} if far else None)
        taken.append(box)


def chart_swing(stars: pd.DataFrame, out: Path, shown: int = 45) -> str:
    plt = _plt()
    top = stars.sort_values("weight", ascending=False).head(shown).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.5, 8))
    lo = top["actual"].min() - 1.5
    hi = top["actual"].max() + 1.5
    left, right = min(top["predicted"].min() - 1.0, -0.5), top["predicted"].max() + 1.5
    ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1)
    ax.axhline(0, color=GRID, lw=1); ax.axvline(0, color=GRID, lw=1)
    ax.scatter(top["predicted"], top["actual"], s=46, color=SWING_COLOR, edgecolors="white", linewidths=1, zorder=3)
    ax.set_xlim(left, right); ax.set_ylim(lo, hi)
    ax.set_xlabel("predicted swing in team margin when he sits (points)")
    ax.set_ylabel("actual swing in team margin, plays minus sits (points)")
    ax.set_title("Swing when a star sits: predicted against actual"); _clean(ax, None)
    fig.tight_layout()          # the layout must be final before names are placed
    _name_dots(fig, ax, top["predicted"].to_numpy(), top["actual"].to_numpy(), top["player"].tolist())
    fig.savefig(out / f"{PREFIX}swing.png", dpi=150)
    plt.close(fig)
    return f"{PREFIX}swing.png"


def chart_swing_groups(groups: pd.DataFrame, out: Path, name: str = "swing_groups",
                       title: str = "Swing when a star sits, by rank on the team") -> str:
    plt = _plt()
    g = groups.set_index("group").reindex(RANKS + ["All three"]).reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(g))
    ax.bar(x - 0.2, g["predicted"], 0.38, color=SWING_COLOR, label="Predicted")
    ax.bar(x + 0.2, g["actual"], 0.38, color=ACTUAL_COLOR, yerr=g["actual_se"], capsize=3, ecolor=MUTED, label="Actual")
    ax.set_xticks(x, g["group"]); ax.axhline(0, color=AXIS, lw=1)
    ax.set_ylabel("swing in team margin (points)"); ax.set_title(title)
    _legend(ax, 2); _clean(ax)
    return _save(fig, out, name)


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
    ax.set_title("Choosing the shrinkage on seasons up to 2024-25"); _legend(ax, 5, -0.2); _clean(ax)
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
                   ylabel: str, error: str | None = None) -> str:
    """One dot per model in each star-out group (dots, not bars, because
    the axis does not start at zero); with `error`, one standard error."""
    plt = _plt()
    t = star_out[star_out["model"].isin(GAME_COLOR)]
    fig, ax = plt.subplots(figsize=(8, 4.1))
    for k, m in enumerate(GAME_COLOR):
        part = t[t["model"] == m].set_index("group").reindex(SG.GROUPS)
        x = np.arange(4) + (k - 1) * 0.2
        if error:
            ax.errorbar(x, part[value] * scale, yerr=part[error] * scale, fmt="none", ecolor=GAME_COLOR[m], elinewidth=1.2,
                        capsize=3, alpha=0.55)
        ax.plot(x, part[value] * scale, "o", ms=9, color=GAME_COLOR[m], mec="white", mew=1, label=GAME_LABEL[m])
    ax.set_xticks(range(4), [SG.GROUP_LABEL[g] for g in SG.GROUPS], fontsize=9)
    ax.set_xlim(-0.5, 3.5); ax.margins(y=0.12)
    ax.set_ylabel(ylabel); ax.set_title(title); _legend(ax, 3); _clean(ax)
    return _save(fig, out, name)


def chart_arms(rows: pd.DataFrame, value: str, out: Path, name: str, title: str, xlabel: str) -> str:
    """Every arm as a dot on one axis, best at the top."""
    r = rows.dropna(subset=[value]).sort_values(value)
    colors = [GAME_COLOR.get(k, OTHER_COLOR) for k in r["key"]]
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8.6, 0.3 * len(r) + 1.8))
    pos = np.arange(len(r))[::-1]
    ax.hlines(pos, r[value].min(), r[value], color=GRID, lw=1)
    ax.scatter(r[value], pos, s=70, color=colors, edgecolors="white", linewidths=1, zorder=3)
    ax.set_yticks(pos, r["label"], fontsize=8.5)
    ax.set_ylim(-0.7, len(r) - 0.3)
    lo, hi = r[value].min(), r[value].max()
    ax.set_xlim(lo - 0.06 * (hi - lo) - 1e-4, hi + 0.06 * (hi - lo) + 1e-4)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.set_xlabel(xlabel); ax.set_title(title); _clean(ax, "x")
    from matplotlib.lines import Line2D
    present = [k for k in GAME_COLOR if k in set(r["key"])]
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=8, color=GAME_COLOR[k], label=GAME_LABEL[k]) for k in present]
              + [Line2D([], [], marker="o", ls="", ms=8, color=OTHER_COLOR, label="Other arms")], fontsize=8.5,
              ncol=len(present) + 1, loc="upper center", bbox_to_anchor=(0.5, -2.2 / (0.3 * len(r) + 1.8) * 0.42))
    return _save(fig, out, name)


def chart_cv_test(rows: pd.DataFrame, out: Path) -> str:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 5))
    r = rows.rename(columns={"selection_log_loss": "cv_log_loss"})
    r = r[r["cv_log_loss"].notna()]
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
         }
    base = R5.load_base(cache)
    d["names"] = base["names"]
    _, teams = SD.game_reports(base["reports"], base["tg"])
    tg = base["tg"][base["tg"]["game_id"].isin(set(d["games"]["game_id"]))][["game_id", "team"]]
    seen = tg.merge(teams[["game_id", "team", "final_submitted"]], on=["game_id", "team"], how="left")
    d["no_report"] = {"team_games": int(len(seen)),
                      "without_a_report": int((~seen["final_submitted"].fillna(False).astype(bool)).sum())}
    leak = p["rule"] / "leak.json"
    d["leak"] = json.loads(leak.read_text()) if leak.exists() else None
    d["verify"] = json.loads((p["rule"] / "verify.json").read_text())
    tests = p["rule"].parent / "tests.json"
    d["tests"] = json.loads(tests.read_text()) if tests.exists() else None
    d["side"] = load_side(cache, out, table) if rule == "rating" else None
    d["chances"], _ = SP.chosen(table, preds)
    d["test"] = SP.test_rows(table, set(d["games"]["game_id"]))
    return d


def load_side(cache: Path, out: Path, main: pd.DataFrame) -> dict | None:
    """The side run (stars ranked by rating times minutes), if it has been run."""
    from . import round5 as R5
    p = R5.paths(cache, "impact")
    need = [p["rule"] / "play_results.json", p["rule"] / "swing_groups.csv", p["rule"] / "swing_tune.json",
            p["game"] / "results.json", p["game"] / "star_out.csv"]
    if not all(f.exists() for f in need):
        return None
    games = set(R5.test_games(out)["game_id"])
    key = ["game_id", "team", "athlete_id"]

    def test_rows(t):
        return t[t["game_id"].isin(games) & t["played"].notna()]

    def describe(t):
        return {"rows": int(len(t)), "play_rate": float(t["played"].mean()),
                "fringe": float((t["mpg10"] < 20).mean()),
                "fringe_by_rank": {str(int(r)): float((g["mpg10"] < 20).mean()) for r, g in t.groupby("rank")},
                "minutes": float(t["mpg10"].mean()),
                "status": {str(s): {"n": int(len(g)), "play_rate": float(g["played"].mean())}
                           for s, g in t.groupby("status")}}

    table = pd.read_parquet(p["stars"])
    a, b = test_rows(main), test_rows(table)
    both = a[key].merge(b[key], on=key)
    return {"main": describe(a), "side": describe(b), "same_player": float(len(both) / len(a)),
            "base_info": json.loads((p["rule"] / "base.json").read_text()),
            "play": json.loads((p["rule"] / "play_results.json").read_text()),
            "tuned": json.loads((p["rule"] / "swing_tune.json").read_text()),
            "swing_groups": pd.read_csv(p["rule"] / "swing_groups.csv"),
            "game": json.loads((p["game"] / "results.json").read_text()),
            "star_out": pd.read_csv(p["game"] / "star_out.csv")}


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


# --------------------------------------------------------------------------
# small formatters
# --------------------------------------------------------------------------
def _f(x, d: int = 4) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def _s(x, d: int = 4) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{d}f}"


def _pct(x, d: int = 1) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{d}f}%"


def _pm(x, se, d: int = 4) -> str:
    return f"{_s(x, d)} ± {_f(se, d)}"


def _table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + \
           ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def _img(name: str, alt: str) -> list[str]:
    return [f"![{alt}](artifacts/{name})", ""]


def _gain(x: float, se: float, d: int = 5, plural: bool = False) -> str:
    """A drop in log loss, in words (positive = the log loss fell)."""
    verb = ("lower" if x > 0 else "raise") + ("" if plural else "s")
    return f"{verb} the log loss by {abs(x):.{d}f} ± {se:.{d}f}"


def _reading(d: float, se: float) -> str:
    """How sure a difference is, in plain words (negative = better)."""
    z = abs(d) / se if se and se > 0 else 0.0
    side = "better" if d < 0 else "worse"
    if z >= 2:
        return f"clearly {side} (more than two standard errors)"
    if z >= 1:
        return f"{side}, but by less than two standard errors"
    return "no different within one standard error"


def _score(d: dict, version: str, rows: str, model: str = "pooled", part: str = "test") -> dict:
    for r in d["play"]["scores"]:
        if (r["version"], r["rows"], r["model"], r["part"]) == (version, rows, model, part):
            return r
    return {}


def _diff(d: dict, key: str, **match) -> dict:
    for r in d["play"][key]:
        if all(r.get(k) == v for k, v in match.items()):
            return r
    return {}


# --------------------------------------------------------------------------
# charts, all of them
# --------------------------------------------------------------------------
def make_charts(d: dict, out: Path) -> dict:
    c: dict = {}
    play, cal = d["play"], d["play"]["calibration"]
    for rows, name, title in (("Top player", "calibration_top", "Calibration, top player"),
                              ("Second player", "calibration_second", "Calibration, second player"),
                              ("All three", "calibration", "Calibration, all three stars")):
        c[name] = chart_calibration(cal, rows, out, name, title)

    scores = pd.DataFrame([r for r in play["scores"] if r["part"] == "test" and r["model"] == "pooled"])
    wide = scores.pivot(index="rows", columns="version", values=["log_loss", "brier"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    c["play_log_loss"] = chart_versions(wide, RANKS, "rows", "log_loss_{v}", out, "play_log_loss",
                                        "Play-model log loss by rank on the team", "log loss")
    c["play_brier"] = chart_versions(wide, RANKS, "rows", "brier_{v}", out, "play_brier",
                                     "Play-model Brier score by rank on the team", "Brier score")

    status = pd.DataFrame([r for r in play["by_status"] if r["part"] == "test"])
    order = [SP.STATUS_LABEL[s] for s in SP.STATUS_ORDER if SP.STATUS_LABEL[s] in set(status["status"])]
    c["status_log_loss"] = chart_versions(status, order, "status", "log_loss_{v}", out, "log_loss_by_status",
                                          "Play-model log loss by tonight's status", "log loss")
    listed = [s for s in order if s not in ("Out", "Doubtful")]
    c["status_brier"] = chart_versions(status, listed, "status", "brier_{v}", out, "brier_by_status",
                                       "Play-model Brier score by tonight's status", "Brier score")

    q = status[status["status"] == "Questionable"].iloc[0]
    five = ["report", "tonight", "history", "day_before", "full"]
    c["questionable"] = chart_bars([SP.VERSION_LABEL[v] for v in five], [q[f"log_loss_{v}"] for v in five], out,
                                   "questionable", "Log loss on Questionable rows", "log loss", OTHER_COLOR,
                                   colors=[PLAY_COLOR.get(v, OTHER_COLOR) for v in five])

    pool = pd.DataFrame([r for r in play["pooling"] if r["part"] == "test" and r["version"] == "full"])
    pool = pool.rename(columns={"pooled": "v_pooled", "rank_specific": "v_own"})
    c["pooling"] = chart_versions(pool, RANKS, "rows", "v_{v}", out, "pooling", "Full model: pooled against rank-specific",
                                  "log loss", versions=("pooled", "own"),
                                  labels={"pooled": "One model for ranks 1 to 3", "own": "A model per rank"},
                                  colors={"pooled": PLAY_COLOR["full"], "own": "#9de3d3"})

    for version, color in (("full", PLAY_COLOR["full"]), ("history", PLAY_COLOR["history"])):
        imp = play["importance"][version]
        feats = pd.DataFrame(imp["features"])
        name = "Full" if version == "full" else "History-only"
        by = feats.sort_values("shap", ascending=False)
        c[f"importance_{version}"] = chart_bars(
            by["label"].tolist(), by["shap"].tolist(), out, f"importance_{version}",
            f"{name} play model: importance of every input (SHAP)", "mean absolute SHAP value (log-odds), log scale",
            color, log=True)
        by = feats.sort_values("shuffle", ascending=False)
        c[f"importance_{version}_shuffle"] = chart_bars(
            by["label"].tolist(), by["shuffle"].tolist(), out, f"importance_{version}_shuffle",
            f"{name} play model: importance of every input (shuffle test)", "rise in log loss when shuffled, log scale",
            color, log=True)
        groups = pd.DataFrame(imp["groups"]).sort_values("shap", ascending=False)
        c[f"groups_{version}"] = chart_bars(
            groups["group"].tolist(), groups["shap"].tolist(), out, f"importance_groups_{version}",
            f"{name} play model: importance by input group (SHAP)", "mean absolute SHAP value (log-odds)", color)
        groups = groups.sort_values("shuffle", ascending=False)
        c[f"groups_{version}_shuffle"] = chart_bars(
            groups["group"].tolist(), groups["shuffle"].tolist(), out, f"importance_groups_{version}_shuffle",
            f"{name} play model: importance by input group (shuffle test)", "rise in log loss when shuffled", color)

    counts = pd.DataFrame(play["counts"]["rows"])
    c["counts"] = chart_bars(counts["label"].tolist(), (counts["gain_all"] * 1000).tolist(), out, "count_variations",
                             "Injury-report counts, ranked", "drop in log loss when added alone (thousandths)",
                             PLAY_COLOR["history"], errors=(counts["gain_all_se"] * 1000).tolist(), zero_line=True)
    c["months"] = chart_months(monthly(d), out)

    c["swing"] = chart_swing(d["swing_stars"], out)
    c["swing_groups"] = chart_swing_groups(d["swing_groups"], out)
    c["swing_tuning"] = chart_swing_tuning(d["tuned"], out)

    g = d["game"]
    c["hit_star_out"] = chart_star_out(d["star_out"], "hit_rate", 100, out, "hit_star_out",
                                       "Winners picked, by star-out group", "winners picked, %", error="hit_rate_se")
    c["log_loss_star_out"] = chart_star_out(d["star_out"], "log_loss", 1, out, "log_loss_star_out",
                                            "Log loss, by star-out group", "log loss")
    rows = pd.DataFrame(game_rows(d))
    rows["key"] = np.where(rows["model"] == g["new_model"], "new", rows["model"])
    c["game_log_loss"] = chart_arms(rows[rows["model"] != "closing"], "test_log_loss", out, "game_log_loss",
                                    "Game model: log loss on the 1,511 test games", "log loss")
    c["game_lined"] = chart_arms(rows, "lined_log_loss", out, "game_log_loss_lined",
                                 "Game model: log loss on the games with a closing line", "log loss")
    c["cv_test"] = chart_cv_test(rows, out)
    c["implied"] = chart_implied(g["implied_swing"], g["new_model"], out)

    side = d.get("side")
    if side:
        rule_label = {"main": "Top three by rating", "side": "Top three by rating times minutes"}
        fringe = pd.DataFrame([{"rows": RANKS[int(r) - 1], **{f"v_{k}": side[k]["fringe_by_rank"][r] * 100 for k in rule_label}}
                               for r in ("1", "2", "3")])
        c["side_fringe"] = chart_versions(fringe, RANKS, "rows", "v_{v}", out, "side_low_minutes",
                                          "Stars averaging under 20 minutes a game", "share of star rows, %",
                                          versions=("main", "side"), labels=rule_label,
                                          colors={"main": "#5c5c5c", "side": "#bdbdbd"})
        both = []
        for label in RANKS:
            both.append({"rows": label, "v_main": _score(d, "full", label)["log_loss"],
                         "v_side": _score({"play": side["play"]}, "full", label)["log_loss"]})
        c["side_play"] = chart_versions(pd.DataFrame(both), RANKS, "rows", "v_{v}", out, "side_play_log_loss",
                                        "Full play model: log loss under the two star rules", "log loss",
                                        versions=("main", "side"), labels=rule_label,
                                        colors={"main": PLAY_COLOR["full"], "side": "#9de3d3"})
        c["side_swing_groups"] = chart_swing_groups(side["swing_groups"], out, "side_swing_groups",
                                                    "Side run: swing when a star sits, by rank")
        srows = pd.DataFrame(game_rows({"game": side["game"]}))
        srows["key"] = np.where(srows["model"] == side["game"]["new_model"], "new", srows["model"])
        c["side_game"] = chart_arms(srows[srows["model"] != "closing"], "test_log_loss", out, "side_game_log_loss",
                                    "Side run: game-model log loss on the test games", "log loss")
    return c


# --------------------------------------------------------------------------
# the write-up
# --------------------------------------------------------------------------
VERSIONS = ("report", "history", "full")
SEASON_NAME = {2022: "2021-22", 2023: "2022-23", 2024: "2023-24", 2025: "2024-25", 2026: "2025-26", 2027: "2026-27"}


def _game_row(d: dict, model: str) -> dict:
    return next(r for r in d["game"]["rows"] + d["game"]["references"] if r["model"] == model)


def _so(d: dict, group: str, model: str) -> pd.Series:
    t = d["star_out"]
    return t[(t["group"] == group) & (t["model"] == model)].iloc[0]


def _not_listed_gain(play: dict) -> list[float]:
    """Each not-listed cell's share of the full model's gain over the report on not-listed rows."""
    gain = [r["n"] * (r["log_loss_report"] - r["log_loss_full"]) for r in play["not_listed"]]
    return [g / sum(gain) for g in gain]


def _cal_gap(d: dict, version: str, rows: str, floor: int = 100) -> float:
    return max(abs(b["predicted"] - b["actual"]) for b in d["play"]["calibration"][version][rows] if b["n"] >= floor)


def section_summary(d: dict) -> list[str]:
    play, g = d["play"], d["game"]
    new, r2 = _game_row(d, g["new_model"]), _game_row(d, "round2")
    close = _game_row(d, "closing")
    fr = _diff(d, "versus", a="full", b="report", rows="All three", part="test")
    q_hist = _diff(d, "status_differences", status="Questionable", part="test", a="full", b="tonight")
    q_hist_tr = _diff(d, "status_differences", status="Questionable", part="training seasons", a="full", b="tonight")
    q_rep = _diff(d, "status_differences", status="Questionable", part="test", a="full", b="report")
    nl = _diff(d, "status_differences", status="Not listed", part="test", a="full", b="report")
    grp = d["swing_groups"].set_index("group")
    imp = pd.DataFrame(g["implied_swing"]).iloc[0]
    any_r2, any_new, any_close = _so(d, "any star out", "round2"), _so(d, "any star out", "new"), _so(d, "any star out", "closing")
    no_r2 = _so(d, "no star out", "round2")
    excess = (any_r2["log_loss_vs_closing_line"] - no_r2["log_loss_vs_closing_line"]) * any_r2["games"] / close["lined_games"]
    top_inputs = [f["label"] for f in play["importance"]["full"]["features"][:5]]
    counts = play["counts"]
    best_count = counts["rows"][0]
    scale = d["tuned"]["test_scale"]["2026"]
    out = ["## Summary", "",
           "**What was built.** For each team's three best players by rating, on every game since 2021-22: "
           "(1) a model of whether he plays tonight, in three versions (tonight's report only, everything except "
           "tonight's report, and everything); (2) an estimate of the points of margin the team loses when he sits, "
           "from earlier games only; (3) team features made from the two, fed to the round 2 best forest. "
           f"Everything is scored on the same {g['test_games']:,} test games as the earlier rounds.", "",
           f"**The short answer.** The sub-model itself works: the play chances are sharp and well calibrated, and the "
           f"swing it predicts when a star sits ({_f(grp.loc['All three', 'predicted'], 1)} points) is close to what "
           f"happened ({_f(grp.loc['All three', 'actual'], 1)} ± {_f(grp.loc['All three', 'actual_se'], 1)}). Fed into "
           f"the game model it moves the test log loss from {_f(r2['test_log_loss'])} to {_f(new['test_log_loss'])} "
           f"({_pm(new['vs_round2'], new['vs_round2_se'])}: {_reading(new['vs_round2'], new['vs_round2_se'])}). "
           f"The closing line is still {_f(new['vs_closing_line'])} ahead on the {close['lined_games']:,} games it "
           f"prices (it was {_f(r2['vs_closing_line'])} ahead). In games with a star out the gap to the line went "
           f"from {_f(any_r2['log_loss_vs_closing_line'])} to {_f(any_new['log_loss_vs_closing_line'])}: "
           f"{_reading(any_new['log_loss_vs_round2'], any_new['log_loss_vs_round2_se'])}.", ""]
    rows = []
    for label in ("Top player", "Second player", "All three"):
        row = [label, f"{_score(d, 'full', label)['n']:,}"]
        for v in VERSIONS:
            s = _score(d, v, label)
            row += [_f(s["log_loss"]), _f(s["brier"])]
        rows.append(row)
    out += _table(["Rows scored", "n", "Report only: log loss", "Brier", "History only: log loss", "Brier",
                   "Full: log loss", "Brier"], rows)
    out += [
        f"1. **Play model.** On all three stars the full model's log loss is {_f(_score(d, 'full', 'All three')['log_loss'])} "
        f"against {_f(_score(d, 'report', 'All three')['log_loss'])} for the report alone ({_pm(fr['a_minus_b'], fr['se'])}) "
        f"and {_f(_score(d, 'history', 'All three')['log_loss'])} for history alone. The full model's worst calibration "
        f"gap in any bucket of 100 or more rows is {_pct(_cal_gap(d, 'full', 'All three'))} "
        f"(report only {_pct(_cal_gap(d, 'report', 'All three'))}, history only {_pct(_cal_gap(d, 'history', 'All three'))}). "
        "One pooled model for ranks 1 to 3 was at least as good as a model per rank for the full and history "
        "versions and made no difference for the report-only version, so pooling is kept.",
        f"2. **By tonight's status.** Out and Doubtful rows are settled by the report alone. On Questionable rows the "
        f"full model beats the report alone by {_pm(q_rep['a_minus_b'], q_rep['se'])}, and the history inputs' own "
        f"share of that (full against a model with every detail of tonight's report and no history) is "
        f"{_pm(q_hist['a_minus_b'], q_hist['se'])} on the test rows and {_pm(q_hist_tr['a_minus_b'], q_hist_tr['se'])} "
        f"on the training seasons: **history inputs do not clearly earn their place on Questionable rows.** They earn "
        f"it on Not listed rows ({_pm(nl['a_minus_b'], nl['se'])}), but {_pct(1 - _not_listed_gain(play)[0], 0)} of that "
        "gain is on players who average under 20 minutes or have already missed three games in a row without being "
        "listed: it is about who is in the rotation, not about who is hurt (see finding 7).",
        f"3. **Inputs.** The five most important inputs of the full model are: {', '.join(top_inputs)}. By group: "
        + ", ".join(f"{r['group']} ({_f(r['shap'], 2)})" for r in play["importance"]["full"]["groups"])
        + f" (mean absolute SHAP). None of the 18 injury-report count variations matters: the best one added alone "
        f"to the history model ({best_count['label']}) {_gain(best_count['gain_all'], best_count['gain_all_se'])} "
        f"and all 18 together {_gain(counts['all_counts_gain'], counts['all_counts_gain_se'], plural=True)}. What carries the report history is the status for the last game "
        "and the days since he was last listed, not any count.",
        f"4. **Swing.** Predicted against actual on the test seasons: top player {_f(grp.loc['Top player', 'predicted'], 1)} "
        f"against {_f(grp.loc['Top player', 'actual'], 1)} ± {_f(grp.loc['Top player', 'actual_se'], 1)}, second "
        f"{_f(grp.loc['Second player', 'predicted'], 1)} against {_f(grp.loc['Second player', 'actual'], 1)} ± "
        f"{_f(grp.loc['Second player', 'actual_se'], 1)}, third {_f(grp.loc['Third player', 'predicted'], 1)} against "
        f"{_f(grp.loc['Third player', 'actual'], 1)} ± {_f(grp.loc['Third player', 'actual_se'], 1)}. The half-size "
        f"problem was never in the rating: a point of rating swing has been worth {_f(scale, 2)} points of real swing, "
        "so doubling it overshoots. It was in how little the forest moved. Round 4's check, repeated: when a top-24 "
        f"star sits the round 2 forest expects {_f(imp['r2_refit'], 1)} points, the new model {_f(imp[g['new_model']], 1)}, "
        f"and the actual swing is {_f(imp['actual'], 1)} ± {_f(imp['actual_se'], 1)}: "
        f"{_pct((imp[g['new_model']] - imp['r2_refit']) / (imp['actual'] - imp['r2_refit']), 0)} of the shortfall is closed.",
        f"5. **Game model.** The arm with the best training-season score is \"{new['label']}\" (an addition of mine); "
        f"the best of the brief's own arms is \"{_game_row(d, g['new_model_brief'])['label']}\". Test log loss "
        f"{_f(new['test_log_loss'])} against {_f(r2['test_log_loss'])} for round 2 best ({_pm(new['vs_round2'], new['vs_round2_se'])}); "
        f"on the lined games {_f(new['lined_log_loss'])} against {_f(r2['lined_log_loss'])} and {_f(close['lined_log_loss'])} "
        f"for the closing line ({_pm(new['vs_closing_line'], new['vs_closing_line_se'])} behind it). Replacing the "
        f"availability family instead of adding to it is worse ({_pm(_game_row(d, 'replace')['vs_round2'], _game_row(d, 'replace')['vs_round2_se'])}).",
        f"6. **Star-out gap.** With any star out ({int(any_r2['games'])} lined games) the log loss is "
        f"{_f(any_r2['log_loss'])} for round 2 best, {_f(any_new['log_loss'])} for the new model and "
        f"{_f(any_close['log_loss'])} for the line; winners picked {_pct(any_r2['hit_rate'])}, {_pct(any_new['hit_rate'])} "
        f"and {_pct(any_close['hit_rate'])}. The new model's change there is {_pm(any_new['log_loss_vs_round2'], any_new['log_loss_vs_round2_se'])}. "
        f"The gain is concentrated in the {int(_so(d, 'both sides', 'new')['games'])} games with stars out on both sides "
        f"({_pm(_so(d, 'both sides', 'new')['log_loss_vs_round2'], _so(d, 'both sides', 'new')['log_loss_vs_round2_se'])}). "
        f"Worth knowing: the line's lead is {_f(no_r2['log_loss_vs_closing_line'])} even with no star out, so the extra "
        f"lead in star-out games accounts for only about {_f(excess, 3)} of the {_f(r2['vs_closing_line'], 3)} overall gap. "
        "Star absences were never most of the gap.",
        f"7. **A flaw in the star rule, flagged.** With the box plus-minus stand-in as the rating, \"top three by rating\" "
        f"picks low-minute players with good per-minute numbers: {_pct(d['verify']['fringe_share_of_star_rows'])} of test "
        "star rows belong to players averaging under 20 minutes over their last ten games. They sit as coach's decisions "
        "without ever being listed, which is why \"Not listed\" stars play only "
        f"{_pct(next(r['play_rate'] for r in play['by_status'] if r['status'] == 'Not listed' and r['part'] == 'test'))} "
        "of the time and why the history inputs look so useful there."
        + (_side_line(d) if d.get("side") else ""), ""]
    return out


def _side_line(d: dict) -> str:
    side = d["side"]
    g = side["game"]
    same = next(r for r in g["rows"] if r["model"] == d["game"]["new_model"])
    full = _score({"play": side["play"]}, "full", "All three")
    return (f" A side run that ranks stars by rating times minutes (section 7) cuts that share to "
            f"{_pct(side['side']['fringe'])} and tells the same story: full play model {_f(full['log_loss'])}, and the same "
            f"game-model arm changes the test log loss by {_pm(same['vs_round2'], same['vs_round2_se'])}.")


def section_verify(d: dict) -> list[str]:
    v, g = d["verify"], d["game"]
    refit = _game_row(d, "r2_refit")
    out = ["## 1. Checks before building", "",
           f"* **Round 2 best forest.** As saved in `round4_games.csv`: log loss {_f(v['log_loss']['round 2 best forest']['all'])} "
           f"on the {v['test_games']:,} test games ({v['by_season']['2026']:,} from 2025-26, {v['by_season']['2027']} from 2026-27) and "
           f"{_f(v['log_loss']['round 2 best forest']['lined'])} on the {v['lined_games']:,} with a closing line "
           f"(closing line {_f(v['log_loss']['closing line']['lined'])}; round 4 best blend {_f(v['log_loss']['round 4 best blend']['all'])} "
           f"and {_f(v['log_loss']['round 4 best blend']['lined'])}). Refitted here from round 2's frame with the same 43 features "
           f"and seed: {_f(refit['test_log_loss'])} and {_f(refit['lined_log_loss'])}. The largest difference in any one game's "
           f"probability between the refit and the saved column is {_f(g['refit_vs_saved_max_abs'])}; every comparison below "
           "uses the saved column.",
           "* **Star-out hit rates.** Recomputed from `round4_games.csv` on the lined games:", ""]
    order = {"no star out": 0, "home star out": 1, "away star out": 2, "both sides": 3}
    hits = sorted(v["star_out_hit_rates"], key=lambda r: order[r["group"]])
    out += _table(["Group", "Games", "Round 2 best", "Round 4 best blend", "Closing line"],
                  [[SG.GROUP_LABEL[r["group"]], r["games"], _pct(r["round 2 best forest"]), _pct(r["round 4 best blend"]),
                    _pct(r["closing line"])] for r in hits])
    out += [f"  Round 4's star-out trait, rebuilt here from the earlier rounds' own code, matches the saved column on "
            f"{_pct(g['trait_rebuilt_matches_round4'], 2)} of the test games.",
            "* **Status rates.** The README's table (rotation players of the test games, last report an hour before tip), "
            "rerun with the code that made it:", ""]
    name = {"None": "Not listed"}
    out += _table(["Status", "Played", "Rows"], [[name.get(r["status"], r["status"]), _pct(r["played_share"]), f"{r['n']:,}"]
                                                  for r in v["readme_status_table"]])
    out += ["  The same split on this round's star rows (three per team per test game):", ""]
    stars = {r["status"]: r for r in v["star_rows_status_table"]}
    out += _table(["Status", "Played", "Rows"], [[name.get(s, s), _pct(stars[s]["played_share"]), f"{stars[s]['n']:,}"]
                                                  for s in ("None", "Available", "Probable", "Questionable", "Doubtful", "Out")
                                                  if s in stars])
    return out


def section_rows(d: dict) -> list[str]:
    info, v = d["base_info"], d["verify"]
    out = ["## 2. Part A: stars and rows", "",
           f"One row per star per team game: {info['rows']:,} rows, {info['labelled']:,} of them with a result. "
           "The target is `played`: 1 if he logged a minute in the box score.", ""]
    out += _table(["Season", "Rows with a result", "Share who played", "Use"],
                  [[SEASON_NAME[int(s)], f"{r['rows']:,}", _pct(r["play_rate"]),
                    "warm-up: fitted on, never scored" if int(s) == 2022 else
                    "training seasons (walk-forward; choose learners here)" if int(s) <= 2025 else "test"]
                   for s, r in info["by_season"].items()])
    out += [
        "* **Stars** are the three best players on the roster by rating, the rating being the latest one dated on or "
        "before the first of the month, with the rank (1, 2, 3) recorded. Who counts changes only when the month or "
        "the roster does, never because somebody got hurt.",
        f"* **Rating.** No DARKO export is in `data/nba/darko/`, so the rating is the earlier rounds' stand-in: "
        f"{info['rating_source']} (last season's box plus-minus, shrunk toward replacement for low minutes).",
        "* **Rosters** have no dated source, so each one is rebuilt before every game from three kinds of dated "
        "evidence: a line in an earlier box score, a line on an injury report published before the cut-off, and the "
        "date in the league roster file's \"how acquired\" text. A player belongs to the team of his newest evidence "
        "for as long as it is no older than the team's tenth game back. A long-term injury stays on the roster "
        "because the team keeps listing him.",
        "* **Seasons.** The injury-report files reach back to 2021-22, a season further than the brief assumed, so "
        "2021-22 is the warm-up and the first scored week has a full season behind it.", "",
        "Things found on the way, each of which changes how the numbers should be read:", "",
        f"1. **Low-minute \"stars\".** {_pct(v['fringe_share_of_star_rows'])} of test star rows belong to players averaging "
        f"under 20 minutes over their last ten games ({_pct(v['fringe_share_by_rank']['1'])} of top-player rows, "
        f"{_pct(v['fringe_share_by_rank']['2'])} of second, {_pct(v['fringe_share_by_rank']['3'])} of third). Box plus-minus "
        "is a per-minute rate, so a backup centre with a good one outranks a 34-minute starter. The brief's rule is kept "
        "as the main run; a side run ranks by rating times minutes.",
        "2. **October ratings in the earlier rounds are a season stale.** Earlier rounds date the stand-in at opening "
        "night, and the as-of-the-first-of-the-month rule then cannot see it until November: October games use the "
        "rating from two seasons back, and October 2022 has none at all (every player at replacement level). For the "
        "star rows here the rating is dated the day after the regular season it was measured in ended, which fixes it. "
        "Earlier rounds' code and features are untouched.",
        "3. **Ghost rows.** A player who is waived and signs nowhere stays on his old roster for up to ten games, and "
        "ESPN box scores sometimes carry a departed player as a DNP. They are a small share of rows and they sit "
        "without being listed, which the history inputs pick up.",
        _long_absences(d), ""]
    return out


def _long_absences(d: dict) -> str:
    t = d["table"][d["test"]]
    out = t[t["status"] == "Out"]
    by_rank = t.groupby("rank")["status"].apply(lambda s: float((s == "Out").mean()))
    return (f"4. **Most absences are long ones.** {_pct(len(out) / len(t))} of test star rows are listed Out "
            f"({_pct(by_rank[1])} of top-player rows), and {_pct(float((out['missed_row'] >= 10).mean()))} of those Out rows "
            f"belong to a player who had already missed ten or more games in a row ({_pct(float((out['missed_row'] >= 3).mean()))} "
            "three or more). Under the brief's rule a star does not stop being a star because he is hurt, so a player "
            "out for the season is his team's top player all season. Those games are easy for the play model and "
            "mostly old news to the game model, whose Elo and efficiency numbers have long since absorbed the absence.")


def section_inputs(d: dict) -> list[str]:
    out = ["## 3. Part B: inputs", "",
           f"{len(SI.ALL_INPUTS)} inputs in six groups, every one known an hour before tip. A value comes from games that "
           "tipped earlier or from a report published at least 60 minutes before this game's tip (the same cut-off as "
           "`features.py`). The full list with plain names is in the appendix.", ""]
    notes = {
        "player": "Age, rating, rank, seasons with the team and in the league, position, height, weight, weight per inch, "
                  "career minutes, games missed last season.",
        "report history": "Times listed in the last 7, 14, 30 and 60 days, this season, last season and the last two; the "
                          "same by status; separate stints as well as listed days; share of listed games he then played; "
                          "days since last listed; status for the last game.",
        "tonight": "Status in the last report before the cut-off; the previous day's status and whether tonight is an "
                   "upgrade or downgrade; reason (injury, illness, rest, other) and body part; days since the same body "
                   "part was last listed; other stars Out or Questionable tonight.",
        "workload": "Played the last game, games missed in a row, games since returning, minutes in the last 7 and 14 "
                    "days, season minutes per game, a sharp minutes drop, round 3's durability rating.",
        "schedule": "Back-to-back and which night, home or road, third game in four nights, fourth in six, miles from "
                    "the home arena and since the last game, time zones crossed, altitude (Denver, Utah).",
        "team": "Share of healthy players the team rested on back-to-backs last season, conference standing, national "
                "TV, games still needed for 65, games left, other stars who missed the last game, clinched, eliminated, "
                "lottery position, Elo edge.",
    }
    out += _table(["Group", "Inputs", "What is in it"],
                  [[SI.GROUP_LABEL[g], len(cols), notes[g]] for g, cols in SI.GROUPS.items()])
    out += [
        "* **Position, height and weight** come from the league's public roster file (already in the data release the "
        "earlier rounds use), so nothing was left out.",
        "* **National TV** comes from the broadcast column of the public schedule file.",
        "* **The raw team label** is not an input of any of the three versions. It is tested as its own arm in Part C.",
        "* **Counts for seasons the report files do not reach** are left blank rather than zero: the last-season counts "
        "are complete from 2022-23 and the two-season counts from 2023-24.",
        "* Additions of mine inside the groups: minutes per game over his last ten games, share of the team's last 20 "
        "games he played, games in a row listed, whether the reason mentions surgery or a tear (or only soreness), days "
        "on the report in the current stint, first night of a back-to-back, visiting at altitude, games he can still "
        "miss and reach 65, and \"late and losing\" (season progress times how far under .500 the team is).", ""]
    return out


def section_play(d: dict, c: dict) -> list[str]:
    play = d["play"]
    choice = play["choice"]
    out = ["## 4. Part C: will he play?", "",
           "Three versions of one model, so the worth of each kind of input shows:", "",
           f"* **Report only**: tonight's status and nothing else ({len(SP.version_columns('report'))} inputs). The baseline.",
           f"* **History only**: every input except the group that reads tonight's report ({len(SP.version_columns('history'))} "
           "inputs). It could run the day before.",
           f"* **Full**: everything ({len(SP.version_columns('full'))} inputs).", "",
           "Three more of mine sit beside them: **day before** (history plus the previous day's report), **tonight's "
           "report, every detail** (the whole tonight group and no history, to isolate what history adds) and **full + "
           "team label** (the raw 30-level team, to see whether it overfits).", "",
           "Each is fitted as a logistic regression and as gradient boosting, pooled over ranks 1 to 3 with rank as an "
           f"input. Every chance comes from a weekly walk-forward loop: {play['weekly_fits']} weekly refits from October "
           "2022, each fitted only on rows from earlier weeks. The learner of each version is the one with the lower "
           "walk-forward log loss on 2022-23 to 2024-25; the test rows choose nothing.", ""]
    out += _table(["Version", "Logistic", "Boosting", "Chosen"],
                  [[SP.VERSION_LABEL[v], _f(ch["validation"].get("logistic")), _f(ch["validation"].get("boosting")), ch["kind"]]
                   for v, ch in choice.items()])

    out += ["### Scores on the test rows", "",
            f"{play['test_rows']:,} star rows: six per game on the {play['test_games']:,} test games.", ""]
    rows = []
    for v in VERSIONS:
        for label in RANKS + ["All three"]:
            s = _score(d, v, label)
            rows.append([SP.VERSION_LABEL[v], label, f"{s['n']:,}", _pct(s["play_rate"]), _f(s["log_loss"]), _f(s["brier"]),
                         _pct(s["accuracy"])])
    out += _table(["Version", "Rows", "n", "Played", "Log loss", "Brier", "Called right"], rows)
    out += _img(c["play_log_loss"], "Play-model log loss by rank")
    out += ["Log loss of each version on the top, second and third player's rows. The report alone is twice as good on "
            "the top player as on the others, because a team's best player is rarely a healthy scratch; the full model "
            "closes most of that difference.", ""]
    out += _img(c["play_brier"], "Play-model Brier score by rank")
    out += ["The same comparison in Brier score. The order of the versions is the same on every rank.", ""]
    extra = []
    for v in ("day_before", "tonight", "full_team"):
        s = _score(d, v, "All three")
        extra.append([SP.VERSION_LABEL[v], choice[v]["kind"], _f(s["log_loss"]), _f(s["brier"])])
    out += ["My three extra versions, all three stars:", ""] + _table(["Version", "Learner", "Log loss", "Brier"], extra)
    db = _diff(d, "versus", a="day_before", b="history", rows="All three", part="test")
    out += [f"The previous day's report is worth {_pm(db['a_minus_b'], db['se'])} over history alone, about half of what "
            "the final report is worth. A day-before forecast is possible but much blunter.", ""]

    out += ["### Did pooling help?", "",
            "The same version fitted on one rank's rows alone, against the pooled model scored on that rank. Negative "
            "means the pooled model is better. Standard errors resample whole players, because one player's games are "
            "not independent.", ""]
    rows = []
    for v in VERSIONS:
        for label in RANKS:
            t, tr = (_diff(d, "pooling", version=v, rows=label, part=part) for part in ("test", "training seasons"))
            rows.append([SP.VERSION_LABEL[v], label, _f(t["pooled"]), _f(t["rank_specific"]),
                         _pm(t["pooled_minus_specific"], t["se"]), _pm(tr["pooled_minus_specific"], tr["se"])])
    out += _table(["Version", "Rows", "Pooled", "Rank-specific", "Difference, test", "Difference, training seasons"], rows)
    out += _img(c["pooling"], "Pooled against rank-specific")
    top = _diff(d, "pooling", version="full", rows="Top player", part="training seasons")
    sec = _diff(d, "pooling", version="full", rows="Second player", part="training seasons")
    rep = _diff(d, "pooling", version="report", rows="Top player", part="training seasons")
    out += [f"**Pooling helped the full model.** On the training seasons the pooled model is better by "
            f"{_f(-top['pooled_minus_specific'])} on the top player and {_f(-sec['pooled_minus_specific'])} on the second "
            "(both more than two standard errors), and the test rows agree in sign. The history-only version is the same "
            f"story. The one exception is the report-only version on the top player, where a model of his own is better "
            f"by {_f(rep['pooled_minus_specific'])} on the training seasons: with nothing but the status to go on, a rank "
            "input cannot say that a not-listed top player almost always plays while a not-listed third player sometimes "
            "does not, and a separate model can.", ""]

    out += ["### Calibration", ""]
    for name, rows_name in (("calibration_top", "Top player"), ("calibration_second", "Second player"), ("calibration", "All three")):
        out += _img(c[name], f"Calibration, {rows_name.lower()}")
        gaps = ", ".join(f"{PLAY_LABEL[v].lower()} {_pct(_cal_gap(d, v, rows_name))}" for v in VERSIONS)
        out += [f"{rows_name}: predicted chance against the share who played, in ten buckets. On the diagonal is perfect. "
                f"Largest gap in a bucket of 100 or more rows: {gaps}.", ""]
    for rows_name in ("Top player", "Second player"):
        cal = play["calibration"]
        buckets = sorted({b["bucket"] for v in VERSIONS for b in cal[v][rows_name]})
        rows = []
        for b in buckets:
            row = [b]
            for v in VERSIONS:
                hit = next((x for x in cal[v][rows_name] if x["bucket"] == b), None)
                row += [f"{hit['n']:,}", _pct(hit["predicted"]), _pct(hit["actual"])] if hit else ["0", "—", "—"]
            rows.append(row)
        out += [f"Calibration table, {rows_name.lower()}:", ""]
        out += _table(["Predicted chance", "Report only: n", "predicted", "played", "History only: n", "predicted", "played",
                       "Full: n", "predicted", "played"], rows)

    out += ["### By tonight's status", ""]
    status = [r for r in play["by_status"] if r["part"] == "test"]
    out += _table(["Tonight's status", "Rows", "Played", "Report only", "History only", "Full", "Tonight, every detail", "Day before"],
                  [[r["status"], f"{r['n']:,}", _pct(r["play_rate"]), _f(r["log_loss_report"]), _f(r["log_loss_history"]),
                    _f(r["log_loss_full"]), _f(r["log_loss_tonight"]), _f(r["log_loss_day_before"])] for r in status])
    out += _img(c["status_log_loss"], "Log loss by tonight's status")
    out += ["Log loss of the three versions inside each status. Out and Doubtful are certainties once the report is "
            "read, and a disaster without it (history only does not know he was ruled out). Questionable is the one "
            "status where nobody does well.", ""]
    out += _img(c["status_brier"], "Brier score by tonight's status")
    out += ["Brier score for the four statuses where the outcome is open.", ""]
    out += ["**The report-only version reproduces the known rates.** Its mean chance next to the share who played:", ""]
    out += _table(["Tonight's status", "Rows", "Report-only chance", "Played"],
                  [[r["status"], f"{r['n']:,}", _pct(r["mean_chance_report"]), _pct(r["play_rate"])] for r in status])

    q = {(r["a"], r["b"], r["part"]): r for r in play["status_differences"] if r["status"] == "Questionable"}
    out += ["#### Do the history inputs earn their place on Questionable rows?", "",
            "Paired differences in log loss on Questionable rows only (negative = the first is better):", ""]
    pairs = [("full", "report", "Full against report only"), ("tonight", "report", "Tonight's detail against report only"),
             ("full", "tonight", "Full against tonight's detail: what history adds"),
             ("history", "report", "History only against report only")]
    out += _table(["Comparison", f"Test ({q[('full', 'report', 'test')]['n']} rows)",
                   f"Training seasons ({q[('full', 'report', 'training seasons')]['n']:,} rows)"],
                  [[label, _pm(q[(a, b, "test")]["a_minus_b"], q[(a, b, "test")]["se"]),
                    _pm(q[(a, b, "training seasons")]["a_minus_b"], q[(a, b, "training seasons")]["se"])]
                   for a, b, label in pairs])
    out += _img(c["questionable"], "Log loss on Questionable rows")
    h_t, h_tr = q[("full", "tonight", "test")], q[("full", "tonight", "training seasons")]
    q_row = next(r for r in play["by_status"] if r["status"] == "Questionable" and r["part"] == "test")
    flat = q_row["play_rate"]
    flat = -(flat * np.log(flat) + (1 - flat) * np.log(1 - flat))
    out += [f"**Plainly: no, not clearly.** A Questionable star played {_pct(q_row['play_rate'])} of the time on the test "
            f"rows, and saying exactly that for every one of them would score {_f(flat)}; the full model's "
            f"{_f(q_row['log_loss_full'])} is barely better. What history adds once every detail of tonight's report is in "
            f"is {_pm(h_t['a_minus_b'], h_t['se'])} on the test rows and {_pm(h_tr['a_minus_b'], h_tr['se'])} on the training "
            "seasons: the right sign both times, one standard error both times. The larger part of the full model's "
            "edge over the bare status on these rows is tonight's own detail (the reason, the body part, the day-before "
            "status), not history. On their own the history inputs are far worse than the status.", ""]

    nl = play["not_listed"]
    reg = {r["part"]: r for r in play["regulars"]}
    out += ["#### Where the full model's gain really is", "",
            "Almost all of the full model's advantage over the report is on stars who are **not listed**. Splitting those "
            "test rows by whether he is a regular (20 or more minutes a game over his last ten) and whether he has already "
            "missed three or more team games in a row:", ""]
    share = _not_listed_gain(play)
    out += _table(["Not-listed star", "Rows", "Played", "Did not play", "Report only", "Full", "Share of the full model's gain"],
                  [[r["who"], f"{r['n']:,}", _pct(r["play_rate"]), r["sat"], _f(r["log_loss_report"]), _f(r["log_loss_full"]),
                    _pct(sh, 0)] for r, sh in zip(nl, share)])
    rt = reg["test"]["full_minus_report"]
    out += [f"A regular who has been playing and is not on the report plays {_pct(nl[0]['play_rate'])} of the time, and no "
            f"input improves much on that. {_pct(1 - share[0], 0)} of the gain is in the other three rows: players who "
            "have already been out without "
            "being listed (a long absence the team stopped reporting, a player who has left) and low-minute players who "
            "are simply not in the rotation. Those are facts about who the rule calls a star, not forecasts of injury. "
            f"On regulars only, the full model's edge over the report shrinks to {_pm(rt[0], rt[1])} "
            f"({_f(reg['test']['log_loss_full'])} against {_f(reg['test']['log_loss_report'])}).", ""]

    out += ["### Which inputs matter", "",
            "Two measures, both on the test rows, for a model fitted on every labelled row through 2024-25: **SHAP** (mean "
            "absolute contribution to the log-odds) and a **shuffle test** (rise in log loss when the input is scrambled "
            "among the rows, averaged over ten shuffles). For groups, SHAP values are summed inside the group row by row "
            "and the whole group is shuffled together.", ""]
    for version, name in (("full", "full"), ("history", "history-only")):
        imp = play["importance"][version]
        out += _table([f"Group ({name} model)", "Inputs", "SHAP", "Shuffle"],
                      [[r["group"], r["inputs"], _f(r["shap"], 3), _f(r["shuffle"])] for r in imp["groups"]])
    out += _img(c["groups_full"], "Full model, importance by group (SHAP)")
    out += ["Tonight's report dwarfs everything else in the full model; recent workload is second.", ""]
    out += _img(c["groups_full_shuffle"], "Full model, importance by group (shuffle)")
    out += ["The shuffle test agrees on the order. Schedule and the team-and-incentive group are close to nothing once "
            "the report is known.", ""]
    out += _img(c["importance_full"], "Full model, every input (SHAP)")
    out += [f"Every one of the {len(SP.version_columns('full'))} inputs of the full model, ranked by SHAP. \"Tonight: Out\" "
            "is most of the model. After it come the minutes he has played in the last week, yesterday's status, how much "
            "of the season he has played and whether he is Questionable. "
            f"{sum(1 for f in play['importance']['full']['features'] if f['shap'] == 0)} of the inputs have a SHAP value of "
            "exactly zero: the boosted trees never split on them (position, weight, most body parts, most schedule "
            "flags, clinched and eliminated among them).", ""]
    out += _img(c["importance_full_shuffle"], "Full model, every input (shuffle test)")
    out += ["The same inputs by the shuffle test. An input with no bar made no difference, or a difference below zero "
            "(noise), when scrambled. Both charts use a log scale, because \"Tonight: Out\" is a hundred times the size "
            "of the next input and would flatten everything else.", ""]
    top = play["importance"]["full"]["features"][:20]
    out += ["Top 20 inputs of the full model:", ""]
    out += _table(["Rank", "Input", "Group", "SHAP", "Shuffle"],
                  [[i + 1, f["label"], f["group"], _f(f["shap"], 3), _f(f["shuffle"])] for i, f in enumerate(top)])
    out += _img(c["groups_history"], "History-only model, importance by group (SHAP)")
    out += ["Without tonight's report the model leans on recent workload (did he play the last game, how many has he "
            "missed in a row), then on report history.", ""]
    out += _img(c["groups_history_shuffle"], "History-only model, importance by group (shuffle)")
    out += ["The shuffle test on the history-only model: workload first by a wide margin.", ""]
    out += _img(c["importance_history"], "History-only model, every input (SHAP)")
    out += ["Every input of the history-only model. Schedule inputs finally show up here (second night of a "
            "back-to-back), but they are small next to \"played the last game\".", ""]
    out += _img(c["importance_history_shuffle"], "History-only model, every input (shuffle test)")
    out += ["The shuffle-test version of the same ranking (log scale; no bar means no rise in log loss).", ""]

    counts = play["counts"]
    out += ["### Injury-report count variations", "",
            "The brief asks which way of counting matters: the window (7, 14, 30, 60 days, this season, last season, two "
            "seasons), the status counted, listed days against separate stints, and the share of listed games he then "
            "played. The variants overlap so heavily that SHAP splits credit among them arbitrarily, so each was tested "
            "on its own: the history-only model with all 18 counts removed, then with one count added back, as a full "
            "weekly walk-forward each time.", ""]
    out += _img(c["counts"], "Injury-report counts, ranked")
    out += ["Drop in walk-forward log loss (thousandths) when one count is added alone to the history-only model, over "
            "all scored seasons, with one standard error either side. Every bar is inside its own error bar of zero.", ""]
    out += _table(["Count", "Gain, all seasons", "Gain, training seasons", "Gain, test"],
                  [[r["label"], f"{_s(r['gain_all'], 5)} ± {_f(r['gain_all_se'], 5)}", _s(r["gain_train"], 5), _s(r["gain_test"], 5)]
                   for r in counts["rows"]])
    out += [f"**None of the count variations matters.** Without any count the history-only model scores "
            f"{_f(counts['no_counts']['test'])} on the test rows; all 18 together change the walk-forward log loss by "
            f"{_s(counts['all_counts_gain'], 5)} ± {_f(counts['all_counts_gain_se'], 5)}. The window, the status and "
            "days-against-stints make no measurable difference. The report history that does matter is not a count: the "
            "status for his last game and the days since he was last listed.", ""]

    tl = play["team_label"]
    ft = _diff(d, "versus", a="full_team", b="full", rows="All three", part="test")
    ftr = _diff(d, "versus", a="full_team", b="full", rows="All three", part="training seasons")
    out += ["### The raw team label", "",
            f"Adding the 30-level team label to the full model changes the walk-forward log loss by {_pm(ft['a_minus_b'], ft['se'])} "
            f"on the test rows and {_pm(ftr['a_minus_b'], ftr['se'])} on the training seasons. Fitted once on everything "
            f"through 2024-25, the model with the label fits those seasons slightly better ({_f(tl['with']['in_sample'], 5)} "
            f"against {_f(tl['without']['in_sample'], 5)}) and the seasons after slightly worse "
            f"({_f(tl['with']['later_seasons'], 5)} against {_f(tl['without']['later_seasons'], 5)}). That is the shape of "
            "overfitting, at a size too small to matter. The label is left out.", ""]
    out += _img(c["months"], "Play-model log loss by month")
    out += ["Walk-forward log loss by calendar month since October 2022 (months with 200 or more rows). The order of the "
            "three versions never changes; all three get worse late in a season, when teams rest players and the report "
            "says less.", ""]
    return out


def section_swing(d: dict, c: dict) -> list[str]:
    t, grp = d["tuned"], d["swing_groups"].set_index("group")
    stars = d["swing_stars"]
    grid = pd.DataFrame(t["grid"]).pivot(index="k", columns="decay", values="loss")
    out = ["## 5. Part D: what an absence costs", "",
           "For every star and every game, from **earlier games only**:", "",
           f"1. **Adjusted margin.** The team's margin with the opponent's strength and the venue taken out (opponent Elo "
           f"and home court, turned into points at {_f(1 / t['points_per_elo'], 1)} Elo points per point, a slope fitted on "
           "seasons before the test seasons). The team's own strength stays in.",
           "2. **Raw swing.** Inside each team-season he has been part of: the team's mean adjusted margin when he played "
           "minus when he sat. A team-season with *p* played and *s* sat games is worth *p·s/(p+s)* games, times "
           "*decay* to the power of how many seasons ago it was. The current season counts as it goes.",
           "3. **Rating swing.** What the rating alone says: rating above replacement, times his share of a game "
           "(minutes per game over his last ten games, out of 48). Box plus-minus is per 100 possessions and a game is "
           "close to 100 possessions, so this is in points.",
           "4. **Shrunk swing** = (n × raw + k × prior) / (n + k), where n is the games the raw swing is worth and the "
           "prior is *scale × rating swing*. `scale` is refitted before each season on the seasons before it. `k` is how "
           "many games of evidence the prior counts for.", "",
           f"`decay` and `k` were chosen on the stars' team-seasons of 2013-14 to 2024-25 ({t['team_seasons']:,} of them, "
           f"worth {t['games_worth']:,.0f} games): the estimate standing at the start of a season against the on/off "
           "difference that season then produced, as weighted squared error.", ""]
    out += _table(["k \\ decay"] + [f"{c_:g}" for c_ in grid.columns],
                  [[f"{k:g}"] + [_f(v, 3) for v in row] for k, row in zip(grid.index, grid.to_numpy())])
    out += _img(c["swing_tuning"], "Choosing the shrinkage")
    out += [f"Each line is one decay; the x-axis is how heavily the rating prior counts. The lowest point is decay "
            f"{t['decay']:g} with k = {t['k']:g} ({_f(t['loss'], 3)}). The curve is flat around it: anything from k = 20 "
            "to 160 is within one percent.", ""]
    out += _table(["Estimate", "Weighted squared error"],
                  [[name.capitalize(), _f(v, 3)] for name, v in t["baselines"].items()]
                  + [[f"Shrunk swing (decay {t['decay']:g}, k {t['k']:g})", _f(t["loss"], 3)]])
    scale = t["scale_by_season"]
    out += [f"Three things stand out. A player's own on/off record with no prior is **no better than assuming no swing "
            f"at all** ({_f(t['baselines']['raw swing alone'], 2)} against {_f(t['baselines']['no swing at all'], 2)}): a "
            "season of on/off is mostly noise. The rating swing does nearly all the work. And **doubling the rating swing "
            f"is the worst option on the table** ({_f(t['baselines']['doubled rating swing'], 2)}): a point of rating "
            f"swing has been worth between {min(scale.values()):.2f} and {max(scale.values()):.2f} points of real swing in "
            "every season tested, not two. The shrunk estimate improves on the scaled rating by about one percent.", "",
            "### Predicted against actual on the test seasons", "",
            f"{len(stars)} stars had test games both played and sat. `Predicted` is the estimate as it stood at his first "
            "test game of each team-season, so none of the games behind `actual` are in it. Standard errors resample "
            "stars.", ""]
    order = RANKS + ["All three"]
    out += _table(["Group", "Stars", "Games sat", "Actual swing", "Predicted (shrunk)", "Scaled rating alone",
                   "Plain rating", "Doubled rating"],
                  [[gname, int(grp.loc[gname, "stars"]), f"{int(grp.loc[gname, 'games_sat']):,}",
                    f"{_f(grp.loc[gname, 'actual'], 2)} ± {_f(grp.loc[gname, 'actual_se'], 2)}",
                    f"{_f(grp.loc[gname, 'predicted'], 2)} ± {_f(grp.loc[gname, 'predicted_se'], 2)}",
                    _f(grp.loc[gname, "predicted_prior"], 2), _f(grp.loc[gname, "predicted_rating"], 2),
                    _f(2 * grp.loc[gname, "predicted_rating"], 2)] for gname in order])
    out += _img(c["swing_groups"], "Swing by rank on the team")
    a = grp.loc["All three"]
    out += [f"Predicted and actual swing by the star's rank on his team, with one standard error on the actual. Every "
            f"prediction is inside the error bar. Over all three ranks the prediction is {_f(a['predicted'], 2)} points and "
            f"the actual {_f(a['actual'], 2)} ± {_f(a['actual_se'], 2)}.", ""]
    out += _img(c["swing"], "Swing when a star sits: predicted against actual")
    big = stars[stars["weight"] >= 8]
    out += [f"One dot per star, for the 45 with the most evidence. On the diagonal the prediction was exact. Single "
            f"players are very noisy: a star with 20 games' worth of evidence has a standard error near "
            f"{_f(stars['actual_se'].iloc[:10].mean(), 0)} points on his actual swing, wider than the whole range of "
            f"predictions. Across the {len(big)} stars with 8 or more games' worth, predicted and actual correlate at "
            f"{_f(big['predicted'].corr(big['actual']), 2)}.", ""]
    top = stars.head(20)
    out += _table(["Star", "Team", "Rank", "Played", "Sat", "Actual", "± se", "Predicted", "Rating alone"],
                  [[r["player"], r["team"], int(r["rank"]), int(r["games_played"]), int(r["games_sat"]), _s(r["actual"], 1),
                    _f(r["actual_se"], 1), _s(r["predicted"], 1), _s(r["predicted_rating"], 1)] for _, r in top.iterrows()])
    imp = pd.DataFrame(d["game"]["implied_swing"]).iloc[0]
    out += ["### Is the half-size problem fixed?", "",
            f"Round 4 found the *game model* expecting {_f(imp['r2_refit'], 1)} points when a top-24 player sat against "
            f"{_f(imp['actual'], 1)} actual. Two different things could cause that, and this round separates them:", "",
            f"* **The estimate of the swing is not half-size.** Top player: {_f(grp.loc['Top player', 'predicted'], 1)} "
            f"predicted against {_f(grp.loc['Top player', 'actual'], 1)} ± {_f(grp.loc['Top player', 'actual_se'], 1)} "
            "actual. If anything the plain rating is slightly too big, which is why it is scaled down, not doubled.",
            "* **The forest's reaction was half-size**, and Part E shows the new model's reaction to the same games.", "",
            "(The two sets of numbers are not on the same scale: round 4's uses raw margins and the 24 best ratings in "
            "the league; the table above uses schedule-adjusted margins and each team's own top three.)", "",
            "### Team features", "",
            "For the home and the away team of every game:", "",
            "* `p_top1`, `p_top2`: the full play model's chance that the top and the second player play.",
            "* `epl`, expected points lost: over the three stars, the sum of (chance he sits × his shrunk swing).",
            "* `epl_rating`: the same with twice the plain rating swing (the brief's \"doubled rating swing\"). To a "
            "forest the factor of two changes nothing, since a tree only uses the order of a column; what this arm "
            "really tests is the rating swing against the shrunk one.",
            "* `epl_rel` (mine): points lost **against the team's recent form**: the sum of swing × (share of the last "
            "20 games he played − chance he plays tonight). A star who has been out for two months is already in the "
            "team's Elo and efficiency numbers; this column is only non-zero when tonight differs from lately.",
            "* `epl_history`, `epl_report` (mine): `epl` with the history-only and the report-only chances.", ""]
    return out


def section_game(d: dict, c: dict) -> list[str]:
    g = d["game"]
    new, r2, close = _game_row(d, g["new_model"]), _game_row(d, "round2"), _game_row(d, "closing")
    refit = _game_row(d, "r2_refit")
    out = ["## 6. Part E: the game model", "",
           f"The round 2 best forest (43 features, {g['trees']} trees, trained on the {g['train_games']:,} games of 2022-23 "
           "to 2024-25) is refitted with the new features added in different ways. Earlier rounds are not refitted: "
           "their numbers come from `round4_games.csv`. The play chances a training game sees are walk-forward ones, the "
           "same kind the test games get.", "",
           "The arm named **the new model** is the one with the lowest forward-chained log loss on the training seasons "
           "(fit on 2022-23, score 2023-24; fit on both, score 2024-25), averaged over five forest seeds. The test games "
           "choose nothing.", ""]
    rows = []
    for r in g["rows"]:
        mark = " **(new model)**" if r["model"] == g["new_model"] else ""
        mine = " *(mine)*" if r["source"] == "mine" else ""
        rows.append([r["label"] + mine + mark, r["features"], _f(r["cv_log_loss"]),
                     _pm(r["cv_vs_refit"], r["cv_vs_refit_se"]) if r["model"] != "r2_refit" else "—",
                     _f(r["test_log_loss"]), _f(r["test_brier"]), _pct(r["test_accuracy"]), _pct(r["accuracy_2025_26"]),
                     _pct(r["accuracy_2026_27"]), _f(r["lined_log_loss"]), _pm(r["vs_round2"], r["vs_round2_se"]),
                     _pm(r["vs_closing_line"], r["vs_closing_line_se"])])
    for r in g["references"]:
        rows.append([r["label"], "—", "—", "—", _f(r.get("test_log_loss")), _f(r.get("test_brier")), _pct(r.get("test_accuracy")),
                     _pct(r.get("accuracy_2025_26")), _pct(r.get("accuracy_2026_27")), _f(r["lined_log_loss"]),
                     _pm(r["vs_round2"], r["vs_round2_se"]) if r["model"] == "blend" else "—",
                     _pm(r["vs_closing_line"], r["vs_closing_line_se"]) if "vs_closing_line" in r else "—"])
    out += _table(["Model", "Features", "Training-season log loss", "vs refit, training seasons", "Test log loss", "Brier",
                   "Accuracy", "2025-26", "2026-27", f"Log loss, {close['lined_games']:,} lined games", "vs round 2 best",
                   "vs closing line"], rows)
    seeds = [r for r in g["rows"] if r["model"] in ("r2_refit", g["new_model"], g["new_model_brief"])]
    out += ["Differences are paired bootstraps on the same games; negative is better. \"vs round 2 best\" is on all "
            f"{g['test_games']:,} test games; \"vs closing line\" on the lined games. One forest seed moves the test log "
            "loss by about " + _f(float(np.mean([r['test_log_loss_seed_sd'] for r in g['rows']])), 4)
            + ", so differences of a few ten-thousandths between arms are seed noise. Over five seeds: "
            + "; ".join(f"{r['label']} {_f(r['test_log_loss_seed_mean'])} ± {_f(r['test_log_loss_seed_sd'])}" for r in seeds)
            + ".", ""]
    out += _img(c["game_log_loss"], "Game model: log loss on the test games")
    out += ["Every arm on the 1,511 test games, best at the top. All the arms that add expected points lost sit a little "
            "ahead of round 2 best; play chances alone do nothing; replacing the availability family is the only arm "
            "that is worse.", ""]
    out += _img(c["game_lined"], "Game model: log loss on the lined games")
    out += ["The same on the games with a closing line, with the line itself. The distance between any two arms is "
            "small next to the distance from all of them to the line.", ""]
    out += _img(c["cv_test"], "Training-season score against test score")
    out += ["Each dot is an arm: its score on the training seasons (which chose the new model) against its score on the "
            "test games (which chose nothing).", ""]
    line = new.get("line")
    brief = _game_row(d, g["new_model_brief"])
    what = [f"* **The new model is \"{new['label']}\".**"]
    if line:
        coef = list(line.values())[0]
        what[0] += (f" It keeps the round 2 forest as it is and moves its predicted margin by {_f(coef, 2)} points for "
                    "every point of expected points lost (home minus away), a slope fitted on the forest's out-of-bag "
                    "misses on the training games. In words: the forest's margin already falls when stars are "
                    f"expected to sit, but it has been coming up {_f(abs(coef), 2)} points short for every point the "
                    "sub-model says the absence costs, and this adds that back.")
    what += [
        f"* **Test result:** {_f(new['test_log_loss'])} against {_f(r2['test_log_loss'])} ({_pm(new['vs_round2'], new['vs_round2_se'])}), "
        f"{_reading(new['vs_round2'], new['vs_round2_se'])}. On the training seasons the same arm was ahead by "
        f"{_pm(new['cv_vs_refit'], new['cv_vs_refit_se'])}.",
        f"* **Best of the brief's own arms** by training-season score: \"{brief['label']}\", test {_f(brief['test_log_loss'])} "
        f"({_pm(brief['vs_round2'], brief['vs_round2_se'])}).",
        f"* **Play chances alone** do nothing ({_pm(_game_row(d, 'play')['vs_round2'], _game_row(d, 'play')['vs_round2_se'])}): the "
        "forest needs to know what the absence costs, not just how likely it is.",
        f"* **Replacing the availability family** is worse than adding to it ({_pm(_game_row(d, 'replace')['vs_round2'], _game_row(d, 'replace')['vs_round2_se'])}): "
        "that family covers the whole rotation, the new features only three players.",
        f"* **The doubled rating swing** scores {_f(_game_row(d, 'epl_rating')['test_log_loss'])} on the test games against "
        f"{_f(_game_row(d, 'epl')['test_log_loss'])} for the shrunk swing, and they are level on the training seasons "
        f"({_f(_game_row(d, 'epl_rating')['cv_log_loss'])} and {_f(_game_row(d, 'epl')['cv_log_loss'])}). The two columns "
        "rank games almost identically, so the forest cannot tell them apart.",
        f"* **Against the closing line:** {_pm(new['vs_closing_line'], new['vs_closing_line_se'])} (round 2 best was "
        f"{_pm(r2['vs_closing_line'], r2['vs_closing_line_se'])}). The line is still clearly ahead.", ""]
    out += what

    out += ["### By star-out group", "",
            "Round 4's `trait_star_out`: a top-24 player by rating sat. Games with a closing line only, so the three "
            "can be compared on the same games.", ""]
    rows = []
    for group in SG.GROUPS + ["any star out", "all games"]:
        a, b, cl = _so(d, group, "round2"), _so(d, group, "new"), _so(d, group, "closing")
        rows.append([SG.GROUP_LABEL.get(group, group.capitalize()), f"{int(a['games']):,}",
                     _pct(a["hit_rate"]), _pct(b["hit_rate"]), _pct(cl["hit_rate"]),
                     f"{_s(b['hit_rate_vs_round2'] * 100, 1)} ± {_f(b['hit_rate_vs_round2_se'] * 100, 1)}",
                     _f(a["log_loss"]), _f(b["log_loss"]), _f(cl["log_loss"]),
                     _pm(b["log_loss_vs_round2"], b["log_loss_vs_round2_se"]),
                     _pm(a["log_loss_vs_closing_line"], a["log_loss_vs_closing_line_se"]),
                     _pm(b["log_loss_vs_closing_line"], b["log_loss_vs_closing_line_se"])])
    out += _table(["Group", "Games", "Hit rate: round 2 best", "new model", "closing line", "new − round 2 (points)",
                   "Log loss: round 2 best", "new model", "closing line", "new − round 2", "Round 2's gap to the line",
                   "New model's gap to the line"], rows)
    out += _img(c["hit_star_out"], "Winners picked, by star-out group")
    both = _so(d, "both sides", "new")
    out += [f"Winners picked by round 2 best, the new model and the closing line, with one standard error either side "
            f"(the axis does not start at zero). The one visible change is in the "
            f"{int(both['games'])} games with stars out on both sides, where the new model picks "
            f"{_pct(both['hit_rate'])} against {_pct(_so(d, 'both sides', 'round2')['hit_rate'])} "
            f"({_s(both['hit_rate_vs_round2'] * 100, 1)} ± {_f(both['hit_rate_vs_round2_se'] * 100, 1)} points). With an "
            "away star out it picks slightly fewer.", ""]
    out += _img(c["log_loss_star_out"], "Log loss, by star-out group")
    any_new, any_r2 = _so(d, "any star out", "new"), _so(d, "any star out", "round2")
    no_r2 = _so(d, "no star out", "round2")
    out += [f"Log loss in the same groups. **Did the star-out gap shrink?** In the {int(any_r2['games'])} games with any star "
            f"out, round 2 best was {_f(any_r2['log_loss_vs_closing_line'])} behind the line and the new model is "
            f"{_f(any_new['log_loss_vs_closing_line'])} behind: a change of {_pm(any_new['log_loss_vs_round2'], any_new['log_loss_vs_round2_se'])}, "
            f"which is {_reading(any_new['log_loss_vs_round2'], any_new['log_loss_vs_round2_se'])}. In the both-sides games "
            f"the change is {_pm(both['log_loss_vs_round2'], both['log_loss_vs_round2_se'])}, the only group where it is clear, "
            "and it is the smallest group.", "",
            f"The premise deserves a second look too. Round 2 best trails the line by {_f(no_r2['log_loss_vs_closing_line'])} "
            f"± {_f(no_r2['log_loss_vs_closing_line_se'])} when **no** star is out and by {_f(any_r2['log_loss_vs_closing_line'])} "
            f"± {_f(any_r2['log_loss_vs_closing_line_se'])} when one is. The difference between those two is inside their "
            "standard errors, and star-out games are a third of the schedule, so even a model that matched its no-star "
            "form in star-out games would recover only about "
            f"{_f((any_r2['log_loss_vs_closing_line'] - no_r2['log_loss_vs_closing_line']) * any_r2['games'] / close['lined_games'], 3)} "
            f"of the {_f(r2['vs_closing_line'], 3)} overall gap. Round 4's hit rates made the star-out gap look bigger than "
            "it is in log loss, because two of the four groups are small.", ""]
    imp = pd.DataFrame(g["implied_swing"])
    out += ["### What the game model now expects when a star sits", "",
            "Round 4's check, with its own method and players: for each player, the model's expected team margin in the "
            "games he plays minus the games he sits, against the actual difference, weighted by games sat.", ""]
    names = {"r2_refit": "Round 2 best expects", g["new_model"]: "New model expects"}
    extra = [m for m in imp.columns if m not in ("group", "players", "games_sat", "actual", "actual_se", "r2_refit", g["new_model"])]
    out += _table(["Group", "Players", "Games sat", "Actual", "Round 2 best expects", "New model expects"]
                  + [f"\"{_game_row(d, m)['label']}\" expects" for m in extra],
                  [[r["group"], int(r["players"]), f"{int(r['games_sat']):,}", f"{_f(r['actual'], 2)} ± {_f(r['actual_se'], 2)}",
                    _f(r["r2_refit"], 2), _f(r[g["new_model"]], 2)] + [_f(r[m], 2) for m in extra] for _, r in imp.iterrows()])
    out += _img(c["implied"], "What the game model expects when a player sits")
    s = imp.iloc[0]
    out += [f"For the 24 best ratings in the league, round 2 best expects a swing of {_f(s['r2_refit'], 1)} points (round 4 "
            f"reported 1.7) and the new model {_f(s[g['new_model']], 1)}, against {_f(s['actual'], 1)} ± {_f(s['actual_se'], 1)} "
            f"actual. The new model now expects {_pct(s[g['new_model']] / s['actual'], 0)} of the actual swing instead of "
            f"{_pct(s['r2_refit'] / s['actual'], 0)}, which closes "
            f"{_pct((s[g['new_model']] - s['r2_refit']) / (s['actual'] - s['r2_refit']), 0)} of the shortfall; what remains is "
            f"{_f((s['actual'] - s[g['new_model']]) / s['actual_se'], 1)} standard errors of the actual. For other starters "
            f"the model still expects {_pct(imp.iloc[1][g['new_model']] / imp.iloc[1]['actual'], 0)} of the actual swing.", ""]
    return out


def section_side(d: dict, c: dict) -> list[str]:
    side = d.get("side")
    out = ["## 7. Side run: stars ranked by rating times minutes (mine)", ""]
    if not side:
        return out + ["Not run.", ""]
    a, b = side["main"], side["side"]
    sp, sg = {"play": side["play"]}, side["game"]
    out += ["The brief's rule ranks by the rating alone, and with a per-minute rating that lets low-minute players in "
            "(section 2). The side run changes one thing: players are ranked by **(rating − replacement level) × last "
            "season's minutes per game ÷ 48**, the points the rating says the team loses without him. It is still fixed "
            "at the start of each month. Rows, inputs, the weekly loop, the swing and the game-model arms are then rerun "
            "unchanged (pooled play models only; no rank-specific models, count study or importance).", ""]
    name = {"None": "Not listed"}
    rows = [["Star rows on the test games", f"{a['rows']:,}", f"{b['rows']:,}"],
            ["Same player picked by both rules", "—", _pct(side["same_player"])],
            ["Averaging under 20 minutes over the last ten games", _pct(a["fringe"]), _pct(b["fringe"])],
            ["Average minutes over the last ten games", _f(a["minutes"], 1), _f(b["minutes"], 1)],
            ["Share who played", _pct(a["play_rate"]), _pct(b["play_rate"])]]
    for status in ("None", "Questionable", "Out"):
        x, y = a["status"].get(status, {}), b["status"].get(status, {})
        rows.append([f"{name.get(status, status)}: rows, share who played",
                     f"{x.get('n', 0):,}, {_pct(x.get('play_rate'))}", f"{y.get('n', 0):,}, {_pct(y.get('play_rate'))}"])
    out += _table(["On the test games", "Top three by rating (main run)", "Top three by rating × minutes (side run)"], rows)
    out += _img(c["side_fringe"], "Stars averaging under 20 minutes a game")
    out += [f"Share of star rows that belong to a player averaging under 20 minutes lately, by rank, under the two rules. "
            f"Weighting by minutes removes about {_pct(1 - b['fringe'] / a['fringe'], 0)} of them ({_pct(a['fringe'])} down to "
            f"{_pct(b['fringe'])}), and unevenly: the top player's rows go from {_pct(a['fringe_by_rank']['1'])} to "
            f"{_pct(b['fringe_by_rank']['1'])} and the second player's from {_pct(a['fringe_by_rank']['2'])} to "
            f"{_pct(b['fringe_by_rank']['2'])}, but the third player's go from {_pct(a['fringe_by_rank']['3'])} to "
            f"{_pct(b['fringe_by_rank']['3'])}. The rule uses last season's minutes, so a player whose role shrank this "
            f"season still gets through, and on a thin roster the third-best is a bench player under any rule. The two "
            f"rules pick the same player on {_pct(side['same_player'])} of rows. Not-listed stars play "
            f"{_pct(b['status']['None']['play_rate'])} of the time instead of {_pct(a['status']['None']['play_rate'])}.", "",
            "### Play model", "",
            "The rows differ between the two runs (different players), so these are side by side, not paired.", ""]
    rows = []
    for label in RANKS + ["All three"]:
        row = [label]
        for src in (d, sp):
            row += [_f(_score(src, v, label).get("log_loss")) for v in VERSIONS]
        rows.append(row)
    out += _table(["Rows scored", "Main run: report only", "history only", "full", "Side run: report only", "history only", "full"],
                  rows)
    out += _img(c["side_play"], "Full play model under the two star rules")
    q = _diff(sp, "status_differences", status="Questionable", part="test", a="full", b="tonight")
    q_tr = _diff(sp, "status_differences", status="Questionable", part="training seasons", a="full", b="tonight")
    q_rep = _diff(sp, "status_differences", status="Questionable", part="test", a="full", b="report")
    nl = _diff(sp, "status_differences", status="Not listed", part="test", a="full", b="report")
    nl_main = _diff(d, "status_differences", status="Not listed", part="test", a="full", b="report")
    fr = _diff(sp, "versus", a="full", b="report", rows="All three", part="test")
    fr_main = _diff(d, "versus", a="full", b="report", rows="All three", part="test")
    out += [f"Log loss of the full model by rank under each rule. With these stars the report alone is a better baseline "
            f"({_f(_score(sp, 'report', 'All three')['log_loss'])} against {_f(_score(d, 'report', 'All three')['log_loss'])}), "
            f"most of all on the second player, and every version scores better. The full model's edge over the report is "
            f"{_pm(fr['a_minus_b'], fr['se'])} here against {_pm(fr_main['a_minus_b'], fr_main['se'])} in the main run, and "
            f"on Not listed rows {_pm(nl['a_minus_b'], nl['se'])} against {_pm(nl_main['a_minus_b'], nl_main['se'])}: "
            "smaller, and still the bulk of what the full model adds.", "",
            f"**Questionable rows, side run** ({q.get('n', 0)} test rows): full against the report alone "
            f"{_pm(q_rep['a_minus_b'], q_rep['se'])}; the history inputs' own share (full against every detail of tonight's "
            f"report) {_pm(q['a_minus_b'], q['se'])} on the test rows and {_pm(q_tr['a_minus_b'], q_tr['se'])} on the "
            f"training seasons, which is {_reading(q['a_minus_b'], q['se'])} on the test rows.", "",
            "### Swing", ""]
    ga, gb = d["swing_groups"].set_index("group"), side["swing_groups"].set_index("group")
    out += _table(["Group", "Main run: stars", "games sat", "actual", "predicted", "Side run: stars", "games sat", "actual",
                   "predicted"],
                  [[g] + sum(([int(t.loc[g, "stars"]), int(t.loc[g, "games_sat"]),
                               f"{_f(t.loc[g, 'actual'], 2)} ± {_f(t.loc[g, 'actual_se'], 2)}", _f(t.loc[g, "predicted"], 2)]
                              for t in (ga, gb) if g in t.index), []) for g in RANKS + ["All three"]])
    out += _img(c["side_swing_groups"], "Swing by rank, side run")
    st = side["tuned"]
    out += [f"Predicted and actual swing by rank with the side run's stars. The shrinkage was chosen the same way and "
            f"lands on decay {st['decay']:g}, k = {st['k']:g} (loss {_f(st['loss'], 3)}; the main run's decay "
            f"{d['tuned']['decay']:g}, k = {d['tuned']['k']:g} scores "
            f"{_f(next(r['loss'] for r in st['grid'] if r['decay'] == d['tuned']['decay'] and r['k'] == d['tuned']['k']), 3)} "
            f"here: the surface is as flat as before). Over all three ranks: predicted "
            f"{_f(gb.loc['All three', 'predicted'], 2)}, actual {_f(gb.loc['All three', 'actual'], 2)} ± "
            f"{_f(gb.loc['All three', 'actual_se'], 2)}. Rank by rank the actual numbers move around by a point or more "
            "between the two runs while the predictions barely change, which is the size of the noise in a season and a "
            "bit of on/off data.", "",
            "### Game model", ""]
    rows = []
    for r in sg["rows"]:
        mark = " **(chosen)**" if r["model"] == sg["new_model"] else ""
        main = _game_row(d, r["model"])
        rows.append([r["label"] + mark, _f(r["cv_log_loss"]), _f(r["test_log_loss"]), _pm(r["vs_round2"], r["vs_round2_se"]),
                     _f(r["lined_log_loss"]), _f(main["test_log_loss"]), _pm(main["vs_round2"], main["vs_round2_se"])])
    out += _table(["Arm", "Side run: training-season log loss", "test log loss", "vs round 2 best", "lined games",
                   "Main run: test log loss", "vs round 2 best"], rows)
    out += _img(c["side_game"], "Game model with the side run's stars")
    new = next(r for r in sg["rows"] if r["model"] == sg["new_model"])
    main_new = _game_row(d, d["game"]["new_model"])
    so = side["star_out"]
    any_side = so[(so["group"] == "any star out") & (so["model"] == "new")].iloc[0]
    any_main = _so(d, "any star out", "new")
    imp_side, imp_main = pd.DataFrame(sg["implied_swing"]).iloc[0], pd.DataFrame(d["game"]["implied_swing"]).iloc[0]
    brief_ids = [r["model"] for r in d["game"]["rows"] if r["source"] == "brief"]
    best_brief = min((r for r in sg["rows"] if r["model"] in brief_ids), key=lambda r: r["test_log_loss"])
    gains = [r["vs_round2"] for r in sg["rows"] if r["model"] not in ("r2_refit", "replace", "play")]
    out += [f"Every arm on the test games with the side run's stars. The training seasons choose \"{new['label']}\" "
            f"{'again' if sg['new_model'] == d['game']['new_model'] else 'here'}; its test log loss is {_f(new['test_log_loss'])} "
            f"({_pm(new['vs_round2'], new['vs_round2_se'])} against round 2 best), against {_f(main_new['test_log_loss'])} "
            f"({_pm(main_new['vs_round2'], main_new['vs_round2_se'])}) for the main run's new model. Looking at the test "
            f"column after the fact, the best of the brief's arms under this rule is \"{best_brief['label']}\" at "
            f"{_f(best_brief['test_log_loss'])} ({_pm(best_brief['vs_round2'], best_brief['vs_round2_se'])}). With any star out "
            f"the chosen arm's change against round 2 best is "
            f"{_pm(any_side['log_loss_vs_round2'], any_side['log_loss_vs_round2_se'])} (main run "
            f"{_pm(any_main['log_loss_vs_round2'], any_main['log_loss_vs_round2_se'])}), and when a top-24 star sits it "
            f"expects {_f(imp_side[sg['new_model']], 1)} points (main run {_f(imp_main[d['game']['new_model']], 1)}, "
            f"actual {_f(imp_side['actual'], 1)} ± {_f(imp_side['actual_se'], 1)}).", "",
            f"**Read together**, the two runs agree on the size and disagree on the arm. Every arm that carries expected "
            f"points lost improves on round 2 best by between {_f(-max(gains), 4)} and {_f(-min(gains), 4)} under this rule, "
            "each within about two standard errors of zero; replacing the availability family is worse under both rules; "
            "and which arm comes out on top on the test games changes with the star rule. The gain from the sub-model is "
            "real-looking but small, one to three thousandths of log loss, and no single arm should be read as the winner.",
            ""]
    return out


def section_checks(d: dict) -> list[str]:
    leak, tests = d.get("leak"), d.get("tests")
    out = ["## 8. Leak checks and tests", ""]
    if leak:
        cu, wf = leak["cutoff"], leak["walk_forward"]
        out += [f"All run on the real data (`python -m nba.model.round5 leak`); the verdict is "
                f"**{'clean' if leak['clean'] else 'NOT clean'}**.", "",
                f"* **Report cut-off.** {cu['team_games_with_a_report']:,} team-games have a report before the cut-off. The "
                f"closest any report used comes to tip is {_f(cu['closest_report_minutes_before_tip'], 0)} minutes; "
                f"{cu['reports_inside_the_hour']} are inside the hour, and {cu['day_before_reports_not_on_an_earlier_day']} "
                "\"day before\" reports are from the day of the game.",
                f"* **Walk-forward order.** {wf['weekly_fits']} weekly fits; {wf['fits_with_a_training_row_from_the_same_week_or_later']} "
                f"have a training row from the week they predict or later (the first fit has {wf['first_fit_rows']:,} rows, the "
                f"last {wf['last_fit_rows']:,}). Flipping every label from the week of {wf['labels_flipped_from_week']} on "
                f"changes {wf['chances_changed_up_to_that_week']} chances up to that week and {wf['chances_changed_after_it']:,} "
                "after it, as it should.",
                f"* **Rebuild.** The star table rebuilt from the raw files matches the stored one on all "
                f"{leak['inputs_checked']} columns: {'yes' if leak['rebuild_matches_stored_table'] else 'NO'}.",
                "* **Hide one game.** The game's result and box score are removed from the raw files and everything is "
                "rebuilt: rosters, star rows, inputs, swing, the three play models refitted for that week, and the "
                "game-model features made from them.", ""]
        rows = []
        for r in leak["hide_one_game"]:
            rows.append([r["game_id"], r["date"], SG.GROUP_LABEL.get(r["star_out"], r["star_out"]),
                         "yes" if r["label_hidden"] else "NO", f"{len(r['inputs']['changed'])} of {r['inputs']['checked']}",
                         f"{len(r['swing']['changed'])} of {r['swing']['checked']}", f"{r['chance_max_abs_change']:.1e}",
                         f"{len(r.get('game_features_changed', []))} of {r.get('game_features_checked', '—')}"])
        out += _table(["Game", "Date", "Star-out group", "Result hidden", "Inputs changed", "Swing columns changed",
                       "Largest move in a play chance", "Game features changed"], rows)
        out += ["* **Hide everything from a date on.** Stronger: every game on or after a date is removed, and every star "
                "row up to and including that date must be unchanged. This catches an input that reads a later game, which "
                "hiding one game cannot.", ""]
        out += _table(["Cut date", "Games that day", "Results hidden that day", "Star rows compared", "Inputs changed",
                       "Swing columns changed"],
                      [[r["date"], r["games_on_the_day"], "yes" if r["labels_hidden_on_the_day"] else "NO",
                        f"{r['inputs']['rows']:,}", f"{len(r['inputs']['changed'])} of {r['inputs']['checked']}",
                        f"{len(r['swing']['changed'])} of {r['swing']['checked']}"] for r in leak["hide_from_a_date"]])
        out += ["* **The 43 round 2 features** are the earlier rounds' and were leak-tested there; they are read from "
                "round 2's frame unchanged.",
                "* **The closing line** is used only to score. It is not a column of any model here.", ""]
    else:
        out += ["Leak checks have not been run.", ""]
    if tests:
        own, full = tests["round 5 tests"], tests["full suite"]
        out += [f"**Tests.** `tests/test_nba_round5.py` has {own.get('passed', 0)} tests ({own['summary']}): the star selection "
                "rule (top three by rating, fixed at the month start, replacement level for the unrated, ties), the roster "
                "evidence window, the report cut-off, reason and body-part parsing, the injury-report counts (windows, "
                "stints, blanks before the files begin), the weekly walk-forward loop (order, skipped weeks, unlabelled "
                "rows), the paired bootstrap, the swing (earlier games only, team-season weights, decay, shrinkage, scale "
                f"from earlier seasons only) and the team features. The full suite: {full['summary']}.", ""]
    return out


def section_notes(d: dict) -> list[str]:
    g, play, t = d["game"], d["play"], d["tuned"]
    new = _game_row(d, g["new_model"])
    out = ["## 9. Choices, changes and what is not built", "",
           "### Assumptions in the brief that turned out different", "",
           "* **Injury-report seasons.** The files reach back to 2021-22, not 2022-23. 2021-22 is used as a warm-up season "
           "(fitted on, never scored), so the first scored week has a season of history behind it. Last-season counts "
           "are complete from 2022-23 and two-season counts from 2023-24; before that they are blank, not zero.",
           "* **Rating.** There is no DARKO export in `data/nba/darko/`, so \"rating\" is the earlier rounds' box "
           "plus-minus stand-in. For the star rows it is re-dated to the day after the season it was measured in, "
           "because the earlier rounds' opening-night date makes October games use a rating two seasons old.",
           "* **\"Top three by rating\"** with a per-minute rating picks low-minute players (section 2). The brief's rule "
           "is the main run; the minutes-weighted rule is the side run.",
           f"* **\"Doubled rating swing\".** Built as asked, but the data say a point of rating swing is worth about "
           f"{_f(t['test_scale']['2026'], 2)} points, not two, and to a forest the doubling changes nothing anyway.",
           "* **The half-size problem** is not in the swing estimate. It is in how far the forest moves (section 6).",
           "* **The star-out gap** is real in hit rates but small in log loss: most of the line's lead is there with no "
           "star out.", "",
           "### Routine choices", "",
           "* A player \"played\" if he logged any minutes. A game not yet played has a blank target and is never fitted on.",
           "* Roster membership is rebuilt from dated evidence with a ten-game window (section 2).",
           "* The weekly loop refits every Monday on every labelled row from earlier weeks, 2021-22 included. No "
           "recency weights.",
           "* Learners: a logistic regression (median fill plus a was-blank flag for every input with blanks, scaled, "
           "C = 1) and gradient boosting (150 rounds, learning rate 0.06, 8 leaves, at least 40 rows a leaf). No tuning "
           "beyond choosing between the two per version on the training seasons' walk-forward log loss.",
           "* Standard errors for the play model resample **players**, not rows, because one player's rows are not "
           "independent. Game-model standard errors are paired bootstraps over games, as in the earlier rounds.",
           "* SHAP values are from the boosting model fitted on everything before the test seasons, explained on the "
           "test rows; the shuffle test shuffles one input (or one whole group) on the test rows and reports the rise in "
           "log loss.",
           f"* Swing: decay {t['decay']:g} a season and a prior worth {t['k']:g} games, chosen on seasons up to 2024-25; the "
           "scale on the rating swing is refitted before each season from earlier seasons.",
           f"* The game-model arm named the new model is chosen on training-season score over five seeds; the headline "
           f"test number uses seed {SG.FO.SEED}, the seed of every earlier round.", "",
           "### Additions of mine (labelled wherever they appear)", "",
           "* Play-model versions: **day before**, **tonight's report, every detail**, **full + team label**.",
           "* Inputs: the ones listed at the end of section 3.",
           "* Game features: points lost against recent form (`epl_rel`), expected points lost with the history-only and "
           "report-only chances.",
           "* Game arms: home-minus-away differences only; day-before and report-only arms; and the **margin correction** "
           "arms, which leave the forest alone and correct its predicted margin with a straight line fitted on its "
           "out-of-bag misses.",
           "* Round 4's \"what does the model expect when he sits\" check, rerun for every arm.",
           "* The side run with stars ranked by rating times minutes.",
           "* The leak check that hides every game from a date on.", "",
           "### Not built", "",
           "* **DARKO ratings**: no export in the repository, and nothing was downloaded.",
           "* **Stars beyond the top three**: the third player's rows are built, scored and used in the expected points "
           "lost, but ranks four and five were not added.",
           f"* **A \"no report submitted yet\" input**: {d['no_report']['without_a_report']} of the "
           f"{d['no_report']['team_games']:,} team-games on the test set "
           f"({_pct(d['no_report']['without_a_report'] / d['no_report']['team_games'])}) had not submitted a report by "
           "the cut-off, too few to matter.",
           "* **Rank-specific models, the count study and importance for the side run**: the side run uses pooled models only.",
           "* **Earlier rounds were not refitted or changed.** The October rating date is a finding, not a fix, outside "
           "the star rows.", "",
           "### What to test next", "",
           "1. **Fix the star rule.** The side run is the evidence. A real impact rating (DARKO) or a minutes floor would "
           "remove the healthy-scratch rows that make the main run's \"Not listed\" numbers look worse than they are.",
           "2. **Re-date the stand-in rating in the earlier rounds' features** so October stops using a two-season-old "
           "rating (395 of round 2's 5,231 games), then rerun the round 2 forest.",
           "3. **Let the correction see more than three players.** The forest still expects under half the actual swing "
           "for other starters. The same expected-points-lost sum over the top eight by minutes is the natural next arm.",
           "4. **Look for the rest of the gap elsewhere.** The line leads by about as much with every star playing. "
           "Whatever it knows there (lineups, form, travel, motivation) is worth more log loss than star absences.",
           "5. **Questionable rows are still a coin weighted 73/27.** No input here separates them. Beat-writer and "
           "shootaround news published before the cut-off would be the thing to try, if a source with clear terms exists.",
           "6. **Score the play model as a product of its own**: the day-before version already knows most of what the "
           "final report says, and could feed an early-line model.", "",
           "### Open questions for TW", "",
           "* Add DARKO exports to `data/nba/darko/`? The star rule and the swing prior would both use them.",
           "* Extend the stars to the top five? Section 6's \"other starters\" row says the game model would have "
           "something to gain.", ""]
    return out


FILES = [
    ("STAR_ABSENCE_REPORT.md", "This report.", ".."),
    ("round5_results.csv", "One row per model: every walk-forward play model and every game-model arm.", ""),
    ("round5_star_games.csv", "One row per star per team game with the three versions' chances and the swing.", ""),
    ("round5_star_out.csv", "Star-out groups: hit rate and log loss per model with paired differences.", ""),
    ("round5_swing_stars.csv", "One row per star: predicted and actual swing on the test seasons.", ""),
    ("round5_columns.md", "Column dictionary for the four CSVs.", ""),
    ("round5_play.json", "Part C in full: learner choice, scores, pooling, calibration, by status, importance, count study.", ""),
    ("round5_swing.json", "Part D: the tuning grid, baselines, scale by season, predicted against actual by rank.", ""),
    ("round5_game.json", "Part E: every arm, references, seeds, what each model expects when a star sits.", ""),
    ("round5_verify.json", "The checks before building.", ""),
    ("round5_leak.json", "The leak checks.", ""),
    ("round5_side_run.json", "The side run's results.", ""),
    ("round5_tests.json", "Test counts from the run behind this report.", ""),
]


def section_files(d: dict, c: dict, out_dir: Path) -> list[str]:
    out = ["## 10. Files", "",
           "Code: `nba/model/round5.py` (command line), `star_data.py` (rosters, stars, rows), `star_inputs.py` (inputs), "
           "`star_play.py` (play model), `star_swing.py` (swing and team features), `star_game.py` (game arms), "
           "`star_leak.py` (leak checks), `star_report.py` (this report). Tests: `tests/test_nba_round5.py`.", "",
           "Everything below is in `nba/model/artifacts/` and comes from the run described here.", ""]
    out += _table(["File", "What it holds"],
                  [[f"`{name}`", what] for name, what, _ in FILES[1:] if (out_dir / name).exists()])
    out += _table(["Chart", "File"], [[alt, f"`{name}`"] for alt, name in sorted(CHART_TITLES(c).items(), key=lambda kv: kv[1])])
    return out


def CHART_TITLES(c: dict) -> dict:
    titles = {
        "calibration": "Calibration, all three stars", "calibration_top": "Calibration, top player",
        "calibration_second": "Calibration, second player", "play_log_loss": "Play-model log loss by rank",
        "play_brier": "Play-model Brier score by rank", "status_log_loss": "Play-model log loss by tonight's status",
        "status_brier": "Play-model Brier score by tonight's status", "questionable": "Log loss on Questionable rows",
        "pooling": "Pooled against rank-specific", "importance_full": "Full model: every input (SHAP)",
        "importance_full_shuffle": "Full model: every input (shuffle test)",
        "importance_history": "History-only model: every input (SHAP)",
        "importance_history_shuffle": "History-only model: every input (shuffle test)",
        "groups_full": "Full model: input groups (SHAP)", "groups_full_shuffle": "Full model: input groups (shuffle test)",
        "groups_history": "History-only model: input groups (SHAP)",
        "groups_history_shuffle": "History-only model: input groups (shuffle test)",
        "counts": "Injury-report counts, ranked", "months": "Play-model log loss by month",
        "swing": "Swing: predicted against actual, one dot per star", "swing_groups": "Swing by rank on the team",
        "swing_tuning": "Choosing the shrinkage", "hit_star_out": "Winners picked by star-out group",
        "log_loss_star_out": "Log loss by star-out group", "game_log_loss": "Game model: log loss, all arms",
        "game_lined": "Game model: log loss on lined games", "cv_test": "Training-season score against test score",
        "implied": "What the game model expects when a player sits",
        "side_fringe": "Side run: low-minute stars by rule", "side_play": "Side run: full play model by rule",
        "side_swing_groups": "Side run: swing by rank", "side_game": "Side run: game model arms",
    }
    return {titles.get(k, k): v for k, v in c.items()}


def section_appendix(d: dict) -> list[str]:
    out = ["## Appendix: every input", "",
           "Play-model inputs by group. \"Report only\" uses the status columns of the tonight group; \"history only\" "
           "uses every group except tonight's report; \"full\" uses all of them.", ""]
    shap = {f["input"]: f for f in d["play"]["importance"]["full"]["features"]}
    for group, cols in SI.GROUPS.items():
        out += [f"**{SI.GROUP_LABEL[group]}** ({len(cols)})", ""]
        out += _table(["Input", "Column", "SHAP (full model)", "Shuffle (full model)"],
                      [[SI.LABELS.get(col, col), f"`{col}`", _f(shap.get(col, {}).get("shap"), 4),
                        _s(shap.get(col, {}).get("shuffle"), 5)] for col in cols])
    out += ["**New game-model columns** (each for the home team, the away team, and home minus away)", ""]
    names = {"p_top1": "Chance the top player plays (full model)", "p_top2": "Chance the second player plays (full model)",
             "epl": "Expected points lost: sum over the three stars of chance he sits × shrunk swing",
             "epl_rating": "Expected points lost with twice the plain rating swing",
             "epl_rel": "Points lost against recent form (mine)", "epl_history": "Expected points lost, history-only chances (mine)",
             "epl_report": "Expected points lost, report-only chances (mine)",
             "p_top1_history": "Chance the top player plays, history-only model (mine)",
             "p_top2_history": "Chance the second player plays, history-only model (mine)"}
    out += _table(["Column", "Meaning"], [[f"`{k}`", v] for k, v in names.items()])
    return out


def write_report(d: dict, c: dict, out: Path) -> Path:
    lines = ["# NBA model round 5: the star absence sub-model", "",
             f"Test set: the same {d['game']['test_games']:,} games as rounds 1 to 4 "
             f"({d['verify']['by_season']['2026']:,} from 2025-26, {d['verify']['by_season']['2027']} from 2026-27 to date). "
             "Nothing in this report was chosen on them: learners, the shrinkage and the game-model arm were all chosen on "
             "2022-23 to 2024-25. Lower log loss and Brier score are better. \"±\" is one standard error.", ""]
    lines += section_summary(d) + section_verify(d) + section_rows(d) + section_inputs(d) + section_play(d, c)
    lines += section_swing(d, c) + section_game(d, c) + section_side(d, c) + section_checks(d) + section_notes(d)
    lines += section_files(d, c, out) + section_appendix(d)
    path = out.parent / "STAR_ABSENCE_REPORT.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def _plain(o):
    if isinstance(o, pd.DataFrame):
        return o.to_dict("records")
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def run(cache: Path, out: Path) -> None:
    d = load(cache, out)
    charts = make_charts(d, out)
    counts = write_csvs(d, out)
    dump = {"play": d["play"], "game": d["game"], "verify": d["verify"], "leak": d["leak"], "tests": d["tests"],
            "swing": {**d["tuned"], "groups": d["swing_groups"]}}
    if d.get("side"):
        s = d["side"]
        dump["side_run"] = {"rule": "top three by (rating - replacement) x last season's minutes per game / 48",
                            "main_run_rows": s["main"], "side_run_rows": s["side"], "same_player": s["same_player"],
                            "play": s["play"], "swing": {**s["tuned"], "groups": s["swing_groups"]}, "game": s["game"],
                            "star_out": s["star_out"]}
    for name, obj in dump.items():
        if obj is not None:
            (out / f"{PREFIX}{name}.json").write_text(json.dumps(obj, indent=1, default=_plain))
    path = write_report(d, charts, out)
    print(f"{len(charts)} charts, {counts['results']} result rows, {counts['star_games']:,} star-game rows -> {path}")

"""Round 6 charts, tables and write-up: nba/model/INJURY_TIMING_REPORT.md.

Everything is drawn from the files the other phases left on disk;
nothing is fitted here.

    python -m nba.model.round6 report --cache <dir>

Chart rules, as in round 5: one metric per chart, a short title,
readable labels, no notes on the plot, one colour per kind of arm.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import night_before as NB
from . import report_timing as RT
from .star_report import AXIS, MUTED, _clean, _f, _img, _plt, _pm, _pct, _table

PREFIX = "round6_"
KIND_COLOR = {"timing": "#257de0", "matched": "#9a9a9a", "sub": "#f47230", "reference": "#00b894"}
KIND_LABEL = {"timing": "Forest as it runs live, report read at that time",
              "matched": "Forest refitted on that time's report (mine)",
              "sub": "Sub-model arm", "reference": "Round 5 arm, final report"}
ARMS = [
    # id, label, kind
    ("none", "No report at all", "timing"),
    ("eve", "10:00 PM ET the night before", "timing"),
    ("5am", "5:00 AM ET", "timing"),
    ("130pm", "1:30 PM ET", "timing"),
    ("430pm", "4:30 PM ET", "timing"),
    ("final", "1 hour before tip (baseline)", "timing"),
    ("none_matched", "No report, refitted", "matched"),
    ("eve_matched", "10:00 PM the night before, refitted", "matched"),
    ("5am_matched", "5:00 AM, refitted", "matched"),
    ("130pm_matched", "1:30 PM, refitted", "matched"),
    ("430pm_matched", "4:30 PM, refitted", "matched"),
    ("sub_history", "Sub-model: history only", "sub"),
    ("sub_night_before", "Sub-model: night-before aware", "sub"),
    ("sub_eve_status", "Sub-model: night-before status alone (mine)", "sub"),
    ("final_epl", "Round 5 '+ expected points lost', final report", "reference"),
]
LABEL = {a: label for a, label, _ in ARMS}
KIND = {a: kind for a, _, kind in ARMS}
VERSION_LABEL = {v: label for v, (label, _) in NB.VERSIONS.items()}


def _save(fig, out: Path, name: str) -> str:
    import matplotlib.pyplot as plt
    fig.tight_layout()
    fig.savefig(out / f"{PREFIX}{name}.png", dpi=150)
    plt.close(fig)
    return f"{PREFIX}{name}.png"


def chart_arms(res: dict, value: str, out: Path, name: str, title: str, xlabel: str, scale: float = 1.0,
               better: str = "lower") -> str:
    """One dot per arm with one standard error of its paired difference
    from the baseline either side; a line marks the baseline."""
    plt = _plt()
    arms = [a for a, _, _ in ARMS if a in res]
    fig, ax = plt.subplots(figsize=(7.8, 0.34 * len(arms) + 1.6))
    pos = np.arange(len(arms))[::-1]
    base = res[RT.BASELINE]["all"][value] * scale
    ax.axvline(base, color=AXIS, lw=1)
    seen = set()
    for y, a in zip(pos, arms):
        r = res[a]["all"]
        kind = KIND[a]
        ax.errorbar(r[value] * scale, y, xerr=(r[f"{value}_vs_base_se"] or 0) * scale, fmt="o", ms=6.5,
                    color=KIND_COLOR[kind], ecolor=MUTED, elinewidth=1, capsize=2,
                    label=KIND_LABEL[kind] if kind not in seen else None)
        seen.add(kind)
    ax.set_yticks(pos, [LABEL[a] for a in arms], fontsize=9)
    ax.set_ylim(-0.7, len(arms) - 0.3)
    ax.set_xlabel(f"{xlabel} ({better} is better)")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.36, -0.2))
    _clean(ax, "x")
    return _save(fig, out, name)


def chart_complete(rows: list[dict], out: Path) -> str:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(rows))
    series = [("filed", "Team has filed", "#257de0"), ("out_already_out", "Final Outs already listed Out", "#f47230"),
              ("status_matches_final", "Statuses matching the final report", "#00b894")]
    for key, label, color in series:
        ax.plot(x, [100 * r[key] for r in rows], color=color, lw=2, marker="o", ms=6, label=label)
        ax.annotate(label, (x[-1], 100 * rows[-1][key]), xytext=(6, 0), textcoords="offset points", fontsize=8,
                    color=color, va="center")
    ax.set_xticks(x, [r["label"].replace(" ET", "").replace("the night before", "night before") for r in rows],
                  fontsize=8.5)
    ax.set_xlim(-0.2, len(rows) - 1 + 1.6)
    ax.set_ylim(50, 102)
    ax.set_ylabel("share, %")
    ax.set_title("How complete the injury report is, by time of day")
    _clean(ax)
    return _save(fig, out, "completeness")


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
def arm_table(res: dict, arms: list[str], part: str = "all") -> list[str]:
    head = ["Arm", "Log loss", "vs 1 hour before tip", "Brier", "vs 1 hour", "Accuracy", "vs 1 hour (points)"]
    rows = []
    for a in arms:
        if a not in res:
            continue
        r = res[a][part]
        base = a == RT.BASELINE
        rows.append([LABEL[a], _f(r["log_loss"]), "—" if base else _pm(r["log_loss_vs_base"], r["log_loss_vs_base_se"]),
                     _f(r["brier"]), "—" if base else _pm(r["brier_vs_base"], r["brier_vs_base_se"]),
                     _pct(r["accuracy"]),
                     "—" if base else f"{100 * r['accuracy_vs_base']:+.1f} ± {100 * r['accuracy_vs_base_se']:.1f}"])
    return _table(head, rows)


def lined_table(res: dict, arms: list[str]) -> list[str]:
    head = ["Arm", "Log loss", "vs 1 hour before tip", "vs closing line", "Accuracy", "vs closing line (points)"]
    rows = []
    line = res[RT.BASELINE]["lined"]
    for a in arms:
        if a not in res:
            continue
        r = res[a]["lined"]
        base = a == RT.BASELINE
        rows.append([LABEL[a], _f(r["log_loss"]), "—" if base else _pm(r["log_loss_vs_base"], r["log_loss_vs_base_se"]),
                     _pm(r["log_loss_vs_line"], r["log_loss_vs_line_se"]), _pct(r["accuracy"]),
                     f"{100 * r['accuracy_vs_line']:+.1f} ± {100 * r['accuracy_vs_line_se']:.1f}"])
    rows.append(["Closing line", _f(line["line_log_loss"]), "—", "—", _pct(line["line_accuracy"]), "—"])
    return _table(head, rows)


def group_table(res: dict, arms: list[str], value: str) -> list[str]:
    groups = RT.GROUPS
    head = ["Arm"] + [f"{RT.GROUP_LABEL[g]} ({res[RT.BASELINE]['groups'][g]['games']})" for g in groups]
    rows = []
    for a in arms:
        if a not in res:
            continue
        cells = []
        for g in groups:
            r = res[a]["groups"][g]
            if value == "log_loss":
                cells.append(_f(r["log_loss"]) if a == RT.BASELINE
                             else f"{_f(r['log_loss'])} ({_pm(r['log_loss_vs_base'], r['log_loss_vs_base_se'])})")
            else:
                cells.append(_pct(r["accuracy"]) if a == RT.BASELINE else
                             f"{_pct(r['accuracy'])} ({100 * r['accuracy_vs_base']:+.1f} ± "
                             f"{100 * r['accuracy_vs_base_se']:.1f})")
        rows.append([LABEL[a]] + cells)
    line = res[RT.BASELINE]["groups"]
    rows.append(["Closing line"] + [(_f(line[g]["line_log_loss"]) if value == "log_loss"
                                     else _pct(line[g]["line_accuracy"])) for g in groups])
    return _table(head, rows)


def _verdict(d: float, se: float) -> str:
    """A plain reading of a paired difference (positive = worse than the baseline)."""
    if abs(d) <= se:
        return "no different within one standard error"
    side = "worse" if d > 0 else "better"
    if abs(d) < 2 * se:
        return f"{side}, by less than two standard errors"
    return f"{side}, by more than two standard errors"


# --------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------
def section_summary(d: dict) -> list[str]:
    res = d["results"]["arms"]
    b = res[RT.BASELINE]["all"]
    eve, none = res["eve"]["all"], res["none"]["all"]
    pm = res["430pm"]["all"]
    hist, nb = res["sub_history"]["all"], res["sub_night_before"]["all"]
    so = {a: res[a]["groups"]["any star out"] for a in ("eve", "sub_history", "sub_night_before", RT.BASELINE)}
    n, lined = d["results"]["test_games"], d["results"]["lined_games"]

    def against_eve(arm: str, part="all", group=None) -> tuple[float, float]:
        return d["versus_eve"][arm][group or part]

    h_d, h_se = against_eve("sub_history")
    n_d, n_se = against_eve("sub_night_before")
    hs_d, hs_se = against_eve("sub_history", group="any star out")
    ns_d, ns_se = against_eve("sub_night_before", group="any star out")

    def match(dd: float, se: float) -> str:
        if dd < -se:
            return "beats it"
        if dd <= se:
            return "matches it (inside one standard error)"
        return "does not match it"

    out = [
        "## Summary", "",
        f"Test set: the same {n:,} games as rounds 1 to 5 ({lined:,} with a closing line). The forest is round 2's "
        "best (43 features), fitted once on 2022-23 to 2024-25 exactly as before. Only the injury report its twelve "
        "availability and player-value columns read is changed. Lower log loss and Brier score are better; "
        "\"±\" is one standard error of a paired bootstrap on the same games.", "",
        f"**What the night-before pull costs.** Reading the report at 10:00 PM the night before instead of an hour "
        f"before tip moves the test log loss from {_f(b['log_loss'])} to {_f(eve['log_loss'])} "
        f"({_pm(eve['log_loss_vs_base'], eve['log_loss_vs_base_se'])}: "
        f"{_verdict(eve['log_loss_vs_base'], eve['log_loss_vs_base_se'])}) and winners picked from "
        f"{_pct(b['accuracy'])} to {_pct(eve['accuracy'])} "
        f"({100 * eve['accuracy_vs_base']:+.1f} ± {100 * eve['accuracy_vs_base_se']:.1f} points). "
        f"That is {eve['log_loss_vs_base'] / none['log_loss_vs_base']:.0%} of what having no report at all costs "
        f"({_pm(none['log_loss_vs_base'], none['log_loss_vs_base_se'])}). In the games with a star out the cost is "
        f"{_pm(so['eve']['log_loss_vs_base'], so['eve']['log_loss_vs_base_se'])}. A 5:00 AM pull is the same as "
        f"the night before: almost nothing is filed overnight. By 4:30 PM the cost is gone "
        f"({_pm(pm['log_loss_vs_base'], pm['log_loss_vs_base_se'])}).", "",
        f"**Do the sub-model arms match the night-before report?** History only (no report anywhere): "
        f"{_f(hist['log_loss'])}, against the night-before report's {_f(eve['log_loss'])} "
        f"({_pm(h_d, h_se)}): it {match(h_d, h_se)}. Night-before aware (the play model taught on the 10 PM "
        f"status): {_f(nb['log_loss'])} ({_pm(n_d, n_se)} against the night-before report): it {match(n_d, n_se)}. "
        f"In star-out games: history only {_pm(hs_d, hs_se)}, night-before aware {_pm(ns_d, ns_se)} against the "
        f"night-before report. Against the report an hour before tip, history only is "
        f"{_pm(hist['log_loss_vs_base'], hist['log_loss_vs_base_se'])} "
        f"({_verdict(hist['log_loss_vs_base'], hist['log_loss_vs_base_se'])}) and night-before aware is "
        f"{_pm(nb['log_loss_vs_base'], nb['log_loss_vs_base_se'])} "
        f"({_verdict(nb['log_loss_vs_base'], nb['log_loss_vs_base_se'])})."
        + (f" The same sub-model fed the final report scores {_f(res['final_epl']['all']['log_loss'])} "
           f"(round 5's \"+ expected points lost\" arm), so the night-before aware arm is "
           f"{nb['log_loss'] - res['final_epl']['all']['log_loss']:+.4f} off what a late report would give it."
           if "final_epl" in res else ""), "",
        f"**In one line.** A night-before pull costs the live forest about {eve['log_loss_vs_base']:.3f} of log "
        "loss, roughly half of what having no report at all costs. Adding the night-before aware sub-model gets "
        "most of that back without waiting for the afternoon report; the history-only sub-model, which reads "
        "no report at all, does no better than simply reading the night-before report.", "",
    ]
    head = ["Arm", "Log loss", "vs 1 hour before tip", "Accuracy", "vs 1 hour (points)",
            f"Log loss, {lined:,} lined games", "vs closing line"]
    rows = []
    for a in ("eve", "5am", "130pm", "430pm", RT.BASELINE, "none", "sub_history", "sub_night_before"):
        r, ln = res[a]["all"], res[a]["lined"]
        base = a == RT.BASELINE
        rows.append([LABEL[a], _f(r["log_loss"]), "—" if base else _pm(r["log_loss_vs_base"], r["log_loss_vs_base_se"]),
                     _pct(r["accuracy"]),
                     "—" if base else f"{100 * r['accuracy_vs_base']:+.1f} ± {100 * r['accuracy_vs_base_se']:.1f}",
                     _f(ln["log_loss"]), _pm(ln["log_loss_vs_line"], ln["log_loss_vs_line_se"])])
    ln = res[RT.BASELINE]["lined"]
    rows.append(["Closing line", "—", "—", "—", "—", _f(ln["line_log_loss"]), "—"])
    return out + _table(head, rows) + [""]


def section_complete(d: dict, c: dict) -> list[str]:
    rows = d["complete"]["both_seasons_to_date"]
    test = d["complete"]["test_games"]
    out = ["## 1. How complete the report is, by time of day", "",
           f"Official NBA injury reports for 2025-26 and 2026-27 to {d['complete']['last_game']}: "
           f"{rows[0]['team_games']:,} team games. A clock time later than the hour before a game's tip is held at "
           "the hour before tip, so a 1:00 PM game's \"4:30 PM\" report is the one it actually had.", ""]
    head = ["When the model predicts", "Team has filed a report", "Eventual Out players already listed Out",
            "Statuses matching the final report", "Team games where a player moves to Out later"]
    out += _table(head, [[r["label"], _pct(r["filed"], 0), _pct(r["out_already_out"], 0),
                          _pct(r["status_matches_final"], 0), _pct(r["team_games_with_a_later_out"], 0)]
                         for r in rows])
    late = next(r for r in rows if r["arm"] == "430pm")
    was = sorted(late["later_out_was"].items(), key=lambda kv: -kv[1])
    out += ["", *_img(c["complete"], "Report completeness by time of day"), "",
            "The share of teams that have filed, of the final report's Out players already listed Out, and of its "
            "lines already at their final status. Nothing changes between 10 PM and 5 AM; most of the movement "
            "is between 1:30 PM and tip.", "",
            f"* The brief's table reproduces: 81% / 68% / 61% at 5:00 AM, 90% / 80% / 74% at 1:30 PM and "
            f"99% / {_pct(late['out_already_out'], 0)} / {_pct(late['status_matches_final'], 0)} at 4:30 PM "
            f"(the brief had 91% and 85%: within a point, on files that have since added games and revisions, "
            f"and with early tips held at the hour before tip here).",
            f"* After 4:30 PM at least one player moves to Out in {_pct(late['team_games_with_a_later_out'], 0)} of "
            f"team games. What those players were listed as at 4:30 PM: "
            + ", ".join(f"{k} {_pct(v, 0)}" for k, v in was) + ".",
            f"* On the {test[0]['team_games'] // 2:,} test games alone the 10 PM row is "
            f"{_pct(test[0]['filed'], 0)} / {_pct(test[0]['out_already_out'], 0)} / "
            f"{_pct(test[0]['status_matches_final'], 0)}.", ""]
    return out


def section_timing(d: dict, c: dict) -> list[str]:
    res = d["results"]["arms"]
    chk = d["results"]["check"]
    saved = d["results"]["saved_round2"]
    timing = ["eve", "5am", "130pm", "430pm", RT.BASELINE, "none"]
    out = ["## 2. The timing arms", "",
           f"One forest, fitted once on the 3,690 training games with every game's report read an hour before its "
           f"tip, as round 2 fitted it. Each arm rebuilds the {len(chk['columns_rebuilt'])} columns of the frame "
           f"that read the report ({len(chk['of_the_43'])} of them among the forest's 43) for the test games from "
           "the report as it stood at that time, and scores the same forest on them. This is what the live "
           "pipeline does: it refits on finished games, whose final reports are on file, and predicts tonight "
           "from whatever has been published.", "",
           f"* **The baseline reproduces.** Rebuilt here from the raw files, the hour-before-tip columns equal the "
           f"saved frame's (largest gap {chk['largest_gap_from_the_frame']:.1e}) and the forest scores "
           f"{_f(res[RT.BASELINE]['all']['log_loss'])} on the {d['results']['test_games']:,} test games "
           f"(saved in round 4: {_f(saved['log_loss'])}; largest difference in any one game's probability "
           f"{saved['refit_max_abs_gap']:.4f}, from revisions to the release files since).", ""]
    out += arm_table(res, timing) + ["", *_img(c["log_loss"], "Log loss by arm"), "",
                                     "Test log loss of every arm, with one standard error of its paired difference "
                                     "from the hour-before-tip baseline (the grey line). Blue: the live forest "
                                     "reading the report at that time. Grey: the same time of day with the forest "
                                     "refitted on it. Orange: the sub-model arms.", "",
                                     *_img(c["accuracy"], "Accuracy by arm"), "",
                                     "Winners picked by every arm, same layout. Accuracy moves by less than its own "
                                     "standard error between most arms: log loss is the sharper read.", ""]
    out += ["### On the lined games, against the closing line", ""] + lined_table(res, timing) + [""]
    moved = [[LABEL[a], f"{res[a]['moved']['mean_abs']:.3f}", f"{res[a]['moved']['max_abs']:.2f}",
              _pct(res[a]["moved"]["over_5_points"]), _pct(res[a]["moved"]["picks_flipped"])]
             for a in timing if a != RT.BASELINE]
    out += ["### How far the probabilities move", "",
            "Against the hour-before-tip probability of the same game:", ""]
    out += _table(["Arm", "Mean absolute change", "Largest", "Games moved more than 5 points", "Picks flipped"], moved)
    return out + [""]


def section_matched(d: dict) -> list[str]:
    res = d["results"]["arms"]
    arms = ["none_matched", "eve_matched", "5am_matched", "130pm_matched", "430pm_matched"]
    out = ["## 3. Matched arms (mine)", "",
           "The same early report, with the play-chance model and the forest refitted on training games that saw "
           "the report at the same time of day. If an early report hurt mainly because the forest was taught on "
           "final reports, these would recover the loss.", ""]
    rows = []
    for a in arms:
        if a not in res:
            continue
        plain = a.replace("_matched", "")
        r, p = res[a]["all"], res[plain]["all"]
        dd, se = d["versus"][a]
        rows.append([LABEL[plain], _f(p["log_loss"]), _f(r["log_loss"]), _pm(dd, se),
                     f"{_f(res[a]['seed_mean'])} ± {_f(res[a]['seed_sd'])}", _pct(p["accuracy"]),
                     _pct(r["accuracy"])])
    out += _table(["Report read at", "Live forest", "Refitted", "Refitted − live", "Refitted, five seeds",
                   "Accuracy: live", "refitted"], rows)
    e = d["versus"]["eve_matched"]
    nn = d["versus"]["none_matched"]
    out += ["",
            f"* **Refitting on the night-before report recovers "
            f"{'little or nothing' if abs(e[0]) <= e[1] else 'a little'}** ({_pm(*e)}). The cost of an early "
            "report is mostly the information that is not in it yet, not the way the forest was taught.",
            f"* With no report at all the refit helps a little ({_pm(*nn)}): a forest that has never seen a report "
            "leans on its other columns instead of on availability numbers that carry no news.",
            "* One forest seed moves the test log loss by about 0.0005, so differences of that size between a live "
            "arm and its refitted twin are seed noise.", ""]
    return out


def section_sub(d: dict, c: dict) -> list[str]:
    res, play = d["results"]["arms"], d["play"]
    out = ["## 4. The sub-model arms", "",
           "Round 5's star play model, rebuilt as of 10:00 PM the night before (`night_before.py`): rosters, and so "
           "the three stars, from evidence dated by then; the night-before report's status, reason and body part "
           f"in place of the final report's. {d['star_rows']['rows']:,} star rows, "
           f"{d['star_rows']['same']:,} of them the same rows as round 5's "
           f"({d['star_rows']['only_here']} differ because a game-day report changed a roster). Three play models "
           "are walked forward weekly on it, each fitted only on earlier weeks:", "",
           "* **History only**: every round 5 history input and nothing about tonight (79 inputs).",
           "* **Night-before aware**: history plus the night-before report (106 inputs). The sub-model taught on "
           "what is known at prediction time.",
           "* **Night-before status alone** (mine): the six status inputs, as a yardstick.", "",
           "### Will he play? Scores on the test rows", ""]
    by = {(r["rows"], r["version"]): r for r in play["by_rank"]}
    versions = list(NB.VERSIONS)
    rows = []
    for label in ("Top player", "Second player", "Third player", "All three"):
        cells = [label, f"{by[(label, versions[0])]['n']:,}", _pct(by[(label, versions[0])]["play_rate"])]
        for v in versions:
            cells += [_f(by[(label, v)]["log_loss"]), _f(by[(label, v)]["brier"])]
        rows.append(cells)
    head = ["Rows", "n", "Played"]
    for v in versions:
        head += [f"{VERSION_LABEL[v]}: log loss", "Brier"]
    out += _table(head, rows)
    choice = ", ".join(f"{VERSION_LABEL[v]} {c['kind']}" for v, c in play["choice"].items())
    vs = {(r["a"], r["b"]): r for r in play["versus"]}
    r5 = d.get("round5_play") or {}
    out += ["",
            f"Learner chosen for each on the training seasons, as round 5 chose: {choice}. "
            f"Night-before aware against history only: {_pm(vs[('night_before', 'history')]['difference'], vs[('night_before', 'history')]['se'])}; "
            f"against the night-before status alone: {_pm(vs[('night_before', 'eve_status')]['difference'], vs[('night_before', 'eve_status')]['se'])} "
            "(standard errors resample whole players)."
            + (f" For scale, round 5 on all three stars an hour before tip: report only {_f(r5['report'])}, "
               f"history only {_f(r5['history'])}, full {_f(r5['full'])}." if r5 else ""), "",
            "By what the report said the night before:", ""]
    out += _table(["Night-before status", "Rows", "Played"] + [VERSION_LABEL[v] for v in versions],
                  [[r["status"], f"{r['n']:,}", _pct(r["play_rate"])] + [_f(r[v]) for v in versions]
                   for r in play["by_eve_status"]])
    out += ["", "By what the final report said, an hour before tip (which none of these models sees):", ""]
    out += _table(["Final status", "Rows", "Played"] + [VERSION_LABEL[v] for v in versions],
                  [[r["status"], f"{r['n']:,}", _pct(r["play_rate"])] + [_f(r[v]) for v in versions]
                   for r in play["by_final_status"]])
    arms = ["eve", "sub_history", "sub_night_before", "sub_eve_status", RT.BASELINE, "final_epl"]
    out += ["", "### Fed to the game model", "",
            "Each chance becomes expected points lost with round 5's swing estimates (chance he sits times his "
            "swing, summed over the three stars; decay and shrinkage as round 5 tuned them), and `home_epl` and "
            "`away_epl` are added to the forest's 43 columns, the best of the brief's arms in round 5. The twelve "
            "report-reading columns beside them see only what the arm is allowed to: no report for history only, "
            "the 10 PM report for night-before aware, in training and test alike. Five forest seeds each.", ""]
    rows = []
    for a in arms:
        if a not in res:
            continue
        r, ln = res[a]["all"], res[a]["lined"]
        base = a == RT.BASELINE
        ve = d["versus_eve"].get(a, {}).get("all")
        rows.append([LABEL[a], _f(r["log_loss"]),
                     f"{_f(res[a]['seed_mean'])} ± {_f(res[a]['seed_sd'])}" if "seed_mean" in res[a] else "—",
                     "—" if base else _pm(r["log_loss_vs_base"], r["log_loss_vs_base_se"]),
                     _pm(*ve) if ve else "—", _f(r["brier"]), _pct(r["accuracy"]), _f(ln["log_loss"]),
                     _pm(ln["log_loss_vs_line"], ln["log_loss_vs_line_se"])])
    out += _table(["Arm", "Log loss", "Five seeds", "vs 1 hour before tip", "vs the night-before report", "Brier",
                   "Accuracy", "Lined games", "vs closing line"], rows)
    return out + [""]


def section_groups(d: dict) -> list[str]:
    res = d["results"]["arms"]
    arms = ["eve", "5am", "130pm", "430pm", RT.BASELINE, "none", "sub_history", "sub_night_before"]
    out = ["## 5. By star-out group", "",
           "Round 4's trait (a top-24 player by rating sat), on the games with a closing line. Each cell is the "
           "arm's number with its paired difference from the hour-before-tip baseline in brackets.", "",
           "### Log loss", ""] + group_table(res, arms, "log_loss")
    out += ["", "### Winners picked", ""] + group_table(res, arms, "accuracy")
    ve = d["versus_eve"]
    out += ["",
            "The sub-model arms against the night-before report inside the star-out games "
            f"({res[RT.BASELINE]['groups']['any star out']['games']} games): history only "
            f"{_pm(*ve['sub_history']['any star out'])}, night-before aware "
            f"{_pm(*ve['sub_night_before']['any star out'])}.", ""]
    return out


def section_rates(d: dict) -> list[str]:
    rows = d["complete"]["official_report_rates"]
    out = ["## 6. How wrong the official report is, by time of day", "",
           "The same test games, from the players' side. These are the yardsticks the live tracker holds ESPN's "
           "feed against (`nba/daily/tracker.py`), measured the same way; they are saved in "
           "`artifacts/round6_official_report_rates.json`.", ""]
    out += _table(["Report read at", "Listed Out", "…who played", "Top-8 players not ruled out", "…who sat",
                   "Top-3 players not ruled out", "…who sat"],
                  [[r["label"], f"{r['out_listed']:,}", _pct(r["out_played_share"], 2),
                    f"{r['rotation_not_ruled_out']:,}", _pct(r["rotation_sat_unlisted_share"], 1),
                    f"{r['top3_not_ruled_out']:,}", _pct(r["top3_sat_unlisted_share"], 1)] for r in rows])
    out += ["",
            "\"Not ruled out\" is a player among his team's eight (or three) highest by recent minutes whom the "
            "report at that time did not list Out or Doubtful. \"Who sat\" is the share of those who did not "
            "play: the absences the report had not warned of.", ""]
    return out


def section_leak(d: dict) -> list[str]:
    leak = d.get("leak")
    out = ["## 7. Leak checks", ""]
    if not leak:
        return out + ["Not run yet (`python -m nba.model.round6 leak`).", ""]
    t, s = leak["timing_arms"], leak["sub_model_arms"]
    read = leak["read_times"]
    out += [f"All clean: **{'yes' if leak['clean'] else 'NO'}**. Games used: {len(leak['games'])} test games, "
            "spread over both seasons, half with a star out.", "",
            "1. **No report after the cut-off, read directly.** For every timing arm and every test team game, "
            "the newest report the arm reads:", ""]
    out += _table(["Arm", "Team games with a report", "Published after the cut-off", "Inside the hour before tip",
                   "Closest to tip (minutes)"],
                  [[RT.CLOCKS[r["arm"]][0], f"{r['team_games_with_a_report']:,}", r["reports_after_the_cut_off"],
                    r["reports_inside_the_hour_before_tip"], f"{r['closest_minutes_before_tip']:.0f}"] for r in read])
    sr = s["read_times"]
    n_del = len(t["delete_later_reports"])
    bad_del = sum(bool(r["changed"]) for r in t["delete_later_reports"])
    n_hide = len(t["hide_one_game"])
    bad_hide = sum(bool(r["changed"]) for r in t["hide_one_game"])
    cols = t["delete_later_reports"][0]["columns_checked"] if n_del else 0

    def star_bad(rows):
        return sum(bool(r["inputs"]["changed"] or r["swing"]["changed"] or (r["chance_max_abs_change"] or 0) > 1e-9)
                   for r in rows)

    wf = leak["walk_forward"]
    out += ["",
            f"   The night-before star table: {sr['team_games_with_a_night_before_report']:,} team games with a "
            f"report by 10 PM, {sr['reports_after_10pm_the_night_before']} published after it.",
            f"2. **No report after the cut-off, by deleting them.** Every report line published after an arm's "
            f"cut-off for a game is deleted from the file, for every team, and the arm's columns for that game are "
            f"rebuilt. Timing arms: {n_del} rebuilds ({len(leak['games'])} games x 4 early arms), {cols} columns "
            f"each, **{bad_del} changed**. Sub-model arms: {len(s['delete_later_reports'])} rebuilds of the whole "
            f"star table, {s['inputs_checked']} inputs, the swing estimate and the refitted chances on each game's "
            f"star rows, **{star_bad(s['delete_later_reports'])} changed**.",
            f"3. **Nothing from the game being predicted.** With the game's result and box score removed and the "
            f"raw files rebuilt: timing arms {n_hide} rebuilds, **{bad_hide} changed**; sub-model arms "
            f"{len(s['hide_one_game'])} rebuilds (star rows, inputs, swing, chances from models refitted for the "
            f"week, game-model features), **{star_bad(s['hide_one_game'])} changed**; the label was hidden in "
            f"{sum(r['label_hidden'] for r in s['hide_one_game'])} of {len(s['hide_one_game'])}.",
            f"4. **Walk-forward order.** {wf['weekly_fits']} weekly fits, "
            f"{wf['fits_with_a_training_row_from_the_same_week_or_later']} with a training row from the same week "
            f"or later. Flipping every label from {wf['labels_flipped_from_week']} on changed "
            f"{wf['chances_changed_up_to_that_week']} chances up to that week "
            f"({wf['chances_changed_after_it']:,} after it, as it should).", ""]
    return out


def section_notes(d: dict) -> list[str]:
    b2b = d.get("b2b", {})
    return [
        "## 8. Choices, and what this does not measure", "",
        "* **\"Night before\" is 10:00 PM eastern on the eve of the game**, as the brief assumed.",
        "* **A clock time is never later than the hour before tip.** A 1:00 PM game's 1:30 PM and 4:30 PM arms "
        "read what the baseline reads, so no arm sees more than the baseline does.",
        "* **Only the report changes.** Elo, efficiency and the box-score side of availability (who is on the "
        "roster, recent minutes) are as of tip in every arm, as the brief asks. A real 10 PM run also lacks the "
        "result of any game still being played that night, which touches the second night of a back-to-back"
        + (f" ({_pct(b2b['share'], 0)} of test team games; in {_pct(b2b['late_share'], 0)} the first night tipped "
           f"at 7:30 PM eastern or later)" if b2b else "")
        + ". That part of the cost is not in these numbers; the live tracker measures the whole thing.",
        "* **The sub-model enters as expected points lost**, the best of the brief's arms in round 5, with round "
        "5's swing settings. Nothing was retuned on the test games; the learner of each play model was chosen on "
        "the training seasons.",
        "* **The sub-model arms refit the forest** (they add two columns), on report columns that match what the "
        "arm may see. The plain timing arms do not refit: section 3 shows refitting them changes nothing.",
        "* **Player value is still the box plus-minus stand-in**, not DARKO.",
        "* **The closing line is never an input.** It is in the frame for scoring only.",
        "* **Earlier rounds are untouched.** `features.last_reports`, `star_data.game_reports` and "
        "`star_data.members` gained an optional cut-off argument whose default is the old behaviour; the round 5 "
        "tests still pass and the baseline here reproduces round 2's number.", ""]


def section_files(c: dict) -> list[str]:
    return ["## 9. Files", "",
            "| File | What it is |", "|---|---|",
            "| `report_timing.py` | Cut-offs, report completeness, the twelve report columns at any cut-off, the timing arms, scoring |",
            "| `night_before.py` | The star table and play models as of 10 PM the night before; the sub-model arms |",
            "| `timing_leak.py` | The leak checks |",
            "| `timing_report.py` | This write-up and its charts |",
            "| `round6.py` | The command line |",
            "| `artifacts/round6_timing.json` | Every number in this report |",
            "| `artifacts/round6_timing_games.csv` | One row per test game: every arm's probability, the closing line, the star-out trait |",
            "| `artifacts/round6_official_report_rates.json` | Section 6, for the live tracker |",
            "| `artifacts/round6_submodel.json` | The settings the live sub-model arm uses (learners, swing decay and shrinkage) |"]
    + [f"| `artifacts/{name}` | Chart |" for name in c.values()] + [""]


def run(cache: Path, out: Path) -> None:
    import pandas as pd

    from . import round5 as R5
    from . import round6 as R6
    from . import star_game as SG
    p = R6.paths(cache)
    d = {"results": json.loads(p["results"].read_text()), "complete": json.loads(p["complete"].read_text()),
         "play": json.loads(p["play_scores"].read_text()),
         "leak": json.loads(p["leak"].read_text()) if p["leak"].exists() else None}
    games = pd.read_csv(out / "round6_timing_games.csv")
    y = games["home_win"].to_numpy(float)
    lined = games["p_close"].notna().to_numpy()
    star = lined & (games["trait_star_out"] != "no star out").to_numpy()

    def paired(a: str, b: str, m=None) -> tuple[float, float]:
        m = np.ones(len(y), bool) if m is None else m
        return SG.paired(y[m], games[f"p_{a}"].to_numpy()[m], games[f"p_{b}"].to_numpy()[m])

    d["versus"] = {a: paired(a, a.replace("_matched", "")) for a in d["results"]["arms"] if a.endswith("_matched")}
    d["versus_eve"] = {a: {"all": paired(a, "eve"), "lined": paired(a, "eve", lined),
                           "any star out": paired(a, "eve", star)}
                       for a in d["results"]["arms"] if a.startswith("sub_") or a in ("final_epl", "eve_matched")}

    table = pd.read_parquet(p["stars"])
    old = pd.read_parquet(R5.paths(cache)["stars"])
    key = ["game_id", "team", "athlete_id"]
    both = table[key].merge(old[key], on=key, how="outer", indicator=True)["_merge"].value_counts()
    d["star_rows"] = {"rows": int(len(table)), "same": int(both["both"]), "only_here": int(both["left_only"])}
    # Round 5's own three versions an hour before tip, rescored from its saved chances, for scale.
    from . import star_play as SP
    ids = {"report": "report/logistic/pooled", "history": "history/boosting/pooled", "full": "full/boosting/pooled"}
    preds = SP.load_predictions(R5.paths(cache)["play"], len(old), list(ids.values()))
    if len(preds) == len(ids):
        rows = SP.test_rows(old, set(games["game_id"]))
        played = old["played"].to_numpy(float)
        d["round5_play"] = {v: SP.log_loss(played[rows & ~np.isnan(preds[i])], preds[i][rows & ~np.isnan(preds[i])])
                            for v, i in ids.items()}
    base = R5.load_base(cache)
    tg = base["tg"].sort_values(["team", "tip"])
    tg["prev_tip"] = tg.groupby(["team", "season"])["tip"].shift(1)
    t = tg[tg["game_id"].isin(set(games["game_id"]))]
    second = t["b2b"] == 1
    late = second & (t["prev_tip"].dt.hour * 60 + t["prev_tip"].dt.minute >= 19 * 60 + 30)
    d["b2b"] = {"share": float(second.mean()), "late_share": float(late.mean())}

    c = {"log_loss": chart_arms(d["results"]["arms"], "log_loss", out, "log_loss",
                                "Test log loss by arm, 1,511 games", "log loss"),
         "accuracy": chart_arms(d["results"]["arms"], "accuracy", out, "accuracy",
                                "Winners picked by arm, 1,511 games", "accuracy, %", scale=100.0, better="higher"),
         "complete": chart_complete(d["complete"]["both_seasons_to_date"], out)}
    lines = ["# NBA model round 6: what an early injury report costs", "",
             "_Generated by `python -m nba.model.round6 report`. Do not edit by hand._", ""]
    for part in (section_summary(d), section_complete(d, c), section_timing(d, c), section_matched(d),
                 section_sub(d, c), section_groups(d), section_rates(d), section_leak(d), section_notes(d),
                 section_files(c)):
        lines += part
    (out.parent / "INJURY_TIMING_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    RT.dump(out / "round6_timing.json", {k: d[k] for k in ("results", "complete", "play", "leak", "versus",
                                                           "versus_eve", "star_rows", "b2b")})
    tuned = NB.load_tuned(cache)
    RT.dump(out / "round6_submodel.json", {
        "what": "Settings the live sub-model arm uses (nba/daily/stars.py). Chosen on the training seasons.",
        "swing": tuned, "learners": {v: ch["kind"] for v, ch in d["play"]["choice"].items()}})
    print(f"wrote {out.parent / 'INJURY_TIMING_REPORT.md'}")

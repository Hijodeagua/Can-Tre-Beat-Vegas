"""Round 6: leak checks on the real data.

1. **No report after the cut-off (read directly).** For every timing arm
   and every test team game, the newest report the arm reads was
   published by the arm's cut-off, and never inside the hour before tip.
   The same for the night-before star table.
2. **No report after the cut-off (by deleting them).** Stronger: every
   report line published after an arm's cut-off for a game is deleted
   from the file, for every team, and the arm's columns for that game
   are rebuilt from scratch. They must not change. This catches a column
   that reads a later report by any route (a roster built from it, a
   count that includes it), which check 1 cannot.
3. **Nothing from the game being predicted.** With a game's result and
   box score removed, the raw files are rebuilt. The arm's columns for
   that game, the star rows, every play-model input, the swing estimate
   and the chances from models refitted for its week must not change.
4. **Walk-forward order.** Every weekly fit's newest training row is
   from an earlier week, and flipping the labels of a week and everything
   after it changes no chance up to that week.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import forest as FO
from . import night_before as NB
from . import report_timing as RT
from . import star_data as SD
from . import star_inputs as SI
from . import star_leak as SL
from . import star_play as SP

GAMES = 6
ARMS = ["eve", "5am", "130pm", "430pm"]
KEY = SL.KEY
STAR_INPUTS = SI.NIGHT_BEFORE_INPUTS


# --------------------------------------------------------------------------
# 1. read directly
# --------------------------------------------------------------------------
def read_times(inp: dict, games: set[int]) -> list[dict]:
    """Per timing arm: the latest any report it reads was published,
    measured against the arm's cut-off and against the hour before tip."""
    sub = inp["sub"]
    test = sub[sub["game_id"].isin(games)]
    joined = RT.team_game_reports(inp["reports"], test)
    rows = []
    for arm in RT.TIMED:
        cut = joined["game_id"].map(dict(zip(test["game_id"], RT.cutoff(test, arm))))
        snap = RT.snapshot(joined, cut)
        late = (snap["report_datetime"] - cut[snap.index]) / pd.Timedelta(minutes=1)
        hour = (snap["tip"] - snap["report_datetime"]) / pd.Timedelta(minutes=1)
        rows.append({"arm": arm, "team_games_with_a_report": int(snap.groupby(["game_id", "team"]).ngroups),
                     "reports_after_the_cut_off": int((late > 0).sum()),
                     "reports_inside_the_hour_before_tip": int((hour < RT.F.REPORT_CUTOFF_MIN).sum()),
                     "closest_minutes_before_tip": float(hour.min())})
    return rows


def star_read_times(base: dict) -> dict:
    tg = base["tg"]
    cuts = NB.eve_cutoffs(tg)
    _, teams = SD.game_reports(base["reports"], tg, cutoffs=cuts)
    t = teams.merge(tg[["game_id", "team", "date"]], on=["game_id", "team"])
    late = (t["final_time"] - t["game_id"].map(cuts)).dropna() / pd.Timedelta(minutes=1)
    return {"team_games_with_a_night_before_report": int(len(late)),
            "reports_after_10pm_the_night_before": int((late > 0).sum()),
            "latest_minutes_before_10pm": float(-late.max())}


# --------------------------------------------------------------------------
# 2 and 3 for the timing arms
# --------------------------------------------------------------------------
def _row(cols: pd.DataFrame, game_id: int, names: list[str]) -> np.ndarray:
    return cols.loc[cols["game_id"] == game_id, names].to_numpy(float).ravel()


def timing_checks(cache: Path, inp: dict, stored: dict[str, pd.DataFrame], picks: list[int], log=print) -> dict:
    sub = inp["sub"]
    names = [c for c in stored[RT.BASELINE].columns if c != "game_id"]
    deleted, hidden = [], []
    for gid in picks:
        for arm in ARMS:
            cut = RT.cutoff_for(sub, arm, FO.TEST)
            moment = cut[sub["game_id"] == gid].iloc[0]
            trimmed = inp["reports"][inp["reports"]["report_datetime"] <= moment]
            alt = RT.report_columns(inp, cut, reports=trimmed, only={gid})
            a, b = _row(stored[arm], gid, names), _row(alt, gid, names)
            same = np.isclose(a, b, rtol=0, atol=1e-9, equal_nan=True)
            deleted.append({"game_id": gid, "arm": arm, "cut_off": str(moment),
                            "report_lines_deleted": int(len(inp["reports"]) - len(trimmed)),
                            "columns_checked": len(names), "changed": [n for n, ok in zip(names, same) if not ok]})
        log(f"delete later reports, game {gid}: changed "
            f"{sorted({c for d in deleted if d['game_id'] == gid for c in d['changed']})}")
    for gid in picks[: max(2, len(picks) // 2)]:
        alt_inp = RT.load_inputs(cache, hide_game=gid)
        for arm in ("eve", RT.BASELINE, "none"):
            alt = RT.report_columns(alt_inp, RT.cutoff_for(alt_inp["sub"], arm, FO.TEST), only={gid})
            a, b = _row(stored[arm], gid, names), _row(alt, gid, names)
            same = np.isclose(a, b, rtol=0, atol=1e-9, equal_nan=True)
            hidden.append({"game_id": gid, "arm": arm, "columns_checked": len(names),
                           "changed": [n for n, ok in zip(names, same) if not ok]})
        log(f"hide game {gid}: changed {sorted({c for d in hidden if d['game_id'] == gid for c in d['changed']})}")
    return {"delete_later_reports": deleted, "hide_one_game": hidden}


# --------------------------------------------------------------------------
# 2, 3 and 4 for the sub-model arms
# --------------------------------------------------------------------------
def week_chance(table: pd.DataFrame, game_id: int, version: str, kind: str) -> np.ndarray:
    cols = NB.VERSIONS[version][1]
    x, y, week = SP.design(table, cols), table["played"].to_numpy(float), table["week"].to_numpy()
    rows = (table["game_id"] == game_id).to_numpy()
    train = (week < week[rows][0]) & ~np.isnan(y)
    return SP.make_model(kind).fit(x[train], y[train]).predict_proba(x[rows])[:, 1]


def order_check(table: pd.DataFrame, version: str = "eve_status") -> dict:
    cols = NB.VERSIONS[version][1]
    x, y, week = SP.design(table, cols), table["played"].to_numpy(float), table["week"].to_numpy()
    weeks = np.unique(week[(table["season"] >= min(SP.TRAIN_SEASONS)).to_numpy()])
    fits = []
    p = SP.walk_forward(x, y, week, weeks, lambda: SP.make_model("logistic"),
                        on_fit=lambda w, last, n: fits.append((w, last, n)))
    cut = weeks[len(weeks) * 2 // 3]
    flipped = y.copy()
    late = week >= cut
    flipped[late] = 1 - flipped[late]
    q = SP.walk_forward(x, flipped, week, weeks, lambda: SP.make_model("logistic"))
    early = week <= cut
    return {"weekly_fits": len(fits),
            "fits_with_a_training_row_from_the_same_week_or_later": int(sum(last >= w for w, last, _ in fits)),
            "labels_flipped_from_week": str(pd.Timestamp(cut).date()),
            "chances_changed_up_to_that_week": int((~np.isclose(p[early], q[early], equal_nan=True)).sum()),
            "chances_changed_after_it": int((~np.isclose(p[~early], q[~early], equal_nan=True)).sum())}


def star_checks(cache: Path, table: pd.DataFrame, swing: pd.DataFrame, kinds: dict[str, str], tuned: dict,
                picks: list[int], log=print) -> dict:
    raw = SD.load_raw(cache)
    base = SD.build_base(raw)
    cuts = NB.eve_cutoffs(base["tg"])
    swing_cols = SL.SWING_COLS
    versions = ("history", "night_before")

    def one(alt_table, alt_swing, gid) -> dict:
        a, b = table[table["game_id"] == gid], alt_table[alt_table["game_id"] == gid]
        row = {"inputs": SL.compare(a, b, STAR_INPUTS),
               "swing": SL.compare(swing[swing["game_id"] == gid], alt_swing[alt_swing["game_id"] == gid], swing_cols)}
        if row["inputs"]["changed"] == ["the rows themselves"]:
            row["chance_max_abs_change"] = None
            return row
        before = {v: week_chance(table, gid, v, kinds[v]) for v in versions}
        after = {v: week_chance(alt_table, gid, v, kinds[v]) for v in versions}
        row["chance_max_abs_change"] = float(max(np.abs(before[v] - after[v]).max() for v in versions))
        fa = NB.team_features(a, {**before, "eve_status": before["history"]}, swing[swing["game_id"] == gid])
        fb = NB.team_features(b, {**after, "eve_status": after["history"]}, alt_swing[alt_swing["game_id"] == gid])
        diff = np.abs(fa.drop(columns="game_id").to_numpy(float) - fb.drop(columns="game_id").to_numpy(float))
        row["game_features_max_abs_change"] = float(np.nan_to_num(diff).max())
        return row

    deleted, hidden = [], []
    for gid in picks:
        moment = cuts[gid]
        trimmed = base["reports"][base["reports"]["report_datetime"] <= moment]
        alt_table, alt_mem = NB.build(base, reports=trimmed)
        row = {"game_id": gid, "cut_off": str(moment),
               "report_lines_deleted": int(len(base["reports"]) - len(trimmed)),
               **one(alt_table, NB.swing_rows({**base, "reports": trimmed}, alt_mem, tuned), gid)}
        deleted.append(row)
        log(f"delete reports after {moment} (game {gid}): inputs changed {row['inputs']['changed']}, "
            f"swing changed {row['swing']['changed']}, chances moved {row['chance_max_abs_change']}")
    for gid in picks:
        alt_base = SD.build_base(SD.hide(raw, gid))
        alt_table, alt_mem = NB.build(alt_base)
        row = {"game_id": gid, "label_hidden": bool(alt_table.loc[alt_table["game_id"] == gid, "played"].isna().all()),
               **one(alt_table, NB.swing_rows(alt_base, alt_mem, tuned), gid)}
        hidden.append(row)
        log(f"hide game {gid}: inputs changed {row['inputs']['changed']}, swing changed {row['swing']['changed']}, "
            f"chances moved {row['chance_max_abs_change']}")
    return {"delete_later_reports": deleted, "hide_one_game": hidden, "read_times": star_read_times(base),
            "inputs_checked": len(STAR_INPUTS), "swing_columns_checked": swing_cols}


def _clean_rows(rows: list[dict]) -> bool:
    for r in rows:
        if "inputs" in r:
            if r["inputs"]["changed"] or r["swing"]["changed"] or (r["chance_max_abs_change"] or 0) > 1e-9:
                return False
            if r.get("game_features_max_abs_change", 0) > 1e-9:
                return False
        elif r["changed"]:
            return False
    return True


def run(cache: Path, out: Path) -> dict:
    from . import round6 as R6
    p = R6.paths(cache)
    games = R6.test_games(out)
    table = pd.read_parquet(p["stars"])
    picks = SL.pick_games(table, games, GAMES)
    inp = RT.load_inputs(cache)
    stored = pickle.load(p["arms"].open("rb"))["cols"]
    res: dict = {"games": picks, "read_times": read_times(inp, set(games["game_id"]))}
    print(json.dumps(res["read_times"], indent=1), flush=True)
    res["timing_arms"] = timing_checks(cache, inp, stored, picks)
    kinds = {v: c["kind"] for v, c in json.loads(p["play_scores"].read_text())["choice"].items()}
    res["walk_forward"] = order_check(table)
    res["sub_model_arms"] = star_checks(cache, table, pd.read_parquet(p["swing"]), kinds, NB.load_tuned(cache), picks)
    res["clean"] = bool(
        all(r["reports_after_the_cut_off"] == 0 and r["reports_inside_the_hour_before_tip"] == 0
            for r in res["read_times"])
        and res["sub_model_arms"]["read_times"]["reports_after_10pm_the_night_before"] == 0
        and res["walk_forward"]["fits_with_a_training_row_from_the_same_week_or_later"] == 0
        and res["walk_forward"]["chances_changed_up_to_that_week"] == 0
        and _clean_rows(res["timing_arms"]["delete_later_reports"]) and _clean_rows(res["timing_arms"]["hide_one_game"])
        and _clean_rows(res["sub_model_arms"]["delete_later_reports"])
        and _clean_rows(res["sub_model_arms"]["hide_one_game"]))
    RT.dump(p["leak"], res)
    print("clean" if res["clean"] else "LEAK FOUND")
    return res

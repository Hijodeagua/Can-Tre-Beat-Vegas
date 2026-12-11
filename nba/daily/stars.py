"""The star play model and the sub-model arm, live.

Round 5 built a model of whether each team's three best players suit up,
and round 6 (`nba/model/INJURY_TIMING_REPORT.md`) asked whether it can
stand in for a late injury report. This is that model in the daily run.
It is tracked, never shown as the pick: the board still reads the forest.

Each run, for the slate it is predicting:

1. **Star table.** Round 5's table, as of the run: the long history from
   the release files with the daily tables (ESPN top-up and as-of mask
   included) laid over the recent seasons, and tonight's injury statuses
   from whichever source the forest is using.
2. **Play models, refitted on every finished game to date.**
   `history`: every round 5 history input and nothing about tonight.
   `report`: the same plus tonight's status. Both gradient boosting, the
   learner the training seasons chose in rounds 5 and 6.
3. **The sub-model arm.** The history-only chance of sitting times the
   player's swing gives each team's expected points lost. The forest is
   refitted with those two columns beside availability and player-value
   columns that were built with no injury report at all, and predicts
   tonight. Nothing in it reads a report for tonight's game.

The chances the training games carry come from a walk-forward by
calendar quarter (each quarter predicted by a model fitted on earlier
quarters), so the forest is taught on chances made the way tonight's
are: from the past only.

A failure anywhere in here is logged and the run carries on without the
arm; the picks on the board do not depend on it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nba.daily.config import ARTIFACTS, FIRST_TRAIN_SEASON, TREES
from nba.model import data
from nba.model import features as F
from nba.model import forest as FO
from nba.model import night_before as NB
from nba.model import report_timing as RT
from nba.model import star_data as SD
from nba.model import star_inputs as SI
from nba.model import star_play as SP

SETTINGS_JSON = ARTIFACTS / "round6_submodel.json"
VERSIONS = {"history": list(SI.HISTORY_INPUTS), "report": list(SI.HISTORY_INPUTS) + list(SI.STATUS_ONLY)}
EPL = ["home_epl", "away_epl"]
HOUR = pd.Timedelta(minutes=F.REPORT_CUTOFF_MIN)
_LONG: dict = {}


def settings() -> dict:
    """Swing decay and shrinkage, and the learners, as rounds 5 and 6 chose them."""
    if SETTINGS_JSON.exists():
        return json.loads(SETTINGS_JSON.read_text())
    return {"swing": {"decay": 0.5, "k": 40.0}, "learners": {"history": "boosting", "night_before": "boosting"}}


# --------------------------------------------------------------------------
# the star table as of the run
# --------------------------------------------------------------------------
def long_history(cache: Path) -> dict:
    """The release files back to 1996-97, read once per process."""
    key = str(cache)
    if key not in _LONG:
        _LONG.clear()
        _LONG[key] = SD.load_raw(cache)
    return _LONG[key]


def overlay(long: dict, raw: dict) -> dict:
    """Round 5's raw tables with the daily run's own laid over the seasons
    it covers: the schedule (ESPN's top-up, and nothing on or after the
    run date played), the box scores and the injury reports. Teams go
    under their franchise's current name, as ``star_data.load_raw`` does."""
    names = long["names"]
    daily = raw["schedule"].copy()
    daily["home_display_name"] = pd.to_numeric(daily["home_id"], errors="coerce").map(names).fillna("not an NBA team")
    daily["away_display_name"] = pd.to_numeric(daily["away_id"], errors="coerce").map(names).fillna("not an NBA team")
    old = long["schedule"][long["schedule"]["season"] < daily["season"].min()]
    box = raw["box"]
    tid = pd.to_numeric(box["team_id"], errors="coerce")
    box = box[tid.isin(names) & box["athlete_id"].notna()].copy()
    box["team_display_name"] = tid[box.index].map(names)
    older = long["box"][long["box"]["season"] < box["season"].min()]
    cols = [c for c in SD.BOX_COLS if c in box.columns]
    return {**long, "schedule": pd.concat([old, daily], ignore_index=True),
            "box": pd.concat([older[cols], box[cols]], ignore_index=True), "reports": raw["reports"]}


def snapshot_lines(snapshot: dict, tg: pd.DataFrame, run_date: str) -> pd.DataFrame:
    """A saved injuries snapshot as report lines for the slate's team
    games, in the shape of ``star_data.clean_reports``. Each line is
    stamped when the feed was read, or an hour and a minute before the
    tip if that is earlier, so a run close to tip still reads it."""
    fetched = pd.Timestamp(snapshot["fetched"]).tz_convert("America/New_York").tz_localize(None)
    rows = []
    for g in tg[tg["date"] == pd.Timestamp(run_date)].itertuples(index=False):
        at = min(fetched, g.tip - HOUR - pd.Timedelta(minutes=1))
        base = {"team": g.team, "date": g.date, "report_datetime": at, "submitted": True}
        rows.append({**base, "athlete_id": np.nan, "status": None, "reason": None, "has_person": False})
        for athlete, v in snapshot["teams"].get(g.team, {}).items():
            if v.get("status") in F.STATUSES:
                rows.append({**base, "athlete_id": float(athlete), "status": v["status"],
                             "reason": "Injury/Illness - live feed", "has_person": True})
    return pd.DataFrame(rows)


def build_table(cache: Path, raw: dict, run_date: str, snapshot: dict | None = None,
                long: dict | None = None) -> dict:
    """{"table", "swing", "base"}: the star rows with their inputs, and
    the swing estimate on each, as of the run. `raw` is the daily run's
    tables after ``sources.as_of``; `snapshot` adds tonight's statuses
    when the official report does not cover the slate."""
    base = SD.build_base(overlay(long or long_history(cache), raw))
    if snapshot is not None:
        extra = snapshot_lines(snapshot, base["tg"], run_date)
        if len(extra):
            base["reports"] = pd.concat([base["reports"], extra], ignore_index=True)
    mem = SD.members(base["tg"], SD.evidence(base))
    lines, teams = SD.game_reports(base["reports"], base["tg"])
    table = SI.build(SD.star_rows(base, mem), base, lines, teams)
    return {"table": table, "swing": NB.swing_rows(base, mem, settings()["swing"]), "base": base}


# --------------------------------------------------------------------------
# the play models
# --------------------------------------------------------------------------
def quarters(table: pd.DataFrame) -> np.ndarray:
    """A code per calendar quarter: the block the walk-forward moves in.
    Round 5 moved a week at a time; a quarter is a dozen fits a run
    instead of a hundred and fifty, and a play model fitted on tens of
    thousands of rows barely changes between them."""
    return (table["date"].dt.year * 4 + (table["date"].dt.month - 1) // 3).to_numpy()


def fit_chances(table: pd.DataFrame, run_date: str, kind: str = "boosting") -> dict[str, np.ndarray]:
    """Per version, a chance of playing for every star row.

    A finished game's rows carry the `history` chance a model fitted on
    earlier quarters gave them (what the forest is taught on). The rows
    of games not yet played carry the chance from a model fitted on every
    finished game to date: tonight's forecast."""
    y = table["played"].to_numpy(float)
    ahead = (table["date"] >= pd.Timestamp(run_date)).to_numpy()
    known = ~np.isnan(y) & ~ahead
    out = {}
    for version, cols in VERSIONS.items():
        x = SP.design(table, cols)
        p = np.full(len(table), np.nan)
        if version == "history":
            block = quarters(table)
            first = block[(table["season"] >= min(SP.TRAIN_SEASONS)).to_numpy()].min()
            p = SP.walk_forward(x, y, block, np.unique(block[(block >= first) & ~ahead]),
                                lambda: SP.make_model(kind), usable=known)
        if ahead.any() and known.sum() >= 50:
            p[ahead] = SP.make_model(kind).fit(x[known], y[known]).predict_proba(x[ahead])[:, 1]
        out[version] = p
    return out


def expected_points_lost(table: pd.DataFrame, p: np.ndarray, swing: pd.DataFrame) -> pd.DataFrame:
    """game_id, home_epl, away_epl: over a team's three stars, the chance
    he sits times his swing (round 5's own sum)."""
    s = table[["game_id", "team", "side", "athlete_id"]].assign(p=p).merge(
        swing[["game_id", "team", "athlete_id", "swing"]], on=["game_id", "team", "athlete_id"], how="left")
    s["epl"] = (1.0 - s["p"]) * s["swing"].fillna(0.0)
    wide = s.groupby(["game_id", "side"])["epl"].sum(min_count=1).unstack("side")
    wide = wide.reindex(columns=["home", "away"])
    wide.columns = EPL
    return wide.reset_index()


# --------------------------------------------------------------------------
# the sub-model arm
# --------------------------------------------------------------------------
def report_free_frame(state) -> pd.DataFrame:
    """The run's feature frame with every column that reads the injury
    report rebuilt from no report at all, for every game."""
    inp = state.roster
    no_report = pd.Series(pd.NaT, index=inp["sub"].index, dtype="datetime64[ns]")
    return RT.swap(state.frame, RT.report_columns(inp, no_report))


def sub_model(state, table: pd.DataFrame, chances: dict[str, np.ndarray], swing: pd.DataFrame,
              trees: int = TREES) -> dict[int, float]:
    """{game_id: home win probability} for the slate, from the forest
    refitted on report-free columns plus expected points lost."""
    frame = report_free_frame(state).merge(expected_points_lost(table, chances["history"], swing),
                                           on="game_id", how="left")
    cols = state.columns + EPL
    train = frame[frame["played"] & (frame["season"] >= FIRST_TRAIN_SEASON) & frame[EPL].notna().all(axis=1)]
    tonight = frame[(frame["date"] == pd.Timestamp(state.run_date)) & ~frame["played"]]
    tonight = tonight[tonight[EPL].notna().all(axis=1)]
    if tonight.empty or len(train) < 500:
        return {}
    model = FO.MarginModel(cols, trees, jobs=-1).fit(train.reset_index(drop=True))
    return {int(g): float(p) for g, p in zip(tonight["game_id"], model.predict_proba(tonight))}


def star_rows(table: pd.DataFrame, chances: dict[str, np.ndarray], swing: pd.DataFrame, run_date: str,
              names: dict[int, str]) -> pd.DataFrame:
    """Tonight's stars with both chances, for the nightly scorecard."""
    t = table.assign(p_history=chances["history"], p_report=chances["report"])
    t = t[t["date"] == pd.Timestamp(run_date)]
    t = t.merge(swing[["game_id", "team", "athlete_id", "swing"]], on=["game_id", "team", "athlete_id"], how="left")
    return pd.DataFrame({
        "game_id": t["game_id"].astype("int64"), "team": t["team"], "athlete_id": t["athlete_id"].astype("int64"),
        "player": t["athlete_id"].map(lambda a: names.get(int(a), str(int(a)))), "rank": t["rank"].astype(int),
        "status": t["status"].replace("None", "Not listed"), "p_report": t["p_report"].round(4),
        "p_history": t["p_history"].round(4), "swing": t["swing"].round(2)}).reset_index(drop=True)


def run(state, cache: Path, snapshot: dict | None = None, log=print) -> dict:
    """Everything above for one slate. Returns {"p_sub", "stars",
    "table", "seconds"}; an empty dict if any step fails."""
    t0 = time.time()
    try:
        if not state.feeds["box_scores"].fresh:
            log("   sub-model arm: skipped, box scores are stale")
            return {}
        live_feed = snapshot if state.injury_source not in ("official report", "none") else None
        built = build_table(cache, state.raw, state.run_date, live_feed)
        table, swing = built["table"], built["swing"]
        t1 = time.time()
        kind = settings()["learners"].get("history", "boosting")
        chances = fit_chances(table, state.run_date, kind)
        t2 = time.time()
        p_sub = sub_model(state, table, chances, swing)
        stars = star_rows(table, chances, swing, state.run_date, state.names)
        log(f"   sub-model arm: {len(p_sub)} games, {len(stars)} star rows, {time.time() - t0:.0f}s "
            f"(star table {t1 - t0:.0f}s, play models {t2 - t1:.0f}s, forest {time.time() - t2:.0f}s)")
        return {"p_sub": p_sub, "stars": stars, "table": table, "chances": chances,
                "seconds": round(time.time() - t0, 1)}
    except Exception as exc:  # noqa: BLE001 - tracked extra, never allowed to stop the picks
        log(f"   ! sub-model arm failed ({type(exc).__name__}: {exc}); the run carries on without it")
        return {}

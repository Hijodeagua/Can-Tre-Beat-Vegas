"""The live tracker: what an early injury pull costs, measured on real
runs, and whether the star sub-model could stand in for a late report.

Round 6's backtest (`nba/model/INJURY_TIMING_REPORT.md`) answers that on
official reports after the fact. This keeps the live answer, where the
injuries come from ESPN's feed and a run starts whenever GitHub starts
it. Nothing here changes which pick is graded on the board: that is
still the slate file's row (`grade.py`).

Files, all under `data/nba/tracker/`:

| File | One row per | Kept how |
|---|---|---|
| `picks.csv` | game per run | appended, never rewritten |
| `run_log.csv` | run and slate | appended |
| `graded.csv` | finished game | appended once, by game id |
| `stars.csv` | star per game per run | appended |
| `stars_graded.csv` | star per finished game | appended once |
| `feed.csv` | team game per run | rebuilt for the last ten days each run |

and every run's injuries feed, as read, in `data/nba/injuries/log/`.

**Arms graded on every game** (`graded.csv`):

* `eve`   the last pick a run made on an earlier Eastern date than the game
* `am`    the last pick a morning run made
* `last`  the last pick any run made before the game tipped
* `sub`   the history-only sub-model's number from that same last run
* `sub_eve` the same from the night-before run
* `blend` `last` and `sub` mixed, with weights that follow recent log loss
* `elo`   Elo alone, from the last run
* `close` the closing line (scoring only; never an input)

**Blend weights.** Exponential weights with forgetting: each arm's past
log losses are summed with a half-life, and the weight on `last` is
``1 / (1 + exp(S_last - S_sub))``. A game's weight uses only games dated
before it, so the blend is a forecast, and it starts at one half.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from nba.daily import predict, runs
from nba.daily.config import ARTIFACTS, DATA_DIR, INJURIES_DIR, PREDICTIONS_DIR
from nba.model import features as F
from nba.model import report_timing as RT

TRACKER_DIR = DATA_DIR / "tracker"
PICKS_CSV = TRACKER_DIR / "picks.csv"
RUN_LOG_CSV = TRACKER_DIR / "run_log.csv"
GRADED_CSV = TRACKER_DIR / "graded.csv"
STARS_CSV = TRACKER_DIR / "stars.csv"
STARS_GRADED_CSV = TRACKER_DIR / "stars_graded.csv"
FEED_CSV = TRACKER_DIR / "feed.csv"
SNAPSHOT_LOG = INJURIES_DIR / "log"
OFFICIAL_RATES_JSON = ARTIFACTS / "round6_official_report_rates.json"

SWITCH_GAMES = 150               # live games graded before the switch rule is read
BLEND_HALF_LIFE_DAYS = 21.0
STAR_HALF_LIFE_DAYS = 14.0
FEED_REBUILD_DAYS = 10           # the official report file lags; recent rows are redone until it catches up
CLEARLY_WORSE_SE = 2.0           # "clearly worse" = this many standard errors above the backtest's rate

PICK_COLUMNS = ["run_id", "started_utc", "started_et", "event", "cron", "scheduled_utc", "delay_min", "label",
                "slate_date", "game_id", "tip_et", "minutes_to_tip", "home_team", "away_team", "model",
                "injury_source", "snapshot", "p_home", "p_home_elo", "p_home_sub", "market_p_home",
                "home_avail", "away_avail"]
RUN_COLUMNS = ["run_id", "started_utc", "started_et", "event", "cron", "scheduled_utc", "delay_min", "slate_date",
               "label", "games", "model", "injury_source", "sub_model_games", "email"]
GRADED_COLUMNS = ["game_id", "date", "home_team", "away_team", "home_win", "runs_before_tip", "last_label",
                  "last_minutes_to_tip", "p_eve", "p_am", "p_last", "p_sub", "p_sub_eve", "p_blend", "w_last",
                  "p_elo", "p_close", "graded_on"]
STAR_COLUMNS = ["run_id", "started_et", "label", "slate_date", "game_id", "tip_et", "team", "athlete_id",
                "player", "rank", "status", "p_report", "p_history", "swing"]
STAR_GRADED_COLUMNS = ["game_id", "date", "team", "athlete_id", "player", "rank", "status", "label", "played",
                       "p_report", "p_history", "p_blend", "w_report", "graded_on"]
FEED_COLUMNS = ["game_id", "date", "team", "run_id", "label", "is_last", "minutes_to_tip", "out_listed",
                "out_played", "rotation_not_ruled_out", "rotation_sat_unlisted", "top3_not_ruled_out",
                "top3_sat_unlisted", "official_compared", "official_agree"]
ARMS = [("eve", "Night-before pick", "p_eve"), ("am", "Morning pick", "p_am"),
        ("last", "Last pick before tip", "p_last"), ("sub", "History-only sub-model", "p_sub"),
        ("sub_eve", "History-only sub-model, night before", "p_sub_eve"),
        ("blend", "Blend of last pick and sub-model", "p_blend"), ("elo", "Elo alone", "p_elo"),
        ("close", "Closing line", "p_close")]


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=columns)
    return pd.read_csv(path)


def _append(path: Path, rows: pd.DataFrame, columns: list[str]) -> None:
    if rows.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    rows[columns].to_csv(path, mode="a", header=not path.exists(), index=False)


def _ll(p, y) -> float:
    p = min(max(float(p), 1e-3), 1 - 1e-3)
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def _iso(t) -> str:
    return "" if t is None else t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _start_fields(start: runs.Start) -> dict:
    return {"run_id": start.run_id, "started_utc": _iso(start.utc),
            "started_et": start.et.strftime("%Y-%m-%d %H:%M"), "event": start.event, "cron": start.cron,
            "scheduled_utc": _iso(start.scheduled), "delay_min": start.delay_minutes}


# --------------------------------------------------------------------------
# what a run records
# --------------------------------------------------------------------------
def save_snapshot(snapshot: dict, start: runs.Start, directory: Path = SNAPSHOT_LOG) -> str:
    """The injuries feed as this run read it, kept under the run's id.
    Returns its name relative to the injuries directory."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{start.run_id}.json").write_text(json.dumps(snapshot, separators=(",", ":")), encoding="utf-8")
    return f"{directory.name}/{start.run_id}.json"


def pick_rows(start: runs.Start, label: str, slate: pd.DataFrame, p_sub: dict[int, float] | None = None,
              snapshot: str = "") -> pd.DataFrame:
    """One row per game of `slate` that has not tipped when the run started."""
    if slate.empty:
        return pd.DataFrame(columns=PICK_COLUMNS)
    tip = pd.to_datetime(slate["date"].astype(str) + " " + slate["tip_et"].astype(str))
    rows = pd.DataFrame({
        **{k: v for k, v in _start_fields(start).items()}, "label": label, "slate_date": slate["date"].astype(str),
        "game_id": slate["game_id"].astype("int64"), "tip_et": tip.dt.strftime("%Y-%m-%d %H:%M"),
        "minutes_to_tip": ((tip - start.et) / pd.Timedelta(minutes=1)).round(0),
        "home_team": slate["home_team"], "away_team": slate["away_team"], "model": slate["model"],
        "injury_source": slate["injury_source"], "snapshot": snapshot, "p_home": slate["p_home"],
        "p_home_elo": slate["p_home_elo"],
        "p_home_sub": [round(float((p_sub or {}).get(int(g), np.nan)), 4) for g in slate["game_id"]],
        "market_p_home": slate["market_p_home"], "home_avail": slate["home_avail"],
        "away_avail": slate["away_avail"]})
    return rows[rows["minutes_to_tip"] > 0][PICK_COLUMNS].reset_index(drop=True)


def record_picks(start: runs.Start, label: str, slate: pd.DataFrame, p_sub: dict[int, float] | None = None,
                 snapshot: str = "", path: Path = PICKS_CSV) -> pd.DataFrame:
    rows = pick_rows(start, label, slate, p_sub, snapshot)
    _append(path, rows, PICK_COLUMNS)
    return rows


def record_run(start: runs.Start, slate_date: str, label: str, slate: pd.DataFrame, injury_source: str,
               sub_games: int = 0, email: str = "", path: Path = RUN_LOG_CSV) -> None:
    model = "" if slate.empty else "/".join(sorted(set(slate["model"])))
    row = {**_start_fields(start), "slate_date": slate_date, "label": label, "games": int(len(slate)),
           "model": model, "injury_source": injury_source, "sub_model_games": int(sub_games), "email": email}
    _append(path, pd.DataFrame([row]), RUN_COLUMNS)


def record_stars(start: runs.Start, label: str, slate_date: str, stars: pd.DataFrame, slate: pd.DataFrame,
                 path: Path = STARS_CSV) -> None:
    if stars is None or stars.empty or slate.empty:
        return
    tips = dict(zip(slate["game_id"].astype("int64"), slate["date"].astype(str) + " " + slate["tip_et"].astype(str)))
    rows = stars[stars["game_id"].isin(tips)].copy()
    rows["tip_et"] = rows["game_id"].map(tips)
    rows = rows[pd.to_datetime(rows["tip_et"]) > start.et]
    rows = rows.assign(run_id=start.run_id, started_et=start.et.strftime("%Y-%m-%d %H:%M"), label=label,
                       slate_date=slate_date)
    _append(path, rows, STAR_COLUMNS)


# --------------------------------------------------------------------------
# grading games
# --------------------------------------------------------------------------
def blend_weight(history: pd.DataFrame, before: str, a: str = "p_last", b: str = "p_sub",
                 half_life: float = BLEND_HALF_LIFE_DAYS, y: str = "home_win") -> float:
    """The weight on arm `a` for a game dated `before`, from the games
    dated earlier that both arms were graded on."""
    h = history[(history["date"].astype(str) < before) & history[a].notna() & history[b].notna()]
    if h.empty:
        return 0.5
    age = (pd.Timestamp(before) - pd.to_datetime(h["date"].astype(str))).dt.days.to_numpy(float)
    w = 0.5 ** (age / half_life)
    yy = h[y].to_numpy(float)
    la = np.array([_ll(p, t) for p, t in zip(h[a], yy)])
    lb = np.array([_ll(p, t) for p, t in zip(h[b], yy)])
    return float(1.0 / (1.0 + math.exp(min(50.0, max(-50.0, float((w * (la - lb)).sum()))))))


def grade(spine: pd.DataFrame, run_date: str, closing: pd.DataFrame | None = None, picks_path: Path = PICKS_CSV,
          graded_path: Path = GRADED_CSV) -> pd.DataFrame:
    """Grade every game in the picks ledger whose final has landed and
    that is not graded yet. Returns the new rows (already appended)."""
    picks = _read(picks_path, PICK_COLUMNS)
    if picks.empty:
        return pd.DataFrame(columns=GRADED_COLUMNS)
    done = _read(graded_path, GRADED_COLUMNS)
    played = spine[spine["played"]]
    finals = {int(g.game_id): float(g.home_win) for g in played.itertuples(index=False)}
    if closing is None:
        closing = predict.market(played)
    close = closing.set_index("game_id")["market_p_home"].to_dict() if len(closing) else {}
    history, new = done.copy(), []
    seen = set(done["game_id"].astype("int64")) if len(done) else set()
    picks = picks.sort_values(["slate_date", "game_id", "started_utc"])
    for gid, g in picks.groupby("game_id", sort=False):
        gid = int(gid)
        if gid in seen or gid not in finals:
            continue
        seen.add(gid)
        before = g[pd.to_datetime(g["started_et"]) < pd.to_datetime(g["tip_et"])]
        if before.empty:
            continue
        last = before.iloc[-1]
        eve, am = before[before["label"] == runs.EVE], before[before["label"] == runs.AM]
        day = str(last["slate_date"])
        p_last, p_sub = float(last["p_home"]), last["p_home_sub"]
        w = blend_weight(history, day)
        row = {"game_id": gid, "date": day, "home_team": last["home_team"], "away_team": last["away_team"],
               "home_win": finals[gid], "runs_before_tip": int(len(before)), "last_label": last["label"],
               "last_minutes_to_tip": float(last["minutes_to_tip"]),
               "p_eve": float(eve.iloc[-1]["p_home"]) if len(eve) else np.nan,
               "p_am": float(am.iloc[-1]["p_home"]) if len(am) else np.nan,
               "p_last": p_last, "p_sub": float(p_sub) if pd.notna(p_sub) else np.nan,
               "p_sub_eve": (float(eve.iloc[-1]["p_home_sub"]) if len(eve) and pd.notna(eve.iloc[-1]["p_home_sub"])
                             else np.nan),
               "p_blend": round(w * p_last + (1 - w) * float(p_sub), 4) if pd.notna(p_sub) else np.nan,
               "w_last": round(w, 4), "p_elo": float(last["p_home_elo"]),
               "p_close": round(float(close[gid]), 4) if gid in close and close[gid] == close[gid] else np.nan,
               "graded_on": run_date}
        new.append(row)
        history = pd.concat([history, pd.DataFrame([row])], ignore_index=True) if len(history) else pd.DataFrame([row])
    out = pd.DataFrame(new, columns=GRADED_COLUMNS)
    _append(graded_path, out, GRADED_COLUMNS)
    return out


def _arm(g: pd.DataFrame, col: str, base: str = "p_last") -> dict:
    sub = g[g[col].notna()]
    n = int(len(sub))
    if n == 0:
        return {"games": 0}
    y = sub["home_win"].to_numpy(float)
    p = sub[col].to_numpy(float)
    ll = np.array([_ll(a, b) for a, b in zip(p, y)])
    out = {"games": n, "log_loss": round(float(ll.mean()), 4),
           "accuracy": round(float(np.mean((p >= 0.5) == (y > 0.5))), 4),
           "brier": round(float(np.mean((p - y) ** 2)), 4)}
    both = sub[sub[base].notna()]
    if col != base and len(both):
        yb = both["home_win"].to_numpy(float)
        d = np.array([_ll(a, t) - _ll(b, t) for a, b, t in zip(both[col], both[base], yb)])
        out["vs_last"] = {"games": int(len(d)), "mean": round(float(d.mean()), 4),
                          "se": round(float(d.std(ddof=1) / math.sqrt(len(d))), 4) if len(d) > 1 else None}
    return out


def summary(graded_path: Path = GRADED_CSV) -> dict:
    """Games graded, and each arm's log loss and accuracy with its paired
    difference from the last pick before tip."""
    g = _read(graded_path, GRADED_COLUMNS)
    if g.empty:
        return {"graded": 0, "arms": []}
    arms = [{"arm": key, "label": label, **_arm(g, col)} for key, label, col in ARMS]
    labels = g["last_label"].value_counts().to_dict()
    return {"graded": int(len(g)), "first_date": str(g["date"].min()), "last_date": str(g["date"].max()),
            "arms": arms, "last_pick_came_from": {runs.LABEL.get(k, k): int(v) for k, v in labels.items()},
            "median_minutes_to_tip": round(float(g["last_minutes_to_tip"].median()), 0),
            "blend_weight_on_last_pick": round(float(blend_weight(g, "9999-12-31")), 3)}


# --------------------------------------------------------------------------
# how accurate the live injury feed is
# --------------------------------------------------------------------------
def _snapshot(name: str, directory: Path = INJURIES_DIR) -> dict | None:
    path = directory / name if name else None
    if path is None or not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except ValueError:
        return None


def official_at(reports: pd.DataFrame, ids: dict, season: int, date: str, team: str,
                at: pd.Timestamp) -> dict[int, str] | None:
    """The official report's statuses for one team game as it stood at
    `at` (naive Eastern), {ESPN athlete id: status}; None when the report
    file has nothing for that team game by then."""
    if reports is None or not len(reports):
        return None
    r = reports[(pd.to_datetime(reports["game_date"]).dt.normalize() == pd.Timestamp(date))
                & (reports["team"].map(RT.data.team_name) == team)
                & (pd.to_datetime(reports["report_datetime"]) <= at)]
    if r.empty:
        return None
    r = r[r["report_datetime"] == r["report_datetime"].max()]
    out = {}
    for person, status in zip(r["person_id"], r["current_status"]):
        athlete = ids.get((int(season), int(person))) if pd.notna(person) else None
        if athlete is not None and status in F.STATUSES:
            out[int(athlete)] = status
    return out


def feed_rows(picks: pd.DataFrame, cand: pd.DataFrame, reports: pd.DataFrame | None, ids: dict,
              snapshots=_snapshot) -> pd.DataFrame:
    """One row per team game per run that predicted it before tip: how
    the feed that run read compares with who played, and with the
    official report at the same moment where the file has it.

    `cand` is the roster table of the current state (one row per game,
    team and player, with his recent minutes and whether he played)."""
    done = cand[cand["played"].notna()]
    by_game = {int(g): rows for g, rows in done.groupby("game_id")}
    rows = []
    for gid, g in picks.groupby("game_id", sort=False):
        gid = int(gid)
        if gid not in by_game:
            continue
        before = g[pd.to_datetime(g["started_et"]) < pd.to_datetime(g["tip_et"])].sort_values("started_utc")
        roster = by_game[gid]
        season = int(roster["season"].iloc[0])
        for i, run in enumerate(before.itertuples(index=False)):
            snap = snapshots(run.snapshot if isinstance(run.snapshot, str) else "")
            if snap is None:
                continue
            at = pd.Timestamp(snap["fetched"]).tz_convert("America/New_York").tz_localize(None)
            for team in (run.home_team, run.away_team):
                c = roster[roster["team"] == team]
                listed = {int(a): v["status"] for a, v in snap["teams"].get(team, {}).items()}
                c = c.assign(status=c["athlete_id"].map(lambda a: listed.get(int(a), "None")))
                r = RT.rates(c)
                row = {"game_id": gid, "date": run.slate_date, "team": team, "run_id": run.run_id,
                       "label": run.label, "is_last": int(i == len(before) - 1),
                       "minutes_to_tip": run.minutes_to_tip, "out_listed": r["out_listed"],
                       "out_played": r["out_played"], "rotation_not_ruled_out": r["rotation_not_ruled_out"],
                       "rotation_sat_unlisted": r["rotation_sat_unlisted"],
                       "top3_not_ruled_out": r["top3_not_ruled_out"], "top3_sat_unlisted": r["top3_sat_unlisted"],
                       "official_compared": np.nan, "official_agree": np.nan}
                official = official_at(reports, ids, season, run.slate_date, team, at)
                if official is not None:
                    players = set(listed) | set(official)
                    players &= set(c["athlete_id"].astype(int))
                    row["official_compared"] = len(players)
                    row["official_agree"] = sum(listed.get(a, "None") == official.get(a, "None") for a in players)
                rows.append(row)
    return pd.DataFrame(rows, columns=FEED_COLUMNS)


def update_feed(state, run_date: str, picks_path: Path = PICKS_CSV, feed_path: Path = FEED_CSV) -> pd.DataFrame:
    """Rebuild the feed rows of the last `FEED_REBUILD_DAYS` days (the
    official report file lags by a day or two, so a recent row may gain
    its official comparison later) and keep older rows as they are."""
    picks = _read(picks_path, PICK_COLUMNS)
    old = _read(feed_path, FEED_COLUMNS)
    if picks.empty:
        return old
    since = (pd.Timestamp(run_date) - pd.Timedelta(days=FEED_REBUILD_DAYS)).date().isoformat()
    recent = picks[picks["slate_date"].astype(str) >= since]
    ids = F.id_map(state.raw["crosswalk"]) if state.raw else {}
    reports = state.raw.get("reports") if state.raw else None
    if reports is not None and len(reports):
        reports = reports[pd.to_datetime(reports["game_date"]) >= pd.Timestamp(since)]
    new = feed_rows(recent, state.cand, reports, ids)
    redone = set(new["game_id"])
    keep = old[~old["game_id"].isin(redone)] if len(old) else old
    out = pd.concat([keep, new], ignore_index=True) if len(keep) else new
    out = out.sort_values(["date", "game_id", "team", "run_id"]).reset_index(drop=True)
    if len(out):
        feed_path.parent.mkdir(parents=True, exist_ok=True)
        out[FEED_COLUMNS].to_csv(feed_path, index=False)
    return out


def _share(num: float, den: float) -> dict:
    if not den:
        return {"n": 0, "share": None, "se": None}
    p = num / den
    return {"n": int(den), "share": round(float(p), 4), "se": round(math.sqrt(max(p * (1 - p), 1e-9) / den), 4)}


def feed_summary(feed_path: Path = FEED_CSV) -> list[dict]:
    """The feed's three error rates and its agreement with the official
    report, by when the run was made."""
    f = _read(feed_path, FEED_COLUMNS)
    if f.empty:
        return []
    groups = [(runs.LABEL[k], f[f["label"] == k]) for k in (runs.EVE, runs.AM, runs.PM)]
    groups.append(("last before tip", f[f["is_last"] == 1]))
    out = []
    for label, g in groups:
        if g.empty:
            continue
        out.append({"when": label, "team_games": int(g.groupby(["game_id", "team"]).ngroups),
                    "median_minutes_to_tip": round(float(g["minutes_to_tip"].median()), 0),
                    "out_played": _share(g["out_played"].sum(), g["out_listed"].sum()),
                    "rotation_sat_unlisted": _share(g["rotation_sat_unlisted"].sum(),
                                                    g["rotation_not_ruled_out"].sum()),
                    "top3_sat_unlisted": _share(g["top3_sat_unlisted"].sum(), g["top3_not_ruled_out"].sum()),
                    "official_agreement": _share(g["official_agree"].sum(skipna=True),
                                                 g["official_compared"].sum(skipna=True))})
    return out


def official_rates(path: Path = OFFICIAL_RATES_JSON) -> dict[str, dict]:
    """The backtest's yardsticks: the official report's own error rates
    on the 1,511 test games, by time of day ({arm: row})."""
    if not path.exists():
        return {}
    return {r["arm"]: r for r in json.loads(path.read_text())["rows"]}


# --------------------------------------------------------------------------
# the star play model's scorecard
# --------------------------------------------------------------------------
def grade_stars(table: pd.DataFrame | None, run_date: str, stars_path: Path = STARS_CSV,
                graded_path: Path = STARS_GRADED_CSV) -> pd.DataFrame:
    """Score the star chances of games that have since been played.
    `table` is the current star table, whose `played` is the answer."""
    stars = _read(stars_path, STAR_COLUMNS)
    if table is None or stars.empty:
        return pd.DataFrame(columns=STAR_GRADED_COLUMNS)
    done = _read(graded_path, STAR_GRADED_COLUMNS)
    seen = set(zip(done["game_id"].astype("int64"), done["athlete_id"].astype("int64"))) if len(done) else set()
    truth = table[table["played"].notna()].set_index(["game_id", "athlete_id"])["played"].to_dict()
    stars = stars[pd.to_datetime(stars["started_et"]) < pd.to_datetime(stars["tip_et"])]
    stars = stars.sort_values(["slate_date", "game_id", "athlete_id", "run_id"])
    last = stars.groupby(["game_id", "athlete_id"], as_index=False).last()
    history, new = done.copy(), []
    for day, rows in last.groupby("slate_date", sort=True):
        w = blend_weight(history, str(day), "p_report", "p_history", STAR_HALF_LIFE_DAYS, y="played")
        fresh = []
        for r in rows.itertuples(index=False):
            key = (int(r.game_id), int(r.athlete_id))
            if key in seen or key not in truth or pd.isna(r.p_report) or pd.isna(r.p_history):
                continue
            fresh.append({"game_id": key[0], "date": str(day), "team": r.team, "athlete_id": key[1],
                          "player": r.player, "rank": int(r.rank), "status": r.status, "label": r.label,
                          "played": float(truth[key]), "p_report": float(r.p_report),
                          "p_history": float(r.p_history),
                          "p_blend": round(w * float(r.p_report) + (1 - w) * float(r.p_history), 4),
                          "w_report": round(w, 4), "graded_on": run_date})
        if fresh:
            new += fresh
            add = pd.DataFrame(fresh)
            history = pd.concat([history, add], ignore_index=True) if len(history) else add
    out = pd.DataFrame(new, columns=STAR_GRADED_COLUMNS)
    _append(graded_path, out, STAR_GRADED_COLUMNS)
    return out


def _star_arm(g: pd.DataFrame, col: str) -> dict:
    y, p = g["played"].to_numpy(float), g[col].to_numpy(float)
    ll = np.array([_ll(a, b) for a, b in zip(p, y)])
    buckets = []
    edges = np.linspace(0, 1, 6)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, 4)
    for b in range(5):
        m = which == b
        if m.any():
            buckets.append({"bucket": f"{int(100 * edges[b])}-{int(100 * edges[b + 1])}%", "n": int(m.sum()),
                            "predicted": round(float(p[m].mean()), 3), "played": round(float(y[m].mean()), 3)})
    return {"log_loss": round(float(ll.mean()), 4), "brier": round(float(np.mean((p - y) ** 2)), 4),
            "calibration": buckets}


def stars_summary(graded_path: Path = STARS_GRADED_CSV) -> dict:
    """The star play model's running scorecard and last night's."""
    g = _read(graded_path, STAR_GRADED_COLUMNS)
    if g.empty:
        return {"graded": 0}
    arms = (("report", "Report-based", "p_report"), ("history", "History only", "p_history"),
            ("blend", "Blend", "p_blend"))
    night = g[g["date"] == g["date"].max()]

    def block(rows: pd.DataFrame) -> list[dict]:
        return [{"arm": k, "label": label, **_star_arm(rows, col)} for k, label, col in arms]

    return {"graded": int(len(g)), "played_share": round(float(g["played"].mean()), 3),
            "first_date": str(g["date"].min()), "last_date": str(g["date"].max()), "arms": block(g),
            "last_night": {"date": str(night["date"].iloc[0]), "stars": int(len(night)),
                           "played": int(night["played"].sum()), "arms": block(night)},
            "blend_weight_on_report": round(float(blend_weight(g, "9999-12-31", "p_report", "p_history",
                                                               STAR_HALF_LIFE_DAYS, y="played")), 3)}


# --------------------------------------------------------------------------
# the switch rule
# --------------------------------------------------------------------------
def switch_status(games: dict, feed: list[dict], official: dict[str, dict] | None = None) -> dict:
    """The rule in `nba/daily/README.md`, read on the tracker as it
    stands. It reports; it never switches anything.

    Switch the live model to the history-only sub-model arm when both:

    1. on the games both were graded on, the sub-model's log loss is
       within one standard error of the last pick before tip's (the
       paired difference is no larger than its standard error); and
    2. the live feed is clearly worse than the official report was in
       the backtest: at the last run before tip, the share of players it
       listed Out who played, or the share of top-eight players it had
       not ruled out who sat, is more than two standard errors above the
       official report's rate an hour before tip.
    """
    official = official_rates() if official is None else official
    sub = next((a for a in games.get("arms", []) if a["arm"] == "sub"), {})
    vs = sub.get("vs_last") or {}
    n = int(vs.get("games") or 0)
    out = {"games": n, "needed": SWITCH_GAMES, "ready": n >= SWITCH_GAMES, "verdict": "waiting",
           "sub_minus_last": vs.get("mean"), "sub_minus_last_se": vs.get("se")}
    if not out["ready"]:
        out["text"] = (f"Switch rule: {n} of {SWITCH_GAMES} live games graded with both the last pick before tip "
                       f"and the sub-model. Not read yet.")
        return out
    close = vs["se"] is not None and vs["mean"] <= vs["se"]
    last = next((f for f in feed if f["when"] == "last before tip"), None)
    base = official.get("final")
    worse, detail = False, []
    if last and base:
        for key, name, base_share in (("out_played", "listed Out who played", base["out_played_share"]),
                                      ("rotation_sat_unlisted", "top-eight players not ruled out who sat",
                                       base["rotation_sat_unlisted_share"])):
            live = last[key]
            if live["share"] is None or base_share is None:
                continue
            gap = live["share"] - base_share
            clear = gap > CLEARLY_WORSE_SE * (live["se"] or 0)
            worse = worse or clear
            detail.append(f"{name}: feed {100 * live['share']:.1f}% against {100 * base_share:.1f}% for the "
                          f"official report ({'clearly worse' if clear else 'not clearly worse'})")
    out.update(sub_within_one_se=bool(close), feed_clearly_worse=bool(worse), feed_detail=detail,
               verdict="switch" if (close and worse) else "keep")
    lead = (f"Switch rule ({n} games): the sub-model is {vs['mean']:+.4f} ± {vs['se']:.4f} log loss against the "
            f"last pick before tip ({'within' if close else 'outside'} one standard error). ")
    out["text"] = (lead + ("; ".join(detail) + ". " if detail else "No feed comparison yet. ")
                   + ("Both conditions hold: the rule says switch. Nothing has been switched; that is TW's call."
                      if out["verdict"] == "switch" else "The rule says keep the live model."))
    return out


def payload(run_date: str) -> dict:
    """Everything the site and the email show about the tracker."""
    games = summary()
    feed = feed_summary()
    official = official_rates()
    log = _read(RUN_LOG_CSV, RUN_COLUMNS)
    recent = []
    if len(log):
        tail = log.drop_duplicates("run_id", keep="first").tail(12)
        recent = json.loads(tail[["started_utc", "started_et", "event", "cron", "scheduled_utc", "delay_min",
                                  "slate_date", "label", "games", "email"]].to_json(orient="records"))
    delays = pd.to_numeric(log["delay_min"], errors="coerce").dropna() if len(log) else pd.Series(dtype=float)
    return {"as_of": run_date, "games": games, "feed": feed,
            "official_report_backtest": [{"when": r["label"], "out_played": r["out_played_share"],
                                          "rotation_sat_unlisted": r["rotation_sat_unlisted_share"],
                                          "top3_sat_unlisted": r["top3_sat_unlisted_share"]}
                                         for r in official.values()],
            "stars": stars_summary(), "switch": switch_status(games, feed, official),
            "runs": {"recent": recent, "scheduled_runs": int(len(delays)),
                     "median_delay_min": round(float(delays.median()), 0) if len(delays) else None,
                     "max_delay_min": round(float(delays.max()), 0) if len(delays) else None}}


# --------------------------------------------------------------------------
# seeding from the slates the first live days left behind
# --------------------------------------------------------------------------
def seed_from_slates(before: str, since: str = "2026-12-04", predictions: Path = PREDICTIONS_DIR,
                     injuries: Path = INJURIES_DIR, path: Path = PICKS_CSV) -> pd.DataFrame:
    """Rows for the picks ledger from the slate files and injury
    snapshots of the days before the tracker existed. Each run's start is
    the moment its snapshot was read, and its label comes from that
    clock time by the new rule (the old code went by the UTC hour, so a
    run it called "am" may have started at 9:30 PM Eastern). Only the
    picks still in the slate file can be seeded: a later run of the old
    code overwrote the earlier one's. The sub-model did not exist yet, so
    its column is blank. A day already in the ledger is left alone, and
    so is `before` (the run's own date) and anything after it: today's
    picks are recorded by the run itself."""
    have = set(_read(path, PICK_COLUMNS)["slate_date"].astype(str)) if path.exists() else set()
    rows = []
    for slate_path in sorted(predictions.glob("slate_*.csv")):
        day = slate_path.stem.split("_", 1)[1]
        if day < since or day >= before or day in have:
            continue
        slate = pd.read_csv(slate_path)
        slate = slate[slate["run"].isin(["am", "pm"])]
        if slate.empty:
            continue
        first_tip = pd.to_datetime(slate["date"].astype(str) + " " + slate["tip_et"].astype(str)).min()
        for old in ("am", "pm"):
            snap = _snapshot(f"{day}_{old}.json", injuries)
            if snap is None:
                continue
            # Which cron fired those runs is not on file, so they carry no delay.
            start = runs.Start(pd.Timestamp(snap["fetched"]).to_pydatetime(), "seeded", "")
            part = slate.copy()
            if old == "am":
                part = part[part["p_home_am"].notna()].assign(
                    p_home=lambda d: d["p_home_am"], model=lambda d: d["model_am"].fillna(d["model"]))
            else:
                part = part[part["run"] == "pm"]
            new = pick_rows(start, runs.label(start.et, day, first_tip), part, None, f"{day}_{old}.json")
            # An old slate row carries the afternoon run's Elo and market, which a morning pick never saw.
            rows.append(new)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=PICK_COLUMNS)
    _append(path, out, PICK_COLUMNS)
    return out

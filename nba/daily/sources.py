"""Where the daily run gets its data, and how it keeps hindsight out.

1. **SportsDataverse release files**, the same ones the research reads
   (`nba/model/data.py`). They are rebuilt about once a day in the early
   afternoon UTC and can be a day or two behind.
2. **ESPN's public scoreboard and game summaries** fill the gap: any game
   since the release files were built gets its score, box score and shots
   from there, converted to the release files' own columns. Tonight's
   games and tip times come from the same feed.
3. **Injuries.** The official NBA report (in the release files) is the
   source the model was trained on, but the file lags by more than a day.
   A live run therefore reads ESPN's injuries feed and maps it onto the
   report's statuses; every snapshot is saved under data/nba/injuries/ so
   a rerun of that day sees the same thing.

`as_of` then blanks everything dated on or after the run date, so a
backdated run reproduces what that day's run would have produced.
"""

from __future__ import annotations

import json
import re
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nba.daily.config import ELO_FIRST_SEASON, FIRST_FEATURE_SEASON, INJURIES_DIR
from nba.model import data

ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ET = "America/New_York"
STATUS_WORDS = [                      # first match wins, checked against the newest comment
    (r"\b(ruled out|will not play|won't play|will miss|is out|remains out|out for|sidelined|"
     r"will be out|not play)\b", "Out"),
    (r"\bdoubtful\b", "Doubtful"),
    (r"\bquestionable\b", "Questionable"),
    (r"\bprobable\b", "Probable"),
    (r"\b(will play|is available|available to play|cleared to play|will return|expected to play)\b",
     "Available"),
]


def season_of(day: str) -> int:
    """End year of the NBA season a date falls in (seasons start in October)."""
    d = date.fromisoformat(day)
    return d.year + 1 if d.month >= 9 else d.year


def get_json(url: str, timeout: int = 40) -> dict | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "can-tre-beat-vegas nba-daily"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - a missing feed is handled by the freshness gate
        print(f"  ! {url.rsplit('/', 1)[-1][:60]}: {type(exc).__name__}: {exc}")
        return None


# --------------------------------------------------------------------------
# release files
# --------------------------------------------------------------------------
def _concat(tag: str, pattern: str, seasons, cache: Path) -> pd.DataFrame:
    frames = [f for y in seasons if (f := data.fetch(tag, pattern.format(y), cache)) is not None]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_release(cache: Path, season: int) -> dict:
    """Everything the model needs, straight from the release files."""
    feat = list(range(FIRST_FEATURE_SEASON, season + 1))
    return {
        "season": season, "feature_seasons": feat,
        "schedule": data.schedules(range(ELO_FIRST_SEASON, season + 1), cache),
        "box": data.player_boxes(feat, cache),
        "team_box": _concat("espn_nba_team_boxscores", "team_box_{}.parquet", feat, cache),
        "shots": _concat("espn_nba_shots", "shots_{}.parquet", feat, cache),
        "reports": _concat("nba_stats_injury_report", "injury_report_{}.parquet", feat, cache),
        "crosswalk": {y: data.fetch("nba_crosswalk", f"nba_player_crosswalk_{y}.parquet", cache)
                      for y in feat},
        "impact": {y: data.fetch("nba_player_impact", f"nba_player_impact_{y}.parquet", cache)
                   for y in feat},
    }


def refresh_current_season(cache: Path, season: int) -> None:
    """Drop the cached current-season files so the next load downloads
    them again; older seasons never change."""
    for f in cache.glob(f"*_{season}.parquet"):
        f.unlink()


# --------------------------------------------------------------------------
# ESPN top-up
# --------------------------------------------------------------------------
def _pair(stats: dict, key: str) -> tuple[float, float]:
    made, _, att = str(stats.get(key, "")).partition("-")
    try:
        return float(made), float(att)
    except ValueError:
        return np.nan, np.nan


def schedule_rows(scoreboard: dict, season: int) -> list[dict]:
    """Scoreboard events as rows in the release schedule's columns."""
    rows = []
    for e in scoreboard.get("events", []):
        c = e["competitions"][0]
        sides = {t["homeAway"]: t for t in c["competitors"]}
        if "home" not in sides or "away" not in sides:
            continue
        tip = pd.Timestamp(e["date"]).tz_convert(ET)
        done = bool(e["status"]["type"].get("completed"))
        notes = [n.get("headline", "") for n in c.get("notes", [])]
        rows.append({
            "game_id": int(e["id"]), "season": season, "season_type": int(e["season"]["type"]),
            "type_abbreviation": (c.get("type") or {}).get("abbreviation", "STD"),
            "home_id": int(sides["home"]["team"]["id"]), "away_id": int(sides["away"]["team"]["id"]),
            "home_display_name": sides["home"]["team"]["displayName"],
            "away_display_name": sides["away"]["team"]["displayName"],
            "game_date_time": tip, "game_date": tip.date().isoformat(),
            "status_type_completed": done,
            "status_type_name": e["status"]["type"].get("name", ""),
            "home_score": int(float(sides["home"].get("score") or 0)) if done else 0,
            "away_score": int(float(sides["away"].get("score") or 0)) if done else 0,
            "neutral_site": bool(c.get("neutralSite", False)),
            "venue_address_city": ((c.get("venue") or {}).get("address") or {}).get("city"),
            "notes_headline": notes[0] if notes else "",
        })
    return rows


def summary_tables(summary: dict, game_id: int, season: int, game_date: str) -> dict[str, list[dict]]:
    """One game's summary as player box, team box and shot rows in the
    release files' columns (only the ones the model reads)."""
    box, team_box, shots = [], [], []
    scores = {t["team"]["id"]: float(t.get("score") or 0)
              for t in summary["header"]["competitions"][0]["competitors"]}
    for t in summary["boxscore"].get("teams", []):
        s = {x["name"]: x["displayValue"] for x in t.get("statistics", [])}
        fgm, fga = _pair(s, "fieldGoalsMade-fieldGoalsAttempted")
        f3m, f3a = _pair(s, "threePointFieldGoalsMade-threePointFieldGoalsAttempted")
        ftm, fta = _pair(s, "freeThrowsMade-freeThrowsAttempted")
        num = lambda k: float(s[k]) if s.get(k) not in (None, "") else np.nan   # noqa: E731
        team_box.append({
            "game_id": game_id, "season": season, "season_type": 2, "game_date": game_date,
            "team_id": int(t["team"]["id"]), "team_display_name": t["team"]["displayName"],
            "team_home_away": t.get("homeAway"), "team_score": scores.get(t["team"]["id"], np.nan),
            "field_goals_made": fgm, "field_goals_attempted": fga,
            "three_point_field_goals_made": f3m, "three_point_field_goals_attempted": f3a,
            "free_throws_made": ftm, "free_throws_attempted": fta,
            "offensive_rebounds": num("offensiveRebounds"), "defensive_rebounds": num("defensiveRebounds"),
            "turnovers": num("turnovers"), "total_turnovers": num("totalTurnovers"),
        })
    for t in summary["boxscore"].get("players", []):
        for block in t.get("statistics", []):
            keys = block.get("keys", [])
            for a in block.get("athletes", []):
                stats = dict(zip(keys, a.get("stats", [])))
                try:
                    minutes = float(stats.get("minutes", 0) or 0)
                except ValueError:
                    minutes = 0.0
                box.append({
                    "game_id": game_id, "season": season, "season_type": 2, "game_date": game_date,
                    "athlete_id": int(a["athlete"]["id"]),
                    "athlete_display_name": a["athlete"].get("displayName"),
                    "team_id": int(t["team"]["id"]), "team_display_name": t["team"]["displayName"],
                    "minutes": minutes, "did_not_play": bool(a.get("didNotPlay", False)),
                    "starter": bool(a.get("starter", False)),
                })
    for p in summary.get("plays", []):
        if not p.get("shootingPlay") or "team" not in p:
            continue
        xy = p.get("coordinate") or {}
        shots.append({
            "game_id": game_id, "season": season, "team_id": int(p["team"]["id"]),
            "type_text": (p.get("type") or {}).get("text"), "scoring_play": bool(p.get("scoringPlay")),
            "coordinate_x_raw": float(xy["x"]) if "x" in xy else np.nan,
            "coordinate_y_raw": float(xy["y"]) if "y" in xy else np.nan,
        })
    return {"box": box, "team_box": team_box, "shots": shots}


def top_up(raw: dict, run_date: str, fetch=get_json) -> dict:
    """Bring the release tables up to `run_date` from ESPN: every date from
    the last one the release schedule shows a final for, through the run
    date. Returns what was added, for the log and the freshness report."""
    season = raw["season"]
    sched = raw["schedule"]
    cur = sched[(sched["season"] == season) & (sched["season_type"] == 2)]
    done = cur[cur["status_type_completed"].astype(bool)]
    start = (pd.Timestamp(done["game_date_time"].max()).date() if len(done)
             else date.fromisoformat(run_date) - timedelta(days=1))
    start = max(start, date.fromisoformat(run_date) - timedelta(days=14))
    have_box = set(raw["team_box"]["game_id"].astype("int64")) if len(raw["team_box"]) else set()
    added = {"schedule_rows": 0, "finals": 0, "box_scores": 0, "dates": 0, "failed": 0}
    new_rows, tables = [], {"box": [], "team_box": [], "shots": []}
    day = start
    while day <= date.fromisoformat(run_date):
        board = fetch(f"{ESPN}/scoreboard?dates={day.strftime('%Y%m%d')}")
        day += timedelta(days=1)
        if board is None:
            added["failed"] += 1
            continue
        added["dates"] += 1
        for row in schedule_rows(board, season):
            if row["season_type"] != 2:
                continue
            new_rows.append(row)
            if row["status_type_completed"] and row["type_abbreviation"] == "STD":
                added["finals"] += 1
                if row["game_id"] not in have_box:
                    summary = fetch(f"{ESPN}/summary?event={row['game_id']}")
                    if summary is None or "boxscore" not in summary:
                        added["failed"] += 1
                        continue
                    for k, v in summary_tables(summary, row["game_id"], season, row["game_date"]).items():
                        tables[k] += v
                    added["box_scores"] += 1
    if new_rows:
        new = pd.DataFrame(new_rows)
        keep = sched[~sched["game_id"].astype("int64").isin(set(new["game_id"]))]
        old = sched[sched["game_id"].astype("int64").isin(set(new["game_id"]))]
        # a game the release already has final stays as the release has it
        final_before = set(old[old["status_type_completed"].astype(bool)]["game_id"].astype("int64"))
        new = new[~new["game_id"].isin(final_before)]
        keep = pd.concat([keep, old[old["game_id"].astype("int64").isin(final_before)]])
        new["game_date_time"] = pd.to_datetime(new["game_date_time"], utc=True).dt.tz_convert(ET)
        raw["schedule"] = pd.concat([keep, new], ignore_index=True)
        added["schedule_rows"] = len(new)
    for k, rows in tables.items():
        if rows:
            raw[k] = pd.concat([raw[k], pd.DataFrame(rows)], ignore_index=True)
    return added


# --------------------------------------------------------------------------
# injuries
# --------------------------------------------------------------------------
def espn_status(item: dict) -> str:
    """One ESPN injury entry as an official-report status. "Out" and
    suspensions are Out; a day-to-day player takes the word in his newest
    note if it has one (doubtful, questionable, probable, will play) and
    is otherwise Questionable, which is what a game-time decision is."""
    status = str(item.get("status", ""))
    if status in ("Out", "Suspension", "Injured Reserve"):
        return "Out"
    text = f"{item.get('shortComment', '')}".lower()
    for pattern, label in STATUS_WORDS:
        if re.search(pattern, text):
            return label
    return "Questionable"


def espn_injuries(fetch=get_json) -> dict | None:
    """{"fetched": iso time, "teams": {team name: {athlete id: {name, status, espn_status}}}}"""
    feed = fetch(f"{ESPN}/injuries")
    if feed is None or "injuries" not in feed:
        return None
    teams: dict[str, dict] = {}
    for t in feed["injuries"]:
        team = data.team_name(t.get("displayName", ""))
        for item in t.get("injuries", []):
            athlete = item.get("athlete") or {}
            href = next((l.get("href", "") for l in athlete.get("links", []) if "/id/" in l.get("href", "")), "")
            m = re.search(r"/id/(\d+)", href)
            if not m:
                continue
            teams.setdefault(team, {})[m.group(1)] = {
                "name": athlete.get("displayName"), "status": espn_status(item),
                "espn_status": item.get("status"), "updated": item.get("date")}
    return {"fetched": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source": "ESPN injuries feed", "teams": teams}


def snapshot_path(run_date: str, run: str) -> Path:
    return INJURIES_DIR / f"{run_date}_{run}.json"


def save_snapshot(snapshot: dict, run_date: str, run: str) -> None:
    INJURIES_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_path(run_date, run).write_text(json.dumps(snapshot, indent=1), encoding="utf-8")


def load_snapshot(run_date: str, run: str) -> dict | None:
    """The saved snapshot for that run; an afternoon run with none of its
    own does not borrow the morning's."""
    p = snapshot_path(run_date, run)
    return json.loads(p.read_text()) if p.exists() else None


# --------------------------------------------------------------------------
# no hindsight
# --------------------------------------------------------------------------
def et_date(times: pd.Series) -> pd.Series:
    return pd.to_datetime(times, utc=True).dt.tz_convert(ET).dt.tz_localize(None).dt.normalize()


def as_of(raw: dict, run_date: str, report_cutoff: pd.Timestamp | None = None) -> dict:
    """The tables as they stood before any game of `run_date` (US Eastern)
    was played: those games and every later one are unplayed, with no
    score, box score or shots. Injury reports published after
    `report_cutoff` (naive US Eastern) are dropped too."""
    out = dict(raw)
    s = raw["schedule"].copy()
    future = et_date(s["game_date_time"]) >= pd.Timestamp(run_date)
    s.loc[future, "status_type_completed"] = False
    s.loc[future, ["home_score", "away_score"]] = 0
    out["schedule"] = s
    hidden = set(s.loc[future, "game_id"].astype("int64"))
    for key in ("box", "team_box", "shots"):
        t = raw[key]
        out[key] = t[~t["game_id"].astype("int64").isin(hidden)] if len(t) else t
    if report_cutoff is not None and len(raw["reports"]):
        r = raw["reports"]
        out["reports"] = r[pd.to_datetime(r["report_datetime"]) <= report_cutoff]
    return out

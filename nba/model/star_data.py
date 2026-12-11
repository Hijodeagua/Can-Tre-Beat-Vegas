"""Round 5: base tables and the star rows for the star absence sub-model.

One row per star per team game. A team's stars are the three best players
on its roster by rating, the rating being the one dated on or before the
first of the month (``player_value.as_of``), so who counts only changes
when the month or the roster does, never because somebody got hurt.

**Who is on the roster.** There is no dated roster file, so a roster is
rebuilt before every game from three kinds of evidence, each dated before
the game's cut-off (an hour before tip):

* a line in a box score of an earlier game (minutes or a DNP),
* a line on an official injury report published before the cut-off,
* the date in the league roster file's "how acquired" text
  ("Traded from GSW on 02/05/26", "Signed on 07/06/25").

A player belongs to the team of his newest piece of evidence, for as long
as that evidence is no older than the team's game `MEMBER_GAMES` back. A
long-term injury keeps a player on the roster because the team lists him
on every report; a player who leaves drops off as soon as he shows up
anywhere else, or after `MEMBER_GAMES` games of silence.

The target is "logged a minute", from the box score. Nothing in this file
reads a closing line, and nothing dated after the cut-off reaches a row.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import player_pages as pp

from . import data, elo
from . import features as F
from . import forest as FO
from . import history as H
from . import player_value as PV

FIRST, LAST = 1997, 2027
SEASONS = list(range(FIRST, LAST + 1))
MEMBER_FIRST = 2011              # rosters are rebuilt from 2010-11 on (the swing history)
REPORT_FIRST = 2022              # the injury report files start with 2021-22
ROW_FIRST = 2022                 # star rows from 2021-22; that season is warm-up only
ROW_SEASONS = list(range(ROW_FIRST, LAST + 1))
STARS = 3
SEASON_GAMES = 82
MEMBER_GAMES = 10
CUTOFF = pd.Timedelta(minutes=F.REPORT_CUTOFF_MIN)
STATUS_ORDER = {"Out": 0, "Doubtful": 1, "Questionable": 2, "Probable": 3, "Available": 4, "None": 5}
BOX_COLS = ["game_id", "season", "season_type", "athlete_id", "athlete_display_name", "team_id",
            "team_display_name", "minutes", "did_not_play"]
DARKO_DIR = Path(__file__).resolve().parents[2] / "data" / "nba" / "darko"
NATIONAL = ("ESPN", "ABC", "TNT", "NBC", "Prime Video", "Peacock", "NBA TV", "NBCSN", "truTV")
MAJOR = ("ESPN", "ABC", "TNT", "NBC", "Prime Video", "Peacock")


def _read(tag: str, name: str, cache: Path, columns=None):
    return pp.read_parquet(pp.release(data.REPO, tag, name, cache), columns=columns)


# --------------------------------------------------------------------------
# raw files
# --------------------------------------------------------------------------
def load_raw(cache: Path, seasons=SEASONS) -> dict:
    """The release files this round needs, with every team under its
    franchise's current name (as ``history.load_raw`` does)."""
    schedule = data.schedules(seasons, cache)
    names = H.franchise_names(schedule)
    canon = schedule.copy()
    canon["home_display_name"] = pd.to_numeric(schedule["home_id"], errors="coerce").map(names).fillna("not an NBA team")
    canon["away_display_name"] = pd.to_numeric(schedule["away_id"], errors="coerce").map(names).fillna("not an NBA team")
    frames = [f for y in seasons if (f := _read("espn_nba_player_boxscores", f"player_box_{y}.parquet",
                                                 cache, BOX_COLS)) is not None]
    box = pd.concat(frames, ignore_index=True)
    tid = pd.to_numeric(box["team_id"], errors="coerce")
    box = box[tid.isin(names) & box["athlete_id"].notna()].copy()
    box["team_display_name"] = tid[box.index].map(names)
    reports = [r for y in seasons if y >= REPORT_FIRST and (r := _read(
        "nba_stats_injury_report", f"injury_report_{y}.parquet", cache)) is not None]
    return {"schedule": canon, "box": box, "names": names,
            "rosters": {y: _read("nba_stats_rosters", f"rosters_{y}.parquet", cache) for y in seasons},
            "impact": {y: _read("nba_player_impact", f"nba_player_impact_{y}.parquet", cache) for y in seasons},
            "crosswalk": {y: _read("nba_crosswalk", f"nba_player_crosswalk_{y}.parquet", cache)
                          for y in seasons if y >= H.SHOTS_FIRST},
            "reports": pd.concat(reports, ignore_index=True) if reports else pd.DataFrame()}


def hide(raw: dict, game_id: int) -> dict:
    """The raw files as if one game had not been played: no score and no
    box score. For the leak check."""
    out = dict(raw)
    s = raw["schedule"].copy()
    s.loc[s["game_id"].astype("int64") == game_id, "status_type_completed"] = False
    out["schedule"] = s
    out["box"] = raw["box"][raw["box"]["game_id"].astype("int64") != game_id]
    return out


# --------------------------------------------------------------------------
# small tables
# --------------------------------------------------------------------------
def height_inches(text) -> float:
    m = re.match(r"^\s*(\d+)-(\d+)\s*$", str(text))
    return float(int(m.group(1)) * 12 + int(m.group(2))) if m else np.nan


def physicals(raw: dict, ids: dict[int, int]) -> pd.DataFrame:
    """athlete_id, season, height (inches), weight (pounds), position
    (G, F or C: the first letter of the league roster's listing)."""
    rows = []
    for season, r in raw["rosters"].items():
        if r is None:
            continue
        pid = pd.to_numeric(r["player_id"], errors="coerce")
        for p, h, w, pos in zip(pid, r["height"], pd.to_numeric(r["weight"], errors="coerce"), r["position"]):
            if pd.notna(p) and int(p) in ids:
                rows.append((ids[int(p)], season, height_inches(h), w, str(pos)[:1] if pd.notna(pos) else None))
    df = pd.DataFrame(rows, columns=["athlete_id", "season", "height", "weight", "position"])
    return df.drop_duplicates(["athlete_id", "season"], keep="last")


def acquisitions(raw: dict, ids: dict[int, int]) -> pd.DataFrame:
    """athlete_id, team, time: the day a player joined the team whose
    roster file he is in, where the file says ("Signed on", "Traded from
    ... on", "Awarded on Waivers on")."""
    by_nba_id = _nba_team_names(raw)
    rows = []
    for season, r in raw["rosters"].items():
        if r is None or "how_acquired" not in r.columns:
            continue
        pid = pd.to_numeric(r["player_id"], errors="coerce")
        tid = pd.to_numeric(r["team_id"], errors="coerce")
        for p, t, how in zip(pid, tid, r["how_acquired"]):
            m = re.search(r" on (\d\d)/(\d\d)/(\d\d)\s*$", str(how))
            if not m or pd.isna(p) or int(p) not in ids or int(t) not in by_nba_id:
                continue
            if str(how).startswith("Draft Rights"):
                continue                          # the day his rights moved, not the day he joined
            year = 2000 + int(m.group(3)) if int(m.group(3)) < 80 else 1900 + int(m.group(3))
            try:
                when = pd.Timestamp(year=year, month=int(m.group(1)), day=int(m.group(2)))
            except ValueError:
                continue
            rows.append((ids[int(p)], by_nba_id[int(t)], when))
    return pd.DataFrame(rows, columns=["athlete_id", "team", "time"]).drop_duplicates()


NBA_TEAM_IDS = {
    1610612737: "Atlanta Hawks", 1610612738: "Boston Celtics", 1610612751: "Brooklyn Nets",
    1610612766: "Charlotte Hornets", 1610612741: "Chicago Bulls", 1610612739: "Cleveland Cavaliers",
    1610612742: "Dallas Mavericks", 1610612743: "Denver Nuggets", 1610612765: "Detroit Pistons",
    1610612744: "Golden State Warriors", 1610612745: "Houston Rockets", 1610612754: "Indiana Pacers",
    1610612746: "LA Clippers", 1610612747: "Los Angeles Lakers", 1610612763: "Memphis Grizzlies",
    1610612748: "Miami Heat", 1610612749: "Milwaukee Bucks", 1610612750: "Minnesota Timberwolves",
    1610612740: "New Orleans Pelicans", 1610612752: "New York Knicks", 1610612760: "Oklahoma City Thunder",
    1610612753: "Orlando Magic", 1610612755: "Philadelphia 76ers", 1610612756: "Phoenix Suns",
    1610612757: "Portland Trail Blazers", 1610612758: "Sacramento Kings", 1610612759: "San Antonio Spurs",
    1610612761: "Toronto Raptors", 1610612762: "Utah Jazz", 1610612764: "Washington Wizards",
}


def _nba_team_names(raw: dict) -> dict[int, str]:
    return NBA_TEAM_IDS


def national_tv(schedule: pd.DataFrame) -> pd.DataFrame:
    """game_id, national_tv (any national window, NBA TV included) and
    major_tv (ESPN, ABC, TNT, NBC, Prime Video or Peacock). From the
    schedule file's broadcast column, which is set before the game."""
    b = schedule["broadcast"].fillna("").astype(str)
    return pd.DataFrame({
        "game_id": schedule["game_id"].astype("int64"),
        "national_tv": b.map(lambda s: int(any(n in s for n in NATIONAL))),
        "major_tv": b.map(lambda s: int(any(n in s for n in MAJOR)))}).drop_duplicates("game_id")


BODY_PARTS = [
    # (group, keywords): the first group with a keyword in the text wins
    ("illness", ("illness", "flu", "virus", "respiratory", "gastro", "non-covid", "infection", "sick", "migraine")),
    ("head", ("concussion", "head", "face", "facial", "nasal", "nose", "eye", "jaw", "dental", "tooth", "orbital")),
    ("back", ("back", "lumbar", "spine", "sciatic", "neck", "cervical", "thoracic")),
    ("knee", ("knee", "patell", "acl", "mcl", "pcl", "meniscus")),
    ("ankle", ("ankle",)),
    ("foot", ("foot", "toe", "heel", "plantar", "achilles", "navicular", "metatarsal")),
    ("hip", ("hip", "pelvi", "glute", "abdom", "oblique", "core", "rib")),
    ("leg_muscle", ("hamstring", "calf", "quad", "groin", "adductor", "thigh", "soleus", "gastroc")),
    ("lower_leg", ("shin", "tibia", "fibula", "leg")),
    ("hand", ("wrist", "hand", "finger", "thumb")),
    ("arm", ("shoulder", "elbow", "bicep", "tricep", "arm", "pectoral", "clavicle")),
]
PART_NAMES = [name for name, _ in BODY_PARTS] + ["other"]
SEVERE = ("surgery", "repair", "fracture", "tear", "torn", "rupture", "reconstruction", "broken", "stress reaction")
MILD = ("soreness", "management", "contusion", "tightness", "bruise", "spasm", "irritation")
REST = ("rest", "injury management", "load management", "injury maintenance", "injury recovery")


def parse_reason(text) -> tuple[str, str, int, int]:
    """(category, body part, severe flag, mild flag) from a report reason.
    Categories: injury, illness, rest (rest and injury management) and
    other (personal, suspension, G League, not with team, protocols)."""
    t = str(text).lower().strip() if pd.notna(text) else ""
    if not t or t in ("-", "nan", "not yet submitted"):
        return "none", "none", 0, 0
    body = t.split(" - ", 1)[1] if t.startswith("injury/illness") and " - " in t else t
    severe = int(any(k in body for k in SEVERE))
    mild = int(any(k in body for k in MILD))
    part = "other"
    for name, keys in BODY_PARTS:
        if any(k in body for k in keys):
            part = name
            break
    if t == "rest" or any(k in body for k in REST if k != "rest") or re.search(r"\brest\b", body):
        return "rest", ("none" if part in ("other", "illness") else part), severe, mild
    if t.startswith("injury/illness") or t.startswith("return to competition") or t.startswith("concussion"):
        return ("illness" if part == "illness" else "injury"), part, severe, mild
    return "other", "none", 0, 0


# --------------------------------------------------------------------------
# base tables
# --------------------------------------------------------------------------
def team_games(spine: pd.DataFrame, elo_table: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """One row per team per scheduled game (played or not), in order.
    Every counter is built from the team's EARLIER played games."""
    e = spine.merge(elo_table[["game_id", "home_elo", "away_elo"]], on="game_id")
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        sign = 1.0 if side == "home" else -1.0
        part = pd.DataFrame({
            "game_id": e["game_id"], "season": e["season"], "tip": e["tip"], "date": e["date"],
            "team": e[side], "opp": e[other], "side": side, "neutral": e["neutral"], "city": e["city"],
            "played": e["played"].astype(bool),
            "team_margin": sign * (e["home_score"] - e["away_score"]),
            "elo": e[f"{side}_elo"], "opp_elo": e[f"{other}_elo"]})
        s = sched[["game_id", f"{side}_rest", f"{side}_b2b", f"{side}_games_6d", f"{side}_miles"]]
        s.columns = ["game_id", "team_rest", "b2b", "games_6d", "miles_last"]
        sides.append(part.merge(s, on="game_id", how="left"))
    t = pd.concat(sides, ignore_index=True).sort_values(["team", "tip", "game_id"]).reset_index(drop=True)
    done = t["played"].astype(int)
    won = (t["team_margin"] > 0).astype(float).where(t["played"], 0.0)
    t["gno"] = t.groupby("team")["played"].cumsum() - done              # played games before, ever
    t["sgno"] = t.groupby(["team", "season"])["played"].cumsum() - done  # played games before, this season
    t["wins"] = won.groupby([t["team"], t["season"]]).cumsum() - won
    t["win_pct"] = (t["wins"] / t["sgno"]).where(t["sgno"] > 0)
    # A postponed game stays in the schedule file as an unplayed duplicate, so the
    # length of a season is capped at 82 and counted off in played games.
    t["season_games"] = t.groupby(["team", "season"])["game_id"].transform("size").clip(upper=SEASON_GAMES)
    t["sched_no"] = t.groupby(["team", "season"]).cumcount()            # 0-based slot in the schedule
    t["games_left"] = (t["season_games"] - t["sgno"]).clip(lower=1)     # tonight included
    nxt = t.groupby(["team", "season"])["date"].shift(-1)
    t["b2b_first"] = ((nxt - t["date"]).dt.days == 1).astype(int)
    return t


def clean_reports(reports: pd.DataFrame, ids: dict[int, int]) -> pd.DataFrame:
    """Every report line with its team, game date, ESPN athlete id (blank
    for the "no injuries" and "not yet submitted" lines) and parsed reason."""
    if reports.empty:
        return pd.DataFrame(columns=["team", "date", "report_datetime", "athlete_id", "status", "reason"])
    r = pd.DataFrame({
        "team": reports["team"].map(data.team_name),
        "date": pd.to_datetime(reports["game_date"]).dt.normalize(),
        "report_datetime": pd.to_datetime(reports["report_datetime"]),
        "athlete_id": pd.to_numeric(reports["person_id"], errors="coerce").map(ids),
        "status": reports["current_status"], "reason": reports["reason"],
        "has_person": reports["person_id"].notna()})
    r = r[r["team"].isin(data.ARENAS)]
    r["submitted"] = ~r["reason"].fillna("").str.upper().str.contains("NOT YET SUBMITTED")
    return r.reset_index(drop=True)


def build_base(raw: dict, hide_game: int | None = None) -> dict:
    if hide_game is not None:
        raw = hide(raw, hide_game)
    spine = data.build_spine(raw["schedule"])
    spine = spine[spine["season"].isin(SEASONS)].reset_index(drop=True)
    elo_table = elo.run(spine, FO.elo_params())
    sched = F.schedule_features(spine)
    ids = H.player_ids(raw)
    starts = {int(s): g["date"].min() for s, g in spine.groupby("season")}
    sch = raw["schedule"]
    tips = pd.DataFrame({
        "game_id": sch["game_id"].astype("int64"),
        "tip": pd.to_datetime(sch["game_date_time"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None),
        "completed": sch["status_type_completed"].astype(bool)}).drop_duplicates("game_id")
    b = raw["box"]
    box = pd.DataFrame({"game_id": b["game_id"].astype("int64"), "season": b["season"].astype(int),
                        "season_type": b["season_type"].astype(int), "athlete_id": b["athlete_id"].astype(int),
                        "team": b["team_display_name"],
                        "minutes": pd.to_numeric(b["minutes"], errors="coerce").fillna(0.0)})
    box = box.merge(tips, on="game_id")
    box = box[box["completed"]].drop(columns="completed").drop_duplicates(["game_id", "athlete_id"])
    names = (b[["athlete_id", "athlete_display_name"]].dropna().drop_duplicates("athlete_id", keep="last")
             .assign(athlete_id=lambda d: d["athlete_id"].astype(int))
             .rename(columns={"athlete_display_name": "player"}))
    return {"spine": spine, "elo": elo_table, "sched": sched, "ids": ids, "starts": starts,
            "bios": H.bios(raw, ids), "ratings": H.ratings(raw, ids, starts),
            "physical": physicals(raw, ids), "tv": national_tv(sch), "acquired": acquisitions(raw, ids),
            "reports": clean_reports(raw["reports"], ids), "box": box, "names": names,
            "tg": team_games(spine, elo_table, sched)}


# --------------------------------------------------------------------------
# the injury report, per team game
# --------------------------------------------------------------------------
def game_reports(reports: pd.DataFrame, tg: pd.DataFrame,
                 cutoffs: dict[int, pd.Timestamp] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two tables from the report lines.

    `lines`: one row per (game, team, athlete) that the team listed in the
    LAST report published at least an hour before tip (`status`, `reason`)
    or in the last report published on an earlier day (`pd_status`).
    `teams`: one row per (game, team) saying whether such a report exists
    and whether the team had submitted its list in it.

    `cutoffs` (round 6), {game_id: eastern time}, moves the first of the
    two earlier for the games it names: a report published after a game's
    time is not read for it. The default is unchanged."""
    games = tg[["game_id", "team", "date", "tip"]]
    r = reports.merge(games, on=["date", "team"], how="inner")
    cut = r["tip"] - CUTOFF
    if cutoffs is not None:
        # Never later than the hour before tip; a game not named keeps the default.
        cut = pd.to_datetime(r["game_id"].map(cutoffs)).fillna(cut).clip(upper=cut)
    out_lines, out_teams = [], []
    for name, keep in (("final", r["report_datetime"] <= cut),
                       ("pd", r["report_datetime"] < r["date"])):
        c = r[keep]
        newest = c.groupby(["game_id", "team"])["report_datetime"].transform("max")
        c = c[c["report_datetime"] == newest]
        teams = c.groupby(["game_id", "team"]).agg(report_time=("report_datetime", "max"),
                                                    submitted=("submitted", "max")).reset_index()
        teams.columns = ["game_id", "team", f"{name}_time", f"{name}_submitted"]
        out_teams.append(teams)
        lines = c[c["athlete_id"].notna() & c["status"].isin(F.STATUSES)]
        lines = lines.drop_duplicates(["game_id", "team", "athlete_id"], keep="last")
        lines = lines[["game_id", "team", "athlete_id", "status", "reason"]].copy()
        lines["athlete_id"] = lines["athlete_id"].astype(int)
        if name == "pd":
            lines = lines.rename(columns={"status": "pd_status", "reason": "pd_reason"})
        out_lines.append(lines)
    lines = out_lines[0].merge(out_lines[1], on=["game_id", "team", "athlete_id"], how="outer")
    teams = out_teams[0].merge(out_teams[1], on=["game_id", "team"], how="outer")
    return lines, teams


# --------------------------------------------------------------------------
# rosters and stars
# --------------------------------------------------------------------------
def evidence(base: dict, first_season: int = MEMBER_FIRST) -> pd.DataFrame:
    """Every dated sign that a player belongs to a team: athlete_id, team,
    time. Box-score lines count from tip-off, report lines from the time
    the report was published, acquisitions from the day."""
    start = base["starts"].get(first_season - 1, pd.Timestamp("1900-01-01"))
    box = base["box"][base["box"]["tip"] >= start][["athlete_id", "team", "tip"]].rename(columns={"tip": "time"})
    rep = base["reports"]
    rep = rep[rep["athlete_id"].notna()][["athlete_id", "team", "report_datetime"]].rename(
        columns={"report_datetime": "time"})
    rep = rep.assign(athlete_id=rep["athlete_id"].astype(int), day=rep["time"].dt.normalize())
    rep = rep.sort_values("time").drop_duplicates(["athlete_id", "team", "day"]).drop(columns="day")
    acq = base["acquired"][base["acquired"]["time"] >= start]
    e = pd.concat([box, rep, acq], ignore_index=True)
    return e.sort_values("time", kind="stable").reset_index(drop=True)


def members(tg: pd.DataFrame, ev: pd.DataFrame, first_season: int = MEMBER_FIRST,
            window: int = MEMBER_GAMES, cutoffs: dict[int, pd.Timestamp] | None = None) -> pd.DataFrame:
    """One row per (team game, player on the roster): the roster as it
    could be known an hour before tip. `seen` is his newest evidence.

    `cutoffs` (round 6), {game_id: eastern time}, moves a game's cut-off
    earlier than the hour before tip: evidence dated after it does not
    reach that game's roster. Games are still walked in tip order, so a
    cut-off may only ever be earlier than the default, never later."""
    t = tg[tg["season"] >= first_season].sort_values(["tip", "game_id", "team"])
    played = tg[tg["played"]].sort_values(["team", "tip"])
    tips = {team: g["tip"].to_numpy() for team, g in played.groupby("team")}
    ev_time, ev_a, ev_team = ev["time"].to_numpy(), ev["athlete_id"].to_numpy(), ev["team"].to_numpy()
    where: dict[int, str] = {}
    roster: dict[str, dict[int, np.datetime64]] = {}
    i, n = 0, len(ev)
    rows_g, rows_team, rows_a, rows_seen = [], [], [], []
    for game, team, tip, gno in zip(t["game_id"].to_numpy(), t["team"].to_numpy(), t["tip"].to_numpy(),
                                    t["gno"].to_numpy()):
        cut = tip - np.timedelta64(F.REPORT_CUTOFF_MIN, "m")
        if cutoffs is not None and game in cutoffs:
            cut = min(cut, np.datetime64(cutoffs[game]))
        while i < n and ev_time[i] <= cut:
            a, tm = int(ev_a[i]), ev_team[i]
            old = where.get(a)
            if old is not None and old != tm:
                roster[old].pop(a, None)
            where[a] = tm
            roster.setdefault(tm, {})[a] = ev_time[i]
            i += 1
        mine = roster.get(team)
        if not mine:
            continue
        back = tips[team][gno - window] if gno >= window else np.datetime64("1900-01-01")
        stale = [a for a, seen in mine.items() if seen < back]
        for a in stale:
            del mine[a]
            where.pop(a, None)
        for a, seen in mine.items():
            rows_g.append(game); rows_team.append(team); rows_a.append(a); rows_seen.append(seen)
    return pd.DataFrame({"game_id": rows_g, "team": rows_team, "athlete_id": rows_a, "seen": rows_seen})


def star_ratings(base: dict, darko_dir: Path = DARKO_DIR) -> tuple[pd.DataFrame, str]:
    """(ratings, source). Real DARKO if an export is in `data/nba/darko/`;
    otherwise the stand-in of the earlier rounds, last season's box
    plus-minus shrunk for low minutes.

    The stand-in is re-dated here. Earlier rounds date it at opening night,
    and the as-of-the-first-of-the-month rule then hands October games the
    rating from two seasons back. A season's box plus-minus is final the
    day its regular season ends, so that is the date it gets here."""
    files = sorted(darko_dir.glob("*.csv")) if darko_dir.exists() else []
    if files:
        return pd.concat([PV.load_darko(f) for f in files], ignore_index=True), "DARKO"
    spine = base["spine"]
    ends = spine.groupby("season")["date"].max()
    season_of = {start: season for season, start in base["starts"].items()}
    r = base["ratings"].copy()
    measured = r["date"].map(season_of) - 1
    r["date"] = measured.map(ends) + pd.Timedelta(days=1)
    return r.dropna(subset=["date"]), "box plus-minus stand-in"


def minutes_last_season(base: dict) -> pd.DataFrame:
    """athlete_id, season, mpg_prev: his minutes per game in the season
    before `season` (regular season, games he played)."""
    reg = base["box"][(base["box"]["season_type"] == 2) & (base["box"]["minutes"] > 0)]
    per = reg.groupby(["athlete_id", "season"])["minutes"].mean().rename("mpg_prev").reset_index()
    per["season"] += 1
    return per


def rank_stars(mem: pd.DataFrame, tg: pd.DataFrame, ratings: pd.DataFrame, rule: str = "rating",
               minutes: pd.DataFrame | None = None) -> pd.DataFrame:
    """The roster rows with each player's as-of rating and his rank on the
    team that night (1 = best). No rating on file counts as replacement
    level. Ties go to the lower athlete id so the order is stable.

    `rule` "rating" ranks by the rating itself (the brief's rule).
    "impact" ranks by the points the rating says the team loses without
    him: rating above replacement times last season's minutes share."""
    m = mem.merge(tg[["game_id", "team", "season", "date", "tip", "opp", "side", "played"]],
                  on=["game_id", "team"])
    m["month"] = m["date"].dt.to_period("M").dt.to_timestamp()
    dated = PV.as_of(ratings, m["date"])
    m = m.merge(dated, on=["athlete_id", "month"], how="left")
    m["rated"] = m["value"].notna().astype(int)
    m["value"] = m["value"].fillna(PV.REPLACEMENT)
    if minutes is not None:
        m = m.merge(minutes, on=["athlete_id", "season"], how="left")
        m["mpg_prev"] = m["mpg_prev"].fillna(0.0)
    else:
        m["mpg_prev"] = np.nan
    m["impact"] = (m["value"] - PV.REPLACEMENT) * m["mpg_prev"] / 48.0
    key = "value" if rule == "rating" else "impact"
    m = m.sort_values(["game_id", "team", key, "athlete_id"], ascending=[True, True, False, True])
    m["rank"] = m.groupby(["game_id", "team"]).cumcount() + 1
    return m.drop(columns="month").reset_index(drop=True)


def star_rows(base: dict, mem: pd.DataFrame | None = None, first_season: int = ROW_FIRST,
              rule: str = "rating") -> pd.DataFrame:
    """One row per star per team game, with the target `played` (blank for
    a game with no box score)."""
    tg = base["tg"]
    if mem is None:
        mem = members(tg, evidence(base))
    ratings, _ = star_ratings(base)
    ranked = rank_stars(mem[mem["game_id"].isin(set(tg.loc[tg["season"] >= first_season, "game_id"]))],
                        tg, ratings, rule, minutes_last_season(base))
    s = ranked[ranked["rank"] <= STARS].copy()
    reg = base["box"][base["box"]["season_type"] == 2]
    mins = reg[["game_id", "athlete_id", "minutes"]].rename(columns={"minutes": "minutes_played"})
    s = s.merge(mins, on=["game_id", "athlete_id"], how="left")
    has_box = set(reg["game_id"])
    s["played_game"] = s["played"]
    s["played"] = (s["minutes_played"].fillna(0) > 0).astype(float).where(s["played_game"] & s["game_id"].isin(has_box))
    s = s.drop(columns=["minutes_played"])
    return s.sort_values(["tip", "game_id", "team", "rank"]).reset_index(drop=True)

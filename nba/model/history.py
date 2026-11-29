"""Round 3: the long-history build, 1996-97 to today.

Everything still comes from the SportsDataverse release files. How far
back each one reaches (end-year naming, 1997 = 1996-97):

| what                                  | first season |
|---------------------------------------|--------------|
| schedules and scores (ESPN)           | 1997         |
| team and player box scores (ESPN)     | 1997         |
| rosters, birth dates, experience (NBA)| 1997         |
| player impact / box plus-minus        | 1997         |
| shot locations and shot types (ESPN)  | 2002         |
| NBA id <-> ESPN id crosswalk          | 2002 (names matched before that) |

Teams are followed by ESPN franchise id and carry their current name the
whole way (the SuperSonics are the Thunder, the first Charlotte Hornets
are the Pelicans), so Elo and the rolling stats run through a move.
`data.HISTORIC_ARENAS` keeps the travel distances honest.

Nothing here reads an injury report or a betting line.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from . import advanced as A
from . import data, elo
from . import features as F
from . import forest as FO
from . import player_value as PV
from . import shotstats as SS

FIRST, LAST = 1997, 2027
SEASONS = list(range(FIRST, LAST + 1))
SHOTS_FIRST = 2002
WARMUP = 2                      # seasons before the play model's first prediction
MIN_LEAGUE_GAMES = 30           # team-games before a league average is quoted
TEAM_STATS = FO.TEAM_STATS
TAGS = FO.TAGS
SHOT_COLS = ["game_id", "team_id", "type_text", "scoring_play", "coordinate_x_raw", "coordinate_y_raw"]
# Known regular-season game counts (end year). 2013: Boston-Indiana was
# cancelled after the marathon bombing; 2020 stopped in March.
OFFICIAL_GAMES = {**{y: 1189 for y in range(1997, 2005)}, **{y: 1230 for y in range(2005, 2027)},
                  1999: 725, 2012: 990, 2013: 1229, 2020: 1059, 2021: 1080}


# --------------------------------------------------------------------------
# raw files, with every team under its franchise's current name
# --------------------------------------------------------------------------
def franchise_names(schedule: pd.DataFrame) -> dict[int, str]:
    """{ESPN team id: the franchise's most recent name}, NBA teams only."""
    s = schedule[(schedule["season_type"] == 2) & (schedule["type_abbreviation"] == "STD")]
    s = s.assign(tid=pd.to_numeric(s["home_id"], errors="coerce"),
                 name=s["home_display_name"].map(data.team_name)).dropna(subset=["tid"])
    latest = s.sort_values("season").groupby("tid")["name"].last()
    return {int(t): n for t, n in latest.items() if n in data.ARENAS}


def _fetch_all(tag: str, pattern: str, seasons, cache: Path, columns=None) -> pd.DataFrame:
    frames = []
    for y in seasons:
        f = data.fetch(tag, pattern.format(y), cache)
        if f is not None:
            frames.append(f[columns] if columns else f)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns or [])


def load_raw(cache: Path, seasons=SEASONS) -> dict:
    schedule = data.schedules(seasons, cache)
    names = franchise_names(schedule)
    hid = pd.to_numeric(schedule["home_id"], errors="coerce")
    aid = pd.to_numeric(schedule["away_id"], errors="coerce")
    canon = schedule.copy()
    canon["home_display_name"] = hid.map(names).fillna("not an NBA team")
    canon["away_display_name"] = aid.map(names).fillna("not an NBA team")

    box = data.player_boxes(seasons, cache)
    box_all = box.copy()
    tid = pd.to_numeric(box["team_id"], errors="coerce")
    box = box[tid.isin(names)].copy()
    box["team_display_name"] = tid[tid.isin(names)].map(names)

    team_box = _fetch_all("espn_nba_team_boxscores", "team_box_{}.parquet", seasons, cache)
    ttid = pd.to_numeric(team_box["team_id"], errors="coerce")
    team_box = team_box[ttid.isin(names)].copy()
    team_box["team_display_name"] = ttid[ttid.isin(names)].map(names)

    shots = _fetch_all("espn_nba_shots", "shots_{}.parquet",
                       [y for y in seasons if y >= SHOTS_FIRST], cache, SHOT_COLS)
    return {"schedule": canon, "schedule_all": schedule, "box": box, "box_all": box_all,
            "team_box": team_box, "shots": shots, "names": names,
            "rosters": {y: data.fetch("nba_stats_rosters", f"rosters_{y}.parquet", cache) for y in seasons},
            "impact": {y: data.fetch("nba_player_impact", f"nba_player_impact_{y}.parquet", cache)
                       for y in seasons},
            "crosswalk": {y: data.fetch("nba_crosswalk", f"nba_player_crosswalk_{y}.parquet", cache)
                          for y in seasons if y >= SHOTS_FIRST}}


def hide(raw: dict, game_id: int) -> dict:
    """The raw files as if one game had not been played: no score, no box
    score, no shots. For the leak check."""
    out = dict(raw)
    s = raw["schedule"].copy()
    hit = s["game_id"].astype("int64") == game_id
    s.loc[hit, "status_type_completed"] = False
    out["schedule"] = s
    for key in ("box", "team_box", "shots"):
        out[key] = raw[key][raw[key]["game_id"].astype("int64") != game_id]
    return out


# --------------------------------------------------------------------------
# players: one id, a birth date and a first season
# --------------------------------------------------------------------------
def norm_name(name) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s.replace("-", " "))
    return " ".join(w for w in s.split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"})


def player_ids(raw: dict) -> dict[int, int]:
    """{NBA person id: ESPN athlete id}. The crosswalk files where they
    exist (2001-02 on); before that, an exact match on the cleaned name
    within the same season, kept only when the name is unique on both sides."""
    out: dict[int, int] = {}
    for df in raw["crosswalk"].values():
        if df is None:
            continue
        nba = pd.to_numeric(df["nba_player_id"], errors="coerce")
        espn = pd.to_numeric(df["espn_athlete_id"], errors="coerce")
        for n, e in zip(nba, espn):
            if pd.notna(n) and pd.notna(e):
                out.setdefault(int(n), int(e))
    box = raw["box"][raw["box"]["athlete_id"].notna()]
    espn_names = (box.assign(key=box["athlete_display_name"].map(norm_name))
                  .groupby(["season", "key"])["athlete_id"].agg(lambda v: set(v.astype(int))))
    taken = set(out.values())
    for season in sorted(set(raw["rosters"]) | set(raw["impact"])):
        people = []
        r, i = raw["rosters"].get(season), raw["impact"].get(season)
        if r is not None:
            people += list(zip(pd.to_numeric(r["player_id"], errors="coerce"), r["player"]))
        if i is not None:
            people += list(zip(pd.to_numeric(i["player_id"], errors="coerce"), i["player_name"]))
        by_name: dict[str, set[int]] = {}
        for pid, name in people:
            if pd.notna(pid):
                by_name.setdefault(norm_name(name), set()).add(int(pid))
        for key, pids in by_name.items():
            if len(pids) != 1:
                continue
            pid = next(iter(pids))
            hits = espn_names.get((season, key))
            if pid in out or hits is None or len(hits) != 1:
                continue
            athlete = next(iter(hits))
            if athlete not in taken:
                out[pid] = athlete
                taken.add(athlete)
    return out


def bios(raw: dict, ids: dict[int, int]) -> pd.DataFrame:
    """athlete_id, birth (date), rookie_season (end year of his first
    season). Built from every roster file a player appears in, so a player
    missing from one season's end-of-season roster still has both."""
    rows = []
    for season, r in raw["rosters"].items():
        if r is None:
            continue
        pid = pd.to_numeric(r["player_id"], errors="coerce")
        exp = pd.to_numeric(r["exp"].replace("R", 0), errors="coerce")
        birth = pd.to_datetime(r["birth_date"], format="%b %d, %Y", errors="coerce")
        for p, e, b in zip(pid, exp, birth):
            if pd.notna(p) and int(p) in ids:
                rows.append((ids[int(p)], b, season - e if pd.notna(e) else np.nan))
    df = pd.DataFrame(rows, columns=["athlete_id", "birth", "rookie_season"])
    return df.groupby("athlete_id", as_index=False).agg(birth=("birth", "min"),
                                                         rookie_season=("rookie_season", "min"))


def ratings(raw: dict, ids: dict[int, int], season_start: dict[int, pd.Timestamp]) -> pd.DataFrame:
    """The player-value stand-in, as in round 1: season y's box plus-minus,
    shrunk toward replacement for low minutes, dated at the start of
    season y + 1. Columns: athlete_id, date, value."""
    rows = []
    for y, df in raw["impact"].items():
        if df is None or (y + 1) not in season_start:
            continue
        if "season_type" in df.columns:
            df = df[df["season_type"] == "Regular Season"]
        for pid, minutes, bpm in zip(df["player_id"], df["min"], df["bpm"]):
            athlete = ids.get(int(pid))
            if athlete is None or pd.isna(bpm) or pd.isna(minutes):
                continue
            w = minutes / (minutes + PV.SHRINK_MINUTES)
            rows.append((athlete, season_start[y + 1], w * bpm + (1 - w) * PV.REPLACEMENT))
    return pd.DataFrame(rows, columns=["athlete_id", "date", "value"])


def all_stars(raw: dict) -> dict[int, set[int]]:
    """{season: athletes in that season's All-Star game}. The game is
    labelled ALLSTAR in most seasons and hides among the regular-season
    games (with an all-star side as a "team") in others. Seasons with no
    All-Star box score at all (1997 to 2001) are simply absent."""
    s = raw["schedule_all"]
    names = raw["names"]
    odd = (~pd.to_numeric(s["home_id"], errors="coerce").isin(names)
           & s["home_display_name"].astype(str).str.contains("All-Stars|Team ", regex=True))
    games = s[(s["type_abbreviation"] == "ALLSTAR") | odd][["game_id", "season"]].astype("int64")
    box = raw["box_all"]
    rows = box.assign(game_id=box["game_id"].astype("int64")).merge(games, on=["game_id", "season"])
    rows = rows[~rows["team_display_name"].isin(data.NOT_ALL_STARS) & rows["athlete_id"].notna()]
    rows = rows[pd.to_numeric(rows["minutes"], errors="coerce").fillna(0) > 0]
    return {int(season): set(g["athlete_id"].astype(int)) for season, g in rows.groupby("season")}


# --------------------------------------------------------------------------
# team stats and their era-relative versions
# --------------------------------------------------------------------------
def league_average(tg: pd.DataFrame, stats=TEAM_STATS) -> pd.DataFrame:
    """Per (season, date): the league mean of each team-game stat over
    that season's games on EARLIER dates. Blank until the season has
    MIN_LEAGUE_GAMES team-games behind it."""
    t = tg.assign(date=tg["tip"].dt.normalize())
    daily = t.groupby(["season", "date"])[list(stats)].agg(["sum", "count"]).sort_index()
    out = {}
    for s in stats:
        total = daily[(s, "sum")].groupby(level=0).cumsum().groupby(level=0).shift(1)
        n = daily[(s, "count")].groupby(level=0).cumsum().groupby(level=0).shift(1)
        out[s] = (total / n).where(n >= MIN_LEAGUE_GAMES)
    return pd.DataFrame(out).reset_index()


def rel_name(col: str) -> str:
    return col + "_rel"


def add_era_relative(frame: pd.DataFrame, league: pd.DataFrame, stats=TEAM_STATS,
                     tags=TAGS) -> pd.DataFrame:
    """Next to every windowed team stat, the same stat minus the league
    average of that season to date (as of the day before the game)."""
    lg = frame[["season", "date"]].merge(league, on=["season", "date"], how="left")
    new = {}
    for tag in tags:
        for side in ("home", "away"):
            for s in stats:
                col = f"{side}_{s}_{tag}"
                new[rel_name(col)] = frame[col].to_numpy() - lg[s].to_numpy()
        for off, de in (("home", "away"), ("away", "home")):
            new[rel_name(f"m_rtg_{off}_{tag}")] = (new[rel_name(f"{off}_off_rtg_{tag}")]
                                                   + new[rel_name(f"{de}_def_rtg_{tag}")]) / 2
    return pd.concat([frame, pd.DataFrame(new, index=frame.index)], axis=1)


TEAM_REL_F = [rel_name(c) for c in FO.TEAM_F]
RTG_PRODUCTS = [c for c in FO.MATCH_F if c.startswith("m_rtg_")]


def era_relative(cols: list[str]) -> list[str]:
    """Swap every windowed team stat (and the rating matchup built from
    them) for its era-relative version, and add the season."""
    swap = set(FO.TEAM_F) | set(RTG_PRODUCTS)
    out = [rel_name(c) if c in swap else c for c in cols]
    return out + (["season"] if any(c in swap for c in cols) else [])


# --------------------------------------------------------------------------
# the base tables every later step uses
# --------------------------------------------------------------------------
def build_base(raw: dict) -> dict:
    spine = data.build_spine(raw["schedule"])
    spine = spine[spine["season"].isin(SEASONS)].reset_index(drop=True)
    elo_table = elo.run(spine, FO.elo_params())
    sched = F.schedule_features(spine)
    tg = A.team_games(raw["team_box"], raw["shots"], spine).merge(
        SS.team_games(raw["shots"], raw["team_box"], spine), on=["game_id", "team"], how="left")
    tg = tg.merge(spine[["game_id", "season"]], on="game_id")
    windows = A.window_features(tg, spine, tags=TAGS, stats=TEAM_STATS)
    ids = player_ids(raw)
    starts = {int(s): g["date"].min() for s, g in spine.groupby("season")}
    return {"spine": spine, "elo": elo_table, "sched": sched, "team_games": tg, "windows": windows,
            "league": league_average(tg), "ids": ids, "bios": bios(raw, ids),
            "ratings": ratings(raw, ids, starts), "stars": all_stars(raw)}


def assemble(base: dict, team_features: pd.DataFrame, values: pd.DataFrame) -> pd.DataFrame:
    """The modelling frame: one row per regular-season game."""
    frame = (base["spine"].merge(base["elo"], on="game_id").merge(base["sched"], on="game_id")
             .merge(team_features, on="game_id", how="left").merge(values, on="game_id", how="left")
             .merge(base["windows"], on="game_id", how="left"))
    frame = FO.add_matchups(frame)
    frame = add_era_relative(frame, base["league"])
    frame["margin"] = frame["home_score"] - frame["away_score"]
    frame["elo_diff"] = frame["home_elo"] - frame["away_elo"]
    return frame


def audit(raw: dict, base: dict) -> pd.DataFrame:
    """Per season: games in the spine against the official count, and how
    many of them have each kind of data."""
    spine = base["spine"]
    played = spine[spine["played"]]
    box_games = set(raw["box"]["game_id"].astype("int64"))
    tbox_games = set(base["team_games"]["game_id"])
    shot_games = set(raw["shots"]["game_id"].astype("int64"))
    rows = []
    for season, g in played.groupby("season"):
        ids = set(g["game_id"])
        rows.append({"season": int(season), "games": len(g), "official": OFFICIAL_GAMES.get(int(season)),
                     "teams": int(pd.concat([g["home"], g["away"]]).nunique()),
                     "player_box": len(ids & box_games), "team_box": len(ids & tbox_games),
                     "shots": len(ids & shot_games)})
    return pd.DataFrame(rows)

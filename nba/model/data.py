"""
Source files and the game spine for the NBA model.

Everything comes from SportsDataverse release assets
(https://github.com/sportsdataverse/sportsdataverse-data), the same
public files the NBA player page uses, fetched through
`common.player_pages.release` into a local cache:

| what                                   | tag                        | file                         |
|----------------------------------------|----------------------------|------------------------------|
| schedule and final scores (ESPN)       | espn_nba_schedules         | nba_schedule_{Y}.parquet     |
| who played, minutes, DNPs (ESPN)       | espn_nba_player_boxscores  | player_box_{Y}.parquet       |
| official NBA injury report, timestamped| nba_stats_injury_report    | injury_report_{Y}.parquet    |
| years of experience per player (ESPN)  | espn_nba_rosters           | rosters_{Y}.parquet          |
| NBA person id <-> ESPN athlete id      | nba_crosswalk              | nba_player_crosswalk_{Y}     |

`Y` is the year a season ENDS (2026 = 2025-26), which is how the files
are named; this package keeps that convention internally.

The spine is regular season only: ESPN `season_type == 2` and competition
type `STD`. That drops the playoffs and play-in (season types 3 and 5),
the All-Star games (`ALLSTAR`) and the NBA Cup championship (`CC`), which
the league does not count in the standings. Cup group, quarter-final and
semi-final games are ordinary regular-season games and stay in.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import pandas as pd

from common import player_pages as pp

REPO = "sportsdataverse/sportsdataverse-data"
CACHE = Path(tempfile.gettempdir()) / "player-pages" / "nba-model"
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"

# Arena coordinates by ESPN team display name (city-level precision is
# plenty for flight distances).
ARENAS: dict[str, tuple[float, float]] = {
    "Atlanta Hawks": (33.757, -84.396), "Boston Celtics": (42.366, -71.062),
    "Brooklyn Nets": (40.683, -73.975), "Charlotte Hornets": (35.225, -80.839),
    "Chicago Bulls": (41.881, -87.674), "Cleveland Cavaliers": (41.496, -81.688),
    "Dallas Mavericks": (32.790, -96.810), "Denver Nuggets": (39.749, -105.008),
    "Detroit Pistons": (42.341, -83.055), "Golden State Warriors": (37.768, -122.388),
    "Houston Rockets": (29.751, -95.362), "Indiana Pacers": (39.764, -86.156),
    "LA Clippers": (33.945, -118.343), "Los Angeles Lakers": (34.043, -118.267),
    "Memphis Grizzlies": (35.138, -90.051), "Miami Heat": (25.781, -80.187),
    "Milwaukee Bucks": (43.045, -87.917), "Minnesota Timberwolves": (44.979, -93.276),
    "New Orleans Pelicans": (29.949, -90.082), "New York Knicks": (40.751, -73.994),
    "Oklahoma City Thunder": (35.463, -97.515), "Orlando Magic": (28.539, -81.384),
    "Philadelphia 76ers": (39.901, -75.172), "Phoenix Suns": (33.446, -112.071),
    "Portland Trail Blazers": (45.532, -122.667), "Sacramento Kings": (38.580, -121.500),
    "San Antonio Spurs": (29.427, -98.438), "Toronto Raptors": (43.643, -79.379),
    "Utah Jazz": (40.768, -111.901), "Washington Wizards": (38.898, -77.021),
}
# Before 2024-25 the Clippers shared the Lakers' building; the move to
# Inglewood is 10 miles and does not matter for travel.
_TEAM_ALIASES = {"Los Angeles Clippers": "LA Clippers"}
# Neutral-site cities the league has used. A neutral game in a city not
# listed here is placed at the designated home team's arena.
NEUTRAL_CITIES: dict[str, tuple[float, float]] = {
    "London": (51.503, 0.003), "Paris": (48.839, 2.379), "Berlin": (52.506, 13.443),
    "Mexico City": (19.496, -99.175), "Las Vegas": (36.103, -115.178),
    "Abu Dhabi": (24.468, 54.602), "Tokyo": (35.705, 139.752), "Saitama": (35.895, 139.631),
    "Seattle": (47.622, -122.354), "Montreal": (45.496, -73.569),
}


def miles(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance in miles."""
    (la1, lo1), (la2, lo2) = a, b
    p1, p2 = math.radians(la1), math.radians(la2)
    h = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2)
    return 3958.8 * 2 * math.asin(math.sqrt(h))


def team_name(name: str) -> str:
    return _TEAM_ALIASES.get(name, name)


def fetch(tag: str, name: str, cache: Path = CACHE):
    """A release file as a DataFrame, or None when it cannot be had."""
    return pp.read_parquet(pp.release(REPO, tag, name, cache))


def schedules(seasons, cache: Path = CACHE) -> pd.DataFrame:
    frames = [f for y in seasons
              if (f := fetch("espn_nba_schedules", f"nba_schedule_{y}.parquet", cache)) is not None]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def player_boxes(seasons, cache: Path = CACHE) -> pd.DataFrame:
    frames = [f for y in seasons
              if (f := fetch("espn_nba_player_boxscores", f"player_box_{y}.parquet", cache)) is not None]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_spine(schedule: pd.DataFrame) -> pd.DataFrame:
    """One row per regular-season game between two NBA teams, oldest
    first. Unplayed games are kept (scores NaN, `played` False) so the
    schedule features of a future slate can be built the same way."""
    s = schedule[(schedule["season_type"] == 2) & (schedule["type_abbreviation"] == "STD")].copy()
    s["home"] = s["home_display_name"].map(team_name)
    s["away"] = s["away_display_name"].map(team_name)
    s = s[s["home"].isin(ARENAS) & s["away"].isin(ARENAS)]
    tip = pd.to_datetime(s["game_date_time"], utc=True).dt.tz_convert("America/New_York")
    played = s["status_type_completed"].astype(bool)
    out = pd.DataFrame({
        "game_id": s["game_id"].astype("int64"),
        "season": s["season"].astype(int),
        # The US-eastern calendar date and tip time: what "back-to-back"
        # means, and what the injury report's timestamps are in.
        "date": tip.dt.tz_localize(None).dt.normalize(),
        "tip": tip.dt.tz_localize(None),
        "home": s["home"], "away": s["away"],
        "home_score": pd.to_numeric(s["home_score"], errors="coerce").where(played),
        "away_score": pd.to_numeric(s["away_score"], errors="coerce").where(played),
        "neutral": s["neutral_site"].astype(bool),
        "city": s["venue_address_city"],
        "played": played,
    })
    out = out.drop_duplicates("game_id").sort_values(["tip", "game_id"]).reset_index(drop=True)
    out["home_win"] = (out["home_score"] > out["away_score"]).where(out["played"]).astype("float")
    return out


# Where a franchise played before it moved, keyed by its CURRENT name:
# (first season, last season, coordinates), seasons by end year. Only the
# long-history build (nba.model.history) reaches these seasons.
HISTORIC_ARENAS: dict[str, list[tuple[int, int, tuple[float, float]]]] = {
    "Oklahoma City Thunder": [(1900, 2008, (47.622, -122.354))],        # Seattle SuperSonics
    "Memphis Grizzlies": [(1900, 2001, (49.278, -123.109))],            # Vancouver
    "Brooklyn Nets": [(1900, 2010, (40.812, -74.068)),                  # East Rutherford
                      (2011, 2012, (40.734, -74.171))],                 # Newark
    "New Orleans Pelicans": [(1900, 2002, (35.225, -80.839)),           # the first Charlotte Hornets
                             (2006, 2007, (35.463, -97.515))],          # Oklahoma City after Katrina
    "Washington Wizards": [(1900, 1997, (38.906, -76.847))],            # Landover
}


def arena(team: str, season: int | None = None) -> tuple[float, float]:
    """A team's home floor in a given season (end year)."""
    if season is not None:
        for first, last, where in HISTORIC_ARENAS.get(team, ()):
            if first <= season <= last:
                return where
    return ARENAS[team]


def venue(row) -> tuple[float, float]:
    """Where a game was played: the home arena, or the neutral city."""
    if row["neutral"] and row["city"] in NEUTRAL_CITIES:
        return NEUTRAL_CITIES[row["city"]]
    return arena(row["home"], row.get("season") if hasattr(row, "get") else None)


# All-Star weekend teams that are not All-Stars (the Rising Stars winners
# were entered in the 2025 mini-tournament).
NOT_ALL_STARS = {"Team Candace"}


def all_stars(box: pd.DataFrame, schedule: pd.DataFrame) -> dict[int, set[int]]:
    """{season: ESPN athlete ids that appeared in that season's All-Star
    game}. An All-Star who was selected but did not suit up (injury) is
    missed; the box score is the only free machine-readable list."""
    games = schedule[schedule["type_abbreviation"] == "ALLSTAR"][["game_id", "season"]]
    rows = box.merge(games.astype({"game_id": "int64"}), on=["game_id", "season"])
    rows = rows[~rows["team_display_name"].isin(NOT_ALL_STARS) & rows["athlete_id"].notna()]
    return {int(season): set(g["athlete_id"].astype(int)) for season, g in rows.groupby("season")}

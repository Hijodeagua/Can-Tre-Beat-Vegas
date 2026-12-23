"""
Refresh `pitch_xg.csv`: per-match xG, npxG, xPts and PPDA for the five top
flights from PitchAPI (pitchapi.dev), standing in for Understat while it is
down.

Understat has served a maintenance page for every URL since early November
2026, so everything the model reads from it stopped at 2026-11-01. PitchAPI
publishes the same measures from a different xG model, so the values are put
on Understat's scale before anything reads them (`SCALE`, fitted on the 436
matches of 2026-27 both cover). The file keeps PitchAPI's own numbers and
`load_scaled` applies the scale, so refitting never needs a refetch.

- xG and npxG come from the match stats.
- xPts is worked out from the shot list the way Understat does it: each
  shot scores with probability equal to its xG, independently, and the
  resulting win and draw chances are turned into points.
- PPDA keeps its two counts: opponent passes and defensive actions.
- There is no equivalent of Understat's deep completions, so those stay
  where Understat left them.

Understat always wins: `load_scaled` returns only matches played after its
last one, plus the ones it missed on that last day, which it went down
partway through. When the site is back and its rows are fetched, this layer drops
out by itself.

The free key (PITCHAPI_KEY) reads the current and the previous season, up to
15,000 requests a day. A daily run asks for the five fixture lists plus three
requests per match it does not have yet or that was played in the last
`REFRESH_DAYS` days.

    python -m soccer.clubs.data.pitch_xg          # new and recent matches
    python -m soccer.clubs.data.pitch_xg --all    # the whole season again
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from soccer.clubs.data import understat
from soccer.clubs.data.fetch_shots import _results_index, align
from soccer.clubs.data.leagues import season_for_date

BASE = "https://api.pitchapi.dev/v1"
KEY_ENV = "PITCHAPI_KEY"
OUT_CSV = Path(__file__).resolve().parent / "pitch_xg.csv"
# Understat's columns, without the deep completions PitchAPI doesn't have.
COLUMNS = [c for c in understat.COLUMNS if not c.startswith("deep")]

REFRESH_DAYS = 3        # published numbers can be corrected after full time
PAUSE_SECONDS = 0.11    # the free plan allows 600 requests a minute
TRIES = 3

# measure -> (slope, intercept): understat = slope * pitchapi + intercept
SCALE = {
    "xg": (1.04, 0.10),
    "npxg": (1.05, 0.09),
    "xpts": (0.99, 0.02),
    "ppda": (1.24, -1.82),
}

LEAGUES = {
    "epl": "l_4WFCIZ",
    "la_liga": "l_0ErfuF",
    "bundesliga": "l_1Isor4",
    "serie_a": "l_0ALvwF",
    "ligue_1": "l_3FJFUl",
}

# PitchAPI club name -> our canonical name. A name missing here is reported
# by the fetch and its matches are skipped.
ALIASES = {
    "epl": {
        "AFC Bournemouth": "AFC Bournemouth",
        "Arsenal": "Arsenal FC",
        "Aston Villa": "Aston Villa FC",
        "Brentford": "Brentford FC",
        "Brighton & Hove Albion": "Brighton & Hove Albion FC",
        "Chelsea": "Chelsea FC",
        "Coventry City": "Coventry City FC",
        "Crystal Palace": "Crystal Palace FC",
        "Everton": "Everton FC",
        "Fulham": "Fulham FC",
        "Hull City": "Hull City AFC",
        "Ipswich Town": "Ipswich Town FC",
        "Leeds United": "Leeds United FC",
        "Liverpool": "Liverpool FC",
        "Manchester City": "Manchester City FC",
        "Manchester United": "Manchester United FC",
        "Newcastle United": "Newcastle United FC",
        "Nottingham Forest": "Nottingham Forest FC",
        "Sunderland": "Sunderland AFC",
        "Tottenham Hotspur": "Tottenham Hotspur FC",
    },
    "la_liga": {
        "Athletic Club": "Athletic Club",
        "Atlético Madrid": "Club Atlético de Madrid",
        "Barcelona": "FC Barcelona",
        "Celta Vigo": "RC Celta de Vigo",
        "Deportivo A Coruña": "RC Deportivo La Coruña",
        "Deportivo Alavés": "Deportivo Alavés",
        "Elche": "Elche CF",
        "Espanyol": "RCD Espanyol de Barcelona",
        "Getafe": "Getafe CF",
        "Levante": "Levante UD",
        "Málaga": "Málaga CF",
        "Osasuna": "CA Osasuna",
        "Racing Santander": "Real Racing Club de Santander",
        "Rayo Vallecano": "Rayo Vallecano de Madrid",
        "Real Betis": "Real Betis Balompié",
        "Real Madrid": "Real Madrid CF",
        "Real Sociedad": "Real Sociedad de Fútbol",
        "Sevilla": "Sevilla FC",
        "Valencia": "Valencia CF",
        "Villarreal": "Villarreal CF",
    },
    "bundesliga": {
        "1. FC Köln": "1. FC Köln",
        "Augsburg": "FC Augsburg",
        "Bayer Leverkusen": "Bayer 04 Leverkusen",
        "Bayern München": "FC Bayern München",
        "Borussia Dortmund": "Borussia Dortmund",
        "Borussia Mönchengladbach": "Borussia Mönchengladbach",
        "Eintracht Frankfurt": "Eintracht Frankfurt",
        "Elversberg": "SV 07 Elversberg",
        "Freiburg": "SC Freiburg",
        "Hamburger SV": "Hamburger SV",
        "Hoffenheim": "TSG 1899 Hoffenheim",
        "Mainz 05": "1. FSV Mainz 05",
        "Paderborn": "SC Paderborn 07",
        "RB Leipzig": "RB Leipzig",
        "Schalke 04": "FC Schalke 04",
        "Union Berlin": "1. FC Union Berlin",
        "VfB Stuttgart": "VfB Stuttgart",
        "Werder Bremen": "SV Werder Bremen",
    },
    "serie_a": {
        "Atalanta": "Atalanta BC",
        "Bologna": "Bologna FC 1909",
        "Cagliari": "Cagliari Calcio",
        "Como": "Como 1907",
        "Fiorentina": "ACF Fiorentina",
        "Frosinone": "Frosinone Calcio",
        "Genoa": "Genoa CFC",
        "Inter": "FC Internazionale Milano",
        "Juventus": "Juventus FC",
        "Lazio": "SS Lazio",
        "Lecce": "US Lecce",
        "Milan": "AC Milan",
        "Monza": "AC Monza",
        "Napoli": "SSC Napoli",
        "Parma": "Parma Calcio 1913",
        "Roma": "AS Roma",
        "Sassuolo": "US Sassuolo Calcio",
        "Torino": "Torino FC",
        "Udinese": "Udinese Calcio",
        "Venezia": "Venezia FC",
    },
    "ligue_1": {
        "Angers": "Angers SCO",
        "Auxerre": "AJ Auxerre",
        "Brest": "Stade Brestois 29",
        "Le Havre": "Havre AC",
        "Le Mans": "Le Mans FC",
        "Lens": "Racing Club de Lens",
        "Lille": "Lille OSC",
        "Lorient": "FC Lorient",
        "Lyon": "Olympique Lyonnais",
        "Marseille": "Olympique de Marseille",
        "Monaco": "AS Monaco FC",
        "Nice": "OGC Nice",
        "Paris FC": "Paris FC",
        "Paris Saint-Germain": "Paris Saint-Germain FC",
        "Rennes": "Stade Rennais FC 1901",
        "Strasbourg": "RC Strasbourg Alsace",
        "Toulouse": "Toulouse FC",
        "Troyes": "ESTAC Troyes",
    },
}


class Unavailable(Exception):
    """PitchAPI did not answer a request, whatever the reason."""


def _get(path: str, key: str) -> dict:
    """The `data` of one endpoint. Error text never includes the key."""
    problem = ""
    for attempt in range(TRIES):
        time.sleep(PAUSE_SECONDS if attempt == 0 else 5 * attempt)
        try:
            r = requests.get(f"{BASE}{path}", headers={"X-API-KEY": key}, timeout=30)
        except requests.RequestException as e:
            problem = type(e).__name__
            continue
        if r.status_code == 200:
            try:
                return r.json()["data"]
            except (ValueError, KeyError, TypeError):
                raise Unavailable(f"{path}: unexpected response") from None
        problem = f"HTTP {r.status_code}"
        if r.status_code != 429 and r.status_code < 500:
            break
    raise Unavailable(f"{path}: {problem}")


def _goal_chances(shots: list[float]) -> list[float]:
    """P(0 goals), P(1 goal), ... from independent shots."""
    dist = [1.0]
    for p in shots:
        dist = [(dist[i] if i < len(dist) else 0.0) * (1 - p) + (dist[i - 1] * p if i else 0.0)
                for i in range(len(dist) + 1)]
    return dist


def expected_points(home_shots: list[float], away_shots: list[float]) -> tuple[float, float]:
    home, away = _goal_chances(home_shots), _goal_chances(away_shots)
    win = sum(h * a for i, h in enumerate(home) for j, a in enumerate(away) if i > j)
    draw = sum(h * a for h, a in zip(home, away))
    return 3 * win + draw, 3 * (1 - win - draw) + draw


def parse_match(league: str, season: str, match: dict, stats: dict, advanced: dict,
                shots: dict) -> dict | None:
    """One row from a match's three payloads, or None when any part of it
    isn't published yet."""
    items = {i["key"]: i for p in stats.get("periods") or [] if p.get("period") == "All"
             for g in p.get("groups") or [] for i in g.get("items") or []}
    defending = {t["team"]["id"]: t.get("defending") or {} for t in advanced.get("teams") or []}
    taken = [s for p in shots.get("periods") or []
             if "penalt" not in str(p.get("period")).lower() for s in p.get("shots") or []]
    if not taken:
        return None
    aliases = ALIASES[league]
    row = {"league": league, "season": season, "date": match["date"], "match_id": match["id"],
           "home_team": aliases[match["home_team"]["name"]],
           "away_team": aliases[match["away_team"]["name"]],
           "goals_home": match["score_home"], "goals_away": match["score_away"],
           "_score": (match["score_home"], match["score_away"])}
    by_side = {}
    try:
        for side in ("home", "away"):
            team = match[f"{side}_team"]["id"]
            row[f"xg_{side}"] = float(items["expected_goals"][side])
            row[f"npxg_{side}"] = float(items["expected_goals_non_penalty"][side])
            row[f"ppda_att_{side}"] = int(defending[team]["opponent_passes"])
            row[f"ppda_def_{side}"] = int(defending[team]["defensive_actions"])
            by_side[side] = [float(s.get("expected_goals") or 0) for s in taken if s["team_id"] == team]
    except (KeyError, TypeError, ValueError):
        return None
    points = expected_points(by_side["home"], by_side["away"])
    row["xpts_home"], row["xpts_away"] = (round(p, 3) for p in points)
    return row


def load_scaled(path: Path = OUT_CSV, understat_path: Path = understat.OUT_CSV) -> pd.DataFrame:
    """The matches Understat doesn't have from its last day in the same league
    onward, on Understat's scale. Pairings are compared both ways round, so a
    match the two sources orient differently is never used twice. Before that
    day the record is Understat's even where it lacks a match."""
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path)
    if understat_path.exists():
        u = pd.read_csv(understat_path, usecols=["league", "date", "home_team", "away_team"])
        newest = df["league"].map(u.groupby("league")["date"].max()).fillna("")
        have = {(r.league, r.date, frozenset((r.home_team, r.away_team))) for r in u.itertuples()}
        missed = pd.Series([(r.league, r.date, frozenset((r.home_team, r.away_team))) not in have
                            for r in df.itertuples()], index=df.index, dtype=bool)
        df = df[(df["date"] > newest) | ((df["date"] == newest) & missed)].copy()
    for side in ("home", "away"):
        for m in ("xg", "npxg", "xpts"):
            slope, intercept = SCALE[m]
            df[f"{m}_{side}"] = (slope * df[f"{m}_{side}"] + intercept).round(3)
        # The scale is for passes per action, so it lands on the passes.
        slope, intercept = SCALE["ppda"]
        att, actions = df[f"ppda_att_{side}"], df[f"ppda_def_{side}"]
        df[f"ppda_att_{side}"] = (slope * att + intercept * actions).round(2)
    return df.reset_index(drop=True)


def _committed(out: Path) -> list[dict]:
    if not out.exists():
        return []
    with out.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def redate(out: Path, index: dict[tuple, tuple[str, int, int]]) -> int:
    """Move committed rows onto their match's current results.csv date and
    return how many moved. Older rows are not refetched, results.csv still
    corrects dates, and the model joins on the exact date."""
    rows, moved = _committed(out), 0
    for r in rows:
        hit = index.get((r["league"], r["season"], r["home_team"], r["away_team"]))
        if hit and r["date"] != hit[0]:
            r["date"] = hit[0]
            moved += 1
    if moved:
        write(rows, out)
    return moved


def write(rows: list[dict], out: Path = OUT_CSV) -> int:
    """Refetched matches replace the committed ones; the rest stay."""
    fresh = {r["match_id"] for r in rows}
    kept = [r for r in _committed(out) if r["match_id"] not in fresh]
    combined = sorted(kept + rows, key=lambda r: (r["date"], r["league"], r["home_team"]))
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(combined)
    return len(combined)


def fetch_league(league: str, season: str, key: str, skip: set[str]) -> list[dict]:
    """Rows for the finished matches not in `skip`. One match that can't be
    read is reported and left for the next run."""
    years = f"{season[:4]}/{int(season[:4]) + 1}"
    matches = _get(f"/leagues/{LEAGUES[league]}/matches?season={years}", key)["matches"]
    rows = []
    for m in matches:
        if m.get("status") != "finished" or m["id"] in skip:
            continue
        unmapped = {m[s]["name"] for s in ("home_team", "away_team")} - set(ALIASES[league])
        if unmapped:
            print(f"  ! {league}: unmapped name {sorted(unmapped)} - add it to ALIASES")
            continue
        try:
            row = parse_match(league, season, m, *(_get(f"/matches/{m['id']}/{part}", key)
                                                   for part in ("stats", "advanced", "shots")))
        except Unavailable as e:
            print(f"  ! {league} {m['date']}: {e}")
            continue
        if row is None:
            print(f"  ! {league} {m['date']} {m['home_team']['name']}: numbers not published yet")
            continue
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--all", action="store_true", help="refetch the whole season")
    args = ap.parse_args(argv)

    index = _results_index()
    moved = redate(OUT_CSV, index)
    if moved:
        print(f"Moved {moved} committed matches to their corrected date")
    key = os.environ.get(KEY_ENV, "").strip()
    if not key:
        print(f"{KEY_ENV} is not set; keeping the committed numbers.")
        return 1
    today = date.today()
    season = season_for_date(today.isoformat())
    recent = (today - timedelta(days=REFRESH_DAYS)).isoformat()
    skip = set() if args.all else {r["match_id"] for r in _committed(OUT_CSV) if r["date"] < recent}
    print("Fetching match xG, npxG, xPts and PPDA from PitchAPI…")
    all_rows: list[dict] = []
    failed = 0
    for league in LEAGUES:
        try:
            rows = fetch_league(league, season, key, skip)
        except Unavailable as e:
            print(f"  ! {league} {season}: {e}; keeping committed rows")
            failed += 1
            continue
        rows, unknown, mismatched = align(rows, index)
        print(f"  + {league} {season}: {len(rows)} new or refreshed matches "
              f"({unknown} not in results.csv, {mismatched} score mismatch)")
        all_rows.extend(rows)
    if all_rows:
        print(f"Wrote {write(all_rows)} rows to {OUT_CSV}")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)

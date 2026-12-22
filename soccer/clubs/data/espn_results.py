"""
Refresh `espn_results.csv`: final scores from ESPN's public scoreboard for
the five top flights and the Championship.

Why a third results source: openfootball, the fixture backbone of
`results.csv`, stopped updating 2026-27 scores on 2026-09-20, Understat has
served a maintenance page since early November 2026, and
football-data.co.uk, the one source left, can run a whole round behind
(on 2026-12-21 it had nothing after 2026-12-14). ESPN posts a score at full
time. `results_overlay.py` applies it last, so it only fills what the
others have not, and cross-checks the rest.

What is written:

* Finished matches only, by ESPN's own status (`espn_players._FINAL`). A
  live, scheduled, postponed or abandoned match is never a row.
* The date is the match's local date. ESPN's times are UTC.
* Club names go through the explicit table below. A name it does not know
  is reported and the match skipped. Nothing is matched by similarity.

Same best-effort contract as every fetcher here: a league whose request
fails, or comes back empty, keeps its committed rows. New clubs arrive each
August; the run prints any name the table is missing.

NETWORK NOTE: site.api.espn.com is blocked by the sandbox proxy used for
development, so this only runs for real from the Actions job.

    python -m soccer.clubs.data.espn_results
    python -m soccer.clubs.data.espn_results --leagues epl championship
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from soccer.clubs.data.espn_players import _FINAL, API, _get
from soccer.clubs.data.espn_players import LEAGUES as PLAYER_LEAGUES
from soccer.clubs.data.fd_results import COLUMNS
from soccer.clubs.data.leagues import canonical, season_for_date

DATA_DIR = Path(__file__).resolve().parent
OUT_CSV = DATA_DIR / "espn_results.csv"

# our league key -> ESPN league slug
LEAGUES = {
    **{k: PLAYER_LEAGUES[k] for k in ("epl", "la_liga", "bundesliga", "serie_a", "ligue_1")},
    "championship": "eng.2",
}

TIMEZONES = {
    "epl": "Europe/London", "championship": "Europe/London",
    "la_liga": "Europe/Madrid", "bundesliga": "Europe/Berlin",
    "serie_a": "Europe/Rome", "ligue_1": "Europe/Paris",
}

# ESPN display name -> canonical name.
_ENGLAND = {
    "AFC Bournemouth": "AFC Bournemouth",
    "Arsenal": "Arsenal FC",
    "Aston Villa": "Aston Villa FC",
    "Birmingham City": "Birmingham City FC",
    "Blackburn Rovers": "Blackburn Rovers FC",
    "Bolton Wanderers": "Bolton Wanderers FC",
    "Brentford": "Brentford FC",
    "Brighton & Hove Albion": "Brighton & Hove Albion FC",
    "Bristol City": "Bristol City FC",
    "Burnley": "Burnley FC",
    "Cardiff City": "Cardiff City FC",
    "Charlton Athletic": "Charlton Athletic FC",
    "Chelsea": "Chelsea FC",
    "Coventry City": "Coventry City FC",
    "Crystal Palace": "Crystal Palace FC",
    "Derby County": "Derby County FC",
    "Everton": "Everton FC",
    "Fulham": "Fulham FC",
    "Hull City": "Hull City AFC",
    "Ipswich Town": "Ipswich Town FC",
    "Leeds United": "Leeds United FC",
    "Lincoln City": "Lincoln City FC",
    "Liverpool": "Liverpool FC",
    "Manchester City": "Manchester City FC",
    "Manchester United": "Manchester United FC",
    "Middlesbrough": "Middlesbrough FC",
    "Millwall": "Millwall FC",
    "Newcastle United": "Newcastle United FC",
    "Norwich City": "Norwich City FC",
    "Nottingham Forest": "Nottingham Forest FC",
    "Portsmouth": "Portsmouth FC",
    "Preston North End": "Preston North End FC",
    "Queens Park Rangers": "Queens Park Rangers FC",
    "Sheffield United": "Sheffield United FC",
    "Southampton": "Southampton FC",
    "Stoke City": "Stoke City FC",
    "Sunderland": "Sunderland AFC",
    "Swansea City": "Swansea City AFC",
    "Tottenham Hotspur": "Tottenham Hotspur FC",
    "Watford": "Watford FC",
    "West Bromwich Albion": "West Bromwich Albion FC",
    "West Ham United": "West Ham United FC",
    "Wolverhampton Wanderers": "Wolverhampton Wanderers FC",
    "Wrexham": "Wrexham AFC",
}
ESPN_ALIASES: dict[str, dict[str, str]] = {
    # One table for both English divisions, so promotion needs no edit.
    "epl": _ENGLAND,
    "championship": _ENGLAND,
    "la_liga": {
        "Alavés": "Deportivo Alavés",
        "Athletic Club": "Athletic Club",
        "Atlético Madrid": "Club Atlético de Madrid",
        "Barcelona": "FC Barcelona",
        "Celta Vigo": "RC Celta de Vigo",
        "Deportivo": "RC Deportivo La Coruña",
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
        "1. FC Union Berlin": "1. FC Union Berlin",
        "Bayer Leverkusen": "Bayer 04 Leverkusen",
        "Bayern Munich": "FC Bayern München",
        "Borussia Dortmund": "Borussia Dortmund",
        "Borussia Mönchengladbach": "Borussia Mönchengladbach",
        "Eintracht Frankfurt": "Eintracht Frankfurt",
        "FC Augsburg": "FC Augsburg",
        "FC Cologne": "1. FC Köln",
        "Hamburg SV": "Hamburger SV",
        "Mainz": "1. FSV Mainz 05",
        "RB Leipzig": "RB Leipzig",
        "SC Freiburg": "SC Freiburg",
        "SC Paderborn 07": "SC Paderborn 07",
        "SV Elversberg": "SV 07 Elversberg",
        "Schalke 04": "FC Schalke 04",
        "TSG Hoffenheim": "TSG 1899 Hoffenheim",
        "VfB Stuttgart": "VfB Stuttgart",
        "Werder Bremen": "SV Werder Bremen",
    },
    "serie_a": {
        "AC Milan": "AC Milan",
        "AS Roma": "AS Roma",
        "Atalanta": "Atalanta BC",
        "Bologna": "Bologna FC 1909",
        "Cagliari": "Cagliari Calcio",
        "Como": "Como 1907",
        "Fiorentina": "ACF Fiorentina",
        "Frosinone": "Frosinone Calcio",
        "Genoa": "Genoa CFC",
        "Internazionale": "FC Internazionale Milano",
        "Juventus": "Juventus FC",
        "Lazio": "SS Lazio",
        "Lecce": "US Lecce",
        "Monza": "AC Monza",
        "Napoli": "SSC Napoli",
        "Parma": "Parma Calcio 1913",
        "Sassuolo": "US Sassuolo Calcio",
        "Torino": "Torino FC",
        "Udinese": "Udinese Calcio",
        "Venezia": "Venezia FC",
    },
    "ligue_1": {
        "AJ Auxerre": "AJ Auxerre",
        "AS Monaco": "AS Monaco FC",
        "Angers": "Angers SCO",
        "Brest": "Stade Brestois 29",
        "Le Havre AC": "Havre AC",
        "Le Mans": "Le Mans FC",
        "Lens": "Racing Club de Lens",
        "Lille": "Lille OSC",
        "Lorient": "FC Lorient",
        "Lyon": "Olympique Lyonnais",
        "Marseille": "Olympique de Marseille",
        "Nice": "OGC Nice",
        "Paris FC": "Paris FC",
        "Paris Saint-Germain": "Paris Saint-Germain FC",
        "Stade Rennais": "Stade Rennais FC 1901",
        "Strasbourg": "RC Strasbourg Alsace",
        "Toulouse": "Toulouse FC",
        "Troyes": "ESTAC Troyes",
    },
}


def local_date(utc: str, league: str) -> str:
    """"2026-08-21T23:30Z" -> the calendar date where the match is played."""
    kickoff = datetime.fromisoformat(utc.replace("Z", "+00:00"))
    return kickoff.astimezone(ZoneInfo(TIMEZONES[league])).date().isoformat()


def parse_scoreboard(board: dict, league: str, season: str) -> tuple[list[dict], set[str]]:
    """Final-score rows for one season from one scoreboard payload, plus
    the club names the alias table does not know."""
    aliases = ESPN_ALIASES[league]
    rows, unknown = [], set()
    for e in board.get("events") or []:
        if (e.get("season") or {}).get("year") != int(season[:4]):
            continue
        comp = (e.get("competitions") or [{}])[0]
        if ((comp.get("status") or {}).get("type") or {}).get("name") not in _FINAL:
            continue
        sides = {c.get("homeAway"): c for c in comp.get("competitors") or []}
        names = [str(((sides.get(s) or {}).get("team") or {}).get("displayName") or "").strip()
                 for s in ("home", "away")]
        missing = [n or "(blank)" for n in names if n not in aliases]
        if missing:
            unknown.update(missing)
            continue
        try:
            home_score, away_score = (int(sides[s]["score"]) for s in ("home", "away"))
            day = local_date(e["date"], league)
        except (KeyError, TypeError, ValueError):
            continue    # called final before the score is in: next run has it
        rows.append({
            "league": league, "season": season, "date": day,
            "home_team": canonical(league, aliases[names[0]]),
            "away_team": canonical(league, aliases[names[1]]),
            "home_score": home_score, "away_score": away_score,
        })
    return rows, unknown


def fetch_league(league: str, season: str, session: requests.Session,
                 today: date) -> tuple[list[dict], set[str]]:
    """One league-season. The scoreboard takes a calendar year, so a season
    is two requests; if either fails the league raises and is not written,
    rather than losing half its rows."""
    rows, unknown = [], set()
    start = int(season[:4])
    for year in (start, start + 1):
        if year > today.year:
            continue
        board = _get(session, f"{API}/{LEAGUES[league]}/scoreboard", dates=year, limit=1000)
        found, names = parse_scoreboard(board, league, season)
        rows.extend(found)
        unknown |= names
    return rows, unknown


def read_committed(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def merge(new_rows: list[dict], committed: list[dict]) -> list[dict]:
    """Committed rows with refetched league-seasons replaced wholesale."""
    refetched = {(r["league"], r["season"]) for r in new_rows}
    combined = [r for r in committed if (r["league"], r["season"]) not in refetched]
    combined += [{k: str(v) for k, v in r.items()} for r in new_rows]
    combined.sort(key=lambda r: (r["date"], r["league"], r["home_team"]))
    return combined


def main(argv: list[str] | None = None, out: Path = OUT_CSV) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leagues", nargs="*", default=list(LEAGUES), choices=list(LEAGUES))
    args = ap.parse_args(argv)

    today = date.today()
    season = season_for_date(today.isoformat())
    committed = read_committed(out)
    print("Fetching finals from ESPN…")
    all_rows: list[dict] = []
    with requests.Session() as session:
        for league in args.leagues:
            try:
                rows, unknown = fetch_league(league, season, session, today)
            except RuntimeError as exc:
                print(f"  ! {league} {season}: {exc}; keeping committed rows")
                continue
            for name in sorted(unknown):
                print(f"  ! {league}: unmapped name {name!r}, its matches are skipped - "
                      f"add it to ESPN_ALIASES")
            have = sum(1 for r in committed if (r["league"], r["season"]) == (league, season))
            if len(rows) < have:
                # A season only gains finals, so this is a short response.
                print(f"  ! {league} {season}: {len(rows)} finals served, {have} already "
                      f"committed; keeping committed rows")
                continue
            newest = max((r["date"] for r in rows), default="-")
            print(f"  + {league} {season}: {len(rows)} finals (newest {newest})")
            all_rows.extend(rows)
    if not all_rows:
        print(f"Nothing fetched; keeping the committed {out.name} untouched.")
        return 1
    combined = merge(all_rows, committed)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(combined)
    print(f"Wrote {len(combined)} rows to {out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)

"""
Refresh `ucl_league_phase.csv`: this season's Champions League league
phase, every fixture played or not, from Wikipedia.

Why Wikipedia: the repo's UEFA source (openfootball/champions-league, see
`fetch_uefa.py`) is a results log that stops at the 2025-26 final and
publishes nothing for the season in progress, and the forecast needs
exactly what it lacks — the remaining fixtures. The league-phase article
carries all 144 matches as structured `Football box` templates from the
day the fixture list is announced, with scores filled in as they are
played, so one page is both the fixture list and the results.

What is parsed is the template fields, never rendered prose: `date` from
its `{{Start date|Y|M|D}}`, each side from its wiki link and the
three-letter association code beside it, and `score` when it is a
`H–A` pair. A box with a blank score is an unplayed fixture and is kept
as one. Team names are written exactly as the article displays them
("Bayern Munich"); mapping them onto the model's club names is
`data/ucl.py`'s job, where an unknown name is an error rather than a
guess.

The parse is checked against the format before anything is written: 36
clubs, 8 matches each, 4 at home and 4 away. An article that fails that
(mid-edit, vandalised, or a format change) leaves the committed CSV
untouched.

    python -m soccer.clubs.data.fetch_ucl [--season 2026-27]
"""

from __future__ import annotations

import argparse
import collections
import csv
import re
import sys
from pathlib import Path

import requests

from soccer.clubs.data import ucl

DATA_DIR = Path(__file__).resolve().parent
OUT_CSV = DATA_DIR / "ucl_league_phase.csv"
RAW_URL = "https://en.wikipedia.org/w/index.php"
# Wikipedia asks automated clients to identify themselves.
USER_AGENT = "club-elo-forecast/1.0 (league-phase fixtures; python-requests)"

COLUMNS = ["season", "matchday", "date", "home_team", "home_country",
           "away_team", "away_country", "home_score", "away_score"]

_BOX = re.compile(r"\{\{#invoke:Football box\|main(.*?)\n\}\}", re.S)
_MATCHDAY = re.compile(r"^===\s*Matchday (\d+)\s*===\s*$", re.M)
_DATE = re.compile(r"\{\{Start date\|(\d{4})\|(\d{1,2})\|(\d{1,2})")
_LINK = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")
_COUNTRY = re.compile(r"fbaicon\|([A-Z]{3})")
# Editors separate the two numbers with an en dash, a hyphen or a minus
# sign, and all three appear within one article.
_SCORE = re.compile(r"^(\d+)\s*[–—−-]\s*(\d+)")


def article_title(season: str) -> str:
    """'2026-27' -> the article's title, which uses an en dash."""
    return f"{season.replace('-', '–')} UEFA Champions League league phase"


def _field(box: str, name: str) -> str:
    m = re.search(rf"^\|{name}\s*=[ \t]*(.*)$", box, re.M)
    return m.group(1).strip() if m else ""


def _team(raw: str) -> tuple[str, str]:
    link, country = _LINK.search(raw), _COUNTRY.search(raw)
    if not link or not country:
        raise ValueError(f"cannot read a team out of {raw!r}")
    return (link.group(2) or link.group(1)).strip(), country.group(1)


def parse(wikitext: str, season: str) -> list[dict]:
    """Every league-phase match in the article, in page order."""
    marks = [(m.start(), int(m.group(1))) for m in _MATCHDAY.finditer(wikitext)]
    rows = []
    for box in _BOX.finditer(wikitext):
        matchday = max((md for pos, md in marks if pos < box.start()), default=0)
        body = box.group(1)
        date = _DATE.search(_field(body, "date"))
        if not date or not matchday:
            raise ValueError("a match box has no date or sits outside a matchday")
        home, home_c = _team(_field(body, "team1"))
        away, away_c = _team(_field(body, "team2"))
        score = _SCORE.match(_field(body, "score"))
        rows.append({
            "season": season,
            "matchday": matchday,
            "date": f"{int(date.group(1)):04d}-{int(date.group(2)):02d}-{int(date.group(3)):02d}",
            "home_team": home, "home_country": home_c,
            "away_team": away, "away_country": away_c,
            "home_score": score.group(1) if score else "",
            "away_score": score.group(2) if score else "",
        })
    return rows


def problems(rows: list[dict]) -> list[str]:
    """Ways the parsed fixture list fails to be a league phase."""
    out = []
    home = collections.Counter(r["home_team"] for r in rows)
    away = collections.Counter(r["away_team"] for r in rows)
    clubs = set(home) | set(away)
    if len(clubs) != ucl.CLUBS:
        out.append(f"{len(clubs)} clubs, expected {ucl.CLUBS}")
    half = ucl.MATCHES_PER_CLUB // 2
    for c in sorted(clubs):
        if home[c] != half or away[c] != half:
            out.append(f"{c}: {home[c]} home and {away[c]} away, expected {half} each")
    if len(rows) != ucl.CLUBS * ucl.MATCHES_PER_CLUB // 2:
        out.append(f"{len(rows)} matches, expected {ucl.CLUBS * ucl.MATCHES_PER_CLUB // 2}")
    return out


def fetch(season: str) -> list[dict]:
    resp = requests.get(RAW_URL, params={"title": article_title(season), "action": "raw"},
                        headers={"User-Agent": USER_AGENT}, timeout=30)
    resp.raise_for_status()
    return parse(resp.text, season)


def write(rows: list[dict], path: Path = OUT_CSV) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--season", default=ucl.SEASON)
    args = ap.parse_args()
    try:
        rows = fetch(args.season)
    except (requests.RequestException, ValueError) as exc:
        print(f"! Champions League fetch failed ({exc}); keeping the committed file")
        sys.exit(1)
    bad = problems(rows)
    if bad:
        print("! parsed fixture list is not a league phase; keeping the committed file:")
        for b in bad:
            print(f"    - {b}")
        sys.exit(1)
    write(rows)
    played = sum(1 for r in rows if r["home_score"] != "")
    print(f"Wrote {len(rows)} league-phase matches ({played} played) to {OUT_CSV}")


if __name__ == "__main__":
    main()

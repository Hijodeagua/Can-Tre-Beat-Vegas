"""
Team logo addresses and short names for the /ratings page, from ESPN's public
team lists, matched to the names our ratings use.

    python -m data_jobs.export_team_logos     # writes web/app/lib/teamLogos.json

Run it when leagues change teams (each summer). A team it cannot match is
printed and left out; the page then draws its initials. The images stay on
ESPN's servers, so nothing here copies a logo.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "web" / "public" / "data"
OUT = REPO_ROOT / "web" / "app" / "lib" / "teamLogos.json"
URL = "https://site.api.espn.com/apis/site/v2/sports/{}/teams?limit=1000"
SOCCER = {"epl": "eng.1", "la_liga": "esp.1", "bundesliga": "ger.1", "serie_a": "ita.1", "ligue_1": "fra.1", "mls": "usa.1"}
FILLER = {"fc", "cf", "afc", "ac", "sc", "ssc", "ss", "as", "us", "acf", "ca", "cd", "ud", "rc", "rcd", "sv", "tsg", "vfb", "ogc",
          "club", "de", "calcio", "osc", "sco", "estac", "bc", "city", "town", "balompie", "futbol", "the", "la"}
# Our name: ESPN's id, where the words do not match.
SAME = {"Deportivo Alavés": "96",
        "RCD Espanyol de Barcelona": "88",
        "Hamburger SV": "127",
        "1. FC Köln": "122",
        "Olympique Lyonnais": "167",
        "Stade Brestois 29": "6997",
        "Los Angeles FC": "18966"}


def words(name: str) -> set[str]:
    plain = unicodedata.normalize("NFKD", name.replace("’", "'").replace("ʻ", "'")).encode("ascii", "ignore").decode().lower()
    return {w for w in re.findall(r"[a-z]+", plain.replace("'", "")) if len(w) > 1}


def match(ours: str, teams: list[dict]) -> dict | None:
    """The team sharing the most of the words that matter, if it is the only one."""
    if ours in SAME:
        return next((t for t in teams if t["id"] == SAME[ours]), None)
    mine, scored = words(ours), []
    for t in teams:
        for label in (t["displayName"], t["shortDisplayName"], t["location"]):
            theirs = words(label)
            core = (mine & theirs) - FILLER
            if core:
                scored.append((len(core) - len((mine ^ theirs) - FILLER) * 0.4 - len(mine ^ theirs) * 0.01, t["id"], t))
    scored.sort(key=lambda s: -s[0])
    if not scored or any(s[1] != scored[0][1] and s[0] == scored[0][0] for s in scored[1:]):
        return None
    return scored[0][2]


def fetch(path: str) -> list[dict]:
    r = requests.get(URL.format(path), timeout=60)
    r.raise_for_status()
    return [t["team"] for t in r.json()["sports"][0]["leagues"][0]["teams"] if t["team"].get("logos")]


def entry(t: dict) -> dict:
    return {"abbr": t["abbreviation"], "logo": t["logos"][0]["href"], "espn": t["displayName"]}


def main() -> int:
    read = lambda s: json.loads((DATA / s / "latest.json").read_text())
    out: dict[str, dict] = {}
    soccer = read("soccer")["ratings"]
    jobs = [(f"soccer/{code}", "soccer", [c["team"] for c in soccer[k]["clubs"]]) for k, code in SOCCER.items() if k in soccer]
    jobs.append(("football/college-football", "cfb", [t["team"] for t in read("cfb")["ratings"]]))
    jobs.append(("basketball/nba", "nba", [t["team"] for t in read("nba")["ratings"]]))
    jobs.append(("football/nfl", "nfl", [t["name"] for t in read("nfl")["ratings"]]))
    jobs.append(("baseball/mlb", "mlb", [t["name"] for t in read("mlb")["futures"]]))
    for path, sport, names in jobs:
        teams, used = fetch(path), {}
        for n in names:
            # College names are the school: an exact location beats shared words.
            t = next((t for t in teams if t["location"] == n or t["displayName"] == n), None) or match(n, teams)
            if t is None or t["id"] in used:
                print(f"{path}: no sure match for {n}" + (f" (also {used[t['id']]})" if t else ""))
                continue
            used[t["id"]] = n
            out.setdefault(sport, {})[n] = entry(t)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=0, sort_keys=True) + "\n")
    print(f"wrote {OUT}: " + ", ".join(f"{s} {len(v)}" for s, v in out.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

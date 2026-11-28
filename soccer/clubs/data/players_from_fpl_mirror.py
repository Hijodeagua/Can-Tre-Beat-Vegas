"""
Premier League player seasons from the vaastav/Fantasy-Premier-League
mirror, for when Understat's own endpoint is unreachable.

Since ~1 Nov 2026 `understat.com/getLeagueData` answers non-browser
clients with its error page, so `understat_players.py` gets nothing.
This module fills `web/public/data/soccer/players/` from a local
checkout of https://github.com/vaastav/Fantasy-Premier-League instead,
through the same `write_season` / `write_index` so the page reads the
files unchanged.

Two sources, by season:

* 2021-22 .. 2023-24 - `data/<season>/understat/<Name>_<understat id>.csv`.
  Each is one player's Understat match log (every league, every season),
  so rows are filtered to the season and to Premier League fixtures and
  summed. Ids are Understat ids, the same as `understat_players.py`
  writes, so these files are interchangeable with a real Understat pull.
  Cards are not in the match log and stay null.
* 2024-25 onward - FPL totals (`players_raw.csv`, Opta xG/xA) plus
  appearances from `gws/merged_gw.csv`. FPL has no shots, key passes,
  npxG or xGChain/xGBuildup; those stay null and the page shows "—".
  Ids are `fpl<code>` (FPL's cross-season player code).

Opta and Understat xG are different models, so compare players within a
season, not a 2024-25 Understat number against a 2026-27 Opta one.

    python -m soccer.clubs.data.players_from_fpl_mirror /path/to/Fantasy-Premier-League
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from soccer.clubs.data import understat_players as up

# 2024-25 is in the mirror too, but its match logs stop on 6 Apr 2025
# (~GW31), so that season comes from FPL instead.
UNDERSTAT_SEASONS = (2021, 2022, 2023)
LEAGUE = "epl"

# Understat match-log role -> the letter its league table uses.
_ROLE_LETTER = {
    "GK": "GK",
    "DC": "D", "DL": "D", "DR": "D",
    "DMC": "M", "DML": "M", "DMR": "M",
    "MC": "M", "ML": "M", "MR": "M",
    "AMC": "M", "AML": "M", "AMR": "M",
    "FW": "F", "FWL": "F", "FWR": "F",
    "Sub": "S",
}
_FPL_POS = {"1": "GK", "2": "D", "3": "M", "4": "F"}


def season_dir(season: int) -> str:
    return f"{season}-{(season + 1) % 100:02d}"


def _f(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


# --------------------------------------------------------------------------
# Understat match logs (2021-22 .. 2024-25)
# --------------------------------------------------------------------------

def _match_logs(root: Path) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """Every understat match row across all season folders, keyed by
    player id and de-duplicated on match id (a player's log appears in
    each season folder he played in)."""
    logs: dict[str, dict[str, dict]] = defaultdict(dict)
    names: dict[str, str] = {}
    for s in UNDERSTAT_SEASONS:
        folder = root / "data" / season_dir(s) / "understat"
        for path in folder.glob("*_*.csv"):
            stem, _, pid = path.stem.rpartition("_")
            if not pid.isdigit():
                continue                      # understat_<Team>.csv etc.
            names[pid] = stem.replace("_", " ")
            with path.open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    logs[pid][row["id"]] = row
    return {pid: list(rows.values()) for pid, rows in logs.items()}, names


def _epl_teams(logs: dict[str, list[dict]], season: int) -> set[str]:
    """Clubs in the Premier League that season. The logs also hold other
    leagues' fixtures (players who moved in or out), but league fixtures
    never cross leagues, so the clubs connected to Arsenal by that
    season's fixtures are exactly the Premier League."""
    adj: dict[str, set[str]] = defaultdict(set)
    for rows in logs.values():
        for r in rows:
            if r["season"] == str(season):
                adj[r["h_team"]].add(r["a_team"])
                adj[r["a_team"]].add(r["h_team"])
    teams, todo = set(), ["Arsenal"]
    while todo:
        t = todo.pop()
        if t not in teams:
            teams.add(t)
            todo.extend(adj[t] - teams)
    if len(teams) != 20:
        raise SystemExit(f"{season}: expected 20 EPL clubs, found {len(teams)}: {sorted(teams)}")
    return teams


def _clubs(logs, season: int, teams: set[str]) -> dict[tuple[str, str], str]:
    """(player id, match id) -> the club he played for.

    A player with one club all season is easy: it is the club in every
    one of his games. Those players anchor each match. Everyone else (a
    January signing, or Palmer, who played once for City at Burnley before
    joining Chelsea) is placed by the match lineup: Understat numbers the
    home side's players (starters, then subs) in one run of roster ids and
    the away side's in the next run, so anything below the first anchored
    away player's id is home."""
    games = {pid: [r for r in rows if r["season"] == str(season)
                   and r["h_team"] in teams and r["a_team"] in teams]
             for pid, rows in logs.items()}
    club: dict[tuple[str, str], str] = {}
    lineup: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for pid, ms in games.items():
        if len(ms) < 2:
            continue
        common = set.intersection(*({r["h_team"], r["a_team"]} for r in ms))
        if len(common) == 1:
            team = common.pop()
            for r in ms:
                club[(pid, r["id"])] = team
                lineup[r["id"]].append((int(r["roster_id"]), team))
    for pid, ms in games.items():
        for r in ms:
            if (pid, r["id"]) in club:
                continue
            away_ids = [rid for rid, team in lineup.get(r["id"], []) if team == r["a_team"]]
            if away_ids:
                home = int(r["roster_id"]) < min(away_ids)
                club[(pid, r["id"])] = r["h_team"] if home else r["a_team"]
    return club


def understat_rows(logs, names, season: int) -> list[dict]:
    teams = _epl_teams(logs, season)
    club = _clubs(logs, season, teams)
    out = []
    for pid, rows in logs.items():
        ms = [r for r in rows if r["season"] == str(season)
              and r["h_team"] in teams and r["a_team"] in teams
              and _f(r["time"]) > 0]
        if not ms:
            continue
        clubs: list[str] = []
        for r in sorted(ms, key=lambda r: r["date"]):
            c = club.get((pid, r["id"]))
            if c and c not in clubs:
                clubs.append(c)
        roles = Counter(_ROLE_LETTER.get(r["position"], "S") for r in ms)
        pos = " ".join(k for k, _ in roles.most_common())
        tot = lambda k: sum(_f(r[k]) for r in ms)
        out.append({
            "id": pid, "name": names[pid], "team": ", ".join(clubs),
            "league": LEAGUE, "pos": pos, "group": up.position_group(pos),
            "games": len(ms), "min": int(tot("time")),
            "goals": int(tot("goals")), "assists": int(tot("assists")),
            "shots": int(tot("shots")), "key_passes": int(tot("key_passes")),
            "xg": round(tot("xG"), 3), "xa": round(tot("xA"), 3),
            "npg": int(tot("npg")), "npxg": round(tot("npxG"), 3),
            "xgchain": round(tot("xGChain"), 3), "xgbuildup": round(tot("xGBuildup"), 3),
            "yellow": None, "red": None,
        })
    out.sort(key=lambda r: (-r["min"], r["name"]))
    return out


# --------------------------------------------------------------------------
# FPL / Opta totals (2025-26 onward)
# --------------------------------------------------------------------------

def fpl_rows(root: Path, season: int) -> list[dict]:
    base = root / "data" / season_dir(season)
    with (base / "teams.csv").open(encoding="utf-8") as fh:
        team_name = {r["id"]: r["name"] for r in csv.DictReader(fh)}
    apps: Counter = Counter()
    gw_file = base / "gws" / "merged_gw.csv"
    if gw_file.exists():
        with gw_file.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if _f(r["minutes"]) > 0:
                    apps[r["element"]] += 1
    out = []
    with (base / "players_raw.csv").open(encoding="utf-8") as fh:
        for p in csv.DictReader(fh):
            minutes = int(_f(p["minutes"]))
            if minutes <= 0:
                continue
            pos = _FPL_POS.get(p["element_type"])
            if pos is None:                      # managers (element_type 5)
                continue
            name = f"{p['first_name']} {p['second_name']}".strip()
            out.append({
                "id": f"fpl{p['code']}", "name": name,
                "team": team_name.get(p["team"], ""),
                "league": LEAGUE, "pos": pos, "group": up.position_group(pos),
                "games": apps.get(p["id"]) or None, "min": minutes,
                "goals": int(_f(p["goals_scored"])), "assists": int(_f(p["assists"])),
                "shots": None, "key_passes": None,
                "xg": round(_f(p["expected_goals"]), 3),
                "xa": round(_f(p["expected_assists"]), 3),
                "npg": None, "npxg": None, "xgchain": None, "xgbuildup": None,
                "yellow": int(_f(p["yellow_cards"])), "red": int(_f(p["red_cards"])),
            })
    out.sort(key=lambda r: (-r["min"], r["name"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mirror", type=Path, help="checkout of vaastav/Fantasy-Premier-League")
    ap.add_argument("--out-dir", type=Path, default=up.OUT_DIR)
    args = ap.parse_args()

    logs, names = _match_logs(args.mirror)
    for season in UNDERSTAT_SEASONS:
        rows = understat_rows(logs, names, season)
        n = up.write_season(season, {LEAGUE: rows}, args.out_dir)
        print(f"  {season_dir(season)} (Understat match logs): {n} players")

    season = UNDERSTAT_SEASONS[-1] + 1
    while (args.mirror / "data" / season_dir(season) / "players_raw.csv").exists():
        rows = fpl_rows(args.mirror, season)
        n = up.write_season(season, {LEAGUE: rows}, args.out_dir)
        print(f"  {season_dir(season)} (FPL / Opta): {n} players")
        season += 1

    index = up.write_index(
        args.out_dir,
        source="Understat (2021-24) and FPL/Opta (2024-) via vaastav/Fantasy-Premier-League")
    print(f"index: {len(index['seasons'])} season file(s) in {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

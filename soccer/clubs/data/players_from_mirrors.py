"""
Player seasons for /soccer/compare from public GitHub mirrors, for when
Understat's own endpoint is unreachable.

Since ~1 Nov 2026 `understat.com/getLeagueData` answers non-browser
clients with its error page, so `understat_players.py` gets nothing.
This module fills `web/public/data/soccer/players/` from local checkouts
of three public repos instead, through the same `write_season` /
`write_index`, so the page reads the files unchanged.

* Top 5 leagues, 2014-15 .. 2025-26  - `--footyseasons`
  ade-olu/footyseasons, `backend/football.db`, table
  `understat_player_stats`: Understat's own player-season lines (every
  column this page uses, cards included), ids are Understat ids. These
  files are interchangeable with a real `understat_players.py` pull.
* Premier League, current season     - `--pl-catalogue`
  oladeeayo/pl-catalogue, `data/<season>/players.csv`: Opta season
  totals (shots, chances created, xG, npxG, xA, cards). No
  xGChain/xGBuildup. Opta's xG is a different model from Understat's, so
  compare inside the season, not against an earlier Understat number.
  "Key passes" here is Opta's chances created.
* MLS, 2013 .. now (regular season)  - `--asa`
  gavinhughes11/Hughes-Soccer-Analytics-Engine, `data/player_xgoals_mls_
  <year>_regular.parquet`: American Soccer Analysis xGoals tables.
  Assists are primary assists only (ASA does not count secondary ones);
  no appearances, npxG, chains or cards. A traded player's clubs are
  listed most minutes first, not in date order.

MLS runs on the calendar year. Year Y is stored in the file for season Y
(next to the European Y-(Y+1) season) under league "mls"; the page keeps
MLS out of the "top 5 leagues" pool and labels it by its year.

Nothing here has the other four leagues' current season: no public
mirror carried it when this was written. `understat_players.py` fills
it in (same file, other leagues' rows kept) once Understat answers.

    python -m soccer.clubs.data.players_from_mirrors \\
        --footyseasons /path/footyseasons \\
        --pl-catalogue /path/pl-catalogue \\
        --asa /path/Hughes-Soccer-Analytics-Engine
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

from soccer.clubs.data import understat_players as up

SOURCE = ("Understat via ade-olu/footyseasons (top 5 leagues to 2025-26), "
          "Opta via oladeeayo/pl-catalogue (Premier League 2026-27), "
          "American Soccer Analysis (MLS)")

# football-data.org competition code -> our league key
_FD_LEAGUE = {"PL": "epl", "PD": "la_liga", "BL1": "bundesliga", "SA": "serie_a", "FL1": "ligue_1"}
_FPL_POS = {"GKP": "GK", "DEF": "D", "MID": "M", "FWD": "F"}
_ASA_GROUP = {"GK": "GK", "CB": "DF", "FB": "DF", "DM": "MF", "CM": "MF", "AM": "MF",
              "W": "FW", "ST": "FW"}


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f            # NaN


def _int(v) -> int | None:
    f = _num(v)
    return None if f is None else int(round(f))


def _r3(v) -> float | None:
    f = _num(v)
    return None if f is None else round(f, 3)


def _sorted(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda r: (-r["min"], r["name"]))


# --------------------------------------------------------------------------
# Top 5 leagues: Understat player-season lines (footyseasons)
# --------------------------------------------------------------------------

def understat_seasons(root: Path) -> dict[int, dict[str, list[dict]]]:
    """{season start year: {league key: rows}} for every league-season in
    the footyseasons database."""
    db = sqlite3.connect(f"file:{root / 'backend' / 'football.db'}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    clubs: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for r in db.execute(
            "SELECT pc.player_stats_id AS sid, pc.last_match_date AS d, "
            "       COALESCE(c.display_name, c.short_name, c.name) AS club "
            "FROM understat_player_clubs pc JOIN clubs c USING (club_id)"):
        clubs[r["sid"]].append((r["d"] or "", r["club"]))
    out: dict[int, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in db.execute(
            "SELECT u.*, s.start_year, l.code FROM understat_player_stats u "
            "JOIN seasons s USING (season_id) JOIN leagues l USING (league_id)"):
        league = _FD_LEAGUE.get(r["code"])
        minutes = _int(r["minutes"]) or 0
        if league is None or minutes <= 0:
            continue
        pos = (r["position"] or "").strip()
        out[r["start_year"]][league].append({
            "id": str(r["understat_player_id"]), "name": r["player_name"].strip(),
            # a mid-season mover's clubs in the order he played for them
            "team": ", ".join(club for _, club in sorted(clubs[r["id"]])),
            "league": league, "pos": pos, "group": up.position_group(pos),
            "games": _int(r["games"]), "min": minutes,
            "goals": _int(r["goals"]), "assists": _int(r["assists"]),
            "shots": _int(r["shots"]), "key_passes": _int(r["key_passes"]),
            "xg": _r3(r["xg"]), "xa": _r3(r["xa"]),
            "npg": _int(r["non_penalty_goals"]), "npxg": _r3(r["npxg"]),
            "xgchain": _r3(r["xg_chain"]), "xgbuildup": _r3(r["xg_buildup"]),
            "yellow": _int(r["yellow_cards"]), "red": _int(r["red_cards"]),
        })
    db.close()
    return {y: {k: _sorted(v) for k, v in leagues.items()} for y, leagues in out.items()}


# --------------------------------------------------------------------------
# Premier League, current season: Opta totals (pl-catalogue)
# --------------------------------------------------------------------------

def pl_catalogue_seasons(root: Path, after: int) -> dict[int, list[dict]]:
    """{season start year: epl rows} for each `data/<YYYY-YY>/players.csv`
    later than `after` (the last season Understat already covers)."""
    out = {}
    for path in sorted((root / "data").glob("[0-9][0-9][0-9][0-9]-[0-9][0-9]/players.csv")):
        season = int(path.parent.name[:4])
        if season <= after:
            continue
        rows, seen = [], set()
        with path.open(encoding="utf-8") as fh:
            for p in csv.DictReader(fh):
                minutes = _int(p.get("opta_mins_played")) or _int(p.get("season_minutes")) or 0
                pos = _FPL_POS.get(p.get("position", ""))
                if minutes <= 0 or pos is None:
                    continue
                understat_id = _int(p.get("key_understat"))
                pid = str(understat_id) if understat_id else f"fpl{p['code']}"
                if pid in seen:
                    pid = f"fpl{p['code']}"
                seen.add(pid)
                first = lambda *keys: next(
                    (v for v in (_num(p.get(k)) for k in keys) if v is not None), None)
                name = (p.get("known_name") or p.get("tm_name") or p.get("full_name")
                        or f"{p.get('first_name', '')} {p.get('second_name', '')}").strip()
                rows.append({
                    "id": pid, "name": name, "team": (p.get("team") or "").strip(),
                    "league": "epl", "pos": pos, "group": up.position_group(pos),
                    "games": _int(p.get("opta_apps")), "min": minutes,
                    "goals": _int(first("opta_goals", "season_goals")),
                    "assists": _int(first("opta_assists", "season_assists")),
                    "shots": _int(p.get("opta_shots")),
                    "key_passes": _int(p.get("opta_chances_created")),
                    "xg": _r3(first("opta_xg", "season_xg")),
                    "xa": _r3(first("opta_xa", "season_xa")),
                    "npg": _int(p.get("opta_np_goals")), "npxg": _r3(p.get("opta_np_xg")),
                    "xgchain": None, "xgbuildup": None,
                    "yellow": _int(p.get("opta_yellows")), "red": _int(p.get("opta_reds")),
                })
        if rows:
            out[season] = _sorted(rows)
    return out


# --------------------------------------------------------------------------
# MLS: American Soccer Analysis xGoals tables (Hughes engine cache)
# --------------------------------------------------------------------------

def mls_seasons(root: Path) -> dict[int, list[dict]]:
    """{calendar year: mls rows}, regular season only. ASA has one line
    per player per club, so a traded player's lines are summed."""
    import pandas as pd

    out = {}
    for path in sorted((root / "data").glob("player_xgoals_mls_[0-9][0-9][0-9][0-9]_regular.parquet")):
        year = int(path.stem.split("_")[3])
        df = pd.read_parquet(path)
        rows = []
        for pid, g in df.groupby("player_id", sort=False):
            g = g.sort_values("minutes_played", ascending=False)
            minutes = int(g["minutes_played"].sum())
            if minutes <= 0:
                continue
            main = g.iloc[0]
            pos = str(main["general_position"] or "")
            rows.append({
                "id": f"asa{pid}", "name": str(main["player_name"]).strip(),
                "team": ", ".join(dict.fromkeys(str(t) for t in g["team_name"])),
                "league": "mls", "pos": pos, "group": _ASA_GROUP.get(pos),
                "games": None, "min": minutes,
                "goals": int(g["goals"].sum()), "assists": int(g["primary_assists"].sum()),
                "shots": int(g["shots"].sum()), "key_passes": int(g["key_passes"].sum()),
                "xg": round(float(g["xgoals"].sum()), 3),
                "xa": round(float(g["xassists"].sum()), 3),
                "npg": None, "npxg": None, "xgchain": None, "xgbuildup": None,
                "yellow": None, "red": None,
            })
        if rows:
            out[year] = _sorted(rows)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--footyseasons", type=Path, help="checkout of ade-olu/footyseasons")
    ap.add_argument("--pl-catalogue", type=Path, help="checkout of oladeeayo/pl-catalogue")
    ap.add_argument("--asa", type=Path,
                    help="checkout of gavinhughes11/Hughes-Soccer-Analytics-Engine")
    ap.add_argument("--out-dir", type=Path, default=up.OUT_DIR)
    args = ap.parse_args()
    if not (args.footyseasons or args.pl_catalogue or args.asa):
        ap.error("give at least one source")

    by_season: dict[int, dict[str, list[dict]]] = defaultdict(dict)
    last_understat = 0
    if args.footyseasons:
        for season, leagues in understat_seasons(args.footyseasons).items():
            by_season[season].update(leagues)
        last_understat = max(by_season)
    if args.pl_catalogue:
        for season, rows in pl_catalogue_seasons(args.pl_catalogue, last_understat).items():
            by_season[season]["epl"] = rows
    if args.asa:
        for season, rows in mls_seasons(args.asa).items():
            by_season[season]["mls"] = rows

    for season in sorted(by_season):
        total = up.write_season(season, by_season[season], args.out_dir)
        parts = ", ".join(f"{k} {len(v)}" for k, v in by_season[season].items())
        print(f"  {up.u.season_label(season)}: {total} rows ({parts})")
    index = up.write_index(args.out_dir, source=SOURCE)
    print(f"index: {len(index['seasons'])} season file(s) in {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

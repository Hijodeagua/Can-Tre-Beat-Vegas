"""
Player seasons for /players/soccer from public GitHub mirrors, for when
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
  Superseded: `asa_players.py` asks ASA's own API, runs daily and fills
  appearances, npxG, passing and goals added, which this cache does not
  have. Kept for a day the API is down; it leaves those columns as the
  last API run wrote them.

Defending, pressing and goalkeeping (Understat has none of it):

* Top 5, 2016-17 .. 2025-26 - tackles, interceptions, clearances, blocks,
  recoveries, saves, goals conceded and goals prevented from the same
  footyseasons database (`fotmob_player_stats`, FotMob's Opta numbers).
  It only carries the players that project matched to FotMob - roughly
  the 300-350 with the most minutes per league - so squad players are
  blank. Goals prevented starts in 2019-20.
* Top 5, 2017-18 .. 2021-22 - pressures (all, successful, final third)
  from `--worldfootballr` (JaseZiv/worldfootballR_data,
  `data/fb_big5_advanced_statsbomb/big5_player_defense.rds`): FBref's
  StatsBomb-era tables. Nobody has published player pressures since
  FBref moved to Opta in October 2022. FBref has no Understat ids, so
  players are matched by name inside the league-season (then by minutes
  for the leftovers); the few that match nothing stay blank. Needs
  `pip install pyreadr`.
* Premier League, current season - the same Opta columns from pl-catalogue.
* MLS - keepers only: saves, goals conceded, and goals prevented as ASA's
  xG faced minus goals conceded.

MLS runs on the calendar year. Year Y is stored in the file for season Y
(next to the European Y-(Y+1) season) under league "mls"; the page keeps
MLS out of the "top 5 leagues" pool and labels it by its year.

Nothing here has the other four leagues' current season: no public
mirror carries it. `espn_players.py` builds those rows from ESPN box
scores (no xG) and `understat_players.py` replaces them once Understat
answers again.

    python -m soccer.clubs.data.players_from_mirrors \\
        --footyseasons /path/footyseasons \\
        --pl-catalogue /path/pl-catalogue \\
        --asa /path/Hughes-Soccer-Analytics-Engine \\
        --worldfootballr /path/worldfootballR_data
"""

from __future__ import annotations

import argparse
import csv
import re
import sqlite3
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

from soccer.clubs.data import understat_players as up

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
    fotmob = {(r["season_id"], r["understat_player_id"]): r
              for r in db.execute("SELECT * FROM fotmob_player_stats")}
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
        fm = fotmob.get((r["season_id"], r["understat_player_id"]))
        if fm:
            row = out[r["start_year"]][league][-1]
            for ours, theirs in (("tackles", "tackles"), ("interceptions", "interceptions"),
                                 ("clearances", "clearances"), ("blocks", "blocks"),
                                 ("recoveries", "recoveries")):
                row[ours] = _int(fm[theirs])
            if fm["saves"] is not None:              # keepers only
                row["saves"] = _int(fm["saves"])
                row["ga"] = _int(fm["goals_conceded"])
                row["goals_prevented"] = _r3(fm["goals_prevented"])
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
                    "tackles": _int(p.get("opta_tackles")),
                    "interceptions": _int(p.get("opta_interceptions")),
                    "clearances": _int(p.get("opta_clearances")),
                    "blocks": _int(p.get("opta_blocks")),
                    "recoveries": _int(p.get("opta_recoveries")),
                    "sot": _int(p.get("opta_shots_on_target")),
                    "fouls": _int(first("opta_fouls_commited", "fbref_fouls")),
                    "fouled": _int(p.get("fbref_fouled")),
                    "passes": _int(p.get("opta_passes")),
                    "pass_cmp": _int(p.get("opta_successful_passes")),
                })
                if pos == "GK":
                    rows[-1].update({
                        "saves": _int(p.get("opta_saves_made")),
                        "ga": _int(p.get("opta_goals_conceded")),
                        "goals_prevented": _r3(p.get("opta_goals_prevented")),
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
        keepers = {}
        gk_path = path.with_name(path.name.replace("player_xgoals", "goalkeeper_xgoals"))
        if gk_path.exists():
            gk = pd.read_parquet(gk_path).groupby("player_id")[
                ["saves", "goals_conceded", "goals_minus_xgoals_gk"]].sum()
            keepers = gk.to_dict("index")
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
                "min": minutes,
                "goals": int(g["goals"].sum()), "assists": int(g["primary_assists"].sum()),
                "shots": int(g["shots"].sum()), "key_passes": int(g["key_passes"].sum()),
                "xg": round(float(g["xgoals"].sum()), 3),
                "xa": round(float(g["xassists"].sum()), 3),
            })
            k = keepers.get(pid)
            if k:
                rows[-1].update({"saves": int(k["saves"]), "ga": int(k["goals_conceded"]),
                                 "goals_prevented": round(-float(k["goals_minus_xgoals_gk"]), 3)})
        if rows:
            out[year] = _sorted(rows)
    return out


# --------------------------------------------------------------------------
# Pressures: FBref's StatsBomb-era tables (worldfootballR_data)
# --------------------------------------------------------------------------

_FBREF_COMP = {"Premier League": "epl", "La Liga": "la_liga", "Bundesliga": "bundesliga",
               "Serie A": "serie_a", "Ligue 1": "ligue_1"}
_FOLD_EXTRA = str.maketrans({"ø": "o", "đ": "d", "ł": "l", "ß": "ss", "æ": "ae", "ı": "i",
                             "ð": "d", "þ": "th"})


def _fold(name: str) -> str:
    s = unicodedata.normalize("NFD", name.lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).translate(_FOLD_EXTRA)
    return re.sub(r"[^a-z ]", "", s.replace("-", " ")).strip()


def add_pressures(root: Path, by_season: dict[int, dict[str, list[dict]]]) -> dict[int, float]:
    """Write pressures onto the Understat rows already in `by_season`.
    Returns {season: share of FBref minutes that found a player}."""
    import pyreadr

    path = root / "data" / "fb_big5_advanced_statsbomb" / "big5_player_defense.rds"
    df = pyreadr.read_r(str(path))[None]
    # The StatsBomb snapshot ends in Aug 2022: 2022-23 is a few weeks only.
    df = df[(df["Season_End_Year"] >= 2018) & (df["Season_End_Year"] <= 2022)]
    df = df.groupby(["Season_End_Year", "Comp", "Player", "Born"], dropna=False).agg(
        nineties=("Mins_Per_90", "sum"), press=("Press_Pressures", "sum"),
        won=("Succ_Pressures", "sum"), att3=("Att 3rd_Pressures", "sum")).reset_index()
    matched: dict[int, float] = {}
    for (end_year, comp), g in df.groupby(["Season_End_Year", "Comp"]):
        season, league = int(end_year) - 1, _FBREF_COMP.get(comp)
        rows = by_season.get(season, {}).get(league)
        if not rows:
            continue
        by_name: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_name[_fold(r["name"])].append(r)
        taken: set[int] = set()
        left = []

        def give(row: dict, f) -> None:
            row["pressures"], row["pressures_won"] = int(f.press), int(f.won)
            row["pressures_att3"] = int(f.att3)
            taken.add(id(row))

        total = hit = 0.0
        for f in g.itertuples():
            minutes = f.nineties * 90
            if minutes < 1:
                continue
            total += minutes
            same = [r for r in by_name.get(_fold(f.Player), []) if id(r) not in taken]
            if same:
                give(min(same, key=lambda r: abs(r["min"] - minutes)), f)
                hit += minutes
            else:
                left.append(f)
        # Leftovers ("Jonny Castro" vs "Jonny"): the one unclaimed player in
        # the league with near-identical minutes who shares a name word.
        for f in left:
            minutes = f.nineties * 90
            words = set(_fold(f.Player).split())
            near = [r for r in rows if id(r) not in taken
                    and abs(r["min"] - minutes) <= max(15, 0.02 * minutes)
                    and words & set(_fold(r["name"]).split())]
            if len(near) == 1:
                give(near[0], f)
                hit += minutes
        key = season
        matched[key] = matched.get(key, 0.0) + hit
        matched[-key - 1] = matched.get(-key - 1, 0.0) + total
    return {s: matched[s] / matched[-s - 1] for s in matched if s >= 0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--footyseasons", type=Path, help="checkout of ade-olu/footyseasons")
    ap.add_argument("--pl-catalogue", type=Path, help="checkout of oladeeayo/pl-catalogue")
    ap.add_argument("--asa", type=Path,
                    help="checkout of gavinhughes11/Hughes-Soccer-Analytics-Engine")
    ap.add_argument("--worldfootballr", type=Path,
                    help="checkout of JaseZiv/worldfootballR_data (pressures; needs --footyseasons)")
    ap.add_argument("--out-dir", type=Path, default=up.OUT_DIR)
    args = ap.parse_args()
    if not (args.footyseasons or args.pl_catalogue or args.asa):
        ap.error("give at least one source")

    by_season: dict[int, dict[str, list[dict]]] = defaultdict(dict)
    sources: dict[int, dict[str, str]] = defaultdict(dict)
    last_understat = 0
    if args.footyseasons:
        for season, leagues in understat_seasons(args.footyseasons).items():
            by_season[season].update(leagues)
            sources[season].update({league: "understat" for league in leagues})
        last_understat = max(by_season)
    if args.worldfootballr and args.footyseasons:
        for season, share in sorted(add_pressures(args.worldfootballr, by_season).items()):
            print(f"  pressures {up.u.season_label(season)}: {share:.1%} of FBref minutes matched")
    if args.pl_catalogue:
        # Without the Understat mirror in the same run, only the current
        # season is the catalogue's to write: earlier ones are Understat's.
        after = last_understat or up.u.current_understat_season() - 1
        for season, rows in pl_catalogue_seasons(args.pl_catalogue, after).items():
            by_season[season]["epl"] = rows
            sources[season]["epl"] = "opta"
    if args.asa:
        for season, rows in mls_seasons(args.asa).items():
            by_season[season]["mls"] = rows
            sources[season]["mls"] = "asa"

    for season in sorted(by_season):
        total = up.write_season(season, by_season[season], args.out_dir,
                                source=sources[season])
        parts = ", ".join(f"{k} {len(v)}" for k, v in by_season[season].items())
        print(f"  {up.u.season_label(season)}: {total} rows ({parts})")
    index = up.write_index(args.out_dir)
    print(f"index: {len(index['seasons'])} season file(s) in {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

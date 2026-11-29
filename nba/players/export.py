"""
NBA player seasons and bios for /players/nba, from SportsDataverse
release assets (a mirror of stats.nba.com's league dashboards):
https://github.com/sportsdataverse/sportsdataverse-data

One row per player per regular season in
`web/public/data/nba/players/<season>.json`, joined on the NBA person id.

| what                              | tag                   | file                               |
|-----------------------------------|-----------------------|------------------------------------|
| totals, advanced                  | nba_stats_leaguedash  | player_stats_{base,advanced}_{Y}   |
| bio (height, college, draft)      | nba_stats_leaguedash  | player_bio_{Y}                     |
| tracking, 2013-14 on              | nba_stats_leaguedash  | player_tracking_{defense,passing}_{Y} |
| position, jersey, birth date      | nba_stats_rosters     | rosters_{Y}                        |
| position fallback                 | nba_crosswalk         | nba_player_crosswalk_{Y}           |
| RAPM / BPM / WAR                  | nba_player_impact     | nba_player_impact_{Y}              |

SEASON LABELS: these files are named by the year a season *ends*
(`_2026` is 2025-26). The site keys seasons by the year they start, like
soccer, so file `_Y` is written as `<Y-1>.json` with label "<Y-1>-<YY>".

The base file's `min` is a season total; the advanced file's `min` is
per game and is not used. Possessions (`poss`) come from the advanced
file, which is what "per 100 possessions" divides by.

The rosters file is each team's end-of-season roster, so players traded
or waived mid-season are missing from it; their position falls back to
the crosswalk's NBA position, then its ESPN position.

    python -m nba.players.export                 # this season and last
    python -m nba.players.export --from 1996     # backfill (start years)
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path

from common import player_pages as pp

REPO = "sportsdataverse/sportsdataverse-data"
SPORT = "nba"
FIRST_SEASON = 1996          # start year of 1996-97
SOURCE = ("stats.nba.com league dashboards and rosters via SportsDataverse; "
          "RAPM, BPM and WAR from SportsDataverse nba_player_impact")

GROUPS = {
    "G": "G", "PG": "G", "SG": "G",
    "G-F": "W", "F-G": "W", "F": "W", "SF": "W", "GF": "W",
    "F-C": "B", "C-F": "B", "C": "B", "PF": "B", "FC": "B",
}

BASE = ["gp", "min", "pts", "fgm", "fga", "fg3_m", "fg3_a", "ftm", "fta", "oreb", "dreb",
        "reb", "ast", "tov", "stl", "blk", "pf", "plus_minus"]
ADVANCED = ["poss", "ts_pct", "efg_pct", "usg_pct", "ast_pct", "ast_to", "e_tov_pct",
            "oreb_pct", "dreb_pct", "off_rating", "def_rating", "net_rating", "pie"]
TRACKING = {"defense": {"def_rim_fga": "def_rim_fga", "def_rim_fg_pct": "def_rim_fg_pct"},
            "passing": {"potential_ast": "potential_ast"}}
IMPACT = ["rapm", "o_rapm", "d_rapm", "bpm", "obpm", "dbpm", "war"]
COLUMNS = (["id", "name", "team", "pos", "group", "jersey"] + BASE + ADVANCED
           + IMPACT + [v for t in TRACKING.values() for v in t.values()])
BIO_COLUMNS = ["dob", "height_in", "weight_lb", "college", "country", "draft_year",
               "draft_round", "draft_pick"]


def label(start_year: int) -> str:
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def regular(df):
    """Regular-season rows only (the files stack playoffs underneath)."""
    if df is None:
        return None
    if "season_type" in df.columns:
        df = df[df["season_type"] == "Regular Season"]
    return df


def _by_id(df, col: str = "player_id") -> dict[int, dict]:
    out: dict[int, dict] = {}
    if df is None or col not in df.columns:
        return out
    for r in df.to_dict("records"):
        pid = pp.num(r.get(col))
        if pid is not None:
            out.setdefault(int(pid), r)
    return out


def position_for(roster_row: dict | None, crosswalk_row: dict | None) -> str | None:
    for row, cols in ((roster_row, ("position",)),
                      (crosswalk_row, ("nba_position", "espn_position"))):
        for c in cols:
            pos = pp.clean((row or {}).get(c))
            if pos and pos.upper() in GROUPS:
                return pos.upper()
    return None


def build_season(base, advanced=None, rosters=None, crosswalk=None, impact=None,
                 tracking: dict | None = None) -> list[dict]:
    """Rows for one regular season. Only `base` is required."""
    base = regular(base)
    adv, imp = _by_id(regular(advanced)), _by_id(regular(impact))
    ros = _by_id(rosters)          # no season_type filter: that column is mislabelled upstream
    cw = _by_id(crosswalk, "nba_player_id")
    trk = {k: _by_id(regular(v)) for k, v in (tracking or {}).items()}
    rows = []
    for r in base.to_dict("records"):
        pid = pp.num(r.get("player_id"))
        minutes = pp.num(r.get("min")) or 0
        if pid is None or minutes <= 0:
            continue
        pid = int(pid)
        pos = position_for(ros.get(pid), cw.get(pid))
        row = {"id": str(pid), "name": pp.clean(r.get("player_name")),
               "team": pp.clean(r.get("team_abbreviation")), "pos": pos,
               "group": GROUPS.get(pos or ""),
               "jersey": pp.clean(str((ros.get(pid) or {}).get("num")))
               if pp.clean((ros.get(pid) or {}).get("num")) is not None else None}
        if isinstance(row["jersey"], str) and row["jersey"].endswith(".0"):
            row["jersey"] = row["jersey"][:-2]
        for f in BASE:
            row[f] = pp.num(r.get(f))
        for f in ADVANCED:
            row[f] = pp.num((adv.get(pid) or {}).get(f))
        for f in IMPACT:
            row[f] = pp.num((imp.get(pid) or {}).get(f))
        for kind, fields in TRACKING.items():
            for src, dst in fields.items():
                row[dst] = pp.num((trk.get(kind, {}).get(pid) or {}).get(src))
        rows.append(row)
    return sorted(rows, key=lambda r: (-(r["min"] or 0), r["name"] or ""))


def _dob(text) -> str | None:
    """'MAY 08, 2000' or an ISO timestamp -> '2000-05-08'."""
    text = pp.clean(text)
    if not text:
        return None
    for fmt in ("%b %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(text.title(), fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return text[:10] if len(text) >= 10 and text[4] == "-" else None


def _draft(v) -> float | None:
    """Draft fields are numbers or the word 'Undrafted', which is kept
    as 0 so the page can say "Undrafted" rather than print a dash."""
    if isinstance(v, str) and v.strip().lower() == "undrafted":
        return 0
    return pp.num(v)


def build_bios(bio=None, rosters=None) -> dict[str, dict]:
    """Bios from one season's player_bio and rosters files."""
    out: dict[str, dict] = {}
    ros = _by_id(rosters)
    for pid, r in _by_id(regular(bio)).items():
        out[str(pid)] = {
            "height_in": pp.num(r.get("player_height_inches")),
            "weight_lb": pp.num(r.get("player_weight")),
            "college": pp.clean(r.get("college")), "country": pp.clean(r.get("country")),
            "draft_year": _draft(r.get("draft_year")), "draft_round": _draft(r.get("draft_round")),
            "draft_pick": _draft(r.get("draft_number")),
        }
    for pid, r in ros.items():
        out.setdefault(str(pid), {})["dob"] = _dob(r.get("birth_date"))
    return out


def current_start_year(today: date | None = None) -> int:
    today = today or date.today()
    return today.year if today.month >= 10 else today.year - 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    this = current_start_year()
    parser.add_argument("--from", dest="first", type=int, default=this - 1,
                        help="first season, by the year it starts")
    parser.add_argument("--to", dest="last", type=int, default=this)
    parser.add_argument("--cache", type=Path,
                        default=Path(tempfile.gettempdir()) / "player-pages" / SPORT)
    parser.add_argument("--out", type=Path, default=pp.out_dir(SPORT))
    args = parser.parse_args()

    def get(tag: str, name: str):
        return pp.read_parquet(pp.release(REPO, tag, name, args.cache))

    wrote, bios = 0, {}
    for start in range(max(args.first, FIRST_SEASON), args.last + 1):
        y = start + 1                                   # the files' end-year label
        base = get("nba_stats_leaguedash", f"player_stats_base_{y}.parquet")
        if base is None or not len(base):
            print(f"  ! {label(start)}: no base stats; existing file left as is")
            continue
        rosters = get("nba_stats_rosters", f"rosters_{y}.parquet")
        tracking = ({k: get("nba_stats_leaguedash", f"player_tracking_{k}_{y}.parquet")
                     for k in TRACKING} if y >= 2014 else {})
        rows = build_season(
            base, get("nba_stats_leaguedash", f"player_stats_advanced_{y}.parquet"), rosters,
            get("nba_crosswalk", f"nba_player_crosswalk_{y}.parquet") if y >= 2003 else None,
            get("nba_player_impact", f"nba_player_impact_{y}.parquet"), tracking)
        n = pp.write_season(args.out, start, label(start), COLUMNS, rows)
        wrote += bool(n)
        with_pos = sum(1 for r in rows if r["group"])
        print(f"  + {label(start)}: {n} players, {with_pos} with a position")
        # Later seasons overwrite earlier ones: the newest height/weight wins.
        for pid, b in build_bios(get("nba_stats_leaguedash", f"player_bio_{y}.parquet"),
                                 rosters).items():
            merged = bios.setdefault(pid, {})
            merged.update({k: v for k, v in b.items() if v is not None})

    pp.write_index(args.out, SOURCE)
    n = pp.write_bio(args.out, BIO_COLUMNS, bios)
    print(f"bio.json: {n} players")
    return 0 if wrote else 1


if __name__ == "__main__":
    sys.exit(main())

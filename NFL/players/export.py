"""
NFL player seasons and bios for /players/nfl, from nflverse-data releases
(CC BY 4.0): https://github.com/nflverse/nflverse-data

One row per player per regular season in
`web/public/data/nfl/players/<season>.json`, a bio per player in
`bio.json`. Everything joins on the gsis id; the two PFR-keyed sources
(snap counts, PFR advanced) come across through `players.pfr_id`.

| what                     | tag            | file                                   |
|--------------------------|----------------|----------------------------------------|
| season stats             | stats_player   | stats_player_reg_{season}.parquet      |
| bio                      | players        | players.parquet                        |
| jersey per season        | rosters        | roster_{season}.parquet                |
| snaps (2012 on)          | snap_counts    | snap_counts_{season}.parquet           |
| PFR advanced (2018 on)   | pfr_advstats   | advstats_season_{pass,rush,rec,def}    |
| Next Gen Stats (2016 on) | nextgen_stats  | ngs_{passing,rushing,receiving}        |

The season-stats file already carries kicking by distance band, punting
and penalties, so play-by-play is not needed. Offensive linemen have no
individual blocking numbers in any public source: they get snaps and
penalties and nothing else, and the page says so.

    python -m NFL.players.export                 # this season and last
    python -m NFL.players.export --from 2016     # backfill
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from datetime import date
from pathlib import Path

from common import player_pages as pp

REPO = "nflverse/nflverse-data"
SPORT = "nfl"
FIRST_SEASON = 2016
SOURCE = "nflverse (season stats, rosters, snap counts), Pro Football Reference advanced (2018 on), NFL Next Gen Stats"

# stats_player `position` -> our comparison group. LB-labelled players
# that PFF lists as edge rushers ("ED") move to DL below.
GROUPS = {
    "QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE",
    "T": "OL", "OT": "OL", "G": "OL", "C": "OL", "OL": "OL",
    "DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL",
    "LB": "LB", "OLB": "LB", "ILB": "LB", "MLB": "LB",
    "CB": "CB", "DB": "CB", "S": "S", "SAF": "S", "FS": "S", "SS": "S",
    "K": "K", "P": "P",
}

# Copied straight from stats_player (same names).
STAT_FIELDS = [
    "completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
    "sacks_suffered", "passing_air_yards", "passing_epa", "passing_cpoe", "pacr",
    "carries", "rushing_yards", "rushing_tds", "rushing_epa", "rushing_first_downs",
    "receptions", "targets", "receiving_yards", "receiving_tds", "receiving_air_yards",
    "receiving_yards_after_catch", "receiving_epa", "racr", "target_share",
    "air_yards_share", "wopr",
    "def_tackles_solo", "def_tackles_with_assist", "def_tackles_for_loss", "def_sacks",
    "def_qb_hits", "def_interceptions", "def_pass_defended", "def_fumbles_forced",
    "fg_made", "fg_att", "pat_made", "pat_att",
    "pt_att", "pt_yards", "pt_net_yards", "pt_inside_20", "pt_touchback",
    "penalties", "penalty_yards",
]
# Built here from several source columns.
DERIVED = [
    "fg_made_0_39", "fg_att_0_39", "fg_made_40_49", "fg_att_40_49",
    "fg_made_50", "fg_att_50",
    "off_snaps", "def_snaps", "st_snaps", "off_snap_pct", "def_snap_pct",
    # PFR advanced
    "pfr_pressure_pct", "pfr_on_tgt_pct", "pfr_bad_throw_pct",
    "pfr_rush_yac_att", "pfr_rush_brk_tkl",
    "pfr_rec_drop_pct", "pfr_rec_adot", "pfr_rec_yac_r", "pfr_rec_brk_tkl",
    "pfr_def_pressures", "pfr_def_hurries", "pfr_def_missed_tkl_pct", "pfr_def_targets",
    "pfr_def_cmp_pct", "pfr_def_yds_tgt", "pfr_def_rating", "pfr_def_adot",
    # Next Gen Stats
    "ngs_time_to_throw", "ngs_aggressiveness", "ngs_ryoe_att", "ngs_rush_efficiency",
    "ngs_separation", "ngs_cushion", "ngs_yac_above_exp",
]
COLUMNS = ["id", "name", "team", "pos", "group", "jersey", "games"] + STAT_FIELDS + DERIVED
BIO_COLUMNS = ["dob", "height_in", "weight_lb", "college", "draft_year", "draft_round",
               "draft_pick", "draft_team", "experience", "headshot"]

_BANDS = {  # our band -> the stats_player suffixes it sums
    "0_39": ("0_19", "20_29", "30_39"), "40_49": ("40_49",), "50": ("50_59", "60_"),
}
_PFR = {
    "pass": {"pressure_pct": "pfr_pressure_pct", "on_tgt_pct": "pfr_on_tgt_pct",
             "bad_throw_pct": "pfr_bad_throw_pct"},
    "rush": {"yac_att": "pfr_rush_yac_att", "brk_tkl": "pfr_rush_brk_tkl"},
    "rec": {"drop_percent": "pfr_rec_drop_pct", "adot": "pfr_rec_adot",
            "yac_r": "pfr_rec_yac_r", "brk_tkl": "pfr_rec_brk_tkl"},
    "def": {"prss": "pfr_def_pressures", "hrry": "pfr_def_hurries",
            "m_tkl_percent": "pfr_def_missed_tkl_pct", "tgt": "pfr_def_targets",
            "cmp_percent": "pfr_def_cmp_pct", "yds_tgt": "pfr_def_yds_tgt",
            "rat": "pfr_def_rating", "dadot": "pfr_def_adot"},
}
_NGS = {
    "passing": {"avg_time_to_throw": "ngs_time_to_throw", "aggressiveness": "ngs_aggressiveness"},
    "rushing": {"rush_yards_over_expected_per_att": "ngs_ryoe_att",
                "efficiency": "ngs_rush_efficiency"},
    "receiving": {"avg_separation": "ngs_separation", "avg_cushion": "ngs_cushion",
                  "avg_yac_above_expectation": "ngs_yac_above_exp"},
}


def pfr_to_gsis(players) -> tuple[dict[str, str], int]:
    """({pfr id: gsis id}, how many PFR ids were dropped for mapping to
    more than one player)."""
    known = players.dropna(subset=["pfr_id", "gsis_id"])
    counts = known.groupby("pfr_id")["gsis_id"].nunique()
    ambiguous = set(counts[counts > 1].index)
    mapping = {p: g for p, g in zip(known["pfr_id"], known["gsis_id"]) if p not in ambiguous}
    return mapping, len(ambiguous)


def group_for(position: str | None, pff_position: str | None) -> str | None:
    group = GROUPS.get((pp.clean(position) or "").upper())
    if group == "LB" and (pp.clean(pff_position) or "").upper() == "ED":
        return "DL"            # a 3-4 outside linebacker who rushes the passer
    return group


def build_season(season: int, stats, players, roster=None, snaps=None,
                 pfr: dict | None = None, ngs: dict | None = None) -> list[dict]:
    """Rows for one regular season. Every argument after `players` is
    optional: a source that is missing leaves its columns blank."""
    to_gsis, _ = pfr_to_gsis(players)
    pff = dict(zip(players["gsis_id"], players.get("pff_position", [None] * len(players))))
    if "season_type" in stats.columns:
        stats = stats[stats["season_type"] == "REG"]

    rows: dict[str, dict] = {}
    for r in stats.to_dict("records"):
        pid = pp.clean(r.get("player_id"))
        games = pp.num(r.get("games")) or 0
        if not pid or games <= 0:
            continue
        pos = pp.clean(r.get("position"))
        row = {
            "id": pid,
            "name": pp.clean(r.get("player_display_name")) or pp.clean(r.get("player_name")),
            "team": pp.clean(r.get("recent_team")),
            "pos": pos, "group": group_for(pos, pff.get(pid)), "games": int(games),
        }
        for f in STAT_FIELDS:
            row[f] = pp.num(r.get(f))
        for band, parts in _BANDS.items():
            made = [pp.num(r.get(f"fg_made_{p}")) for p in parts]
            missed = [pp.num(r.get(f"fg_missed_{p}")) for p in parts]
            if any(v is not None for v in made + missed):
                m = sum(v or 0 for v in made)
                row[f"fg_made_{band}"] = m
                row[f"fg_att_{band}"] = m + sum(v or 0 for v in missed)
        rows[pid] = row

    if roster is not None and "gsis_id" in roster.columns:
        for r in roster.to_dict("records"):
            row = rows.get(r.get("gsis_id"))
            if row is not None and row.get("jersey") is None:
                row["jersey"] = pp.clean(r.get("jersey_number"))

    if snaps is not None and len(snaps):
        if "game_type" in snaps.columns:
            snaps = snaps[snaps["game_type"] == "REG"]
        agg = snaps.groupby("pfr_player_id").agg(
            n=("offense_snaps", "size"),
            off=("offense_snaps", "sum"), de=("defense_snaps", "sum"), st=("st_snaps", "sum"),
            off_pct=("offense_pct", "mean"), def_pct=("defense_pct", "mean"))
        for pfr_id, a in agg.iterrows():
            row = rows.get(to_gsis.get(pfr_id))
            if row is None:
                continue
            # stats_player counts a game only when the player has a stat line,
            # which undercounts linemen badly (a tackle with two penalties has
            # "2 games"). A game with a snap is a game played.
            row["games"] = max(row["games"], int(a["n"]))
            row.update(off_snaps=a["off"], def_snaps=a["de"], st_snaps=a["st"],
                       off_snap_pct=round(float(a["off_pct"]) * 100, 1),
                       def_snap_pct=round(float(a["def_pct"]) * 100, 1))

    for kind, fields in _PFR.items():
        table = (pfr or {}).get(kind)
        if table is None:
            continue
        table = table[table["season"] == season]
        for r in table.to_dict("records"):
            row = rows.get(to_gsis.get(r.get("pfr_id")))
            if row is None:
                continue
            for src, dst in fields.items():
                row[dst] = pp.num(r.get(src))

    for kind, fields in _NGS.items():
        table = (ngs or {}).get(kind)
        if table is None:
            continue
        # Week 0 is the season summary.
        table = table[(table["season"] == season) & (table["week"] == 0)
                      & (table["season_type"] == "REG")]
        for r in table.to_dict("records"):
            row = rows.get(r.get("player_gsis_id"))
            if row is None:
                continue
            for src, dst in fields.items():
                row[dst] = pp.num(r.get(src))

    return sorted(rows.values(), key=lambda r: (r["group"] or "~", r["name"] or ""))


HEADSHOT_PREFIX = "https://static.www.nfl.com/image/upload/f_auto,q_auto/league/"


def headshot_ref(url) -> str | None:
    """The image id when the URL is NFL.com's usual form (the page puts
    the prefix back), else the whole URL. Keeps bio.json small."""
    url = pp.clean(url)
    if url and url.startswith(HEADSHOT_PREFIX):
        return url[len(HEADSHOT_PREFIX):]
    return url


def build_bios(players) -> dict[str, dict]:
    out = {}
    for r in players.to_dict("records"):
        pid = pp.clean(r.get("gsis_id"))
        if not pid:
            continue
        out[pid] = {
            "dob": pp.clean(str(r.get("birth_date"))[:10]) if pp.clean(r.get("birth_date")) else None,
            "height_in": pp.num(r.get("height")), "weight_lb": pp.num(r.get("weight")),
            "college": pp.clean(r.get("college_name")),
            "draft_year": pp.num(r.get("draft_year")), "draft_round": pp.num(r.get("draft_round")),
            "draft_pick": pp.num(r.get("draft_pick")), "draft_team": pp.clean(r.get("draft_team")),
            "experience": pp.num(r.get("years_of_experience")),
            "headshot": headshot_ref(r.get("headshot")),
        }
    return out


def current_season(today: date | None = None) -> int:
    today = today or date.today()
    return today.year if today.month >= 9 else today.year - 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    this = current_season()
    parser.add_argument("--from", dest="first", type=int, default=this - 1)
    parser.add_argument("--to", dest="last", type=int, default=this)
    parser.add_argument("--cache", type=Path,
                        default=Path(tempfile.gettempdir()) / "player-pages" / SPORT)
    parser.add_argument("--out", type=Path, default=pp.out_dir(SPORT))
    args = parser.parse_args()

    players = pp.read_parquet(pp.release(REPO, "players", "players.parquet", args.cache))
    if players is None:
        print("players.parquet unavailable; nothing written.")
        return 1
    _, dropped = pfr_to_gsis(players)
    print(f"PFR ids dropped for mapping to more than one player: {dropped}")
    pfr = {k: pp.read_parquet(pp.release(REPO, "pfr_advstats", f"advstats_season_{k}.parquet",
                                         args.cache)) for k in _PFR}
    ngs = {k: pp.read_parquet(pp.release(REPO, "nextgen_stats", f"ngs_{k}.parquet", args.cache))
           for k in _NGS}

    wrote = 0
    for season in range(max(args.first, 1999), args.last + 1):
        stats = pp.read_parquet(pp.release(REPO, "stats_player",
                                           f"stats_player_reg_{season}.parquet", args.cache))
        if stats is None or not len(stats):
            print(f"  ! {season}: no season stats; existing file left as is")
            continue
        roster = pp.read_parquet(pp.release(REPO, "rosters", f"roster_{season}.parquet", args.cache))
        snaps = pp.read_parquet(pp.release(REPO, "snap_counts", f"snap_counts_{season}.parquet",
                                           args.cache)) if season >= 2012 else None
        rows = build_season(season, stats, players, roster, snaps, pfr, ngs)
        n = pp.write_season(args.out, season, str(season), COLUMNS, rows)
        wrote += bool(n)
        print(f"  + {season}: {n} players")

    pp.write_index(args.out, SOURCE)
    n = pp.write_bio(args.out, BIO_COLUMNS, build_bios(players))
    print(f"bio.json: {n} players")
    return 0 if wrote else 1


if __name__ == "__main__":
    sys.exit(main())

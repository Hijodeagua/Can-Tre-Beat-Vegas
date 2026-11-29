"""
College football (FBS) player seasons and bios for /players/cfb, from
SportsDataverse release assets (ESPN box scores and rosters, plus the
project's play-by-play-derived tables):
https://github.com/sportsdataverse/sportsdataverse-data

One row per FBS player per season in
`web/public/data/cfb/players/<season>.json`, keyed by ESPN athlete id.

| what                              | tag                              | id            |
|-----------------------------------|----------------------------------|---------------|
| box score per game                | espn_cfb_player_box              | athlete_id    |
| EPA, CPOE, air yards per game     | espn_cfb_adv_{passing,rushing,receiving} | name + team |
| sacks, PBU, INT, forced fumbles   | espn_cfb_adv_defensive_players   | name + team   |
| tackles                           | espn_cfb_adv_tackles             | player_id     |
| target and touch share            | espn_cfb_usage_players           | player_id     |
| kick distance bands, net punting  | espn_cfb_adv_st_{kickers,punters}| player_id     |
| roster: position, class, size     | espn_cfb_rosters                 | athlete_id    |
| conference, FBS flag              | espn_cfb_teams                   | team_id       |

Things the sources force:

* The box score is ESPN's wide format with every value a string
  ("11/17" for completions/attempts); it is parsed here.
* Four advanced tables have no athlete id. They are joined on
  (team, folded player name) against that season's box score; a name
  that maps to two athletes on one team is dropped, and an unmatched row
  leaves those columns blank rather than guessing.
* Defensive box-score lines barely exist before 2025, so tackles, sacks,
  pass breakups, interceptions and forced fumbles all come from the
  play-by-play tables in every season, which keeps a season's pool on
  one source. Tackles for loss and hurries are box-score only and are
  blank where ESPN did not publish them.
* There are no public snap counts and no individual offensive-line
  stats. Linemen are listed from the roster with bio only.
* Birth dates are published for very few college players.

Rows are FBS only. To keep a season file near 1 MB a player needs a
minimum of something to be listed (`MIN_TO_LIST`: one pass attempt, five
carries, three catches, five tackles, one kick or punt); offensive
linemen are always kept, for their bio.

    python -m CFB.players.export                 # this season and last
    python -m CFB.players.export --from 2014     # backfill
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from common import player_pages as pp

REPO = "sportsdataverse/sportsdataverse-data"
SPORT = "cfb"
FIRST_SEASON = 2014
SOURCE = "ESPN box scores and rosters, and play-by-play-derived EPA and usage tables, via SportsDataverse"

GROUPS = {
    "QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE",
    "OL": "OL", "OT": "OL", "G": "OL", "OG": "OL", "C": "OL", "T": "OL",
    "DL": "DL", "DE": "DL", "DT": "DL", "NT": "DL", "EDGE": "DL",
    "LB": "LB", "OLB": "LB", "ILB": "LB", "MLB": "LB",
    "DB": "DB", "CB": "DB", "S": "DB", "FS": "DB", "SS": "DB",
    "PK": "K", "K": "K", "P": "P",
}
# Fallback for ATH and unlabelled players: the box-score category they
# appear in most.
CATEGORY_GROUP = {"passing": "QB", "rushing": "RB", "receiving": "WR", "defensive": "LB",
                  "interceptions": "DB", "kicking": "K", "punting": "P"}
POWER = {"SEC", "Big Ten", "Big 12", "ACC"}
PAC12_POWER_THROUGH = 2023
POWER_INDEPENDENTS = {"Notre Dame"}

# Ordered so the commonest kinds of player end earliest: a row is written
# with its trailing blanks dropped, and defenders (the biggest group) have
# nothing after the defensive block.
STATS = [
    "tackles", "tackle_assists", "sacks", "pbu", "def_int", "forced_fumbles", "tfl", "hurries",
    "rec", "rec_yds", "rec_td", "targets", "rec_epa", "rec_air_yds", "rec_yac", "rec_sr",
    "target_share", "touch_share",
    "rush_att", "rush_yds", "rush_td", "rush_epa", "rush_sr",
    "pass_cmp", "pass_att", "pass_yds", "pass_td", "pass_int",
    "pass_sacks", "pass_epa", "pass_cpoe", "pass_air_yds", "pass_sr",
    "fg_made", "fg_att", "xp_made", "xp_att",
    "fg_made_0_39", "fg_att_0_39", "fg_made_40_49", "fg_att_40_49", "fg_made_50", "fg_att_50",
    "punts", "punt_yds", "punt_net_yds", "punt_in20", "punt_tb",
]
COLUMNS = ["id", "name", "team", "conf", "p5", "pos", "group", "jersey", "class", "games"] + STATS
BIO_COLUMNS = ["height_in", "weight_lb", "hometown", "dob"]


def fold(name) -> str:
    """'José Núñez Jr.' -> 'josenunezjr': the join key for name-only tables."""
    text = unicodedata.normalize("NFD", str(name or ""))
    return re.sub(r"[^a-z]", "", text.lower())


def pair(value) -> tuple[float | None, float | None]:
    """ESPN's 'made/attempted' cell -> (made, attempted)."""
    parts = str(value or "").split("/")
    if len(parts) != 2:
        return None, None
    return pp.num(parts[0]), pp.num(parts[1])


def is_power(conf: str | None, team: str | None, season: int) -> bool:
    if team in POWER_INDEPENDENTS:
        return True
    if conf == "Pac-12":
        return season <= PAC12_POWER_THROUGH
    return conf in POWER


# The cut that keeps a season file near 1 MB: a player needs at least this
# much of something to get a row. Everyone it removes is far below every
# percentile pool's sample floor.
MIN_TO_LIST = {"pass_att": 1, "rush_att": 5, "rec": 3, "targets": 5, "tackles_total": 5,
               "fg_att": 1, "xp_att": 1, "punts": 1}


def counted(row: dict) -> bool:
    total = (row.get("tackles") or 0) + (row.get("tackle_assists") or 0)
    return any((total if k == "tackles_total" else (row.get(k) or 0)) >= floor
               for k, floor in MIN_TO_LIST.items())


def _int_id(v) -> int | None:
    f = pp.num(v)
    return None if f is None else int(f)


def _add(row: dict, key: str, value) -> None:
    v = pp.num(value)
    if v is not None:
        row[key] = (row.get(key) or 0) + v


def fbs_teams(season: int, teams=None, rosters=None) -> dict[int, dict]:
    """{team id: {team, conf}} for the season's FBS programs, from the
    teams file, or from the roster's `division` when that is missing."""
    out: dict[int, dict] = {}
    if teams is not None and "is_fbs" in teams.columns:
        for r in teams.to_dict("records"):
            tid = _int_id(r.get("team_id"))
            if tid is not None and str(r.get("is_fbs")).lower() == "true":
                out[tid] = {"team": pp.clean(r.get("location")) or pp.clean(r.get("display_name")),
                            "conf": pp.clean(r.get("conference_short_name"))}
    if not out and rosters is not None and "division" in rosters.columns:
        for r in rosters[rosters["division"] == "fbs"].to_dict("records"):
            tid = _int_id(r.get("team_id"))
            if tid is not None:
                out.setdefault(tid, {"team": pp.clean(r.get("team_location")), "conf": None})
    return out


def build_season(season: int, box, teams=None, rosters=None, adv: dict | None = None,
                 usage=None, tackles=None, kickers=None, punters=None) -> list[dict]:
    """Rows for one season. Only `box` is required; `adv` holds the four
    name-keyed tables under 'passing', 'rushing', 'receiving', 'defensive'."""
    adv = adv or {}
    fbs = fbs_teams(season, teams, rosters)
    rows: dict[int, dict] = {}
    games: dict[int, set] = defaultdict(set)
    team_count: dict[int, Counter] = defaultdict(Counter)
    categories: dict[int, Counter] = defaultdict(Counter)
    names: dict[tuple[int, str], set] = defaultdict(set)

    def row_for(aid: int) -> dict:
        return rows.setdefault(aid, {"id": str(aid)})

    for r in box.to_dict("records"):
        aid, tid = _int_id(r.get("athlete_id")), _int_id(r.get("team_id"))
        if aid is None or tid is None or (fbs and tid not in fbs):
            continue
        row = row_for(aid)
        row.setdefault("name", pp.clean(r.get("athlete_name")))
        if row.get("jersey") is None:
            row["jersey"] = pp.clean(r.get("jersey"))
        games[aid].add(r.get("game_id"))
        team_count[aid][tid] += 1
        cat = r.get("category")
        categories[aid][cat] += 1
        names[(tid, fold(r.get("athlete_name")))].add(aid)
        if cat == "passing":
            c, a = pair(r.get("completions/passingAttempts"))
            _add(row, "pass_cmp", c); _add(row, "pass_att", a)
            _add(row, "pass_yds", r.get("passingYards")); _add(row, "pass_td", r.get("passingTouchdowns"))
            _add(row, "pass_int", r.get("interceptions"))
        elif cat == "rushing":
            _add(row, "rush_att", r.get("rushingAttempts")); _add(row, "rush_yds", r.get("rushingYards"))
            _add(row, "rush_td", r.get("rushingTouchdowns"))
        elif cat == "receiving":
            _add(row, "rec", r.get("receptions")); _add(row, "rec_yds", r.get("receivingYards"))
            _add(row, "rec_td", r.get("receivingTouchdowns"))
        elif cat == "defensive":
            _add(row, "tfl", r.get("tacklesForLoss")); _add(row, "hurries", r.get("hurries"))
        elif cat == "kicking":
            m, a = pair(r.get("fieldGoalsMade/fieldGoalAttempts"))
            _add(row, "fg_made", m); _add(row, "fg_att", a)
            m, a = pair(r.get("extraPointsMade/extraPointAttempts"))
            _add(row, "xp_made", m); _add(row, "xp_att", a)
        elif cat == "punting":
            _add(row, "punts", r.get("punts")); _add(row, "punt_yds", r.get("puntYards"))
            _add(row, "punt_in20", r.get("puntsInside20")); _add(row, "punt_tb", r.get("touchbacks"))

    def by_name(tid, name) -> dict | None:
        """The row a name-only line belongs to, or None when the name is
        unknown on that team or shared by two of its players."""
        ids = names.get((_int_id(tid), fold(name)))
        return rows.get(next(iter(ids))) if ids and len(ids) == 1 else None

    # --- name-keyed advanced tables -------------------------------------
    weighted: dict[tuple[int, str], list[float]] = defaultdict(lambda: [0.0, 0.0])

    def rate(row: dict, key: str, value, weight) -> None:
        v, w = pp.num(value), pp.num(weight)
        if v is None or not w:
            return
        acc = weighted[(id(row), key)]
        acc[0] += v * w
        acc[1] += w
        row[key] = acc[0] / acc[1]

    t = adv.get("passing")
    if t is not None:
        for r in t.to_dict("records"):
            row = by_name(r.get("pos_team_id"), r.get("passer_player_name"))
            if row is None:
                continue
            _add(row, "pass_epa", r.get("EPA")); _add(row, "pass_sacks", r.get("Sck"))
            _add(row, "pass_air_yds", r.get("AirYds"))
            rate(row, "pass_cpoe", r.get("CPOE"), r.get("Att"))
            rate(row, "pass_sr", r.get("SR"), (pp.num(r.get("Att")) or 0) + (pp.num(r.get("Sck")) or 0))
    t = adv.get("rushing")
    if t is not None:
        for r in t.to_dict("records"):
            row = by_name(r.get("pos_team_id"), r.get("rusher_player_name"))
            if row is None:
                continue
            _add(row, "rush_epa", r.get("EPA")); rate(row, "rush_sr", r.get("SR"), r.get("Car"))
    t = adv.get("receiving")
    if t is not None:
        for r in t.to_dict("records"):
            row = by_name(r.get("pos_team_id"), r.get("receiver_player_name"))
            if row is None:
                continue
            _add(row, "targets", r.get("Tar")); _add(row, "rec_epa", r.get("EPA"))
            _add(row, "rec_air_yds", r.get("AirYds")); _add(row, "rec_yac", r.get("YAC"))
            rate(row, "rec_sr", r.get("SR"), r.get("Tar"))
    t = adv.get("defensive")
    if t is not None:
        for r in t.to_dict("records"):
            row = by_name(r.get("def_pos_team_id"), r.get("player_name"))
            if row is None:
                continue
            _add(row, "sacks", r.get("sacks")); _add(row, "pbu", r.get("pass_breakups"))
            _add(row, "def_int", r.get("interceptions")); _add(row, "forced_fumbles", r.get("forced_fumbles"))

    # --- id-keyed tables -------------------------------------------------
    def known(r: dict, team_col: str) -> dict | None:
        aid, tid = _int_id(r.get("player_id")), _int_id(r.get(team_col))
        if aid is None or (fbs and tid not in fbs):
            return None
        return rows.get(aid)

    if tackles is not None:
        for r in tackles.to_dict("records"):
            aid, tid = _int_id(r.get("player_id")), _int_id(r.get("def_pos_team_id"))
            if aid is None or (fbs and tid not in fbs):
                continue
            row = row_for(aid)                       # tackles alone are enough for a row
            row.setdefault("name", pp.clean(r.get("player_name")))
            games[aid].add(r.get("game_id"))
            team_count[aid][tid] += 1
            categories[aid]["defensive"] += 1
            _add(row, "tackles", r.get("tackles")); _add(row, "tackle_assists", r.get("assists"))
    if usage is not None:
        for r in usage.to_dict("records"):
            row = known(r, "pos_team_id")
            if row is not None:
                # A share of exactly zero (a defender who recovered a fumble)
                # says nothing and would stop the row being trimmed.
                row["target_share"] = pp.num(r.get("target_share")) or None
                row["touch_share"] = pp.num(r.get("touch_share")) or None
    if kickers is not None:
        for r in kickers.to_dict("records"):
            row = known(r, "pos_team_id")
            if row is None:
                continue
            for src, dst in (("0_39", "0_39"), ("40_49", "40_49"), ("50_plus", "50")):
                _add(row, f"fg_made_{dst}", r.get(f"fg_{src}_made"))
                _add(row, f"fg_att_{dst}", r.get(f"fg_{src}_attempts"))
    if punters is not None:
        for r in punters.to_dict("records"):
            row = known(r, "pos_team_id")
            if row is not None:
                _add(row, "punt_net_yds", r.get("punt_net_yards"))

    # --- roster: position, class, and the linemen ------------------------
    roster: dict[int, dict] = {}
    if rosters is not None:
        for r in rosters.to_dict("records"):
            aid = _int_id(r.get("athlete_id"))
            if aid is not None:
                roster.setdefault(aid, r)
        for aid, r in roster.items():
            tid = _int_id(r.get("team_id"))
            pos = (pp.clean(r.get("position_abbreviation")) or "").upper()
            if aid not in rows and GROUPS.get(pos) == "OL" and tid in fbs:
                rows[aid] = {"id": str(aid), "name": pp.clean(r.get("full_name"))
                             or pp.clean(r.get("display_name"))}
                team_count[aid][tid] += 1

    out = []
    for aid, row in rows.items():
        r = roster.get(aid, {})
        tid = team_count[aid].most_common(1)[0][0] if team_count[aid] else _int_id(r.get("team_id"))
        info = fbs.get(tid, {})
        pos = (pp.clean(r.get("position_abbreviation")) or "").upper() or None
        group = GROUPS.get(pos or "")
        if group is None and categories[aid]:
            group = CATEGORY_GROUP.get(categories[aid].most_common(1)[0][0])
        if not row.get("name") or not (group == "OL" or counted(row)):
            continue
        full = pp.clean(r.get("full_name"))
        row.update(
            name=full or row["name"], team=info.get("team"), conf=info.get("conf"),
            p5=1 if is_power(info.get("conf"), info.get("team"), season) else 0,
            pos=pos, group=group,
            jersey=row.get("jersey") or pp.clean(r.get("jersey")),
            games=len(games[aid]) or None,
        )
        row["class"] = pp.clean(r.get("experience_display_value"))
        out.append(row)
    return sorted(out, key=lambda r: (r["group"] or "~", r["name"] or ""))


def build_bios(rosters) -> dict[str, dict]:
    out = {}
    if rosters is None:
        return out
    for r in rosters.to_dict("records"):
        aid = _int_id(r.get("athlete_id"))
        if aid is None:
            continue
        city, state = pp.clean(r.get("birth_place_city")), pp.clean(r.get("birth_place_state"))
        dob = pp.clean(r.get("date_of_birth"))
        out[str(aid)] = {
            "height_in": pp.num(r.get("height")), "weight_lb": pp.num(r.get("weight")),
            "hometown": ", ".join(x for x in (city, state) if x) or None,
            "dob": str(dob)[:10] if dob else None,
        }
    return out


def current_season(today: date | None = None) -> int:
    today = today or date.today()
    return today.year if today.month >= 8 else today.year - 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    this = current_season()
    parser.add_argument("--from", dest="first", type=int, default=this - 1)
    parser.add_argument("--to", dest="last", type=int, default=this)
    parser.add_argument("--cache", type=Path,
                        default=Path(tempfile.gettempdir()) / "player-pages" / SPORT)
    parser.add_argument("--out", type=Path, default=pp.out_dir(SPORT))
    args = parser.parse_args()

    def get(tag: str, name: str):
        return pp.read_parquet(pp.release(REPO, tag, name, args.cache))

    wrote, bios = 0, {}
    for season in range(max(args.first, 2004), args.last + 1):
        box = get("espn_cfb_player_box", f"player_box_{season}.parquet")
        if box is None or not len(box):
            print(f"  ! {season}: no box scores; existing file left as is")
            continue
        rosters = get("espn_cfb_rosters", f"cfb_rosters_{season}.parquet")
        rows = build_season(
            season, box, get("espn_cfb_teams", f"cfb_teams_{season}.parquet"), rosters,
            adv={"passing": get("espn_cfb_adv_passing", f"adv_passing_{season}.parquet"),
                 "rushing": get("espn_cfb_adv_rushing", f"adv_rushing_{season}.parquet"),
                 "receiving": get("espn_cfb_adv_receiving", f"adv_receiving_{season}.parquet"),
                 "defensive": get("espn_cfb_adv_defensive_players",
                                  f"adv_defensive_players_{season}.parquet")},
            usage=get("espn_cfb_usage_players", f"usage_players_{season}.parquet"),
            tackles=get("espn_cfb_adv_tackles", f"adv_tackles_{season}.parquet"),
            kickers=get("espn_cfb_adv_st_kickers", f"adv_st_kickers_{season}.parquet"),
            punters=get("espn_cfb_adv_st_punters", f"adv_st_punters_{season}.parquet"))
        n = pp.write_season(args.out, season, str(season), COLUMNS, rows)
        wrote += bool(n)
        size = (args.out / f"{season}.json").stat().st_size / 1024 if n else 0
        print(f"  + {season}: {n} players, {size:.0f} kB")
        for pid, b in build_bios(rosters).items():
            merged = bios.setdefault(pid, {})
            merged.update({k: v for k, v in b.items() if v is not None})

    pp.write_index(args.out, SOURCE)
    n = pp.write_bio(args.out, BIO_COLUMNS, bios)
    print(f"bio.json: {n} players")
    return 0 if wrote else 1


if __name__ == "__main__":
    sys.exit(main())

"""
Player bios for the player profile page: `web/public/data/soccer/players/bio.json`.

The season files carry what a player *did*; this file carries who he is -
date of birth, height, weight, preferred foot, nationality, detailed
position, a headshot reference and his shirt number per season. One entry
per player (not per season), keyed by the same `id` the season files use,
so the page joins the two with a dictionary lookup.

Nothing here is matched by name. Every source already carries an id that
one of our season sources uses:

* Top 5 leagues, 2014-15 .. 2025-26 - `--footyseasons`
  ade-olu/footyseasons `backend/football.db`. `player_profiles` is keyed by
  Understat id and holds the date of birth, a FotMob id (the headshot) and
  a Transfermarkt id; `transfermarkt_players` adds country, height and the
  detailed position; `squad_players` adds the shirt number per season.
* Preferred foot (and height/country where the above is blank) -
  `--tm-players`, the `players.csv.gz` of dcaribou/transfermarkt-datasets
  (CC0), joined on that Transfermarkt id.
* Premier League, current season - `--pl-catalogue`
  oladeeayo/pl-catalogue `data/<season>/players.csv`: date of birth,
  nationality, height, foot, FotMob id. Fills players the Understat-era
  tables do not know (ids `fpl<code>`) and gaps for those they do.
* MLS - `--asa-players`, the American Soccer Analysis players endpoint
  saved as JSON: birth date, nationality, height and weight. Ids `asa<id>`.
* Current season, the leagues built from ESPN box scores, and MLS -
  `--espn-ledgers`, the ledgers `espn_players.py` keeps: date of birth,
  height, weight, nationality and this season's shirt number from ESPN's
  club rosters. Filed under the id the ledger gave the player - an
  Understat or ASA id where it found him, `espn<id>` otherwise. Last in
  line: it only fills what the sources above left blank.

What no source has stays out of the entry and the page prints a dash:
weight for most players outside MLS, shirt numbers for MLS before the
ESPN ledger, headshots for MLS and for players only ESPN knows.

    python -m soccer.clubs.data.player_bio \\
        --footyseasons /path/footyseasons --pl-catalogue /path/pl-catalogue \\
        --tm-players /path/players.csv.gz --asa-players /path/asa_players.json \\
        --espn-ledgers data/soccer_clubs/espn_players
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from soccer.clubs.data import understat_players as up

OUT = up.OUT_DIR / "bio.json"

# Entry layout. The file stores each player as a list in this order (the
# file carries the list), trailing blanks trimmed.
COLUMNS = ["dob", "height_cm", "weight_kg", "foot", "nation", "position",
           "fotmob_id", "shirts"]

_DATE = re.compile(r"^(\d{4}-\d{2}-\d{2})")
_TM_POSITION = {
    "Goalkeeper": "GK", "Centre-Back": "CB", "Left-Back": "LB", "Right-Back": "RB",
    "Defensive Midfield": "DM", "Central Midfield": "CM", "Attacking Midfield": "AM",
    "Left Midfield": "LM", "Right Midfield": "RM", "Left Winger": "LW",
    "Right Winger": "RW", "Second Striker": "SS", "Centre-Forward": "CF",
}
_FEET = {"left", "right", "both"}
LB_PER_KG = 2.2046226


def _date(v) -> str | None:
    """'2000-07-21 00:00:00' -> '2000-07-21'; anything else -> None."""
    m = _DATE.match(str(v or "").strip())
    return m.group(1) if m else None


def _pos_int(v) -> int | None:
    """A positive whole number, or None (0 and blanks are 'unknown')."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return int(round(f)) if f == f and f > 0 else None


def _text(v) -> str | None:
    s = str(v).strip() if v is not None else ""
    return s if s and s.lower() != "nan" else None


def _foot(v) -> str | None:
    s = (_text(v) or "").lower()
    return s if s in _FEET else None


def _merge(into: dict, more: dict) -> None:
    """Fill blanks in `into` from `more`; never overwrite a known value."""
    for k, v in more.items():
        if v is None or v == {}:
            continue
        if k == "shirts":
            into.setdefault("shirts", {}).update(
                {s: n for s, n in v.items() if s not in into.get("shirts", {})})
        elif into.get(k) is None:
            into[k] = v


# --------------------------------------------------------------------------
# sources
# --------------------------------------------------------------------------

def footyseasons_bios(root: Path) -> tuple[dict[str, dict], dict[str, int]]:
    """({understat id: bio}, {understat id: transfermarkt id})."""
    db = sqlite3.connect(f"file:{root / 'backend' / 'football.db'}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    bios: dict[str, dict] = {}
    tm_ids: dict[str, int] = {}
    for r in db.execute(
            "SELECT p.understat_player_id AS uid, p.fotmob_id, p.transfermarkt_id AS tm, "
            "       p.date_of_birth, t.country, t.height_cm, t.sub_position "
            "FROM player_profiles p "
            "LEFT JOIN transfermarkt_players t USING (transfermarkt_id)"):
        uid = str(r["uid"])
        bios[uid] = {
            "dob": _date(r["date_of_birth"]),
            "height_cm": _pos_int(r["height_cm"]),
            "nation": _text(r["country"]),
            "position": _text(r["sub_position"]),
            "fotmob_id": _pos_int(r["fotmob_id"]),
        }
        if r["tm"] is not None:
            tm_ids[uid] = int(r["tm"])

    # Shirt number per season. A player who moved inside the season has one
    # squad line per club; the club he finished the season at wins.
    last_club: dict[tuple[int, int], int] = {}
    for r in db.execute(
            "SELECT u.season_id, u.understat_player_id AS uid, pc.club_id "
            "FROM understat_player_stats u "
            "JOIN understat_player_clubs pc ON pc.player_stats_id = u.id "
            "ORDER BY pc.last_match_date"):
        last_club[(r["season_id"], r["uid"])] = r["club_id"]
    by_tm: dict[int, list[str]] = defaultdict(list)
    for uid, tm in tm_ids.items():
        by_tm[tm].append(uid)
    numbers: dict[tuple[str, int], tuple[bool, int]] = {}
    for r in db.execute(
            "SELECT sp.season_id, sp.club_id, sp.transfermarkt_id AS tm, sp.shirt_number, "
            "       s.start_year FROM squad_players sp JOIN seasons s USING (season_id) "
            "WHERE sp.shirt_number IS NOT NULL"):
        number = _pos_int(r["shirt_number"])
        if number is None:
            continue
        for uid in by_tm.get(r["tm"], ()):
            final = last_club.get((r["season_id"], int(uid))) == r["club_id"]
            key = (uid, r["start_year"])
            if key not in numbers or (final and not numbers[key][0]):
                numbers[key] = (final, number)
    for (uid, year), (_, number) in numbers.items():
        bios[uid].setdefault("shirts", {})[str(year)] = number
    return bios, tm_ids


def transfermarkt_bios(path: Path) -> dict[int, dict]:
    """{transfermarkt id: bio} from transfermarkt-datasets `players.csv(.gz)`."""
    opener = gzip.open if path.suffix == ".gz" else open
    out = {}
    with opener(path, "rt", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            tm = _pos_int(r.get("player_id"))
            if tm is None:
                continue
            out[tm] = {
                "dob": _date(r.get("date_of_birth")),
                "height_cm": _pos_int(r.get("height_in_cm")),
                "foot": _foot(r.get("foot")),
                "nation": _text(r.get("country_of_citizenship")),
                "position": _TM_POSITION.get((r.get("sub_position") or "").strip()),
            }
    return out


def pl_catalogue_bios(root: Path) -> tuple[dict[str, dict], dict[str, int]]:
    """({our id: bio}, {our id: transfermarkt id}) from every season folder.
    A player is filed under both his Understat id (when the catalogue has
    one) and `fpl<code>`, because the season export uses whichever applies."""
    bios: dict[str, dict] = {}
    tm_ids: dict[str, int] = {}
    for path in sorted((root / "data").glob("[0-9][0-9][0-9][0-9]-[0-9][0-9]/players.csv")):
        year = path.parent.name[:4]
        with path.open(encoding="utf-8", newline="") as fh:
            for p in csv.DictReader(fh):
                bio = {
                    "dob": _date(p.get("date_of_birth")) or _date(p.get("dob_tm")),
                    "height_cm": _pos_int(p.get("height_cm")),
                    "foot": _foot(p.get("foot")),
                    "nation": _text(p.get("nationality")),
                    "position": _text(p.get("position_detail")) or _text(p.get("position_tm")),
                    "fotmob_id": _pos_int(p.get("key_fotmob")),
                }
                number = _pos_int(p.get("squad_number"))
                if number is not None:
                    bio["shirts"] = {year: number}
                ids = [f"fpl{p['code']}"] if _text(p.get("code")) else []
                understat_id = _pos_int(p.get("key_understat"))
                if understat_id:
                    ids.append(str(understat_id))
                tm = _pos_int(p.get("tm_id")) or _pos_int(p.get("key_transfermarkt"))
                for pid in ids:
                    _merge(bios.setdefault(pid, {}), bio)
                    if tm:
                        tm_ids.setdefault(pid, tm)
    return bios, tm_ids


def asa_bios(path: Path) -> dict[str, dict]:
    """{`asa<id>`: bio} from the ASA players endpoint saved as JSON."""
    out = {}
    for p in json.loads(path.read_text(encoding="utf-8")):
        pid = _text(p.get("player_id"))
        if not pid:
            continue
        feet, inches = _pos_int(p.get("height_ft")), p.get("height_in")
        height = None
        if feet is not None:
            try:
                height = int(round((feet * 12 + float(inches or 0)) * 2.54))
            except (TypeError, ValueError):
                height = None
        pounds = _pos_int(p.get("weight_lb"))
        out[f"asa{pid}"] = {
            "dob": _date(p.get("birth_date")),
            "height_cm": height,
            "weight_kg": None if pounds is None else int(round(pounds / LB_PER_KG)),
            "nation": _text(p.get("nationality")),
            "position": _text(p.get("primary_general_position")),
        }
    return out


def espn_bios(ledger_dir: Path) -> dict[str, dict]:
    """{our id: bio} from every ESPN ledger in a directory. A player the
    ledger matched to an existing id is filed under it; in a league whose
    rows this project builds from ESPN an unmatched one is `espn<id>`; in
    a ledger-only league (MLS) an unmatched one has no row to describe."""
    out: dict[str, dict] = {}
    for path in sorted(ledger_dir.glob("*_[0-9][0-9][0-9][0-9].json")):
        ledger = json.loads(path.read_text(encoding="utf-8"))
        season, ids = str(ledger.get("season")), ledger.get("ids") or {}
        own_rows = ledger.get("league") != "mls"
        for pid, b in (ledger.get("bios") or {}).items():
            our = ids.get(pid) or (f"espn{pid}" if own_rows else None)
            if not our:
                continue
            bio = {
                "dob": _date(b.get("dob")),
                "height_cm": _pos_int(b.get("height_cm")),
                "weight_kg": _pos_int(b.get("weight_kg")),
                "nation": _text(b.get("nation")),
            }
            number = _pos_int(b.get("shirt"))
            if number is not None:
                bio["shirts"] = {season: number}
            _merge(out.setdefault(our, {}), bio)
    return out


# --------------------------------------------------------------------------
# build / write
# --------------------------------------------------------------------------

def careers(out_dir: Path = up.OUT_DIR) -> dict[str, list[str]]:
    """{player id: ["<season key>:<league>", ...]} oldest first - every
    league-season a player has a row in, so the page can offer his seasons
    without downloading all of them."""
    seen: dict[str, list[str]] = defaultdict(list)
    for path in sorted(out_dir.glob("[0-9][0-9][0-9][0-9].json")):
        body = json.loads(path.read_text(encoding="utf-8"))
        cols = body["columns"]
        i, lg = cols.index("id"), cols.index("league")
        for row in body["rows"]:
            seen[str(row[i])].append(f"{path.stem}:{row[lg]}")
    return dict(seen)


def season_ids(out_dir: Path = up.OUT_DIR) -> dict[str, dict[str, int]]:
    """{player id: {league: minutes}} across every committed season file -
    the ids worth a bio, and the weights for the coverage report."""
    seen: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for path in sorted(out_dir.glob("[0-9][0-9][0-9][0-9].json")):
        body = json.loads(path.read_text(encoding="utf-8"))
        cols = body["columns"]
        i, lg, mn = cols.index("id"), cols.index("league"), cols.index("min")
        for row in body["rows"]:
            seen[str(row[i])][row[lg]] += int(row[mn] or 0)
    return seen


def build(wanted, *, footy=None, tm=None, pl=None, asa=None, espn=None) -> dict[str, dict]:
    """One bio per wanted id, filled in source-priority order: the
    Understat-keyed profile first, then the Premier League catalogue, then
    the Transfermarkt row behind either's Transfermarkt id, then ASA, then
    ESPN's rosters. An id no source knows gets no entry at all."""
    footy_bios, footy_tm = footy or ({}, {})
    pl_bios, pl_tm = pl or ({}, {})
    tm, asa, espn = tm or {}, asa or {}, espn or {}
    out = {}
    for pid in wanted:
        bio: dict = {}
        _merge(bio, footy_bios.get(pid, {}))
        _merge(bio, pl_bios.get(pid, {}))
        tm_id = footy_tm.get(pid) or pl_tm.get(pid)
        if tm_id:
            _merge(bio, tm.get(tm_id, {}))
        _merge(bio, asa.get(pid, {}))
        _merge(bio, espn.get(pid, {}))
        if any(v not in (None, {}) for v in bio.values()):
            out[pid] = bio
    return out


def write(bios: dict[str, dict], out: Path = OUT, now: datetime | None = None,
          seasons: dict[str, list[str]] | None = None) -> None:
    players = {}
    for pid in sorted(bios):
        values = [bios[pid].get(c) for c in COLUMNS]
        while values and values[-1] in (None, {}):
            values.pop()
        players[pid] = values
    leagues = sorted({k.split(":")[1] for keys in (seasons or {}).values() for k in keys},
                     key=lambda k: (list(up.LEAGUE_NAMES).index(k) if k in up.LEAGUE_NAMES else 99, k))
    assert len(leagues) <= 10, "career packing holds ten leagues"
    body = {
        "generated_at": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "columns": COLUMNS,
        "players": players,
        # Packed to keep the file small: each league-season is
        # `season key * 10 + index into career_leagues`.
        "career_leagues": leagues,
        "careers": {pid: [int(k.split(":")[0]) * 10 + leagues.index(k.split(":")[1])
                          for k in keys] for pid, keys in sorted((seasons or {}).items())},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(body, ensure_ascii=False, separators=(",", ":")),
                   encoding="utf-8")


def coverage(bios: dict[str, dict], wanted: dict[str, dict[str, int]]) -> dict[str, dict]:
    """{league: {field: share of that league's minutes with a value}}."""
    total: dict[str, int] = defaultdict(int)
    have: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for pid, leagues in wanted.items():
        bio = bios.get(pid, {})
        for league, minutes in leagues.items():
            total[league] += minutes
            for c in COLUMNS:
                if bio.get(c) not in (None, {}):
                    have[league][c] += minutes
    return {lg: {c: (have[lg][c] / total[lg] if total[lg] else 0.0) for c in COLUMNS}
            for lg in total}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--footyseasons", type=Path)
    parser.add_argument("--pl-catalogue", type=Path)
    parser.add_argument("--tm-players", type=Path, help="transfermarkt-datasets players.csv(.gz)")
    parser.add_argument("--asa-players", type=Path, help="ASA /api/v1/mls/players saved as JSON")
    parser.add_argument("--espn-ledgers", type=Path,
                        help="directory of espn_players.py ledgers")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if not any((args.footyseasons, args.pl_catalogue, args.tm_players, args.asa_players,
                args.espn_ledgers)):
        parser.error("give at least one source")

    wanted = season_ids(args.out.parent)
    if not wanted:
        print("No season files to write bios for.")
        return 1
    bios = build(
        wanted,
        footy=footyseasons_bios(args.footyseasons) if args.footyseasons else None,
        tm=transfermarkt_bios(args.tm_players) if args.tm_players else None,
        pl=pl_catalogue_bios(args.pl_catalogue) if args.pl_catalogue else None,
        asa=asa_bios(args.asa_players) if args.asa_players else None,
        espn=espn_bios(args.espn_ledgers) if args.espn_ledgers else None,
    )
    # A partial run (one source down) must not blank what an earlier run had.
    if args.out.exists():
        old = json.loads(args.out.read_text(encoding="utf-8"))
        for pid, values in old.get("players", {}).items():
            if pid in wanted:
                _merge(bios.setdefault(pid, {}), dict(zip(old.get("columns", []), values)))
    write(bios, args.out, seasons=careers(args.out.parent))

    print(f"bio.json: {len(bios)} of {len(wanted)} players, "
          f"{args.out.stat().st_size / 1024:.0f} kB")
    print("share of league minutes with a value:")
    print(f"  {'league':<11}" + "".join(f"{c:>11}" for c in COLUMNS))
    for league, row in coverage(bios, wanted).items():
        print(f"  {league:<11}" + "".join(f"{row[c] * 100:>10.1f}%" for c in COLUMNS))
    return 0


if __name__ == "__main__":
    sys.exit(main())

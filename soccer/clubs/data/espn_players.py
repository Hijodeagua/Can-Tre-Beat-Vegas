"""
ESPN box scores -> current-season player rows for /players/soccer, for
the leagues nothing else covers this season.

Understat has served a maintenance page for every URL since early
November 2026 and no public mirror carries 2026-27 for La Liga, the
Bundesliga, Serie A or Ligue 1, so the page had no current season for
four of its five European leagues. ESPN's public scoreboard and match
summary carry a line per player per match: started or came on (and
when), goals, assists, shots, shots on target, fouls, cards, and for
keepers saves and goals conceded. This module adds those up.

What a row built here has, and has not:

* appearances, minutes, goals, non-penalty goals, assists, shots, shots
  on target, fouls committed and drawn, cards; saves and goals conceded
  for keepers.
* no xG, xA, key passes, possession chains or defending. ESPN publishes
  none of it. Those rows stay hidden on the page until a real feed is
  back.

Minutes are worked out from the lineups: a starter who is not replaced
plays 90, a substitute plays from the minute he came on, a player sent
off stops at the card. Stoppage time is not counted, which is how
Understat counts too.

**A ledger, not a re-crawl.** Each league-season keeps a small committed
file under `data/soccer_clubs/espn_players/` holding the season totals
and the ids of the matches already added in. A run asks the scoreboard
which matches are final, fetches only the summaries it has not seen, and
adds them. The first run of a season is a few hundred requests; a daily
run is a handful.

**Ids.** ESPN's player ids are its own. So that a player's 2026-27 row
sits in the same career as his Understat seasons, each ESPN player is
matched to an id the page already has: by date of birth plus a shared
name word (ESPN's team rosters carry the birth date, `bio.json` has the
other side), or failing that by the identical name at the same club the
season before. No match, and the row is filed under `espn<id>`. Nothing
is matched on a name alone.

**Understat takes over when it is back.** A league whose rows in the
season file came from Understat and are not behind ESPN is left alone.

MLS gets a ledger too, but not rows: MLS rows are American Soccer
Analysis's (`asa_players.py`), which has xG. ASA has no cards or fouls,
so `discipline_for_asa` hands it ESPN's, joined the same way.

    python -m soccer.clubs.data.espn_players                 # four leagues + MLS ledger
    python -m soccer.clubs.data.espn_players --leagues la_liga
    python -m soccer.clubs.data.espn_players --rebuild       # refetch every match
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import requests

from soccer.clubs.data import understat as u
from soccer.clubs.data import understat_players as up

API = "https://site.api.espn.com/apis/site/v2/sports/soccer"
LEDGER_DIR = u.REPO_ROOT / "data" / "soccer_clubs" / "espn_players"
SOURCE_KEY = "espn"
HEADERS = {"Accept": "application/json", "User-Agent": "can-tre-beat-vegas player export"}

# our league key -> ESPN league slug
LEAGUES = {
    "epl": "eng.1", "la_liga": "esp.1", "bundesliga": "ger.1",
    "serie_a": "ita.1", "ligue_1": "fra.1", "mls": "usa.1",
}
# Leagues this module writes page rows for. The Premier League has Opta
# numbers (pl-catalogue) and MLS has ASA's; both beat a box score.
ROW_LEAGUES = ("la_liga", "bundesliga", "serie_a", "ligue_1")
# Leagues that only keep a ledger, for another exporter to read.
LEDGER_ONLY = ("mls",)
MATCH_MINUTES = 90
_FINAL = {"STATUS_FULL_TIME", "STATUS_FINAL_AET", "STATUS_FINAL_PEN"}

# Season totals kept per player. `pens` is penalty goals.
COUNTS = ("games", "starts", "min", "goals", "pens", "assists", "shots", "sot",
          "yellow", "red", "fouls", "fouled", "saves", "ga")
# ESPN stat name -> our total
_STATS = {
    "totalGoals": "goals", "goalAssists": "assists", "totalShots": "shots",
    "shotsOnTarget": "sot", "yellowCards": "yellow", "redCards": "red",
    "foulsCommitted": "fouls", "foulsSuffered": "fouled",
}
_KEEPER_STATS = {"saves": "saves", "goalsConceded": "ga"}
_GROUP_LETTER = {"GK": "GK", "DF": "D", "MF": "M", "FW": "F"}


# --------------------------------------------------------------------------
# small parsers (pure)
# --------------------------------------------------------------------------

def clock_minute(display) -> int | None:
    """"80'" -> 80, "45'+4'" -> 45 (stoppage time is not counted)."""
    m = re.match(r"\s*(\d+)", str(display or ""))
    return int(m.group(1)) if m else None


def position_group(abbr) -> str | None:
    """ESPN's lineup slot ("CD-L", "AM", "RF") or roster position ("D")
    -> GK / DF / MF / FW. "SUB" and blanks have no group."""
    a = str(abbr or "").upper().split("-")[0]
    if not a or a == "SUB":
        return None
    if a in ("G", "GK"):
        return "GK"
    if a in ("D", "CD", "SW") or a.endswith("B"):       # LB RB CB LWB RWB
        return "DF"
    if "M" in a:                                         # CM DM AM LM RM M
        return "MF"
    if "F" in a or a.endswith("W") or a in ("S", "SS", "ST"):
        return "FW"
    return None


def fold(name) -> str:
    """Lower-case, accents and punctuation off: "Fermín López" -> "fermin lopez"."""
    s = unicodedata.normalize("NFD", str(name or "").lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.translate(str.maketrans({"ø": "o", "đ": "d", "ł": "l", "ß": "ss", "æ": "ae",
                                   "ı": "i", "ð": "d", "þ": "th"}))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", s)).strip()


def name_score(a, b) -> int:
    """How alike two names are: 3 the same once folded, 2 one contains the
    other, 1 they share a word of three letters or more, 0 nothing."""
    fa, fb = fold(a), fold(b)
    if not fa or not fb:
        return 0
    if fa == fb:
        return 3
    wa, wb = set(fa.split()), set(fb.split())
    if wa <= wb or wb <= wa:
        return 2
    return 1 if any(len(w) >= 3 for w in wa & wb) else 0


def final_events(scoreboard: dict, league: str, season: int) -> dict[str, str]:
    """{event id: date} for the season's finished matches on one
    scoreboard payload. For MLS only the regular season counts."""
    out = {}
    for e in scoreboard.get("events") or []:
        s = e.get("season") or {}
        if s.get("year") != season:
            continue
        if league == "mls" and s.get("slug") != "regular-season":
            continue
        comp = (e.get("competitions") or [{}])[0]
        if ((comp.get("status") or {}).get("type") or {}).get("name") not in _FINAL:
            continue
        # ESPN files the MLS All-Star Game under the regular season.
        sides = [str((c.get("team") or {}).get("displayName") or "")
                 for c in comp.get("competitors") or []]
        if any("all-star" in side.lower() for side in sides):
            continue
        out[str(e["id"])] = str(e.get("date") or "")[:10]
    return out


def parse_summary(summary: dict) -> list[dict]:
    """One line per player who took the field in a match summary:
    {id, name, team, group, started, min, goals, pens, assists, ...}.
    Players named in the squad who never came on are left out."""
    lines = []
    for side in summary.get("rosters") or []:
        team = ((side.get("team") or {}).get("displayName") or "").strip()
        for p in side.get("roster") or []:
            athlete = p.get("athlete") or {}
            pid = str(athlete.get("id") or "").strip()
            stats = {s.get("name"): s.get("value") for s in p.get("stats") or []}
            started, came_on = bool(p.get("starter")), bool(p.get("subbedIn"))
            if not pid or not (started or came_on or (stats.get("appearances") or 0) >= 1):
                continue
            plays = p.get("plays") or []
            subs = [clock_minute((x.get("clock") or {}).get("displayValue"))
                    for x in plays if x.get("substitution")]
            subs = [m for m in subs if m is not None]
            reds = [clock_minute((x.get("clock") or {}).get("displayValue"))
                    for x in plays if x.get("redCard")]
            reds = [m for m in reds if m is not None]
            # A sub's first substitution play is him coming on; a second
            # one (or a starter's only one) is him going off.
            start = 0 if started else (subs[0] if subs else None)
            off = subs[1:] if not started else subs
            end = MATCH_MINUTES
            if p.get("subbedOut") and off:
                end = off[-1]
            if reds:
                end = min(end, reds[0])
            if start is None:
                # Came on, but the feed lost the minute: a late-sub guess
                # is closer than 0 or 90.
                start = 75
            minutes = max(1, min(end, MATCH_MINUTES) - min(start, MATCH_MINUTES))
            keeper = "saves" in stats or position_group((p.get("position") or {}).get("abbreviation")) == "GK"
            line = {
                "id": pid,
                "name": str(athlete.get("displayName") or athlete.get("fullName") or pid).strip(),
                "team": team,
                "group": position_group((p.get("position") or {}).get("abbreviation")),
                "started": started,
                "min": minutes,
                "pens": sum(1 for x in plays
                            if x.get("didScore") and x.get("penaltyKick") and not x.get("ownGoal")),
            }
            for theirs, ours in _STATS.items():
                line[ours] = int(round(float(stats.get(theirs) or 0)))
            if keeper:
                for theirs, ours in _KEEPER_STATS.items():
                    line[ours] = int(round(float(stats.get(theirs) or 0)))
            lines.append(line)
    return lines


def roster_bios(roster: dict) -> dict[str, dict]:
    """{ESPN player id: bio} from a team roster payload."""
    out = {}
    for a in roster.get("athletes") or []:
        pid = str(a.get("id") or "").strip()
        if not pid:
            continue
        dob = re.match(r"\d{4}-\d{2}-\d{2}", str(a.get("dateOfBirth") or ""))
        bio = {
            "dob": dob.group(0) if dob else None,
            "height_cm": _positive(a.get("height"), 2.54),
            "weight_kg": _positive(a.get("weight"), 1 / 2.2046226),
            "nation": (str(a.get("citizenship") or "").strip() or None),
            "position": (str((a.get("position") or {}).get("abbreviation") or "").strip() or None),
            "shirt": _positive(a.get("jersey"), 1),
        }
        out[pid] = {k: v for k, v in bio.items() if v is not None}
    return out


def _positive(value, scale: float) -> int | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return int(round(f * scale)) if f == f and f > 0 else None


# --------------------------------------------------------------------------
# ledger
# --------------------------------------------------------------------------

def ledger_path(league: str, season: int, ledger_dir: Path | None = None) -> Path:
    return (ledger_dir or LEDGER_DIR) / f"{league}_{season}.json"


def new_ledger(league: str, season: int) -> dict:
    return {"league": league, "season": season, "updated": None,
            "events": {}, "players": {}, "bios": {}, "ids": {}}


def load_ledger(league: str, season: int, ledger_dir: Path | None = None) -> dict:
    path = ledger_path(league, season, ledger_dir)
    if not path.exists():
        return new_ledger(league, season)
    body = json.loads(path.read_text(encoding="utf-8"))
    for key, default in new_ledger(league, season).items():
        body.setdefault(key, default)
    return body


def save_ledger(ledger: dict, ledger_dir: Path | None = None) -> Path:
    """One player per line, keys sorted: a day's change is a short diff."""
    path = ledger_path(ledger["league"], ledger["season"], ledger_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    dump = lambda v: json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    block = lambda d: "{\n" + ",\n".join(
        f"{json.dumps(k)}:{dump(d[k])}" for k in sorted(d)) + "\n}" if d else "{}"
    parts = [f'"league":{dump(ledger["league"])}', f'"season":{dump(ledger["season"])}',
             f'"updated":{dump(ledger.get("updated"))}',
             f'"events":{dump(ledger["events"])}',
             f'"players":{block(ledger["players"])}',
             f'"bios":{block(ledger["bios"])}',
             f'"ids":{dump(ledger["ids"])}']
    path.write_text("{\n" + ",\n".join(parts) + "\n}\n", encoding="utf-8")
    return path


def add_match(ledger: dict, event_id: str, day: str, lines: list[dict]) -> bool:
    """Add one match's player lines to the season totals. A match already
    in the ledger is not added twice. Returns whether it was added."""
    event_id = str(event_id)
    if event_id in ledger["events"]:
        return False
    for line in lines:
        p = ledger["players"].setdefault(line["id"], {
            "name": line["name"], "teams": {}, "pos": {}, **{c: 0 for c in COUNTS}})
        p["name"] = line["name"]
        club = p["teams"].setdefault(line["team"], {"first": day, "min": 0})
        club["first"] = min(club["first"] or day, day)
        club["min"] += line["min"]
        if line["started"] and line.get("group"):
            p["pos"][line["group"]] = p["pos"].get(line["group"], 0) + 1
        p["games"] += 1
        p["starts"] += 1 if line["started"] else 0
        for c in COUNTS:
            if c not in ("games", "starts"):
                p[c] += int(line.get(c) or 0)
        if "saves" in line:
            p["keeper"] = True
    ledger["events"][event_id] = day
    return True


# --------------------------------------------------------------------------
# rows for the page (pure)
# --------------------------------------------------------------------------

def season_rows(ledger: dict, ids: dict[str, str] | None = None) -> list[dict]:
    """The page's rows for one league-season. Every column is set, the
    ones ESPN has no number for to None, so nothing from an earlier source
    lingers beside a fresh box-score count."""
    ids = ids or {}
    rows = []
    for pid, p in ledger["players"].items():
        minutes = int(p.get("min") or 0)
        if minutes <= 0:
            continue
        starts = sorted(p.get("pos", {}).items(), key=lambda kv: -kv[1])
        group = _ledger_group(ledger, pid)
        tokens = [_GROUP_LETTER[g] for g, _ in starts]
        if p.get("games", 0) > p.get("starts", 0) or not tokens:
            tokens.append("S")
        row = {c: None for c in up.COLUMNS}
        row.update({
            "id": ids.get(pid, f"espn{pid}"),
            "name": p["name"],
            # a mid-season mover's clubs in the order he played for them
            "team": ", ".join(t for t, _ in sorted(p["teams"].items(),
                                                   key=lambda kv: (kv[1]["first"], kv[0]))),
            "league": ledger["league"], "pos": " ".join(tokens), "group": group,
            "games": int(p["games"]), "min": minutes,
            "goals": int(p["goals"]), "npg": int(p["goals"]) - int(p["pens"]),
            "assists": int(p["assists"]), "shots": int(p["shots"]), "sot": int(p["sot"]),
            "yellow": int(p["yellow"]), "red": int(p["red"]),
            "fouls": int(p["fouls"]), "fouled": int(p["fouled"]),
        })
        if group == "GK":
            row["saves"], row["ga"] = int(p.get("saves") or 0), int(p.get("ga") or 0)
        rows.append(row)
    rows.sort(key=lambda r: (-r["min"], r["name"]))
    return rows


def team_alike(a, b) -> bool:
    """"Alavés" and "Deportivo Alavés" are one club: one name's words are
    all in the other's."""
    wa, wb = set(fold(a).split()), set(fold(b).split())
    return bool(wa and wb) and (wa <= wb or wb <= wa)


def match_ids(people: dict[str, dict], known: dict[str, dict],
              season: int | None = None) -> dict[str, str]:
    """{ESPN id: an id already in use}.

    `people` is {ESPN id: {"name", "dob", "min", "group", "teams"}};
    `known` is {our id: {"names", "dob", "rank", "group", "last": (season,
    team string)}} where a lower rank is preferred when two of our ids are
    the same person.

    First by date of birth: a candidate must share the exact date and at
    least one name word, and a keeper is never matched to an outfield
    player. The best name wins and a tie matches nobody.

    Then, for those still unmatched (ESPN has no birth date for a player
    who has left his club, and the two sources disagree on a few), by
    continuity: the same name, letter for letter once folded, at the same
    club in the season before `season`, with birth years no more than one
    apart where both are known. Exactly one such candidate, or nobody.

    Each of our ids is given to at most one ESPN player - the one with
    more minutes."""
    by_dob: dict[str, list[str]] = defaultdict(list)
    by_name: dict[str, list[str]] = defaultdict(list)
    for oid, k in known.items():
        if k.get("dob"):
            by_dob[k["dob"]].append(oid)
        for n in k.get("names", ()):
            by_name[fold(n)].append(oid)

    def pick(person: dict) -> str | None:
        best: list[tuple[tuple, str]] = []
        for oid in by_dob.get(person.get("dob") or "", ()):
            theirs, mine = known[oid].get("group"), person.get("group")
            if theirs and mine and (theirs == "GK") != (mine == "GK"):
                continue
            score = max((name_score(person["name"], n) for n in known[oid]["names"]), default=0)
            if score:
                best.append(((-score, known[oid].get("rank", 0)), oid))
        best.sort()
        if best and not (len(best) > 1 and best[0][0] == best[1][0]):
            return best[0][1]
        if best or season is None:
            return None
        same = []
        for oid in dict.fromkeys(by_name.get(fold(person["name"]), ())):
            last_season, last_team = known[oid].get("last") or (None, "")
            if last_season != season - 1:
                continue
            if not any(team_alike(mine, theirs) for mine in person.get("teams") or ()
                       for theirs in str(last_team).split(", ")):
                continue
            a, b = str(person.get("dob") or "")[:4], str(known[oid].get("dob") or "")[:4]
            if a and b and abs(int(a) - int(b)) > 1:
                continue
            same.append(oid)
        return same[0] if len(same) == 1 else None

    claims: dict[str, tuple[int, str]] = {}
    for pid, person in people.items():
        oid = pick(person)
        if oid is None:
            continue
        minutes = int(person.get("min") or 0)
        if oid not in claims or minutes > claims[oid][0]:
            claims[oid] = (minutes, pid)
    return {pid: oid for oid, (_, pid) in claims.items()}


def _id_rank(oid: str) -> int:
    """Understat ids first, then the Premier League catalogue's, then ASA's."""
    return 0 if oid.isdigit() else 1 if oid.startswith("fpl") else 2 if oid.startswith("asa") else 3


# A player is only matched to somebody with a row this recently: the
# further back the pool goes, the more strangers share a birthday.
KNOWN_SEASONS = 4


def known_players(out_dir: Path | None = None, since: int | None = None,
                  before: int | None = None) -> dict[str, dict]:
    """{our id: {"names", "dob", "rank", "group", "last"}} for every
    player with a row in a season file from `since` up to but not
    including `before`; `last` is the (season, team) of his newest such
    row and `dob` comes from bio.json where it has one. The season being
    written is kept out (`before`) so a rerun matches against the same
    pool as the first run. Ids this module made up itself are left out:
    they are not somebody to match *to*."""
    out_dir = out_dir or up.OUT_DIR
    dobs: dict[str, str] = {}
    bio_path = out_dir / "bio.json"
    if bio_path.exists():
        body = json.loads(bio_path.read_text(encoding="utf-8"))
        cols = body.get("columns", [])
        if "dob" in cols:
            di = cols.index("dob")
            dobs = {pid: v[di] for pid, v in (body.get("players") or {}).items()
                    if len(v) > di and v[di]}
    out: dict[str, dict] = {}
    for path in sorted(out_dir.glob("[0-9][0-9][0-9][0-9].json")):
        if since is not None and int(path.stem) < since:
            continue
        if before is not None and int(path.stem) >= before:
            continue
        season = json.loads(path.read_text(encoding="utf-8"))
        c = season.get("columns", [])
        i, n, g, t = c.index("id"), c.index("name"), c.index("group"), c.index("team")
        for row in season.get("rows", []):
            pid = str(row[i])
            if pid.startswith("espn"):
                continue
            k = out.setdefault(pid, {"names": [], "dob": dobs.get(pid), "rank": _id_rank(pid),
                                     "group": None, "last": None})
            if row[n] not in k["names"]:
                k["names"].append(row[n])
            k["group"] = row[g] or k["group"]
            k["last"] = (int(path.stem), row[t] or "")
    return out


def _ledger_group(ledger: dict, pid: str) -> str | None:
    p = ledger["players"][pid]
    starts = sorted(p.get("pos", {}).items(), key=lambda kv: -kv[1])
    if starts:
        return starts[0][0]
    if p.get("keeper"):
        return "GK"
    return position_group((ledger.get("bios", {}).get(pid) or {}).get("position"))


def ledger_people(ledger: dict) -> dict[str, dict]:
    return {pid: {"name": p["name"], "min": p.get("min", 0),
                  "dob": (ledger["bios"].get(pid) or {}).get("dob"),
                  "group": _ledger_group(ledger, pid), "teams": list(p.get("teams", {}))}
            for pid, p in ledger["players"].items()}


def discipline_for_asa(year: int, asa_players: dict[str, dict],
                       asa_minutes: dict[str, int] | None = None,
                       ledger_dir: Path | None = None) -> dict[str, dict] | None:
    """{ASA player id: {yellow, red, fouls, fouled}} for an MLS season from
    its ESPN ledger, or None when there is no ledger for that year.

    `asa_players` is ASA's players endpoint keyed by id and `asa_minutes`
    the minutes of everyone ASA has in that season. Joined on date of
    birth plus name; then, for players ESPN has no birth date for (it
    only lists current rosters), on the identical name where it is one of
    a kind on both sides that season and the two minute totals are within
    a quarter of each other. Also records the join in the ledger (`ids`)
    for the bio export."""
    path = ledger_path("mls", year, ledger_dir)
    if not path.exists():
        return None
    ledger = load_ledger("mls", year, ledger_dir)
    if asa_minutes is not None:
        in_season = lambda pid, p: pid in asa_minutes
    else:
        in_season = lambda pid, p: str(year) in (
            p.get("season_name") if isinstance(p.get("season_name"), list)
            else [p.get("season_name")])
    pool = {pid: p for pid, p in asa_players.items() if in_season(pid, p)}
    known = {pid: {"names": [p.get("player_name") or ""],
                   "dob": str(p.get("birth_date") or "")[:10] or None, "rank": 0}
             for pid, p in pool.items()}
    people = ledger_people(ledger)
    ids = match_ids(people, known)
    if asa_minutes:
        taken = set(ids.values())
        theirs: dict[str, list[str]] = defaultdict(list)
        for oid, k in known.items():
            if oid not in taken:
                theirs[fold(k["names"][0])].append(oid)
        mine: dict[str, list[str]] = defaultdict(list)
        for pid, person in people.items():
            if pid not in ids:
                mine[fold(person["name"])].append(pid)
        for name, pids in mine.items():
            oids = theirs.get(name, [])
            if not name or len(pids) != 1 or len(oids) != 1:
                continue
            a, b = int(people[pids[0]]["min"] or 0), int(asa_minutes.get(oids[0]) or 0)
            if abs(a - b) <= max(45, 0.25 * max(a, b)):
                ids[pids[0]] = oids[0]
    ledger["ids"] = {pid: f"asa{oid}" for pid, oid in sorted(ids.items())}
    save_ledger(ledger, ledger_dir)
    return {oid: {c: int(ledger["players"][pid].get(c) or 0)
                  for c in ("yellow", "red", "fouls", "fouled")}
            for pid, oid in ids.items()}


def understat_is_current(existing: list[dict], source: str | None, ledger: dict) -> bool:
    """Whether a league's rows in the season file are Understat's and not
    behind ESPN by more than a match: then they are the better rows and
    are left alone."""
    if source != "understat" or not existing:
        return False
    ours = max((int(r.get("games") or 0) for r in existing), default=0)
    theirs = max((int(p.get("games") or 0) for p in ledger["players"].values()), default=0)
    return ours >= theirs - 1


# --------------------------------------------------------------------------
# fetch
# --------------------------------------------------------------------------

def _get(session: requests.Session, url: str, tries: int = 3, **params) -> dict:
    last: Exception | None = None
    for attempt in range(tries):
        try:
            res = session.get(url, params=params, headers=HEADERS, timeout=45)
            res.raise_for_status()
            body = res.json()
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            return body
        except (requests.RequestException, ValueError) as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"ESPN {url} {params}: {last}")


def fetch_events(league: str, season: int, session: requests.Session) -> dict[str, str]:
    """{event id: date} of the season's finished matches. The scoreboard
    takes a calendar year, so a European season is two requests."""
    slug = LEAGUES[league]
    years = (season,) if league == "mls" else (season, season + 1)
    events: dict[str, str] = {}
    for year in years:
        if year > date.today().year:
            continue
        board = _get(session, f"{API}/{slug}/scoreboard", dates=year, limit=1000)
        events.update(final_events(board, league, season))
    return events


def fetch_bios(league: str, session: requests.Session) -> dict[str, dict]:
    """Every club's current roster: dates of birth, heights, shirt numbers.
    A club whose roster fails is skipped."""
    slug = LEAGUES[league]
    teams = _get(session, f"{API}/{slug}/teams")
    ids = [t["team"]["id"] for t in teams["sports"][0]["leagues"][0]["teams"]]
    bios: dict[str, dict] = {}

    def one(team_id):
        try:
            return roster_bios(_get(session, f"{API}/{slug}/teams/{team_id}/roster"))
        except RuntimeError as exc:
            print(f"    ! roster {team_id}: {exc}")
            return {}

    with ThreadPoolExecutor(max_workers=6) as pool:
        for found in pool.map(one, ids):
            bios.update(found)
    return bios


def update_ledger(ledger: dict, session: requests.Session, workers: int = 6) -> int:
    """Fetch and add the finished matches the ledger has not seen, and
    refresh the roster bios. Returns how many matches were added."""
    league, season = ledger["league"], ledger["season"]
    slug = LEAGUES[league]
    events = fetch_events(league, season, session)
    todo = sorted((day, eid) for eid, day in events.items() if eid not in ledger["events"])

    def one(item):
        day, eid = item
        try:
            return eid, day, parse_summary(_get(session, f"{API}/{slug}/summary", event=eid))
        except RuntimeError as exc:
            print(f"    ! {league} event {eid}: {exc}")
            return eid, day, None

    added = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for eid, day, lines in pool.map(one, todo):
            # A summary with no lineups yet (it lags the final whistle) is
            # left for the next run rather than recorded as an empty match.
            if lines and add_match(ledger, eid, day, lines):
                added += 1
    try:
        for pid, bio in fetch_bios(league, session).items():
            ledger["bios"].setdefault(pid, {}).update(bio)
    except (RuntimeError, KeyError, IndexError) as exc:
        print(f"    ! {league} rosters: {exc}")
    ledger["bios"] = {pid: b for pid, b in ledger["bios"].items() if pid in ledger["players"]}
    if added:
        ledger["updated"] = max(ledger["events"].values())
    return added


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leagues", nargs="*", default=list(ROW_LEAGUES + LEDGER_ONLY),
                    choices=list(LEAGUES))
    ap.add_argument("--season", type=int, default=None,
                    help="season start year (default: the current one)")
    ap.add_argument("--rebuild", action="store_true", help="throw the ledger away and refetch")
    ap.add_argument("--out-dir", type=Path, default=up.OUT_DIR)
    ap.add_argument("--ledger-dir", type=Path, default=LEDGER_DIR)
    args = ap.parse_args()

    wrote = failed = 0
    known = None
    with requests.Session() as session:
        for league in args.leagues:
            season = args.season or (date.today().year if league == "mls"
                                     else u.current_understat_season())
            ledger = (new_ledger(league, season) if args.rebuild
                      else load_ledger(league, season, args.ledger_dir))
            try:
                added = update_ledger(ledger, session)
            except RuntimeError as exc:
                print(f"  ! {league} {season}: {exc}")
                failed += 1
                continue
            if not ledger["players"]:
                print(f"  ! {league} {season}: no finished matches yet")
                continue
            print(f"  + {league} {season}: {added} new match(es), "
                  f"{len(ledger['events'])} in ledger, {len(ledger['players'])} players")
            if league in ROW_LEAGUES:
                existing, sources = up.read_season(season, args.out_dir)
                existing = [r for r in existing if r.get("league") == league]
                if understat_is_current(existing, sources.get(league), ledger):
                    print(f"    = {league}: Understat rows are current; left alone")
                else:
                    if known is None:
                        known = known_players(args.out_dir, since=season - KNOWN_SEASONS,
                                              before=season)
                    ids = match_ids(ledger_people(ledger), known, season)
                    ledger["ids"] = dict(sorted(ids.items()))
                    rows = season_rows(ledger, ids)
                    total = up.write_season(season, {league: rows}, args.out_dir,
                                            source=SOURCE_KEY)
                    print(f"    = {len(rows)} players ({len(ids)} matched to an existing id), "
                          f"{total} rows in {up.season_file(season)}")
                    wrote += 1
            save_ledger(ledger, args.ledger_dir)
    if wrote:
        index = up.write_index(args.out_dir)
        print(f"index: {len(index['seasons'])} season file(s) in {args.out_dir}")
    return 1 if failed and not wrote else 0


if __name__ == "__main__":
    sys.exit(main())

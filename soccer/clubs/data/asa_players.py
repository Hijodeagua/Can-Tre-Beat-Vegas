"""
MLS player seasons for /players/soccer, straight from American Soccer
Analysis's public API.

`players_from_mirrors.py --asa` read the same numbers out of a third
party's parquet cache, which meant MLS on the page was only as fresh as
the last time somebody ran it by hand. This asks ASA itself, so the
daily job keeps the current MLS year current, and it brings what the
cache never carried:

* appearances (the xPass table's game count),
* non-penalty goals and npxG (the xGoals table asked again for penalties
  only, and subtracted),
* shots on target,
* passing: attempts, completions, and completions over what ASA's xPass
  model expected of those passes,
* goals added (g+) above the average player at the position, in total
  and by action - shooting, receiving, passing, dribbling, interrupting
  (defending) and fouling. For keepers the total is ASA's keeper g+.

Regular season only, as before: the playoffs give a third of the league
extra matches the rest never play. Assists are primary assists (ASA does
not count secondary ones). A traded player's clubs are listed most
minutes first. Minutes are ASA's, which include stoppage time.

ASA publishes no cards or fouls. When `espn_players.py` has built its MLS
ledger those come from ESPN's box scores, joined on date of birth plus a
shared name word - never on a name alone.

    python -m soccer.clubs.data.asa_players            # this year and last
    python -m soccer.clubs.data.asa_players --all      # 2013 onward
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

import requests

from soccer.clubs.data import understat_players as up

API = "https://app.americansocceranalysis.com/api/v1/mls"
STAGE = "Regular Season"
FIRST_SEASON = 2013
SOURCE_KEY = "asa"
HEADERS = {"Accept": "application/json", "User-Agent": "can-tre-beat-vegas player export"}

GROUPS = {"GK": "GK", "CB": "DF", "FB": "DF", "DM": "MF", "CM": "MF", "AM": "MF",
          "W": "FW", "ST": "FW"}
# ASA action type -> our column
_ACTIONS = {"Shooting": "gp_shoot", "Receiving": "gp_receive", "Passing": "gp_pass",
            "Dribbling": "gp_dribble", "Interrupting": "gp_interrupt", "Fouling": "gp_foul"}
# Columns only ESPN can fill. Left off a row entirely when there is no
# ESPN line for the player, so `write_season` keeps what an earlier run had.
DISCIPLINE = ("yellow", "red", "fouls", "fouled")


def _num(v) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if f != f else f


def _get(session: requests.Session, path: str, tries: int = 3, **params) -> list[dict]:
    """One ASA table. A list of rows, or raises after `tries` attempts."""
    last: Exception | None = None
    for attempt in range(tries):
        try:
            res = session.get(f"{API}/{path}", params=params, headers=HEADERS, timeout=60)
            res.raise_for_status()
            body = res.json()
            if not isinstance(body, list):
                raise ValueError(f"{path}: expected a list, got {type(body).__name__}")
            return body
        except (requests.RequestException, ValueError) as exc:
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"ASA {path} {params}: {last}")


def fetch_season(year: int, session: requests.Session) -> dict[str, list[dict]]:
    """The six tables one MLS regular season is built from."""
    common = {"season_name": year, "stage_name": STAGE, "split_by_teams": "true"}
    return {
        "xgoals": _get(session, "players/xgoals", **common),
        "penalties": _get(session, "players/xgoals", shot_pattern="Penalty", **common),
        "xpass": _get(session, "players/xpass", **common),
        "goals_added": _get(session, "players/goals-added", **common),
        "keepers": _get(session, "goalkeepers/xgoals", **common),
        "keeper_goals_added": _get(session, "goalkeepers/goals-added", **common),
    }


def fetch_names(session: requests.Session) -> tuple[dict[str, dict], dict[str, str]]:
    """({player id: the players-endpoint record}, {team id: team name})."""
    players = {p["player_id"]: p for p in _get(session, "players") if p.get("player_id")}
    teams = {t["team_id"]: t.get("team_name") or t.get("team_short_name") or t["team_id"]
             for t in _get(session, "teams") if t.get("team_id")}
    return players, teams


def _by_player(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in rows or []:
        if r.get("player_id"):
            out[r["player_id"]].append(r)
    return out


def _total(rows: list[dict], field: str) -> float:
    return sum(_num(r.get(field)) for r in rows)


def _goals_added(rows: list[dict]) -> dict[str, float]:
    """{action type: goals added above average}, summed over a player's clubs."""
    out: dict[str, float] = defaultdict(float)
    for r in rows:
        for action in r.get("data") or []:
            out[str(action.get("action_type"))] += _num(action.get("goals_added_above_avg"))
    return out


def build_rows(payload: dict[str, list[dict]], players: dict[str, dict],
               teams: dict[str, str], discipline: dict[str, dict] | None = None) -> list[dict]:
    """One row per player for an MLS season. ASA has one line per player
    per club (we ask for it that way, to name the clubs), so a traded
    player's lines are summed. `discipline` is {ASA player id: {yellow,
    red, fouls, fouled}} from ESPN, when there is one."""
    pens = _by_player(payload.get("penalties"))
    passes = _by_player(payload.get("xpass"))
    added = _by_player(payload.get("goals_added"))
    keepers = _by_player(payload.get("keepers"))
    keeper_added = _by_player(payload.get("keeper_goals_added"))
    rows = []
    for pid, lines in _by_player(payload.get("xgoals")).items():
        lines = sorted(lines, key=lambda r: -_num(r.get("minutes_played")))
        minutes = int(round(_total(lines, "minutes_played")))
        if minutes <= 0:
            continue
        pos = str(lines[0].get("general_position") or "")
        goals, xg = _total(lines, "goals"), _total(lines, "xgoals")
        row = {c: None for c in up.COLUMNS if c not in DISCIPLINE}
        row.update({
            "id": f"asa{pid}",
            "name": str((players.get(pid) or {}).get("player_name") or pid).strip(),
            "team": ", ".join(dict.fromkeys(
                str(teams.get(r.get("team_id"), r.get("team_id"))) for r in lines)),
            "league": "mls", "pos": pos, "group": GROUPS.get(pos), "min": minutes,
            "goals": int(round(goals)),
            "assists": int(round(_total(lines, "primary_assists"))),
            "shots": int(round(_total(lines, "shots"))),
            "sot": int(round(_total(lines, "shots_on_target"))),
            "key_passes": int(round(_total(lines, "key_passes"))),
            "xg": round(xg, 3), "xa": round(_total(lines, "xassists"), 3),
        })
        if payload.get("penalties") is not None:
            pen = pens.get(pid, [])
            row["npg"] = int(round(goals - _total(pen, "goals")))
            row["npxg"] = round(max(xg - _total(pen, "xgoals"), 0.0), 3)
        mine = passes.get(pid)
        if mine:
            row["games"] = int(round(_total(mine, "count_games"))) or None
            attempts = _total(mine, "attempted_passes")
            row["passes"] = int(round(attempts))
            row["pass_cmp"] = int(round(sum(
                _num(r.get("attempted_passes")) * _num(r.get("pass_completion_percentage"))
                for r in mine)))
            row["pass_oe"] = round(_total(mine, "passes_completed_over_expected"), 2)
        if pid in added:
            by_action = _goals_added(added[pid])
            for action, col in _ACTIONS.items():
                row[col] = round(by_action.get(action, 0.0), 3)
            row["gplus"] = round(sum(by_action.values()), 3)
        if pid in keepers:
            k = keepers[pid]
            row["saves"] = int(round(_total(k, "saves")))
            row["ga"] = int(round(_total(k, "goals_conceded")))
            # ASA's number is goals minus expected: flip it so up is good.
            row["goals_prevented"] = round(-_total(k, "goals_minus_xgoals_gk"), 3)
            if pid in keeper_added:
                row["gplus"] = round(sum(_goals_added(keeper_added[pid]).values()), 3)
        cards = (discipline or {}).get(pid)
        if cards:
            row.update({c: cards.get(c) for c in DISCIPLINE})
        rows.append(row)
    rows.sort(key=lambda r: (-r["min"], r["name"]))
    return rows


def main() -> int:
    this_year = date.today().year
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-season", type=int, default=this_year - 1)
    ap.add_argument("--all", action="store_true", help=f"every season from {FIRST_SEASON}")
    ap.add_argument("--out-dir", type=Path, default=up.OUT_DIR)
    ap.add_argument("--no-espn", action="store_true",
                    help="skip the ESPN cards-and-fouls join")
    args = ap.parse_args()

    first = FIRST_SEASON if args.all else args.from_season
    print(f"ASA MLS player seasons {first}-{this_year}...")
    wrote = 0
    with requests.Session() as session:
        try:
            players, teams = fetch_names(session)
        except RuntimeError as exc:
            print(f"  ! {exc}")
            print("Nothing fetched; committed player files untouched.")
            return 1
        for year in range(first, this_year + 1):
            try:
                payload = fetch_season(year, session)
            except RuntimeError as exc:
                print(f"  ! {year}: {exc}")
                continue
            discipline = None
            if not args.no_espn:
                from soccer.clubs.data import espn_players as espn
                minutes = {r["id"][3:]: r["min"] for r in build_rows(payload, players, teams)}
                discipline = espn.discipline_for_asa(year, players, minutes)
            rows = build_rows(payload, players, teams, discipline)
            if not rows:
                print(f"  ! {year}: no player lines (season not started?)")
                continue
            total = up.write_season(year, {"mls": rows}, args.out_dir, source=SOURCE_KEY)
            carded = sum(1 for r in rows if r.get("yellow") is not None)
            print(f"  + {year}: {len(rows)} MLS players ({carded} with ESPN cards), "
                  f"{total} rows in file")
            wrote += 1
    if not wrote:
        print("Nothing fetched; committed player files untouched.")
        return 1
    index = up.write_index(args.out_dir)
    print(f"index: {len(index['seasons'])} season file(s) in {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

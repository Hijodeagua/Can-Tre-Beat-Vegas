"""
NFL roster tracker: for every team and game, which regular linemen are out,
how much rookies play, and which of the team's best players are available.

    python -m NFL.data.availability                # refresh this season
    python -m NFL.data.availability --from 2018    # backfill

Writes `data/nfl/roster_tracker.csv` (one row per season, week, team) and
`data/nfl/roster_tracker_players/<season>.csv` (the names behind each count).
Sources are nflverse release files (snap_counts, weekly_rosters, injuries,
players), cached under `data/nfl/raw/availability/`, which git ignores.

What each number may see, for a game in week W:

- **Snaps**: only games played before this one. Same-game snaps are never
  read, because a starter hurt in the first quarter would look absent.
  An upcoming game stays blank until the team's latest finished game is in
  the file, so a feed that runs behind never passes off old lineups as new.
- **Injury report**: week W's report, and only rows stamped before kickoff.
- **Roster status**: week W's roster (the latest earlier week of the season
  until week W's is published).
- **Honors**: All-Pro and Pro Bowl from earlier seasons, and the preseason
  Top 100, weighted as in `NFL/model/v2/squad.py`.

Definitions:

- **Regular lineman**: the five highest average offensive snap shares over
  the team's previous three games (a missed game counts as zero), each
  above 30 percent, and still on the team. Early in a season the window
  reaches back into last season.
- **Out**: Out or Doubtful on the report, or on a reserve list.
  Questionable is stored in the player file and does not count. Game-day
  inactives do not count either: they post 90 minutes before kickoff.
- **Best players out** (`stars_out`): how many of the team's top five are
  out. `stars_out_qb` is the part of that count who are quarterbacks. A
  quarterback outside the top five is not in either number.
- **Rookie**: `years_exp == 0`. Shares use this season's games only.

`as_of` is when the row's information was known, always before kickoff.
`as_of_basis` says how that is known: `live` (this run happened before
kickoff), `report_timestamp` (newest stamp on the team's report, 2018-24),
or `league_deadline` (the 2025 and later files carry no stamps, so the
league's 4 PM ET filing deadline is used). A blank count means unknown.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

from common import freshness
from common import player_pages as pp
from common import roster_tracker as rt
from NFL.elo.engine import load_games
from NFL.elo.teams import canonical
from NFL.model.v2 import squad

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO = "nflverse/nflverse-data"
CACHE = REPO_ROOT / "data" / "nfl" / "raw" / "availability"
OUT_CSV = REPO_ROOT / "data" / "nfl" / "roster_tracker.csv"
PLAYERS_DIR = REPO_ROOT / "data" / "nfl" / "roster_tracker_players"

FIRST_SEASON = 2018
WINDOW = 3                    # games behind a "regular starter"
MIN_SHARE = 0.30
N_OL = 5
N_STARS = 5
STAR_GAMES = 8                # games behind a star's own snap share
SNAP_TOLERANCE_DAYS = 4

OL_POSITIONS = {"T", "G", "C", "OL", "OT", "OG"}
OUT_REPORT = {"Out", "Doubtful"}
OUT_ROSTER = {"RES", "PUP", "SUS", "RSN", "RSR", "NWT", "EXE"}
# Not the team's player that week, so neither a regular nor "out".
SPECIALISTS = {"K", "P", "LS"}   # never a "best player" here
OFF_ROSTER = {"CUT", "DEV", "TRD", "TRC", "TRT", "RET", "UFA", "E01"}

KEYS = ["season", "week", "team"]
COLUMNS = KEYS + [
    "game_id", "opponent", "kickoff",
    "ol_out", "ol_out_names", "ol_regulars", "ol_returning_starters",
    "young_snap_share", "young_snap_share_ol", "young_quality",
    "stars_out", "stars_out_qb", "stars_out_names", "star_score_available", "star_score_missing",
    "as_of", "as_of_basis", "source_ok",
]
PLAYER_COLUMNS = KEYS + ["role", "player_id", "name", "pos", "value", "status", "out",
                         "draft_number"]


# --------------------------------------------------------------------------
# small pieces
# --------------------------------------------------------------------------
def draft_value(pick) -> float:
    """1.0 for the first pick, falling with the log of the pick to 0 at the
    end of the draft. Undrafted (blank upstream) is 0."""
    if pick is None or pick != pick or pick <= 0:
        return 0.0
    return max(0.0, 1.0 - math.log(float(pick)) / math.log(262.0))


def kickoffs(games: pd.DataFrame) -> pd.Series:
    """UTC kickoff per game. A blank time reads as 1 PM ET."""
    t = games["gametime"].replace("", "13:00").fillna("13:00")
    return (pd.to_datetime(games["date"] + " " + t)
            .dt.tz_localize("America/New_York").dt.tz_convert("UTC"))


def report_deadline(kickoff: pd.Timestamp) -> pd.Timestamp:
    """When final game statuses are due: 4 PM ET, the day before a Thursday
    or Friday game and two days before any other."""
    et = kickoff.tz_convert("America/New_York")
    back = 1 if et.dayofweek in (3, 4) else 2
    day = et.normalize().tz_localize(None) - pd.Timedelta(days=back)
    return (day + pd.Timedelta(hours=16)).tz_localize("America/New_York").tz_convert("UTC")


def honors(season: int, awards: dict[str, pd.DataFrame]) -> dict[str, float]:
    """{pfr_id: score} known before `season`: the All-Pro recency weight,
    plus 1 for a recent Pro Bowl, plus 1 for the preseason Top 100. When this
    season's Top 100 is not in the repo the newest earlier list stands in."""
    score: dict[str, float] = defaultdict(float)
    ap = awards["allpro"]
    if len(ap):
        prior = ap[ap["season"] < season].dropna(subset=["pfr_id"])
        for pid, last in prior.groupby("pfr_id")["season"].max().items():
            score[pid] += squad._honor_weight(season - int(last))
    pb = awards["probowl"]
    if len(pb):
        for pid in pb.loc[(pb["season"] < season)
                          & (pb["season"] >= season - squad.PROBOWL_LOOKBACK), "pfr_id"].dropna().unique():
            score[pid] += 1.0
    top = awards["top100"]
    if len(top):
        top = top[top["season"] <= season]
        for pid in top.loc[top["season"] == top["season"].max(), "pfr_id"].dropna().unique():
            score[pid] += 1.0
    return score


# --------------------------------------------------------------------------
# the tables
# --------------------------------------------------------------------------
def _prepare_snaps(snaps: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    ids = players.dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id")
    s = snaps.copy()
    s["team"] = s["team"].map(canonical)
    s["pid"] = s["pfr_player_id"].map(ids.set_index("pfr_id")["gsis_id"])
    s["share"] = s[["offense_pct", "defense_pct"]].max(axis=1)
    return s.dropna(subset=["pid"])


def _prepare_rosters(rosters: pd.DataFrame) -> pd.DataFrame:
    r = rosters.dropna(subset=["gsis_id"]).copy()
    r["team"] = squad._norm_team(r["team"]).map(canonical)
    r["status"] = r["status"].astype(str).str.upper()
    # A player listed twice in a week keeps his on-team row.
    r["_off"] = r["status"].isin(OFF_ROSTER)
    return (r.sort_values("_off").drop_duplicates(["season", "week", "team", "gsis_id"])
            .drop(columns="_off"))


def _by(frame: pd.DataFrame | None, keys: list[str]) -> dict:
    return {} if frame is None else {k: g for k, g in frame.groupby(keys)}


def _rows_by(frame: pd.DataFrame | None, keys: list[str], cols: list[str]) -> dict[tuple, list]:
    """{key: [row, ...]} with only the columns the row builder reads."""
    out: dict[tuple, list] = defaultdict(list)
    if frame is not None:
        for r in frame[keys + [c for c in cols if c not in keys]].itertuples(index=False):
            out[tuple(r[:len(keys)])].append(r)
    return dict(out)


def build(games: pd.DataFrame, snaps: pd.DataFrame | None, rosters: pd.DataFrame | None,
          injuries: pd.DataFrame | None, players: pd.DataFrame,
          awards: dict[str, pd.DataFrame], seasons: list[int], now: pd.Timestamp,
          injuries_updated: pd.Timestamp | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(team table, player table) for `seasons`, through the next week with a
    game still to play. Any feed may be None: its columns come out blank.
    `injuries_updated` is the feed's own refresh time, which decides whether
    an upcoming game's final report can be in the file yet."""
    g = games.copy()
    g["kickoff"] = kickoffs(g)
    g = g.sort_values(["kickoff", "game_id"])
    sides = pd.concat([
        g[["season", "week", "game_id", "kickoff", "completed", f"{a}_team", f"{b}_team"]]
        .rename(columns={f"{a}_team": "team", f"{b}_team": "opponent"})
        for a, b in (("home", "away"), ("away", "home"))]).sort_values(["kickoff", "game_id"])

    snaps = None if snaps is None else _prepare_snaps(snaps, players)
    rosters = None if rosters is None else _prepare_rosters(rosters)
    if injuries is not None:
        injuries = injuries.dropna(subset=["gsis_id"]).copy()
        injuries["team"] = injuries["team"].map(canonical)
        injuries[["season", "week"]] = injuries[["season", "week"]].astype(int)

    snaps_by = _rows_by(snaps, ["game_id", "team"],
                        ["pid", "position", "offense_pct", "defense_pct", "share"])
    roster_by = _rows_by(rosters, ["season", "week", "team"],
                         ["gsis_id", "status", "full_name", "position", "years_exp", "draft_number"])
    injury_by = _by(injuries, ["season", "week", "team"])
    pfr_of = players.dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("gsis_id") \
        .set_index("gsis_id")["pfr_id"].to_dict()

    honor_by = {s: honors(s, awards) for s in seasons}
    season_ol: dict[tuple, dict] = defaultdict(lambda: defaultdict(float))
    recent: dict[str, list] = defaultdict(list)          # pid -> snap shares, oldest first
    past: dict[str, list] = defaultdict(list)            # team -> (season, game_id) played
    rows, people = [], []

    pending = g[~g["completed"].astype(bool) & (g["kickoff"] > now - pd.Timedelta(days=2))]
    horizon = (int(pending.iloc[0]["season"]), int(pending.iloc[0]["week"])) if len(pending) else (9999, 99)

    # Games sharing a kickoff are featured together, then added to history.
    for kickoff, slot in sides.groupby("kickoff", sort=True):
        for t in slot.itertuples(index=False):
            key = (int(t.season), int(t.week))
            if key[0] in honor_by and key <= horizon:
                row, ppl = _team_row(t, key, past[t.team], snaps_by, roster_by, injury_by,
                                     injuries is not None, season_ol, recent, honor_by[key[0]],
                                     pfr_of, now, injuries_updated)
                rows.append(row); people.extend(ppl)
        for t in slot.itertuples(index=False):
            if not t.completed:
                continue
            past[t.team].append((int(t.season), t.game_id))
            s = snaps_by.get((t.game_id, t.team))
            if s is None:
                continue
            for r in s:
                if r.share > 0:
                    recent[r.pid].append(float(r.share))
                if r.position in OL_POSITIONS:
                    season_ol[(int(t.season), t.team)][r.pid] += float(r.offense_pct)
    return pd.DataFrame(rows, columns=COLUMNS), pd.DataFrame(people, columns=PLAYER_COLUMNS)


def _team_row(t, key, history, snaps_by, roster_by, injury_by, have_injuries, season_ol,
              recent, honor, pfr_of, now, injuries_updated) -> tuple[dict, list[dict]]:
    season, week = key
    row = {"season": season, "week": week, "team": t.team, "game_id": t.game_id,
           "opponent": t.opponent, "kickoff": rt.iso(t.kickoff)}
    base = {"season": season, "week": week, "team": t.team}
    people: list[dict] = []

    # --- who is on the team ------------------------------------------------
    roster = next((roster_by[(season, w, t.team)] for w in range(week, 0, -1)
                   if (season, w, t.team) in roster_by), None)
    ros = {} if roster is None else {
        r.gsis_id: r for r in roster if r.status not in OFF_ROSTER}

    # --- the injury report, as it stood before kickoff ----------------------
    upcoming = t.kickoff > now
    deadline = report_deadline(t.kickoff)
    report = injury_by.get((season, week, t.team))
    stamp = None
    if report is not None and "date_modified" in report.columns:
        dated = report["date_modified"].notna()
        report = report[~dated | (report["date_modified"] < t.kickoff)]
        stamp = report["date_modified"].max() if len(report) else None
    final = have_injuries and report is not None and len(report) > 0
    if final and upcoming:
        # Practice reports appear days before game statuses do. Until the
        # feed has refreshed past the deadline, "no one is Out" means
        # "not filed yet".
        final = injuries_updated is not None and injuries_updated > deadline
    status = dict(zip(report["gsis_id"], report["report_status"])) if final else {}

    def is_out(pid) -> tuple[bool, str]:
        said = status.get(pid)
        said = said if isinstance(said, str) and said.strip() else None
        if said in OUT_REPORT:
            return True, said
        if ros[pid].status in OUT_ROSTER:
            return True, ros[pid].status
        return False, said or ros[pid].status

    known = bool(ros) and final

    def listed(out: bool, why: str) -> dict:
        """Before the report is filed only the reserve lists are certain."""
        return {"status": why, "out": out} if known or out else {"status": None, "out": None}

    # --- regular linemen, from the previous three games only ----------------
    window = history[-WINDOW:]
    seen = [(s, snaps_by[(gid, t.team)]) for s, gid in window if (gid, t.team) in snaps_by]
    # One missing game in the window is fine for a past row. For a game still
    # ahead, the missing game must not be the latest: the feed is behind.
    behind = upcoming and bool(history) and (history[-1][1], t.team) not in snaps_by
    enough = len(seen) >= max(1, len(window) - 1) and bool(window) and not behind
    regulars: list[tuple[str, float]] = []
    if enough and ros:
        share: dict[str, float] = defaultdict(float)
        for _, s in seen:
            for r in s:
                if r.position in OL_POSITIONS:
                    share[r.pid] += float(r.offense_pct) / len(seen)
        regulars = sorted(((p, v) for p, v in share.items() if v > MIN_SHARE and p in ros),
                          key=lambda x: (-x[1], x[0]))[:N_OL]
    if regulars:
        row["ol_regulars"] = len(regulars)
        last = season_ol.get((season - 1, t.team))
        if last:
            top = set(sorted(last, key=lambda p: (-last[p], p))[:N_OL])
            row["ol_returning_starters"] = sum(p in top for p, _ in regulars)
        missing = []
        for pid, v in regulars:
            out, why = is_out(pid)
            people.append({**base, "role": "OL", "player_id": pid, "name": ros[pid].full_name,
                           "pos": ros[pid].position, "value": round(v, 3),
                           **listed(out, why)})
            if out:
                missing.append(ros[pid].full_name)
        if known:
            row["ol_out"], row["ol_out_names"] = len(missing), "; ".join(missing)

    # --- rookies, this season's games only -----------------------------------
    this = [s for yr, s in seen if yr == season]
    if this and ros and enough:
        rookies = {p for p, r in ros.items() if r.years_exp == 0}
        total = young = ol_total = ol_young = 0.0
        by: dict[str, float] = defaultdict(float)
        for s in this:
            for r in s:
                v = float(r.offense_pct) + float(r.defense_pct)
                total += v
                ol = float(r.offense_pct) if r.position in OL_POSITIONS else 0.0
                ol_total += ol
                if r.pid in rookies and v > 0:
                    young += v; ol_young += ol; by[r.pid] += v / len(this)
        if total > 0:
            row["young_snap_share"] = round(young / total, 4)
        if ol_total > 0:
            row["young_snap_share_ol"] = round(ol_young / ol_total, 4)
        if by:
            weight = sum(by.values())
            row["young_quality"] = round(
                sum(v * draft_value(ros[p].draft_number) for p, v in by.items()) / weight, 4)
        for pid, v in sorted(by.items(), key=lambda x: -x[1]):
            people.append({**base, "role": "ROOKIE", "player_id": pid, "name": ros[pid].full_name,
                           "pos": ros[pid].position, "value": round(v, 3),
                           "draft_number": ros[pid].draft_number})

    # --- best players ---------------------------------------------------------
    if ros and history and not behind:
        def score(pid) -> float:
            shares = recent[pid][-STAR_GAMES:] if pid in recent else []
            return honor.get(pfr_of.get(pid), 0.0) + (sum(shares) / len(shares) if shares else 0.0)
        stars = sorted(((p, score(p)) for p, r in ros.items() if r.position not in SPECIALISTS),
                       key=lambda x: (-x[1], x[0]))[:N_STARS]
        gone, gone_qb, here, away = [], 0, 0.0, 0.0
        for rank, (pid, v) in enumerate(stars, 1):
            out, why = is_out(pid)
            people.append({**base, "role": f"STAR{rank}", "player_id": pid,
                           "name": ros[pid].full_name, "pos": ros[pid].position,
                           "value": round(v, 3), **listed(out, why)})
            if out:
                gone.append(ros[pid].full_name); away += v
                gone_qb += ros[pid].position == "QB"
            else:
                here += v
        if known:
            row.update(stars_out=len(gone), stars_out_qb=gone_qb, stars_out_names="; ".join(gone),
                       star_score_available=round(here, 3), star_score_missing=round(away, 3))

    if upcoming:
        row["as_of"], row["as_of_basis"] = rt.iso(now), rt.LIVE
    elif stamp is not None and not pd.isna(stamp):
        row["as_of"], row["as_of_basis"] = rt.iso(stamp), "report_timestamp"
    else:
        row["as_of"], row["as_of_basis"] = rt.iso(deadline), "league_deadline"
    row["source_ok"] = bool(known and "ol_out" in row and "stars_out" in row)
    return row, people


# --------------------------------------------------------------------------
# files
# --------------------------------------------------------------------------
def load_feeds(seasons: list[int], current: int, cache: Path = CACHE) -> dict:
    """The raw files for `seasons` plus the one before. The current season is
    downloaded again every run; a failure there leaves that feed None."""
    want = range(min(seasons) - 1, max(seasons) + 1)
    out: dict = {}
    for name, tag, stem in (("snaps", "snap_counts", "snap_counts"),
                            ("rosters", "weekly_rosters", "roster_weekly"),
                            ("injuries", "injuries", "injuries")):
        frames = []
        for y in want:
            f = pp.read_parquet(rt.download(REPO, tag, f"{stem}_{y}.parquet", cache, refresh=y == current))
            if f is not None:
                frames.append(f)
            elif y in seasons:
                print(f"  ! {name} {y}: missing, its columns stay blank")
        out[name] = pd.concat(frames, ignore_index=True) if frames else None
    out["players"] = pp.read_parquet(rt.download(REPO, "players", "players.parquet", cache, refresh=True))
    stamp = rt.download(REPO, "injuries", "timestamp.json", cache, refresh=True)
    out["injuries_updated"] = parse_stamp(stamp.read_text()) if stamp else None
    return out


def parse_stamp(text: str) -> pd.Timestamp | None:
    """nflverse's `{"last_updated": "2026-12-28 12:01:26 EST"}` as UTC."""
    try:
        when = json.loads(text)["last_updated"]
        when = when[0] if isinstance(when, list) else when
        day, clock, _ = when.split(" ")
        return pd.Timestamp(f"{day} {clock}").tz_localize("America/New_York", ambiguous=False).tz_convert("UTC")
    except (ValueError, KeyError, TypeError):
        return None


def load_tracker(path: Path = OUT_CSV) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNS)


def coverage(table: pd.DataFrame) -> pd.DataFrame:
    return table.groupby("season").agg(
        team_games=("team", "size"), ol_out=("ol_out", lambda x: x.notna().mean()),
        five_regulars=("ol_regulars", lambda x: (x == 5).mean()),
        rookies=("young_snap_share", lambda x: x.notna().mean()),
        stars=("stars_out", lambda x: x.notna().mean()),
        mean_ol_out=("ol_out", "mean"), mean_stars_out=("stars_out", "mean")).round(3)


def main() -> int:
    games = load_games()
    current = int(games["season"].max())
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from", dest="first", type=int, default=current)
    args = ap.parse_args()
    seasons = list(range(max(args.first, FIRST_SEASON), current + 1))

    now = rt.utc_now()
    feeds = load_feeds(seasons, current)
    if feeds["players"] is None:
        print("players.parquet unavailable; tracker left as it is")
        return 1
    played = games[games["completed"].astype(bool)]
    if feeds["snaps"] is not None:
        dates = feeds["snaps"].merge(games[["game_id", "date"]], on="game_id")
        report = freshness.check("nflverse snap counts", dates, "date", played["date"].max(),
                                 SNAP_TOLERANCE_DAYS)
        freshness.gate(report)      # the log line; `_team_row` blanks each team that is behind
    print(f"   injury feed last refreshed {rt.iso(feeds['injuries_updated'])}; run at {rt.iso(now)}")

    table, people = build(games, feeds["snaps"], feeds["rosters"], feeds["injuries"],
                          feeds["players"], squad.load_awards(), seasons, now,
                          feeds["injuries_updated"])
    old = load_tracker()
    merged, frozen = rt.merge_season(old, table, KEYS, now)
    PLAYERS_DIR.mkdir(parents=True, exist_ok=True)
    for season in seasons:
        path = PLAYERS_DIR / f"{season}.csv"
        fresh = people[people["season"] == season]
        if frozen and path.exists():
            prev = pd.read_csv(path)
            keep = [tuple(k) in frozen for k in prev[KEYS].to_numpy().tolist()]
            drop = [tuple(k) in frozen for k in fresh[KEYS].to_numpy().tolist()]
            fresh = pd.concat([fresh[[not d for d in drop]], prev[keep]], ignore_index=True)
        rt.write_csv(fresh.sort_values(["week", "team", "role", "player_id"]), path)
    rt.write_csv(merged[COLUMNS], OUT_CSV)
    print(f"wrote {OUT_CSV.relative_to(REPO_ROOT)}: {len(merged)} rows, {len(frozen)} frozen at kickoff")
    ahead = merged[pd.to_datetime(merged["kickoff"], utc=True) > now]
    print(f"   {len(ahead)} team-games ahead, {int((~ahead['source_ok'].astype(bool)).sum())} incomplete (left blank)")
    print(coverage(merged[merged["season"].isin(seasons)]).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())

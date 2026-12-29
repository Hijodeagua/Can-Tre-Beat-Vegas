"""
College football roster tracker: missing linemen, freshman quality, and
whether each team's best players are playing. FBS teams only.

    python -m CFB.data.availability                # refresh this season
    python -m CFB.data.availability --from 2014    # backfill

Writes `data/college_football/roster_tracker.csv` (one row per team-game)
and `data/college_football/roster_tracker_players/<season>.csv` (the names).
Sources are SportsDataverse release files, cached under
`data/college_football/raw/availability/`, which git ignores.

There is no public college injury report in these files, so **"out" here
means "missed the team's last game"**: a regular lineman who did not start
it, or a best player with no carry, target or pass attempt in it. That is
known before kickoff, but it cannot tell an injury from a benching, and it
is a week behind the news.

What the sources allow:

- **Starters** (`starter` in the game rosters) exist from 2025 on and only
  for some games. `ol_out`, `ol_returning_starters`, `fr_starters*` and
  `young_quality` are blank wherever they are missing.
- **Class year** in the roster files is the player's class when the file was
  last built, not in that season: about 80 percent of the 2004-13 players
  read as seniors. "FR" is therefore trusted from 2025 on only.
- **True freshman** is a player in that season's recruiting class, matched
  on team and folded name; ambiguous names are dropped. This works in every
  season, so the history columns (`fr_touch_share`, `fr_touch_quality`,
  `fr_class_grade`) use it.
- **Best players** are ranked on usage share plus EPA per game through the
  previous game, blended with last season. Linemen and defenders have no
  public per-player numbers, so they cannot make the list. Linemen are
  listed in the player file by starts and recruiting grade.

`as_of` is the run time for a row captured before kickoff (`live`);
otherwise the kickoff of the last game the row could see (`last_game`), or
August 1 for a season opener (`preseason`). A blank count means unknown.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

from CFB.data.fetch_schedule import load_games
from CFB.data.teams import FBS
from CFB.players.export import GROUPS, fold
from common import player_pages as pp
from common import roster_tracker as rt

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO = "sportsdataverse/sportsdataverse-data"
CACHE = REPO_ROOT / "data" / "college_football" / "raw" / "availability"
OUT_CSV = REPO_ROOT / "data" / "college_football" / "roster_tracker.csv"
PLAYERS_DIR = REPO_ROOT / "data" / "college_football" / "roster_tracker_players"

FIRST_SEASON = 2014           # first season with full rosters
STARTERS_FROM = 2025          # `starter` flag and class year usable from here
WINDOW = 3
N_STARS = 5
PRIOR_GAMES = 4.0             # last season counts as this many games
MIN_USAGE = 0.05              # below this a player has no role to be missed from
STARTERS_PER_GAME = (20, 23)
CLASS_SIZE = 15
AHEAD = pd.Timedelta(days=8)

KEYS = ["season", "season_type", "week", "team", "game_id"]
COLUMNS = KEYS + [
    "team_id", "opponent", "kickoff",
    "ol_out", "ol_out_names", "ol_regulars", "ol_returning_starters",
    "fr_starters", "fr_starters_ol", "young_quality",
    "fr_touch_share", "fr_touch_quality", "fr_class_grade",
    "returning_production", "returning_estimated",
    "stars_out", "stars_out_names", "star_score_available", "star_score_missing",
    "as_of", "as_of_basis", "source_ok",
]
PLAYER_COLUMNS = KEYS + ["role", "player_id", "name", "pos", "value", "status", "out",
                         "grade", "class", "true_freshman"]
FEEDS = {
    "passing": ("espn_cfb_adv_passing", "adv_passing"),
    "rushing": ("espn_cfb_adv_rushing", "adv_rushing"),
    "receiving": ("espn_cfb_adv_receiving", "adv_receiving"),
    "box": ("espn_cfb_player_box", "player_box"),
    "rosters": ("espn_cfb_rosters", "cfb_rosters"),
    "recruits": ("cfb_recruits", "cfb_recruits"),
    "returning": ("cfb_returning_production", "cfb_returning_production"),
    "game_rosters": ("espn_cfb_game_rosters", "game_rosters"),
}


def name_key(name) -> str:
    """Folded name without a generational suffix: 'Marvin Harrison Jr.' and
    'Marvin Harrison' are one player on one team."""
    return fold(re.sub(r"\s+(jr|sr|ii|iii|iv|v)\.?$", "", str(name or "").strip(), flags=re.I))


# --------------------------------------------------------------------------
# season tables
# --------------------------------------------------------------------------
def recruit_grades(recruits: pd.DataFrame | None) -> dict[tuple, float]:
    """{(team_id, name key): 247 grade}, names shared by two recruits on one
    team dropped. An ungraded recruit is kept with NaN: still a freshman."""
    if recruits is None:
        return {}
    r = recruits.dropna(subset=["team_id"]).copy()
    r["key"] = r["player_name"].map(name_key)
    r["team_id"] = r["team_id"].astype(int)
    r = r.drop_duplicates(["team_id", "key"], keep=False)
    return {(t, k): float(g) for t, k, g in zip(r["team_id"], r["key"], r["grade"])}


def class_grades(recruits: pd.DataFrame | None) -> dict[int, float]:
    """{team_id: mean grade of its CLASS_SIZE best graded signees}."""
    if recruits is None:
        return {}
    r = recruits.dropna(subset=["team_id", "grade"]).sort_values("grade", ascending=False)
    return {int(t): float(g["grade"].head(CLASS_SIZE).mean()) for t, g in r.groupby("team_id")
            if len(g) >= 5}


def usage_table(feeds: dict) -> pd.DataFrame:
    """One row per player-game: opportunities, usage share, EPA. The three
    play-by-play tables name players but carry no id, so ids come from the
    season's box score on (team, name); the rest keep a team-name id."""
    parts = []
    for kind, player, n in (("passing", "passer_player_name", "Att"),
                            ("rushing", "rusher_player_name", "Car"),
                            ("receiving", "receiver_player_name", "Tar")):
        t = feeds.get(kind)
        if t is None:
            return pd.DataFrame(columns=["game_id", "team_id", "pid", "name", "opp", "share", "epa"])
        t = t.dropna(subset=[player, "pos_team_id"])
        p = pd.DataFrame({"game_id": t["game_id"].astype("int64"), "team_id": t["pos_team_id"].astype(int),
                          "name": t[player].astype(str), "opp": pd.to_numeric(t[n], errors="coerce").fillna(0.0),
                          "epa": pd.to_numeric(t["EPA"], errors="coerce").fillna(0.0)})
        p["share"] = p["opp"] / p.groupby(["game_id", "team_id"])["opp"].transform("sum").clip(lower=1.0)
        parts.append(p)
    u = pd.concat(parts, ignore_index=True)
    u["key"] = u["name"].map(name_key)
    u = u.groupby(["game_id", "team_id", "key"], as_index=False).agg(
        name=("name", "first"), opp=("opp", "sum"), share=("share", "sum"), epa=("epa", "sum"))
    ids: dict[tuple, str] = {}
    box = feeds.get("box")
    if box is not None:
        b = box.dropna(subset=["athlete_id", "team_id"])[["team_id", "athlete_id", "athlete_name"]].drop_duplicates()
        b["key"] = b["athlete_name"].map(name_key)
        b = b.drop_duplicates(["team_id", "athlete_id"]).drop_duplicates(["team_id", "key"], keep=False)
        ids = {(int(t), k): str(int(a)) for t, k, a in zip(b["team_id"], b["key"], b["athlete_id"])}
    u["pid"] = [ids.get((t, k), f"{t}:{k}") for t, k in zip(u["team_id"], u["key"])]
    return u


def starter_table(feeds: dict, season: int) -> dict[tuple, list]:
    """{(game_id, team_id): [starter, ...]} for team-games whose starter
    list is complete; anything partial is left out."""
    gr, ros = feeds.get("game_rosters"), feeds.get("rosters")
    if season < STARTERS_FROM or gr is None or ros is None or "starter" not in gr.columns:
        return {}
    pos = ros.drop_duplicates("athlete_id").set_index("athlete_id")["position_abbreviation"]
    s = gr.loc[gr["starter"].fillna(False).astype(bool),
               ["game_id", "team_id", "athlete_id", "full_name", "experience_abbreviation"]].copy()
    s = s.drop_duplicates(["game_id", "team_id", "athlete_id"])
    s["pos"] = s["athlete_id"].map(pos)
    s["ol"] = s["pos"].map(lambda p: GROUPS.get(str(p).upper()) == "OL")
    out = {}
    for key, g in s.groupby(["game_id", "team_id"]):
        if STARTERS_PER_GAME[0] <= len(g) <= STARTERS_PER_GAME[1] and g["ol"].sum() >= 4:
            out[(int(key[0]), int(key[1]))] = list(g.itertuples(index=False))
    return out


def totals(usage: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """{player id: (usage share, EPA) per team game} over a season."""
    if usage.empty:
        return {}
    games = usage.groupby("team_id")["game_id"].nunique()
    t = usage.groupby(["pid", "team_id"], as_index=False)[["share", "epa"]].sum()
    n = t["team_id"].map(games)
    t["share"], t["epa"] = t["share"] / n, t["epa"] / n
    t = t.sort_values("share").drop_duplicates("pid", keep="last")
    return {p: (s, e) for p, s, e in zip(t["pid"], t["share"], t["epa"])}


# --------------------------------------------------------------------------
# the tables
# --------------------------------------------------------------------------
def build_season(season: int, games: pd.DataFrame, feeds: dict, prior: dict,
                 now: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both tables for one season. `feeds` and `prior` map FEEDS names to a
    frame or None, for this season and the one before."""
    g = games[games["season"] == season].copy()
    g["kickoff"] = pd.to_datetime(g["start_utc"], utc=True)
    sides = pd.concat([
        g[["game_id", "season", "season_type", "week", "kickoff", "completed",
           f"{a}_team", f"{a}_id", f"{a}_division", f"{b}_team"]]
        .rename(columns={f"{a}_team": "team", f"{a}_id": "team_id",
                         f"{a}_division": "division", f"{b}_team": "opponent"})
        for a, b in (("home", "away"), ("away", "home"))])
    sides = sides[(sides["division"] == FBS) & sides["team_id"].notna()
                  & (sides["completed"].astype(bool) | (sides["kickoff"] <= now + AHEAD))]
    sides = sides.sort_values(["kickoff", "game_id"])

    grades, classes = recruit_grades(feeds.get("recruits")), class_grades(feeds.get("recruits"))
    ret = feeds.get("returning")
    returning = {} if ret is None else {
        int(r.team_id): (float(r.overall_returning), bool(r.is_estimated))
        for r in ret.itertuples(index=False)}
    usage = usage_table(feeds)
    by_game = {(int(a), int(b)): x for (a, b), x in usage.groupby(["game_id", "team_id"])}
    last_year = totals(usage_table(prior))
    starters = starter_table(feeds, season)

    roster: dict[int, dict[str, object]] = defaultdict(dict)
    if feeds.get("rosters") is not None:
        cols = ["team_id", "athlete_id", "full_name", "position_abbreviation", "experience_abbreviation"]
        for r in feeds["rosters"][cols].itertuples(index=False):
            roster[int(r.team_id)][str(int(r.athlete_id))] = r

    # Last season's regular line: started at least half the listed games.
    old_line: dict[int, set] = {}
    seen: dict[int, list] = defaultdict(list)
    for (_, tid), players in starter_table(prior, season - 1).items():
        seen[tid].append({str(int(p.athlete_id)) for p in players if p.ol})
    for tid, lines in seen.items():
        if len(lines) >= 3:
            old_line[tid] = {p for p in set().union(*lines) if sum(p in x for x in lines) * 2 >= len(lines)}

    rows, people = [], []
    for tid, team_games in sides.groupby("team_id"):
        tid = int(tid)
        ctx = dict(tid=tid, season=season, grades=grades, usage=by_game, starters=starters,
                   roster=roster.get(tid, {}), last_year=last_year, old_line=old_line.get(tid),
                   klass=classes.get(tid), returning=returning.get(tid), now=now)
        history: list = []
        for t in team_games.itertuples(index=False):
            row, ppl = _team_row(t, history, **ctx)
            rows.append(row); people.extend(ppl)
            if t.completed:
                history.append(t)
    return pd.DataFrame(rows, columns=COLUMNS), pd.DataFrame(people, columns=PLAYER_COLUMNS)


def _team_row(t, history, *, tid, season, grades, usage, starters, roster, last_year,
              old_line, klass, returning, now) -> tuple[dict, list[dict]]:
    base = {"season": season, "season_type": t.season_type, "week": int(t.week),
            "team": t.team, "game_id": int(t.game_id)}
    row = {**base, "team_id": tid, "opponent": t.opponent, "kickoff": rt.iso(t.kickoff)}
    people: list[dict] = []
    if klass is not None:
        row["fr_class_grade"] = round(klass, 2)
    if returning is not None:
        row["returning_production"], row["returning_estimated"] = round(returning[0], 4), returning[1]

    def bio(pid, name) -> dict:
        r = roster.get(pid)
        key = (tid, name_key(r.full_name if r is not None else name))
        grade = grades.get(key)
        return {"pos": None if r is None else r.position_abbreviation,
                "class": r.experience_abbreviation if r is not None and season >= STARTERS_FROM else None,
                "grade": None if grade is None or grade != grade else round(grade, 1),
                "true_freshman": key in grades}

    # --- the line and freshman starters: the previous game must be listed ----
    lists = [starters.get((int(h.game_id), tid)) for h in history[-(WINDOW + 1):]]
    if lists and lists[-1] is not None:
        latest = lists[-1]
        fresh = []
        for p in latest:
            pid = str(int(p.athlete_id))
            b = bio(pid, p.full_name)
            if p.experience_abbreviation == "FR":
                fresh.append((p, b))
                people.append({**base, "role": "FR_STARTER", "player_id": pid, "name": p.full_name,
                               **b, "class": "FR"})
        row["fr_starters"] = len(fresh)
        row["fr_starters_ol"] = sum(p.ol for p, _ in fresh)
        graded = [b["grade"] for _, b in fresh if b["grade"] is not None]
        if graded:
            row["young_quality"] = round(sum(graded) / len(graded), 2)
        before = [x for x in lists[:-1] if x is not None]
        if len(before) >= 2:
            starts: dict[str, int] = defaultdict(int)
            names = {}
            for x in before:
                for p in x:
                    if p.ol:
                        starts[str(int(p.athlete_id))] += 1
                        names[str(int(p.athlete_id))] = p.full_name
            regulars = sorted((p for p, n in starts.items() if n >= 2), key=lambda p: (-starts[p], p))[:5]
            on = {str(int(p.athlete_id)) for p in latest}
            missing = [names[p] for p in regulars if p not in on]
            for p in regulars:
                people.append({**base, "role": "OL", "player_id": p, "name": names[p], "value": starts[p],
                               "status": "started last game" if p in on else "did not start last game",
                               "out": p not in on, **bio(p, names[p])})
            row.update(ol_regulars=len(regulars), ol_out=len(missing), ol_out_names="; ".join(missing))
    if old_line and roster:
        row["ol_returning_starters"] = sum(p in roster for p in old_line)

    # --- true freshmen in the offence, last three games ----------------------
    played = [usage.get((int(h.game_id), tid)) for h in history]
    recent = [u for u in played[-WINDOW:] if u is not None]
    if recent and grades:
        total = young = weight = graded_sum = 0.0
        for u in recent:
            for key, opp in zip(u["key"], u["opp"]):
                total += opp
                if (tid, key) in grades:
                    young += opp
                    gr = grades[(tid, key)]
                    if gr == gr:
                        weight += opp; graded_sum += opp * gr
        if total > 0:
            row["fr_touch_share"] = round(young / total, 4)
        if weight > 0:
            row["fr_touch_quality"] = round(graded_sum / weight, 2)

    # --- best players ----------------------------------------------------------
    now_stats: dict[str, list] = defaultdict(lambda: [0.0, 0.0])
    names: dict[str, str] = {}
    n = sum(u is not None for u in played)
    for u in played:
        if u is None:
            continue
        for pid, name, share, epa in zip(u["pid"], u["name"], u["share"], u["epa"]):
            now_stats[pid][0] += share / n; now_stats[pid][1] += epa / n
            names[pid] = name
    pool = set(now_stats) | {p for p in roster if p in last_year}
    w = n / (n + PRIOR_GAMES)
    scored = []
    for pid in pool:
        cur, old = now_stats.get(pid, (0.0, 0.0)), last_year.get(pid)
        # No college history: judge him on this season alone.
        a = w if old is not None else 1.0
        old = old or (0.0, 0.0)
        share = a * cur[0] + (1 - a) * old[0]
        scored.append((share + (a * cur[1] + (1 - a) * old[1]) / 10.0, pid, share))
    if len(scored) < N_STARS:
        # Recruiting grade stands in where there are no stats at all.
        for pid, r in roster.items():
            gr = grades.get((tid, name_key(r.full_name)))
            if pid not in pool and gr is not None and gr == gr:
                scored.append((max(gr - 80.0, 0.0) / 100.0, pid, 0.0))
    stars = sorted(scored, key=lambda x: (-x[0], x[1]))[:N_STARS]
    last = played[-1] if played else None
    if stars:
        active = set() if last is None else set(last["pid"])
        gone, here, away = [], 0.0, 0.0
        for rank, (score, pid, share) in enumerate(stars, 1):
            name = roster[pid].full_name if pid in roster else names.get(pid, pid)
            out = last is not None and share >= MIN_USAGE and pid not in active
            people.append({**base, "role": f"STAR{rank}", "player_id": pid, "name": name,
                           "value": round(score, 3), "out": out if last is not None else None,
                           "status": None if last is None else
                           ("no touch last game" if pid not in active else "played last game"),
                           **bio(pid, name)})
            if out:
                gone.append(name); away += score
            else:
                here += score
        if last is not None:
            row.update(stars_out=len(gone), stars_out_names="; ".join(gone),
                       star_score_available=round(here, 3), star_score_missing=round(away, 3))

    if t.kickoff > now:
        row["as_of"], row["as_of_basis"] = rt.iso(now), rt.LIVE
    elif history:
        row["as_of"], row["as_of_basis"] = rt.iso(history[-1].kickoff), "last_game"
    else:
        row["as_of"], row["as_of_basis"] = f"{season}-08-01T00:00:00Z", "preseason"
    # The starter list is patchy by nature, so it does not decide this flag.
    row["source_ok"] = bool(("stars_out" in row or not history) and klass is not None
                            and returning is not None)
    return row, people


# --------------------------------------------------------------------------
# files
# --------------------------------------------------------------------------
def load_feeds(season: int, current: int, cache: Path = CACHE) -> dict:
    out = {}
    for name, (tag, stem) in FEEDS.items():
        if name == "game_rosters" and season < STARTERS_FROM:
            out[name] = None
            continue
        out[name] = pp.read_parquet(rt.download(REPO, tag, f"{stem}_{season}.parquet", cache,
                                                refresh=season == current))
        if out[name] is None:
            print(f"  ! {name} {season}: missing, its columns stay blank")
    return out


def load_tracker(path: Path = OUT_CSV) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False) if path.exists() else pd.DataFrame(columns=COLUMNS)


def coverage(table: pd.DataFrame) -> pd.DataFrame:
    have = lambda x: x.notna().mean()  # noqa: E731
    return table.groupby("season").agg(
        team_games=("team", "size"), ol_out=("ol_out", have), fr_starters=("fr_starters", have),
        fr_touch=("fr_touch_share", have), fr_class=("fr_class_grade", have),
        returning=("returning_production", have), stars=("stars_out", have),
        mean_ol_out=("ol_out", "mean"), mean_stars_out=("stars_out", "mean")).round(3)


def match_rate(feeds: dict, fbs_ids: set) -> float | None:
    """Share of FBS signees found on their team's roster by name."""
    if feeds.get("recruits") is None or feeds.get("rosters") is None:
        return None
    keys = {(int(t), name_key(n)) for t, n in zip(feeds["rosters"]["team_id"], feeds["rosters"]["full_name"])}
    mine = [k for k in recruit_grades(feeds["recruits"]) if k[0] in fbs_ids]
    return sum(k in keys for k in mine) / len(mine) if mine else None


def main() -> int:
    games = load_games()
    current = int(games["season"].max())
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from", dest="first", type=int, default=current)
    args = ap.parse_args()
    now = rt.utc_now()

    merged, prior = load_tracker(), None
    seasons = range(max(args.first, FIRST_SEASON), current + 1)
    for season in seasons:
        prior = prior or load_feeds(season - 1, current)
        feeds = load_feeds(season, current)
        table, people = build_season(season, games, feeds, prior, now)
        merged, frozen = rt.merge_season(merged, table, KEYS, now)
        path = PLAYERS_DIR / f"{season}.csv"
        if frozen and path.exists():
            prev = pd.read_csv(path, low_memory=False)
            keep = [tuple(k) in frozen for k in prev[KEYS].to_numpy().tolist()]
            drop = [tuple(k) in frozen for k in people[KEYS].to_numpy().tolist()]
            people = pd.concat([people[[not d for d in drop]], prev[keep]], ignore_index=True)
        rt.write_csv(people.sort_values(["season_type", "week", "team", "game_id", "role", "player_id"]), path)
        ids = set(table["team_id"].dropna().astype(int))
        rate = match_rate(feeds, ids)
        print(f"  + {season}: {len(table)} team-games, {len(frozen)} frozen; signees matched to a roster "
              f"{'n/a' if rate is None else f'{rate:.0%}'}")
        prior = feeds
    rt.write_csv(merged[COLUMNS], OUT_CSV)
    ahead = merged[pd.to_datetime(merged["kickoff"], utc=True) > now]
    print(f"   {len(ahead)} team-games ahead, {int((~ahead['source_ok'].astype(bool)).sum())} incomplete (left blank)")
    print(coverage(merged[merged["season"].isin(list(seasons))]).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Pregame grades for every NFL player, and the lineup each team is expected to
start once its injured players are taken out.

    build(raw, games) -> one row per player per team-game

A grade uses only what was known before that game. It is on a scale where the
average projected starter at a position group is about 65 and 10 points is one
standard deviation. Three parts, with weights chosen by judgment (WEIGHTS), not
fitted to results:

- **reputation**: contract size as a share of the cap, draft slot (fading over
  five seasons), and past All-Pro, Pro Bowl and Top 100 honors.
- **performance**: position stats per snap over earlier games, recent games
  counting more, pulled toward average when there are few snaps.
- **trust**: share of snaps over the player's last 17 games.

There is no public individual stat for blocking. A lineman's performance is
how his team protected and ran in the games he played, adjusted for opponent,
plus his own penalties. That is partly a team number, so treat single-lineman
grades with care. No PFF grades are used.

Known limits: a contract is dated by year only, so an extension signed during
a season is visible from week 1 of it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from common import roster_tracker as rt
from NFL.data import availability as av
from NFL.elo.engine import REPO_ROOT
from NFL.elo.teams import canonical
from NFL.model.v2 import squad

WEIGHTS = {"reputation": 0.30, "performance": 0.60, "trust": 0.10}
UNITS = {"QB": 1, "OL": 5, "RB": 1, "WR": 3, "TE": 1, "FRONT": 4, "LB": 2, "DB": 5}
HALF_LIFE = 12.0           # player games
SHRINK = {"QB": 250.0, "RB": 150.0, "WR": 350.0, "TE": 350.0, "OL": 400.0,
          "FRONT": 350.0, "LB": 400.0, "DB": 450.0}      # snaps (dropbacks for QB) worth of average
POSITION = {"QB": "QB", "RB": "RB", "HB": "RB", "FB": "RB", "WR": "WR", "TE": "TE",
            "T": "OL", "OT": "OL", "LT": "OL", "RT": "OL", "G": "OL", "OG": "OL", "LG": "OL", "RG": "OL",
            "C": "OL", "OL": "OL", "DE": "FRONT", "DT": "FRONT", "NT": "FRONT", "DL": "FRONT", "ED": "FRONT",
            "EDGE": "FRONT", "IDL": "FRONT", "OLB": "FRONT", "ILB": "LB", "MLB": "LB", "LB": "LB",
            "CB": "DB", "S": "DB", "FS": "DB", "SS": "DB", "DB": "DB", "SAF": "DB"}
SPOT = {"T": "T", "OT": "T", "LT": "T", "RT": "T", "G": "G", "OG": "G", "LG": "G", "RG": "G", "C": "C"}


CACHE = REPO_ROOT / "data" / "nfl" / "raw" / "grades"
FILES = {"snap_counts": ("snap_counts", -2), "roster_weekly": ("weekly_rosters", -2), "injuries": ("injuries", -2),
         "stats_player_week": ("stats_player", -2), "advstats_week_def": ("pfr_advstats", 0),
         "advstats_week_rush": ("pfr_advstats", 0), "depth_charts": ("depth_charts", 0)}


def fetch(first: int, last: int, raw: Path = CACHE) -> Path:
    """Download the nflverse files `load_raw` reads. Past seasons are kept;
    the current season, players and contracts are fetched again every time."""
    missing = []
    for stem, (tag, back) in FILES.items():
        for y in range(first + back, last + 1):
            if rt.download(av.REPO, tag, f"{stem}_{y}.parquet", raw, refresh=y == last) is None:
                missing.append(f"{stem}_{y}")
    for tag, name in (("players", "players.parquet"), ("contracts", "historical_contracts.parquet")):
        if rt.download(av.REPO, tag, name, raw, refresh=True) is None:
            missing.append(name)
    if missing:
        raise RuntimeError(f"player grades need files that did not download: {missing}")
    return raw


def load_raw(raw: Path, first: int, last: int) -> dict[str, pd.DataFrame]:
    def one(name):
        """The cache names a file <tag>__<name>; a plain <name> works too."""
        return pd.read_parquet(next(iter(sorted(raw.glob(f"*__{name}.parquet"))), raw / f"{name}.parquet"))

    def many(stem, start):
        return pd.concat([one(f"{stem}_{y}") for y in range(start, last + 1)], ignore_index=True)
    out = {k: many(k, first - 2) for k in ("snap_counts", "roster_weekly", "injuries", "stats_player_week")}
    for k in ("def", "rush"):
        out[f"pfr_{k}"] = many(f"advstats_week_{k}", max(first - 2, 2018))
    out["depth"] = {y: one(f"depth_charts_{y}") for y in range(first, last + 1)}
    out["contracts"] = one("historical_contracts")
    out["players"] = one("players")
    return out


# --------------------------------------------------------------------------
# performance: one row per player-game, then a decayed, shifted average
# --------------------------------------------------------------------------
def _opponent_adjusted(team_games: pd.DataFrame) -> pd.DataFrame:
    """How a team's line did in a game against what that opponent usually
    allowed before it: sacks avoided and rushing EPA, in standard deviations."""
    t = team_games.sort_values("date").copy()
    out = t[["game_id", "team"]].copy()
    total = 0.0
    for off, de, sign in (("off_sack_rate", "def_sack_rate", -1), ("off_rush_epa", "def_rush_epa", 1),
                          ("off_rush_success", "def_rush_success", 1)):
        usual = t.groupby("team")[de].transform(lambda s: s.shift().ewm(halflife=8, min_periods=3).mean())
        look = pd.Series(usual.to_numpy(), index=pd.MultiIndex.from_frame(t[["game_id", "team"]]))
        opp = look.reindex(pd.MultiIndex.from_frame(t[["game_id", "opponent"]])).to_numpy()
        diff = sign * (t[off] - np.where(np.isnan(opp), t[de].mean(), opp))
        total = total + (0.5 if off == "off_sack_rate" else 0.25) * (diff / diff.std())
    out["line"] = total
    return out


def player_games(raw: dict, games: pd.DataFrame, team_games: pd.DataFrame) -> pd.DataFrame:
    """Snaps and the metrics' numerators for every player-game."""
    ids = raw["players"].dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id").set_index("pfr_id")["gsis_id"]
    s = raw["snap_counts"].copy()
    s["pid"] = s["pfr_player_id"].map(ids)
    s = s.dropna(subset=["pid"])
    s["team"] = s["team"].map(canonical)
    s["snaps"] = s[["offense_snaps", "defense_snaps"]].max(axis=1)
    s["share"] = s[["offense_pct", "defense_pct"]].max(axis=1)
    s = s.merge(games[["game_id", "date"]], on="game_id")
    s = s[["game_id", "date", "season", "week", "team", "pid", "position", "snaps", "share"]].drop_duplicates(["game_id", "pid"])
    w = raw["stats_player_week"].rename(columns={"player_id": "pid"}).fillna(
        {c: 0 for c in raw["stats_player_week"].select_dtypes("number").columns})
    s = s.merge(w.assign(
        qb_plays=w["attempts"] + w["sacks_suffered"] + w["carries"],
        qb_epa=w["passing_epa"] + w["rushing_epa"],
        rec_yards=w["receiving_yards"], rec_epa=w["receiving_epa"],
        rush_epa=w["rushing_epa"], carries=w["carries"], sacks=w["def_sacks"], hits=w["def_qb_hits"],
        tfl=w["def_tackles_for_loss"], pd_=w["def_pass_defended"] + 1.5 * w["def_interceptions"], flags=w["penalties"],
    )[["game_id", "pid", "qb_plays", "qb_epa", "rec_yards", "rec_epa", "rush_epa", "carries", "sacks", "hits", "tfl", "pd_", "flags"]]
        .drop_duplicates(["game_id", "pid"]), on=["game_id", "pid"], how="left")
    for kind, cols in (("def", {"def_pressures": "press", "def_missed_tackles": "missed", "def_yards_allowed": "allowed"}),
                       ("rush", {"rushing_yards_after_contact": "yac", "rushing_broken_tackles": "broken"})):
        p = raw[f"pfr_{kind}"]
        p = p.assign(pid=p["pfr_player_id"].map(ids)).dropna(subset=["pid"])
        s = s.merge(p[["game_id", "pid"] + list(cols)].rename(columns=cols).drop_duplicates(["game_id", "pid"]),
                    on=["game_id", "pid"], how="left")
    s = s.merge(_opponent_adjusted(team_games), on=["game_id", "team"], how="left")
    s["line"] = s["line"].fillna(0.0) * s["snaps"]
    return s.fillna({c: 0.0 for c in s.select_dtypes("number").columns}).sort_values(["pid", "date"]).reset_index(drop=True)


# (numerator, denominator, weight): positive is good.
METRICS = {
    "QB": [("qb_epa", "qb_plays", 1.0)],
    "RB": [("rush_epa", "carries", 0.3), ("yac", "carries", 0.3), ("rec_yards", "snaps", 0.4)],
    "WR": [("rec_yards", "snaps", 0.7), ("rec_epa", "snaps", 0.3)],
    "TE": [("rec_yards", "snaps", 0.7), ("rec_epa", "snaps", 0.3)],
    "OL": [("line", "snaps", 0.75), ("flags", "snaps", -0.25)],
    "FRONT": [("press", "snaps", 0.5), ("sacks", "snaps", 0.2), ("tfl", "snaps", 0.3)],
    "LB": [("tfl", "snaps", 0.3), ("press", "snaps", 0.2), ("allowed", "snaps", -0.25), ("missed", "snaps", -0.25)],
    "DB": [("pd_", "snaps", 0.4), ("allowed", "snaps", -0.4), ("missed", "snaps", -0.2)],
}


def form_table(pg: pd.DataFrame) -> pd.DataFrame:
    """Each player's decayed totals after each of his games."""
    cols = sorted({c for m in METRICS.values() for a, b, _ in m for c in (a, b)})
    e = pg.groupby("pid")[cols].ewm(halflife=HALF_LIFE).mean().reset_index(level=0, drop=True)
    n = pg.groupby("pid").cumcount() + 1
    d = 0.5 ** (1 / HALF_LIFE)
    out = e.mul((1 - d ** n) / (1 - d), axis=0)       # decayed sums
    out["trust"] = pg.groupby("pid")["share"].rolling(17, min_periods=1).sum().reset_index(level=0, drop=True) / 17
    out["pid"], out["date"] = pg["pid"], pd.to_datetime(pg["date"])
    return out


# --------------------------------------------------------------------------
# who is on the team, who is out, who starts
# --------------------------------------------------------------------------
def depth_starters(depth: dict[int, pd.DataFrame], games: pd.DataFrame) -> pd.DataFrame:
    """(season, week, team, pid) -> best depth-chart rank published before kickoff."""
    parts = []
    for y, d in depth.items():
        if "dt" in d.columns:
            d = d.dropna(subset=["gsis_id"]).assign(team=d["team"].map(canonical))
            d = d[~d["pos_grp"].astype(str).str.contains("Special", case=False)]
            d["when"] = pd.to_datetime(d["dt"], utc=True)
            snaps = pd.Series(sorted(d["when"].unique()))
            g = games[games["season"] == y].assign(kick=av.kickoffs(games[games["season"] == y]))
            for wk, gw in g.groupby("week"):
                before = snaps[snaps < gw["kick"].min()]
                if len(before):
                    day = d[d["when"] == before.iloc[-1]]
                    parts.append(pd.DataFrame({"season": y, "week": wk, "team": day["team"], "pid": day["gsis_id"],
                                               "rank": day["pos_rank"].astype(float)}))
        else:
            d = d[d["formation"].isin(["Offense", "Defense"])].dropna(subset=["gsis_id"])
            wk = pd.to_numeric(d["week"], errors="coerce")
            parts.append(pd.DataFrame({"season": y, "week": wk, "team": d["club_code"].map(canonical), "pid": d["gsis_id"],
                                       "rank": pd.to_numeric(d["depth_team"], errors="coerce")}).dropna())
    out = pd.concat(parts, ignore_index=True)
    return out.groupby(["season", "week", "team", "pid"], as_index=False)["rank"].min()


def candidates(raw: dict, games: pd.DataFrame, first: int) -> pd.DataFrame:
    """Every rostered player for every team-game, with his status."""
    g = games[games["season"] >= first].copy()
    g["kickoff"] = av.kickoffs(g)
    sides = pd.concat([g[["season", "week", "game_id", "date", "kickoff", f"{a}_team"]].rename(columns={f"{a}_team": "team"})
                       for a in ("home", "away")])
    r = av._prepare_rosters(raw["roster_weekly"])
    r = r[~r["status"].isin(av.OFF_ROSTER)]
    # The newest roster stands in for a week that is not published yet.
    last = r.groupby("season")["week"].max()
    sides["roster_week"] = np.minimum(sides["week"], sides["season"].map(last))
    c = sides.merge(r[["season", "week", "team", "gsis_id", "full_name", "position", "depth_chart_position", "status",
                       "years_exp", "draft_number"]].rename(columns={"week": "roster_week", "gsis_id": "pid"}),
                    on=["season", "roster_week", "team"])
    i = raw["injuries"].dropna(subset=["gsis_id"]).copy()
    i["team"] = i["team"].map(canonical)
    i[["season", "week"]] = i[["season", "week"]].astype(int)
    i = i.rename(columns={"gsis_id": "pid"}).drop_duplicates(["season", "week", "team", "pid"], keep="last")
    keep = ["season", "week", "team", "pid", "report_status"] + (["date_modified"] if "date_modified" in i else [])
    c = c.merge(i[keep], on=["season", "week", "team", "pid"], how="left")
    said = c["report_status"]
    if "date_modified" in c:
        late = pd.to_datetime(c["date_modified"], utc=True, errors="coerce") >= c["kickoff"]
        said = said.mask(late)
    c["out"] = said.isin(av.OUT_REPORT) | c["status"].isin(av.OUT_ROSTER)
    if "completed" in games:
        c["out"] |= _still_out(c, games, i)
    return c.drop(columns=["roster_week"])


def _still_out(c: pd.DataFrame, games: pd.DataFrame, injuries: pd.DataFrame) -> pd.Series:
    """Before a week's first injury report is out, a player ruled out last
    week and still inactive is taken as out. Unplayed games only."""
    ahead = c["game_id"].isin(games.loc[~games["completed"].astype(bool), "game_id"])
    reported = pd.MultiIndex.from_frame(injuries[["season", "week", "team"]])
    quiet = ~pd.MultiIndex.from_frame(c[["season", "week", "team"]]).isin(reported)
    was = injuries[injuries["report_status"].isin(av.OUT_REPORT)]
    before = pd.MultiIndex.from_frame(c[["season", "week", "team", "pid"]].assign(week=c["week"] - 1))
    return ahead & quiet & c["status"].eq("INA") & before.isin(pd.MultiIndex.from_frame(was[["season", "week", "team", "pid"]]))


def _recent_share(c: pd.DataFrame, pg: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """`regular`: average share over the team's last three games, a missed one
    counting as zero. `role`: average share over the last four games he played
    for this team in the last two seasons."""
    played = pg[["team", "game_id", "date", "season"]].drop_duplicates(["team", "game_id"]).sort_values("date")
    played["n"] = played.groupby("team").cumcount()
    p = pg.merge(played[["team", "game_id", "n"]], on=["team", "game_id"])
    p = p[p["share"] > 0].sort_values("date")
    p["role"] = p.groupby(["team", "pid"])["share"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    c = c.sort_values("date")
    c["dt"], p["dt"] = pd.to_datetime(c["date"]), pd.to_datetime(p["date"])
    c = pd.merge_asof(c, p[["dt", "team", "pid", "role", "n"]].rename(columns={"n": "last_n"}).sort_values("dt"),
                      on="dt", by=["team", "pid"], allow_exact_matches=False, tolerance=pd.Timedelta(days=500))
    t = played.assign(dt=pd.to_datetime(played["date"]))[["dt", "team", "n"]].rename(columns={"n": "team_n"})
    c = pd.merge_asof(c, t.sort_values("dt"), on="dt", by="team", allow_exact_matches=False)
    wide = p.set_index(["team", "pid", "n"])["share"]
    wide = wide[~wide.index.duplicated()]
    tot = np.zeros(len(c))
    for back in range(3):
        idx = pd.MultiIndex.from_arrays([c["team"], c["pid"], c["team_n"] - back])
        tot += np.nan_to_num(wide.reindex(idx).to_numpy())
    c["regular"] = tot / 3
    return c


def _z(v: pd.Series, ref: pd.Series) -> pd.Series:
    return ((v - ref.mean()) / (ref.std() or 1.0)).clip(-3, 3)


def build(raw: dict, games: pd.DataFrame, team_games: pd.DataFrame, awards: dict, first: int = 2018) -> pd.DataFrame:
    pg = player_games(raw, games, team_games)
    c = _recent_share(candidates(raw, games, first), pg, games)

    k = raw["contracts"].dropna(subset=["gsis_id"]).copy()
    k = k[(k["year_signed"] > 1990) & k["apy_cap_pct"].notna()]
    k["year"] = k["year_signed"].astype(int)
    k = k.sort_values(["year", "apy_cap_pct"])
    c = pd.merge_asof(c.assign(year=c["season"].astype(int)).sort_values("year"),
                      k[["year", "gsis_id", "apy_cap_pct", "position"]].rename(columns={"gsis_id": "pid", "position": "kpos"}),
                      on="year", by="pid")
    c["unit"] = c["kpos"].map(POSITION)
    fine = c["depth_chart_position"].map(POSITION).fillna(c["position"].map(POSITION))
    c["unit"] = c["unit"].where(c["unit"].notna() & ~((c["unit"] == "LB") & (fine == "FRONT")), fine)
    c["spot"] = c["depth_chart_position"].map(SPOT).fillna(c["kpos"].map(SPOT))
    c = c.dropna(subset=["unit"]).sort_values("dt")

    c = pd.merge_asof(c, form_table(pg).rename(columns={"date": "dt"}).sort_values("dt"), on="dt", by="pid",
                      allow_exact_matches=False)
    dep = depth_starters(raw["depth"], games)
    c = c.merge(dep, on=["season", "week", "team", "pid"], how="left")
    pfr = raw["players"].dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("gsis_id").set_index("gsis_id")["pfr_id"]
    honor = {s: av.honors(int(s), awards) for s in c["season"].unique()}
    c["honor"] = [honor[s].get(pfr.get(p), 0.0) for s, p in zip(c["season"], c["pid"])]
    draft = c["draft_number"].map(av.draft_value)
    c["draft_now"] = draft * (1 - c["years_exp"].fillna(5).clip(0, 5) / 5)

    # Expected starters: role and depth chart say who plays, health says who can.
    c["expect"] = 0.6 * c["role"].fillna(0) + 0.3 * c["rank"].eq(1) + 0.1 * c["regular"]
    c = c.sort_values(["game_id", "team", "unit", "expect", "trust"], ascending=[True, True, True, False, False])
    size = c["unit"].map(UNITS)
    c["full_rank"] = c.groupby(["game_id", "team", "unit"]).cumcount() + 1
    fit = c[~c["out"]]
    c["fit_rank"] = (fit.groupby(["game_id", "team", "unit"]).cumcount() + 1).reindex(c.index)
    c["starter"] = c["fit_rank"] <= size                              # who is expected to play
    # The healthy lineup only counts someone lost lately, not on reserve all season.
    c["recent"] = (c["team_n"] - c["last_n"]) <= 8
    c["first_choice"] = (c["full_rank"] <= size) & (c["recent"] | ~c["out"])

    parts = []
    for unit, d in c.groupby("unit"):
        ref = d["starter"]
        pay = np.sqrt(d["apy_cap_pct"].fillna(0.003).clip(0.003))
        rep = 0.55 * _z(pay, pay[ref]) + 0.25 * _z(d["draft_now"], d.loc[ref, "draft_now"]) + 0.20 * _z(d["honor"], d.loc[ref, "honor"])
        perf = 0.0
        for num, den, w in METRICS[unit]:
            base = d.loc[ref, num].sum() / max(d.loc[ref, den].sum(), 1.0)
            n = d[den].fillna(0)
            scale = 0.45 if den == "carries" else 1.0
            v = (d[num].fillna(0) + base * SHRINK[unit] * scale) / (n + SHRINK[unit] * scale)
            perf = perf + w * _z(v, v[ref])
        trust = _z(d["trust"].fillna(0), d.loc[ref, "trust"].fillna(0))
        x = {"reputation": _z(rep, rep[ref]), "performance": _z(perf, perf[ref]), "trust": trust}
        raw_grade = sum(WEIGHTS[k_] * v for k_, v in x.items())
        parts.append(d.assign(**x, grade=(65 + 10 * _z(raw_grade, raw_grade[ref])).round(1)))
    return pd.concat(parts).sort_values(["date", "game_id", "team", "unit", "fit_rank"]).reset_index(drop=True)

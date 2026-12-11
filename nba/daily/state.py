"""Shared per-run state for the NBA daily pipeline: the research feature
build (`nba.model.forest.build`, step for step) behind an as-of mask,
the Elo replay, the freshness gate and the refitted forest.

Deterministic by construction: nothing is carried between runs except
the saved injury snapshots, so a backdated run rebuilds exactly what
that day's run saw.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from common.freshness import FreshnessReport, gate
from nba.daily import availability, sources
from nba.daily.config import (
    BOX_LOOKBACK_DAYS, CACHE, CHAMPIONS_JSON, FAMILIES, FIRST_TRAIN_SEASON, REPORT_CUTOFF_MIN, TREES,
)
from nba.model import advanced as A
from nba.model import data, elo
from nba.model import features as F
from nba.model import forest as FO
from nba.model import player_value as PV
from nba.model import shotstats as SS


def model_columns() -> list[str]:
    """The 43 columns of round 2's best forest, in the order it was fitted."""
    champs = json.loads(CHAMPIONS_JSON.read_text())
    return [c for f in FAMILIES for c in champs[f]["features"]]


@dataclass
class DailyState:
    run_date: str
    run: str
    season: int
    spine: pd.DataFrame            # every regular-season game since the Elo start, as of the run
    frame: pd.DataFrame            # one feature row per game from 2021-22 on
    cand: pd.DataFrame             # roster rows behind the availability features
    elo_params: elo.EloParams
    ratings: dict[str, float]      # each team's Elo going into its next game
    columns: list[str]
    model: FO.MarginModel | None   # None when the forest is off for the run
    elo_line: tuple[float, float]  # margin = a + b * (home Elo - away Elo)
    use_forest: bool
    reason: str
    injury_source: str
    feeds: dict[str, FreshnessReport] = field(default_factory=dict)
    names: dict[int, str] = field(default_factory=dict)
    train_games: int = 0
    topped_up: dict = field(default_factory=dict)
    notes: dict[int, str] = field(default_factory=dict)      # game id -> schedule note (NBA Cup round)
    schedule: pd.DataFrame | None = None                     # the raw schedule as of the run (Cup, TBD games)
    roster: dict = field(default_factory=dict)               # what the availability columns were built from
    raw: dict = field(default_factory=dict)                  # the source tables as of the run

    def today(self) -> pd.DataFrame:
        f = self.frame
        return f[(f["date"] == pd.Timestamp(self.run_date)) & ~f["played"]]


def current_ratings(spine: pd.DataFrame, params: elo.EloParams, season: int) -> dict[str, float]:
    """Every team's rating after its last played game, carried into
    `season` if it has not played in it yet. Same arithmetic as `elo.run`."""
    ratings: dict[str, float] = {}
    last_season: dict[str, int] = {}
    for g in spine.itertuples(index=False):
        if not g.played:
            continue
        for team in (g.home, g.away):
            if team not in ratings:
                ratings[team] = elo.MEAN
            elif last_season[team] != g.season:
                ratings[team] = elo.MEAN + params.carry * (ratings[team] - elo.MEAN)
            last_season[team] = g.season
        h, a = ratings[g.home], ratings[g.away]
        adv = 0.0 if g.neutral else params.home_adv
        p = elo.expected(h, a, adv)
        margin = g.home_score - g.away_score
        won = 1.0 if margin > 0 else 0.0
        edge = (h + adv - a) if won else (a - h - adv)
        delta = params.k * elo.mov_multiplier(margin, edge) * (won - p)
        ratings[g.home], ratings[g.away] = h + delta, a - delta
    for team, s in last_season.items():
        if s != season:
            ratings[team] = elo.MEAN + params.carry * (ratings[team] - elo.MEAN)
    return ratings


def build_frame(raw: dict, cache: Path, extra_reports: dict | None = None,
                provider=None, keep: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(spine, feature frame, roster rows). The same steps, in the same
    order, as `nba.model.forest.build`, with two seams: `extra_reports`
    overrides the injury report for chosen team-games (tonight's, from the
    live feed), and the availability columns come through
    `availability.features`.

    `keep`, when given, is filled with the tables the roster walk was
    made from, in the shape `nba.model.report_timing.report_columns`
    reads, so the sub-model arm can rebuild the report columns with no
    report in them."""
    feat = raw["feature_seasons"]
    spine = data.build_spine(raw["schedule"])
    ratings = elo.run(spine, FO.elo_params())
    sub = spine[spine["season"].isin(feat)].reset_index(drop=True)
    sched = F.schedule_features(sub)
    ids = F.id_map(raw["crosswalk"])
    reports = F.last_reports(raw["reports"], sub, ids) if len(raw["reports"]) else {}
    reports.update(extra_reports or {})
    schedule_feat = raw["schedule"][raw["schedule"]["season"].isin(feat)]
    stars = data.all_stars(raw["box"], schedule_feat)
    pg, exp = F.player_games(raw["box"], sub), FO.experience_table(feat, raw["crosswalk"], cache)
    cand = F.candidates(sub, pg, reports, exp, stars, sched)
    p_play = FO.play_probabilities(cand)
    team = F.team_features(cand, p_play).drop(columns=availability.COLUMNS)
    team = team.merge(availability.features(cand, p_play, provider), on="game_id", how="left")
    starts = {int(s): g["date"].min() for s, g in sub.groupby("season")}
    dated = PV.as_of(PV.prior_season_bpm(raw["impact"], ids, starts), sub["date"])
    values = PV.team_values(cand, p_play, dated, sub[["game_id", "date"]], FO.PREFIX)
    if keep is not None:
        keep.update(sub=sub, sched=sched, ids=ids, reports=raw["reports"], pg=pg, stars=stars, exp=exp, dated=dated)
    tg = A.team_games(raw["team_box"], raw["shots"], sub).merge(
        SS.team_games(raw["shots"], raw["team_box"], sub), on=["game_id", "team"], how="left")
    tg = tg.merge(sub[["game_id", "season"]], on="game_id")
    windows = A.window_features(tg, sub, tags=FO.TAGS, stats=FO.TEAM_STATS)
    frame = (sub.merge(ratings, on="game_id").merge(sched, on="game_id")
             .merge(team, on="game_id", how="left").merge(values, on="game_id", how="left")
             .merge(windows, on="game_id", how="left"))
    frame = FO.add_matchups(frame)
    frame["margin"] = frame["home_score"] - frame["away_score"]
    frame["elo_diff"] = frame["home_elo"] - frame["away_elo"]
    return spine, frame, cand.assign(p_play=p_play)


def box_freshness(raw: dict, spine: pd.DataFrame, run_date: str) -> FreshnessReport:
    """Stale when any final in the last BOX_LOOKBACK_DAYS has no box score.
    `age_days` is how many such games there are."""
    recent = spine[spine["played"] & (spine["date"] >= pd.Timestamp(run_date) - pd.Timedelta(days=BOX_LOOKBACK_DAYS))]
    have = (set(raw["team_box"]["game_id"].astype("int64")) & set(raw["box"]["game_id"].astype("int64"))
            if len(raw["team_box"]) and len(raw["box"]) else set())
    missing = [g for g in recent["game_id"] if g not in have]
    newest = recent["date"].max().date().isoformat() if len(recent) else None
    return FreshnessReport("box scores (finals missing one)", newest, len(missing), 0, int(len(recent)))


def injury_freshness(newest: pd.Timestamp | None, run_date: str, run: str, source: str,
                     rows: int) -> FreshnessReport:
    """An afternoon run needs injury information dated today; a morning run
    may use last night's report, and a night-before run is made the day
    before, so its newest information is a day old by construction."""
    tolerance = 0 if run == "pm" else 1
    if newest is None:
        return FreshnessReport(f"injuries ({source})", None, None, tolerance, 0)
    age = int((pd.Timestamp(run_date) - pd.Timestamp(newest).normalize()).days)
    return FreshnessReport(f"injuries ({source})", pd.Timestamp(newest).date().isoformat(), max(age, 0),
                           tolerance, rows)


def official_reports_for(raw: dict, run_date: str) -> tuple[pd.Timestamp | None, int]:
    """Newest official report time, and row count, for games on the run date."""
    r = raw["reports"]
    if not len(r):
        return None, 0
    today = r[pd.to_datetime(r["game_date"]).dt.normalize() == pd.Timestamp(run_date)]
    today = today[today["current_status"].isin(F.STATUSES)]
    return (pd.to_datetime(today["report_datetime"]).max() if len(today) else None), int(len(today))


def snapshot_reports(snapshot: dict, spine: pd.DataFrame, run_date: str) -> dict:
    """A saved ESPN snapshot as report entries for tonight's team-games."""
    out = {}
    tonight = spine[spine["date"] == pd.Timestamp(run_date)]
    for g in tonight.itertuples(index=False):
        for team in (g.home, g.away):
            listed = snapshot["teams"].get(team, {})
            out[(int(g.game_id), team)] = {int(a): v["status"] for a, v in listed.items()
                                           if v["status"] in F.STATUSES}
    return out


def report_cutoff(run_date: str, run: str) -> pd.Timestamp | None:
    """Where a BACKDATED run stops reading the official report, so it sees
    what that kind of run would have seen: 10 PM the evening before for a
    night-before run, 5 a.m. for a morning run. An afternoon run reads up
    to an hour before each tip, which `features.last_reports` enforces."""
    if run == "eve":
        return pd.Timestamp(run_date) - pd.Timedelta(hours=2)
    if run == "am":
        return pd.Timestamp(f"{run_date} 05:00")
    return None


def build_state(run_date: str, run: str = "pm", live: bool = False, cache: Path = CACHE,
                raw: dict | None = None, snapshot: dict | None = None, provider=None,
                train_through: int | None = None, trees: int = TREES, fetch=sources.get_json,
                topped: dict | None = None) -> DailyState:
    """`live` runs top the release files up from ESPN and read the injuries
    feed; backdated runs use only what is on disk. `train_through` caps the
    training seasons (the backtest used 2025); default is everything
    finished before the run date. `run` is `eve` (night before), `am` or
    `pm`; `topped` is the top-up summary when the caller did the top-up."""
    season = sources.season_of(run_date)
    topped = dict(topped or {})
    if raw is None:
        raw = sources.load_release(cache, season)
        if live:
            topped = sources.top_up(raw, run_date, fetch)
            print(f"   ESPN top-up: {topped}")
    raw = sources.as_of(raw, run_date, None if live else report_cutoff(run_date, run))

    if snapshot is None:
        snapshot = sources.load_snapshot(run_date, run)
    newest_official, n_official = official_reports_for(raw, run_date)
    official = injury_freshness(newest_official, run_date, run, "official report", n_official)
    extra, injury_source, injuries = {}, "official report", official
    spine0 = data.build_spine(raw["schedule"])
    if not official.fresh and snapshot is not None:
        fetched = pd.Timestamp(snapshot["fetched"]).tz_convert(sources.ET).tz_localize(None)
        injuries = injury_freshness(fetched, run_date, run, snapshot.get("source", "saved snapshot"),
                                    sum(len(v) for v in snapshot["teams"].values()))
        if injuries.fresh:
            extra, injury_source = snapshot_reports(snapshot, spine0, run_date), snapshot.get("source", "snapshot")
    roster: dict = {}
    spine, frame, cand = build_frame(raw, cache, extra, provider, keep=roster)
    feeds = {"box_scores": box_freshness(raw, spine, run_date), "injuries": injuries}
    print("   feeds:")
    fresh = all([gate(r) for r in feeds.values()])

    cols = model_columns()
    train = frame[frame["played"] & (frame["season"] >= FIRST_TRAIN_SEASON)]
    if train_through:
        train = train[train["season"] <= train_through]
    train = train.reset_index(drop=True)
    b, a = np.polyfit(train["elo_diff"].to_numpy(float), train["margin"].to_numpy(float), 1)
    model, reason = None, ""
    if not fresh:
        reason = "; ".join(str(r) for r in feeds.values() if not r.fresh)
        injury_source = injury_source if injuries.fresh else "none"
        print("   forest OFF: picks are Elo only")
    else:
        model = FO.MarginModel(cols, trees, jobs=-1).fit(train)
        print(f"   forest ON: {len(cols)} features, {len(train)} games "
              f"{int(train['season'].min())}-{int(train['season'].max())}, injuries from {injury_source}")
    params = FO.elo_params()
    cur = raw["schedule"][raw["schedule"]["season"] == season]
    notes = ({int(g): str(n) for g, n in zip(cur["game_id"], cur["notes_headline"]) if isinstance(n, str) and n}
             if "notes_headline" in cur else {})
    names = (raw["box"].dropna(subset=["athlete_id"]).drop_duplicates("athlete_id", keep="last")
             .set_index("athlete_id")["athlete_display_name"].to_dict()) if "athlete_display_name" in raw["box"] else {}
    return DailyState(run_date=run_date, run=run, season=season, spine=spine, frame=frame, cand=cand,
                      elo_params=params, ratings=current_ratings(spine, params, season), columns=cols,
                      model=model, elo_line=(float(a), float(b)), use_forest=model is not None,
                      reason=reason, injury_source=injury_source, feeds=feeds,
                      names={int(k): v for k, v in names.items()}, train_games=int(len(train)), topped_up=topped,
                      notes=notes, schedule=cur, roster=roster, raw=raw)

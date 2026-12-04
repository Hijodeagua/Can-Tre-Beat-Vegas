"""Predict the slate: tonight's regular-season games, each with the home
win probability, the pick, the model's own line and the market beside it.

The slate is persisted to data/nba/predictions/slate_{D}.csv. There are
two runs a day. The morning run writes the file; the afternoon run
re-predicts every game that has not tipped and keeps the morning's pick
beside it (`p_home_am`, `pick_am`). The row in the file is the one that
gets graded, so a game the afternoon run never reached is graded on its
morning pick.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nba.daily import availability
from nba.daily.config import ODDS_DIR, PREDICTIONS_DIR
from nba.daily.state import DailyState
from nba.daily.teams import abbr
from nba.model import elo, odds

SLATE_COLUMNS = [
    "game_id", "date", "tip_et", "season", "home_team", "away_team", "home_abbr", "away_abbr",
    "neutral", "cup_round", "run", "model", "injury_source",
    "home_elo", "away_elo", "p_home", "p_home_elo", "pick", "pick_prob",
    "model_line", "elo_line", "market_p_home", "market_line", "market_pulled",
    "home_avail", "away_avail", "home_star_status", "away_star_status", "star_status_placeholder",
    "p_home_am", "pick_am", "model_am",
]


def market(spine: pd.DataFrame, before: pd.Timestamp | None = None, directory=ODDS_DIR) -> pd.DataFrame:
    """game_id, market_p_home (no-vig), market_line (home margin the
    market expects) and when it was pulled: the last snapshot before tip,
    and before `before` when given. For display and grading only."""
    cols = ["game_id", "market_p_home", "market_line", "market_pulled"]
    frames = []
    for path in sorted(directory.glob("nba_odds_api_data_2*.csv")):
        try:
            frames.append(pd.read_csv(path, usecols=["Timestamp Pulled", "Date of Game (ET)", "Home Team",
                                                     "Away Team", "Avg Home H2H Odds", "Avg Away H2H Odds",
                                                     "Avg Home Spread Points"]))
        except (ValueError, pd.errors.EmptyDataError):
            continue
    if not frames:
        return pd.DataFrame(columns=cols)
    s = pd.concat(frames, ignore_index=True)
    s["pulled"] = pd.to_datetime(s["Timestamp Pulled"], errors="coerce")
    s["tip"] = pd.to_datetime(s["Date of Game (ET)"], errors="coerce")
    s = s.dropna(subset=["pulled", "tip", "Avg Home H2H Odds", "Avg Away H2H Odds"])
    s = s[s["pulled"] < s["tip"]]
    if before is not None:
        s = s[s["pulled"] <= before]
    s["home"], s["away"] = s["Home Team"].map(odds.data.team_name), s["Away Team"].map(odds.data.team_name)
    s["date"] = s["tip"].dt.normalize()
    s = s.sort_values("pulled").groupby(["date", "home", "away"], as_index=False).last()
    s["market_p_home"] = odds.no_vig_home(s["Avg Home H2H Odds"], s["Avg Away H2H Odds"])
    s["market_line"] = -pd.to_numeric(s["Avg Home Spread Points"], errors="coerce")
    s["market_pulled"] = s["pulled"].dt.strftime("%Y-%m-%d %H:%M")
    return spine[["game_id", "date", "home", "away"]].merge(s, on=["date", "home", "away"])[cols]


def build_slate(state: DailyState, after: pd.Timestamp | None = None,
                market_before: pd.Timestamp | None = None) -> pd.DataFrame:
    """Tonight's games. `after` (naive US Eastern) leaves out games that
    have already tipped: the afternoon run must not re-pick those."""
    games = state.today()
    if after is not None:
        games = games[games["tip"] > after]
    if games.empty:
        return pd.DataFrame(columns=SLATE_COLUMNS)
    a, b = state.elo_line
    p_elo = games["elo_prob"].to_numpy(float)
    elo_margin = a + b * games["elo_diff"].to_numpy(float)
    if state.use_forest:
        p, line, label = state.model.predict_proba(games), state.model.predict_margin(games), "forest"
    else:
        p, line, label = p_elo, elo_margin, "elo"
    stars = availability.star_status(state.cand, games["game_id"], state.names)
    mk = market(state.spine, market_before).set_index("game_id") if len(games) else None
    notes = getattr(state, "notes", {})
    rows = []
    for g, ph, pe, ln, el in zip(games.itertuples(index=False), p, p_elo, line, elo_margin):
        pick_home = ph >= 0.5
        m = mk.loc[g.game_id] if mk is not None and g.game_id in mk.index else None
        hs, as_ = stars.get((g.game_id, "home")), stars.get((g.game_id, "away"))
        rows.append({
            "game_id": int(g.game_id), "date": state.run_date, "tip_et": g.tip.strftime("%H:%M"),
            "season": int(g.season), "home_team": g.home, "away_team": g.away,
            "home_abbr": abbr(g.home), "away_abbr": abbr(g.away), "neutral": bool(g.neutral),
            "cup_round": notes.get(int(g.game_id), ""), "run": state.run, "model": label,
            "injury_source": state.injury_source,
            "home_elo": round(float(g.home_elo), 1), "away_elo": round(float(g.away_elo), 1),
            "p_home": round(float(ph), 4), "p_home_elo": round(float(pe), 4),
            "pick": g.home if pick_home else g.away,
            "pick_prob": round(float(ph if pick_home else 1 - ph), 4),
            "model_line": round(float(ln), 1), "elo_line": round(float(el), 1),
            "market_p_home": round(float(m["market_p_home"]), 4) if m is not None else np.nan,
            "market_line": float(m["market_line"]) if m is not None else np.nan,
            "market_pulled": m["market_pulled"] if m is not None else "",
            "home_avail": round(float(g.home_avail), 3) if g.home_avail == g.home_avail else np.nan,
            "away_avail": round(float(g.away_avail), 3) if g.away_avail == g.away_avail else np.nan,
            "home_star_status": hs["text"] if hs else "", "away_star_status": as_["text"] if as_ else "",
            "star_status_placeholder": True,
            "p_home_am": np.nan, "pick_am": "", "model_am": "",
        })
    slate = pd.DataFrame(rows, columns=SLATE_COLUMNS)
    return slate.sort_values(["tip_et", "home_team"]).reset_index(drop=True)


def merge_runs(new: pd.DataFrame, old: pd.DataFrame | None, run: str) -> pd.DataFrame:
    """Combine this run's slate with what is already on file for the day.
    A morning run stamps its own pick as the morning pick. An afternoon
    run keeps the morning pick beside each game it re-predicts, and keeps
    untouched any game it did not reach (already tipped)."""
    new = new.copy()
    if run == "am" or old is None or old.empty:
        if run == "am":
            new["p_home_am"], new["pick_am"], new["model_am"] = new["p_home"], new["pick"], new["model"]
        return new
    old = old.set_index("game_id")
    for i, gid in enumerate(new["game_id"]):
        if gid in old.index:
            o = old.loc[gid]
            was_am = o["run"] == "am"
            new.loc[new.index[i], ["p_home_am", "pick_am", "model_am"]] = [
                o["p_home"] if was_am else o["p_home_am"], o["pick"] if was_am else o["pick_am"],
                o["model"] if was_am else o["model_am"]]
    kept = old[~old.index.isin(set(new["game_id"]))].reset_index()
    out = pd.concat([new, kept[SLATE_COLUMNS]], ignore_index=True) if len(kept) else new
    return out.sort_values(["tip_et", "home_team"]).reset_index(drop=True)


def persist_slate(slate: pd.DataFrame, run_date: str, run: str, directory=PREDICTIONS_DIR) -> pd.DataFrame:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"slate_{run_date}.csv"
    old = pd.read_csv(path) if path.exists() else None
    if old is not None:
        old["pick_am"], old["model_am"] = old["pick_am"].fillna(""), old["model_am"].fillna("")
    merged = merge_runs(slate, old, run)
    merged.to_csv(path, index=False)
    return merged


def eastern_now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(ZoneInfo("America/New_York")).replace(tzinfo=None))


def elo_probability(home: float, away: float, neutral: bool, params: elo.EloParams) -> float:
    return elo.expected(home, away, 0.0 if neutral else params.home_adv)

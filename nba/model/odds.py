"""
The closing line for NBA games, from the odds snapshots already in the
repo (`data/nba/nba_odds_api_data_*.csv`, The Odds API, pulled several
times a day since 27 October 2025).

For each game the "close" is the last snapshot pulled before tip-off. The
home win probability is the average home and away moneyline across books,
converted to implied probabilities and normalised to sum to one (which
removes the bookmaker's margin). This is a benchmark only. Nothing here
is ever a model feature.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba.model import data

ODDS_DIR = Path(__file__).resolve().parents[2] / "data" / "nba"
COLS = ["Timestamp Pulled", "Date of Game (ET)", "Home Team", "Away Team",
        "Avg Home H2H Odds", "Avg Away H2H Odds"]


def implied(american) -> np.ndarray:
    a = np.asarray(american, dtype=float)
    return np.where(a < 0, -a / (-a + 100.0), 100.0 / (a + 100.0))


def no_vig_home(home_american, away_american) -> np.ndarray:
    h, a = implied(home_american), implied(away_american)
    return h / (h + a)


def load_snapshots(directory: Path = ODDS_DIR) -> pd.DataFrame:
    frames = []
    for path in sorted(directory.glob("nba_odds_api_data_2*.csv")):
        try:
            frames.append(pd.read_csv(path, usecols=COLS))
        except (ValueError, pd.errors.EmptyDataError):
            continue
    if not frames:
        return pd.DataFrame(columns=COLS)
    df = pd.concat(frames, ignore_index=True)
    df["pulled"] = pd.to_datetime(df["Timestamp Pulled"], errors="coerce")
    df["tip"] = pd.to_datetime(df["Date of Game (ET)"], errors="coerce")
    df["home"] = df["Home Team"].map(data.team_name)
    df["away"] = df["Away Team"].map(data.team_name)
    return df.dropna(subset=["pulled", "tip", "Avg Home H2H Odds", "Avg Away H2H Odds"])


def closing(snapshots: pd.DataFrame, spine: pd.DataFrame) -> pd.DataFrame:
    """game_id, close_prob (no-vig home win probability), close_pulled,
    for spine games that have a snapshot before tip. Snapshots are matched
    to games on (eastern date, home, away)."""
    s = snapshots[snapshots["pulled"] < snapshots["tip"]].copy()
    s["date"] = s["tip"].dt.normalize()
    s = s.sort_values("pulled").groupby(["date", "home", "away"], as_index=False).last()
    s["close_prob"] = no_vig_home(s["Avg Home H2H Odds"], s["Avg Away H2H Odds"])
    m = spine[["game_id", "date", "home", "away", "tip"]].merge(
        s[["date", "home", "away", "close_prob", "pulled"]], on=["date", "home", "away"])
    m["hours_before_tip"] = (m["tip"] - m["pulled"]).dt.total_seconds() / 3600.0
    return m[["game_id", "close_prob", "hours_before_tip"]]

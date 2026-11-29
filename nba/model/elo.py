"""
A betting-blind NBA Elo, the same shape as the repo's other engines
(`CFB/model/elo.py`, `NFL/elo/engine.py`): logistic expectation, home
advantage in Elo points, a margin-of-victory multiplier that damps
blowouts and favourites, and regression to the mean between seasons.

It runs on the regular-season spine only. The model on top of it uses
each side's *raw pre-game rating* as two separate features - not their
difference, and not this engine's own probability - so the engine's home
advantage only shapes how the ratings move, and the game model learns its
own home edge.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

MEAN = 1500.0


@dataclass(frozen=True)
class EloParams:
    k: float = 20.0
    home_adv: float = 70.0
    carry: float = 0.75          # share of a rating kept across the off-season

    def to_dict(self) -> dict:
        return asdict(self)


def expected(home: float, away: float, home_adv: float) -> float:
    return 1.0 / (1.0 + 10 ** (-(home + home_adv - away) / 400.0))


def mov_multiplier(margin: float, winner_edge: float) -> float:
    """FiveThirtyEight's NBA form: bigger wins move ratings more, with
    diminishing returns, and less when the favourite was the winner."""
    return (abs(margin) + 3.0) ** 0.8 / (7.5 + 0.006 * winner_edge)


def run(spine: pd.DataFrame, params: EloParams = EloParams()) -> pd.DataFrame:
    """Replay the spine in order. Returns one row per game with each
    side's pre-game rating and the engine's home win probability; ratings
    only move on played games."""
    ratings: dict[str, float] = {}
    last_season: dict[str, int] = {}
    home_pre, away_pre, prob = [], [], []
    for g in spine.itertuples(index=False):
        for team in (g.home, g.away):
            if team not in ratings:
                ratings[team] = MEAN
            elif last_season[team] != g.season:
                ratings[team] = MEAN + params.carry * (ratings[team] - MEAN)
            last_season[team] = g.season
        h, a = ratings[g.home], ratings[g.away]
        adv = 0.0 if g.neutral else params.home_adv
        p = expected(h, a, adv)
        home_pre.append(h)
        away_pre.append(a)
        prob.append(p)
        if not g.played:
            continue
        margin = g.home_score - g.away_score
        won = 1.0 if margin > 0 else 0.0
        edge = (h + adv - a) if won else (a - h - adv)
        delta = params.k * mov_multiplier(margin, edge) * (won - p)
        ratings[g.home] = h + delta
        ratings[g.away] = a - delta
    out = spine[["game_id"]].copy()
    out["home_elo"], out["away_elo"], out["elo_prob"] = home_pre, away_pre, prob
    return out


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def tune(spine: pd.DataFrame, score_seasons: list[int],
         grid: dict[str, list[float]] | None = None) -> tuple[EloParams, list[dict]]:
    """Grid-search K, home advantage and carry-over by log loss on
    `score_seasons` (ratings are still replayed from the first season in
    the spine, which acts as burn-in). Returns the best parameters and the
    whole table, best first."""
    grid = grid or {"k": [12, 16, 20, 24, 28], "home_adv": [40, 55, 70, 85, 100],
                    "carry": [0.6, 0.7, 0.8, 0.9]}
    mask = (spine["season"].isin(score_seasons) & spine["played"]).to_numpy()
    y = spine.loc[mask, "home_win"].to_numpy()
    table = []
    for k in grid["k"]:
        for adv in grid["home_adv"]:
            for carry in grid["carry"]:
                params = EloParams(k=float(k), home_adv=float(adv), carry=float(carry))
                p = run(spine, params)["elo_prob"].to_numpy()[mask]
                table.append({**params.to_dict(), "log_loss": log_loss(y, p),
                              "accuracy": float(np.mean((p > 0.5) == (y > 0.5)))})
    table.sort(key=lambda r: r["log_loss"])
    best = table[0]
    return EloParams(best["k"], best["home_adv"], best["carry"]), table

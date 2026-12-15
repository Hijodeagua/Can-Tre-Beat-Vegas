"""
Women's international Elo engine.

Mirrors soccer/model/elo.py (the men's engine) with women-specific rules, all
held in `WomenEloConfig` so the backtest grid can vary them:

- Runs from 1971 (FIFA's women's ranking uses every match since 1971); the
  backtest scores only 2007 onward, so the early years are burn-in.
- Tiered K (k_tiers.py): World Cup / Olympics 60, continental finals 50,
  Finalissima and World Cup / Olympic qualifying 40, continental qualifying
  and Nations Leagues 30, invitationals and regional events 20, friendlies 10.
- Margin of victory: ln(GD+1)/ln 2, GD capped (default 6), times the
  autocorrelation term 2.2 / (0.001 * winner's Elo edge + 2.2), so a favourite
  can't farm rating off minnows. A 1-goal win is x1; draws are x1.
- Home advantage +100 at non-neutral venues (FIFA's women's figure).
- Debutants start at their confederation's median established rating, not
  1500, and move with K x 1.5 for their first 15 matches (provisional).
- Inactivity: a team that goes a full year or more without a match is pulled
  toward its confederation mean by `inactivity_regress` per idle year.
- Shootouts are draws for Elo (scores include extra time, exclude shootouts).
"""

import math
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from soccer_women.data.clean import confederations, load_clean
from soccer_women.model.k_tiers import tier_for

DEFAULT_K = {
    "world_cup": 60.0,
    "olympics": 60.0,
    "continental": 50.0,
    "finalissima": 40.0,
    "qualifier": 40.0,
    "nations": 30.0,
    "invitational": 20.0,
    "regional": 20.0,
    "friendly": 10.0,
}


@dataclass(frozen=True)
class WomenEloConfig:
    start_date: str = "1971-01-01"
    base: float = 1500.0
    home_advantage: float = 100.0
    k: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_K))
    mov: str = "log"                 # "log" (capped, autocorrelated) or "none"
    mov_cap: Optional[int] = 6       # None = uncapped
    provisional_matches: int = 15
    provisional_k_mult: float = 1.5
    seed_debutants: bool = True      # confederation median instead of base
    inactivity_regress: float = 0.10 # fraction toward confed mean per idle year

    def with_(self, **kw) -> "WomenEloConfig":
        if "friendly_k" in kw:
            k = dict(self.k)
            k["friendly"] = kw.pop("friendly_k")
            kw["k"] = k
        return replace(self, **kw)


# FIFA's own women's ranking formula, simplified: K = 15 x M, H = 100, plain
# W/D/L result (FIFA uses a goal-based result table) and no top-10 friendly
# bump. Used as the "FIFA ranking" baseline in the backtest, because historical
# official ranking snapshots aren't in this repo.
FIFA_REPLICA = WomenEloConfig(
    k={"world_cup": 60, "olympics": 60, "continental": 45, "finalissima": 45,
       "qualifier": 45, "nations": 30, "invitational": 15, "regional": 15,
       "friendly": 15},
    mov="none", mov_cap=None, provisional_matches=0, provisional_k_mult=1.0,
    seed_debutants=False, inactivity_regress=0.0,
)


def expected_score(diff: float) -> float:
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def mov_multiplier(goal_diff: int, winner_edge: float, cfg: WomenEloConfig) -> float:
    if goal_diff == 0 or cfg.mov == "none":
        return 1.0
    gd = abs(goal_diff)
    if cfg.mov_cap is not None:
        gd = min(gd, cfg.mov_cap)
    return (math.log(gd + 1) / math.log(2)) * (2.2 / (0.001 * winner_edge + 2.2))


def _days(d: str) -> int:
    return date.fromisoformat(d).toordinal()


class WomenElo:
    def __init__(self, cfg: WomenEloConfig = WomenEloConfig(),
                 confed: Optional[Dict[str, str]] = None):
        self.cfg = cfg
        self.confed = confed if confed is not None else confederations()
        self.ratings: Dict[str, float] = {}
        self.matches: Dict[str, int] = {}
        self.last_played: Dict[str, int] = {}

    # -- helpers -----------------------------------------------------------
    def _established(self, conf: Optional[str]) -> List[float]:
        floor = max(self.cfg.provisional_matches, 5)
        return [r for t, r in self.ratings.items()
                if self.confed.get(t) == conf and self.matches.get(t, 0) >= floor]

    def _seed(self, team: str) -> float:
        if not self.cfg.seed_debutants:
            return self.cfg.base
        pool = self._established(self.confed.get(team))
        if len(pool) < 3:
            return self.cfg.base
        pool.sort()
        n = len(pool)
        return pool[n // 2] if n % 2 else (pool[n // 2 - 1] + pool[n // 2]) / 2

    def get(self, team: str) -> float:
        return self.ratings.get(team, self._seed(team))

    def _touch(self, team: str, day: int) -> float:
        if team not in self.ratings:
            self.ratings[team] = self._seed(team)
            self.matches[team] = 0
        elif self.cfg.inactivity_regress > 0:
            idle_years = (day - self.last_played[team]) // 365
            if idle_years >= 1:
                pool = self._established(self.confed.get(team))
                mean = sum(pool) / len(pool) if len(pool) >= 3 else self.cfg.base
                keep = (1 - self.cfg.inactivity_regress) ** idle_years
                self.ratings[team] = mean + (self.ratings[team] - mean) * keep
        return self.ratings[team]

    def is_provisional(self, team: str) -> bool:
        return self.matches.get(team, 0) < self.cfg.provisional_matches

    # -- core --------------------------------------------------------------
    def update(self, d: str, home: str, away: str, hs: int, as_: int,
               tournament: str, neutral: bool) -> dict:
        cfg = self.cfg
        day = _days(d)
        r_h, r_a = self._touch(home, day), self._touch(away, day)
        adv = 0.0 if neutral else cfg.home_advantage
        diff = r_h + adv - r_a
        tier = tier_for(tournament)
        gd = hs - as_
        actual = 1.0 if gd > 0 else (0.0 if gd < 0 else 0.5)
        winner_edge = diff if gd > 0 else -diff
        k = cfg.k[tier] * mov_multiplier(gd, winner_edge, cfg)
        delta = actual - expected_score(diff)
        k_h = k * (cfg.provisional_k_mult if self.matches[home] < cfg.provisional_matches else 1.0)
        k_a = k * (cfg.provisional_k_mult if self.matches[away] < cfg.provisional_matches else 1.0)
        rec = {
            "date": d, "home_team": home, "away_team": away, "tournament": tournament,
            "tier": tier, "neutral": neutral, "elo_home_pre": r_h, "elo_away_pre": r_a,
            "elo_diff": diff, "home_matches_pre": self.matches[home],
            "away_matches_pre": self.matches[away], "home_score": hs, "away_score": as_,
        }
        self.ratings[home] = r_h + k_h * delta
        self.ratings[away] = r_a - k_a * delta
        self.matches[home] += 1
        self.matches[away] += 1
        self.last_played[home] = self.last_played[away] = day
        return rec

    def snapshot(self, as_of: str) -> Dict[str, dict]:
        """Ratings as they stood entering `as_of`, with inactivity regression
        applied up to that day (without mutating state)."""
        day = _days(as_of)
        out = {}
        for t, r in self.ratings.items():
            idle = (day - self.last_played[t]) // 365
            if idle >= 1 and self.cfg.inactivity_regress > 0:
                pool = self._established(self.confed.get(t))
                mean = sum(pool) / len(pool) if len(pool) >= 3 else self.cfg.base
                r = mean + (r - mean) * (1 - self.cfg.inactivity_regress) ** idle
            out[t] = {"elo": r, "matches": self.matches[t]}
        return out

    def table(self, min_matches: int = 1) -> pd.DataFrame:
        rows = [{"team": t, "elo": r, "matches": self.matches[t],
                 "confederation": self.confed.get(t), "provisional": self.is_provisional(t)}
                for t, r in self.ratings.items() if self.matches[t] >= min_matches]
        return pd.DataFrame(rows).sort_values("elo", ascending=False).reset_index(drop=True)


def run_history(cfg: WomenEloConfig = WomenEloConfig(), end: Optional[str] = None,
                snapshot_dates: Sequence[str] = (),
                df: Optional[pd.DataFrame] = None,
                ) -> Tuple[WomenElo, pd.DataFrame, Dict[str, Dict[str, dict]]]:
    """Replay matches from cfg.start_date (before `end`, if given). Returns
    the engine, per-match pre-match records, and ratings snapshots taken as
    each date in `snapshot_dates` is reached (pre-tournament freezes)."""
    if df is None:
        df = load_clean()
    df = df[df["date"] >= cfg.start_date]
    if end:
        df = df[df["date"] < end]
    eng = WomenElo(cfg)
    pending = sorted(set(snapshot_dates))
    snaps: Dict[str, Dict[str, dict]] = {}
    recs = []
    cols = zip(df["date"], df["home_team"], df["away_team"], df["home_score"],
               df["away_score"], df["tournament"], df["neutral"])
    for d, h, a, hs, as_, t, n in cols:
        while pending and d >= pending[0]:
            snaps[pending[0]] = eng.snapshot(pending[0])
            pending.pop(0)
        recs.append(eng.update(d, h, a, int(hs), int(as_), t, bool(n)))
    for p in pending:
        snaps[p] = eng.snapshot(p)
    return eng, pd.DataFrame(recs), snaps


if __name__ == "__main__":
    eng, hist, _ = run_history()
    print(f"Processed {len(hist)} matches since {eng.cfg.start_date}\n")
    print(eng.table(min_matches=10).head(30).to_string(index=False))

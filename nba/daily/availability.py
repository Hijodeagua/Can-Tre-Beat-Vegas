"""The availability slot.

Everything the forest knows about who is playing tonight comes through
one function:

    features(cand, p_play) -> DataFrame[game_id, home_all_stars_exp,
                                        home_avail, away_all_stars_exp,
                                        away_avail]

`cand` is the roster table from `nba.model.features.candidates` (one row
per game, team and player on that team's pre-game roster, with his
injury status, recent minutes and All-Star flag) and `p_play` is each
row's chance of playing. The function returns one row per game.

Today `PROVIDER` is `injury_report_features`: the round 1 features built
from the injury report. The star-absence sub-model replaces it by
assigning its own function with the same signature to `PROVIDER` (or by
passing `provider=` to `nba.daily.state.build_state`). Nothing else in
the pipeline needs to change: the slate, the site JSON and the email
read these columns and `star_status` below.

`star_status` is a placeholder for the same branch: each team's top
players by recent minutes and what tonight's injury information says
about them.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from nba.daily.config import STAR_COUNT
from nba.model import features as F
from nba.model import forest as FO

COLUMNS = list(FO.AVAIL_F)
LISTED = ("Out", "Doubtful", "Questionable")
PLACEHOLDER_NOTE = "placeholder: top players by recent minutes and their injury status"


def injury_report_features(cand: pd.DataFrame, p_play: np.ndarray) -> pd.DataFrame:
    """The existing features: expected All-Stars playing, and the share
    of the rotation's minutes expected to be available, per side."""
    return F.team_features(cand, p_play)[["game_id"] + COLUMNS]


PROVIDER: Callable[[pd.DataFrame, np.ndarray], pd.DataFrame] = injury_report_features


def features(cand: pd.DataFrame, p_play: np.ndarray, provider=None) -> pd.DataFrame:
    """Each game's availability columns from the current provider, checked
    for shape so a replacement cannot silently drop a column or a game."""
    out = (provider or PROVIDER)(cand, p_play)
    missing = [c for c in ["game_id"] + COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(f"availability provider left out {missing}")
    if out["game_id"].duplicated().any():
        raise ValueError("availability provider returned a game twice")
    return out[["game_id"] + COLUMNS]


def star_status(cand: pd.DataFrame, game_ids, names: dict[int, str] | None = None,
                n: int = STAR_COUNT) -> dict[tuple[int, str], dict]:
    """{(game_id, side): {"players": [...], "text": ..., "placeholder": True}}
    for the team's `n` players with the most recent minutes."""
    names = names or {}
    out = {}
    part = cand[cand["game_id"].isin(set(game_ids))]
    for (game, side), g in part.groupby(["game_id", "side"], sort=False):
        top = g.nlargest(n, "mpg")
        players = [{"athlete_id": int(a), "name": names.get(int(a), str(int(a))),
                    "status": s if s != "None" else "Not listed", "minutes": round(float(m), 1)}
                   for a, s, m in zip(top["athlete_id"], top["status"], top["mpg"])]
        flagged = [f"{p['name']} ({p['status']})" for p in players if p["status"] in LISTED]
        out[(int(game), side)] = {"players": players, "placeholder": True,
                                  "text": ", ".join(flagged) if flagged else "No top player listed"}
    return out

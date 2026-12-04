"""
Which look-back is best for a team stat?

Every advanced stat can be averaged over the last 3, 5, 7, 10 or 20
games, over the season to date, or over a rolling 365 days
(`advanced.WINDOWS`). This module tests them two ways, on the two
evaluation seasons:

* **Does it describe the team?** For each stat and window, the
  correlation between the windowed average going into a game and what the
  team then did in that game. A window that tracks a real, persistent
  trait scores high; one that is mostly last week's noise scores low.
* **Does it help pick winners?** For each window, the cross-validated log
  loss of a logistic model on the two Elo ratings plus that window's
  version of all the stats (and of each stat on its own), against Elo
  alone.

Windows are counted in games, not calendar days: an NBA team plays three
or four times a week, so "last 3 days" is one or two games and not a
usable sample. The 365-day window is the one calendar-based look-back.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from common import learners
from common.evaluate import score_binary
from nba.model import advanced as A

ELO_F = ["home_elo", "away_elo"]
FORM_REPEATS = 5
FORM_C = 0.03


def stability(tg: pd.DataFrame, windows: pd.DataFrame, spine: pd.DataFrame,
              seasons: list[int]) -> pd.DataFrame:
    """Correlation of each windowed stat with the same team's actual
    value in the game, per stat (rows) and window (columns)."""
    games = spine[spine["season"].isin(seasons) & spine["played"]]
    actual = tg.merge(games[["game_id", "home", "away"]], on="game_id")
    actual["side"] = np.where(actual["team"] == actual["home"], "home", "away")
    w = windows.set_index("game_id")
    rows = {}
    for stat in A.STATS:
        row = {}
        for tag in A.WINDOWS:
            pre = np.where(actual["side"] == "home",
                           w[f"home_{stat}_{tag}"].reindex(actual["game_id"]).to_numpy(),
                           w[f"away_{stat}_{tag}"].reindex(actual["game_id"]).to_numpy())
            ok = ~np.isnan(pre) & actual[stat].notna().to_numpy()
            row[tag] = float(np.corrcoef(pre[ok], actual[stat].to_numpy()[ok])[0, 1]) if ok.sum() > 30 else np.nan
        rows[stat] = row
    return pd.DataFrame.from_dict(rows, orient="index")[list(A.WINDOWS)]


def _cv_loss(pool: pd.DataFrame, cols: list[str], folds) -> float:
    y = pool["home_win"].astype(int)
    losses = []
    for rep in range(FORM_REPEATS):
        per_row = np.zeros(len(pool))
        for tr, te in folds[rep * 5:(rep + 1) * 5]:
            m = learners.make("logistic", C=FORM_C).fit(pool.iloc[tr][cols], y.iloc[tr])
            per_row[te] = score_binary(y.iloc[te].to_numpy(),
                                       m.predict_proba(pool.iloc[te][cols])[:, 1]).per_row_loss
        losses.append(per_row.mean())
    return float(np.mean(losses))


def win_value(pool: pd.DataFrame, seed: int) -> dict:
    """Cross-validated log loss of Elo + one window's stats, per window,
    for all stats together and for each stat alone. Values are the change
    against Elo only: negative is better."""
    strat = pool["season"].astype(str) + "_" + pool["home_win"].astype(int).astype(str)
    folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=FORM_REPEATS,
                                         random_state=seed).split(pool, strat))
    base = _cv_loss(pool, ELO_F, folds)
    together = {tag: _cv_loss(pool, ELO_F + A.window_columns(tag), folds) - base
                for tag in A.WINDOWS}
    single = {stat: {tag: _cv_loss(pool, ELO_F + [f"home_{stat}_{tag}", f"away_{stat}_{tag}"], folds) - base
                     for tag in A.WINDOWS}
              for stat in A.STATS}
    return {"elo_only": base, "all_stats": together, "per_stat": single}


def summarise(stab: pd.DataFrame, value: dict) -> dict:
    per_stat = pd.DataFrame(value["per_stat"]).T[list(A.WINDOWS)]
    return {
        "windows": A.WINDOW_LABELS,
        "stability": {s: {t: round(float(v), 3) for t, v in r.items()} for s, r in stab.iterrows()},
        "stability_mean": {t: round(float(stab[t].mean()), 3) for t in stab},
        "stability_best": {s: str(r.idxmax()) for s, r in stab.iterrows()},
        "stability_wins": stab.idxmax(axis=1).value_counts().to_dict(),
        "elo_only_log_loss": round(value["elo_only"], 5),
        "all_stats_vs_elo": {t: round(v, 5) for t, v in value["all_stats"].items()},
        "per_stat_vs_elo": {s: {t: round(float(v), 5) for t, v in r.items()} for s, r in per_stat.iterrows()},
        "per_stat_best": {s: str(r.idxmin()) for s, r in per_stat.iterrows()},
        "per_stat_mean_vs_elo": {t: round(float(per_stat[t].mean()), 5) for t in per_stat},
    }

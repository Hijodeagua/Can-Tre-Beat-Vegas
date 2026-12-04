"""
Team strength from individual player ratings, built only from the players
expected to play.

The rating can be any per-player number on a points-per-100 scale. The
intended one is **DARKO DPM**; `load_darko` reads an export of it. DARKO
has no public point-in-time archive this pipeline can download, so until
an export is supplied the forest runs on a stand-in, `bpm_prior`: each
player's box plus-minus from the PREVIOUS season (SportsDataverse
`nba_player_impact`), shrunk toward replacement level for low minutes.
The two are kept under different column prefixes (`darko_` / `bpm_`) so a
stand-in number can never be mistaken for DARKO.

**As-of rule.** A game uses each player's rating as of the first day of
the month it is played in: the latest rating dated on or before that day,
never a later one. (`bpm_prior` is dated at the start of the season, so
it trivially satisfies this.)

Four versions per team, plus two gaps:

| column       | definition                                                          |
|--------------|---------------------------------------------------------------------|
| `_total`     | sum of rating x expected minutes share, x5 (five players on court)  |
| `_top5`      | sum of the five best players expected to play                       |
| `_top3`      | sum of the three best                                               |
| `_single`    | the best one                                                        |
| `_top3_gap`  | mean of the top three minus the minutes-weighted mean of the rest   |
| `_star_gap`  | the best player minus the second best                               |

"Expected to play" is a play probability of at least `PLAY_CUTOFF`;
expected minutes are play probability x recent minutes per game.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PLAY_CUTOFF = 0.5
REPLACEMENT = -2.0
SHRINK_MINUTES = 500.0
VERSIONS = ["total", "top5", "top3", "single"]
GAPS = ["top3_gap", "star_gap"]


def columns(prefix: str, parts=tuple(VERSIONS + GAPS)) -> list[str]:
    return [f"{side}_{prefix}_{p}" for side in ("home", "away") for p in parts]


def as_of(ratings: pd.DataFrame, game_dates: pd.Series) -> pd.DataFrame:
    """For each distinct game month, every player's latest rating dated on
    or before the first of that month. `ratings`: athlete_id, date, value.
    Returns athlete_id, month (first-of-month timestamp), value."""
    r = ratings.dropna(subset=["athlete_id", "date", "value"]).sort_values("date")
    months = pd.Series(pd.to_datetime(game_dates).dt.to_period("M").dt.to_timestamp().unique())
    out = []
    for month in sorted(months):
        seen = r[r["date"] <= month]
        if len(seen):
            last = seen.groupby("athlete_id", as_index=False).last()
            out.append(last.assign(month=month)[["athlete_id", "month", "value"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["athlete_id", "month", "value"])


def load_darko(path) -> pd.DataFrame:
    """A DARKO export as (athlete_id, date, value). Expects columns
    `nba_id` (or `athlete_id`), `date`, and `dpm`; one row per player per
    rating date. Ids must already be ESPN athlete ids, or be mapped by the
    caller with the crosswalk."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    pid = "athlete_id" if "athlete_id" in df.columns else "nba_id"
    return pd.DataFrame({"athlete_id": pd.to_numeric(df[pid], errors="coerce"),
                         "date": pd.to_datetime(df["date"], errors="coerce"),
                         "value": pd.to_numeric(df["dpm"], errors="coerce")})


def prior_season_bpm(impact: dict[int, pd.DataFrame], ids: dict[tuple[int, int], int],
                     season_start: dict[int, pd.Timestamp]) -> pd.DataFrame:
    """The stand-in rating table. `impact[y]` is season y's impact file;
    its BPM becomes each player's rating dated at the start of season
    y + 1. Low-minute seasons are shrunk toward replacement level."""
    rows = []
    for y, df in impact.items():
        if df is None or (y + 1) not in season_start:
            continue
        if "season_type" in df.columns:
            df = df[df["season_type"] == "Regular Season"]
        for nba_id, minutes, bpm in zip(df["player_id"], df["min"], df["bpm"]):
            # A player's ESPN id is looked up in either season's crosswalk.
            athlete = ids.get((y + 1, int(nba_id))) or ids.get((y, int(nba_id)))
            if athlete is None or pd.isna(bpm) or pd.isna(minutes):
                continue
            w = minutes / (minutes + SHRINK_MINUTES)
            rows.append((athlete, season_start[y + 1], w * bpm + (1 - w) * REPLACEMENT))
    return pd.DataFrame(rows, columns=["athlete_id", "date", "value"])


def team_values(cand: pd.DataFrame, p_play: np.ndarray, dated: pd.DataFrame,
                game_dates: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """home_/away_ player-value columns per game. `cand` is the roster
    table from features.candidates; `dated` the output of `as_of`;
    `game_dates` maps game_id -> date."""
    c = cand.assign(p=p_play).merge(game_dates, on="game_id")
    c["month"] = c["date"].dt.to_period("M").dt.to_timestamp()
    c = c.merge(dated, on=["athlete_id", "month"], how="left")
    # No rating on file (a rookie, or nobody matched): replacement level.
    c["value"] = c["value"].fillna(REPLACEMENT)
    rows: dict[int, dict] = {}
    for (game, side), g in c.groupby(["game_id", "side"], sort=False):
        row = rows.setdefault(int(game), {"game_id": int(game)})
        exp_min = g["p"] * g["mpg"]
        share = exp_min / exp_min.sum() if exp_min.sum() > 0 else exp_min
        row[f"{side}_{prefix}_total"] = float(5 * (g["value"] * share).sum())
        avail = g[g["p"] >= PLAY_CUTOFF].sort_values("value", ascending=False)
        v = avail["value"].to_numpy()
        row[f"{side}_{prefix}_top5"] = float(v[:5].sum()) if len(v) else np.nan
        row[f"{side}_{prefix}_top3"] = float(v[:3].sum()) if len(v) else np.nan
        row[f"{side}_{prefix}_single"] = float(v[0]) if len(v) else np.nan
        rest = avail.iloc[3:]
        w = (rest["p"] * rest["mpg"]).to_numpy()
        rest_mean = float(np.average(rest["value"], weights=w)) if w.sum() > 0 else np.nan
        row[f"{side}_{prefix}_top3_gap"] = (float(v[:3].mean()) - rest_mean) if len(v) >= 3 else np.nan
        row[f"{side}_{prefix}_star_gap"] = float(v[0] - v[1]) if len(v) >= 2 else np.nan
    return pd.DataFrame(list(rows.values()))

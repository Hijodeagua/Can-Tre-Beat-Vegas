"""
Shot-location stats for the forest model (v1): rim rates, rim accuracy
and shot quality, per team per game, from ESPN's shot-by-shot file.

ESPN's raw coordinates put the hoop at x = 25, y = 0 (feet; the court is
50 wide), so a shot's distance is `hypot(x - 25, y)`. Checked against the
file itself: made threes start at 22 ft (the corners) and made twos stop
at about 21.

| stat        | definition                                                     |
|-------------|----------------------------------------------------------------|
| layup_rate  | layup attempts / field-goal attempts                           |
| dunk_rate   | dunk attempts / field-goal attempts                            |
| rim_pct     | layups and dunks made / attempted                              |
| xefg        | expected effective FG% from where the shots were taken         |
| sq_gap      | actual eFG% minus `xefg` (shot-making over shot quality)       |
| opp_*       | the same, for what the team allows                             |

**Expected eFG.** Every shot falls in one of seven zones (rim, short,
mid-range, long two, corner three, above-the-break three, deep three). A
shot's expected value is the league make rate in its zone times 1.5 for a
three. The league rate used for a game is computed from shots taken on
EARLIER DATES only, so a team's shot quality in a game never depends on
whether those shots went in. Zones with fewer than `MIN_ZONE_SHOTS` prior
attempts give no expectation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba.model import data

ZONES = ["rim", "short", "mid", "long2", "corner3", "arc3", "deep3"]
MIN_ZONE_SHOTS = 2000
OWN = ["layup_rate", "dunk_rate", "rim_pct", "xefg", "sq_gap"]
STATS = OWN + [f"opp_{s}" for s in OWN]


def classify(shots: pd.DataFrame) -> pd.DataFrame:
    """Field-goal attempts only, with zone, three-point flag and result."""
    kind = shots["type_text"].fillna("")
    s = shots[~kind.str.contains("Free Throw", case=False)].copy()
    kind = s["type_text"].fillna("")
    x = pd.to_numeric(s["coordinate_x_raw"], errors="coerce") - 25.0
    y = pd.to_numeric(s["coordinate_y_raw"], errors="coerce")
    dist = np.hypot(x, y)
    corner = (x.abs() >= 22.0) & (y <= 9.0)
    three = (dist >= 23.75) | corner
    zone = np.select(
        [three & corner, three & (dist >= 28.0), three, dist < 4.0, dist < 10.0, dist < 16.0],
        ["corner3", "deep3", "arc3", "rim", "short", "mid"], default="long2")
    return pd.DataFrame({
        "game_id": s["game_id"].astype("int64"),
        "team_id": pd.to_numeric(s["team_id"], errors="coerce"),
        "zone": zone, "three": three.to_numpy(),
        "made": s["scoring_play"].astype(bool).to_numpy(),
        "layup": kind.str.contains("Layup|Finger Roll", case=False).to_numpy(),
        "dunk": kind.str.contains("Dunk", case=False).to_numpy(),
    }).dropna(subset=["team_id"])


def zone_rates(fga: pd.DataFrame) -> pd.DataFrame:
    """League make rate per zone as of each date, from earlier dates only.
    Index: date; columns: zones."""
    daily = (fga.groupby(["date", "zone"])["made"].agg(["sum", "size"]).unstack("zone")
             .fillna(0.0).sort_index())
    made = daily["sum"].cumsum().shift(1)
    att = daily["size"].cumsum().shift(1)
    return (made / att).where(att >= MIN_ZONE_SHOTS).reindex(columns=ZONES)


def team_games(shots: pd.DataFrame, team_box: pd.DataFrame, spine: pd.DataFrame) -> pd.DataFrame:
    """One row per team per played spine game with the stats above."""
    played = spine[spine["played"]][["game_id", "date", "tip"]]
    fga = classify(shots).merge(played, on="game_id")
    rates = zone_rates(fga)
    lookup = rates.stack().rename("p").reset_index()          # (date, zone) -> league rate
    fga = fga.merge(lookup, on=["date", "zone"], how="left")
    fga["exp"] = fga["p"] * np.where(fga["three"], 1.5, 1.0)
    fga["val"] = fga["made"] * np.where(fga["three"], 1.5, 1.0)
    fga["rim"] = fga["layup"] | fga["dunk"]
    fga["rim_made"] = fga["rim"] & fga["made"]
    g = fga.groupby(["game_id", "team_id"]).agg(
        fga=("made", "size"), layup=("layup", "sum"), dunk=("dunk", "sum"),
        rim=("rim", "sum"), rim_made=("rim_made", "sum"),
        # A game before the zone rates exist has no expectation at all.
        exp=("exp", lambda v: v.mean() if v.notna().all() else np.nan), val=("val", "mean"),
    ).reset_index()
    names = team_box[["game_id", "team_id", "team_display_name"]].drop_duplicates()
    names = names.assign(game_id=names["game_id"].astype("int64"),
                         team=names["team_display_name"].map(data.team_name))
    g = g.merge(names[["game_id", "team_id", "team"]], on=["game_id", "team_id"])
    own = pd.DataFrame({
        "game_id": g["game_id"], "team": g["team"],
        "layup_rate": g["layup"] / g["fga"], "dunk_rate": g["dunk"] / g["fga"],
        "rim_pct": (g["rim_made"] / g["rim"]).where(g["rim"] > 0),
        "xefg": g["exp"], "sq_gap": g["val"] - g["exp"],
    })
    opp = own.rename(columns={"team": "opp", **{s: f"opp_{s}" for s in OWN}})
    out = own.merge(opp, on="game_id")
    return out[out["team"] != out["opp"]].drop(columns="opp").reset_index(drop=True)

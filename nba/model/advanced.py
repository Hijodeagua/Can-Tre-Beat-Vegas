"""
Advanced team stats for the NBA model: how each team has been playing
coming into a game.

Per team per game, from the ESPN team box score and ESPN's shot-by-shot
file (`espn_nba_team_boxscores`, `espn_nba_shots`):

| stat          | definition                                                        |
|---------------|-------------------------------------------------------------------|
| off_rtg       | points scored per 100 possessions                                 |
| def_rtg       | points allowed per 100 possessions                                |
| pace          | possessions per game                                              |
| fg3_rate      | share of field-goal attempts that are threes                      |
| efg           | effective field-goal %                                            |
| tov_pct       | turnovers per 100 possessions                                     |
| ft_rate       | free-throw attempts per field-goal attempt                        |
| oreb_pct      | share of its own misses a team rebounds                           |
| layups        | layup attempts per 100 possessions                                |
| layup_pct     | layups made per attempt                                           |
| dunks         | dunks per 100 possessions                                         |
| opp_*         | the same numbers for the team's opponents (what it allows)        |

Possessions are the usual box-score estimate, FGA - OREB + TOV + 0.44 FTA,
averaged over the two teams in the game so both sides share one count.
A shot is a layup or a dunk by ESPN's shot-type label ("Driving Layup
Shot", "Cutting Dunk Shot", ...); tip-ins and hooks are neither.

The model does not see a game's own numbers. Each feature is the mean of
the team's previous `WINDOW` games (regular season, reaching back into
last season early in a new one), and is blank until a team has
`MIN_GAMES` of them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba.model import data

WINDOW = 20
MIN_GAMES = 5

OWN = ["off_rtg", "pace", "fg3_rate", "efg", "tov_pct", "ft_rate", "oreb_pct",
       "layups", "layup_pct", "dunks"]
OPP = ["def_rtg", "opp_fg3_rate", "opp_efg", "opp_tov_pct", "opp_oreb_pct",
       "opp_layups", "opp_dunks"]
STATS = OWN + OPP
FEATURES = [f"{side}_{s}" for side in ("home", "away") for s in STATS]


def shot_counts(shots: pd.DataFrame) -> pd.DataFrame:
    """Layup attempts, layups made and dunks per (game, ESPN team id)."""
    kind = shots["type_text"].fillna("")
    s = pd.DataFrame({
        "game_id": shots["game_id"].astype("int64"),
        "team_id": pd.to_numeric(shots["team_id"], errors="coerce"),
        "layup": kind.str.contains("Layup|Finger Roll", case=False),
        "dunk": kind.str.contains("Dunk", case=False),
        "made": shots["scoring_play"].astype(bool),
    }).dropna(subset=["team_id"])
    s["layup_made"] = s["layup"] & s["made"]
    s["dunk_made"] = s["dunk"] & s["made"]
    out = s.groupby(["game_id", "team_id"])[["layup", "layup_made", "dunk", "dunk_made"]].sum()
    return out.rename(columns={"layup": "layup_att", "dunk": "dunk_att"}).reset_index()


def team_games(team_box: pd.DataFrame, shots: pd.DataFrame, spine: pd.DataFrame) -> pd.DataFrame:
    """One row per team per played spine game with that game's stats."""
    b = team_box.copy()
    b["game_id"] = b["game_id"].astype("int64")
    b = b[b["game_id"].isin(set(spine.loc[spine["played"], "game_id"]))]
    b["team"] = b["team_display_name"].map(data.team_name)
    b = b.drop_duplicates(["game_id", "team"])
    b = b.merge(shot_counts(shots), on=["game_id", "team_id"], how="left")
    num = lambda c: pd.to_numeric(b[c], errors="coerce")   # noqa: E731
    t = pd.DataFrame({
        "game_id": b["game_id"], "team": b["team"],
        "pts": num("team_score"), "fga": num("field_goals_attempted"),
        "fgm": num("field_goals_made"), "fg3a": num("three_point_field_goals_attempted"),
        "fg3m": num("three_point_field_goals_made"), "fta": num("free_throws_attempted"),
        "oreb": num("offensive_rebounds"), "dreb": num("defensive_rebounds"),
        # `turnovers` is player turnovers; `total_turnovers` adds team ones.
        "tov": num("total_turnovers").fillna(num("turnovers")),
        "layup_att": num("layup_att"), "layup_made": num("layup_made"), "dunk_made": num("dunk_made"),
    })
    t["poss_own"] = t["fga"] - t["oreb"] + t["tov"] + 0.44 * t["fta"]
    o = t.rename(columns={c: f"o_{c}" for c in t.columns if c not in ("game_id",)})
    m = t.merge(o, on="game_id")
    m = m[m["team"] != m["o_team"]].copy()
    poss = (m["poss_own"] + m["o_poss_own"]) / 2
    ratio = lambda a, b_: (a / b_).where(b_ > 0)            # noqa: E731
    out = pd.DataFrame({
        "game_id": m["game_id"], "team": m["team"],
        "off_rtg": 100 * ratio(m["pts"], poss), "def_rtg": 100 * ratio(m["o_pts"], poss),
        "pace": poss,
        "fg3_rate": ratio(m["fg3a"], m["fga"]), "opp_fg3_rate": ratio(m["o_fg3a"], m["o_fga"]),
        "efg": ratio(m["fgm"] + 0.5 * m["fg3m"], m["fga"]),
        "opp_efg": ratio(m["o_fgm"] + 0.5 * m["o_fg3m"], m["o_fga"]),
        "tov_pct": 100 * ratio(m["tov"], poss), "opp_tov_pct": 100 * ratio(m["o_tov"], poss),
        "ft_rate": ratio(m["fta"], m["fga"]),
        "oreb_pct": ratio(m["oreb"], m["oreb"] + m["o_dreb"]),
        "opp_oreb_pct": ratio(m["o_oreb"], m["o_oreb"] + m["dreb"]),
        "layups": 100 * ratio(m["layup_att"], poss), "opp_layups": 100 * ratio(m["o_layup_att"], poss),
        "layup_pct": ratio(m["layup_made"], m["layup_att"]),
        "dunks": 100 * ratio(m["dunk_made"], poss), "opp_dunks": 100 * ratio(m["o_dunk_made"], poss),
    })
    return out.merge(spine[["game_id", "tip"]], on="game_id")


def rolling_features(tg: pd.DataFrame, spine: pd.DataFrame,
                     window: int = WINDOW, min_games: int = MIN_GAMES) -> pd.DataFrame:
    """home_/away_ pre-game rolling means for every spine game: the mean
    of each stat over the team's previous `window` played games, shifted
    so a game never contributes to its own row."""
    tg = tg.sort_values(["team", "tip", "game_id"])
    rolled = (tg.groupby("team")[STATS]
              .apply(lambda g: g.rolling(window, min_periods=min_games).mean())
              .reset_index(level=0, drop=True))
    rolled[["team", "tip", "game_id"]] = tg[["team", "tip", "game_id"]]
    # For each scheduled game, the latest rolled row strictly before its tip.
    out = spine[["game_id"]].copy()
    rolled = rolled.sort_values("tip")
    for side in ("home", "away"):
        want = spine[["game_id", "tip", side]].rename(columns={side: "team"}).sort_values("tip")
        got = pd.merge_asof(want, rolled.drop(columns="game_id"), on="tip", by="team",
                            allow_exact_matches=False)
        got = got.set_index("game_id")[STATS].add_prefix(f"{side}_")
        out = out.merge(got, left_on="game_id", right_index=True, how="left")
    return out


# Form windows: the same stats over different look-backs. A tag is the
# suffix a window's columns carry ("home_off_rtg_g5").
WINDOWS: dict[str, tuple[str, int | None]] = {
    "g3": ("games", 3), "g5": ("games", 5), "g7": ("games", 7), "g10": ("games", 10),
    "g20": ("games", 20), "season": ("season", None), "d365": ("days", 365),
}
WINDOW_LABELS = {"g3": "last 3 games", "g5": "last 5 games", "g7": "last 7 games",
                 "g10": "last 10 games", "g20": "last 20 games", "season": "season to date",
                 "d365": "rolling 365 days"}


def window_columns(tag: str) -> list[str]:
    return [f"{side}_{s}_{tag}" for side in ("home", "away") for s in STATS]


def _rolled(tg: pd.DataFrame, kind: str, n: int | None, stats=None) -> pd.DataFrame:
    """Per team-game, the mean of each stat over the window ENDING at
    that game (inclusive); the caller shifts it to "before the next one"."""
    STATS = list(stats) if stats is not None else globals()["STATS"]   # noqa: N806
    tg = tg.sort_values(["team", "tip", "game_id"])
    if kind == "games":
        # A short window may start once it is full; a long one once it has 5.
        need = min(n, MIN_GAMES)
        out = (tg.groupby("team")[STATS].apply(lambda g: g.rolling(n, min_periods=need).mean())
               .reset_index(level=0, drop=True))
    elif kind == "season":
        out = (tg.groupby(["team", "season"])[STATS]
               .apply(lambda g: g.expanding(min_periods=3).mean())
               .reset_index(level=[0, 1], drop=True))
    elif kind == "days":
        out = (tg.set_index("tip").groupby("team")[STATS]
               .apply(lambda g: g.rolling(f"{n}D", min_periods=MIN_GAMES).mean()))
        out = out.reset_index(level=0, drop=True)
        out.index = tg.index
    else:
        raise ValueError(kind)
    out[["team", "tip", "season"]] = tg[["team", "tip", "season"]]
    return out


def window_features(tg: pd.DataFrame, spine: pd.DataFrame, tags=tuple(WINDOWS),
                    stats=None) -> pd.DataFrame:
    """home_/away_ pre-game means of every stat for every window in
    `tags`, one row per spine game. "Season to date" is blank for a team's
    first three games of a season; nothing from another season is used
    for it, where the game and day windows reach back across the summer."""
    STATS = list(stats) if stats is not None else globals()["STATS"]   # noqa: N806
    tg = tg.merge(spine[["game_id", "season"]], on="game_id") if "season" not in tg else tg
    out = spine[["game_id"]].copy()
    for tag in tags:
        kind, n = WINDOWS[tag]
        rolled = _rolled(tg, kind, n, STATS).sort_values("tip")
        for side in ("home", "away"):
            want = (spine[["game_id", "tip", "season", side]].rename(columns={side: "team"})
                    .sort_values("tip"))
            got = pd.merge_asof(want, rolled, on="tip", by="team", allow_exact_matches=False,
                                suffixes=("", "_src"))
            if kind == "season":       # last season's final average is not this season's form
                got.loc[got["season"] != got["season_src"], STATS] = np.nan
            got = got.set_index("game_id")[STATS]
            got.columns = [f"{side}_{s}_{tag}" for s in STATS]
            out = out.merge(got, left_on="game_id", right_index=True, how="left")
    return out


def load_team_games(seasons, spine: pd.DataFrame, cache) -> pd.DataFrame:
    boxes = [f for y in seasons
             if (f := data.fetch("espn_nba_team_boxscores", f"team_box_{y}.parquet", cache)) is not None]
    shots = [f for y in seasons
             if (f := data.fetch("espn_nba_shots", f"shots_{y}.parquet", cache)) is not None]
    return team_games(pd.concat(boxes, ignore_index=True), pd.concat(shots, ignore_index=True), spine)


def load(seasons, spine: pd.DataFrame, cache) -> pd.DataFrame:
    return rolling_features(load_team_games(seasons, spine, cache), spine)

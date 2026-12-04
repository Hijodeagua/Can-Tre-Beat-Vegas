"""Round 3: a play-likelihood model with no injury report.

For every player on a team's pre-game roster, the chance he plays that
game, learned from past box scores alone. The label is "logged at least
a minute", taken from the box score. It is an ordinary supervised model,
refitted every week on everything before that week (walk-forward).

**Who is a candidate.** There are no dated rosters this far back, so the
rule is: a player is a candidate for a team's game if he played for that
team in its last 20 games (counted straight through the summer, so the
previous season's closing roster carries into the new one), and his most
recent game anywhere was for that team.

Nothing in this file reads an injury report, a betting line, or anything
dated at or after tip-off. The report-based model of rounds 1 and 2 stays
where it was, in ``features.PlayModel``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import features as F
from . import player_value as PV

ROSTER_GAMES = 20
DURABILITY_START = 0.85
DURABILITY_GRID = [(k, m) for k in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8)
                   for m in (0.5, 1.0, 1.5, 2.0, 3.0)]
STAR_COUNT = 24                 # players per season called stars, by rating
ROTATION_COUNT = 150            # the next tier, for the splits
EPS = 1e-6

PLAY_F = ["age", "exp", "value", "played_last", "missed", "streak", "min_drop", "mpg10", "last_min",
          "share_season", "share_last", "min_7d", "min_14d", "player_rest", "team_rest", "b2b",
          "b2b_first", "miles", "games_6d", "home", "win_pct", "progress", "late_losing",
          "elo_edge", "elo_abs", "season", "durability"]
FORBIDDEN = ("status", "report", "injur", "close", "odds", "played_this", "label")
AVL_PARTS = ["best", "top3", "top5", "full", "minutes", "stars"]
AVL_F = [f"{side}_avl_{p}" for side in ("home", "away") for p in AVL_PARTS]


# --------------------------------------------------------------------------
# candidates and labels
# --------------------------------------------------------------------------
def team_games(spine: pd.DataFrame) -> pd.DataFrame:
    """One row per team per played game, in order, with the team's running
    game number overall (`tidx`) and in the season (`sidx`)."""
    played = spine[spine["played"]]
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        sides.append(pd.DataFrame({
            "game_id": played["game_id"], "season": played["season"], "tip": played["tip"],
            "date": played["date"], "team": played[side], "opp": played[other], "side": side,
            "won": (played["home_win"] == (1.0 if side == "home" else 0.0)).astype(float),
            "neutral": played["neutral"]}))
    t = pd.concat(sides, ignore_index=True).sort_values(["team", "tip", "game_id"]).reset_index(drop=True)
    t["tidx"] = t.groupby("team").cumcount()
    t["sidx"] = t.groupby(["team", "season"]).cumcount()
    wins = t.groupby(["team", "season"])["won"].cumsum() - t["won"]
    t["win_pct"] = (wins / t["sidx"]).where(t["sidx"] > 0)
    # The length of the schedule, unplayed games included, so "how far into
    # the season" is right for a season still in progress.
    scheduled = pd.concat([spine[["season", "home"]].rename(columns={"home": "team"}),
                           spine[["season", "away"]].rename(columns={"away": "team"})])
    scheduled = scheduled.groupby(["team", "season"]).size().rename("season_games").reset_index()
    t = t.merge(scheduled, on=["team", "season"], how="left")
    nxt = t.groupby(["team", "season"])["date"].shift(-1)
    t["b2b_first"] = ((nxt - t["date"]).dt.days == 1).astype(int)
    return t


def appearances(box: pd.DataFrame, spine: pd.DataFrame) -> pd.DataFrame:
    """Every (game, team, player) with at least a minute played."""
    pg = F.player_games(box, spine)
    pg = pg[pg["minutes"] > 0].drop_duplicates(["game_id", "athlete_id"])
    return pg[["game_id", "team", "athlete_id", "minutes", "tip", "season"]]


def candidates(spine: pd.DataFrame, box: pd.DataFrame, window: int = ROSTER_GAMES) -> pd.DataFrame:
    """One row per (team game, candidate player), with `played` (1/0, blank
    where the game has no box score) and the team-game counters."""
    tg = team_games(spine)
    app = appearances(box, spine).merge(tg[["game_id", "team", "tidx"]], on=["game_id", "team"])
    app = app.sort_values(["team", "athlete_id", "tidx"]).reset_index(drop=True)
    grp = app.groupby(["team", "athlete_id"])
    prev = grp["tidx"].shift(1)
    run_start = (prev.isna() | (app["tidx"] - prev > 1)).astype(int)
    app["streak"] = app.groupby(run_start.cumsum()).cumcount() + 1
    nxt = grp["tidx"].shift(-1)
    last_game = app["team"].map(tg.groupby("team")["tidx"].max())
    end = np.minimum(app["tidx"] + window, nxt.fillna(np.inf))
    end = np.minimum(end, last_game).astype(int)
    n = (end - app["tidx"]).clip(lower=0).to_numpy()
    src = np.repeat(np.arange(len(app)), n)
    offset = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 1
    c = pd.DataFrame({"team": app["team"].to_numpy()[src],
                      "athlete_id": app["athlete_id"].to_numpy()[src],
                      "tidx": app["tidx"].to_numpy()[src] + offset,
                      "missed": offset - 1,
                      "streak": np.where(offset == 1, app["streak"].to_numpy()[src], 0)})
    c = c.merge(tg, on=["team", "tidx"])
    played = app[["team", "athlete_id", "tidx", "minutes"]].rename(columns={"minutes": "minutes_played"})
    c = c.merge(played, on=["team", "athlete_id", "tidx"], how="left")
    has_box = set(F.player_games(box, spine)["game_id"])
    c["played"] = c["minutes_played"].notna().astype(float).where(c["game_id"].isin(has_box))
    # He is only this team's player if his last game anywhere was for it.
    every = appearances(box, spine).sort_values("tip")[["athlete_id", "tip", "team"]]
    every = every.rename(columns={"team": "last_team", "tip": "last_tip"})
    every["tip"] = every["last_tip"]
    c = pd.merge_asof(c.sort_values("tip"), every, on="tip", by="athlete_id",
                      allow_exact_matches=False)
    c = c[c["last_team"] == c["team"]].drop(columns=["last_team", "minutes_played"])
    return c.sort_values(["tip", "game_id", "team", "athlete_id"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# inputs, all from before tip
# --------------------------------------------------------------------------
def _asof(c: pd.DataFrame, timeline: pd.DataFrame, at: pd.Series, cols: list[str]) -> pd.DataFrame:
    left = pd.DataFrame({"athlete_id": c["athlete_id"].to_numpy(), "t": at.to_numpy(),
                         "row": np.arange(len(c))}).sort_values("t")
    got = pd.merge_asof(left, timeline[["athlete_id", "t"] + cols].sort_values("t"), on="t",
                        by="athlete_id", allow_exact_matches=False)
    return got.sort_values("row")[cols].reset_index(drop=True)


def add_inputs(c: pd.DataFrame, box: pd.DataFrame, spine: pd.DataFrame, sched: pd.DataFrame,
               elo_table: pd.DataFrame, bios: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Attach every model input to the candidate rows."""
    c = c.reset_index(drop=True).copy()
    tl = appearances(box, spine).sort_values(["athlete_id", "tip"]).reset_index(drop=True)
    g = tl.groupby("athlete_id")
    tl["cum_min"] = g["minutes"].cumsum()
    tl["mpg10"] = g["minutes"].transform(lambda v: v.rolling(10, min_periods=1).mean())
    tl["prev10"] = g["minutes"].transform(lambda v: v.shift(1).rolling(10, min_periods=3).mean())
    tl["season_count"] = tl.groupby(["athlete_id", "season"]).cumcount() + 1
    tl["t"], tl["last_t"] = tl["tip"], tl["tip"]
    tl = tl.rename(columns={"minutes": "last_min", "season": "last_season"})
    last = _asof(c, tl, c["tip"], ["last_t", "last_min", "mpg10", "prev10", "cum_min", "last_season",
                                   "season_count"])
    c["last_min"], c["mpg10"] = last["last_min"], last["mpg10"]
    c["min_drop"] = last["last_min"] - last["prev10"]
    c["player_rest"] = (c["tip"] - last["last_t"]).dt.days.clip(upper=30)
    for days in (7, 14):
        before = _asof(c, tl, c["tip"] - pd.Timedelta(days=days), ["cum_min"])["cum_min"].fillna(0.0)
        c[f"min_{days}d"] = last["cum_min"].fillna(0.0) - before
    this = np.where(last["last_season"] == c["season"], last["season_count"], 0.0)
    c["share_season"] = (pd.Series(this, index=c.index) / c["sidx"]).where(c["sidx"] > 0).clip(upper=1.0)
    per_season = tl.groupby(["athlete_id", "last_season"]).size().rename("games").reset_index()
    per_season["season"] = per_season["last_season"] + 1
    length = spine[spine["played"]].groupby("season").size() * 2 / spine.groupby("season")["home"].nunique()
    per_season["share_last"] = (per_season["games"] / per_season["last_season"].map(length)).clip(upper=1.0)
    c = c.merge(per_season[["athlete_id", "season", "share_last"]], on=["athlete_id", "season"], how="left")
    c["share_last"] = c["share_last"].fillna(0.0)
    c["played_last"] = (c["missed"] == 0).astype(int)
    c["streak"] = c["streak"].clip(upper=ROSTER_GAMES)

    side = {}
    for s in ("home", "away"):
        part = sched[["game_id", f"{s}_rest", f"{s}_b2b", f"{s}_miles", f"{s}_games_6d"]].copy()
        part.columns = ["game_id", "team_rest", "b2b", "miles", "games_6d"]
        side[s] = part.assign(side=s)
    c = c.merge(pd.concat(side.values()), on=["game_id", "side"], how="left")
    e = elo_table[["game_id", "home_elo", "away_elo"]]
    c = c.merge(e, on="game_id", how="left")
    own = np.where(c["side"] == "home", c["home_elo"], c["away_elo"])
    opp = np.where(c["side"] == "home", c["away_elo"], c["home_elo"])
    c["elo_edge"], c["elo_abs"] = own - opp, np.abs(own - opp)
    c = c.drop(columns=["home_elo", "away_elo"])
    c["home"] = (c["side"] == "home").astype(int)
    c["progress"] = c["sidx"] / c["season_games"]
    c["late_losing"] = c["progress"] * (0.5 - c["win_pct"].fillna(0.5))

    c = c.merge(bios, on="athlete_id", how="left")
    c["age"] = (c["date"] - c["birth"]).dt.days / 365.25
    c["exp"] = (c["season"] - c["rookie_season"]).clip(lower=0)
    c["month"] = c["date"].dt.to_period("M").dt.to_timestamp()
    dated = PV.as_of(ratings, c["date"])
    c = c.merge(dated, on=["athlete_id", "month"], how="left")
    c = c.drop(columns=["birth", "rookie_season", "month"])
    return c.sort_values(["tip", "game_id", "team", "athlete_id"]).reset_index(drop=True)


def tiers(c: pd.DataFrame) -> pd.Series:
    """star / rotation / role, from each season's ranking of the ratings
    of the players who were candidates in it."""
    best = c.groupby(["season", "athlete_id"])["value"].first().reset_index()
    best["rank"] = best.groupby("season")["value"].rank(ascending=False, method="first")
    best["tier"] = np.select([best["rank"] <= STAR_COUNT, best["rank"] <= ROTATION_COUNT],
                             ["star", "rotation"], default="role")
    best.loc[best["value"].isna(), "tier"] = "role"
    return c.merge(best[["season", "athlete_id", "tier"]], on=["season", "athlete_id"], how="left")["tier"]


# --------------------------------------------------------------------------
# durability: an Elo-style rating of how reliably a player suits up
# --------------------------------------------------------------------------
def durability(athlete: np.ndarray, played: np.ndarray, b2b: np.ndarray, k: float,
               b2b_mult: float, start: float = DURABILITY_START) -> np.ndarray:
    """Each row's rating BEFORE that game. Rows must be in time order.
    After the game the rating moves toward 1 if he played and toward 0 if
    he sat, by k (times `b2b_mult` on the second night of a back-to-back).
    A row with no label leaves the rating alone."""
    rating: dict[int, float] = {}
    out = np.empty(len(athlete))
    for i in range(len(athlete)):
        a = athlete[i]
        r = rating.get(a, start)
        out[i] = r
        y = played[i]
        if y == y:                                   # not NaN
            step = min(1.0, k * (b2b_mult if b2b[i] else 1.0))
            rating[a] = r + step * (y - r)
    return out


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def tune_durability(c: pd.DataFrame, upto_season: int, grid=DURABILITY_GRID) -> tuple[dict, list[dict]]:
    """Pick the update size by how well the rating alone predicts playing,
    on seasons up to `upto_season` only."""
    a, y, b = c["athlete_id"].to_numpy(), c["played"].to_numpy(), c["b2b"].to_numpy()
    mask = (c["season"] <= upto_season).to_numpy() & ~np.isnan(y)
    table = []
    for k, m in grid:
        r = durability(a, y, b, k, m)
        table.append({"k": k, "b2b_mult": m, "log_loss": log_loss(y[mask], np.clip(r[mask], 0.02, 0.98))})
    best = min(table, key=lambda t: t["log_loss"])
    return best, table


# --------------------------------------------------------------------------
# the weekly walk-forward loop
# --------------------------------------------------------------------------
def week_of(dates: pd.Series) -> pd.Series:
    """The Monday that starts each date's week."""
    d = pd.to_datetime(dates).dt.normalize()
    return d - pd.to_timedelta(d.dt.weekday, unit="D")


def make_model(kind: str):
    if kind == "logistic":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(C=1.0, max_iter=300))
    if kind == "boosting":
        return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.1, max_leaf_nodes=31,
                                              min_samples_leaf=200, l2_regularization=1.0,
                                              random_state=0)
    raise ValueError(kind)


def walk_forward(x: pd.DataFrame, y: np.ndarray, week: np.ndarray, predict_weeks, factory,
                 on_fit=None) -> np.ndarray:
    """For each week in `predict_weeks`: fit on every labelled row from an
    EARLIER week and predict that week's rows. Returns one probability
    per row, blank for rows in weeks that were not predicted."""
    out = np.full(len(x), np.nan)
    labelled = ~np.isnan(y)
    for w in sorted(predict_weeks):
        train = (week < w) & labelled
        test = week == w
        if not test.any() or train.sum() == 0 or len(np.unique(y[train])) < 2:
            continue
        model = factory().fit(x[train], y[train])
        if on_fit is not None:
            on_fit(w, week[train].max())
        out[test] = model.predict_proba(x[test])[:, 1]
    return out


def baselines(c: pd.DataFrame, week: np.ndarray, predict_weeks) -> pd.DataFrame:
    """Two reference forecasts, built walk-forward from earlier weeks only:
    the league base rate, and "he plays if he played last game" given as
    the two historical rates behind that rule."""
    y = c["played"].to_numpy()
    last = c["played_last"].to_numpy()
    base, rule = np.full(len(c), np.nan), np.full(len(c), np.nan)
    ok = ~np.isnan(y)
    frame = pd.DataFrame({"week": week[ok], "y": y[ok], "last": last[ok]})
    per = frame.groupby(["week", "last"])["y"].agg(["sum", "size"]).unstack("last").fillna(0.0).sort_index()
    cum = per.cumsum().shift(1)
    for w in sorted(predict_weeks):
        if w not in cum.index or cum.loc[w].isna().any() or cum.loc[w]["size"].sum() == 0:
            continue
        row = cum.loc[w]
        rows = week == w
        base[rows] = row["sum"].sum() / row["size"].sum()
        for flag in (0, 1):
            if row[("size", flag)] > 0:
                rule[rows & (last == flag)] = row[("sum", flag)] / row[("size", flag)]
    return pd.DataFrame({"p_base": base, "p_rule": rule}, index=c.index)


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
def score(y: np.ndarray, p: np.ndarray) -> dict:
    return {"n": int(len(y)), "play_rate": float(y.mean()) if len(y) else np.nan,
            "log_loss": log_loss(y, p) if len(y) else np.nan,
            "brier": float(np.mean((p - y) ** 2)) if len(y) else np.nan,
            "accuracy": float(np.mean((p >= 0.5) == (y > 0.5))) if len(y) else np.nan}


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return [{"bucket": f"{edges[b]:.1f} to {edges[b + 1]:.1f}", "n": int((which == b).sum()),
             "predicted": float(p[which == b].mean()), "actual": float(y[which == b].mean())}
            for b in range(bins) if (which == b).any()]


def era(season: int) -> str:
    return ("1998-99 to 2003-04" if season <= 2004 else "2004-05 to 2010-11" if season <= 2011
            else "2011-12 to 2016-17" if season <= 2017 else "2017-18 to 2021-22" if season <= 2022
            else "2022-23 on")


def splits(c: pd.DataFrame, p_cols: dict[str, str]) -> list[dict]:
    """Log loss of every forecast in `p_cols` on each slice."""
    d = c[c["played"].notna() & c[list(p_cols.values())].notna().all(axis=1)].copy()
    d["age_band"] = pd.cut(d["age"], [0, 24, 28, 32, 60], labels=["under 24", "24 to 27", "28 to 31", "32 and up"])
    d["era"] = d["season"].map(era)
    d["back_to_back"] = np.where(d["b2b"] == 1, "second night", np.where(d["b2b_first"] == 1, "first night", "neither"))
    rows = []
    for name, col in (("all", None), ("back-to-back", "back_to_back"), ("age", "age_band"),
                      ("player value", "tier"), ("era", "era")):
        groups = [("all", d)] if col is None else list(d.groupby(col, observed=True))
        for label, g in groups:
            row = {"split": name, "group": str(label), "n": len(g), "play_rate": float(g["played"].mean())}
            for key, pc in p_cols.items():
                row[f"log_loss_{key}"] = log_loss(g["played"].to_numpy(), g[pc].to_numpy())
            rows.append(row)
    return rows


def weekly_scores(c: pd.DataFrame, p_cols: dict[str, str]) -> pd.DataFrame:
    d = c[c["played"].notna() & c[list(p_cols.values())].notna().all(axis=1)]
    rows = []
    for (w, season), g in d.groupby(["week", "season"]):
        y = g["played"].to_numpy()
        row = {"week": w.date().isoformat(), "season": int(season), "players": len(g),
               "play_rate": float(y.mean())}
        for key, pc in p_cols.items():
            p = g[pc].to_numpy()
            row[f"log_loss_{key}"] = log_loss(y, p)
            row[f"brier_{key}"] = float(np.mean((p - y) ** 2))
            row[f"accuracy_{key}"] = float(np.mean((p >= 0.5) == (y > 0.5)))
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# roll the player probabilities up to team features
# --------------------------------------------------------------------------
def expected_top(values: np.ndarray, p: np.ndarray, k: int, fill: float) -> float:
    """Expected sum of the k best values among the players who play, each
    playing independently with probability p; an empty slot is worth `fill`."""
    order = np.argsort(-values)
    count = np.zeros(k + 1)                    # P(j better players play), j capped at k
    count[0] = 1.0
    total = 0.0
    for i in order:
        total += values[i] * p[i] * count[:k].sum()
        nxt = count * (1 - p[i])
        nxt[1:] += count[:-1] * p[i]
        nxt[k] += count[k] * p[i]
        count = nxt
    slots = sum((k - j) * count[j] for j in range(k))
    return float(total + fill * slots)


def team_rollup(c: pd.DataFrame, p: np.ndarray, star: np.ndarray) -> pd.DataFrame:
    """home_/away_ availability columns per game from the player
    probabilities: expected value of the best player, the top 3, the top
    5 and the whole roster (missing minutes filled at replacement level),
    the share of the rotation's minutes expected to be available, and the
    expected number of stars."""
    d = c[["game_id", "side"]].copy()
    d["p"], d["v"], d["m"], d["star"] = p, c["value"].fillna(PV.REPLACEMENT).to_numpy(), \
        c["mpg10"].fillna(0.0).to_numpy(), star
    rows: dict[int, dict] = {}
    for (game, side), g in d.groupby(["game_id", "side"], sort=False):
        v, pp, m = g["v"].to_numpy(), g["p"].to_numpy(), g["m"].to_numpy()
        row = rows.setdefault(int(game), {"game_id": int(game)})
        if np.isnan(pp).any():
            continue
        row[f"{side}_avl_best"] = expected_top(v, pp, 1, PV.REPLACEMENT)
        row[f"{side}_avl_top3"] = expected_top(v, pp, 3, PV.REPLACEMENT)
        row[f"{side}_avl_top5"] = expected_top(v, pp, 5, PV.REPLACEMENT)
        minutes = float((pp * m).sum())
        row[f"{side}_avl_full"] = float(((pp * m * v).sum() + max(0.0, 240.0 - minutes) * PV.REPLACEMENT) / 48.0)
        top = np.argsort(-m)[:F.ROTATION]
        row[f"{side}_avl_minutes"] = float((pp[top] * m[top]).sum() / m[top].sum()) if m[top].sum() > 0 else np.nan
        row[f"{side}_avl_stars"] = float((pp * g["star"].to_numpy()).sum())
    return pd.DataFrame(list(rows.values())).reindex(columns=["game_id"] + AVL_F)


def roster_features(c: pd.DataFrame, stars: dict[int, set[int]]) -> pd.DataFrame:
    """The roster family for the long history: veterans (8 or more seasons)
    and last season's All-Stars on each side. All-Stars are blank where
    the previous season's All-Star box score is not in the source."""
    d = c[["game_id", "side", "season", "athlete_id", "exp"]].copy()
    d["veteran"] = (d["exp"].fillna(0) >= F.VETERAN_YEARS).astype(int)
    prior = d["season"] - 1
    d["all_star"] = [float(a in stars[s]) if s in stars else np.nan
                     for a, s in zip(d["athlete_id"], prior)]
    agg = d.groupby(["game_id", "side"]).agg(veterans=("veteran", "sum"),
                                             all_stars=("all_star", lambda v: v.sum(min_count=1)))
    wide = agg.unstack("side")
    wide.columns = [f"{side}_{name}" for name, side in wide.columns]
    return wide.reset_index()

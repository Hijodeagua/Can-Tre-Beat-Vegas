"""Round 5: what a star's absence costs, in points of team margin.

For every player and every game, from EARLIER games only:

1. **Adjusted margin.** A team's margin with the opponent's strength and
   the venue taken out (opponent Elo and home court, turned into points
   with one slope fitted on seasons before the test seasons).
2. **Raw swing.** Inside each team-season the player has been part of:
   the team's mean adjusted margin in the games he played minus the mean
   in the games he sat. A team-season with `p` played and `s` sat games
   carries the weight ``p*s/(p+s)`` (the number of games the difference
   is worth), times ``decay ** seasons ago``. The weighted mean of those
   differences is the raw swing and the summed weight is `n`.
3. **Rating swing.** What the rating alone says: rating above
   replacement, times his share of a game (minutes per game over his last
   ten games, out of 48). Box plus-minus is points per 100 possessions
   and a game is close to 100 possessions, so this is in points.
4. **Shrunk swing.** ``(n*raw + k*prior) / (n + k)`` with
   ``prior = scale * rating swing``. `scale` is refitted before each
   season on the seasons before it (how many points of real swing one
   point of rating swing has been worth), and `k` is how many games of
   evidence the prior counts for. `decay` and `k` are chosen on the
   seasons up to 2024-25; the test seasons choose nothing.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import elo
from . import forest as FO
from . import player_value as PV
from . import star_data as SD
from . import star_inputs as SI

DECAYS = (0.25, 0.5, 0.7, 0.85, 1.0)
KS = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0)
FIT_FIRST = 2012                 # first season whose on/off differences are used
TUNE_SEASONS = list(range(2014, 2026))      # 2013-14 to 2024-25
LAST_FIT_SEASON = 2025
RECENT = 10                      # games behind "minutes per game lately"
MIN_SCALE_SEGMENTS = 50


# --------------------------------------------------------------------------
# the adjusted margin
# --------------------------------------------------------------------------
def points_per_elo(base: dict, last_season: int = LAST_FIT_SEASON) -> float:
    """Points of margin per Elo point: least squares through the origin
    on played games up to `last_season`."""
    e = base["spine"].merge(base["elo"][["game_id", "home_elo", "away_elo"]], on="game_id")
    e = e[e["played"] & (e["season"] <= last_season)]
    adv = np.where(e["neutral"], 0.0, FO.elo_params().home_adv)
    edge = (e["home_elo"] - e["away_elo"] + adv).to_numpy()
    margin = (e["home_score"] - e["away_score"]).to_numpy()
    return float((edge * margin).sum() / (edge ** 2).sum())


def adjusted_margin(tg: pd.DataFrame, slope: float) -> np.ndarray:
    """Team margin minus what an average team would expect against this
    opponent at this venue. The team's own strength stays in."""
    adv = FO.elo_params().home_adv
    venue = np.where(tg["neutral"], 0.0, np.where(tg["side"] == "home", adv, -adv))
    return (tg["team_margin"] - slope * ((elo.MEAN - tg["opp_elo"]) + venue)).to_numpy()


# --------------------------------------------------------------------------
# one row per player per team game he was on the roster for
# --------------------------------------------------------------------------
def player_games(base: dict, mem: pd.DataFrame, slope: float) -> pd.DataFrame:
    tg = base["tg"]
    t = tg[["game_id", "team", "season", "tip", "date", "played"]].assign(adj=adjusted_margin(tg, slope))
    pg = mem[["game_id", "team", "athlete_id"]].merge(t, on=["game_id", "team"])
    reg = base["box"][base["box"]["season_type"] == 2][["game_id", "athlete_id", "minutes"]]
    pg = pg.merge(reg, on=["game_id", "athlete_id"], how="left")
    pg["on"] = (pg["minutes"].fillna(0.0) > 0).astype(float)
    pg["valid"] = pg["played"] & pg["adj"].notna()
    return pg.drop(columns=["minutes"]).sort_values(["athlete_id", "tip", "game_id"]).reset_index(drop=True)


def raw_swings(pg: pd.DataFrame, decays=DECAYS) -> pd.DataFrame:
    """For every row of `pg` (sorted by player, then time) the raw swing
    and its weight from the player's EARLIER games, one pair of columns
    per decay: ``raw_<decay>``, ``n_<decay>``. Also `sat_before` and
    `played_before`, the games behind them."""
    n_rows = len(pg)
    out = {f"raw_{d}": np.full(n_rows, np.nan) for d in decays}
    out.update({f"n_{d}": np.zeros(n_rows) for d in decays})
    out["sat_before"], out["played_before"] = np.zeros(n_rows), np.zeros(n_rows)
    athlete = pg["athlete_id"].to_numpy()
    season = pg["season"].to_numpy()
    seg_key = pg["team"].astype(str).to_numpy() + "|" + pg["season"].astype(str).to_numpy()
    on, adj = pg["on"].to_numpy(), np.nan_to_num(pg["adj"].to_numpy())
    valid = pg["valid"].to_numpy().astype(float)
    bounds = np.flatnonzero(np.r_[True, athlete[1:] != athlete[:-1], True])
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        codes, keys = pd.factorize(seg_key[lo:hi])
        m = len(keys)
        hot = np.zeros((hi - lo, m))
        hot[np.arange(hi - lo), codes] = 1.0
        seg_season = np.array([int(k.rsplit("|", 1)[1]) for k in keys])

        def before(weight: np.ndarray) -> np.ndarray:
            total = np.cumsum(hot * weight[:, None], axis=0)
            return np.vstack([np.zeros((1, m)), total[:-1]])

        v, o, y = valid[lo:hi], on[lo:hi], adj[lo:hi]
        n_on, n_off = before(v * o), before(v * (1 - o))
        sum_on, sum_off = before(v * o * y), before(v * (1 - o) * y)
        both = (n_on > 0) & (n_off > 0)
        diff = np.where(both, sum_on / np.maximum(n_on, 1) - sum_off / np.maximum(n_off, 1), 0.0)
        worth = np.where(both, n_on * n_off / np.maximum(n_on + n_off, 1), 0.0)
        ago = np.clip(season[lo:hi, None] - seg_season[None, :], 0, None)
        for d in decays:
            w = worth * d ** ago
            total = w.sum(axis=1)
            out[f"n_{d}"][lo:hi] = total
            out[f"raw_{d}"][lo:hi] = np.where(total > 0, (w * diff).sum(axis=1) / np.maximum(total, 1e-12), np.nan)
        out["sat_before"][lo:hi], out["played_before"][lo:hi] = n_off.sum(axis=1), n_on.sum(axis=1)
    return pd.DataFrame(out, index=pg.index)


def recent_minutes(base: dict, rows: pd.DataFrame) -> np.ndarray:
    """Minutes per game over the player's last ten games before each row."""
    box = base["box"]
    app = box[(box["season_type"] == 2) & (box["minutes"] > 0)].sort_values(["athlete_id", "tip"]).copy()
    app["mpg_recent"] = app.groupby("athlete_id")["minutes"].transform(lambda v: v.rolling(RECENT, min_periods=1).mean())
    app["t"] = app["tip"]
    return SI._asof(rows, app, rows["tip"], ["mpg_recent"])["mpg_recent"].fillna(0.0).to_numpy()


def rating_swing(value, minutes) -> np.ndarray:
    """What the rating alone says an absence costs."""
    return np.clip(np.asarray(value, float) - PV.REPLACEMENT, 0.0, None) * np.asarray(minutes, float) / 48.0


def shrink(raw, n, prior, k: float) -> np.ndarray:
    """``(n*raw + k*prior) / (n + k)``; with no earlier games, the prior."""
    raw, n, prior = np.asarray(raw, float), np.asarray(n, float), np.asarray(prior, float)
    blend = (n * np.nan_to_num(raw) + k * prior) / np.maximum(n + k, 1e-12)
    return np.where(n > 0, blend, prior)


# --------------------------------------------------------------------------
# the table behind every estimate
# --------------------------------------------------------------------------
def build_rows(base: dict, mem: pd.DataFrame, rule: str = "rating", decays=DECAYS) -> pd.DataFrame:
    """Every roster row since 2010-11 with the player's rank that night,
    his rating swing, and the raw swing from his earlier games."""
    slope = points_per_elo(base)
    pg = player_games(base, mem, slope)
    pg = pd.concat([pg, raw_swings(pg, decays)], axis=1)
    ratings, _ = SD.star_ratings(base)
    ranked = SD.rank_stars(mem, base["tg"], ratings, rule, SD.minutes_last_season(base))
    pg = pg.merge(ranked[["game_id", "team", "athlete_id", "value", "rank"]], on=["game_id", "team", "athlete_id"])
    pg = pg.sort_values(["athlete_id", "tip", "game_id"]).reset_index(drop=True)
    pg["mpg_recent"] = recent_minutes(base, pg)
    pg["rating_swing"] = rating_swing(pg["value"], pg["mpg_recent"])
    pg.attrs["points_per_elo"] = slope
    return pg


def segments(rows: pd.DataFrame, decays=DECAYS) -> pd.DataFrame:
    """One row per player per team-season: the on/off difference that
    season actually produced (`actual`, worth `weight` games) next to what
    was known at his first game of it."""
    key = ["athlete_id", "team", "season"]
    v = rows[rows["valid"]]
    agg = v.assign(y_on=v["adj"] * v["on"], y_off=v["adj"] * (1 - v["on"])).groupby(key).agg(
        n_on=("on", "sum"), n=("on", "size"), s_on=("y_on", "sum"), s_off=("y_off", "sum")).reset_index()
    agg["n_off"] = agg["n"] - agg["n_on"]
    agg = agg[(agg["n_on"] > 0) & (agg["n_off"] > 0)].copy()
    agg["actual"] = agg["s_on"] / agg["n_on"] - agg["s_off"] / agg["n_off"]
    agg["weight"] = agg["n_on"] * agg["n_off"] / agg["n"]
    first = rows.sort_values("tip").drop_duplicates(key, keep="first")
    keep = key + ["rank", "value", "mpg_recent", "rating_swing"] + [f"{a}_{d}" for d in decays for a in ("raw", "n")]
    return agg[key + ["n_on", "n_off", "actual", "weight"]].merge(first[keep], on=key)


def scale_for(seg: pd.DataFrame, season: int, stars: int = SD.STARS) -> float:
    """Points of real swing per point of rating swing, from the stars'
    team-seasons BEFORE `season` (weighted least squares through zero)."""
    s = seg[(seg["season"] < season) & (seg["season"] >= FIT_FIRST) & (seg["rank"] <= stars)]
    if len(s) < MIN_SCALE_SEGMENTS:
        return 1.0
    return float((s["weight"] * s["actual"] * s["rating_swing"]).sum()
                 / (s["weight"] * s["rating_swing"] ** 2).sum())


def tune(seg: pd.DataFrame, seasons=TUNE_SEASONS, decays=DECAYS, ks=KS, stars: int = SD.STARS) -> dict:
    """Weighted squared error of the season-start estimate against the
    season's actual on/off difference, for every decay and k, over the
    stars' team-seasons in `seasons`. Lower is better."""
    s = seg[seg["season"].isin(seasons) & (seg["rank"] <= stars)].copy()
    scales = {y: scale_for(seg, y, stars) for y in seasons}
    s["prior"] = s["season"].map(scales) * s["rating_swing"]
    w, y = s["weight"].to_numpy(), s["actual"].to_numpy()

    def loss(est) -> float:
        return float((w * (y - est) ** 2).sum() / w.sum())

    grid = [{"decay": d, "k": k, "loss": loss(shrink(s[f"raw_{d}"], s[f"n_{d}"], s["prior"], k))}
            for d, k in itertools.product(decays, ks)]
    best = min(grid, key=lambda g: g["loss"])
    plain = s["rating_swing"].to_numpy()
    return {"grid": grid, "decay": best["decay"], "k": best["k"], "loss": best["loss"],
            "team_seasons": int(len(s)), "games_worth": float(w.sum()),
            "baselines": {"no swing at all": loss(np.zeros(len(s))), "rating swing": loss(plain),
                          "doubled rating swing": loss(2 * plain), "scaled rating swing (the prior)": loss(s["prior"]),
                          "raw swing alone": min(loss(shrink(s[f"raw_{d}"], s[f"n_{d}"], 0.0, 0.0)) for d in decays)},
            "scale_by_season": {str(k): v for k, v in scales.items()}}


def estimate(rows: pd.DataFrame, seg: pd.DataFrame, decay: float, k: float) -> pd.DataFrame:
    """`rows` with `scale`, `prior` and the shrunk `swing` on every row."""
    out = rows.copy()
    scales = {int(y): scale_for(seg, int(y)) for y in sorted(out["season"].unique())}
    out["scale"] = out["season"].map(scales)
    out["prior"] = out["scale"] * out["rating_swing"]
    out["raw"], out["n_swing"] = out[f"raw_{decay}"], out[f"n_{decay}"]
    out["swing"] = shrink(out["raw"], out["n_swing"], out["prior"], k)
    return out


# --------------------------------------------------------------------------
# predicted against actual
# --------------------------------------------------------------------------
def by_star(est: pd.DataFrame, games: set[int], names: pd.DataFrame, stars: int = SD.STARS) -> pd.DataFrame:
    """One row per star over `games`: the swing predicted for him and the
    on/off difference those games then produced.

    `predicted` is the estimate at his FIRST of those games in each
    team-season, so none of the games behind `actual` are in it. (The
    estimate keeps updating through a season; `predicted_when_sat` is its
    mean over the games he sat, the value the game model was fed.)
    Team-seasons are pooled by the games their difference is worth."""
    t = est[est["game_id"].isin(games) & est["valid"] & (est["rank"] <= stars)].sort_values("tip")
    key = ["athlete_id", "team", "season"]
    g = t.assign(y_on=t["adj"] * t["on"], y_off=t["adj"] * (1 - t["on"]), off=1 - t["on"],
                 swing_off=t["swing"] * (1 - t["on"]))
    cols = {"swing": "predicted", "prior": "predicted_prior", "rating_swing": "predicted_rating", "raw": "predicted_raw"}
    seg = g.groupby(key).agg(n_on=("on", "sum"), n_off=("off", "sum"), s_on=("y_on", "sum"), s_off=("y_off", "sum"),
                             rank=("rank", "median"), swing_off=("swing_off", "sum"),
                             **{c: (c, "first") for c in cols}).reset_index()
    seg = seg[(seg["n_on"] > 0) & (seg["n_off"] > 0)].copy()
    seg["actual"] = seg["s_on"] / seg["n_on"] - seg["s_off"] / seg["n_off"]
    seg["weight"] = seg["n_on"] * seg["n_off"] / (seg["n_on"] + seg["n_off"])
    rows = []
    for a, s in seg.groupby("athlete_id"):
        w = s["weight"].to_numpy()
        row = {"athlete_id": int(a), "team": s.sort_values("weight")["team"].iloc[-1],
               "rank": int(round(np.average(s["rank"], weights=s["n_on"] + s["n_off"]))),
               "games_played": int(s["n_on"].sum()), "games_sat": int(s["n_off"].sum()), "weight": float(w.sum()),
               "actual": float((s["actual"] * w).sum() / w.sum()),
               "actual_se": float(np.sqrt(w.sum()) / w.sum()),            # in units of the game-to-game spread
               "predicted_when_sat": float(s["swing_off"].sum() / s["n_off"].sum())}
        for c, name in cols.items():
            row[name] = float((s[c].fillna(0.0) * w).sum() / w.sum())
        rows.append(row)
    out = pd.DataFrame(rows).merge(names, on="athlete_id", how="left")
    # The spread of one game's adjusted margin around its team-season, play or sit, turns the unit into points.
    resid = t["adj"] - t.groupby(key + ["on"])["adj"].transform("mean")
    out["actual_se"] = out["actual_se"] * float(resid.std())
    return out.sort_values("weight", ascending=False).reset_index(drop=True)


def by_group(stars: pd.DataFrame, seed: int = 5, draws: int = 2000) -> pd.DataFrame:
    """Predicted and actual swing by rank group, each star weighted by the
    games his difference is worth; standard errors from resampling stars."""
    rng = np.random.default_rng(seed)
    cols = ["actual", "predicted", "predicted_when_sat", "predicted_prior", "predicted_rating", "predicted_raw"]
    rows = []
    groups = [("Top player", stars["rank"] == 1), ("Second player", stars["rank"] == 2),
              ("Third player", stars["rank"] == 3), ("All three", stars["rank"] <= 3)]
    for label, mask in groups:
        s = stars[mask]
        if s.empty:
            continue
        w = s["weight"].to_numpy()
        row = {"group": label, "stars": int(len(s)), "games_sat": int(s["games_sat"].sum()), "weight": float(w.sum())}
        pick = rng.integers(0, len(s), size=(draws, len(s)))
        for c in cols:
            v = np.nan_to_num(s[c].to_numpy())
            row[c] = float((v * w).sum() / w.sum())
            row[f"{c}_se"] = float(((v * w)[pick].sum(axis=1) / w[pick].sum(axis=1)).std())
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# team features for the game model
# --------------------------------------------------------------------------
def team_features(table: pd.DataFrame, p: dict[str, np.ndarray], swing: pd.DataFrame) -> pd.DataFrame:
    """One row per game with, for home and away:

    * `p_top1`, `p_top2`     chance the top and the second player play (full model),
    * `epl`                  expected points lost: sum of chance he sits x his shrunk swing,
    * `epl_rating`           the same with twice the plain rating swing,
    * `epl_rel`  (mine)      points lost against the team's recent form: sum of
                             swing x (share of the last 20 games he played - chance he plays),
    * `epl_history`, `epl_report` (mine)  `epl` with the history-only and report-only chances.

    `table` is the star table, `p` the walk-forward chances by version,
    `swing` the per-row estimates (game_id, team, athlete_id, swing, rating_swing)."""
    s = table[["game_id", "team", "side", "athlete_id", "rank", "share_recent"]].copy()
    for version, values in p.items():
        s[f"p_{version}"] = values
    s = s.merge(swing[["game_id", "team", "athlete_id", "swing", "rating_swing"]],
                on=["game_id", "team", "athlete_id"], how="left")
    s["swing"] = s["swing"].fillna(0.0)
    s["rating_swing"] = s["rating_swing"].fillna(0.0)
    sit = 1.0 - s["p_full"]
    parts = {"epl": sit * s["swing"], "epl_rating": sit * 2.0 * s["rating_swing"],
             "epl_rel": s["swing"] * (s["share_recent"].fillna(s["p_full"]) - s["p_full"]),
             "epl_history": (1.0 - s["p_history"]) * s["swing"], "epl_report": (1.0 - s["p_report"]) * s["swing"],
             "p_top1": s["p_full"].where(s["rank"] == 1), "p_top2": s["p_full"].where(s["rank"] == 2),
             "p_top1_history": s["p_history"].where(s["rank"] == 1), "p_top2_history": s["p_history"].where(s["rank"] == 2)}
    wide = s[["game_id", "side"]].assign(**parts)
    summed = wide.groupby(["game_id", "side"]).agg(
        {c: (lambda v: v.sum(min_count=1)) for c in parts}).reset_index()
    out = None
    for side in ("home", "away"):
        part = summed[summed["side"] == side].drop(columns="side")
        part.columns = ["game_id"] + [f"{side}_{c}" for c in parts]
        out = part if out is None else out.merge(part, on="game_id", how="outer")
    for c in parts:
        out[f"diff_{c}"] = out[f"home_{c}"] - out[f"away_{c}"]
    return out

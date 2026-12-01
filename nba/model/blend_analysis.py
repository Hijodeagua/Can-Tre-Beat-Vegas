"""Round 4: which games the blends get right and wrong, road trips, and
player value player by player. Reads the predictions saved by
``nba.model.blend``; fits nothing.

    python -m nba.model.blend_analysis --cache <dir>
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import blend as B
from . import data
from . import forest as FO
from . import round3 as R

TRIP_BUCKETS = ["1", "2", "3", "4", "5+"]
TOP_PLAYERS = 30
MIN_SAT = 5                      # games missed before a player's on-off swing is shown at all
TRUST_SAT = 10                   # fewer than this and the swing is flagged as too thin to trust
ALWAYS = ["LeBron James"]


# --------------------------------------------------------------------------
# small scoring helpers
# --------------------------------------------------------------------------
def hit_rate(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p >= 0.5) == (y > 0.5))) if len(y) else np.nan


def calibration_gap(y: np.ndarray, p: np.ndarray) -> float:
    """Confidence in the side it picked, minus how often that side won.
    Positive means overconfident."""
    if not len(y):
        return np.nan
    return float(np.mean(np.maximum(p, 1 - p)) - hit_rate(y, p))


def zone(lon: float) -> int:
    """US time zone band from longitude: 0 Eastern, 1 Central, 2 Mountain, 3 Pacific."""
    return 0 if lon > -87.0 else 1 if lon > -101.0 else 2 if lon > -115.0 else 3


# --------------------------------------------------------------------------
# road trips
# --------------------------------------------------------------------------
def road_trips(spine: pd.DataFrame, arena=data.arena) -> pd.DataFrame:
    """For the AWAY team of every game: which game of its current road
    trip this is, days since the trip's first game, miles flown on the
    trip so far (from home, arena to arena) and time zones crossed.
    A trip ends when the team plays at home."""
    state: dict[tuple[int, str], dict] = {}
    rows = []
    for g in spine.sort_values(["date", "game_id"]).itertuples(index=False):
        here = arena(g.home, g.season)
        home_key, away_key = (g.season, g.home), (g.season, g.away)
        state.pop(home_key, None)                      # the home team's trip, if any, is over
        st = state.get(away_key)
        if st is None:
            base = arena(g.away, g.season)
            st = {"n": 0, "start": g.date, "loc": base, "miles": 0.0, "zones": 0}
        st["n"] += 1
        st["miles"] += data.miles(st["loc"], here)
        st["zones"] += abs(zone(st["loc"][1]) - zone(here[1]))
        st["loc"] = here
        state[away_key] = st
        rows.append({"game_id": g.game_id, "trip_game": st["n"], "trip_days": (g.date - st["start"]).days,
                     "trip_miles": round(st["miles"], 1), "trip_zones": st["zones"]})
    return pd.DataFrame(rows)


def trip_bucket(n: pd.Series) -> pd.Series:
    return n.clip(upper=5).map({1: "1", 2: "2", 3: "3", 4: "4", 5: "5+"})


# --------------------------------------------------------------------------
# the per-game table
# --------------------------------------------------------------------------
def game_table(cache: Path, out: Path) -> tuple[pd.DataFrame, dict]:
    """One row per test game: who played, what happened, game traits, and
    for every blend and reference model its home-win probability and
    whether it picked the winner."""
    base = pickle.load(R.paths(cache)["base"].open("rb"))
    notes = json.loads((out / "round4_notes.json").read_text())
    z = np.load(B.paths(cache)["dir"] / "blend_predictions.npz")
    ids, test_p = z["ids"].tolist(), z["test"]
    blends = pd.read_csv(out / "round4_blends.csv")
    pool_test = pd.read_parquet(R.paths(cache)["frame"], columns=["game_id", "season", "close_prob", "elo_prob"])
    spine = base["spine"]
    g = spine[spine["season"].isin(FO.TEST) & spine["played"]].sort_values("game_id").reset_index(drop=True)
    g = g.merge(pool_test, on=["game_id", "season"]).merge(base["elo"][["game_id", "home_elo", "away_elo"]], on="game_id")
    g = g.merge(base["sched"][["game_id", "home_rest", "away_rest", "home_b2b", "away_b2b"]], on="game_id")
    g = g.merge(road_trips(spine[spine["season"].isin(FO.TEST)]), on="game_id", how="left")
    g = g.sort_values("game_id").reset_index(drop=True)
    g["margin"] = g["home_score"] - g["away_score"]

    cand = pd.read_parquet(R.paths(cache)["cand"], columns=["game_id", "side", "tier", "played", "season"])
    stars = cand[cand["season"].isin(FO.TEST) & (cand["tier"] == "star") & (cand["played"] == 0)]
    out_by = stars.groupby(["game_id", "side"]).size().unstack("side").reindex(columns=["home", "away"]).fillna(0)
    g = g.merge(out_by.rename(columns={"home": "home_stars_out", "away": "away_stars_out"}),
                left_on="game_id", right_index=True, how="left").fillna({"home_stars_out": 0, "away_stars_out": 0})

    gap = g["home_elo"] - g["away_elo"]
    t = pd.DataFrame({"game_id": g["game_id"], "date": g["date"].dt.date.astype(str), "season": g["season"],
                      "home": g["home"], "away": g["away"], "home_win": g["home_win"], "margin": g["margin"]})
    t["trait_elo_gap"] = pd.cut(gap.abs(), [-1, 50, 100, 175, 2000], labels=["under 50", "50 to 100", "100 to 175", "over 175"])
    t["trait_favorite"] = np.where(gap + 55 >= 0, "home favorite", "away favorite")
    t["trait_back_to_back"] = np.select([(g["home_b2b"] == 1) & (g["away_b2b"] == 1), g["home_b2b"] == 1, g["away_b2b"] == 1],
                                        ["both", "home only", "away only"], "neither")
    t["trait_rest"] = pd.cut(g["home_rest"] - g["away_rest"], [-10, -1.5, -0.5, 0.5, 1.5, 10],
                             labels=["away +2 days", "away +1", "even", "home +1", "home +2 days"])
    t["trait_star_out"] = np.select([(g["home_stars_out"] > 0) & (g["away_stars_out"] > 0), g["home_stars_out"] > 0,
                                     g["away_stars_out"] > 0], ["both sides", "home star out", "away star out"], "no star out")
    t["trait_month"] = pd.Categorical(g["date"].dt.strftime("%b"), ["Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr"])
    t["trait_final_margin"] = pd.cut(g["margin"].abs(), [0, 5, 10, 20, 100], labels=["1 to 5", "6 to 10", "11 to 20", "over 20"])
    best_elo = np.maximum(g["home_elo"], g["away_elo"])
    t["trait_team_strength"] = pd.cut(best_elo, [0, 1525, 1575, 1650, 3000],
                                      labels=["best team under 1525", "1525 to 1575", "1575 to 1650", "over 1650"])
    t["trait_road_trip_game"] = trip_bucket(g["trip_game"])
    t[["trip_game", "trip_days", "trip_miles", "trip_zones"]] = g[["trip_game", "trip_days", "trip_miles", "trip_zones"]]
    t["home_elo"], t["away_elo"] = g["home_elo"].round(1), g["away_elo"].round(1)

    keep = blends[~blends["kind"].isin(["specialist pair"])]
    names = {}
    y = t["home_win"].to_numpy(float)
    cols = {}
    for _, r in keep.iterrows():
        key = r["id"].replace("/", "_").replace("+", "_")
        p = test_p[ids.index(r["id"])]
        assert len(p) == len(t)
        cols[f"p_{key}"], cols[f"hit_{key}"] = np.round(p, 4), ((p >= 0.5) == (y > 0.5)).astype(int)
        names[r["id"]] = key
    cols["p_closing_line"] = g["close_prob"].round(4).to_numpy()
    cols["hit_closing_line"] = np.where(g["close_prob"].notna(), ((g["close_prob"] >= 0.5) == (y > 0.5)).astype(float), np.nan)
    t = pd.concat([t, pd.DataFrame(cols)], axis=1)
    return t, {"names": names, "best_blend": notes["best_blend"], "best_single": notes["best_single"]}


def four(table: pd.DataFrame, info: dict) -> dict[str, str]:
    """The four forecasters every hit-and-miss chart compares: label -> probability column."""
    n = info["names"]
    return {"Best blend": f"p_{n[info['best_blend']]}", "Best single model": f"p_{n[info['best_single']]}",
            "Elo only": f"p_{n['single/ref/r2_elo']}", "Closing line": "p_closing_line"}


def by_trait(table: pd.DataFrame, cols: dict[str, str], trait: str) -> list[dict]:
    """Hit rate and calibration gap of each forecaster in each bucket, on
    the games that have a closing line so all four see the same games."""
    d = table[table["p_closing_line"].notna()]
    rows = []
    if trait == "trait_confidence":
        for label, col in cols.items():
            conf = np.maximum(d[col], 1 - d[col])
            bucket = pd.cut(conf, [0.5, 0.6, 0.7, 0.8, 1.0], labels=["50 to 60%", "60 to 70%", "70 to 80%", "over 80%"],
                            include_lowest=True)
            for b, g in d.groupby(bucket, observed=True):
                y, p = g["home_win"].to_numpy(float), g[col].to_numpy(float)
                rows.append({"trait": trait, "bucket": str(b), "model": label, "games": len(g),
                             "hit_rate": hit_rate(y, p), "calibration_gap": calibration_gap(y, p),
                             "log_loss": B.log_loss(y, p)})
        return rows
    for b, g in d.groupby(trait, observed=True):
        y = g["home_win"].to_numpy(float)
        for label, col in cols.items():
            p = g[col].to_numpy(float)
            rows.append({"trait": trait, "bucket": str(b), "model": label, "games": len(g),
                         "hit_rate": hit_rate(y, p), "calibration_gap": calibration_gap(y, p),
                         "log_loss": B.log_loss(y, p)})
    return rows


def describe(games: pd.DataFrame, cols: dict[str, str]) -> dict:
    """What a set of games looks like, for comparing subsets with the whole."""
    blend = games[cols["Best blend"]]
    return {"games": int(len(games)),
            "mean_elo_gap": float((games["home_elo"] - games["away_elo"]).abs().mean()) if len(games) else None,
            "blend_confidence": float(np.maximum(blend, 1 - blend).mean()) if len(games) else None,
            "share_within_5": float((games["margin"].abs() <= 5).mean()) if len(games) else None,
            "share_away_favorite": float((games["trait_favorite"] == "away favorite").mean()) if len(games) else None,
            "share_back_to_back": float((games["trait_back_to_back"] != "neither").mean()) if len(games) else None,
            "share_star_out": float((games["trait_star_out"] != "no star out").mean()) if len(games) else None,
            "home_win_rate": float(games["home_win"].mean()) if len(games) else None}


def overlap(table: pd.DataFrame, cols: dict[str, str]) -> dict:
    d = table[table["p_closing_line"].notna()].copy()
    hit = {k: ((d[c] >= 0.5) == (d["home_win"] > 0.5)) for k, c in cols.items()}
    everyone = np.logical_and.reduce(list(hit.values()))
    nobody = np.logical_and.reduce([~h for h in hit.values()])
    disagree = (d[cols["Best blend"]] >= 0.5) != (d[cols["Best single model"]] >= 0.5)
    line_only = hit["Closing line"] & ~hit["Best blend"]
    blend_only = hit["Best blend"] & ~hit["Closing line"]
    return {"games": int(len(d)),
            "all_right": describe(d[everyone], cols), "all_wrong": describe(d[nobody], cols),
            "everything": describe(d, cols),
            "blend_vs_single_disagree": describe(d[disagree], cols)
            | {"blend_right": int((disagree & hit["Best blend"]).sum()),
               "single_right": int((disagree & hit["Best single model"]).sum())},
            "line_right_blend_wrong": describe(d[line_only], cols),
            "blend_right_line_wrong": describe(d[blend_only], cols),
            "hit_rates": {k: float(h.mean()) for k, h in hit.items()}}


# --------------------------------------------------------------------------
# road trips
# --------------------------------------------------------------------------
def trip_study(table: pd.DataFrame, cols: dict[str, str]) -> dict:
    d = table[table["p_closing_line"].notna()]
    use = {k: v for k, v in cols.items() if k != "Elo only"}
    rows = []
    for b in TRIP_BUCKETS:
        g = d[d["trait_road_trip_game"] == b]
        y = g["home_win"].to_numpy(float)
        row = {"trip_game": b, "games": len(g), "road_win_rate": float(1 - y.mean()) if len(g) else None,
               "mean_days": float(g["trip_days"].mean()), "mean_miles": float(g["trip_miles"].mean()),
               "mean_zones": float(g["trip_zones"].mean())}
        for label, col in use.items():
            p = g[col].to_numpy(float)
            row[f"hit_{label}"], row[f"gap_{label}"], row[f"ll_{label}"] = hit_rate(y, p), calibration_gap(y, p), B.log_loss(y, p)
            # does the forecast lean the right way on the road team? mean predicted road win minus actual
            row[f"road_bias_{label}"] = float(np.mean(1 - p) - (1 - y.mean()))
        rows.append(row)
    long = d[d["trip_game"] >= 4]
    short = d[d["trip_game"] <= 2]
    y_l, y_s = long["home_win"].to_numpy(float), short["home_win"].to_numpy(float)
    summary = {"long_games": int(len(long)), "short_games": int(len(short))}
    for label, col in use.items():
        hl, hs = hit_rate(y_l, long[col].to_numpy(float)), hit_rate(y_s, short[col].to_numpy(float))
        se = float(np.sqrt(hl * (1 - hl) / len(long) + hs * (1 - hs) / len(short)))
        summary[label] = {"hit_long": hl, "hit_short": hs, "difference": hl - hs, "se": se,
                          "ll_long": B.log_loss(y_l, long[col].to_numpy(float)),
                          "ll_short": B.log_loss(y_s, short[col].to_numpy(float))}
    diff, se = B.bootstrap(y_l, long[use["Best blend"]].to_numpy(float), long[use["Closing line"]].to_numpy(float))
    diff_s, se_s = B.bootstrap(y_s, short[use["Best blend"]].to_numpy(float), short[use["Closing line"]].to_numpy(float))
    summary["blend_minus_line_long"] = {"diff": diff, "se": se}
    summary["blend_minus_line_short"] = {"diff": diff_s, "se": se_s}
    return {"rows": rows, "summary": summary}


# --------------------------------------------------------------------------
# player value, player by player
# --------------------------------------------------------------------------
def player_study(cache: Path, out: Path, table: pd.DataFrame) -> dict:
    """For each player: the model's expected swing in his team's margin
    between games he plays and games he sits, against the actual swing."""
    notes = json.loads((out / "round4_notes.json").read_text())
    pool = B.Pool(cache, out)
    margin_model = notes["best_single"].replace("single/", "")
    if np.isnan(pool.test_m[margin_model]).all():
        margin_model = "ref/r2_best"
    pred = pd.DataFrame({"game_id": pool.test["game_id"], "pred_home_margin": pool.test_m[margin_model],
                         "p_home": pool.test_p[margin_model]})
    cand = pd.read_parquet(R.paths(cache)["cand"], columns=["game_id", "season", "team", "side", "athlete_id",
                                                           "played", "value", "tier", "mpg10"])
    cand = cand[cand["season"].isin(FO.TEST) & cand["played"].notna()]
    names = (pd.read_parquet(R.paths(cache)["box"], columns=["athlete_id", "athlete_display_name"])
             .dropna().drop_duplicates("athlete_id"))
    names["athlete_id"] = names["athlete_id"].astype(int)
    c = cand.merge(pred, on="game_id").merge(table[["game_id", "margin", "home_win"]], on="game_id")
    sign = np.where(c["side"] == "home", 1.0, -1.0)
    c["team_margin"], c["team_pred"] = sign * c["margin"], sign * c["pred_home_margin"]
    team_p = np.where(c["side"] == "home", c["p_home"], 1 - c["p_home"])
    team_won = np.where(c["side"] == "home", c["home_win"], 1 - c["home_win"])
    c["hit"] = ((team_p >= 0.5) == (team_won > 0.5)).astype(float)
    c["abs_err"] = (c["team_margin"] - c["team_pred"]).abs()

    rows = []
    for a, g in c.groupby("athlete_id"):
        play, sit = g[g["played"] == 1], g[g["played"] == 0]
        if len(play) < MIN_SAT:
            continue
        row = {"athlete_id": int(a), "value": float(g["value"].iloc[0]) if g["value"].notna().any() else None,
               "tier": g["tier"].iloc[0], "games_played": len(play), "games_sat": len(sit),
               "minutes": float(g["mpg10"].mean()),
               "hit_plays": float(play["hit"].mean()), "mae_plays": float(play["abs_err"].mean()),
               "hit_sits": float(sit["hit"].mean()) if len(sit) else None,
               "mae_sits": float(sit["abs_err"].mean()) if len(sit) else None}
        if len(sit) >= MIN_SAT:
            row["actual_swing"] = float(play["team_margin"].mean() - sit["team_margin"].mean())
            row["predicted_swing"] = float(play["team_pred"].mean() - sit["team_pred"].mean())
            row["swing_se"] = float(np.sqrt(play["team_margin"].var() / len(play) + sit["team_margin"].var() / len(sit)))
            row["gap"] = row["predicted_swing"] - row["actual_swing"]
        rows.append(row)
    players = pd.DataFrame(rows).merge(names, on="athlete_id", how="left").rename(columns={"athlete_display_name": "player"})
    ranked = players.dropna(subset=["value"]).sort_values("value", ascending=False)
    top = ranked.head(TOP_PLAYERS)
    extra = players[players["player"].isin(ALWAYS) & ~players["athlete_id"].isin(top["athlete_id"])]
    top = pd.concat([top, extra])
    top = top.assign(rank=[int((ranked["value"] > v).sum()) + 1 for v in top["value"]],
                     too_thin=top["games_sat"] < TRUST_SAT)
    usable = players.dropna(subset=["actual_swing"])
    groups = []
    for tier, label in (("star", "Stars (top 24 by rating)"), ("rotation", "Other starters and rotation (next 126)"),
                        ("role", "Bench")):
        g = usable[usable["tier"] == tier]
        if g.empty:
            continue
        w = g["games_sat"]
        slope = float(np.polyfit(g["predicted_swing"], g["actual_swing"], 1)[0]) if len(g) >= 5 else None
        groups.append({"group": label, "players": int(len(g)), "games_sat": int(w.sum()),
                       "predicted_swing": float(np.average(g["predicted_swing"], weights=w)),
                       "actual_swing": float(np.average(g["actual_swing"], weights=w)),
                       "actual_se": float(np.sqrt(np.sum((w * g["swing_se"]) ** 2)) / w.sum()),
                       "correlation": float(g["predicted_swing"].corr(g["actual_swing"])) if len(g) >= 5 else None,
                       "slope": slope})
    shown = top.dropna(subset=["actual_swing"])
    trusted = shown[~shown["too_thin"]]
    return {"margin_model": margin_model, "margin_model_label": pool.specs[margin_model].get("label", margin_model),
            "top": json.loads(top.to_json(orient="records")), "groups": groups,
            "min_sat": MIN_SAT, "trust_sat": TRUST_SAT,
            "top_with_swing": int(len(shown)), "top_trusted": int(len(trusted)),
            "top_correlation": float(shown["predicted_swing"].corr(shown["actual_swing"])) if len(shown) >= 5 else None,
            "top_trusted_correlation": float(trusted["predicted_swing"].corr(trusted["actual_swing"])) if len(trusted) >= 5 else None,
            "overrated": json.loads(shown.sort_values("gap", ascending=False).head(6).to_json(orient="records")),
            "underrated": json.loads(shown.sort_values("gap").head(6).to_json(orient="records")),
            "players_with_swing": int(len(usable))}


def run(cache: Path, out: Path) -> dict:
    table, info = game_table(cache, out)
    table.to_csv(out / "round4_games.csv", index=False)
    cols = four(table, info)
    traits = ["trait_confidence", "trait_elo_gap", "trait_favorite", "trait_back_to_back", "trait_rest",
              "trait_star_out", "trait_month", "trait_final_margin", "trait_team_strength"]
    result = {"info": info, "forecasters": cols, "games": int(len(table)),
              "games_with_line": int(table["p_closing_line"].notna().sum()),
              "traits": {t: by_trait(table, cols, t) for t in traits},
              "overlap": overlap(table, cols), "trips": trip_study(table, cols),
              "players": player_study(cache, out, table)}
    (out / "round4_analysis.json").write_text(json.dumps(result, indent=1, default=str))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=data.CACHE)
    parser.add_argument("--out", type=Path, default=data.ARTIFACTS)
    args = parser.parse_args()
    r = run(args.cache, args.out)
    print(json.dumps(r["overlap"]["hit_rates"], indent=1), json.dumps(r["trips"]["summary"], indent=1)[:600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

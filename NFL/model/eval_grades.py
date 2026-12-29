"""
Do starter and unit grades (`NFL/data/player_grades.py`) improve the NFL
forecast, and which kind: averages, weak links, stars, or injury downgrades?

Scored on point margin, which carries more information per game than win or
loss, against two baselines: our own forest (refit each season on all earlier
ones, as live does) and the closing spread. The spread is only a yardstick
here and is never a model input. Fit on 2018-2023; 2024-2026 is the check.

For each unit, home minus away:

    mean   average grade of the expected starters
    worst  lowest grade among them (the weak link)
    bad    how many grade under BAD
    star   how many grade STAR or better
    drop   grade points the unit's average has lost to injury: the healthy
           lineup's average minus the expected one's. A star replaced by an
           average player costs little; by a practice-squad player, a lot.

Writes data/nfl/player_grades_eval.json:

    python -m NFL.model.eval_grades
"""

from __future__ import annotations

import json
import sys
from math import erf, sqrt

import numpy as np
import pandas as pd

from common import evaluate, signal_eval
from NFL.data import player_grades as pg
from NFL.data.pbp import load_team_games
from NFL.data.player_grades import UNITS
from NFL.elo.engine import REPO_ROOT, load_games, replay
from NFL.model.v2 import squad
from NFL.model import advanced as adv

OUT_JSON = REPO_ROOT / "data" / "nfl" / "player_grades_eval.json"
BAD, STAR = 55.0, 75.0
NEED = {"T": 2, "G": 2, "C": 1}
KINDS = ["mean", "worst", "bad", "star", "drop"]
FIT, CHECK = (2018, 2023), (2024, 2026)


def baseline(games: pd.DataFrame, first: int = 2018) -> pd.DataFrame:
    """Forest probability for every game since `first`, each season predicted
    by a forest that never saw it."""
    _, h = replay(games)
    t = adv.build_game_table(h)
    t = t[(t["season"] >= 2002)].copy()
    t["y"] = (t["home_win"] == 1.0).astype(int)
    tests = {"all": t[t["season"] >= first]}
    p = signal_eval._walk_forward("forest", t[t["home_win"] != 0.5], tests, adv.PRODUCTION_FEATURES, 2002)["all"]
    out = tests["all"][["game_id", "season", "week", "home_team", "away_team", "margin", "playoff"]].assign(p_forest=p)
    return out.merge(games[["game_id", "spread_line", "home_moneyline", "away_moneyline"]], on="game_id")


def use_announced_qb(d: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """The starting quarterback is announced before kickoff, so take the
    schedule's name over the projection where it has one."""
    q = pd.concat([games[["game_id", f"{s}_team", f"{s}_qb_id"]].set_axis(["game_id", "team", "qb"], axis=1)
                   for s in ("home", "away")]).dropna()
    d = d.merge(q, on=["game_id", "team"], how="left")
    qb = d["unit"].eq("QB")
    # A listing that is out of date (he has since been ruled out) is ignored.
    listed = (d["pid"].eq(d["qb"]) & qb & ~d["out"]).groupby([d["game_id"], d["team"]]).transform("any")
    d.loc[qb & listed, "starter"] = d["pid"].eq(d["qb"])
    return d.drop(columns="qb")


def unit_table(d: pd.DataFrame) -> pd.DataFrame:
    """One row per team-game: every unit measure."""
    key = ["game_id", "team"]
    s, f = d[d["starter"]], d[d["first_choice"]]
    out = {}
    for u in list(UNITS) + ["ALL"]:
        a = (s if u == "ALL" else s[s["unit"] == u]).groupby(key)["grade"]
        b = (f if u == "ALL" else f[f["unit"] == u]).groupby(key)["grade"]
        out[f"{u}_mean"], out[f"{u}_worst"] = a.mean(), a.min()
        out[f"{u}_bad"] = a.agg(lambda x: (x < BAD).sum())
        out[f"{u}_star"] = a.agg(lambda x: (x >= STAR).sum())
        out[f"{u}_drop"] = b.mean() - a.mean()
    ol = s[s["unit"] == "OL"].groupby(key + ["spot"]).size().unstack(fill_value=0).reindex(columns=list(NEED), fill_value=0)
    out["OL_misfit"] = sum((n - ol[p]).clip(lower=0) for p, n in NEED.items())
    return pd.DataFrame(out)


def game_table(base: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    h = units.reindex(pd.MultiIndex.from_frame(base[["game_id", "home_team"]])).reset_index(drop=True)
    a = units.reindex(pd.MultiIndex.from_frame(base[["game_id", "away_team"]])).reset_index(drop=True)
    # A side with an unknown measure says nothing about the gap.
    return pd.concat([base.reset_index(drop=True), (h - a).fillna(0.0)], axis=1)


def ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients and heteroskedasticity-robust t values; X has no constant."""
    X = np.column_stack([np.ones(len(X)), X])
    inv = np.linalg.pinv(X.T @ X)
    b = inv @ X.T @ y
    e = y - X @ b
    cov = inv @ (X.T * e ** 2) @ X @ inv * len(y) / (len(y) - X.shape[1])
    return b[1:], b[1:] / np.sqrt(np.diag(cov)[1:])


def one_at_a_time(t: pd.DataFrame, signals: list[str]) -> pd.DataFrame:
    """Points of margin per standard deviation of each signal, beyond each
    baseline, in the fit and check seasons."""
    fit, check = t["season"].between(*FIT), t["season"].between(*CHECK)
    lf = np.log(t["p_forest"] / (1 - t["p_forest"]))
    rows = []
    for s in signals:
        x = t[s] / t.loc[fit, s].std()
        row = {"signal": s}
        for name, base in (("forest", lf), ("market", t["spread_line"])):
            for w, m in (("fit", fit), ("check", check)):
                b, tv = ols(t.loc[m, "margin"].to_numpy(), np.column_stack([base[m], x[m]]))
                row[f"{name}_{w}_pts"], row[f"{name}_{w}_t"] = round(b[1], 2), round(tv[1], 2)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# the model: forest forecast plus two grades
# --------------------------------------------------------------------------
# CHOSEN had the best log loss on 2018-2023, leaving one season out.
MIXES = {"all mean": ["ALL_mean"], "all bad": ["ALL_bad"], "all star": ["ALL_star"],
         "all mean+bad": ["ALL_mean", "ALL_bad"], "QB": ["QB_mean"],
         "QB + rest mean": ["QB_mean", "REST_mean"], "QB + rest bad": ["QB_mean", "REST_bad"],
         "QB + rest star": ["QB_mean", "REST_star"], "QB + rest mean+bad": ["QB_mean", "REST_mean", "REST_bad"],
         "QB + OL": ["QB_mean", "OL_mean"], "QB + rest mean + drop": ["QB_mean", "REST_mean", "ALL_drop"],
         "eight unit means": [f"{u}_mean" for u in UNITS]}
CHOSEN = MIXES["QB + rest mean"]
RIDGE = 5.0


def add_rest(units: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """REST: the 21 projected starters who are not the quarterback."""
    s = d[d["starter"] & d["unit"].ne("QB")].groupby(["game_id", "team"])["grade"]
    return units.assign(REST_mean=s.mean(), REST_bad=s.agg(lambda x: (x < BAD).sum()),
                        REST_star=s.agg(lambda x: (x >= STAR).sum()))


def fit_margin(train: pd.DataFrame, features: list[str]) -> dict:
    """Ridge on point margin. The first feature (the baseline) is unpenalised."""
    mu, sd = train[features].mean(), train[features].std()
    X = np.column_stack([np.ones(len(train)), (train[features] - mu) / sd])
    b = np.linalg.solve(X.T @ X + np.diag([0.0, 0.0] + [RIDGE] * (len(features) - 1)), X.T @ train["margin"])
    return {"features": features, "mu": mu, "sd": sd, "b": b, "spread": float((train["margin"] - X @ b).std())}


def predict_margin(m: dict, t: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(expected home margin, home win probability)."""
    X = np.column_stack([np.ones(len(t)), (t[m["features"]] - m["mu"]) / m["sd"]])
    margin = X @ m["b"]
    return margin, np.array([0.5 * (1 + erf(v / m["spread"] / sqrt(2))) for v in margin])


def held_out(t: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """2018-2023: each season from a fit on the other five. Later: the
    2018-2023 fit."""
    margin, p = np.zeros(len(t)), np.zeros(len(t))
    for y in t["season"].unique():
        w = t["season"].eq(y).to_numpy()
        margin[w], p[w] = predict_margin(fit_margin(t[t["season"].between(*FIT) & ~w], features), t[w])
    return margin, p


def _record(t: pd.DataFrame, margin: np.ndarray, gap: float) -> str:
    """Against the closing spread, on games where we differ by `gap` or more."""
    edge = margin - t["spread_line"]
    won = ((t["margin"] - t["spread_line"]) * np.sign(edge))[edge.abs() >= gap]
    return f"{int((won > 0).sum())}-{int((won < 0).sum())}"


def replacements(d: pd.DataFrame, base: pd.DataFrame) -> list[dict]:
    """Points per injured starter, by how good he was and how good the man
    replacing him is. The best man lost is paired with the worst man added."""
    key = ["game_id", "team", "unit"]
    lost, new = d[d["first_choice"] & ~d["starter"]], d[d["starter"] & ~d["first_choice"]]
    lost = lost.sort_values("grade", ascending=False).assign(i=lambda v: v.groupby(key).cumcount())
    new = new.sort_values("grade").assign(i=lambda v: v.groupby(key).cumcount())
    m = lost[key + ["i", "grade"]].merge(new[key + ["i", "grade"]], on=key + ["i"], suffixes=("_lost", "_new"))
    good, bad = m["grade_lost"] >= 70, m["grade_new"] < BAD
    cases = {"good starter out, replacement 55+": good & ~bad, "good starter out, replacement under 55": good & bad,
             "ordinary starter out, replacement 55+": ~good & ~bad, "ordinary starter out, replacement under 55": ~good & bad}
    rows = []
    for name, units in (("offensive line", ["OL"]), ("everyone but QB", [u for u in UNITS if u != "QB"])):
        inside = m["unit"].isin(units)
        n = pd.DataFrame({c: m[k & inside].groupby(["game_id", "team"]).size() for c, k in cases.items()}).fillna(0)
        side = [n.reindex(pd.MultiIndex.from_frame(base[["game_id", s]])).fillna(0).to_numpy() for s in ("home_team", "away_team")]
        b, tv = ols(base["margin"].to_numpy(), np.column_stack([base["lf"], side[0] - side[1]]))
        rows += [{"group": name, "case": c, "times": int((k & inside).sum()), "points": round(b[j + 1], 2), "t": round(tv[j + 1], 1)}
                 for j, (c, k) in enumerate(cases.items())]
    return rows


def evaluate_all(d: pd.DataFrame, base: pd.DataFrame) -> dict:
    base = base.assign(lf=np.log(base["p_forest"] / (1 - base["p_forest"])))
    t = game_table(base, add_rest(unit_table(d), d))
    ml = lambda m: np.where(m < 0, -m / (100 - m), 100 / (100 + m))      # noqa: E731
    t["p_market"] = ml(t["home_moneyline"]) / (ml(t["home_moneyline"]) + ml(t["away_moneyline"]))
    margins, probs = {}, {"forest": t["p_forest"].to_numpy(), "market": t["p_market"].to_numpy()}
    for name, f in MIXES.items():
        margins[name], probs[name] = held_out(t, ["lf"] + f)
    margins["market + QB + rest mean"], probs["market + QB + rest mean"] = held_out(t, ["spread_line"] + CHOSEN)
    windows = {"2018-23": t["season"].between(*FIT), "2024-26": t["season"].between(*CHECK), "playoffs": t["playoff"].astype(bool)}
    decided = t["margin"].ne(0) & t["p_market"].notna()
    scores = {}
    for w, inside in windows.items():
        k = (inside & decided).to_numpy()
        y = (t["margin"][k] > 0).astype(int).to_numpy()
        s = {n: evaluate.score_binary(y, p[k]) for n, p in probs.items()}
        scores[w] = {"games": int(k.sum()), **{n: {"log_loss": round(v.log_loss, 4),
                     **{f"se_vs_{b}": round(float(evaluate.paired_se(s[b], v)), 2) for b in ("forest", "market") if b != n}}
                 for n, v in s.items()}}
    z = t[[f"{u}_mean" for u in UNITS]] / t[[f"{u}_mean" for u in UNITS]].std()
    unit_points = {}
    for name, b0 in (("alone", []), ("beyond_forest", [t["lf"]]), ("beyond_market", [t["spread_line"]])):
        b, tv = ols(t["margin"].to_numpy(), np.column_stack(b0 + [z]))
        unit_points[name] = {u: [round(b[i + len(b0)], 2), round(tv[i + len(b0)], 1)] for i, u in enumerate(UNITS)}
    weak = {}
    for w, inside in (("2018-23", windows["2018-23"]), ("2024-26", windows["2024-26"]), ("all", t["season"] > 0)):
        b, tv = ols(t.loc[inside, "margin"].to_numpy(), t.loc[inside, ["lf", "QB_mean", "REST_bad", "REST_star"]].to_numpy())
        weak[w] = {"bad": [round(b[2], 2), round(tv[2], 1)], "star": [round(b[3], 2), round(tv[3], 1)]}
    chosen = margins["QB + rest mean"]
    return {"scores": scores, "unit_points_per_sd": unit_points, "points_per_non_qb_starter": weak,
            "replacements": replacements(d, base),
            "against_the_spread": {w: {str(g): _record(t[k], chosen[k.to_numpy()], g) for g in (1, 2, 3, 4)} for w, k in windows.items()},
            "one_at_a_time": one_at_a_time(t, [f"{u}_{k}" for u in list(UNITS) + ["ALL"] for k in KINDS] + ["OL_misfit"]).to_dict("records")}


def load_grades(games: pd.DataFrame, raw=None) -> pd.DataFrame:
    last = int(games["season"].max())
    feeds = pg.load_raw(raw or pg.fetch(FIT[0], last), FIT[0], last)
    return use_announced_qb(pg.build(feeds, games, load_team_games(), squad.load_awards(), FIT[0]), games)


def main() -> int:
    games = load_games()
    OUT_JSON.write_text(json.dumps(evaluate_all(load_grades(games), baseline(games)), indent=1) + "\n")
    print(f"wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

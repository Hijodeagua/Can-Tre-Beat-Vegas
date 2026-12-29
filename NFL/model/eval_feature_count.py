"""
Which unit grades help the live forest, and how many inputs it should have.

    python -m NFL.model.eval_feature_count            # about an hour on 4 cores
    python -m NFL.model.eval_feature_count --part units   # or count

Writes data/nfl/feature_count_eval.json.

`units`: unit grades as averages, best and worst player, and offense against
the defense it faces, each as a home-minus-away gap and as raw values.

`count`: starting from every candidate, two ways to shrink the set.

- VIF: take inputs from most to least useful and skip any whose variance
  inflation factor against those already taken is over a cap. A VIF of 5 means
  the others already explain 80% of it.
- Elimination: drop the inputs whose shuffling hurts least, re-rank, repeat.
  Re-ranking matters because twins hide each other until one is gone.

Usefulness is measured on some seasons and the result is read on others:
2019-23 against 2024-26, and odd seasons against even ones both ways, which
gives every game a score that did not help choose the inputs.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import evaluate
from common import model_explorer as mx
from NFL.data.unit_grades import apply_overrides
from NFL.elo.engine import REPO_ROOT, load_games, replay
from NFL.model import advanced as adv
from NFL.model import eval_grades as eg

OUT = REPO_ROOT / "data" / "nfl" / "feature_count_eval.json"
FIRST, START, TREES = 2019, 2002, 500
SEASONS = list(range(2019, 2027))
UNITS = ["QB", "OL", "RB", "WR", "TE", "FRONT", "LB", "DB"]
PAIRS = {"QB": "DEF", "WR": "DB", "OL": "FRONT", "OL2": "F7", "RBTE": "FRONT"}     # offense: the defense it faces
MIXED = {"DEF": ["FRONT", "LB", "DB"], "F7": ["FRONT", "LB"], "RBTE": ["RB", "TE"], "OL2": ["OL"]}
SIZES = [80, 64, 51, 40, 32, 25, 20, 16, 12, 9, 7, 5, 4, 3, 2, 1]
CAPS = [2.0, 3.0, 5.0, 10.0, 20.0]
SPLITS = {"2019-23": range(2019, 2024), "odd": [2019, 2021, 2023, 2025], "even": [2020, 2022, 2024, 2026],
          "final": SEASONS}      # the list to use; its own score is flattering


def measures(d: pd.DataFrame) -> pd.DataFrame:
    """One row per team-game: unit averages, and best and worst lineman, receiver."""
    s, key = d[d["starter"]], ["game_id", "team"]
    out = {}
    for u in UNITS + list(MIXED):
        g = s[s["unit"].isin(MIXED.get(u, [u]))].groupby(key)["grade"]
        out[u] = g.mean()
        if u in ("OL", "WR"):
            out[f"{u}_best"], out[f"{u}_worst"] = g.max(), g.min()
    return pd.DataFrame(out)


def add_units(t: pd.DataFrame, m: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    h, a = (m.reindex(pd.MultiIndex.from_frame(t[["game_id", s]])).set_axis(t.index) for s in ("home_team", "away_team"))
    ends = ["OL_best", "OL_worst", "WR_best", "WR_worst"]
    new, sets = {}, {k: [] for k in ("avg gap", "avg raw", "ends gap", "ends raw", "matchup gap", "matchup raw")}
    for u in UNITS + ends:
        kind = "ends" if u in ends else "avg"
        new[f"gap_{u}"], new[f"home_{u}"], new[f"away_{u}"] = h[u] - a[u], h[u], a[u]
        sets[f"{kind} gap"].append(f"gap_{u}")
        sets[f"{kind} raw"] += [f"home_{u}", f"away_{u}"]
    for o, f in PAIRS.items():
        home, away, n = h[o] - a[f], a[o] - h[f], f"{o}_v_{f}"
        new[f"net_{n}"], new[f"home_{n}"], new[f"away_{n}"] = home - away, home, away
        sets["matchup gap"].append(f"net_{n}")
        sets["matchup raw"] += [f"home_{n}", f"away_{n}"]
    return pd.concat([t, pd.DataFrame(new, index=t.index)], axis=1), sets


def predict(t: pd.DataFrame, features: list[str], rank: bool = False, start: int = START, trees: int = TREES):
    """Out-of-sample probability of every game since FIRST and, with `rank`,
    the loss each feature's shuffling adds to it."""
    parts = Parallel(n_jobs=4)(delayed(mx._walk)(t[t["season"] <= s], features, s, start, trees,
                                                 groups={f: [f] for f in features} if rank else None) for s in SEASONS)
    return np.concatenate([p["p"] for p in parts]), {f: np.concatenate([p["hurt"][f] for p in parts]) for f in features if rank}


def vif(x: pd.DataFrame, kept: list[str], f: str) -> float:
    if not kept:
        return 1.0
    A = np.column_stack([np.ones(len(x)), x[kept]])
    r = x[f] - A @ np.linalg.lstsq(A, x[f], rcond=None)[0]
    return float(x[f].var(ddof=0) / max(r.var(ddof=0), 1e-12))


def capped(x: pd.DataFrame, ranked: list[str], cap: float) -> list[str]:
    """Greedy: the most useful first, skipping what the kept ones explain."""
    kept: list[str] = []
    for f in ranked:
        if max([vif(x, kept, f)] + [vif(x, [k for k in kept if k != g] + [f], g) for g in kept]) <= cap:
            kept.append(f)
    return kept


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=["units", "count"], action="append")
    parts = ap.parse_args(argv).part or ["units", "count"]
    games = load_games()
    d = apply_overrides(eg.load_grades(games))
    _, history = replay(games)
    t = adv.build_game_table(history)
    t = t[(t["season"] >= START) & (t["home_win"] != 0.5)].assign(y=lambda x: (x["home_win"] == 1.0).astype(int))
    from NFL.data import unit_grades
    t, sets = add_units(adv.add_grades(t, unit_grades.table(d)), measures(d))
    t = t.sort_values("season", kind="stable").reset_index(drop=True)
    test = t[t["season"] >= FIRST]
    y, season = test["y"].to_numpy(), test["season"].to_numpy()
    live, two = list(adv.PRODUCTION_FEATURES), list(adv.GRADE_FEATURES)
    masks = mx.windows(t, FIRST, 2024)
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    ref, _ = predict(t, live)
    now, _ = predict(t, live + two)

    def scored(p: np.ndarray, features: list[str]) -> dict:
        return {"n": len(features), "vs_live": mx.score(y, p, ref, masks), "vs_51": {w: s["se"] for w, s in mx.score(y, p, now, masks).items()}}

    if "units" in parts:
        res = {"live 49": scored(ref, live), "with 2 grades": scored(now, live + two)}
        tries = {**{k: v for k, v in sets.items()}, "avg+ends gap": sets["avg gap"] + sets["ends gap"],
                 "avg+ends raw": sets["avg raw"] + sets["ends raw"], "all gaps": sets["avg gap"] + sets["ends gap"] + sets["matchup gap"],
                 "all raw": sets["avg raw"] + sets["ends raw"] + sets["matchup raw"], "everything": sum(sets.values(), [])}
        for k, extra in tries.items():
            for tag, base in (("", live), (" + 2 grades", live + two)):
                # `gap_QB` is `qb_grade_net` again. Twice in the pool, it is drawn twice as often.
                extra = [f for f in extra if not (tag and f == "gap_QB")]
                res[k + tag] = scored(predict(t, base + extra)[0], base + extra)
                print(k + tag, {w: (s["loss"], s["se"]) for w, s in res[k + tag]["vs_live"].items()}, flush=True)
        res["with 2 grades, QB twice"] = scored(predict(t.assign(copy=t["qb_grade_net"]), live + two + ["copy"])[0], live + two + ["copy"])
        res["avg+ends raw + 2 grades, trained 2018 on"] = scored(predict(t, live + two + tries["avg+ends raw"], start=2018)[0], live)
        res["with 2 grades, trained 2018 on"] = scored(predict(t, live + two, start=2018)[0], live)
        out["units"] = res
        OUT.write_text(json.dumps(out, indent=1) + "\n")
    if "count" in parts:
        pool = live + two + [f for f in sum(sets.values(), []) if f != "gap_QB"]
        p_all, hurt_all = predict(t, pool, rank=True)
        x = t[t["season"].between(2018, 2023)][pool]
        x = x.fillna(x.median())
        x = (x - x.mean()) / x.std()
        res = {"pool": len(pool), "live 49": scored(ref, live), "with 2 grades": scored(now, live + two), "splits": {},
               "vif_of_live": {f: round(vif(x, [g for g in live + two if g != f], f), 1) for f in live + two}}
        probs = {}
        for name, chosen_on in SPLITS.items():
            pick = np.isin(season, list(chosen_on))
            runs, features, hurt, p = {}, pool, hurt_all, p_all
            probs[name, "keep", len(pool)] = p
            runs[f"keep {len(pool)}"] = {**scored(p, pool)}
            ranked = sorted(pool, key=lambda f: -hurt[f][pick].mean())
            for cap in CAPS:
                f = capped(x, ranked, cap)
                q, _ = predict(t, f)
                probs[name, "vif", cap] = q
                runs[f"vif {cap:g}"] = {**scored(q, f), "features": f}
            for size in SIZES:
                features = sorted(features, key=lambda f: -hurt[f][pick].mean())[:size]
                p, hurt = predict(t, features, rank=True)
                probs[name, "keep", size] = p
                runs[f"keep {size}"] = {**scored(p, features), "features": features,
                                        "own": round(evaluate.score_binary(y[pick], p[pick]).log_loss, 5),
                                        "other": round(evaluate.score_binary(y[~pick], p[~pick]).log_loss, 5) if (~pick).any() else None}
                print(name, size, runs[f"keep {size}"]["own"], runs[f"keep {size}"]["other"], flush=True)
            res["splits"][name] = runs
        # Every game scored by the set chosen on the other half of the seasons.
        odd, cross = season % 2 == 1, {}
        for kind, sizes in (("keep", [len(pool)] + SIZES), ("vif", CAPS)):
            for n in sizes:
                q = np.where(odd, probs["even", kind, n], probs["odd", kind, n])
                k = f"{kind} {n:g}"
                cross[k] = {**scored(q, []), "n": [res["splits"][s][k]["n"] for s in ("odd", "even")]}
        res["cross"] = cross
        out["count"] = res
        OUT.write_text(json.dumps(out) + "\n")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())

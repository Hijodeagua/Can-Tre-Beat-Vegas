"""One-signal-at-a-time tests for the roster trackers.

Each signal is a home-minus-away difference. It is added to a base model,
fit on the training seasons and scored on later ones, and compared with the
same base model without it, on the same games. Unknown values become 0 (no
difference between the sides), so a gap in the data can't create an edge.

Two bases:

- `elo`: a logistic on the Elo logit, lightly penalised.
- `forest`: the production random forest on every production feature. Its
  probabilities move a little with the random seed, so each fit is the
  average of SEEDS forests, with the same seeds on both sides.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import evaluate, learners

SEEDS = 6


def attach(table: pd.DataFrame, tracker: pd.DataFrame, signals: list[str],
           home_key: str = "home_team", away_key: str = "away_team",
           team_key: str = "team") -> pd.DataFrame:
    """Add `d_<signal>` (home minus away) and `has_<signal>` to a game table."""
    out = table.copy()
    t = tracker[["game_id", team_key] + signals].drop_duplicates(["game_id", team_key])
    t = t.set_index(["game_id", team_key])
    for s in signals:
        col = t[s].astype(float)
        home = col.reindex(pd.MultiIndex.from_arrays([out["game_id"], out[home_key]])).to_numpy()
        away = col.reindex(pd.MultiIndex.from_arrays([out["game_id"], out[away_key]])).to_numpy()
        diff = home - away
        out[f"d_{s}"] = np.where(np.isnan(diff), 0.0, diff)
        out[f"has_{s}"] = ~np.isnan(diff)
    return out


def _predict(kind: str, train: pd.DataFrame, tests: dict, features: list[str]) -> dict:
    if kind == "elo":
        model = evaluate.make_logistic(C=1.0).fit(train[features], train["y"])
        return {k: model.predict_proba(t[features])[:, 1] for k, t in tests.items()}
    total = {k: np.zeros(len(t)) for k, t in tests.items()}
    for seed in range(SEEDS):
        model = learners.make("random_forest")
        model.set_params(**{k: seed for k in model.get_params() if k.endswith("random_state")})
        model.fit(train[features], train["y"])
        for k, t in tests.items():
            total[k] += model.predict_proba(t[features])[:, 1] / SEEDS
    return total


def compare(table: pd.DataFrame, signals: list[str], base_features: dict[str, list[str]],
            windows: list[tuple[str, tuple, tuple]],
            combos: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """`windows` is [(label, (fit_from, fit_to), (test_from, test_to))].
    Returns one row per base, window and signal, plus `all together` and any
    named `combos`.
    `gain` is the drop in log loss (positive is better) and `gain_se` the
    same in standard errors of the per-game differences."""
    rows = []
    sets = [(s, [f"d_{s}"]) for s in signals] + [("all together", [f"d_{s}" for s in signals])]
    sets += [(name, [f"d_{s}" for s in members]) for name, members in (combos or {}).items()]
    fits: dict[tuple, dict] = {}
    for label, fit, test in windows:
        fits.setdefault(fit, {})[label] = table[table["season"].between(*test)]
    for kind, base in base_features.items():
        for fit, tests in fits.items():
            train = table[table["season"].between(*fit)]
            ref = _predict(kind, train, tests, base)
            ref = {k: evaluate.score_binary(tests[k]["y"].to_numpy(), p) for k, p in ref.items()}
            for k, sc in ref.items():
                rows.append({"base": kind, "window": k, "signal": "(none)", "n": sc.n, "covered": None,
                             "log_loss": sc.log_loss, "brier": sc.brier, "gain": 0.0, "gain_se": None})
            for name, extra in sets:
                got = _predict(kind, train, tests, base + extra)
                for k, p in got.items():
                    sc = evaluate.score_binary(tests[k]["y"].to_numpy(), p)
                    cov = float(tests[k][f"has_{name}"].mean()) if f"has_{name}" in tests[k] else None
                    rows.append({"base": kind, "window": k, "signal": name, "n": sc.n, "covered": cov,
                                 "log_loss": sc.log_loss, "brier": sc.brier,
                                 "gain": ref[k].log_loss - sc.log_loss,
                                 "gain_se": evaluate.paired_se(ref[k], sc)})
    out = pd.DataFrame(rows)
    return out.round({"covered": 3, "log_loss": 5, "brier": 5, "gain": 5, "gain_se": 2})

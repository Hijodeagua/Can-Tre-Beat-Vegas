"""
Poisson goal model on top of the women's Elo.

Each team's goals in a match ~ Poisson(lambda) with

    log lambda = a + b * (elo_self - elo_opp + home_adv) / 100

fitted by maximum likelihood (Newton / IRLS, numpy only) on major-finals
matches (World Cup, Olympics, continental finals). Draws get a Dixon-Coles
low-score correction rho, fitted by grid search on the same sample; rho < 0
adds draws at 0-0 and 1-1.

No Elo-per-goal constant is hard-coded (the men's model uses 100 Elo/goal and
1.35 base goals); the women's slope comes out of the fit.

Usage:
    python -m soccer_women.model.goals     # fit on 2011-2023 finals, write params.json
"""

import json
import math
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from soccer_women.model.k_tiers import MAJOR_FINALS

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
PARAMS_PATH = ARTIFACTS / "params.json"
MAX_GOALS = 12


def fit_poisson(records: pd.DataFrame) -> Dict[str, float]:
    x = np.concatenate([records["elo_diff"].to_numpy(), -records["elo_diff"].to_numpy()]) / 100.0
    y = np.concatenate([records["home_score"].to_numpy(), records["away_score"].to_numpy()]).astype(float)
    X = np.column_stack([np.ones_like(x), x])
    beta = np.array([math.log(max(y.mean(), 0.1)), 0.0])
    for _ in range(50):
        mu = np.exp(X @ beta)
        grad = X.T @ (y - mu)
        hess = X.T @ (X * mu[:, None])
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.abs(step).max() < 1e-9:
            break
    a, b = float(beta[0]), float(beta[1])
    rho = fit_rho(records, a, b)
    return {"a": a, "b": b, "rho": rho, "n_matches": int(len(records))}


def _tau(hg, ag, lh, la, rho):
    t = np.ones_like(lh)
    t = np.where((hg == 0) & (ag == 0), 1 - lh * la * rho, t)
    t = np.where((hg == 0) & (ag == 1), 1 + lh * rho, t)
    t = np.where((hg == 1) & (ag == 0), 1 + la * rho, t)
    t = np.where((hg == 1) & (ag == 1), 1 - rho, t)
    return t


def fit_rho(records: pd.DataFrame, a: float, b: float) -> float:
    d = records["elo_diff"].to_numpy() / 100.0
    lh, la = np.exp(a + b * d), np.exp(a - b * d)
    hg, ag = records["home_score"].to_numpy(), records["away_score"].to_numpy()
    best, best_ll = 0.0, -np.inf
    for rho in np.arange(-0.30, 0.151, 0.01):
        t = _tau(hg, ag, lh, la, rho)
        if (t <= 0).any():
            continue
        ll = np.log(t).sum()  # Poisson terms don't depend on rho
        if ll > best_ll:
            best, best_ll = float(round(rho, 2)), ll
    return best


def lambdas(params: Dict[str, float], elo_diff):
    d = np.asarray(elo_diff, dtype=float) / 100.0
    return np.exp(params["a"] + params["b"] * d), np.exp(params["a"] - params["b"] * d)


def score_matrix(lh: float, la: float, rho: float) -> np.ndarray:
    g = np.arange(MAX_GOALS + 1)
    ph = np.exp(-lh) * lh ** g / np.array([math.factorial(i) for i in g])
    pa = np.exp(-la) * la ** g / np.array([math.factorial(i) for i in g])
    m = np.outer(ph, pa)
    m[0, 0] *= 1 - lh * la * rho
    m[0, 1] *= 1 + lh * rho
    m[1, 0] *= 1 + la * rho
    m[1, 1] *= 1 - rho
    return m / m.sum()


def wdl(params: Dict[str, float], elo_diff) -> np.ndarray:
    """(n, 3) array of P(home win), P(draw), P(away win)."""
    lh, la = lambdas(params, elo_diff)
    out = np.empty((len(lh), 3))
    for i, (h, a) in enumerate(zip(lh, la)):
        m = score_matrix(h, a, params["rho"])
        out[i] = [np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()]
    return out


def finals_sample(history: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    h = history[(history["date"] >= start) & (history["date"] < end)]
    return h[h["tournament"].isin(MAJOR_FINALS)]


def main() -> None:
    from soccer_women.model.elo import WomenEloConfig, run_history
    from soccer_women.model.tuned import tuned_config

    cfg = tuned_config()
    _, hist, _ = run_history(cfg)
    sample = finals_sample(hist, "2011-01-01", "2024-01-01")
    p = fit_poisson(sample)
    lh, la = lambdas(p, [0.0])
    probs = wdl(p, sample["elo_diff"].to_numpy())
    obs_draw = float((sample["home_score"] == sample["away_score"]).mean())
    p.update({
        "fit_window": "2011-01-01..2023-12-31 major finals (WC, Olympics, continental)",
        "base_goals_per_team_even": round(float(lh[0]), 3),
        "observed_draw_rate": round(obs_draw, 3),
        "predicted_draw_rate": round(float(probs[:, 1].mean()), 3),
        "elo_config": cfg.__dict__ | {"k": cfg.k},
    })
    ARTIFACTS.mkdir(exist_ok=True)
    PARAMS_PATH.write_text(json.dumps(p, indent=2) + "\n")
    print(json.dumps(p, indent=2))


if __name__ == "__main__":
    main()

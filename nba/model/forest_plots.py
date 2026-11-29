"""Plots and interaction measures for the forest model (v1)."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

TOP = 6            # features considered for pairwise interaction
PLOTTED = 3        # pairs drawn
H_SAMPLE = 120
PD_SAMPLE = 300
GRID = 12


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def permutation_drop(model, frame: pd.DataFrame, cols: list[str], seed: int,
                     repeats: int = 2) -> dict[str, float]:
    """Rise in margin MAE when one column is shuffled, on a sample of
    training games. Used only to pick which pairs to look at, never to
    decide what the model keeps."""
    rng = np.random.default_rng(seed)
    sample = frame.sample(min(1200, len(frame)), random_state=seed)
    x, y = sample[cols].reset_index(drop=True), sample["margin"].to_numpy(float)
    base = np.mean(np.abs(y - model.rf.predict(x)))
    out = {}
    for c in cols:
        rise = []
        for _ in range(repeats):
            shuffled = x.copy()
            shuffled[c] = rng.permutation(shuffled[c].to_numpy())
            rise.append(np.mean(np.abs(y - model.rf.predict(shuffled))) - base)
        out[c] = float(np.mean(rise))
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def h_statistics(model, x: pd.DataFrame, features: list[str], seed: int) -> list[dict]:
    """Friedman's H on the predicted margin for every pair in `features`:
    0 is purely additive, 1 is pure interaction."""
    sample = x.sample(min(H_SAMPLE, len(x)), random_state=seed).reset_index(drop=True)
    n = len(sample)

    def partial(cols: list[str]) -> np.ndarray:
        grid = pd.concat([sample] * n, ignore_index=True)
        for c in cols:
            grid[c] = np.repeat(sample[c].to_numpy(), n)
        v = model.rf.predict(grid).reshape(n, n).mean(axis=1)
        return v - v.mean()

    single = {f: partial([f]) for f in features}
    out = []
    for a, b in combinations(features, 2):
        joint = partial([a, b])
        denom = float(np.sum(joint ** 2))
        h2 = float(np.sum((joint - single[a] - single[b]) ** 2)) / denom if denom > 0 else 0.0
        out.append({"a": a, "b": b, "h": round(float(np.sqrt(max(h2, 0.0))), 3)})
    return sorted(out, key=lambda r: -r["h"])


def two_way(model, x: pd.DataFrame, a: str, b: str, seed: int):
    """Predicted home margin over a grid of two features, averaged over a
    sample of games (a two-way partial dependence surface)."""
    sample = x.sample(min(PD_SAMPLE, len(x)), random_state=seed).reset_index(drop=True)
    qs = np.linspace(0.05, 0.95, GRID)
    ga, gb = np.unique(np.nanquantile(x[a], qs)), np.unique(np.nanquantile(x[b], qs))
    z = np.zeros((len(gb), len(ga)))
    for i, vb in enumerate(gb):
        for j, va in enumerate(ga):
            z[i, j] = model.rf.predict(sample.assign(**{a: va, b: vb})).mean()
    return ga, gb, z


def interactions(model, frame: pd.DataFrame, cols: list[str], out_dir: Path, name: str,
                 seed: int) -> dict:
    plt = _plt()
    importance = permutation_drop(model, frame, cols, seed)
    top = list(importance)[:TOP]
    pairs = h_statistics(model, frame[cols], top, seed)
    fig, axes = plt.subplots(1, PLOTTED, figsize=(5.2 * PLOTTED, 4.4))
    for ax, pair in zip(np.atleast_1d(axes), pairs[:PLOTTED]):
        ga, gb, z = two_way(model, frame[cols], pair["a"], pair["b"], seed)
        cs = ax.contourf(ga, gb, z, levels=12, cmap="RdBu_r")
        fig.colorbar(cs, ax=ax, label="predicted home margin")
        ax.set_xlabel(pair["a"])
        ax.set_ylabel(pair["b"])
        ax.set_title(f"H = {pair['h']:.2f}", fontsize=10)
    fig.suptitle(f"Two-way partial dependence, {name.replace('_', '-')} forest", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    path = out_dir / f"interactions_{name}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return {"plot": path.name,
            "permutation_top": {k: round(v, 4) for k, v in list(importance.items())[:15]},
            "h_statistics": pairs, "plotted": pairs[:PLOTTED]}


def elimination_curve(curve: list[dict], picked_n: int, path: Path) -> None:
    plt = _plt()
    n = [c["n"] for c in curve]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(n, [c["log_loss"] for c in curve], color="#2a78d6", lw=1.8)
    best = min(curve, key=lambda c: c["log_loss"])
    ax.scatter([best["n"]], [best["log_loss"]], color="#eb6834", zorder=3, label=f"best: {best['n']} features")
    pick = next(c for c in curve if c["n"] == picked_n)
    ax.scatter([pick["n"]], [pick["log_loss"]], color="#1baf7a", zorder=3, label=f"picked: {pick['n']} features")
    ax.invert_xaxis()
    ax.set_xlabel("features remaining")
    ax.set_ylabel("cross-validated log loss (training seasons)")
    ax.set_title("Backward elimination", loc="left", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)

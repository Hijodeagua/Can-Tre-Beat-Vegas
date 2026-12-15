"""
Walk-forward backtest and parameter grid for the women's Elo.

Events: every major finals tournament (World Cup, Olympics, Euro, Copa
América, Asian Cup, WAFCON, CONCACAF W, OFC) from 2007 on that is in the
dataset, one event per (tournament, year).

For each event:
- "frozen": ratings frozen the day before the opening match; every match in
  the event is predicted from that snapshot (the pre-tournament forecast).
- "live": ratings update within the event, like the nightly pipeline.
- W/D/L probabilities come from the Poisson + Dixon-Coles goal model
  (goals.py), refitted on major finals *before* the event only, so no event
  ever sees its own results.

Baselines:
- naive 1/3-1/3-1/3
- FIFA-formula replica: FIFA's women's ranking Elo (K = 15 x M, H = 100, no
  goal margin) run over the same data, converted to W/D/L with the same
  walk-forward goal fit. Official historical ranking snapshots and historical
  bookmaker odds aren't in this repo, so neither is a baseline yet.

Metrics: multiclass log loss, Brier, ranked probability score (RPS), and
expected calibration error. The grid is chosen on pooled frozen log loss.

Usage:
    python -m soccer_women.model.backtest            # full grid (~5 min, 4 procs)
    python -m soccer_women.model.backtest --quick    # defaults only
"""

import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from soccer_women.data.clean import load_clean
from soccer_women.model.elo import FIFA_REPLICA, WomenEloConfig, run_history
from soccer_women.model.goals import finals_sample, fit_poisson, wdl
from soccer_women.model.k_tiers import MAJOR_FINALS
from soccer_women.model.tuned import TUNED_PATH

REPORTS = Path(__file__).resolve().parent.parent / "reports"
FIT_START = "1991-01-01"
GRID = {
    "home_advantage": [60.0, 80.0, 100.0, 120.0],
    "friendly_k": [5.0, 10.0, 15.0],
    "mov_cap": [4, 6, None],
    "start_date": ["1971-01-01", "1991-01-01", "2006-01-01"],
    "inactivity_regress": [0.0, 0.10, 0.20],
}


def events(df: pd.DataFrame, since: str = "2007-01-01") -> List[dict]:
    s = df[df["tournament"].isin(MAJOR_FINALS) & (df["date"] >= since)].copy()
    s["year"] = s["date"].str[:4]
    out = []
    for (t, y), g in s.groupby(["tournament", "year"]):
        if len(g) >= 6:
            out.append({"name": f"{t} {y}", "tournament": t, "start": g["date"].min(),
                        "end": g["date"].max()})
    return sorted(out, key=lambda e: e["start"])


def outcome_idx(hs, as_) -> np.ndarray:
    return np.where(hs > as_, 0, np.where(hs == as_, 1, 2))


def metrics(p: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    eps = 1e-12
    onehot = np.eye(3)[y]
    ll = -np.log(np.clip(p[np.arange(len(y)), y], eps, 1)).mean()
    brier = ((p - onehot) ** 2).sum(axis=1).mean()
    cp, co = np.cumsum(p, axis=1)[:, :2], np.cumsum(onehot, axis=1)[:, :2]
    rps = (((cp - co) ** 2).sum(axis=1) / 2).mean()
    return {"log_loss": float(ll), "brier": float(brier), "rps": float(rps), "n": int(len(y))}


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over all three outcome probabilities."""
    probs = p.ravel()
    hits = np.eye(3)[y].ravel()
    idx = np.minimum((probs * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(probs[m].mean() - hits[m].mean())
    return float(total / len(probs))


def predict_events(cfg: WomenEloConfig, df: pd.DataFrame, evs: List[dict]) -> pd.DataFrame:
    """Frozen + live W/D/L predictions for every event match under `cfg`."""
    _, hist, snaps = run_history(cfg, snapshot_dates=[e["start"] for e in evs], df=df)
    rows = []
    for e in evs:
        params = fit_poisson(finals_sample(hist, FIT_START, e["start"]))
        m = hist[(hist["tournament"] == e["tournament"]) &
                 (hist["date"] >= e["start"]) & (hist["date"] <= e["end"])]
        snap = snaps[e["start"]]
        base = cfg.base

        def frozen(t):
            return snap[t]["elo"] if t in snap else base

        adv = np.where(m["neutral"].to_numpy(), 0.0, cfg.home_advantage)
        fdiff = np.array([frozen(h) for h in m["home_team"]]) + adv - \
            np.array([frozen(a) for a in m["away_team"]])
        pf = wdl(params, fdiff)
        pl = wdl(params, m["elo_diff"].to_numpy())
        y = outcome_idx(m["home_score"].to_numpy(), m["away_score"].to_numpy())
        for i in range(len(m)):
            rows.append({"event": e["name"], "tournament": e["tournament"],
                         "date": m["date"].iloc[i], "home": m["home_team"].iloc[i],
                         "away": m["away_team"].iloc[i], "y": int(y[i]),
                         "pf_h": pf[i, 0], "pf_d": pf[i, 1], "pf_a": pf[i, 2],
                         "pl_h": pl[i, 0], "pl_d": pl[i, 1], "pl_a": pl[i, 2]})
    return pd.DataFrame(rows)


def score(pred: pd.DataFrame, mode: str = "f") -> Dict[str, float]:
    p = pred[[f"p{mode}_h", f"p{mode}_d", f"p{mode}_a"]].to_numpy()
    y = pred["y"].to_numpy()
    out = metrics(p, y)
    out["ece"] = ece(p, y)
    return out


def _grid_worker(args):
    params, df, evs = args
    cfg = WomenEloConfig().with_(**params)
    pred = predict_events(cfg, df, evs)
    return params, score(pred, "f"), score(pred, "l")


def run_grid(df, evs, procs: int = 4):
    keys = list(GRID)
    combos = [dict(zip(keys, v)) for v in itertools.product(*GRID.values())]
    with Pool(procs) as pool:
        res = pool.map(_grid_worker, [(c, df, evs) for c in combos], chunksize=4)
    rows = [{**p, **{f"frozen_{k}": v for k, v in f.items()},
             **{f"live_{k}": v for k, v in l.items()}} for p, f, l in res]
    return pd.DataFrame(rows).sort_values("frozen_log_loss").reset_index(drop=True)


def calibration_plot(pred: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = pred[["pf_h", "pf_d", "pf_a"]].to_numpy()
    y = np.eye(3)[pred["y"].to_numpy()]
    fig, ax = plt.subplots(figsize=(5, 5), dpi=120)
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
    for j, (label, color) in enumerate([("home/first-listed win", "#2a6fdb"),
                                        ("draw", "#e0a100"), ("away win", "#c0392b")]):
        bins = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(p[:, j], bins) - 1, 0, 9)
        xs, ys, ns = [], [], []
        for b in range(10):
            m = idx == b
            if m.sum() >= 10:
                xs.append(p[m, j].mean()); ys.append(y[m, j].mean()); ns.append(m.sum())
        ax.plot(xs, ys, marker="o", color=color, label=label)
    ax.set_xlabel("Predicted probability (frozen pre-tournament)")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Women's Elo calibration, major finals 2007-2026")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fmt(m: Dict[str, float]) -> str:
    return f"{m['log_loss']:.4f} | {m['brier']:.4f} | {m['rps']:.4f} | {m.get('ece', float('nan')):.4f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip the grid; score defaults only")
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()

    df = load_clean()
    evs = events(df)
    REPORTS.mkdir(exist_ok=True)

    if args.quick:
        grid = None
        best_params = json.loads(TUNED_PATH.read_text())["params"] if TUNED_PATH.exists() else {}
    else:
        grid = run_grid(df, evs, args.procs)
        grid.to_csv(REPORTS / "backtest_grid.csv", index=False)
        top = grid.iloc[0]
        best_params = {k: (None if pd.isna(top[k]) else top[k]) for k in GRID}
        best_params["mov_cap"] = None if best_params["mov_cap"] is None else int(best_params["mov_cap"])
        TUNED_PATH.parent.mkdir(exist_ok=True)
        TUNED_PATH.write_text(json.dumps({
            "chosen_by": "pooled frozen log loss, major finals 2007+",
            "params": best_params,
            "frozen_log_loss": float(top["frozen_log_loss"]),
        }, indent=2) + "\n")

    cfg = WomenEloConfig().with_(**best_params)
    model = predict_events(cfg, df, evs)
    fifa = predict_events(FIFA_REPLICA, df, evs)
    model.to_csv(REPORTS / "backtest_predictions.csv", index=False, float_format="%.4f")
    calibration_plot(model, REPORTS / "calibration_women.png")

    y = model["y"].to_numpy()
    naive = metrics(np.full((len(y), 3), 1 / 3), y)
    naive["ece"] = ece(np.full((len(y), 3), 1 / 3), y)
    m_f, m_l, f_f = score(model, "f"), score(model, "l"), score(fifa, "f")

    lines = [
        "# Women's Elo backtest",
        "",
        f"{len(evs)} major-finals events, {len(model)} matches, {evs[0]['start']} to {evs[-1]['end']}. "
        "Frozen = ratings frozen the day before each event opens; live = ratings update "
        "during the event. W/D/L from the Poisson + Dixon-Coles goal model refitted on "
        "earlier finals only.",
        "",
        "## Chosen config",
        "",
        "```json",
        json.dumps(best_params, indent=2),
        "```",
        "",
        "## Pooled results",
        "",
        "| Model | log loss | Brier | RPS | ECE |",
        "|---|---|---|---|---|",
        f"| Women's Elo, frozen | {fmt(m_f)} |",
        f"| Women's Elo, live | {fmt(m_l)} |",
        f"| FIFA-formula replica, frozen | {fmt(f_f)} |",
        f"| Naive 1/3 each | {fmt(naive)} |",
        "",
        f"**Acceptance (beats FIFA replica on pooled frozen log loss): "
        f"{'PASS' if m_f['log_loss'] < f_f['log_loss'] else 'FAIL'}** "
        f"({m_f['log_loss']:.4f} vs {f_f['log_loss']:.4f}).",
        "",
        "Bookmaker comparison for the 2019 and 2023 World Cups is not run: no historical "
        "women's odds are in this repo yet (see SPEC.md, open items).",
        "",
        "## By event (frozen log loss)",
        "",
        "| Event | n | Women's Elo | FIFA replica | Naive |",
        "|---|---|---|---|---|",
    ]
    for e in evs:
        a, b = model[model["event"] == e["name"]], fifa[fifa["event"] == e["name"]]
        if a.empty:
            continue
        lines.append(f"| {e['name']} | {len(a)} | {score(a)['log_loss']:.3f} | "
                     f"{score(b)['log_loss']:.3f} | {np.log(3):.3f} |")
    wc = model[model["tournament"] == "FIFA World Cup"]
    wcf = fifa[fifa["tournament"] == "FIFA World Cup"]
    lines += ["", f"World Cups only (2007-2023, n={len(wc)}): Elo {fmt(score(wc))} vs "
              f"FIFA replica {fmt(score(wcf))} (log loss | Brier | RPS | ECE).", ""]
    lines += ["## Calibration", "", "![calibration](calibration_women.png)", ""]
    if grid is not None:
        cols = list(GRID) + ["frozen_log_loss", "frozen_rps", "live_log_loss"]
        g = grid[cols].copy()
        g["mov_cap"] = g["mov_cap"].map(lambda v: "none" if pd.isna(v) else int(v))
        lines += ["## Grid search (top 15 of %d by frozen log loss)" % len(grid), "",
                  "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in g.head(15).iterrows():
            lines.append("| " + " | ".join(
                f"{r[c]:.4f}" if isinstance(r[c], float) and c.endswith(("loss", "rps"))
                else str(r[c]) for c in cols) + " |")
        lines += ["", "Full grid: `backtest_grid.csv`."]
        for k in GRID:
            key = grid[k].map(lambda v: "none" if v is None or (isinstance(v, float) and np.isnan(v)) else v)
            best_by = grid.groupby(key.astype(str))["frozen_log_loss"].min().round(4)
            lines.append(f"- best log loss by `{k}`: " +
                         ", ".join(f"{i}: {v}" for i, v in best_by.items()))
    lines += ["", "Tournament-level scoring (log loss of P(champion), P(semi-final) from "
              "per-event Monte Carlo) is not in this version."]
    (REPORTS / "backtest_women.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()

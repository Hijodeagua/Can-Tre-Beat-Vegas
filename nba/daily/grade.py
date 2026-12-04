"""Grade persisted slates against final scores and keep the running
ledger at data/nba/predictions/grades.csv.

Idempotent by game id: a game already in the ledger is never regraded.
The pick that counts is the row in that day's slate file, which is the
afternoon pick when there was an afternoon run and the morning pick
otherwise.

Each graded game also scores plain Elo and, where the repo has one, the
closing line (the last odds snapshot before tip, vig removed) on the same
game, so the summary carries paired differences with standard errors.
The closing line is never a model input.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from nba.daily import predict
from nba.daily.config import GRADES_CSV, PREDICTIONS_DIR, ROLLING_WINDOWS

LEDGER_COLUMNS = [
    "game_id", "date", "season", "home_team", "away_team", "home_abbr", "away_abbr", "cup_round",
    "run", "model", "pick", "p_home", "pick_prob", "p_home_elo", "close_p_home",
    "model_line", "market_line", "home_score", "away_score", "home_win", "pick_correct",
    "elo_correct", "close_correct", "log_loss", "brier", "elo_log_loss", "elo_brier",
    "close_log_loss", "close_brier", "d_ll_elo", "d_ll_close", "margin_err", "graded_on",
]


def _ll(p: float, y: float) -> float:
    p = min(max(p, 1e-3), 1 - 1e-3)
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def _already_graded(path: Path) -> set[int]:
    if not path.exists():
        return set()
    return set(pd.read_csv(path)["game_id"].astype(int))


def grade_all(spine: pd.DataFrame, run_date: str, predictions=PREDICTIONS_DIR, ledger=GRADES_CSV,
              closing: pd.DataFrame | None = None) -> pd.DataFrame:
    """Grade every ungraded slate row with a known final; return the new
    ledger rows (already appended)."""
    played = spine[spine["played"]]
    finals = {int(r.game_id): (float(r.home_score), float(r.away_score)) for r in played.itertuples()}
    if closing is None:
        closing = predict.market(played)
    close = closing.set_index("game_id")["market_p_home"].to_dict() if len(closing) else {}
    done = _already_graded(ledger)
    rows = []
    for path in sorted(Path(predictions).glob("slate_*.csv")):
        slate = pd.read_csv(path)
        for m in slate.itertuples(index=False):
            gid = int(m.game_id)
            if gid in done or gid not in finals:
                continue
            hs, as_ = finals[gid]
            y = 1.0 if hs > as_ else 0.0
            p, pe = float(m.p_home), float(m.p_home_elo)
            pc = close.get(gid)
            ll, ll_e = _ll(p, y), _ll(pe, y)
            ll_c = _ll(pc, y) if pc is not None and pc == pc else None
            winner = m.home_team if y else m.away_team
            rows.append({
                "game_id": gid, "date": m.date, "season": int(m.season),
                "home_team": m.home_team, "away_team": m.away_team,
                "home_abbr": m.home_abbr, "away_abbr": m.away_abbr,
                "cup_round": m.cup_round if m.cup_round == m.cup_round else "",
                "run": m.run, "model": m.model, "pick": m.pick, "p_home": p,
                "pick_prob": float(m.pick_prob), "p_home_elo": pe,
                "close_p_home": round(pc, 4) if ll_c is not None else None,
                "model_line": float(m.model_line),
                "market_line": m.market_line if m.market_line == m.market_line else None,
                "home_score": hs, "away_score": as_, "home_win": y,
                "pick_correct": bool(m.pick == winner),
                "elo_correct": bool((pe >= 0.5) == (y > 0.5)),
                "close_correct": bool((pc >= 0.5) == (y > 0.5)) if ll_c is not None else None,
                "log_loss": round(ll, 4), "brier": round((p - y) ** 2, 4),
                "elo_log_loss": round(ll_e, 4), "elo_brier": round((pe - y) ** 2, 4),
                "close_log_loss": round(ll_c, 4) if ll_c is not None else None,
                "close_brier": round((pc - y) ** 2, 4) if ll_c is not None else None,
                "d_ll_elo": round(ll - ll_e, 4),
                "d_ll_close": round(ll - ll_c, 4) if ll_c is not None else None,
                "margin_err": round(abs(float(m.model_line) - (hs - as_)), 1),
                "graded_on": run_date,
            })
            done.add(gid)
    if not rows:
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    new = pd.DataFrame(rows, columns=LEDGER_COLUMNS)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(ledger, mode="a", header=not ledger.exists(), index=False)
    return new


def _paired(d: pd.Series) -> dict:
    d = d.dropna().astype(float)
    n = len(d)
    return {"n": int(n), "mean": round(float(d.mean()), 5) if n else None,
            "se": round(float(d.std(ddof=1) / math.sqrt(n)), 5) if n > 1 else None}


def _window_stats(g: pd.DataFrame) -> dict:
    n = int(len(g))
    lined = g[g["close_log_loss"].notna()]
    out = {
        "graded": n, "correct": int(g["pick_correct"].astype(bool).sum()),
        "accuracy": round(float(g["pick_correct"].astype(bool).mean()), 4),
        "log_loss": round(float(g["log_loss"].mean()), 4), "brier": round(float(g["brier"].mean()), 4),
        "elo_accuracy": round(float(g["elo_correct"].astype(bool).mean()), 4),
        "elo_log_loss": round(float(g["elo_log_loss"].mean()), 4),
        "elo_brier": round(float(g["elo_brier"].mean()), 4),
        "avg_margin_err": round(float(g["margin_err"].mean()), 1),
        "forest_games": int((g["model"] == "forest").sum()),
        "vs_elo": _paired(g["d_ll_elo"]),
        "with_line": int(len(lined)),
    }
    if len(lined):
        out["on_line_games"] = {
            "accuracy": round(float(lined["pick_correct"].astype(bool).mean()), 4),
            "log_loss": round(float(lined["log_loss"].mean()), 4), "brier": round(float(lined["brier"].mean()), 4),
            "elo_accuracy": round(float(lined["elo_correct"].astype(bool).mean()), 4),
            "elo_log_loss": round(float(lined["elo_log_loss"].mean()), 4),
            "close_accuracy": round(float(lined["close_correct"].astype(bool).mean()), 4),
            "close_log_loss": round(float(lined["close_log_loss"].mean()), 4),
            "close_brier": round(float(lined["close_brier"].mean()), 4),
        }
        out["vs_close"] = _paired(lined["d_ll_close"])
    return out


def ledger_summary(run_date: str | None = None, ledger=GRADES_CSV) -> dict:
    """Cumulative record for the model, Elo alone and the closing line, a
    by-month breakdown, and rolling windows when a run date is given."""
    if not ledger.exists():
        return {"graded": 0}
    g = pd.read_csv(ledger)
    if g.empty:
        return {"graded": 0}
    out = {**_window_stats(g), "first_date": str(g["date"].min()), "last_date": str(g["date"].max()),
           "by_month": {m: _window_stats(sub) for m, sub in g.groupby(g["date"].str[:7], sort=True)}}
    if run_date:
        rolling = {}
        for days in ROLLING_WINDOWS:
            start = (date.fromisoformat(run_date) - timedelta(days=days)).isoformat()
            sub = g[(g["date"] >= start) & (g["date"] <= run_date)]
            rolling[f"{days}d"] = _window_stats(sub) if len(sub) else {"graded": 0}
        out["rolling"] = rolling
    return out


def recent_grades(run_date: str, days: int = 7, ledger=GRADES_CSV) -> pd.DataFrame:
    if not ledger.exists():
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    g = pd.read_csv(ledger)
    start = (date.fromisoformat(run_date) - timedelta(days=days)).isoformat()
    return g[(g["date"] >= start) & (g["date"] <= run_date)].sort_values(["date", "home_team"]).reset_index(drop=True)

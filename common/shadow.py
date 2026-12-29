"""Shadow ledger: what an adjusted forecast would have said, beside the one
that shipped.

One row per game. Until kickoff each run overwrites the row with that
morning's two numbers; from kickoff on the forecast is locked, and the
final score is all that gets added. Both numbers in a row come from the
same run, so the comparison is paired. Nothing reads this file back into a
forecast, an email or the site.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from common import roster_tracker as rt

COLUMNS = ["game_id", "season", "week", "kickoff", "home_team", "away_team", "adjustment", "inputs",
           "p_current", "p_shadow", "as_of", "home_win", "ll_current", "ll_shadow"]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def shift(p_current: float, p_with: float, p_without: float) -> float:
    """Move the shipped probability by the difference the adjustment makes,
    on the logit scale. No difference leaves it exactly where it was."""
    d = logit(p_with) - logit(p_without)
    return float(p_current) if d == 0 else float(1 / (1 + np.exp(-(logit(p_current) + d))))


def _loss(p: float, y: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return round(-(y * np.log(p) + (1 - y) * np.log(1 - p)), 5)


def update(path: Path, rows: list[dict], finals: dict[str, float], now: pd.Timestamp) -> pd.DataFrame:
    """Merge today's rows into the ledger and grade what has finished.
    `finals` is {game_id: home result, 1 / 0 / 0.5}."""
    old = pd.read_csv(path, dtype={"game_id": str}) if path.exists() else pd.DataFrame(columns=COLUMNS)
    book = {r["game_id"]: r for r in old.to_dict("records")}
    for r in rows:
        if pd.Timestamp(r["kickoff"]) > now:
            book[str(r["game_id"])] = {**dict.fromkeys(COLUMNS), **r, "game_id": str(r["game_id"])}
    for gid, r in book.items():
        if gid in finals and pd.isna(r.get("home_win")) and pd.Timestamp(r["kickoff"]) <= now:
            y = finals[gid]
            r["home_win"] = y
            r["ll_current"] = _loss(r["p_current"], y)
            r["ll_shadow"] = None if pd.isna(r["p_shadow"]) else _loss(r["p_shadow"], y)
    out = pd.DataFrame(list(book.values()), columns=COLUMNS).sort_values(["kickoff", "game_id"])
    rt.write_csv(out, path)
    return out


def summary(book: pd.DataFrame) -> str:
    done = book.dropna(subset=["ll_current", "ll_shadow"])
    if done.empty:
        return f"{len(book)} games logged, none graded yet"
    gain = (done["ll_current"].astype(float) - done["ll_shadow"].astype(float)).mean()
    return f"{len(book)} games logged, {len(done)} graded, log loss change {-gain:+.5f} (minus is better)"

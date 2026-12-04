"""Seed the ledger with backdated slates for a range of dates.

    python -m nba.daily.backfill --start 2026-10-20 --end 2026-12-03

One feature build serves every date: a game's feature row uses only
earlier games (the leak checks in `nba/model` and `tests/test_nba_daily.py`
cover that), so the build is the same whether or not later games are
hidden. For each date the forest is refitted on the games finished before
it, exactly as that day's run would have, and the slate is written with
`run = backfill` so the ledger shows which picks were made after the fact.

Backfilled picks read the official injury report up to an hour before
tip, which the live afternoon run cannot (that file lags; live runs read
ESPN's injuries feed), so they are a slightly generous picture of the
live pipeline.
"""

from __future__ import annotations

import argparse
import dataclasses
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from nba.daily import grade, predict, sources
from nba.daily.config import CACHE, FIRST_TRAIN_SEASON, PREDICTIONS_DIR, TREES
from nba.daily.state import build_state
from nba.model import forest as FO


def day_state(full, day: str, trees: int = TREES):
    """`full` (a state built after the range) wound back to the morning of `day`."""
    frame = full.frame.copy()
    future = frame["date"] >= pd.Timestamp(day)
    frame.loc[future, "played"] = False
    train = frame[frame["played"] & (frame["season"] >= FIRST_TRAIN_SEASON)].reset_index(drop=True)
    model = FO.MarginModel(full.columns, trees, jobs=-1).fit(train)
    return dataclasses.replace(full, run_date=day, run="backfill", frame=frame, model=model,
                               use_forest=True, reason="", injury_source="official report",
                               train_games=int(len(train)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=PREDICTIONS_DIR)
    parser.add_argument("--no-grade", action="store_true")
    args = parser.parse_args(argv)
    after = (date.fromisoformat(args.end) + timedelta(days=1)).isoformat()
    full = build_state(after, "pm", live=sources.season_of(after) == sources.season_of(date.today().isoformat()),
                       cache=args.cache, trees=10)
    day = date.fromisoformat(args.start)
    while day <= date.fromisoformat(args.end):
        d = day.isoformat()
        day += timedelta(days=1)
        if not (full.frame["date"] == pd.Timestamp(d)).any() or (args.out / f"slate_{d}.csv").exists():
            continue
        st = day_state(full, d)
        slate = predict.persist_slate(predict.build_slate(st), d, "backfill", args.out)
        print(f"{d}: {len(slate)} games, trained on {st.train_games}", flush=True)
    if not args.no_grade:
        new = grade.grade_all(full.spine, after, args.out, args.out / "grades.csv")
        print(f"graded {len(new)} games")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

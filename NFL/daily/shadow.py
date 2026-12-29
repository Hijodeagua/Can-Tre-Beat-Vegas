"""Log two roster-adjusted NFL probabilities beside the shipped one.

    python -m NFL.daily.shadow [--date YYYY-MM-DD]

Each takes Elo off a team per player out, at the value picked on 2018-2023
(`NFL/model/eval_availability.py`), and has its own ledger under
`data/nfl/predictions/`:

- `shadow.csv`: regular linemen out.
- `shadow_qb.csv`: a quarterback out who is one of the team's top five
  players. A starter outside the top five is not counted.

It runs as its own step after the daily pipeline, reads the slate that
pipeline wrote, and writes only those two files. A game whose injury report
is not final, or whose tracker row is incomplete, has a blank `p_shadow`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from common import roster_tracker as rt
from common import shadow
from NFL.daily.config import PREDICTIONS_DIR
from NFL.daily.run import eastern_today
from NFL.daily.state import as_of
from NFL.data.availability import load_tracker
from NFL.elo.engine import NflEloEngine, load_games, load_params, replay


class Adjustment(NamedTuple):
    ledger: Path
    column: str        # tracker count the penalty multiplies
    name: str
    penalty: float     # Elo per player out


LINEMEN = Adjustment(PREDICTIONS_DIR / "shadow.csv", "ol_out", "ol_out_penalty", 10.0)
QUARTERBACK = Adjustment(PREDICTIONS_DIR / "shadow_qb.csv", "stars_out_qb", "qb_out_penalty", 70.0)


def rows_for(slate: pd.DataFrame, games: pd.DataFrame, tracker: pd.DataFrame,
             now: pd.Timestamp, adj: Adjustment = LINEMEN) -> list[dict]:
    # With a feed down, best players are ranked on part of the data: not known.
    known = tracker[tracker["source_ok"].astype(bool)].dropna(subset=[adj.column])
    counts = {(g, t): float(v) for g, t, v in zip(known["game_id"], known["team"], known[adj.column])}
    kick = dict(zip(tracker["game_id"], tracker["kickoff"]))
    plain, _ = replay(games)
    # The engine's `ol_out_penalty` is Elo per player in `ol_out`, whoever is counted.
    adjusted, _ = replay(games, NflEloEngine(**{**load_params(), "ol_out_penalty": adj.penalty}), ol_out=counts)
    out = []
    for g in slate.itertuples(index=False):
        if g.game_id not in kick:
            continue
        h, a = counts.get((g.game_id, g.home_team)), counts.get((g.game_id, g.away_team))
        p = None
        if h is not None and a is not None:
            where = (g.home_team, g.away_team, bool(g.neutral), g.home_rest, g.away_rest)
            p = round(shadow.shift(g.p_home, adjusted.pregame(*where, h, a)[2], plain.pregame(*where)[2]), 4)
        out.append({"game_id": g.game_id, "season": g.season, "week": g.week, "kickoff": kick[g.game_id],
                    "home_team": g.home_team, "away_team": g.away_team,
                    "adjustment": f"{adj.name}={adj.penalty:g}",
                    "inputs": "report not final" if p is None else f"{adj.column} home {h:g}, away {a:g}",
                    "p_current": g.p_home, "p_shadow": p, "as_of": rt.iso(now)})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", default=eastern_today())
    args = ap.parse_args(argv)
    path = PREDICTIONS_DIR / f"slate_{args.date}.csv"
    if not path.exists():
        print(f"no slate for {args.date}; nothing logged")
        return 0
    slate, now = pd.read_csv(path), rt.utc_now()
    games = as_of(load_games(), args.date)
    done = games[games["completed"]]
    finals = {g: 1.0 if h > a else 0.0 if h < a else 0.5
              for g, h, a in zip(done["game_id"], done["home_score"], done["away_score"])}
    tracker = load_tracker()
    for adj in (LINEMEN, QUARTERBACK):
        book = shadow.update(adj.ledger, rows_for(slate, games, tracker, now, adj), finals, now)
        print(f"NFL shadow, {adj.name}:", shadow.summary(book))
    return 0


if __name__ == "__main__":
    sys.exit(main())

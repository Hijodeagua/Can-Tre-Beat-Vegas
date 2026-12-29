"""Log the lineman-adjusted NFL probability beside the shipped one.

    python -m NFL.daily.shadow [--date YYYY-MM-DD]

The adjustment is `ol_out_penalty` Elo per regular lineman out, at the value
picked on 2018-2023 (`NFL/model/eval_availability.py`). It runs as its own
step after the daily pipeline, reads the slate that pipeline wrote, and
writes only `data/nfl/predictions/shadow.csv`. A game whose injury report is
not final has a blank `p_shadow`.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from common import roster_tracker as rt
from common import shadow
from NFL.daily.config import PREDICTIONS_DIR
from NFL.daily.run import eastern_today
from NFL.daily.state import as_of
from NFL.data.availability import load_tracker
from NFL.elo.engine import NflEloEngine, load_games, load_params, replay

LEDGER = PREDICTIONS_DIR / "shadow.csv"
PENALTY = 10.0


def rows_for(slate: pd.DataFrame, games: pd.DataFrame, tracker: pd.DataFrame,
             now: pd.Timestamp, penalty: float = PENALTY) -> list[dict]:
    known = tracker.dropna(subset=["ol_out"])
    counts = {(g, t): float(v) for g, t, v in zip(known["game_id"], known["team"], known["ol_out"])}
    kick = dict(zip(tracker["game_id"], tracker["kickoff"]))
    plain, _ = replay(games)
    adjusted, _ = replay(games, NflEloEngine(**{**load_params(), "ol_out_penalty": penalty}), ol_out=counts)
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
                    "adjustment": f"ol_out_penalty={penalty:g}",
                    "inputs": "report not final" if p is None else f"ol_out home {h:g}, away {a:g}",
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
    book = shadow.update(LEDGER, rows_for(slate, games, load_tracker(), now), finals, now)
    print("NFL shadow:", shadow.summary(book))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Log the roster-adjusted college probability beside the shipped one.

    python -m CFB.daily.shadow [--date YYYY-MM-DD]

The adjustment adds the grade of the incoming freshman class to the
production forest (`CFB/model/eval_availability.py`). Two forests are fit on
the same games, with and without it, and the shipped probability is moved by
the difference. It covers regular-season weeks 1-5 only: every later game,
bowls and playoffs included, is logged with a blank `p_shadow`, and so is a
game where a team has no grade. Games with an FCS side are not logged. It
runs as its own step after the daily pipeline and writes only
`data/college_football/predictions/shadow.csv`.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from common import roster_tracker as rt
from common import shadow, signal_eval
from CFB.daily.config import PREDICTIONS_DIR
from CFB.daily.run import eastern_today
from CFB.daily.state import as_of
from CFB.data.availability import FIRST_SEASON, load_tracker
from CFB.model import advanced as adv
from CFB.model.elo import load_games, replay
from CFB.model.eval_availability import SHADOW_SIGNALS, in_shadow_weeks

LEDGER = PREDICTIONS_DIR / "shadow.csv"
EXTRA = [f"d_{s}" for s in SHADOW_SIGNALS]


def _probabilities(slate: pd.DataFrame, games: pd.DataFrame, tracker: pd.DataFrame) -> dict[int, tuple]:
    """{game_id: (p with the signals, p without, note)} for games where both
    teams have every signal."""
    _, history = replay(games)
    ids = games[["game_id", "home_id", "away_id"]]
    past = history[(history["season"] >= FIRST_SEASON) & (history["home_win"] != 0.5)
                   & ~history["home_fcs"] & ~history["away_fcs"]]
    ahead = slate.assign(p_home=slate["p_home_elo"])
    both = pd.concat([past.assign(ahead=False), ahead.assign(ahead=True)], ignore_index=True)
    table = adv.build_game_table(both.merge(ids, on="game_id", how="left"))
    table = signal_eval.attach(table, tracker, SHADOW_SIGNALS)
    train, test = table[~table["ahead"].astype(bool)], table[table["ahead"].astype(bool)]
    y = (train["home_win"] == 1.0).astype(int)
    p = {name: adv.make_model().fit(train[cols], y).predict_proba(test[cols])[:, 1]
         for name, cols in (("without", adv.PRODUCTION_FEATURES),
                            ("with", adv.PRODUCTION_FEATURES + EXTRA))}
    return {g.game_id: (p["with"][i], p["without"][i],
                        "; ".join(f"{s} gap {getattr(g, f'd_{s}'):+.3g}" for s in SHADOW_SIGNALS))
            for i, g in enumerate(test.itertuples(index=False))
            if all(getattr(g, f"has_{s}") for s in SHADOW_SIGNALS)}


def rows_for(slate: pd.DataFrame, games: pd.DataFrame, tracker: pd.DataFrame,
             now: pd.Timestamp) -> list[dict]:
    kick = dict(zip(tracker["game_id"], tracker["kickoff"]))
    slate = slate[~slate["home_fcs"].astype(bool) & ~slate["away_fcs"].astype(bool)
                  & slate["game_id"].isin(list(kick))]
    early = in_shadow_weeks(slate)
    known = _probabilities(slate[early], games, tracker) if early.any() else {}
    out = []
    for g, covered in zip(slate.itertuples(index=False), early):
        p, inputs = None, "not known for both teams" if covered else "outside regular season weeks 1-5"
        if g.game_id in known:
            p_with, p_without, inputs = known[g.game_id]
            p = round(shadow.shift(g.p_home, p_with, p_without), 4)
        out.append({"game_id": str(int(g.game_id)), "season": int(g.season), "week": int(g.week),
                    "kickoff": kick[g.game_id], "home_team": g.home_team, "away_team": g.away_team,
                    "adjustment": "+".join(SHADOW_SIGNALS), "inputs": inputs,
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
    finals = {str(int(g)): 1.0 if h > a else 0.0 if h < a else 0.5
              for g, h, a in zip(done["game_id"], done["home_points"], done["away_points"])}
    book = shadow.update(LEDGER, rows_for(slate, games, load_tracker(), now), finals, now)
    print("CFB shadow:", shadow.summary(book))
    return 0


if __name__ == "__main__":
    sys.exit(main())

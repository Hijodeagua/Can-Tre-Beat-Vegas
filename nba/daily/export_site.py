"""Write the site JSON: web/public/data/nba/latest.json plus a per-day
history snapshot, shaped like the other sports' cards (ratings / slate /
ledger / futures / elo_history under one roof with a generated_at stamp),
with the NBA Cup odds beside them.

The NBA player-page data lives in web/public/data/nba/players/ and is
written by `nba/players/export.py`; this module never touches it.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from nba.daily import availability, simulate
from nba.daily.config import FAMILIES, SITE_DIR, SITE_HISTORY, SITE_LATEST
from nba.daily.state import DailyState
from nba.daily.teams import ABBR, CONFERENCE, DIVISION, NAMES
from nba.model import elo

# The backtest the model was shipped on (nba/model/FINDINGS.md, round 2).
BACKTEST = {"games": 1511, "log_loss": 0.5899, "accuracy": 0.686, "elo_log_loss": 0.6096,
            "closing_line_log_loss": 0.5571, "closing_line_games": 1214, "on_line_games_log_loss": 0.5741}


def _clean(v):
    if v is None or (isinstance(v, float) and v != v):
        return None
    return v


def _records(df: pd.DataFrame | None) -> list[dict]:
    if df is None or df.empty:
        return []
    return json.loads(df.to_json(orient="records"))


def elo_history(state: DailyState) -> dict[str, list]:
    """Each team's rating going into every game of the current season,
    closing on its rating today: {abbr: [[date, elo], ...]}."""
    f = state.frame[(state.frame["season"] == state.season) & state.frame["played"]]
    out: dict[str, list] = {ABBR[t]: [] for t in NAMES}
    for g in f.sort_values("tip").itertuples(index=False):
        day = g.date.date().isoformat()
        out[ABBR[g.home]].append([day, round(float(g.home_elo), 1)])
        out[ABBR[g.away]].append([day, round(float(g.away_elo), 1)])
    for t in NAMES:
        out[ABBR[t]].append([state.run_date, round(float(state.ratings.get(t, elo.MEAN)), 1)])
    return out


def elo_projection_payload(futures: dict | None, run_date: str) -> dict:
    """Every team's projected Elo from the rest-of-season Monte Carlo, in
    the shape the site's Elo chart reads (the NFL and soccer exports'
    own): per team, [date, median run, 10th percentile, 90th percentile]
    at each checkpoint, opening on today's actual rating so the line
    continues the `elo_history` one, plus a few whole simulated seasons.
    Keyed by abbreviation, as `elo_history` is.

    The block is moved out of `futures`, where the sim put it: it is
    chart data, and the forecast table never reads it. Empty when there
    is nothing left to simulate."""
    proj = (futures or {}).pop("projection", None)
    if not proj or not proj["dates"]:
        return {}
    now = {t["team"]: t["elo"] for t in futures.get("teams", [])}
    teams, samples = {}, {}
    for team, median in proj["median"].items():
        rating = now.get(team)
        rows = [[d, m, *b] for d, m, b in zip(proj["dates"], median, proj["band"][team])]
        teams[ABBR[team]] = ([[run_date, rating, rating, rating]] if rating is not None else []) + rows
        head = [rating] if rating is not None else []
        samples[ABBR[team]] = [head + path for path in proj["samples"][team]]
    return {"season": futures.get("season"), "sims": futures.get("sims"), "from_date": run_date,
            "teams": teams, "samples": samples}


def ratings_payload(state: DailyState) -> list[dict]:
    rec = simulate.records(state.spine, state.season).set_index("team")
    week_ago = pd.Timestamp(state.run_date) - pd.Timedelta(days=7)
    f = state.frame[(state.frame["season"] == state.season) & (state.frame["date"] >= week_ago)].sort_values("tip")
    before = {}
    for g in f.itertuples(index=False):                 # rating going into the first game of the last 7 days
        before.setdefault(g.home, float(g.home_elo))
        before.setdefault(g.away, float(g.away_elo))
    rows = []
    for t in NAMES:
        r = float(state.ratings.get(t, elo.MEAN))
        rows.append({"team": t, "abbr": ABBR[t], "conference": CONFERENCE[t], "division": DIVISION[t],
                     "elo": round(r, 1), "wins": int(rec.loc[t, "wins"]), "losses": int(rec.loc[t, "losses"]),
                     "elo_change_7d": round(r - before.get(t, r), 1)})
    rows.sort(key=lambda x: -x["elo"])
    for i, row in enumerate(rows, start=1):
        row["rank"] = i
    return rows


def export(state: DailyState, slate: pd.DataFrame, futures: dict | None, cup: dict | None, ledger: dict,
           graded_today: pd.DataFrame, recent: pd.DataFrame, write: bool = True, tracker: dict | None = None,
           run_info: dict | None = None) -> dict:
    # Before the futures block is serialized: this pops its projection.
    elo_projection = elo_projection_payload(futures, state.run_date)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_date": state.run_date, "run": state.run, "season": state.season,
        "run_info": run_info,
        "season_label": f"{state.season - 1}-{str(state.season)[2:]}",
        "model": {
            "on_slate": "forest" if state.use_forest else "elo",
            "name": "random forest on home margin, 43 features",
            "families": FAMILIES, "features": state.columns, "train_games": state.train_games,
            "fallback_reason": state.reason or None, "injury_source": state.injury_source,
            "backtest": BACKTEST,
        },
        "params": {"k": state.elo_params.k, "home_advantage": state.elo_params.home_adv,
                   "season_carry": state.elo_params.carry,
                   "points_per_100_elo": round(100 * state.elo_line[1], 2)},
        "availability": {"provider": availability.PROVIDER.__name__,
                         "star_status_note": availability.PLACEHOLDER_NOTE},
        "ratings": ratings_payload(state),
        "slate": _records(slate),
        "graded_today": _records(graded_today), "graded_recent": _records(recent),
        "ledger": ledger,
        "tracker": tracker,
        "futures": futures or {"season": state.season, "status": "no_games"},
        "cup": cup,
        "feeds": {k: {"source": r.source, "newest": r.newest, "age_days": r.age_days,
                      "tolerance_days": r.tolerance_days, "rows": r.rows, "fresh": r.fresh}
                  for k, r in state.feeds.items()},
        "elo_history": elo_history(state),
        "elo_projection": elo_projection,
    }
    if write:
        SITE_DIR.mkdir(parents=True, exist_ok=True)
        SITE_HISTORY.mkdir(parents=True, exist_ok=True)
        text = json.dumps(payload, ensure_ascii=False, indent=1, default=_clean) + "\n"
        SITE_LATEST.write_text(text)
        (SITE_HISTORY / f"{state.run_date}.json").write_text(text)
    return payload

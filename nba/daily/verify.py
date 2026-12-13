"""Checks that the daily pipeline reproduces the research and keeps
hindsight out. Slow (several full feature builds); run by hand.

    python -m nba.daily.verify --cache <dir>

Writes data/nba/backtests/verification.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nba.daily import predict, sources
from nba.daily.config import ARTIFACTS, CACHE, DATA_DIR, PREDICTIONS_DIR
from nba.daily.state import build_frame, build_state
from nba.model import data
from nba.model import forest as FO

DATES = ["2025-11-05", "2025-12-20", "2026-01-28", "2026-03-10", "2026-04-08",
         "2026-10-28", "2026-11-12", "2026-11-27"]
# Round 6: the crons in the workflow, and three dates to check that a
# backdated run's slate does not depend on which of them fired it.
CRONS = ["7 20 * * *", "37 6 * * *", "47 12 * * *", "17 14 * * *", "43 15 * * *"]
CRON_DATES = ["2026-01-28", "2026-11-12", "2026-11-27"]


def cron_independence(cache: Path, dates=CRON_DATES, crons=CRONS, trees: int = 100) -> list[dict]:
    """Backdated runs for `dates`, once per cron. The cron reaches a run
    only as an environment variable for the run log, so every slate of a
    date must come out identical, to the last digit, and the label a live
    run would give itself at a fixed moment must not move either."""
    import hashlib
    import os

    from nba.daily import runs
    out = []
    for day in dates:
        seen, labels = {}, set()
        for cron in crons + [""]:
            os.environ["NBA_RUN_EVENT"] = "schedule" if cron else "workflow_dispatch"
            os.environ["NBA_RUN_CRON"] = cron
            start = runs.now(os.environ["NBA_RUN_EVENT"], cron)
            st = build_state(day, "pm", cache=cache, trees=trees)
            slate = predict.build_slate(st)
            text = slate.drop(columns=["market_pulled"]).to_csv(index=False)
            seen[cron or "(none)"] = hashlib.sha256(text.encode()).hexdigest()[:12]
            moment = pd.Timestamp(f"{day} 15:30")              # one fixed Eastern start, whatever fired it
            labels.add((runs.label(moment, day, st.today()["tip"].min()), runs.makes_eve_picks(moment),
                        start.event if not cron else "schedule"))
        out.append({"date": day, "games": int(len(slate)), "slate_hash_by_cron": seen,
                    "slates_identical": len(set(seen.values())) == 1,
                    "labels_at_3_30_pm": sorted({lab for lab, _, _ in labels})})
        print(out[-1], flush=True)
    os.environ.pop("NBA_RUN_EVENT", None)
    os.environ.pop("NBA_RUN_CRON", None)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--only", choices=["crons"], default=None,
                        help="run one check and merge it into the saved results")
    args = parser.parse_args(argv)
    saved = DATA_DIR / "backtests" / "verification.json"
    if args.only == "crons":
        out = json.loads(saved.read_text()) if saved.exists() else {}
        out["cron_independence"] = cron_independence(args.cache)
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(out, indent=1))
        return 0
    research = pd.read_csv(ARTIFACTS / "round4_games.csv").set_index("game_id")
    out: dict = {"reproduction": []}
    for day in DATES:
        st = build_state(day, "pm", cache=args.cache, train_through=2025)
        games = st.today()
        p = st.model.predict_proba(games)
        want = research.loc[games["game_id"], "p_single_ref_r2_best"].to_numpy(float)
        train = st.frame[st.frame["played"] & (st.frame["season"] >= 2023)].reset_index(drop=True)
        live = FO.MarginModel(st.columns, 500, jobs=-1).fit(train).predict_proba(games)
        out["reproduction"].append({
            "date": day, "games": int(len(games)), "forest_on": st.use_forest,
            "max_gap_backtest_window": float(np.max(np.abs(p.round(4) - want))),
            "mean_gap_refit_to_date": float(np.mean(np.abs(live - want))),
            "max_gap_refit_to_date": float(np.max(np.abs(live - want))),
            "train_games_refit": int(len(train))})
        print(out["reproduction"][-1], flush=True)

    # Elo against the research frame, to the last digit the research saved
    frame = pd.read_parquet(args.cache / "tournament_frame.parquet", columns=["game_id", "elo_prob"]).set_index("game_id") \
        if (args.cache / "tournament_frame.parquet").exists() else None
    if frame is not None:
        st = build_state("2026-11-27", "pm", cache=args.cache, trees=10)
        f = st.frame[st.frame["game_id"].isin(frame.index)]
        out["elo_max_gap_vs_research"] = float(np.max(np.abs(f["elo_prob"].to_numpy() - frame.loc[f["game_id"], "elo_prob"].to_numpy())))
        out["elo_games_compared"] = int(len(f))

    # no hindsight: the slate for a day is the same whether later games are hidden or not
    day = "2026-11-12"
    raw = sources.load_release(args.cache, sources.season_of(day))
    cols = FO.BASE_F + ["elo_prob", "elo_diff"] + [c for c in build_state.__globals__["model_columns"]()]
    rows = {}
    for label, cut in (("that morning", day), ("three days later", "2026-11-15")):
        _, fr, _ = build_frame(sources.as_of(raw, cut), args.cache)
        rows[label] = fr[fr["date"] == pd.Timestamp(day)].set_index("game_id")[sorted(set(cols))]
    a, b = rows["that morning"], rows["three days later"]
    same = np.isclose(a.to_numpy(float), b.loc[a.index].to_numpy(float), equal_nan=True, atol=1e-9)
    out["no_hindsight"] = {"date": day, "games": int(len(a)), "features_compared": int(same.size),
                           "features_changed": int((~same).sum())}
    print(out["no_hindsight"], flush=True)

    # freshness gate: no injury information for the day -> Elo, labelled
    stale = dict(raw)
    r = raw["reports"]
    stale["reports"] = r[pd.to_datetime(r["game_date"]) < pd.Timestamp(day) - pd.Timedelta(days=3)]
    st = build_state(day, "pm", cache=args.cache, raw=stale, trees=10)
    slate = predict.build_slate(st)
    out["freshness_gate"] = {"forest_on": st.use_forest, "reason": st.reason,
                             "slate_models": sorted(slate["model"].unique()),
                             "p_home_equals_elo": bool((slate["p_home"] == slate["p_home_elo"]).all())}
    print(out["freshness_gate"], flush=True)

    # grading: a week of slates scored directly against the ledger
    final_spine = data.build_spine(raw["schedule"])            # results as the release files have them now
    ledger = pd.read_csv(PREDICTIONS_DIR / "grades.csv")
    week = ledger[(ledger["date"] >= "2026-11-10") & (ledger["date"] <= "2026-11-16")]
    direct = []
    for d in sorted(week["date"].unique()):
        s = pd.read_csv(PREDICTIONS_DIR / f"slate_{d}.csv").merge(
            final_spine[["game_id", "home_win"]], on="game_id")
        p = s["p_home"].clip(1e-3, 1 - 1e-3)
        direct += list(-(s["home_win"] * np.log(p) + (1 - s["home_win"]) * np.log(1 - p)))
    out["grading"] = {"games": int(len(week)), "ledger_log_loss": round(float(week["log_loss"].mean()), 4),
                      "direct_log_loss": round(float(np.mean(direct)), 4)}
    print(out["grading"], flush=True)
    out["cron_independence"] = cron_independence(args.cache)
    (DATA_DIR / "backtests").mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "backtests" / "verification.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

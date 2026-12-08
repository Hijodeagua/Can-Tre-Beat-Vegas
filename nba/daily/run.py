"""NBA daily pipeline orchestrator: the NBA sibling of `NFL/daily/run.py`.

    python -m nba.daily.run [--date YYYY-MM-DD] [--run eve|am|pm] [--skip-fetch]
                            [--season-sims N] [--force-email] [--no-sub-model]

A live run looks at the Eastern clock and the slate's tip times when it
starts and decides what it is (`runs.py`): a morning run, an afternoon
run, and, from 6 PM Eastern, also the night-before run for tomorrow's
slate. Which cron fired it does not matter; GitHub starts them hours
late.

For today's slate D:

1. Load the SportsDataverse release files, top them up from ESPN's
   public feeds (scores, box scores, tonight's schedule) and save the
   injuries feed as this run read it.
2. Blank everything dated on or after D, rebuild the features and the
   Elo replay, and refit the 43-feature forest on every finished game
   since 2022-23. If box scores or injury information are stale the
   forest is off for the run and picks are plain Elo.
3. Grade every persisted slate row whose final has landed (idempotent by
   game id).
4. Predict tonight's games and persist the slate. An afternoon run
   re-predicts games that have not tipped and keeps the morning pick
   beside each. The row in the slate file is the one that gets graded.
5. The tracker (`tracker.py`): every pick of every run goes in a ledger,
   with the star sub-model's number beside it (`stars.py`), and finished
   games are graded arm by arm. None of it changes the pick on the board.
6. Monte Carlo the rest of the season, and the NBA Cup while it is live.
7. Write the site JSON (latest + history snapshot).
8. Render the update email. It goes out once a day: from the first
   afternoon run that starts before the first tip, or failing that from
   the first run after it, with the render the last run before the tip
   left behind.

Then, from 6 PM Eastern, the night-before pass for D+1: the same state
build as of tomorrow, tomorrow's picks into the tracker ledger, and
nothing else (no slate file, no site JSON, no email).

A backdated `--date` skips the live fetches and reproduces what that
day's run of that kind would have produced; it writes nothing to the
tracker.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

from nba.daily import cup, emails, export_site, grade, predict, runs, simulate, sources, stars, tracker
from nba.daily.config import CACHE, EMAIL_REPORTS_DIR, REPO_ROOT, SEASON_SIMS
from nba.daily.state import build_state
from nba.model import data


def first_tip(raw: dict, day: str) -> pd.Timestamp | None:
    """The earliest tip (naive Eastern) among the regular-season games of `day`."""
    spine = data.build_spine(raw["schedule"])
    tips = spine.loc[spine["date"] == pd.Timestamp(day), "tip"]
    return tips.min() if len(tips) else None


def night_before(start: runs.Start, slate_date: str, raw: dict | None, snapshot: dict | None, cache: Path,
                 live: bool, snapshot_name: str = "", sub_model: bool = True, track: bool = True,
                 train_through: int | None = None) -> pd.DataFrame:
    """The night-before pass: the picks for `slate_date` as they stand the
    evening before. Returns the slate; writes only to the tracker."""
    print(f"== Night-before picks for {slate_date}")
    if live and snapshot is not None:
        sources.save_snapshot(snapshot, slate_date, runs.EVE)
    state = build_state(slate_date, runs.EVE, live=live, cache=cache, raw=raw, snapshot=snapshot,
                        train_through=train_through)
    slate = predict.build_slate(state)
    extra = stars.run(state, cache, snapshot) if sub_model and len(slate) else {}
    for m in slate.itertuples(index=False):
        print(f"   {m.tip_et}  {m.away_abbr} @ {m.home_abbr}  p_home {m.p_home:.2f}  [{m.model}]")
    if track:
        tracker.record_picks(start, runs.EVE, slate, extra.get("p_sub"), snapshot_name)
        tracker.record_stars(start, runs.EVE, slate_date, extra.get("stars"), slate)
        tracker.record_run(start, slate_date, runs.EVE, slate, state.injury_source, len(extra.get("p_sub", {})))
    return slate


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=None, help="Run date D (ET). Default: today.")
    parser.add_argument("--run", choices=[runs.EVE, runs.AM, runs.PM], default=None,
                        help="what kind of run (default: by the clock; pm for a backdated run)")
    parser.add_argument("--skip-fetch", action="store_true", help="use only what is on disk")
    parser.add_argument("--season-sims", type=int, default=SEASON_SIMS)
    parser.add_argument("--force-email", action="store_true", help="mark the email sendable whatever the run")
    parser.add_argument("--no-sub-model", action="store_true", help="skip the star sub-model arm")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--train-through", type=int, default=None,
                        help="cap the training seasons (end year); the backtest used 2025")
    args = parser.parse_args(argv)
    start = runs.now(os.environ.get("NBA_RUN_EVENT", ""), os.environ.get("NBA_RUN_CRON", ""))
    today = start.et.date().isoformat()
    run_date = args.date or today
    live = run_date == today and not args.skip_fetch
    sub_model = not args.no_sub_model

    if not live and args.run == runs.EVE:
        # A backdated night-before run is that one pass and nothing else.
        night_before(start, run_date, None, None, args.cache, live=False, sub_model=sub_model, track=False,
                     train_through=args.train_through)
        return 0

    raw, snapshot, topped, snapshot_name, tip = None, None, {}, "", None
    if live:
        season = sources.season_of(run_date)
        sources.refresh_current_season(args.cache, season)
        raw = sources.load_release(args.cache, season)
        topped = sources.top_up(raw, run_date)
        print(f"   ESPN top-up: {topped}")
        tip = first_tip(raw, run_date)
    run = args.run or (runs.label(start.et, run_date, tip) if live else runs.PM)
    late = "" if start.delay_minutes is None else f", {start.delay_minutes / 60:.1f} h after its cron"
    print(f"== NBA daily: {run_date} ({runs.LABEL[run]} run, {'live' if live else 'backdated'}{late})")

    if live:
        print("== Injury snapshot")
        snapshot = sources.espn_injuries()
        if snapshot is not None:
            sources.save_snapshot(snapshot, run_date, run)
            snapshot_name = tracker.save_snapshot(snapshot, start)
            print(f"   {sum(len(v) for v in snapshot['teams'].values())} players listed on {len(snapshot['teams'])} teams")

    print("== Building state (features, Elo replay, forest)")
    state = build_state(run_date, run, live=live, cache=args.cache, raw=raw, snapshot=snapshot,
                        train_through=args.train_through, topped=topped)
    if tip is None and len(state.today()):
        tip = state.today()["tip"].min()

    print("== Grading")
    graded = grade.grade_all(state.spine, run_date)
    ledger = grade.ledger_summary(run_date)
    if len(graded):
        print(f"   graded {len(graded)} games ({int(graded['pick_correct'].astype(bool).sum())} picks correct)")
    print(f"   ledger: {ledger.get('graded', 0)} games, accuracy {ledger.get('accuracy', '—')}")

    print("== Predicting slate")
    after = start.et if live and run == runs.PM else None
    fresh = predict.build_slate(state, after=after)
    slate = predict.persist_slate(fresh, run_date, run)
    print(f"   {len(slate)} games, model: {'forest' if state.use_forest else 'elo'}")
    for m in slate.itertuples(index=False):
        mk = "" if m.market_line != m.market_line else f"  market {m.market_line:+.1f} ({m.market_p_home:.2f})"
        print(f"   {m.tip_et}  {m.away_abbr} @ {m.home_abbr}  p_home {m.p_home:.2f}  pick {m.pick}"
              f"  line {m.model_line:+.1f}{mk}  [{m.model}]")

    print("== Tracker")
    extra = stars.run(state, args.cache, snapshot) if sub_model and len(fresh) else {}
    if live:
        tracker.seed_from_slates(before=run_date)
        tracker.record_picks(start, run, fresh, extra.get("p_sub"), snapshot_name)
        tracker.record_stars(start, run, run_date, extra.get("stars"), fresh)
        new = tracker.grade(state.spine, run_date)
        tracker.update_feed(state, run_date)
        scored = tracker.grade_stars(extra.get("table"), run_date)
        print(f"   {len(fresh)} picks recorded; {len(new)} games and {len(scored)} star rows graded")

    print("== Season Monte Carlo")
    futures = simulate.simulate_season(state, n_sims=args.season_sims)
    if futures:
        top = futures["teams"][0]
        print(f"   {futures['remaining_games']} games left; favourite {top['team']} {100 * top['p_title']:.0f}%")
    cup_odds = cup.simulate_state(state, slate, n_sims=args.season_sims)
    if cup_odds and cup_odds["live"]:
        top = cup_odds["teams"][0]
        print(f"   NBA Cup ({cup_odds['next_round']} next): {top['team']} {100 * top['p_title']:.0f}%")

    # --- the email: once a day, from the right run --------------------------
    out = EMAIL_REPORTS_DIR / run_date
    out.mkdir(parents=True, exist_ok=True)
    path = out / "update.html"
    sent = {}
    if (EMAIL_REPORTS_DIR / "sent.json").exists():
        sent = json.loads((EMAIL_REPORTS_DIR / "sent.json").read_text())
    decision = runs.email_decision(run, start.et, tip, len(slate), f"update:{run_date}" in sent, path.exists())
    if args.force_email and len(slate):
        decision = {"send": True, "source": "this run", "store": True, "reason": "forced"}
    if live:
        tracker.record_run(start, run_date, run, fresh, state.injury_source, len(extra.get("p_sub", {})),
                           "send" if decision["send"] else decision["reason"])

    print("== Exporting site JSON")
    recent = grade.recent_grades(run_date, days=7)
    track = tracker.payload(run_date)
    run_info = {"started_utc": start.utc.strftime("%Y-%m-%dT%H:%M:%SZ"), "label": run, "event": start.event,
                "cron": start.cron, "delay_min": start.delay_minutes, "live": live,
                "scheduled_utc": start.scheduled.strftime("%Y-%m-%dT%H:%M:%SZ") if start.scheduled else None}
    payload = export_site.export(state, slate, futures, cup_odds, ledger, graded, recent, tracker=track,
                                 run_info=run_info)

    print("== Rendering update email")
    if decision["store"] or not path.exists():
        path.write_text(emails.update_html(run_date, payload, slate, recent, ledger, futures, cup_odds),
                        encoding="utf-8")
    print(f"   email: {'send' if decision['send'] else 'hold'} ({decision['reason']})")

    from data_jobs.email_archive import publish
    from data_jobs.email_ledger import plan
    entries = {"update": {
        "path": str(path.relative_to(REPO_ROOT)),
        "subject": f"🏀 NBA Update — {run_date} ({len(slate)} game{'s' if len(slate) != 1 else ''})",
        "date": run_date}}
    entries = publish("nba", entries)            # archive (and stamp the footer) before the ledger hashes it
    entries = plan(entries, EMAIL_REPORTS_DIR / "sent.json")
    entries["update"]["send"] = bool(decision["send"] and entries["update"]["send"]) or bool(
        args.force_email and len(slate))
    entries["update"]["reason"] = decision["reason"]
    manifest = {"date": run_date, "run": run, "started_utc": run_info["started_utc"], "emails": entries}
    (EMAIL_REPORTS_DIR / "manifest_latest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"manifest: {json.dumps(manifest)}")

    if live and runs.makes_eve_picks(start.et):
        try:
            night_before(start, runs.tomorrow(run_date), raw, snapshot, args.cache, live=True,
                         snapshot_name=snapshot_name, sub_model=sub_model)
        except Exception as exc:  # noqa: BLE001 - today's outputs are written; tomorrow's picks are a tracked extra
            print(f"   ! night-before pass failed ({type(exc).__name__}: {exc})")
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

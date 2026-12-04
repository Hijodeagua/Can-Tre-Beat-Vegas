"""NBA daily pipeline orchestrator: the NBA sibling of `NFL/daily/run.py`.

    python -m nba.daily.run [--date YYYY-MM-DD] [--run am|pm] [--skip-fetch]
                            [--season-sims N] [--force-email]

For a run dated D (default: today in US/Eastern):

1. Load the SportsDataverse release files; a live run tops them up from
   ESPN's public feeds (scores, box scores, tonight's schedule) and saves
   an injury snapshot.
2. Blank everything dated on or after D, rebuild the features and the
   Elo replay, and refit the 43-feature forest on every finished game
   since 2022-23. If box scores or injury information are stale the
   forest is off for the run and picks are plain Elo.
3. Grade every persisted slate row whose final has landed (idempotent by
   game id).
4. Predict tonight's games and persist the slate. Two runs a day: the
   afternoon run re-predicts games that have not tipped and keeps the
   morning pick beside each.
5. Monte Carlo the rest of the season, and the NBA Cup while it is live.
6. Write the site JSON (latest + history snapshot).
7. Render the update email. Rendered every run, marked sendable only on
   the afternoon run; the shared send ledger keeps reruns from
   double-sending.

A backdated `--date` skips step 1's live fetches and reproduces what
that day's run would have produced.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from nba.daily import cup, emails, export_site, grade, predict, simulate, sources
from nba.daily.config import CACHE, EMAIL_REPORTS_DIR, EMAIL_RUN, PM_FROM_UTC_HOUR, REPO_ROOT, SEASON_SIMS
from nba.daily.state import build_state


def eastern_today() -> str:
    return datetime.now(ZoneInfo("America/New_York")).date().isoformat()


def default_run() -> str:
    return "pm" if datetime.now(timezone.utc).hour >= PM_FROM_UTC_HOUR else "am"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=None, help="Run date D (ET). Default: today.")
    parser.add_argument("--run", choices=["am", "pm"], default=None,
                        help="morning or afternoon run (default: by the clock; pm for a backdated run)")
    parser.add_argument("--skip-fetch", action="store_true", help="use only what is on disk")
    parser.add_argument("--season-sims", type=int, default=SEASON_SIMS)
    parser.add_argument("--force-email", action="store_true", help="mark the email sendable on a morning run too")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--train-through", type=int, default=None,
                        help="cap the training seasons (end year); the backtest used 2025")
    args = parser.parse_args(argv)
    today = eastern_today()
    run_date = args.date or today
    live = run_date == today and not args.skip_fetch
    run = args.run or (default_run() if live else "pm")
    print(f"== NBA daily: {run_date} ({run} run, {'live' if live else 'backdated'})")

    snapshot = None
    if live:
        sources.refresh_current_season(args.cache, sources.season_of(run_date))
        print("== Injury snapshot")
        snapshot = sources.espn_injuries()
        if snapshot is not None:
            sources.save_snapshot(snapshot, run_date, run)
            print(f"   {sum(len(v) for v in snapshot['teams'].values())} players listed on {len(snapshot['teams'])} teams")

    print("== Building state (features, Elo replay, forest)")
    state = build_state(run_date, run, live=live, cache=args.cache, snapshot=snapshot,
                        train_through=args.train_through)

    print("== Grading")
    graded = grade.grade_all(state.spine, run_date)
    ledger = grade.ledger_summary(run_date)
    if len(graded):
        print(f"   graded {len(graded)} games ({int(graded['pick_correct'].astype(bool).sum())} picks correct)")
    print(f"   ledger: {ledger.get('graded', 0)} games, accuracy {ledger.get('accuracy', '—')}")

    print("== Predicting slate")
    after = predict.eastern_now() if live and run == "pm" else None
    slate = predict.persist_slate(predict.build_slate(state, after=after), run_date, run)
    print(f"   {len(slate)} games, model: {'forest' if state.use_forest else 'elo'}")
    for m in slate.itertuples(index=False):
        mk = "" if m.market_line != m.market_line else f"  market {m.market_line:+.1f} ({m.market_p_home:.2f})"
        print(f"   {m.tip_et}  {m.away_abbr} @ {m.home_abbr}  p_home {m.p_home:.2f}  pick {m.pick}"
              f"  line {m.model_line:+.1f}{mk}  [{m.model}]")

    print("== Season Monte Carlo")
    futures = simulate.simulate_season(state, n_sims=args.season_sims)
    if futures:
        top = futures["teams"][0]
        print(f"   {futures['remaining_games']} games left; favourite {top['team']} {100 * top['p_title']:.0f}%")
    cup_odds = cup.simulate_state(state, slate, n_sims=args.season_sims)
    if cup_odds and cup_odds["live"]:
        top = cup_odds["teams"][0]
        print(f"   NBA Cup ({cup_odds['next_round']} next): {top['team']} {100 * top['p_title']:.0f}%")

    print("== Exporting site JSON")
    recent = grade.recent_grades(run_date, days=7)
    payload = export_site.export(state, slate, futures, cup_odds, ledger, graded, recent)

    print("== Rendering update email")
    html = emails.update_html(run_date, payload, slate, recent, ledger, futures, cup_odds)
    out = EMAIL_REPORTS_DIR / run_date
    out.mkdir(parents=True, exist_ok=True)
    (out / "update.html").write_text(html, encoding="utf-8")

    from data_jobs.email_archive import publish
    from data_jobs.email_ledger import plan
    entries = {"update": {
        "path": str((out / "update.html").relative_to(REPO_ROOT)),
        "subject": f"🏀 NBA Update — {run_date} ({len(slate)} game{'s' if len(slate) != 1 else ''})",
        "date": run_date}}
    entries = publish("nba", entries)            # archive (and stamp the footer) before the ledger hashes it
    entries = plan(entries, EMAIL_REPORTS_DIR / "sent.json")
    if not (run == EMAIL_RUN or args.force_email) or slate.empty:
        entries["update"]["send"] = False
    manifest = {"date": run_date, "run": run, "emails": entries}
    (EMAIL_REPORTS_DIR / "manifest_latest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"manifest: {json.dumps(manifest)}")
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

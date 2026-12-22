"""Club-soccer daily pipeline orchestrator.

    python -m soccer.clubs.daily.run [--date YYYY-MM-DD] [--skip-fetch]
                                     [--season-sims N]

For a run dated D (default: today, UTC — a 10:00 UTC run grades the prior
evening's European slate in full):

1. Refresh results.csv (league fixtures + finals) and uefa_results.csv
   from openfootball, with finals overlaid from Understat (top flights),
   football-data.co.uk and ESPN (top flights + Championship) —
   best-effort; committed data carries a failed fetch.
2. Rebuild the glued Elo state (leagues + UEFA cross-league matches) and
   refit the outcome + score models from it.
3. Grade every previously persisted slate row whose result has now landed;
   append to the running ledger.
4. Predict the slate for [D, D+2) and persist it for future grading.
5. Monte Carlo the rest of each league season (title / UCL / UEL /
   relegation / expected finish), then the MLS forecast (Supporters'
   Shield, conference seeding, the MLS Cup bracket) off a schedule
   reconstructed from the league's format.
6. Write the site JSON (latest + history snapshot) and refresh the
   portable ratings artifact.
7. Render the update email HTML + manifest. The email is written every
   run but only marked sendable on EMAIL_WEEKDAYS (twice a week); the
   workflow reads the manifest and the send ledger keeps reruns from
   double-sending, exactly like the MLB pipeline.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date

from soccer.clubs.daily import emails, export_site, grade, predict, simulate, trends
from soccer.clubs.daily.config import (
    EMAIL_FIXTURE_DAYS,
    EMAIL_REPORTS_DIR,
    EMAIL_WEEKDAYS,
    SEASON_SIMS,
)
from soccer.clubs.daily.config import MLS_SIMS, UCL_SIMS
from soccer.clubs.daily.state import build_state, feed_status, results_status
from soccer.clubs.data import mls as mls_struct
from soccer.clubs.data.leagues import TIER1, current_season_for
from soccer.clubs.model import mls_forecast as mls_predict
from soccer.clubs.model import ucl_forecast as ucl_predict


def refresh_data() -> None:
    """Run the fetchers as subprocesses so their exit codes can't kill the
    run — the committed CSVs are the fallback.

    Order matters. The secondary results sources (Understat via fetch_xg,
    football-data.co.uk via fd_results, ESPN via espn_results) refresh
    first so
    fetch_results can overlay their finals onto the openfootball fixture
    list it rewrites results.csv from. fetch_mls MUST run after
    fetch_results: the latter owns results.csv outright and would drop
    MLS's rows if it ran second. results_overlay then runs once more on
    the committed file, which is what carries the day's finals when the
    openfootball fetch itself fails. fetch_shots goes last because it
    snaps its rows onto results.csv finals."""
    for mod in (
        "soccer.clubs.data.fetch_xg",
        "soccer.clubs.data.fd_results",
        "soccer.clubs.data.espn_results",
        "soccer.clubs.data.fetch_results",
        "soccer.clubs.data.fetch_uefa",
        # This season's Champions League fixtures and results. Its own
        # file, read only by the UCL forecast, so its place in the order
        # does not matter to the league data.
        "soccer.clubs.data.fetch_ucl",
        "soccer.clubs.data.fetch_mls",
        "soccer.clubs.data.results_overlay",
        "soccer.clubs.data.fetch_shots",
        # xG, npxG, xPts and PPDA since Understat went down; also snaps onto results.csv finals.
        "soccer.clubs.data.pitch_xg",
    ):
        proc = subprocess.run([sys.executable, "-m", mod], check=False)
        if proc.returncode != 0:
            print(f"! {mod} failed (exit {proc.returncode}); using committed data")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=date.today().isoformat())
    parser.add_argument("--skip-fetch", action="store_true")
    parser.add_argument("--season-sims", type=int, default=SEASON_SIMS)
    parser.add_argument("--mls-sims", type=int, default=MLS_SIMS)
    parser.add_argument("--ucl-sims", type=int, default=UCL_SIMS)
    parser.add_argument("--force-email", action="store_true",
                        help="mark the update email sendable regardless of weekday")
    args = parser.parse_args()
    run_date = args.date

    if not args.skip_fetch:
        print("== Refreshing upstream data")
        refresh_data()

    print("== Building Elo state (glued replay + outcome/score fits)")
    state = build_state()

    # One line per form feed. A STALE feed is not an error: its staleness
    # guard already zeroes the feature and the slate runs on what is
    # current. It is the thing to notice in the log, though.
    print("== Feed freshness")
    feeds = feed_status(run_date, state.results)
    from common.freshness import gate
    for report in feeds.values():
        gate(report)

    # Results freshness per league: which leagues' finals have stopped
    # arriving. Exported to the site, printed on the email, and read back
    # by freshness_check.py to fail the workflow after the commit + send.
    print("== Results freshness")
    results_fresh = results_status(state.results, run_date)
    for key, e in results_fresh["leagues"].items():
        flag = "STALE" if e["stale"] else "ok"
        print(f"   {e['name']:<20} newest {e['newest_played'] or '-'}  "
              f"overdue {e['overdue']:>3}  {flag}" + (f"  {e['reason']}" if e["stale"] else ""))
    if results_fresh["stale_leagues"]:
        print(f"   ! stale results: {', '.join(results_fresh['stale_leagues'])}")

    print("== Grading")
    graded = grade.grade_all(state.results, run_date)
    ledger = grade.ledger_summary(run_date)
    if len(graded):
        correct = int(graded["pick_correct"].sum())
        print(f"   graded {len(graded)} matches ({correct} picks correct)")
    print(f"   ledger: {ledger.get('graded', 0)} matches, "
          f"accuracy {ledger.get('accuracy', '—')}")

    print("== Predicting slate")
    slate = predict.build_slate(state, run_date)
    predict.persist_slate(slate, run_date)
    print(f"   {len(slate)} fixtures in window")
    for _, m in slate.iterrows():
        print(f"   {m['date']} {m['league']:>10}  {m['home_team']} v {m['away_team']}"
              f"  H {m['p_H']:.2f} D {m['p_D']:.2f} A {m['p_A']:.2f}"
              f"  pick {m['pick']}  ({m['score_home']}-{m['score_away']})")

    # Futures cover the top flights; second divisions are ratings + slate
    # only for now (Championship promotion odds are one config flip away).
    # MLS falls out of this loop on its own — its source is a
    # completed-match log with no upcoming-fixture rows, so
    # simulate_league() finds nothing to simulate — and is picked up
    # below by its own forecast, which reconstructs the remaining
    # schedule from the league's format instead of reading fixtures.
    print("== Futures Monte Carlo")
    futures = {}
    for league in TIER1:
        season = current_season_for(league, run_date)
        sim = simulate.simulate_league(state, league, season,
                                       n_sims=args.season_sims, as_of=run_date)
        if sim is None:
            status = "mls_forecast" if league == "mls" else "no_fixtures"
            note = ("simulated separately — see the mls_forecast block"
                    if status == "mls_forecast"
                    else f"no {season} fixtures upstream yet")
            print(f"   {league}: {note} — skipped here")
            futures[league] = {"season": season, "status": status}
            continue
        futures[league] = sim
        top = sim["clubs"][0]
        print(f"   {league}: {sim['remaining_matches']} matches left; "
              f"title favorite {top['team']} {top['p_title']:.0%}")

    # MLS: Supporters' Shield, conference seeding and the MLS Cup bracket.
    # Its own block rather than a `futures` entry because the questions
    # are different ones — there is no relegation, "top 4" is not a
    # European place, and most of the interest is in a playoff bracket the
    # European leagues do not have.
    print("== MLS forecast (Shield / playoffs / MLS Cup)")
    mls_forecast = None
    mls_season = current_season_for("mls", run_date)
    problems = mls_struct.verify_structure(state.results, mls_season)
    if problems:
        # A format change (an expansion club, a longer season) makes the
        # reconstructed schedule wrong rather than merely stale, so the
        # run reports it and publishes nothing instead of publishing odds
        # built on a schedule that cannot happen.
        print(f"   {mls_season}: season structure check failed — no forecast published")
        for p in problems:
            print(f"     - {p}")
        mls_forecast = {"season": mls_season, "status": "structure_mismatch",
                        "problems": problems}
    else:
        mls_forecast = mls_predict.forecast(
            state.results, mls_season, engine=state.engines["mls"],
            score_params=state.score_params, history=state.history,
            n_sims=args.mls_sims)
        top = mls_forecast["clubs"][0]
        shield = max(mls_forecast["clubs"], key=lambda c: c["p_shield"])
        print(f"   {mls_season}: {mls_forecast['remaining_matches']} matches left; "
              f"Shield favorite {shield['team']} {shield['p_shield']:.0%}; "
              f"MLS Cup favorite {top['team']} {top['p_cup']:.0%}")

    # Champions League: league-phase finish and the knockout bracket.
    # Best-effort — it reads a fixture file the league pipeline does not
    # depend on, so a problem with it must not cost the day's league run.
    print("== Champions League forecast")
    ucl_forecast = None
    try:
        ucl_forecast = ucl_predict.forecast(
            ucl_predict.load_fixtures(), state.engines, state.history,
            state.score_params, n_sims=args.ucl_sims)
    except Exception as exc:  # noqa: BLE001 - reported, never fatal
        print(f"   ! Champions League forecast failed ({exc}); none published")
    if ucl_forecast and ucl_forecast.get("status"):
        print(f"   no forecast published: {ucl_forecast['status']}")
        for p in ucl_forecast.get("problems", []):
            print(f"     - {p}")
    elif ucl_forecast:
        top = ucl_forecast["clubs"][0]
        print(f"   {ucl_forecast['season']}: {ucl_forecast['remaining_matches']} "
              f"league-phase matches left; favorite {top['team']} "
              f"{top['p_title']:.0%}")

    print("== Exporting site JSON + ratings artifact")
    export_site.export(state, run_date, slate, futures, ledger, graded,
                       feeds=feeds, mls_forecast=mls_forecast,
                       ucl_forecast=ucl_forecast,
                       results_freshness=results_fresh)
    from soccer.clubs.model import export_ratings
    export_ratings.export()

    print("== Rendering update email")
    week_slate = predict.build_slate(state, run_date,
                                     window_days=EMAIL_FIXTURE_DAYS)
    recent = grade.recent_grades(run_date, days=7)
    # The week's fixtures measured against the same clubs' own history —
    # the email's answer to "why does the slate look like this".
    week_season = current_season_for("epl", run_date)
    trend = trends.week_trends(week_slate, week_season, matches=state.adv_matches)
    html = emails.update_html(run_date, week_slate, recent, ledger, futures,
                              mls_forecast=mls_forecast, trend=trend,
                              freshness=results_fresh)
    out = EMAIL_REPORTS_DIR / run_date
    out.mkdir(parents=True, exist_ok=True)
    (out / "update.html").write_text(html, encoding="utf-8")

    from data_jobs.email_ledger import plan
    email_entries = {
        "update": {
            "path": str((out / "update.html").relative_to(EMAIL_REPORTS_DIR.parent.parent)),
            "subject": f"⚽ Soccer Update — {run_date} "
                       f"({len(week_slate)} fixtures this week)",
            "date": run_date,
        }
    }
    from data_jobs.email_archive import publish
    # Archive (and stamp the permalink footer) before the ledger hashes it.
    email_entries = publish("soccer", email_entries)
    email_entries = plan(email_entries, EMAIL_REPORTS_DIR / "sent.json")
    email_day = date.fromisoformat(run_date).weekday() in EMAIL_WEEKDAYS
    if not (email_day or args.force_email):
        email_entries["update"]["send"] = False
    manifest = {"date": run_date, "emails": email_entries}
    (EMAIL_REPORTS_DIR / "manifest_latest.json").write_text(
        json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"manifest: {json.dumps(manifest)}")
    print("Done.")


if __name__ == "__main__":
    main()

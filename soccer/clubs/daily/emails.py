"""HTML renderer for the twice-weekly soccer update email.

One email, three sections, mirroring the MLB renderers' email-client-safe
style (table markup, inline styles only):

1. Games this week — every fixture in the next EMAIL_FIXTURE_DAYS days
   with W/D/L probabilities, the model pick, and the likeliest scoreline
   consistent with that pick (see scoring.representative_score — an
   unconditional modal score printed 1-1 for two thirds of the slate and
   contradicted the pick on most of those rows).
2. Past week + rolling tracker — graded results from the trailing seven
   days plus 7d/30d/season accuracy and log loss.
3. Final-table forecast — per top flight, the Monte Carlo's expected
   finish with Title / UCL / UEL / Relegation probabilities.
"""

from __future__ import annotations

import pandas as pd

from soccer.clubs.data.leagues import LEAGUES

STYLE_TABLE = (
    "border-collapse:collapse;width:100%;max-width:680px;"
    "font-family:Arial,Helvetica,sans-serif;font-size:13px;"
)
STYLE_TH = (
    "text-align:left;padding:5px 8px;border-bottom:2px solid #333;"
    "background:#f4f4f4;white-space:nowrap;"
)
STYLE_TD = "padding:5px 8px;border-bottom:1px solid #ddd;white-space:nowrap;"
STYLE_H3 = "margin:18px 0 4px 0;"


def _league_name(key: str) -> str:
    lg = LEAGUES.get(key)
    return lg.name if lg else key


STYLE_WARN = (
    "background:#fff4e5;border:1px solid #f0a000;border-radius:4px;"
    "padding:8px 10px;margin:10px 0;font-size:13px;color:#5a3b00;"
)


def _stale_set(freshness: dict | None) -> set[str]:
    return set((freshness or {}).get("stale_leagues") or [])


def _league_heading(key: str, freshness: dict | None) -> str:
    """League name, with a loud STALE tag when its results have stopped
    arriving so a reader never takes a frozen table for a current one."""
    name = _league_name(key)
    if key in _stale_set(freshness):
        e = (freshness or {}).get("leagues", {}).get(key, {})
        return (f"{name} <span style='color:#b00;font-weight:normal;font-size:12px;'>"
                f"&#9888; STALE &mdash; no results since {e.get('newest_played') or '?'}</span>")
    return name


def _freshness_section(freshness: dict | None) -> str:
    """Data as-of line plus a warning box per stale league. Sits at the
    top of the email: the six-week stall of autumn 2026 went unnoticed
    partly because nothing on the page said how old the numbers were."""
    if not freshness or not freshness.get("leagues"):
        return ""
    leagues = freshness["leagues"]
    parts = []
    bits = []
    for key, e in leagues.items():
        if e.get("reason") in ("no_fixtures", "no_fixture_list") and not e.get("newest_played"):
            continue
        tag = " <b style='color:#b00;'>STALE</b>" if e.get("stale") else ""
        bits.append(f"{e.get('name', key)} {e.get('newest_played') or '&mdash;'}{tag}")
    parts.append(
        f"<p style='color:#666;font-size:12px;margin:4px 0 0 0;'>"
        f"<b>Results as of {freshness.get('as_of') or '&mdash;'}</b> (newest final per league: "
        + " &middot; ".join(bits) + ").</p>"
    )
    for key in freshness.get("stale_leagues") or []:
        e = leagues.get(key, {})
        parts.append(
            f"<div style='{STYLE_WARN}'>&#9888; <b>{e.get('name', key)} results are stale.</b> "
            f"{e.get('reason') or ''} The {e.get('name', key)} ratings, grades and forecasts "
            f"below stop at that date and should not be read as current.</div>"
        )
    return "".join(parts)


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%" if x >= 0.005 else "<1%"


def _wrap(title: str, subtitle: str, body: str) -> str:
    return (
        f'<div style="font-family:Arial,Helvetica,sans-serif;color:#222;">'
        f"<h2 style=\"margin-bottom:2px;\">{title}</h2>"
        f'<p style="margin-top:0;color:#666;font-size:13px;">{subtitle}</p>'
        f"{body}"
        f'<p style="color:#999;font-size:11px;margin-top:24px;">'
        f"Glued club Elo (top-5 leagues + UEFA cross-play) with a "
        f"squad-economics outcome model &middot; Can Tre Beat Vegas &middot; "
        f'<a href="https://whosyurgoat.app/vegas/soccer">whosyurgoat.app/vegas/soccer</a></p>'
        f"</div>"
    )


def _table(headers: list[str], rows: list[str]) -> str:
    head = "".join(f"<th style='{STYLE_TH}'>{h}</th>" for h in headers)
    return (
        f"<table style='{STYLE_TABLE}'><tr>{head}</tr>{''.join(rows)}</table>"
    )


def _score_odds(match) -> str:
    """The projected scoreline's own probability, greyed out next to it.
    Worth the pixels because it is small — the likeliest exact score in
    soccer is usually a ~10% shot — and printing a bare scoreline without
    it invites reading a projection as a prediction."""
    p = match.get("score_prob")
    if p is None or pd.isna(p):
        return ""
    return (f" <span style='color:#999;'>({_pct(float(p))})</span>")


def _fixtures_section(fixtures: pd.DataFrame, freshness: dict | None = None) -> str:
    if fixtures.empty:
        return "<p>No league fixtures in the coming week.</p>"
    parts = []
    for league, sub in fixtures.groupby("league", sort=False):
        rows = []
        for _, m in sub.iterrows():
            pick_team = {
                "H": m["home_team"], "A": m["away_team"], "D": "Draw",
            }[m["pick"]]
            rows.append(
                f"<tr><td style='{STYLE_TD}'>{m['date']}</td>"
                f"<td style='{STYLE_TD}'><b>{m['home_team']}</b> v {m['away_team']}</td>"
                f"<td style='{STYLE_TD}'>{_pct(m['p_H'])} / {_pct(m['p_D'])} / {_pct(m['p_A'])}</td>"
                f"<td style='{STYLE_TD}'><b>{pick_team}</b></td>"
                f"<td style='{STYLE_TD}'>{int(m['score_home'])}&ndash;{int(m['score_away'])}"
                f"{_score_odds(m)}</td></tr>"
            )
        parts.append(
            f"<h3 style='{STYLE_H3}'>{_league_heading(league, freshness)}</h3>"
            + _table(["Date", "Match", "H / D / A", "Pick", "Proj score"], rows)
        )
    return "".join(parts)


def _record_row(label: str, stats: dict) -> str:
    if not stats or not stats.get("graded"):
        return (
            f"<tr><td style='{STYLE_TD}'>{label}</td>"
            f"<td style='{STYLE_TD}'>0</td><td style='{STYLE_TD}'>&mdash;</td>"
            f"<td style='{STYLE_TD}'>&mdash;</td></tr>"
        )
    return (
        f"<tr><td style='{STYLE_TD}'>{label}</td>"
        f"<td style='{STYLE_TD}'>{stats['graded']}</td>"
        f"<td style='{STYLE_TD}'>{100 * stats['accuracy']:.1f}%</td>"
        f"<td style='{STYLE_TD}'>{stats['log_loss']:.4f}</td></tr>"
    )


def _performance_section(recent: pd.DataFrame, ledger: dict) -> str:
    parts = []

    rolling = ledger.get("rolling", {})
    tracker_rows = [
        _record_row("Last 7 days", rolling.get("7d", {})),
        _record_row("Last 30 days", rolling.get("30d", {})),
        _record_row("Season to date", ledger),
    ]
    parts.append(
        f"<h3 style='{STYLE_H3}'>Rolling tracker</h3>"
        + _table(["Window", "Graded", "Pick accuracy", "Log loss"], tracker_rows)
    )

    by_league = ledger.get("by_league", {})
    if by_league:
        league_rows = [
            _record_row(_league_name(lg), stats)
            for lg, stats in sorted(by_league.items())
        ]
        parts.append(
            f"<h3 style='{STYLE_H3}'>Season record by league</h3>"
            + _table(["League", "Graded", "Pick accuracy", "Log loss"], league_rows)
        )

    if recent.empty:
        parts.append("<p>No matches graded in the past week.</p>")
    else:
        rows = []
        for _, g in recent.iterrows():
            mark = "&#9989;" if g["pick_correct"] else "&#10060;"
            rows.append(
                f"<tr><td style='{STYLE_TD}'>{mark}</td>"
                f"<td style='{STYLE_TD}'>{g['date']}</td>"
                f"<td style='{STYLE_TD}'>{_league_name(g['league'])}</td>"
                f"<td style='{STYLE_TD}'>{g['home_team']} {int(g['home_score'])}&ndash;"
                f"{int(g['away_score'])} {g['away_team']}</td>"
                f"<td style='{STYLE_TD}'>{g['pick']}</td>"
                f"<td style='{STYLE_TD}'>{g['log_loss']:.2f}</td></tr>"
            )
        correct = int(recent["pick_correct"].sum())
        parts.append(
            f"<h3 style='{STYLE_H3}'>Past week: {correct}/{len(recent)} picks correct</h3>"
            + _table(["", "Date", "League", "Result", "Pick", "Log loss"], rows)
        )
    return "".join(parts)


def _forecast_section(futures: dict, freshness: dict | None = None) -> str:
    parts = []
    for league, sim in futures.items():
        name = _league_heading(league, freshness)
        if sim.get("status") == "mls_forecast":
            continue  # has its own section below, with its own questions
        if sim.get("status") == "no_fixtures" or not sim.get("clubs"):
            parts.append(
                f"<h3 style='{STYLE_H3}'>{name}</h3>"
                f"<p style='color:#666;font-size:12px;'>No {sim.get('season', '')} "
                f"fixtures published upstream yet.</p>"
            )
            continue
        rows = []
        for i, c in enumerate(sim["clubs"], start=1):
            rows.append(
                f"<tr><td style='{STYLE_TD}'>{i}</td>"
                f"<td style='{STYLE_TD}'><b>{c['team']}</b></td>"
                f"<td style='{STYLE_TD}'>{c['points']}</td>"
                f"<td style='{STYLE_TD}'>{c['exp_points']:.1f}</td>"
                f"<td style='{STYLE_TD}'>{c.get('exp_position', 0):.1f}</td>"
                f"<td style='{STYLE_TD}'><b>{_pct(c['p_title'])}</b></td>"
                f"<td style='{STYLE_TD}'>{_pct(c['p_top4'])}</td>"
                f"<td style='{STYLE_TD}'>{_pct(c.get('p_uel', 0.0))}</td>"
                f"<td style='{STYLE_TD}'>{_pct(c['p_relegation'])}</td></tr>"
            )
        leader = sim["clubs"][0]
        parts.append(
            f"<h3 style='{STYLE_H3}'>{name} &mdash; "
            f"{leader['team']} {_pct(leader['p_title'])} for the title</h3>"
            + _table(
                ["Proj", "Team", "Pts", "xPts", "xPos",
                 "Title", "UCL", "UEL", "Rel"],
                rows,
            )
        )
    sims = next((s.get("sims") for s in futures.values() if s.get("sims")), None)
    sims_txt = f"{sims:,} replays" if sims else "replays"
    parts.append(
        f"<p style='color:#666;font-size:12px;'>Rest-of-season Monte Carlo "
        f"({sims_txt} of the remaining fixtures with live in-sim Elo). "
        f"Proj = projected finish ordered by expected position; xPts / xPos = "
        f"expected points and position; UCL = top 4, UEL = 5th&ndash;6th, "
        f"Rel = bottom 3.</p>"
    )
    return "".join(parts)


def _trend_block(trend: dict | None) -> str:
    body = _trend_section(trend)
    if not body:
        return ""
    return ("<h2 style='font-size:16px;margin:28px 0 0 0;'>"
            "&#128202; This week against trend</h2>" + body)


def _trend_arrow(row: dict) -> str:
    """An arrow for the direction the number moved, plus a word for
    whether that is good — the two are not the same thing (conceding more
    xG is a bigger number and a worse side), and the word carries the
    meaning for anyone who cannot see the arrow.

    A move too small to show at the metric's own precision reads "level"
    rather than being handed an arrow: "+0.00 better" is a rounding
    artifact dressed up as a finding."""
    if row.get("level"):
        return "level"
    arrow = "&uarr;" if row["delta"] > 0 else "&darr;"
    return f"{arrow} {'better' if row['better'] else 'worse'}"


def _trend_num(value: float, row: dict, signed: bool = False) -> str:
    d = int(row.get("decimals", 2))
    return f"{value:+.{d}f}" if signed else f"{value:.{d}f}"


def _trend_section(trend: dict | None) -> str:
    """This week's fixtures measured against the same clubs' own history.

    Two tables: the slate as a whole per metric, then the individual
    club-metric pairs running furthest from their own norm. Both compare
    a club with itself — a league average would only ever report that
    good clubs are good.
    """
    if not trend or not trend.get("aggregate"):
        return ""
    agg_rows = []
    for a in trend["aggregate"]:
        agg_rows.append(
            f"<tr><td style='{STYLE_TD}'><b>{a['metric']}</b></td>"
            f"<td style='{STYLE_TD}'>{_trend_num(a['current'], a)}</td>"
            f"<td style='{STYLE_TD}'>{_trend_num(a['baseline'], a)}</td>"
            f"<td style='{STYLE_TD}'>{_trend_num(a['delta'], a, signed=True)}</td>"
            f"<td style='{STYLE_TD}'>{_trend_arrow(a)}</td></tr>"
        )
    mover_rows = []
    for m in trend["movers"]:
        mover_rows.append(
            f"<tr><td style='{STYLE_TD}'><b>{m['team']}</b></td>"
            f"<td style='{STYLE_TD}'>{m['metric']}</td>"
            f"<td style='{STYLE_TD}'>{_trend_num(m['current'], m)}</td>"
            f"<td style='{STYLE_TD}'>{_trend_num(m['baseline'], m)}</td>"
            f"<td style='{STYLE_TD}'>{_trend_arrow(m)}</td>"
            f"<td style='{STYLE_TD}'>{m['match']}</td></tr>"
        )
    return (
        f"<p style='color:#666;font-size:12px;'>"
        f"{trend['fixtures']} fixtures &middot; {trend['clubs']} clubs with enough "
        f"history to compare. Each club is measured against <b>its own</b> mean in "
        f"completed seasons before {trend['season']}, not against a league average.</p>"
        f"<h3 style='{STYLE_H3}'>The slate as a whole</h3>"
        + _table(["Metric", "This week", "Club norm", "Diff", "Direction"], agg_rows)
        + f"<h3 style='{STYLE_H3}'>Furthest from their own norm</h3>"
        + _table(["Club", "Metric", "Now", "Norm", "Direction", "Fixture"], mover_rows)
        + f"<p style='color:#666;font-size:12px;'>"
        f"&quot;Now&quot; is the exponentially weighted form the model actually used, "
        f"which early in a season still carries the back end of the last one. Rows are "
        f"ranked by how large the gap is relative to how much clubs differ on that "
        f"metric at all, so an xG swing and a PPDA swing are comparable. A club with "
        f"fewer than {trend['baseline']['min_matches']} prior-season matches has no "
        f"norm and is left out rather than compared against someone else&apos;s.</p>"
    )


def _mls_section(forecast: dict | None) -> str:
    """The MLS block: Supporters' Shield, playoff qualification and the
    MLS Cup bracket, conference by conference.

    Split East/West because that is how the league is actually read — a
    single 30-row table would sort Nashville above a Western club it
    cannot be seeded against. The Shield column is the one number that
    genuinely spans both.
    """
    if not forecast:
        return ""
    if forecast.get("status") or not forecast.get("clubs"):
        problems = forecast.get("problems") or []
        detail = f" ({problems[0]})" if problems else ""
        return (
            f"<p style='color:#666;font-size:12px;'>No MLS forecast this run: "
            f"the {forecast.get('season', '')} season no longer matches the "
            f"format the schedule is reconstructed from{detail}.</p>"
        )

    parts = []
    for conf in ("East", "West"):
        clubs = [c for c in forecast["clubs"] if c["conference"] == conf]
        clubs.sort(key=lambda c: c["exp_conf_seed"])
        rows = []
        for c in clubs:
            # A club that can no longer be caught or can no longer catch
            # up is still shown — the point of the table is the whole
            # conference, not just the bubble.
            star = "&#9733; " if c.get("tracked") else ""
            rows.append(
                f"<tr><td style='{STYLE_TD}'>{c['exp_conf_seed']:.1f}</td>"
                f"<td style='{STYLE_TD}'><b>{star}{c['team']}</b></td>"
                f"<td style='{STYLE_TD}'>{c['points']}</td>"
                f"<td style='{STYLE_TD}'>{c['exp_points']:.1f}</td>"
                f"<td style='{STYLE_TD}'>{_pct(c['p_playoffs'])}</td>"
                f"<td style='{STYLE_TD}'>{_pct(c['p_top_seed'])}</td>"
                f"<td style='{STYLE_TD}'>{_pct(c['p_conf_title'])}</td>"
                f"<td style='{STYLE_TD}'><b>{_pct(c['p_cup'])}</b></td>"
                f"<td style='{STYLE_TD}'>{_pct(c['p_shield'])}</td></tr>"
            )
        leader = max(clubs, key=lambda c: c["p_conf_title"])
        parts.append(
            f"<h3 style='{STYLE_H3}'>{conf}ern Conference &mdash; "
            f"{leader['team']} {_pct(leader['p_conf_title'])} to reach MLS Cup</h3>"
            + _table(
                ["Seed", "Team", "Pts", "xPts", "Playoffs", "1 seed",
                 "Conf", "Cup", "Shield"],
                rows,
            )
        )
    playoffs = forecast.get("playoffs") or {}
    if playoffs.get("conferences"):
        # The table is final, so the run-in paragraph below would be a
        # description of nothing: say what the odds now are instead.
        state = (f"{playoffs['champion']} won MLS Cup."
                 if playoffs.get("champion") else
                 f"{playoffs['matches_played']} playoff matches played.")
        parts.append(
            f"<p style='color:#666;font-size:12px;'>Regular season complete. "
            f"{state} Every playoff result already in is kept as it went and "
            f"only the matches still to come are simulated, "
            f"{forecast['sims']:,} times. Conf = reaching MLS Cup; Shield = "
            f"best record in the league. The results feed does not record "
            f"shootouts, so a drawn playoff match is resolved by who plays "
            f"next and is an even-odds open question until then."
            f"{' &#9733; = followed club.' if forecast.get('tracked') else ''}</p>"
        )
        return "".join(parts)
    sched = forecast["schedule"]
    parts.append(
        f"<p style='color:#666;font-size:12px;'>"
        f"{forecast['remaining_matches']} regular-season matches left, "
        f"replayed {forecast['sims']:,} times with live in-sim Elo, then the "
        f"full playoff bracket each time. Seed = expected conference finish; "
        f"1 seed = finishing top of the conference; Conf = reaching MLS Cup; "
        f"Shield = best record in the league. MLS publishes no machine-readable "
        f"fixture list, so the run-in is reconstructed from the league's format: "
        f"{sched['intra_conference']} conference fixtures are exact, and the "
        f"{sched['cross_conference']} cross-conference ones are known only as "
        f"per-club home/away counts, so every replay draws its own pairing of "
        f"them.</p>"
    )
    return "".join(parts)


def update_html(run_date: str, fixtures: pd.DataFrame, recent: pd.DataFrame,
                ledger: dict, futures: dict,
                mls_forecast: dict | None = None,
                trend: dict | None = None,
                freshness: dict | None = None) -> str:
    body = (
        _freshness_section(freshness)
        + "<h2 style='font-size:16px;margin:20px 0 0 0;'>&#128197; Games this week</h2>"
        + _fixtures_section(fixtures, freshness)
        + _trend_block(trend)
        + "<h2 style='font-size:16px;margin:28px 0 0 0;'>&#128200; Model performance</h2>"
        + _performance_section(recent, ledger)
        + "<h2 style='font-size:16px;margin:28px 0 0 0;'>&#128302; Final-table forecasts</h2>"
        + _forecast_section(futures, freshness)
    )
    mls_block = _mls_section(mls_forecast)
    if mls_block:
        body += ("<h2 style='font-size:16px;margin:28px 0 0 0;'>"
                 "&#127482;&#127480; MLS &mdash; Shield, playoffs and MLS Cup</h2>"
                 + mls_block)
    return _wrap(
        "Soccer Update",
        f"Run date {run_date} &middot; fixtures for the next 7 days, the past "
        f"week's grades, and rest-of-season forecasts for the top 5 leagues.",
        body,
    )

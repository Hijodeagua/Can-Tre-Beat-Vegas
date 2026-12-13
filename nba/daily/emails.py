"""The NBA update email: tonight's games, yesterday's results, the
running tracker, power ratings, the season forecast and, while it is
live, the NBA Cup. Same look as `NFL/daily/emails.py`."""

from __future__ import annotations

import pandas as pd

STYLE_TABLE = ("border-collapse:collapse;width:100%;max-width:760px;"
               "font-family:Arial,Helvetica,sans-serif;font-size:13px;")
STYLE_TH = ("text-align:left;padding:5px 8px;border-bottom:2px solid #333;"
            "background:#f4f4f4;white-space:nowrap;")
STYLE_TD = "padding:5px 8px;border-bottom:1px solid #ddd;white-space:nowrap;"
STYLE_WRAP = "padding:5px 8px;border-bottom:1px solid #ddd;"
STYLE_NOTE = "color:#666;font-size:12px;"
H2 = "font-size:16px;margin:28px 0 0 0;"


def _pct(x) -> str:
    if x is None or x != x:
        return "&mdash;"
    return f"{100 * x:.0f}%" if x >= 0.005 else "<1%"


def _num(x, d=3) -> str:
    return "&mdash;" if x is None or x != x else f"{x:.{d}f}"


def _line(home_margin, home: str, away: str) -> str:
    """A margin from the home side as a bettor reads it: 'BOS -4.5'."""
    if home_margin is None or home_margin != home_margin:
        return "&mdash;"
    m = float(home_margin)
    if abs(m) < 0.05:
        return "PK"
    return f"{home if m > 0 else away} -{abs(m):.1f}"


def _td(*cells, wrap: int | None = None) -> str:
    return "<tr>" + "".join(f"<td style='{STYLE_WRAP if i == wrap else STYLE_TD}'>{c}</td>"
                            for i, c in enumerate(cells)) + "</tr>"


def _table(headers: list[str], rows: list[str]) -> str:
    head = "".join(f"<th style='{STYLE_TH}'>{h}</th>" for h in headers)
    return f"<table style='{STYLE_TABLE}'><tr>{head}</tr>{''.join(rows)}</table>"


def _slate_section(slate: pd.DataFrame, payload: dict) -> str:
    if slate.empty:
        return "<p>No games tonight.</p>"
    rows = []
    for m in slate.itertuples(index=False):
        home_pick = m.pick == m.home_team
        pick = m.home_abbr if home_pick else m.away_abbr
        mk_p = m.market_p_home
        mk_pick = "&mdash;" if mk_p != mk_p else _pct(mk_p if home_pick else 1 - mk_p)
        stars = "; ".join(f"{a}: {s}" for a, s in ((m.away_abbr, m.away_star_status), (m.home_abbr, m.home_star_status))
                          if s and s != "No top player listed") or "none listed"
        cup = " &#127942;" if isinstance(m.cup_round, str) and m.cup_round else ""
        rows.append(_td(m.tip_et, f"{m.away_abbr} @ <b>{m.home_abbr}</b>{cup}", f"<b>{pick}</b>", _pct(m.pick_prob),
                        mk_pick, _line(m.model_line, m.home_abbr, m.away_abbr),
                        _line(m.market_line, m.home_abbr, m.away_abbr), stars, wrap=7))
    model = payload["model"]
    if model["on_slate"] == "forest":
        note = (f"Picks from the 43-feature forest, refitted this run on {model['train_games']:,} games; "
                f"injuries from the {model['injury_source']}.")
    else:
        note = f"<b>Picks are plain Elo today</b>: {model['fallback_reason']}."
    return (_table(["Tip (ET)", "Game", "Pick", "Win chance", "Market on the pick", "Model line", "Market line",
                    "Star status"], rows)
            + f"<p style='{STYLE_NOTE}'>{note} &#127942; = NBA Cup game. Star status is a placeholder: "
              f"each team's five highest-minute players who are listed Out, Doubtful or Questionable.</p>")


def _results_section(recent: pd.DataFrame, run_date: str) -> str:
    if recent.empty:
        return "<p>No graded games yet.</p>"
    last = recent[recent["date"] == recent["date"].max()]
    rows = []
    for m in last.itertuples(index=False):
        score = f"{m.away_abbr} {int(m.away_score)} &ndash; {m.home_abbr} {int(m.home_score)}"
        pick = m.home_abbr if m.pick == m.home_team else m.away_abbr
        mark = "&#9989;" if m.pick_correct else "&#10060;"
        rows.append(_td(score, f"{pick} ({_pct(m.pick_prob)})", mark, m.model,
                        _line(m.model_line, m.home_abbr, m.away_abbr),
                        f"{m.home_abbr if m.home_score > m.away_score else m.away_abbr} by "
                        f"{abs(int(m.home_score - m.away_score))}"))
    right = int(last["pick_correct"].astype(bool).sum())
    return (f"<p style='margin:6px 0;'>{last['date'].iloc[0]}: {right} of {len(last)} picks correct.</p>"
            + _table(["Final", "Pick", "", "Model", "Model line", "Result"], rows))


def _tracker_row(label: str, s: dict) -> str:
    if not s or not s.get("graded"):
        return _td(label, "0", *["&mdash;"] * 7)
    line = s.get("on_line_games", {})
    vs = s.get("vs_close", {})
    gap = (f"{vs['mean']:+.4f}" + (f" &plusmn; {vs['se']:.4f}" if vs.get("se") is not None else "")
           if vs.get("mean") is not None else "&mdash;")
    return _td(label, s["graded"], _pct(s["accuracy"]), _num(s["log_loss"]), _num(s["brier"]),
               f"{_pct(s['elo_accuracy'])} / {_num(s['elo_log_loss'])}",
               (f"{_pct(line['close_accuracy'])} / {_num(line['close_log_loss'])}" if line else "&mdash;"), gap)


def _tracker_section(ledger: dict) -> str:
    if not ledger.get("graded"):
        return "<p>The tracker starts with the first graded slate.</p>"
    rolling = ledger.get("rolling", {})
    rows = [_tracker_row("Last 7 days", rolling.get("7d", {})), _tracker_row("Last 30 days", rolling.get("30d", {})),
            _tracker_row("Since launch", ledger)]
    return (_table(["Window", "Games", "Model accuracy", "Model log loss", "Model Brier",
                    "Elo alone (acc / log loss)", "Closing line (acc / log loss)", "Model minus line"], rows)
            + f"<p style='{STYLE_NOTE}'>Lower log loss is better. The closing line is scored on the games "
              f"that have one ({ledger.get('with_line', 0)}), and the last column is the paired difference on "
              f"those games: positive means the line was better. Picks before 2026-12-04 were made after the "
              f"fact from backdated runs. Backtest on 1,511 games: model 0.590, Elo 0.610, closing line 0.557.</p>")


def _share(x: dict | None) -> str:
    if not x or x.get("share") is None:
        return "&mdash;"
    return f"{100 * x['share']:.1f}% <span style='color:#888;'>of {x['n']:,}</span>"


def _timing_section(t: dict | None) -> str:
    """The injury-timing tracker: every kind of pick graded on the same
    games, how accurate the live injury feed has been, the star play
    model's scorecard and where the switch rule stands."""
    if not t:
        return ""
    games, out = t.get("games") or {}, []
    if not games.get("graded"):
        out.append("<p>The timing tracker starts with the first game a tracked run predicted.</p>")
    else:
        rows = []
        for a in games["arms"]:
            if not a.get("games"):
                rows.append(_td(a["label"], "0", "&mdash;", "&mdash;", "&mdash;"))
                continue
            vs = a.get("vs_last")
            gap = "&mdash;" if not vs else (f"{vs['mean']:+.4f}"
                                            + (f" &plusmn; {vs['se']:.4f}" if vs.get("se") is not None else ""))
            rows.append(_td(a["label"], a["games"], _num(a["log_loss"], 4), _pct(a["accuracy"]), gap))
        came = ", ".join(f"{k} runs {v}" for k, v in (games.get("last_pick_came_from") or {}).items())
        out.append(_table(["Pick", "Games", "Log loss", "Accuracy", "Minus the last pick before tip"], rows)
                   + f"<p style='{STYLE_NOTE}'>{games['graded']} games graded since {games['first_date']}. Every "
                     f"arm is scored on the games it has a number for; the last column is the paired difference "
                     f"on the games it shares with the last pick before tip (positive = worse). The last pick came "
                     f"from: {came}; typically {games.get('median_minutes_to_tip', 0):.0f} minutes before tip. "
                     f"The sub-model reads no injury report for tonight's game. It is tracked, not shown as a "
                     f"pick.</p>")
    feed = t.get("feed") or []
    if feed:
        rows = [_td(f["when"], f["team_games"], _share(f["out_played"]), _share(f["rotation_sat_unlisted"]),
                    _share(f["top3_sat_unlisted"]), _share(f["official_agreement"])) for f in feed]
        base = {b["when"]: b for b in t.get("official_report_backtest") or []}
        hour = base.get("1 hour before tip")
        eve = base.get("10:00 PM ET the night before")
        bench = ""
        if hour and eve:
            bench = (f" For scale, the official report in the backtest: an hour before tip "
                     f"{100 * hour['out_played']:.2f}% / {100 * hour['rotation_sat_unlisted']:.1f}% / "
                     f"{100 * hour['top3_sat_unlisted']:.1f}%; at 10 PM the night before "
                     f"{100 * eve['out_played']:.2f}% / {100 * eve['rotation_sat_unlisted']:.1f}% / "
                     f"{100 * eve['top3_sat_unlisted']:.1f}%.")
        out.append("<p style='margin:14px 0 2px 0;'><b>How accurate the live injury feed has been</b></p>"
                   + _table(["Feed read", "Team games", "Listed Out who played", "Top-8 not ruled out who sat",
                             "Top-3 not ruled out who sat", "Agrees with the official report"], rows)
                   + f"<p style='{STYLE_NOTE}'>ESPN's feed as each run read it, against who played. \"Not ruled "
                     f"out\" = among a team's eight (or three) highest-minute players and not listed Out or "
                     f"Doubtful. The last column compares the feed with the official report at the same moment, "
                     f"once the report file has it.{bench}</p>")
    stars = t.get("stars") or {}
    if stars.get("graded"):
        night = stars["last_night"]
        arms = "; ".join(f"{a['label']} {a['log_loss']:.3f}" for a in stars["arms"])
        last = "; ".join(f"{a['label']} {a['log_loss']:.3f}" for a in night["arms"])
        out.append(f"<p style='{STYLE_NOTE}'><b>Star play model</b> (refitted every run on all games to date): "
                   f"{night['date']}: {night['played']} of {night['stars']} stars played; log loss {last}. "
                   f"Since {stars['first_date']} ({stars['graded']:,} star rows): {arms}. Blend weight on the "
                   f"report-based model: {100 * stars['blend_weight_on_report']:.0f}%.</p>")
    switch = t.get("switch") or {}
    if switch.get("ready"):
        out.append(f"<p style='{STYLE_NOTE}'><b>{switch['text']}</b></p>")
    runs = t.get("runs") or {}
    if runs.get("scheduled_runs"):
        out.append(f"<p style='{STYLE_NOTE}'>Scheduled runs logged: {runs['scheduled_runs']}, started a median "
                   f"{runs['median_delay_min'] / 60:.1f} hours after their cron time (longest "
                   f"{runs['max_delay_min'] / 60:.1f}).</p>")
    return "".join(out)


def _ratings_section(ratings: list[dict]) -> str:
    rows = [_td(r["rank"], f"<b>{r['team']}</b>", f"{r['wins']}-{r['losses']}", f"{r['elo']:.0f}",
                f"{r['elo_change_7d']:+.0f}") for r in ratings]
    return _table(["#", "Team", "Record", "Elo", "7-day change"], rows)


def _forecast_section(futures: dict | None) -> str:
    if not futures or not futures.get("teams"):
        return "<p>No games left to simulate.</p>"
    out = []
    for conf in ("East", "West"):
        teams = sorted([t for t in futures["teams"] if t["conference"] == conf], key=lambda t: -t["exp_wins"])
        rows = [_td(f"<b>{t['team']}</b>", f"{t['wins']}-{t['losses']}", f"{t['exp_wins']:.1f}", _pct(t["p_top6"]),
                    _pct(t["p_playin"]), _pct(t["p_playoffs"]), _pct(t["p_one_seed"]), _pct(t["p_conf"]),
                    _pct(t["p_title"])) for t in teams]
        out.append(f"<p style='margin:10px 0 2px 0;'><b>{conf}</b></p>"
                   + _table(["Team", "Record", "Expected wins", "Top 6", "Play-in", "Playoffs", "#1 seed",
                             "Conference", "Title"], rows))
    return ("".join(out) + f"<p style='{STYLE_NOTE}'>{futures['sims']:,} replays of the remaining "
            f"{futures['remaining_games']} games with live Elo, the play-in and best-of-seven rounds.</p>")


def _cup_section(cup: dict | None) -> str:
    if not cup or not cup.get("teams"):
        return ""
    rows = [_td(f"<b>{t['team']}</b>", f"{t['conference']} {t['seed']}", _pct(t["p_semis"]), _pct(t["p_final"]),
                _pct(t["p_title"])) for t in cup["teams"]]
    games = "; ".join(
        (f"{g['away']} {g['away_score']} &ndash; {g['home']} {g['home_score']}" if g.get("final")
         else f"{g['away']} @ {g['home']} ({_pct(g['p_home'])} home, {g.get('date', '')})") for g in cup["bracket"])
    return ("<h2 style='" + H2 + "'>&#127942; NBA Cup</h2>"
            + _table(["Team", "Seed", "Reach semi-finals", "Reach final", "Win the Cup"], rows)
            + f"<p style='{STYLE_NOTE}'>Quarter-finals: {games}. Semi-finals are at the higher seed's arena and "
              f"the final is at a neutral site. The final does not count in the standings.</p>")


def update_html(run_date: str, payload: dict, slate: pd.DataFrame, recent: pd.DataFrame, ledger: dict,
                futures: dict | None, cup: dict | None) -> str:
    body = (
        "<h2 style='font-size:16px;margin:20px 0 0 0;'>&#128197; Tonight's games</h2>"
        + _slate_section(slate, payload)
        + f"<h2 style='{H2}'>&#9989; Last results</h2>" + _results_section(recent, run_date)
        + f"<h2 style='{H2}'>&#128200; Tracker: model, Elo and the closing line</h2>" + _tracker_section(ledger)
        + (f"<h2 style='{H2}'>&#9201; Injury timing: early picks, late picks and the sub-model</h2>"
           + _timing_section(payload.get("tracker")) if payload.get("tracker") else "")
        + (_cup_section(cup) if cup and cup.get("live") else "")
        + f"<h2 style='{H2}'>&#127942; Power ratings</h2>" + _ratings_section(payload["ratings"])
        + f"<h2 style='{H2}'>&#128302; Season forecast</h2>" + _forecast_section(futures)
    )
    return (
        '<div style="font-family:Arial,Helvetica,sans-serif;color:#222;">'
        '<h2 style="margin-bottom:2px;">NBA Update</h2>'
        f'<p style="margin-top:0;color:#666;font-size:13px;">Run date {run_date} &middot; tonight\'s picks with '
        f"the market beside them, the last results, the running tracker, power ratings and the season forecast.</p>"
        f"{body}"
        '<p style="color:#999;font-size:11px;margin-top:24px;">Betting-blind NBA model (Elo, efficiency, '
        "availability, player value and matchup features in a random forest; Elo alone when a feed is stale) "
        '&middot; Can Tre Beat Vegas &middot; <a href="https://whosyurgoat.app/vegas/nba">whosyurgoat.app/vegas/nba</a></p>'
        "</div>"
    )

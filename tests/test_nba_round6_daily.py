"""Round 6 in the NBA daily pipeline: what a run is, the picks ledger and
its grading, the injury feed's scorecard, the switch rule, the email
rule and the projection block."""

import json
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from nba.daily import export_site, predict, runs, simulate, tracker
from nba.daily import state as ST
from nba.daily.teams import ABBR, NAMES
from nba.model import forest as FO

PARAMS = FO.elo_params()
CRONS = ["7 20 * * *", "37 6 * * *", "47 12 * * *", "17 14 * * *", "43 15 * * *"]


def _start(utc: str, event: str = "schedule", cron: str = "17 14 * * *") -> runs.Start:
    return runs.Start(datetime.fromisoformat(utc).replace(tzinfo=timezone.utc), event, cron)


# ---- what a run is ----------------------------------------------------------
@pytest.mark.parametrize("utc, slate, tip, want", [
    ("2026-12-08T03:05:00", "2026-12-08", "2026-12-08 19:00", "eve"),      # 10:05 PM ET on the 7th
    ("2026-12-08T04:59:00", "2026-12-08", "2026-12-08 19:00", "eve"),      # 11:59 PM ET: still the night before
    ("2026-12-08T05:01:00", "2026-12-08", "2026-12-08 19:00", "am"),       # 12:01 AM ET: game day
    ("2026-12-08T13:10:00", "2026-12-08", "2026-12-08 19:00", "am"),       # 8:10 AM ET
    ("2026-12-08T17:00:00", "2026-12-08", "2026-12-08 19:00", "pm"),       # noon ET
    ("2026-12-08T22:15:00", "2026-12-08", "2026-12-08 19:00", "pm"),       # 5:15 PM ET
    ("2026-12-25T14:30:00", "2026-12-25", "2026-12-25 12:00", "pm"),       # 9:30 AM ET, noon tip: inside four hours
    ("2026-12-25T12:30:00", "2026-12-25", "2026-12-25 12:00", "am"),       # 7:30 AM ET, noon tip: not yet
])
def test_a_run_is_labelled_by_the_eastern_clock_and_the_first_tip(utc, slate, tip, want):
    assert runs.label(_start(utc).et, slate, pd.Timestamp(tip)) == want


def test_the_label_does_not_depend_on_which_cron_fired():
    """Three dates, every cron: a run that starts at the same moment is the same run."""
    for utc, slate in (("2026-11-12T21:40:00", "2026-11-12"), ("2026-12-05T13:02:00", "2026-12-05"),
                       ("2027-01-20T03:30:00", "2027-01-20")):
        tip = pd.Timestamp(f"{slate} 19:30")
        seen = {(runs.label(s.et, slate, tip), runs.makes_eve_picks(s.et))
                for s in (_start(utc, "schedule", c) for c in CRONS)}
        seen.add((runs.label(_start(utc, "workflow_dispatch", "").et, slate, tip),
                  runs.makes_eve_picks(_start(utc, "workflow_dispatch", "").et)))
        assert len(seen) == 1


def test_scheduled_time_and_delay_come_from_the_cron():
    s = _start("2026-12-08T18:31:00", cron="0 10 * * *")
    assert s.scheduled == datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc) and s.delay_minutes == 511.0
    late = _start("2026-12-08T02:45:00", cron="30 21 * * *")             # fired after midnight UTC
    assert late.scheduled == datetime(2026, 12, 7, 21, 30, tzinfo=timezone.utc) and late.delay_minutes == 315.0
    assert _start("2026-12-08T02:45:00", "workflow_dispatch", "").delay_minutes is None
    assert runs.scheduled_for("*/5 * * * *", late.utc) is None            # not a daily cron: no scheduled time


def test_a_run_from_six_pm_eastern_also_makes_tomorrows_picks():
    assert not runs.makes_eve_picks(_start("2026-12-08T22:59:00").et)     # 5:59 PM ET
    assert runs.makes_eve_picks(_start("2026-12-08T23:00:00").et)         # 6:00 PM ET
    assert not runs.makes_eve_picks(_start("2026-12-09T06:30:00").et)     # 1:30 AM ET: that is a morning run
    assert runs.tomorrow("2026-12-31") == "2027-01-01"


# ---- the email rule ---------------------------------------------------------
def test_the_first_afternoon_run_before_the_first_tip_sends():
    tip = pd.Timestamp("2026-12-08 19:00")
    morning = runs.email_decision("am", pd.Timestamp("2026-12-08 08:00"), tip, 4, False, False)
    assert not morning["send"] and morning["store"]
    first = runs.email_decision("pm", pd.Timestamp("2026-12-08 14:20"), tip, 4, False, True)
    assert first["send"] and first["source"] == "this run"
    second = runs.email_decision("pm", pd.Timestamp("2026-12-08 15:50"), tip, 4, True, True)
    assert not second["send"] and not second["store"]                     # one email a day
    assert not runs.email_decision("pm", pd.Timestamp("2026-12-08 14:20"), None, 0, False, False)["send"]


def test_with_no_afternoon_run_before_the_tip_the_last_render_before_it_goes_out():
    tip = pd.Timestamp("2026-12-08 19:00")
    late = runs.email_decision("pm", pd.Timestamp("2026-12-08 21:30"), tip, 4, False, True)
    assert late["send"] and late["source"] == "held" and not late["store"]   # the morning's render, untouched
    nothing = runs.email_decision("pm", pd.Timestamp("2026-12-08 21:30"), tip, 4, False, False)
    assert nothing["send"] and nothing["source"] == "this run"
    assert not runs.email_decision("pm", pd.Timestamp("2026-12-08 22:30"), tip, 4, True, True)["send"]


# ---- the picks ledger -------------------------------------------------------
def _slate(day="2026-12-08", p=(0.60, 0.35), tips=("19:00", "22:00"), model="forest"):
    rows = []
    for i, (ph, tip) in enumerate(zip(p, tips), start=1):
        rows.append(dict.fromkeys(predict.SLATE_COLUMNS, ""))
        rows[-1].update(game_id=i, date=day, tip_et=tip, home_team=NAMES[i], away_team=NAMES[i + 10], model=model,
                        injury_source="ESPN injuries feed", p_home=ph, p_home_elo=0.55, market_p_home=np.nan,
                        home_avail=0.9, away_avail=0.8)
    return pd.DataFrame(rows, columns=predict.SLATE_COLUMNS)


def _files(tmp_path):
    return {"picks": tmp_path / "picks.csv", "graded": tmp_path / "graded.csv"}


def test_every_run_adds_a_row_per_game_not_yet_tipped(tmp_path):
    f = _files(tmp_path)
    eve = _start("2026-12-08T03:10:00", cron="7 20 * * *")                # 10:10 PM ET the night before
    tracker.record_picks(eve, "eve", _slate(p=(0.55, 0.40)), {1: 0.52, 2: 0.41}, "log/a.json", f["picks"])
    noon = _start("2026-12-08T19:30:00")                                  # 2:30 PM ET
    tracker.record_picks(noon, "pm", _slate(p=(0.62, 0.33)), {1: 0.50}, "log/b.json", f["picks"])
    late = _start("2026-12-09T01:00:00")                                  # 8:00 PM ET: game 1 has tipped
    tracker.record_picks(late, "pm", _slate(p=(0.90, 0.30)), None, "log/c.json", f["picks"])
    led = pd.read_csv(f["picks"])
    assert list(led.columns) == tracker.PICK_COLUMNS and len(led) == 5    # 2 + 2 + 1
    assert list(led["game_id"]) == [1, 2, 1, 2, 2] and list(led["label"]) == ["eve", "eve", "pm", "pm", "pm"]
    assert led.loc[0, "delay_min"] == 423.0 and led.loc[0, "minutes_to_tip"] == 1250.0
    assert led.loc[2, "p_home_sub"] == 0.50 and math.isnan(led.loc[3, "p_home_sub"])
    assert (led["minutes_to_tip"] > 0).all()


def test_a_finished_game_is_graded_arm_by_arm_and_only_once(tmp_path):
    f = _files(tmp_path)
    tracker.record_picks(_start("2026-12-08T03:10:00"), "eve", _slate(p=(0.55, 0.40)), {1: 0.52, 2: 0.41}, "", f["picks"])
    tracker.record_picks(_start("2026-12-08T13:00:00"), "am", _slate(p=(0.58, 0.38)), {1: 0.51, 2: 0.42}, "", f["picks"])
    tracker.record_picks(_start("2026-12-08T19:30:00"), "pm", _slate(p=(0.62, 0.33)), {1: 0.50, 2: 0.44}, "", f["picks"])
    tracker.record_picks(_start("2026-12-09T01:00:00"), "pm", _slate(p=(0.90, 0.30)), {1: 0.99, 2: 0.45}, "", f["picks"])
    spine = pd.DataFrame({"game_id": [1, 2], "played": [True, False], "home_win": [1.0, np.nan]})
    closing = pd.DataFrame({"game_id": [1], "market_p_home": [0.7]})
    new = tracker.grade(spine, "2026-12-09", closing, f["picks"], f["graded"])
    assert list(new["game_id"]) == [1]                                    # game 2 has no final
    g = new.iloc[0]
    assert (g["p_eve"], g["p_am"], g["p_last"]) == (0.55, 0.58, 0.62)     # the 8 PM run was after game 1's tip
    assert g["last_label"] == "pm" and g["runs_before_tip"] == 3 and g["last_minutes_to_tip"] == 270.0
    assert (g["p_sub"], g["p_sub_eve"], g["p_elo"], g["p_close"]) == (0.50, 0.52, 0.55, 0.7)
    assert g["w_last"] == 0.5 and g["p_blend"] == 0.56                    # no history yet: an even blend
    assert tracker.grade(spine, "2026-12-10", closing, f["picks"], f["graded"]).empty
    s = tracker.summary(f["graded"])
    arms = {a["arm"]: a for a in s["arms"]}
    assert s["graded"] == 1 and s["last_pick_came_from"] == {"afternoon": 1}
    assert np.isclose(arms["last"]["log_loss"], round(-math.log(0.62), 4))
    assert np.isclose(arms["sub"]["vs_last"]["mean"], round(-math.log(0.50) + math.log(0.62), 4))
    assert arms["close"]["games"] == 1 and arms["eve"]["accuracy"] == 1.0


def test_the_blend_leans_on_whichever_arm_has_done_better_lately():
    def history(p_last, p_sub, n=30):
        return pd.DataFrame({"date": ["2026-12-01"] * n, "home_win": [1.0] * n, "p_last": [p_last] * n,
                             "p_sub": [p_sub] * n})
    assert tracker.blend_weight(history(0.6, 0.6), "2026-12-08") == 0.5
    assert tracker.blend_weight(history(0.7, 0.5), "2026-12-08") > 0.9    # the last pick has been better
    assert tracker.blend_weight(history(0.5, 0.7), "2026-12-08") < 0.1
    old = tracker.blend_weight(history(0.7, 0.5).assign(date="2026-06-01"), "2026-12-08")
    assert 0.5 < old < 0.55                                               # forgotten with a 21-day half-life
    assert tracker.blend_weight(history(0.7, 0.5), "2026-12-01") == 0.5   # nothing dated before the game


# ---- the injury feed's scorecard --------------------------------------------
def _roster(game_id, team, minutes, played, season=2027):
    return pd.DataFrame({"game_id": game_id, "season": season, "team": team, "athlete_id": range(1, len(minutes) + 1),
                         "mpg": minutes, "played": played})


def test_feed_rows_count_outs_who_played_and_unlisted_sitters(tmp_path):
    home, away = NAMES[1], NAMES[11]
    cand = pd.concat([
        # home: player 1 listed Out but played; player 2 (a top-3 player) sat with no listing; 9th man sat unlisted
        _roster(1, home, [36, 34, 30, 28, 26, 24, 20, 18, 10], [1, 0, 1, 1, 1, 1, 1, 1, 0]),
        _roster(1, away, [35, 33, 31, 25, 22, 20, 15, 12], [1, 1, 1, 1, 1, 1, 1, 1])])
    snap = {"fetched": "2026-12-08T19:00:00Z", "teams": {home: {"1": {"status": "Out"}, "4": {"status": "Questionable"}}}}
    picks = tracker.pick_rows(_start("2026-12-08T19:30:00"), "pm", _slate(), None, "x.json")
    reports = pd.DataFrame({"game_date": ["2026-12-08"] * 2, "team": [home] * 2,
                            "report_datetime": pd.to_datetime(["2026-12-08 13:30", "2026-12-08 13:30"]),
                            "person_id": [101, 104], "current_status": ["Out", "Probable"]})
    ids = {(2027, 101): 1, (2027, 104): 4}
    rows = tracker.feed_rows(picks, cand, reports, ids, snapshots=lambda name: snap).set_index("team")
    h = rows.loc[home]
    assert (h["out_listed"], h["out_played"]) == (1, 1)
    assert (h["rotation_not_ruled_out"], h["rotation_sat_unlisted"]) == (7, 1)   # top 8 minus the Out; one sat
    assert (h["top3_not_ruled_out"], h["top3_sat_unlisted"]) == (2, 1)
    assert (h["official_compared"], h["official_agree"]) == (2, 1)               # Out agrees, Questionable v Probable not
    a = rows.loc[away]
    assert (a["out_listed"], a["rotation_sat_unlisted"]) == (0, 0) and math.isnan(a["official_compared"])
    assert h["is_last"] == 1 and h["label"] == "pm"


def test_the_feed_summary_gives_shares_with_their_standard_errors(tmp_path):
    feed = pd.DataFrame([dict(zip(tracker.FEED_COLUMNS, row)) for row in [
        (1, "2026-12-08", "A", "r1", "eve", 0, 1250, 4, 1, 14, 3, 6, 1, np.nan, np.nan),
        (1, "2026-12-08", "A", "r2", "pm", 1, 270, 5, 0, 13, 1, 5, 0, 6, 5),
        (1, "2026-12-08", "B", "r2", "pm", 1, 270, 5, 0, 13, 1, 5, 0, 4, 4)]])
    path = tmp_path / "feed.csv"
    feed.to_csv(path, index=False)
    s = {r["when"]: r for r in tracker.feed_summary(path)}
    assert s["night before"]["out_played"] == {"n": 4, "share": 0.25, "se": round(math.sqrt(0.25 * 0.75 / 4), 4)}
    assert s["last before tip"]["team_games"] == 2 and s["last before tip"]["rotation_sat_unlisted"]["share"] == round(2 / 26, 4)
    assert s["afternoon"]["official_agreement"]["share"] == 0.9 and s["night before"]["official_agreement"]["n"] == 0


# ---- the switch rule --------------------------------------------------------
def _games(n, mean, se):
    return {"arms": [{"arm": "sub", "vs_last": {"games": n, "mean": mean, "se": se}}]}


def _feed(out_played, sat, n=2000):
    def share(p):
        return {"n": n, "share": p, "se": round(math.sqrt(p * (1 - p) / n), 4)}
    return [{"when": "last before tip", "out_played": share(out_played), "rotation_sat_unlisted": share(sat)}]


OFFICIAL = {"final": {"out_played_share": 0.0003, "rotation_sat_unlisted_share": 0.046}}


def test_the_switch_rule_waits_for_150_games():
    s = tracker.switch_status(_games(149, 0.0, 0.01), _feed(0.05, 0.10), OFFICIAL)
    assert not s["ready"] and s["verdict"] == "waiting" and "149 of 150" in s["text"]


def test_the_switch_rule_needs_both_a_close_sub_model_and_a_clearly_worse_feed():
    both = tracker.switch_status(_games(150, 0.004, 0.006), _feed(0.02, 0.09), OFFICIAL)
    assert both["verdict"] == "switch" and both["sub_within_one_se"] and both["feed_clearly_worse"]
    assert "Nothing has been switched" in both["text"]
    far = tracker.switch_status(_games(150, 0.012, 0.006), _feed(0.02, 0.09), OFFICIAL)
    assert far["verdict"] == "keep" and not far["sub_within_one_se"]
    fine = tracker.switch_status(_games(150, 0.004, 0.006), _feed(0.0005, 0.047), OFFICIAL)
    assert fine["verdict"] == "keep" and not fine["feed_clearly_worse"]


# ---- the star play model's scorecard ----------------------------------------
def test_star_chances_are_scored_once_the_game_is_played(tmp_path):
    stars = pd.DataFrame({"game_id": [1, 1], "team": NAMES[1], "athlete_id": [7, 8], "player": ["A", "B"],
                          "rank": [1, 2], "status": ["Not listed", "Out"], "p_report": [0.97, 0.02],
                          "p_history": [0.90, 0.60], "swing": [3.0, 2.0]})
    path, graded = tmp_path / "stars.csv", tmp_path / "stars_graded.csv"
    tracker.record_stars(_start("2026-12-08T19:30:00"), "pm", "2026-12-08", stars, _slate(), path)
    tracker.record_stars(_start("2026-12-09T01:00:00"), "pm", "2026-12-08", stars.assign(p_report=0.5), _slate(), path)
    assert len(pd.read_csv(path)) == 2                                    # the 8 PM run was after the tip
    table = pd.DataFrame({"game_id": [1, 1], "athlete_id": [7, 8], "played": [1.0, 0.0]})
    new = tracker.grade_stars(table, "2026-12-09", path, graded)
    assert len(new) == 2 and list(new["played"]) == [1.0, 0.0] and list(new["p_blend"]) == [0.935, 0.31]
    assert tracker.grade_stars(table, "2026-12-10", path, graded).empty
    s = tracker.stars_summary(graded)
    arms = {a["arm"]: a for a in s["arms"]}
    assert s["graded"] == 2 and s["last_night"]["played"] == 1
    assert np.isclose(arms["report"]["log_loss"], round((-math.log(0.97) - math.log(0.98)) / 2, 4))
    assert arms["history"]["log_loss"] > arms["report"]["log_loss"]


# ---- the season sim: chunks and the projection ------------------------------
def _league(n_played=60, n_left=90, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_played + n_left):
        h, a = rng.choice(len(NAMES), 2, replace=False)
        done = i < n_played
        hs = int(rng.integers(90, 125))
        rows.append({"game_id": i, "season": 2027, "date": pd.Timestamp("2026-10-20") + pd.Timedelta(days=i // 6),
                     "tip": pd.Timestamp("2026-10-20 19:00") + pd.Timedelta(days=i // 6, minutes=i % 6),
                     "home": NAMES[h], "away": NAMES[a], "neutral": False, "played": done,
                     "home_score": hs if done else np.nan,
                     "away_score": hs - int(rng.choice([-9, -4, 3, 8, 14])) if done else np.nan})
    s = pd.DataFrame(rows)
    s["home_win"] = (s["home_score"] > s["away_score"]).where(s["played"]).astype(float)
    return s


def test_chunked_replays_add_up_and_agree_with_one_big_run():
    spine = _league()
    ratings = ST.current_ratings(spine, PARAMS, 2027)
    small = simulate.simulate(spine, PARAMS, ratings, 2027, n_sims=3000, seed=5, chunk=1000)
    c = simulate.check(small)
    assert small["sims"] == 3000 and np.isclose(c["champions"], 1.0, atol=1e-6)
    assert np.isclose(c["playoffs"], 16.0, atol=1e-6) and abs(c["exp_wins_total"] - c["games"]) < 0.6
    whole = simulate.simulate(spine, PARAMS, ratings, 2027, n_sims=3000, seed=99, chunk=3000)
    a = {t["team"]: t for t in small["teams"]}
    for t in whole["teams"]:                         # two independent runs: inside five standard errors of each other
        for key in ("p_title", "p_playoffs", "p_top6"):
            se = math.sqrt(2) * max(simulate.standard_error(t[key], 3000), 1e-3)
            assert abs(t[key] - a[t["team"]][key]) < 5 * se, (t["team"], key)
    first = simulate.simulate(spine, PARAMS, ratings, 2027, n_sims=1000, seed=5, chunk=1000)
    again = simulate.simulate(spine, PARAMS, ratings, 2027, n_sims=1000, seed=5, chunk=25000)
    assert first["teams"] == again["teams"]          # a run no larger than a chunk is the same run it always was
    assert simulate.chunks(100000, 25000) == [25000] * 4 and simulate.chunks(60000, 25000) == [25000, 25000, 10000]
    assert np.isclose(small["max_standard_error"], 0.5 / math.sqrt(3000), atol=1e-5)


def test_the_projection_block_has_a_median_a_band_and_whole_seasons():
    spine = _league()
    ratings = ST.current_ratings(spine, PARAMS, 2027)
    as_of = spine[~spine["played"]]["date"].min().date().isoformat()
    f = simulate.simulate(spine, PARAMS, ratings, 2027, n_sims=600, seed=2, as_of=as_of, chunk=250)
    p = f["projection"]
    last = spine["date"].max().date().isoformat()
    assert 1 < len(p["dates"]) <= 8 and p["dates"] == sorted(p["dates"]) and p["dates"][-1] == last
    assert all(d > as_of for d in p["dates"])                             # today's slate is not a checkpoint
    assert set(p["median"]) == set(NAMES) and len(p["samples"][NAMES[0]]) == 12
    for t in NAMES:
        for (lo, hi), m in zip(p["band"][t], p["median"][t]):
            assert lo <= hi
        assert p["band"][t][-1][1] - p["band"][t][-1][0] >= p["band"][t][0][1] - p["band"][t][0][0] - 1e-6
    step = np.array([p["samples"][t][0] for t in NAMES])                  # one simulated season, every team
    assert np.allclose(step.sum(axis=0), step.sum(axis=0)[0], atol=2.0)   # Elo is zero-sum inside a replay


def test_the_export_anchors_the_projection_on_todays_rating_by_abbreviation():
    spine = _league()
    ratings = ST.current_ratings(spine, PARAMS, 2027)
    f = simulate.simulate(spine, PARAMS, ratings, 2027, n_sims=300, seed=2, as_of="2026-10-30")
    out = export_site.elo_projection_payload(f, "2026-10-30")
    assert "projection" not in f and out["sims"] == 300 and out["from_date"] == "2026-10-30"
    team = NAMES[3]
    rows = out["teams"][ABBR[team]]
    now = round(ratings[team], 1)
    assert rows[0] == ["2026-10-30", now, now, now] and len(rows[1]) == 4 and rows[1][0] > "2026-10-30"
    assert all(path[0] == now and len(path) == len(rows) for path in out["samples"][ABBR[team]])
    assert export_site.elo_projection_payload({"teams": []}, "2026-10-30") == {}


def test_a_backdated_run_stops_reading_reports_where_that_kind_of_run_would():
    assert ST.report_cutoff("2026-12-08", "eve") == pd.Timestamp("2026-12-07 22:00")
    assert ST.report_cutoff("2026-12-08", "am") == pd.Timestamp("2026-12-08 05:00")
    assert ST.report_cutoff("2026-12-08", "pm") is None
    assert ST.injury_freshness(pd.Timestamp("2026-12-07 22:00"), "2026-12-08", "eve", "feed", 5).fresh
    assert not ST.injury_freshness(pd.Timestamp("2026-12-07 22:00"), "2026-12-08", "pm", "feed", 5).fresh


def test_the_tracker_section_of_the_email_renders():
    from nba.daily import emails
    t = {"games": {"graded": 12, "first_date": "2026-12-04", "median_minutes_to_tip": 240,
                   "last_pick_came_from": {"afternoon": 9, "morning": 3},
                   "arms": [{"arm": "last", "label": "Last pick before tip", "games": 12, "log_loss": 0.61,
                             "accuracy": 0.667},
                            {"arm": "sub", "label": "History-only sub-model", "games": 0}]},
         "feed": [{"when": "last before tip", "team_games": 24, "out_played": {"n": 60, "share": 0.017, "se": 0.01},
                   "rotation_sat_unlisted": {"n": 150, "share": 0.06, "se": 0.02},
                   "top3_sat_unlisted": {"n": 60, "share": 0.05, "se": 0.03},
                   "official_agreement": {"n": 0, "share": None, "se": None}}],
         "official_report_backtest": [], "stars": {"graded": 0},
         "switch": {"ready": False, "text": "x"}, "runs": {"scheduled_runs": 3, "median_delay_min": 505,
                                                            "max_delay_min": 810}}
    html = emails._timing_section(t)
    assert "Last pick before tip" in html and "1.7%" in html and "8.4 hours" in html
    assert emails._timing_section(None) == ""
    assert json.dumps(t)                                                  # the same block goes in the site JSON


def test_seeding_takes_earlier_days_from_the_slate_files_and_never_today(tmp_path):
    pred, inj, path = tmp_path / "pred", tmp_path / "inj", tmp_path / "picks.csv"
    pred.mkdir(), inj.mkdir()
    for day, fetched in (("2026-12-05", "2026-12-05T18:32:00Z"), ("2026-12-06", "2026-12-06T18:25:00Z")):
        _slate(day=day).assign(run="pm", p_home_am=np.nan, model_am="").to_csv(pred / f"slate_{day}.csv", index=False)
        (inj / f"{day}_pm.json").write_text(json.dumps({"fetched": fetched, "teams": {}}))
    seeded = tracker.seed_from_slates("2026-12-06", predictions=pred, injuries=inj, path=path)
    assert set(seeded["slate_date"]) == {"2026-12-05"} and len(seeded) == 2       # the run's own day is left alone
    assert set(seeded["label"]) == {"pm"} and set(seeded["event"]) == {"seeded"}
    assert seeded["delay_min"].isna().all() and (seeded["minutes_to_tip"] > 0).all()
    assert tracker.seed_from_slates("2026-12-06", predictions=pred, injuries=inj, path=path).empty   # once only
    later = tracker.seed_from_slates("2026-12-07", predictions=pred, injuries=inj, path=path)
    assert set(later["slate_date"]) == {"2026-12-06"}

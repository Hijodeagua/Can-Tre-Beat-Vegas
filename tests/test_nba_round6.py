"""Round 6: what an early injury report costs. Every test is on a small
hand-built table; nothing is downloaded."""

import numpy as np
import pandas as pd
import pytest

from nba.model import features as F
from nba.model import night_before as NB
from nba.model import report_timing as RT
from nba.model import star_data as SD
from nba.model import star_inputs as SI

BOS, NYK = "Boston Celtics", "New York Knicks"
A, B = "Boston Celtics", "Chicago Bulls"


def _spine(*tips, season=2026):
    rows = []
    for i, tip in enumerate(tips, start=1):
        t = pd.Timestamp(tip)
        rows.append({"game_id": i, "season": season, "date": t.normalize(), "tip": t, "home": BOS, "away": NYK,
                     "played": True, "home_win": 1.0})
    return pd.DataFrame(rows)


def _report(when, status, person=5.0, team=BOS, game="2025-11-01", reason="Injury/Illness - Left Knee; Soreness"):
    return {"season": 2026, "game_date": game, "team": team, "person_id": person, "current_status": status,
            "report_datetime": pd.Timestamp(when), "reason": reason}


REPORTS = pd.DataFrame([
    _report("2025-10-31 17:30", "Questionable"),          # the afternoon before
    _report("2025-10-31 22:30", "Doubtful"),              # after 10 PM the night before
    _report("2025-11-01 11:30", "Doubtful"),
    _report("2025-11-01 15:30", "Out"),
    _report("2025-11-01 17:30", "Out"),                   # the last one an hour before a 7 PM tip
    _report("2025-11-01 18:30", "Available"),             # inside the hour: nobody may read it
])
IDS = {(2026, 5): 50}


# ---- cut-offs ---------------------------------------------------------------
def test_every_arm_stops_reading_at_its_own_time_and_never_inside_the_hour():
    s = _spine("2025-11-01 19:00")
    want = {"eve": "2025-10-31 22:00", "5am": "2025-11-01 05:00", "130pm": "2025-11-01 13:30",
            "430pm": "2025-11-01 16:30", "final": "2025-11-01 18:00"}
    for arm, when in want.items():
        assert RT.cutoff(s, arm).iloc[0] == pd.Timestamp(when), arm
    assert pd.isna(RT.cutoff(s, "none").iloc[0])
    early = _spine("2025-11-01 13:00")                    # a 1 PM tip: the afternoon arms are held at noon
    assert RT.cutoff(early, "130pm").iloc[0] == pd.Timestamp("2025-11-01 12:00")
    assert RT.cutoff(early, "430pm").iloc[0] == pd.Timestamp("2025-11-01 12:00")
    assert RT.cutoff(early, "5am").iloc[0] == pd.Timestamp("2025-11-01 05:00")


def test_each_arm_reads_the_report_as_it_stood_then():
    s = _spine("2025-11-01 19:00")
    status = {arm: F.last_reports(REPORTS, s, IDS, RT.cutoff(s, arm)).get((1, BOS), {}).get(50)
              for arm in RT.CLOCKS}
    assert status == {"eve": "Questionable", "5am": "Doubtful", "130pm": "Doubtful", "430pm": "Out",
                      "final": "Out", "none": None}
    assert F.last_reports(REPORTS, s, IDS) == {(1, BOS): {50: "Out"}}       # the default is the old rule


def test_only_the_named_seasons_move_and_the_rest_keep_the_hour_before_tip():
    s = pd.concat([_spine("2025-03-01 19:00", season=2025), _spine("2025-11-01 19:00")], ignore_index=True)
    cut = RT.cutoff_for(s, "eve", seasons=[2026])
    assert cut.iloc[0] == pd.Timestamp("2025-03-01 18:00") and cut.iloc[1] == pd.Timestamp("2025-10-31 22:00")
    assert (RT.cutoff_for(s, "eve") == RT.cutoff(s, "eve")).all()


def test_no_arm_ever_reads_a_report_published_after_its_cut_off():
    """The leak check on the toy file: delete everything published after
    the arm's cut-off and the arm reads exactly what it read before."""
    s = _spine("2025-11-01 19:00")
    for arm in RT.TIMED:
        cut = RT.cutoff(s, arm)
        trimmed = REPORTS[REPORTS["report_datetime"] <= cut.iloc[0]]
        assert F.last_reports(trimmed, s, IDS, cut) == F.last_reports(REPORTS, s, IDS, cut), arm


# ---- how complete the report is ---------------------------------------------
def test_completeness_counts_filing_final_outs_and_matching_statuses():
    s = _spine("2025-11-01 19:00")
    reports = pd.concat([REPORTS, pd.DataFrame([
        _report("2025-10-31 17:30", None, person=np.nan, team=NYK, reason="NOT YET SUBMITTED"),
        _report("2025-11-01 15:30", "Out", person=6.0, team=NYK),
        _report("2025-11-01 17:30", "Out", person=6.0, team=NYK),
        _report("2025-11-01 17:30", "Probable", person=7.0, team=NYK),
    ])], ignore_index=True)
    rows = {r["arm"]: r for r in RT.completeness(reports, s)}
    assert rows["eve"]["team_games"] == 2 and rows["eve"]["filed"] == 0.5        # New York had not filed
    assert rows["eve"]["out_already_out"] == 0.0 and rows["eve"]["status_matches_final"] == 0.0
    assert rows["430pm"]["filed"] == 1.0 and rows["430pm"]["out_already_out"] == 1.0
    assert np.isclose(rows["430pm"]["status_matches_final"], 2 / 3)              # the Probable came later
    assert rows["430pm"]["team_games_with_a_later_out"] == 0.0
    assert rows["130pm"]["team_games_with_a_later_out"] == 1.0                   # both teams gained an Out
    assert rows["final"]["out_already_out"] == 1.0 and rows["final"]["status_matches_final"] == 1.0


def test_report_rates_count_outs_who_played_and_unlisted_sitters():
    c = pd.DataFrame({"game_id": 1, "team": BOS, "athlete_id": range(1, 11),
                      "mpg": [36, 34, 32, 30, 28, 26, 24, 22, 20, 18],
                      "status": ["Out", "None", "Questionable", "None", "None", "Doubtful", "None", "None", "None", "Out"],
                      "played": [1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]})
    r = RT.rates(c)
    assert (r["out_listed"], r["out_played"], r["out_played_share"]) == (2, 1, 0.5)
    assert (r["rotation_not_ruled_out"], r["rotation_sat_unlisted"]) == (6, 2)   # top 8 less the Out and the Doubtful
    assert (r["top3_not_ruled_out"], r["top3_sat_unlisted"]) == (2, 1)
    assert np.isclose(r["rotation_sat_share_unlisted"], 2 / 3)                   # three of the top 8 sat; two unlisted


# ---- swapping the report columns --------------------------------------------
def test_swap_replaces_only_the_games_it_is_given():
    frame = pd.DataFrame({"game_id": [1, 2, 3], "home_avail": [0.9, 0.8, 0.7], "home_elo": [1500.0, 1510.0, 1520.0]})
    cols = pd.DataFrame({"game_id": [2], "home_avail": [0.1], "not_in_frame": [9.0]})
    out = RT.swap(frame, cols)
    assert list(out["home_avail"]) == [0.9, 0.1, 0.7] and list(out["home_elo"]) == list(frame["home_elo"])
    assert list(out.columns) == list(frame.columns) and RT.report_reading(frame, cols) == ["home_avail"]


def test_scores_are_paired_against_the_baseline_on_the_same_games():
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.55).astype(float)
    base = np.clip(0.55 + 0.2 * (y - 0.5) + rng.normal(0, 0.05, n), 0.05, 0.95)
    test = pd.DataFrame({"home_win": y, "season": [2026] * 300 + [2027] * 100,
                         "p_close": np.where(np.arange(n) % 4 == 0, np.nan, base),
                         "trait_star_out": np.where(np.arange(n) % 3 == 0, "home star out", "no star out")})
    same = RT.score(test, base, base)
    assert same["all"]["log_loss_vs_base"] == 0.0 and same["all"]["accuracy_vs_base"] == 0.0
    assert same["lined"]["games"] == 300 and same["lined"]["log_loss_vs_line"] == 0.0
    worse = RT.score(test, np.full(n, 0.5), base)
    assert worse["all"]["log_loss_vs_base"] > 2 * worse["all"]["log_loss_vs_base_se"] > 0
    assert set(worse["groups"]) == set(RT.GROUPS)
    assert worse["groups"]["any star out"]["games"] + worse["groups"]["no star out"]["games"] == 300
    assert RT.moved(test, base, base)["picks_flipped"] == 0.0


# ---- the night-before star table --------------------------------------------
def _tg(n=6, start="2025-01-28 19:00", season=2025, step=2):
    rows = []
    for i in range(n):
        tip = pd.Timestamp(start) + pd.Timedelta(days=step * i)
        for team, opp, side in ((A, B, "home"), (B, A, "away")):
            rows.append({"game_id": 100 + i, "season": season, "tip": tip, "date": tip.normalize(), "team": team,
                         "opp": opp, "side": side, "played": True, "gno": i, "sgno": i, "sched_no": i,
                         "neutral": False})
    return pd.DataFrame(rows)


def test_the_night_before_cut_off_is_ten_pm_on_the_eve():
    tg = _tg(2)
    cuts = NB.eve_cutoffs(tg)
    assert cuts[100] == pd.Timestamp("2025-01-27 22:00") and cuts[101] == pd.Timestamp("2025-01-29 22:00")


def _lines(tg):
    tip = tg.drop_duplicates("game_id").set_index("game_id")["tip"]
    day = tip[101].normalize()
    rows = [(day - pd.Timedelta(hours=7), 1, "Questionable"),      # 5 PM the day before
            (day - pd.Timedelta(hours=1), 1, "Doubtful"),          # 11 PM the day before: after the cut-off
            (tip[101] - pd.Timedelta(hours=6), 1, "Out"),
            (tip[101] - pd.Timedelta(hours=6), 2, "Out")]
    return pd.DataFrame([{"team": A, "date": day, "report_datetime": t, "athlete_id": float(a), "status": s,
                          "reason": "Injury/Illness - Left Knee; Soreness", "has_person": True, "submitted": True}
                         for t, a, s in rows])


def test_the_night_before_report_is_the_last_one_by_ten_pm_and_nothing_later():
    tg = _tg(4)
    cuts = NB.eve_cutoffs(tg)
    final, _ = SD.game_reports(_lines(tg), tg)
    eve, teams = SD.game_reports(_lines(tg), tg, cutoffs=cuts)
    pick = lambda t, a: t[(t["game_id"] == 101) & (t["athlete_id"] == a)]      # noqa: E731
    assert pick(final, 1)["status"].iloc[0] == "Out" and pick(eve, 1)["status"].iloc[0] == "Questionable"
    assert pick(eve, 2).empty                                 # he was first listed on game day
    row = teams[(teams["game_id"] == 101) & (teams["team"] == A)].iloc[0]
    assert row["final_time"] <= cuts[101] and bool(row["final_submitted"])
    # A game the cut-offs do not name keeps the hour before tip.
    only_other, _ = SD.game_reports(_lines(tg), tg, cutoffs={100: cuts[100]})
    assert pick(only_other, 1)["status"].iloc[0] == "Out"


def test_a_roster_built_the_night_before_ignores_game_day_evidence():
    tg = _tg(4, step=1)
    tip = tg.drop_duplicates("game_id").set_index("game_id")["tip"]
    ev = pd.DataFrame([
        {"athlete_id": 1, "team": A, "time": tip[100] - pd.Timedelta(days=2)},
        {"athlete_id": 2, "team": A, "time": tip[102] - pd.Timedelta(hours=6)},       # listed at 1 PM on game day
    ]).sort_values("time")
    on = lambda m, a: set(m[(m["athlete_id"] == a) & (m["team"] == A)]["game_id"])     # noqa: E731
    default = SD.members(tg, ev, first_season=2025, window=10)
    eve = SD.members(tg, ev, first_season=2025, window=10, cutoffs=NB.eve_cutoffs(tg))
    assert 102 in on(default, 2) and 102 not in on(eve, 2) and 103 in on(eve, 2)
    assert on(default, 1) == on(eve, 1)


def test_the_night_before_inputs_are_the_tonight_inputs_read_from_the_earlier_report():
    assert len(SI.EVE_INPUTS) == 27 and all(c.startswith("ev_") for c in SI.EVE_INPUTS)
    assert not set(SI.EVE_INPUTS) & set(SI.ALL_INPUTS)                  # round 5's inputs are untouched
    assert SI.NIGHT_BEFORE_INPUTS == SI.HISTORY_INPUTS + SI.EVE_INPUTS
    tonight = set(SI.GROUPS["tonight"])
    assert not tonight & set(SI.NIGHT_BEFORE_INPUTS)                    # nothing from the final report
    assert not {"ev_pd_status", "ev_pd_reported", "ev_upgraded", "ev_downgraded"} & set(SI.EVE_INPUTS)
    assert NB.VERSIONS["history"][1] == SI.HISTORY_INPUTS
    assert set(NB.VERSIONS["eve_status"][1]) == {"ev_reported", *SI.EVE_STATUS}


def test_expected_points_lost_come_from_each_versions_own_chances():
    table = pd.DataFrame({"game_id": 1, "team": [A, A, B], "side": ["home", "home", "away"],
                          "athlete_id": [1, 2, 3], "rank": [1, 2, 1], "share_recent": 1.0})
    swing = pd.DataFrame({"game_id": 1, "team": [A, A, B], "athlete_id": [1, 2, 3], "swing": [4.0, 2.0, 3.0],
                          "rating_swing": [2.0, 1.0, 1.5]})
    p = {"night_before": np.array([0.0, 1.0, 0.5]), "history": np.array([0.5, 0.5, 0.5]),
         "eve_status": np.array([1.0, 1.0, 1.0])}
    f = NB.team_features(table, p, swing).iloc[0]
    assert (f["home_epl_night_before"], f["away_epl_night_before"]) == (4.0, 1.5)
    assert (f["home_epl_history"], f["away_epl_history"]) == (3.0, 1.5)
    assert (f["home_epl_eve_status"], f["away_epl_eve_status"]) == (0.0, 0.0)
    frame = pd.DataFrame({"game_id": [1], "home_epl": [99.0]})
    out = NB.with_epl(frame, pd.DataFrame([f.to_dict() | {"game_id": 1}]), "history")
    assert (out["home_epl"].iloc[0], out["away_epl"].iloc[0]) == (3.0, 1.5)


@pytest.mark.parametrize("version", list(NB.VERSIONS))
def test_every_version_has_both_learners_walked_forward(version):
    ids = {s["id"] for s in NB.specs() if s["version"] == version}
    assert ids == {f"{version}/logistic/pooled", f"{version}/boosting/pooled"}

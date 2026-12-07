"""The NBA daily pipeline: sources, the freshness gate, the availability
slot, predict, grade, the season sim and the Cup sim."""

import json

import numpy as np
import pandas as pd
import pytest

from nba.daily import availability, cup, grade, predict, simulate, sources
from nba.daily import state as ST
from nba.daily.teams import CONFERENCE, NAMES
from nba.model import elo
from nba.model import forest as FO

PARAMS = FO.elo_params()


# ---- sources ---------------------------------------------------------------
def _event(gid, home, away, hs=None, as_=None, when="2026-12-03T00:00Z", note=None):
    done = hs is not None
    side = lambda t, s, ha: {"homeAway": ha, "score": str(s or 0), "team": {"id": str(t[0]), "displayName": t[1]}}  # noqa: E731
    return {"id": str(gid), "date": when, "season": {"type": 2},
            "status": {"type": {"completed": done, "name": "STATUS_FINAL" if done else "STATUS_SCHEDULED"}},
            "competitions": [{"type": {"abbreviation": "STD"}, "neutralSite": False,
                              "venue": {"address": {"city": "Detroit"}},
                              "notes": [{"headline": note}] if note else [],
                              "competitors": [side(home, hs, "home"), side(away, as_, "away")]}]}


def test_scoreboard_rows_use_the_release_columns_and_eastern_dates():
    board = {"events": [_event(1, (8, "Detroit Pistons"), (29, "Memphis Grizzlies"), 97, 90),
                        _event(2, (1, "Atlanta Hawks"), (20, "Philadelphia 76ers"), note="NBA Cup - Quarterfinals")]}
    rows = sources.schedule_rows(board, 2027)
    assert rows[0]["game_date"] == "2026-12-02" and rows[0]["status_type_completed"]     # 00:00Z is the night before in ET
    assert (rows[0]["home_score"], rows[0]["away_score"]) == (97, 90)
    assert rows[1]["notes_headline"] == "NBA Cup - Quarterfinals" and not rows[1]["status_type_completed"]
    assert rows[1]["home_score"] == 0 and rows[0]["home_display_name"] == "Detroit Pistons"


def _summary():
    team = lambda tid, name, fg, tov: {"team": {"id": str(tid), "displayName": name}, "homeAway": "home", "statistics": [  # noqa: E731
        {"name": "fieldGoalsMade-fieldGoalsAttempted", "displayValue": fg},
        {"name": "threePointFieldGoalsMade-threePointFieldGoalsAttempted", "displayValue": "11-35"},
        {"name": "freeThrowsMade-freeThrowsAttempted", "displayValue": "16-23"},
        {"name": "offensiveRebounds", "displayValue": "15"}, {"name": "defensiveRebounds", "displayValue": "37"},
        {"name": "turnovers", "displayValue": "23"}, {"name": "totalTurnovers", "displayValue": tov}]}
    players = {"team": {"id": "8", "displayName": "Detroit Pistons"}, "statistics": [{
        "keys": ["minutes", "points"], "athletes": [
            {"athlete": {"id": "11", "displayName": "A Guard"}, "starter": True, "stats": ["30", "12"]},
            {"athlete": {"id": "12", "displayName": "B Bench"}, "didNotPlay": True, "stats": []}]}]}
    return {"header": {"competitions": [{"competitors": [{"team": {"id": "8"}, "score": "97"},
                                                          {"team": {"id": "29"}, "score": "90"}]}]},
            "boxscore": {"teams": [team(8, "Detroit Pistons", "40-88", "14"), team(29, "Memphis Grizzlies", "31-77", "25")],
                         "players": [players]},
            "plays": [{"shootingPlay": True, "scoringPlay": True, "team": {"id": "29"}, "type": {"text": "Dunk Shot"},
                       "coordinate": {"x": 25, "y": 0}},
                      {"shootingPlay": False, "team": {"id": "29"}, "type": {"text": "Rebound"}}]}


def test_summary_becomes_box_team_box_and_shot_rows():
    t = sources.summary_tables(_summary(), 1, 2027, "2026-12-02")
    home = t["team_box"][0]
    assert (home["field_goals_made"], home["field_goals_attempted"], home["team_score"]) == (40.0, 88.0, 97.0)
    assert t["team_box"][1]["total_turnovers"] == 25.0 and home["three_point_field_goals_attempted"] == 35.0
    assert [(r["athlete_id"], r["minutes"], r["did_not_play"]) for r in t["box"]] == [(11, 30.0, False), (12, 0.0, True)]
    assert len(t["shots"]) == 1 and t["shots"][0]["type_text"] == "Dunk Shot" and t["shots"][0]["scoring_play"]


def _schedule(rows):
    return pd.DataFrame([{"game_id": g, "season": 2027, "season_type": 2, "type_abbreviation": "STD",
                          "home_display_name": h, "away_display_name": a,
                          "game_date_time": pd.Timestamp(when, tz="America/New_York"), "status_type_completed": done,
                          "home_score": hs, "away_score": as_, "neutral_site": False, "venue_address_city": "x",
                          "notes_headline": note}
                         for g, h, a, when, done, hs, as_, note in rows])


def test_top_up_adds_finals_and_their_box_scores_without_touching_finished_games():
    raw = {"season": 2027, "schedule": _schedule([
        (1, "Detroit Pistons", "Memphis Grizzlies", "2026-12-01 19:00", True, 100, 99, ""),
        (2, "Detroit Pistons", "Memphis Grizzlies", "2026-12-02 19:00", False, 0, 0, "")]),
        "box": pd.DataFrame({"game_id": [1]}), "team_box": pd.DataFrame({"game_id": [1]}),
        "shots": pd.DataFrame({"game_id": [1]})}
    calls = []

    def fetch(url):
        calls.append(url)
        if "scoreboard" in url:
            day = url[-8:]
            events = {"20261201": [_event(1, (8, "Detroit Pistons"), (29, "Memphis Grizzlies"), 1, 2, "2026-12-02T00:00Z")],
                      "20261202": [_event(2, (8, "Detroit Pistons"), (29, "Memphis Grizzlies"), 97, 90)]}
            return {"events": events.get(day, [])}
        return _summary()

    added = sources.top_up(raw, "2026-12-03", fetch)
    s = raw["schedule"].set_index("game_id")
    assert s.loc[1, "home_score"] == 100                      # already final in the release: left alone
    assert bool(s.loc[2, "status_type_completed"]) and s.loc[2, "home_score"] == 97
    assert added["box_scores"] == 1 and sum("summary" in c for c in calls) == 1
    assert set(raw["team_box"]["game_id"]) == {1, 2} and len(raw["shots"]) == 2


def test_as_of_hides_the_run_date_and_everything_after_it():
    raw = {"schedule": _schedule([
        (1, "Detroit Pistons", "Memphis Grizzlies", "2026-12-01 19:00", True, 100, 99, ""),
        (2, "Detroit Pistons", "Memphis Grizzlies", "2026-12-02 19:00", True, 97, 90, ""),
        (3, "Detroit Pistons", "Memphis Grizzlies", "2026-12-03 19:00", True, 90, 80, "")]),
        "box": pd.DataFrame({"game_id": [1, 2, 3]}), "team_box": pd.DataFrame({"game_id": [1, 2, 3]}),
        "shots": pd.DataFrame({"game_id": [1, 2, 3]}),
        "reports": pd.DataFrame({"report_datetime": pd.to_datetime(["2026-12-01 17:00", "2026-12-02 17:00"])})}
    out = sources.as_of(raw, "2026-12-02", pd.Timestamp("2026-12-02 05:00"))
    s = out["schedule"].set_index("game_id")
    assert list(s["status_type_completed"]) == [True, False, False] and list(s["home_score"]) == [100, 0, 0]
    assert all(list(out[k]["game_id"]) == [1] for k in ("box", "team_box", "shots"))
    assert len(out["reports"]) == 1 and len(raw["box"]) == 3     # the input is not modified


@pytest.mark.parametrize("item,want", [
    ({"status": "Out", "shortComment": "is probable"}, "Out"),
    ({"status": "Suspension"}, "Out"),
    ({"status": "Day-To-Day", "shortComment": "Smith (ankle) is questionable for Friday's game."}, "Questionable"),
    ({"status": "Day-To-Day", "shortComment": "Smith is doubtful to play Friday."}, "Doubtful"),
    ({"status": "Day-To-Day", "shortComment": "Smith is listed as probable."}, "Probable"),
    ({"status": "Day-To-Day", "shortComment": "Smith has been ruled out for Friday."}, "Out"),
    ({"status": "Day-To-Day", "shortComment": "Smith will play Friday."}, "Available"),
    ({"status": "Day-To-Day", "shortComment": "Smith left the game with a sore knee."}, "Questionable"),
])
def test_espn_injury_statuses_map_onto_the_official_report(item, want):
    assert sources.espn_status(item) == want


def test_season_of():
    assert sources.season_of("2026-12-04") == 2027 and sources.season_of("2027-04-11") == 2027
    assert sources.season_of("2026-10-20") == 2027 and sources.season_of("2026-06-13") == 2026


# ---- freshness gate --------------------------------------------------------
def test_injury_freshness_is_stricter_in_the_afternoon():
    last_night = pd.Timestamp("2026-12-03 18:30")
    assert ST.injury_freshness(last_night, "2026-12-04", "am", "x", 10).fresh
    assert not ST.injury_freshness(last_night, "2026-12-04", "pm", "x", 10).fresh
    assert ST.injury_freshness(pd.Timestamp("2026-12-04 13:00"), "2026-12-04", "pm", "x", 10).fresh
    assert not ST.injury_freshness(None, "2026-12-04", "am", "x", 0).fresh


def test_box_freshness_flags_a_final_with_no_box_score():
    spine = pd.DataFrame({"game_id": [1, 2], "played": [True, True],
                          "date": pd.to_datetime(["2026-12-01", "2026-12-02"])})
    raw = {"team_box": pd.DataFrame({"game_id": [1, 2]}), "box": pd.DataFrame({"game_id": [1]})}
    r = ST.box_freshness(raw, spine, "2026-12-03")
    assert not r.fresh and r.age_days == 1
    raw["box"] = pd.DataFrame({"game_id": [1, 2]})
    assert ST.box_freshness(raw, spine, "2026-12-03").fresh


def test_model_columns_are_the_43_and_never_the_closing_line():
    cols = ST.model_columns()
    assert len(cols) == 43 == len(set(cols)) and cols[:3] == ["home_elo", "away_elo", "elo_diff"]
    assert set(FO.AVAIL_F) <= set(cols)
    assert not any("close" in c or "market" in c or "odds" in c for c in cols)


# ---- availability slot -----------------------------------------------------
def _cand():
    return pd.DataFrame({"game_id": [7] * 4, "side": ["home", "home", "away", "away"], "athlete_id": [1, 2, 3, 4],
                         "status": ["Out", "None", "Questionable", "None"], "mpg": [34.0, 20.0, 30.0, 12.0],
                         "exp": [9, 2, 5, 1], "all_star": [1, 0, 1, 0], "team": ["A", "A", "B", "B"]})


def test_availability_default_provider_returns_one_row_per_game():
    out = availability.features(_cand(), np.array([0.0, 1.0, 0.5, 1.0]))
    assert list(out.columns) == ["game_id"] + availability.COLUMNS and len(out) == 1
    row = out.iloc[0]
    assert row["home_all_stars_exp"] == 0.0 and row["away_all_stars_exp"] == 0.5
    assert np.isclose(row["home_avail"], 20 / 54) and np.isclose(row["away_avail"], (15 + 12) / 42)


def test_availability_provider_can_be_swapped_and_is_checked():
    def mine(cand, p_play):
        return pd.DataFrame({"game_id": [7], **{c: [0.9] for c in availability.COLUMNS}})
    assert availability.features(_cand(), np.ones(4), provider=mine).iloc[0]["home_avail"] == 0.9
    with pytest.raises(ValueError):
        availability.features(_cand(), np.ones(4), provider=lambda c, p: pd.DataFrame({"game_id": [7]}))
    with pytest.raises(ValueError):
        availability.features(_cand(), np.ones(4), provider=lambda c, p: pd.concat([mine(c, p)] * 2))


def test_star_status_lists_top_players_who_are_flagged():
    s = availability.star_status(_cand(), [7], {1: "Big Star", 3: "Other Star"}, n=1)
    assert s[(7, "home")]["text"] == "Big Star (Out)" and s[(7, "away")]["text"] == "Other Star (Questionable)"
    assert s[(7, "home")]["placeholder"] is True
    assert availability.star_status(_cand().assign(status="None"), [7], n=2)[(7, "home")]["text"] == "No top player listed"


# ---- predict ---------------------------------------------------------------
def _slate_row(gid, p, run, tip="19:00"):
    row = {c: "" for c in predict.SLATE_COLUMNS}
    row.update(game_id=gid, date="2026-12-04", tip_et=tip, season=2027, home_team="Atlanta Hawks",
               away_team="Philadelphia 76ers", home_abbr="ATL", away_abbr="PHI", neutral=False, run=run,
               model="forest", p_home=p, p_home_elo=0.6, pick="Atlanta Hawks" if p >= 0.5 else "Philadelphia 76ers",
               pick_prob=max(p, 1 - p), model_line=3.0, elo_line=2.0, market_p_home=np.nan, market_line=np.nan,
               p_home_am=np.nan, star_status_placeholder=True)
    return row


def test_the_afternoon_run_keeps_the_morning_pick_and_leaves_tipped_games_alone(tmp_path):
    am = pd.DataFrame([_slate_row(1, 0.55, "am", "13:00"), _slate_row(2, 0.45, "am")])
    saved = predict.persist_slate(am, "2026-12-04", "am", tmp_path)
    assert list(saved["p_home_am"]) == [0.55, 0.45] and list(saved["run"]) == ["am", "am"]
    pm = pd.DataFrame([_slate_row(2, 0.62, "pm")])                    # game 1 has tipped
    out = predict.persist_slate(pm, "2026-12-04", "pm", tmp_path).set_index("game_id")
    assert out.loc[1, "run"] == "am" and out.loc[1, "p_home"] == 0.55          # graded on the morning pick
    assert out.loc[2, "run"] == "pm" and out.loc[2, "p_home"] == 0.62
    assert out.loc[2, "p_home_am"] == 0.45 and out.loc[2, "pick_am"] == "Philadelphia 76ers"
    again = predict.persist_slate(pd.DataFrame([_slate_row(2, 0.70, "pm")]), "2026-12-04", "pm", tmp_path).set_index("game_id")
    assert again.loc[2, "p_home"] == 0.70 and again.loc[2, "p_home_am"] == 0.45


def test_market_is_the_last_snapshot_before_tip_with_the_vig_removed(tmp_path):
    rows = [("2026-12-04 08:00", -150, 130, -3.5), ("2026-12-04 17:00", -200, 170, -5.0), ("2026-12-04 20:00", -900, 600, -12.0)]
    pd.DataFrame([{"Timestamp Pulled": t, "Date of Game (ET)": "2026-12-04 19:00", "Home Team": "Atlanta Hawks",
                   "Away Team": "Philadelphia 76ers", "Avg Home H2H Odds": h, "Avg Away H2H Odds": a,
                   "Avg Home Spread Points": sp} for t, h, a, sp in rows]).to_csv(
        tmp_path / "nba_odds_api_data_2026-12-04-0800.csv", index=False)
    spine = pd.DataFrame({"game_id": [9], "date": [pd.Timestamp("2026-12-04")], "home": ["Atlanta Hawks"],
                          "away": ["Philadelphia 76ers"]})
    m = predict.market(spine, directory=tmp_path).iloc[0]
    assert m["market_line"] == 5.0 and m["market_pulled"] == "2026-12-04 17:00"      # the 20:00 pull is after tip
    home, away = 200 / 300, 100 / 270
    assert np.isclose(m["market_p_home"], home / (home + away))
    early = predict.market(spine, before=pd.Timestamp("2026-12-04 10:00"), directory=tmp_path).iloc[0]
    assert early["market_line"] == 3.5


# ---- grade -----------------------------------------------------------------
def test_grading_matches_a_direct_calculation_and_is_idempotent(tmp_path):
    slate = pd.DataFrame([_slate_row(1, 0.70, "pm"), _slate_row(2, 0.40, "pm"), _slate_row(3, 0.55, "am")])
    slate.to_csv(tmp_path / "slate_2026-12-04.csv", index=False)
    spine = pd.DataFrame({"game_id": [1, 2, 3], "played": [True, True, False],
                          "home_score": [110.0, 100.0, np.nan], "away_score": [100.0, 105.0, np.nan]})
    closing = pd.DataFrame({"game_id": [1], "market_p_home": [0.8]})
    ledger = tmp_path / "grades.csv"
    new = grade.grade_all(spine, "2026-12-05", tmp_path, ledger, closing).set_index("game_id")
    assert list(new.index) == [1, 2]                                     # game 3 has no final yet
    assert np.isclose(new.loc[1, "log_loss"], round(-np.log(0.7), 4)) and new.loc[1, "pick_correct"]
    assert np.isclose(new.loc[2, "log_loss"], round(-np.log(0.6), 4)) and new.loc[2, "pick_correct"]
    assert np.isclose(new.loc[1, "d_ll_close"], round(-np.log(0.7) + np.log(0.8), 4))
    assert pd.isna(new.loc[2, "close_log_loss"]) and new.loc[1, "margin_err"] == 7.0
    assert grade.grade_all(spine, "2026-12-06", tmp_path, ledger, closing).empty      # nothing regraded
    s = grade.ledger_summary("2026-12-05", ledger)
    assert s["graded"] == 2 and s["accuracy"] == 1.0 and s["with_line"] == 1
    assert np.isclose(s["log_loss"], round((-np.log(0.7) - np.log(0.6)) / 2, 4), atol=1e-4)
    assert s["vs_close"]["n"] == 1 and s["on_line_games"]["close_accuracy"] == 1.0
    assert s["rolling"]["7d"]["graded"] == 2


# ---- Elo and the season sim ------------------------------------------------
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
                     "home_score": hs if done else np.nan, "away_score": hs - int(rng.choice([-9, -4, 3, 8, 14])) if done else np.nan})
    s = pd.DataFrame(rows)
    s["home_win"] = (s["home_score"] > s["away_score"]).where(s["played"]).astype(float)
    return s


def test_current_ratings_match_the_replay():
    spine = _league()
    table = elo.run(spine, PARAMS)
    ratings = ST.current_ratings(spine, PARAMS, 2027)
    nxt = spine[~spine["played"]].iloc[0]
    row = table[table["game_id"] == nxt["game_id"]].iloc[0]
    assert np.isclose(ratings[nxt["home"]], row["home_elo"]) and np.isclose(ratings[nxt["away"]], row["away_elo"])
    assert np.isclose(sum(ratings.values()), elo.MEAN * len(ratings))


def test_season_sim_totals_add_up():
    spine = _league()
    f = simulate.simulate(spine, PARAMS, ST.current_ratings(spine, PARAMS, 2027), 2027, n_sims=400, seed=1)
    c = simulate.check(f)
    assert abs(c["exp_wins_total"] - c["games"]) < 0.6 and c["games"] == 150
    assert np.isclose(c["champions"], 1.0, atol=1e-6) and np.isclose(c["conference_champions"], 2.0, atol=1e-6)
    assert np.isclose(c["one_seeds"], 2.0, atol=1e-6) and np.isclose(c["top6"], 12.0, atol=1e-6)
    assert np.isclose(c["playin"], 8.0, atol=1e-6) and np.isclose(c["playoffs"], 16.0, atol=1e-6)
    for t in f["teams"]:
        assert t["p_title"] <= t["p_conf"] <= t["p_playoffs"] <= t["p_top6"] + t["p_playin"] + 1e-9
        assert t["p_one_seed"] <= t["p_top6"] and t["wins_p10"] <= t["exp_wins"] <= t["wins_p90"]
    f2 = simulate.simulate(spine, PARAMS, ST.current_ratings(spine, PARAMS, 2027), 2027, n_sims=400, seed=1,
                           as_of="2030-01-01")
    assert f2["remaining_games"] == 0                       # stale unplayed games are postponements


def test_seeding_breaks_a_tie_on_head_to_head():
    east = [i for i, t in enumerate(NAMES) if CONFERENCE[t] == "East"]
    wins = np.zeros((1, len(NAMES)), np.int16)
    wins[0, east] = np.arange(len(east))                    # a strict order...
    a, b = east[-1], east[-2]
    wins[0, b] = wins[0, a]                                 # ...except the top two are tied
    h2h = np.zeros((1, len(NAMES), len(NAMES)), np.int8)
    h2h[0, b, a] = 3
    h2h[0, a, b] = 1
    order = simulate.seed_conference(wins, np.zeros_like(wins), h2h, 0, np.random.default_rng(0))
    assert order[0, 0] == b and order[0, 1] == a and set(order[0]) == set(east)


def test_best_of_seven_favours_the_stronger_team_and_always_names_a_winner():
    ratings = {t: 1500.0 for t in NAMES}
    ratings[NAMES[0]] = 1800.0
    sim = simulate.Sim(ratings, PARAMS, np.array([8.0]), 2000, 3)
    w = simulate.best_of_seven(sim, np.full(2000, 0), np.full(2000, 1))
    assert set(np.unique(w)) <= {0, 1} and (w == 0).mean() > 0.9


# ---- NBA Cup ---------------------------------------------------------------
def _cup_schedule(final_home_score=0, done=False):
    rows = [(1, "Detroit Pistons", "Boston Celtics", "2026-12-05 19:00", False, 0, 0, "NBA Cup - Quarterfinals"),
            (2, "Atlanta Hawks", "Philadelphia 76ers", "2026-12-04 19:00", True, 120, 101, "NBA Cup - Quarterfinals"),
            (3, "Dallas Mavericks", "San Antonio Spurs", "2026-12-04 21:30", False, 0, 0, "NBA Cup - Quarterfinals"),
            (4, "Portland Trail Blazers", "Memphis Grizzlies", "2026-12-05 22:00", False, 0, 0, "NBA Cup - Quarterfinals"),
            (9, "Detroit Pistons", "Memphis Grizzlies", "2026-11-01 19:00", True, 100, 90, "NBA Cup - Group Play")]
    return _schedule(rows)


def test_cup_sim_honours_finals_and_sums_to_one():
    ratings = {t: 1500.0 for t in NAMES}
    out = cup.simulate_cup(_cup_schedule(), ratings, PARAMS, 2027, np.array([9.0]), n_sims=4000, seed=5)
    t = {r["team"]: r for r in out["teams"]}
    assert np.isclose(sum(r["p_title"] for r in out["teams"]), 1.0, atol=1e-3)
    assert np.isclose(sum(r["p_final"] for r in out["teams"]), 2.0, atol=1e-3)
    assert np.isclose(sum(r["p_semis"] for r in out["teams"]), 4.0, atol=1e-3)
    assert t["Atlanta Hawks"]["p_semis"] == 1.0 and t["Philadelphia 76ers"]["p_semis"] == 0.0
    assert t["Philadelphia 76ers"]["p_title"] == 0.0 and out["live"] and out["next_round"] == "Quarterfinals"
    assert all(r["p_title"] <= r["p_final"] <= r["p_semis"] for r in out["teams"])
    assert t["Detroit Pistons"]["p_semis"] > 0.5              # even ratings: the host has the edge


def test_cup_reports_the_later_rounds_the_schedule_has():
    """A played semi-final comes back with its score and a scheduled one
    with its date, without touching the quarter-final rows."""
    ratings = {t: 1500.0 for t in NAMES}
    assert cup.simulate_cup(_cup_schedule(), ratings, PARAMS, 2027, np.array([9.0]),
                            n_sims=500, seed=5)["later"] == []
    rows = [(1, "Detroit Pistons", "Boston Celtics", "2026-12-05 19:00", True, 103, 117, "NBA Cup - Quarterfinals"),
            (2, "Atlanta Hawks", "Philadelphia 76ers", "2026-12-04 19:00", True, 120, 101, "NBA Cup - Quarterfinals"),
            (3, "Dallas Mavericks", "San Antonio Spurs", "2026-12-04 21:30", True, 90, 99, "NBA Cup - Quarterfinals"),
            (4, "Portland Trail Blazers", "Memphis Grizzlies", "2026-12-05 22:00", True, 88, 102, "NBA Cup - Quarterfinals"),
            (5, "Atlanta Hawks", "Boston Celtics", "2026-12-12 17:30", True, 101, 110, "NBA Cup - Semifinals"),
            (6, "Memphis Grizzlies", "San Antonio Spurs", "2026-12-12 21:00", False, 0, 0, "NBA Cup - Semifinals")]
    out = cup.simulate_cup(_schedule(rows), ratings, PARAMS, 2027, np.array([9.0]), n_sims=500, seed=5)
    assert [g["round"] for g in out["bracket"]] == ["Quarterfinals"] * 4
    east, west = out["later"]
    assert east == {"round": "Semifinals", "home": "Atlanta Hawks", "away": "Boston Celtics",
                    "final": True, "date": "2026-12-12", "game_id": 5, "winner": "Boston Celtics",
                    "home_score": 101, "away_score": 110}
    assert west["final"] is False and west["date"] == "2026-12-12" and "winner" not in west
    t = {r["team"]: r for r in out["teams"]}
    assert t["Boston Celtics"]["p_final"] == 1.0 and t["Atlanta Hawks"]["p_final"] == 0.0


def test_cup_sim_uses_the_forest_number_for_a_game_played_today():
    ratings = {t: 1500.0 for t in NAMES}
    out = cup.simulate_cup(_cup_schedule(), ratings, PARAMS, 2027, np.array([9.0]), today_p={3: 0.05},
                           n_sims=4000, seed=5)
    t = {r["team"]: r for r in out["teams"]}
    game = next(g for g in out["bracket"] if g.get("game_id") == 3)
    assert game["model"] == "forest" and t["San Antonio Spurs"]["p_semis"] > 0.9


def test_cup_seeds_fall_back_to_group_records():
    games = cup.cup_games(_cup_schedule())
    s = cup.seeds(games, 2099)                                 # no published bracket for this season
    assert s["East"][0] == "Detroit Pistons" and s["East"][3] == "Boston Celtics"
    assert s["East"][1] == "Atlanta Hawks" and s["East"][2] == "Philadelphia 76ers"
    assert cup.group_record(games, "Detroit Pistons") == (1, 10)


def test_emails_and_export_render_from_the_committed_payload():
    from nba.daily import emails
    from nba.daily.config import SITE_LATEST
    if not SITE_LATEST.exists():
        pytest.skip("no latest.json yet")
    payload = json.loads(SITE_LATEST.read_text())
    slate = pd.DataFrame(payload["slate"], columns=predict.SLATE_COLUMNS)
    recent = pd.DataFrame(payload["graded_recent"], columns=grade.LEDGER_COLUMNS)
    html = emails.update_html(payload["run_date"], payload, slate, recent, payload["ledger"],
                              payload["futures"], payload["cup"])
    assert "Tonight's games" in html and "Season forecast" in html and "Power ratings" in html
    assert "closing line" in html and html.count("<table") >= 4

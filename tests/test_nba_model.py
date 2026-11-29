"""Tests for the NBA model's building blocks (nba/model/): the spine
filter, the Elo engine, schedule/travel features, the roster walk and the
team-level availability features. All on hand-made frames."""

import numpy as np
import pandas as pd
import pytest

from nba.model import data, elo, features as F

BOS, NYK, LAL, DEN = "Boston Celtics", "New York Knicks", "Los Angeles Lakers", "Denver Nuggets"


def game(gid, date, home, away, hs=None, as_=None, season=2026, neutral=False, city=""):
    played = hs is not None
    d = pd.Timestamp(date)
    return {"game_id": gid, "season": season, "date": d, "tip": d + pd.Timedelta(hours=19),
            "home": home, "away": away, "home_score": hs, "away_score": as_, "neutral": neutral,
            "city": city, "played": played,
            "home_win": (float(hs > as_) if played else np.nan)}


def spine(*games):
    return pd.DataFrame(games)


class TestSpine:
    def test_regular_season_only(self):
        base = {"season": 2026, "neutral_site": False, "venue_address_city": "Boston",
                "status_type_completed": True, "home_score": 110, "away_score": 100,
                "home_display_name": BOS, "away_display_name": NYK,
                "game_date_time": "2025-11-01T19:00:00-04:00"}
        sched = pd.DataFrame([
            {**base, "game_id": 1, "season_type": 2, "type_abbreviation": "STD"},
            {**base, "game_id": 2, "season_type": 3, "type_abbreviation": "RD16"},      # playoffs
            {**base, "game_id": 3, "season_type": 5, "type_abbreviation": "STD"},       # play-in
            {**base, "game_id": 4, "season_type": 2, "type_abbreviation": "CC"},        # Cup final
            {**base, "game_id": 5, "season_type": 2, "type_abbreviation": "ALLSTAR",
             "home_display_name": "Team Stars", "away_display_name": "World"},
            {**base, "game_id": 6, "season_type": 2, "type_abbreviation": "STD",
             "status_type_completed": False, "home_display_name": "Los Angeles Clippers"},
        ])
        s = data.build_spine(sched)
        assert sorted(s["game_id"]) == [1, 6]
        g1 = s[s.game_id == 1].iloc[0]
        assert g1["home_win"] == 1.0 and g1["date"] == pd.Timestamp("2025-11-01")
        g6 = s[s.game_id == 6].iloc[0]
        assert g6["home"] == "LA Clippers" and not g6["played"] and np.isnan(g6["home_win"])

    def test_miles(self):
        assert data.miles(data.ARENAS[BOS], data.ARENAS[BOS]) == 0
        assert data.miles(data.ARENAS[BOS], data.ARENAS[LAL]) == pytest.approx(2600, abs=40)

    def test_all_stars_exclude_rising_stars(self):
        sched = pd.DataFrame([{"game_id": 9, "season": 2025, "type_abbreviation": "ALLSTAR"}])
        box = pd.DataFrame([
            {"game_id": 9, "season": 2025, "athlete_id": 1.0, "team_display_name": "Team Shaq"},
            {"game_id": 9, "season": 2025, "athlete_id": 2.0, "team_display_name": "Team Candace"},
            {"game_id": 7, "season": 2025, "athlete_id": 3.0, "team_display_name": BOS}])
        assert data.all_stars(box, sched) == {2025: {1}}


class TestElo:
    def test_winner_gains_what_loser_drops_and_unplayed_games_do_not_move(self):
        s = spine(game(1, "2025-11-01", BOS, NYK, 120, 100),
                  game(2, "2025-11-03", NYK, BOS),
                  game(3, "2025-11-05", NYK, BOS, 101, 100))
        r = elo.run(s, elo.EloParams(k=20, home_adv=60, carry=0.75))
        assert r.loc[0, ["home_elo", "away_elo"]].tolist() == [1500, 1500]
        assert r.loc[0, "elo_prob"] == pytest.approx(elo.expected(1500, 1500, 60))
        gain = r.loc[1, "away_elo"] - 1500                 # Boston, away in game 2
        assert gain > 0 and r.loc[1, "home_elo"] == pytest.approx(1500 - gain)
        assert r.loc[2, ["home_elo", "away_elo"]].tolist() == r.loc[1, ["home_elo", "away_elo"]].tolist()

    def test_bigger_margin_moves_more_and_neutral_has_no_home_edge(self):
        p = elo.EloParams(k=20, home_adv=60, carry=0.75)
        small = elo.run(spine(game(1, "2025-11-01", BOS, NYK, 101, 100), game(2, "2025-11-03", BOS, NYK)), p)
        big = elo.run(spine(game(1, "2025-11-01", BOS, NYK, 130, 100), game(2, "2025-11-03", BOS, NYK)), p)
        assert big.loc[1, "home_elo"] > small.loc[1, "home_elo"] > 1500
        n = elo.run(spine(game(1, "2025-11-01", BOS, NYK, neutral=True)), p)
        assert n.loc[0, "elo_prob"] == pytest.approx(0.5)

    def test_season_regression(self):
        s = spine(game(1, "2025-04-01", BOS, NYK, 120, 100, season=2025),
                  game(2, "2025-10-25", BOS, NYK, season=2026))
        r = elo.run(s, elo.EloParams(k=20, home_adv=60, carry=0.5))
        end = 1500 + 20 * elo.mov_multiplier(20, 60) * (1 - elo.expected(1500, 1500, 60))
        assert r.loc[1, "home_elo"] == pytest.approx(1500 + 0.5 * (end - 1500))

    def test_tune_returns_the_lowest_log_loss(self):
        rng = np.random.default_rng(0)
        games = [game(i, pd.Timestamp("2025-11-01") + pd.Timedelta(days=i), BOS, NYK,
                      110 + int(rng.integers(0, 20)), 105) for i in range(40)]
        best, table = elo.tune(spine(*games), [2026], {"k": [10, 30], "home_adv": [0, 80], "carry": [0.7]})
        assert len(table) == 4 and table[0]["log_loss"] == min(t["log_loss"] for t in table)
        assert (best.k, best.home_adv) == (table[0]["k"], table[0]["home_adv"])


class TestSchedule:
    def frame(self):
        return F.schedule_features(spine(
            game(1, "2025-11-01", BOS, NYK, 100, 90),          # openers
            game(2, "2025-11-02", LAL, NYK, 100, 90),          # NYK: back-to-back, BOS -> LA
            game(3, "2025-11-06", BOS, LAL, 100, 90),
            game(4, "2026-01-15", BOS, NYK, 100, 90, neutral=True, city="London"),
        )).set_index("game_id")

    def test_openers_are_rested_and_start_from_home(self):
        f = self.frame()
        assert f.loc[1, "home_rest"] == F.REST_CAP and f.loc[1, "home_miles"] == 0
        assert f.loc[1, "away_miles"] == pytest.approx(data.miles(data.ARENAS[NYK], data.ARENAS[BOS]), abs=0.1)

    def test_back_to_back_on_the_road(self):
        f = self.frame()
        assert (f.loc[2, "away_rest"], f.loc[2, "away_b2b"], f.loc[2, "away_b2b_road"]) == (1, 1, 1)
        assert f.loc[2, "away_games_6d"] == 1 and f.loc[2, "home_b2b"] == 0
        leg = data.miles(data.ARENAS[BOS], data.ARENAS[LAL])
        assert f.loc[2, "away_miles"] == pytest.approx(leg, abs=0.1)
        assert f.loc[2, "away_miles_7d"] == pytest.approx(leg + f.loc[1, "away_miles"], abs=0.2)

    def test_rest_is_capped_and_neutral_site_is_travel_for_both(self):
        f = self.frame()
        assert f.loc[3, "home_rest"] == 5 and f.loc[4, "home_rest"] == F.REST_CAP
        assert f.loc[4, "home_miles"] > 3000 and f.loc[4, "away_miles"] > 3000
        assert f.loc[4, "away_b2b_road"] == 0


class TestRosterAndAvailability:
    def setup(self):
        s = spine(game(1, "2025-11-01", BOS, NYK, 100, 90),
                  game(2, "2025-11-03", BOS, NYK, 100, 90),
                  game(3, "2025-11-04", BOS, NYK))                 # not played yet
        pg = pd.DataFrame([
            {"game_id": 1, "team": BOS, "athlete_id": 10, "minutes": 36.0},
            {"game_id": 1, "team": BOS, "athlete_id": 11, "minutes": 0.0},
            {"game_id": 1, "team": NYK, "athlete_id": 20, "minutes": 30.0},
            {"game_id": 2, "team": BOS, "athlete_id": 11, "minutes": 20.0},
            {"game_id": 2, "team": NYK, "athlete_id": 20, "minutes": 34.0},
        ])
        reports = {(2, BOS): {10: "Out"}, (3, BOS): {10: "Questionable", 99: "Out"}}
        exp = {(2026, 10): 12.0, (2026, 11): 1.0, (2026, 20): 8.0}
        stars = {2025: {10}}
        return s, pg, reports, exp, stars, F.schedule_features(s)

    def test_roster_uses_only_earlier_games(self):
        c = F.candidates(*self.setup())
        assert c[c.game_id == 1].empty                         # nothing known before game 1
        g2 = c[(c.game_id == 2) & (c.team == BOS)].set_index("athlete_id")
        assert set(g2.index) == {10, 11}
        assert g2.loc[10, ["status", "mpg", "all_star", "played"]].tolist() == ["Out", 36.0, 1, 0.0]
        assert g2.loc[11, ["status", "mpg", "played"]].tolist() == ["None", 0.0, 1.0]

    def test_unplayed_game_has_features_but_no_outcome(self):
        c = F.candidates(*self.setup())
        g3 = c[(c.game_id == 3) & (c.team == BOS)].set_index("athlete_id")
        assert set(g3.index) == {10, 11, 99}                   # 99 only via the injury report
        assert g3["played"].isna().all() and g3["b2b"].eq(1).all()
        assert g3.loc[11, "mpg"] == 20.0 and g3.loc[10, "status"] == "Questionable"

    def test_team_features(self):
        c = F.candidates(*self.setup())
        p = np.where(c["status"] == "Out", 0.0, 0.9)
        t = F.team_features(c, p).set_index("game_id")
        assert (t.loc[2, "home_veterans"], t.loc[2, "home_all_stars"]) == (1, 1)
        assert t.loc[2, "home_all_stars_exp"] == 0.0           # the one All-Star is Out
        assert t.loc[2, "home_avail"] == pytest.approx(0.0)    # all recent minutes are his
        assert t.loc[2, "away_avail"] == pytest.approx(0.9) and t.loc[2, "away_veterans"] == 1

    def test_play_model_learns_that_out_means_out(self):
        rng = np.random.default_rng(1)
        n = 600
        status = rng.choice(["Out", "None", "Questionable"], n)
        c = pd.DataFrame({"status": status, "mpg": rng.uniform(10, 35, n), "exp": 5.0,
                          "all_star": 0, "b2b": rng.integers(0, 2, n), "road": 0,
                          "played": np.where(status == "Out", 0.0,
                                             np.where(status == "None", 1.0, rng.integers(0, 2, n)))})
        m = F.PlayModel.fit(c)
        p = pd.Series(m.predict(c)).groupby(status).mean()
        assert p["Out"] < 0.1 < p["Questionable"] < p["None"] and p["None"] > 0.9

    def test_report_cutoff(self):
        s = spine(game(1, "2025-11-01", BOS, NYK))
        reports = pd.DataFrame([
            {"season": 2026, "game_date": "2025-11-01", "team": BOS, "person_id": 5.0,
             "current_status": "Questionable", "report_datetime": pd.Timestamp("2025-11-01 13:00")},
            {"season": 2026, "game_date": "2025-11-01", "team": BOS, "person_id": 5.0,
             "current_status": "Out", "report_datetime": pd.Timestamp("2025-11-01 17:30")},
            # After the cut-off (tip is 19:00): must be ignored.
            {"season": 2026, "game_date": "2025-11-01", "team": BOS, "person_id": 5.0,
             "current_status": "Available", "report_datetime": pd.Timestamp("2025-11-01 18:30")},
        ])
        assert F.last_reports(reports, s, {(2026, 5): 50}) == {(1, BOS): {50: "Out"}}


# --------------------------------------------------------------------------
# advanced team stats and form windows
# --------------------------------------------------------------------------
from nba.model import advanced as A  # noqa: E402


def _box(gid, team, tid, pts, fga, fgm, fg3a, fg3m, fta, oreb, dreb, tov):
    return {"game_id": gid, "team_display_name": team, "team_id": tid, "team_score": pts,
            "field_goals_attempted": fga, "field_goals_made": fgm,
            "three_point_field_goals_attempted": fg3a, "three_point_field_goals_made": fg3m,
            "free_throws_attempted": fta, "offensive_rebounds": oreb, "defensive_rebounds": dreb,
            "total_turnovers": tov, "turnovers": tov}


class TestAdvanced:
    def one_game(self):
        s = spine(game(1, "2025-11-01", BOS, NYK, 110, 100))
        box = pd.DataFrame([_box(1, BOS, 2, 110, 90, 40, 40, 15, 20, 10, 35, 12),
                            _box(1, NYK, 18, 100, 85, 38, 30, 10, 25, 8, 30, 14)])
        shots = pd.DataFrame(
            [{"game_id": 1, "team_id": 2, "type_text": "Driving Layup Shot", "scoring_play": True}] * 6
            + [{"game_id": 1, "team_id": 2, "type_text": "Layup Shot", "scoring_play": False}] * 4
            + [{"game_id": 1, "team_id": 2, "type_text": "Cutting Dunk Shot", "scoring_play": True}] * 5
            + [{"game_id": 1, "team_id": 2, "type_text": "Jump Shot", "scoring_play": True}] * 9
            + [{"game_id": 1, "team_id": 2, "type_text": "Tip Shot", "scoring_play": True}] * 2
            + [{"game_id": 1, "team_id": 18, "type_text": "Driving Finger Roll Layup", "scoring_play": True}] * 3)
        return A.team_games(box, shots, s).set_index("team")

    def test_per_100_possessions_share_one_possession_count(self):
        t = self.one_game()
        poss = ((90 - 10 + 12 + 0.44 * 20) + (85 - 8 + 14 + 0.44 * 25)) / 2
        assert t.loc[BOS, "pace"] == pytest.approx(poss) == t.loc[NYK, "pace"]
        assert t.loc[BOS, "off_rtg"] == pytest.approx(100 * 110 / poss)
        assert t.loc[BOS, "def_rtg"] == pytest.approx(t.loc[NYK, "off_rtg"])

    def test_shot_mix_and_rebounding(self):
        t = self.one_game()
        poss = t.loc[BOS, "pace"]
        assert t.loc[BOS, "fg3_rate"] == pytest.approx(40 / 90)
        assert t.loc[BOS, "opp_fg3_rate"] == pytest.approx(30 / 85)
        assert t.loc[BOS, "oreb_pct"] == pytest.approx(10 / (10 + 30))
        assert t.loc[BOS, "opp_oreb_pct"] == pytest.approx(8 / (8 + 35))
        assert t.loc[BOS, "layups"] == pytest.approx(100 * 10 / poss)      # tip-ins are not layups
        assert t.loc[BOS, "layup_pct"] == pytest.approx(0.6)
        assert t.loc[BOS, "dunks"] == pytest.approx(100 * 5 / poss)
        assert t.loc[BOS, "opp_layups"] == pytest.approx(100 * 3 / poss)
        assert t.loc[BOS, "efg"] == pytest.approx((40 + 7.5) / 90)

    def series(self, n=8):
        games = [game(i, pd.Timestamp("2025-11-01") + pd.Timedelta(days=2 * i), BOS, NYK, 100, 90)
                 for i in range(1, n + 1)]
        s = spine(*games, game(99, "2025-12-15", BOS, NYK))
        tg = pd.DataFrame([{"game_id": i, "team": team, "tip": s.loc[i - 1, "tip"], "season": 2026,
                            **{st: float(i if team == BOS else 100 + i) for st in A.STATS}}
                           for i in range(1, n + 1) for team in (BOS, NYK)])
        return s, tg

    def test_a_game_never_sees_its_own_numbers(self):
        s, tg = self.series()
        w = A.window_features(tg, s, tags=("g3", "g5")).set_index("game_id")
        # Going into game 4, the last three games were 1, 2, 3.
        assert w.loc[4, "home_off_rtg_g3"] == pytest.approx(2.0)
        assert w.loc[4, "away_off_rtg_g3"] == pytest.approx(102.0)
        assert np.isnan(w.loc[3, "home_off_rtg_g3"])          # only two games before it
        assert np.isnan(w.loc[5, "home_off_rtg_g5"])          # four games before it
        assert w.loc[6, "home_off_rtg_g5"] == pytest.approx(3.0)
        # The unplayed game gets the latest window.
        assert w.loc[99, "home_off_rtg_g3"] == pytest.approx(7.0)

    def test_season_to_date_does_not_cross_seasons(self):
        s, tg = self.series()
        nxt = spine(game(200, "2026-10-25", BOS, NYK, season=2027))
        both = pd.concat([s, nxt], ignore_index=True)
        w = A.window_features(tg, both, tags=("season", "d365", "g10")).set_index("game_id")
        assert w.loc[99, "home_off_rtg_season"] == pytest.approx(4.5)     # mean of 1..8
        assert np.isnan(w.loc[200, "home_off_rtg_season"])                # new season, no games yet
        assert w.loc[200, "home_off_rtg_d365"] == pytest.approx(4.5)      # the calendar window carries over
        assert w.loc[200, "home_off_rtg_g10"] == pytest.approx(4.5)

    def test_window_columns(self):
        assert len(A.window_columns("g5")) == 2 * len(A.STATS)
        assert A.window_columns("g5")[0] == f"home_{A.STATS[0]}_g5"

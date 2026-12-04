"""Tests for the Champions League fixture parser, structure and forecast."""

import numpy as np
import pandas as pd
import pytest

from soccer.clubs.data import fetch_ucl, ucl
from soccer.clubs.model import ucl_forecast as F

BOX = """===Matchday {md}===
{{{{#invoke:Football box|main
|date       = {{{{Start date|2026|{month}|{day}|df=y}}}}
|time       = 18:45&nbsp;{{{{small|(19:45 [[UTC+03:00|UTC+3]])}}}}
|team1      = [[AEK Athens F.C.|AEK Athens]] {{{{fbaicon|GRE}}}}
|score      = {score}
|team2      = {{{{fbaicon|AUT}}}} [[LASK]]
|goals1     =
*[[Someone|Scorer]] {{{{goal|21}}}}
|stadium    = [[Agia Sophia Stadium]], [[Athens]]
}}}}
"""


class TestParse:
    def _one(self, score, md=3, month=10, day=20):
        rows = fetch_ucl.parse(BOX.format(md=md, month=month, day=day, score=score),
                               "2026-27")
        assert len(rows) == 1
        return rows[0]

    def test_reads_teams_countries_date_and_matchday(self):
        r = self._one("1–0")
        assert (r["home_team"], r["home_country"]) == ("AEK Athens", "GRE")
        # A link with no display text is its own name.
        assert (r["away_team"], r["away_country"]) == ("LASK", "AUT")
        assert r["date"] == "2026-10-20" and r["matchday"] == 3
        assert (r["home_score"], r["away_score"]) == ("1", "0")

    @pytest.mark.parametrize("score", ["2–3", "2-3", "2−3", "2 – 3 "])
    def test_every_dash_editors_use_is_a_score(self, score):
        """En dash, hyphen and minus sign all appear in one article; the
        minus sign alone hid 25 played matches on the first parse."""
        r = self._one(score)
        assert (r["home_score"], r["away_score"]) == ("2", "3")

    def test_a_blank_score_is_an_unplayed_fixture(self):
        r = self._one("")
        assert (r["home_score"], r["away_score"]) == ("", "")

    def test_the_article_title_uses_an_en_dash(self):
        assert fetch_ucl.article_title("2026-27") == \
            "2026–27 UEFA Champions League league phase"


@pytest.fixture(scope="module")
def fixtures():
    return F.load_fixtures()


class TestCommittedFixtures:
    def test_the_file_is_a_whole_league_phase(self, fixtures):
        rows = fixtures.astype({"home_score": object, "away_score": object}) \
            .to_dict("records")
        assert fetch_ucl.problems(rows) == []
        assert len(fixtures) == ucl.CLUBS * ucl.MATCHES_PER_CLUB // 2

    def test_every_club_resolves_to_a_model_name(self, fixtures):
        names = pd.concat([
            fixtures[["home_team", "home_country"]].set_axis(["t", "c"], axis=1),
            fixtures[["away_team", "away_country"]].set_axis(["t", "c"], axis=1),
        ]).drop_duplicates("t")
        for r in names.itertuples():
            league, _, problem = ucl.resolve(r.t, r.c)
            assert problem is None, problem
            # A club from a tracked country carries a league; nobody else does.
            assert (league is not None) == (r.c in ucl.TRACKED_COUNTRIES), r.t

    def test_played_matches_come_before_unplayed_ones(self, fixtures):
        played = fixtures.dropna(subset=["home_score"])
        todo = fixtures[fixtures["home_score"].isna()]
        if len(played) and len(todo):
            assert played["matchday"].max() <= todo["matchday"].min()


class TestStructure:
    def test_paths_cover_positions_one_to_twenty_four_once(self):
        seen = [p for path in ucl.PATHS for group in path for p in group]
        assert sorted(seen) == list(range(1, ucl.PLAYOFF_SPOTS + 1))

    def test_seeded_play_unseeded_and_feed_a_top_eight_pair(self):
        for top, seeded, unseeded in ucl.PATHS:
            assert max(top) <= ucl.DIRECT_SPOTS
            assert ucl.DIRECT_SPOTS < min(seeded) and max(seeded) <= 16
            assert 16 < min(unseeded) and max(unseeded) <= ucl.PLAYOFF_SPOTS
            # 9 plays 24, 10 plays 23, ...: the pairs mirror around 16.5.
            assert sum(seeded) + sum(unseeded) == 2 * 33

    def test_a_tracked_country_club_without_an_alias_is_a_problem(self):
        league, _, problem = ucl.resolve("Newcastle United", "ENG")
        assert league is None and "ucl.TRACKED" in problem

    def test_outsider_spellings_collapse_to_one_name(self):
        assert ucl.outsider_name("FC Porto") == ucl.outsider_name("Porto") == "Porto"
        assert ucl.resolve("Porto", "POR") == (None, "Porto", None)


@pytest.fixture(scope="module")
def state():
    from soccer.clubs.daily.state import build_state
    return build_state()


@pytest.fixture(scope="module")
def out(state, fixtures):
    return F.forecast(fixtures, state.engines, state.history, state.score_params,
                      n_sims=300, seed=3)


class TestForecast:
    def test_every_club_appears_once(self, out):
        assert not out.get("status"), out.get("problems")
        teams = [c["team"] for c in out["clubs"]]
        assert len(teams) == len(set(teams)) == ucl.CLUBS

    def test_each_round_holds_the_right_number_of_clubs(self, out):
        total = lambda key: sum(c[key] for c in out["clubs"])
        assert total("p_top8") == pytest.approx(8, abs=0.02)
        assert total("p_playoff") == pytest.approx(16, abs=0.02)
        assert total("p_r16") == pytest.approx(16, abs=0.02)
        assert total("p_qf") == pytest.approx(8, abs=0.02)
        assert total("p_sf") == pytest.approx(4, abs=0.02)
        assert total("p_final") == pytest.approx(2, abs=0.02)
        assert total("p_title") == pytest.approx(1, abs=0.02)

    def test_probabilities_nest(self, out):
        for c in out["clubs"]:
            assert (c["p_title"] <= c["p_final"] <= c["p_sf"] <= c["p_qf"]
                    <= c["p_r16"] <= c["p_top8"] + c["p_playoff"] + 1e-9)
            assert c["p_top8"] <= c["p_r16"] + 1e-9   # top 8 skip a round
            assert c["p_eliminated"] == pytest.approx(
                1 - c["p_top8"] - c["p_playoff"], abs=1e-3)

    def test_expected_points_sit_between_banked_and_possible(self, out):
        for c in out["clubs"]:
            assert c["played"] + c["remaining"] == ucl.MATCHES_PER_CLUB
            assert c["points"] <= c["exp_points"] <= (
                c["points"] + ucl.WIN_POINTS * c["remaining"])

    def test_the_table_matches_the_fixture_file(self, out, fixtures):
        played = fixtures.dropna(subset=["home_score"])
        assert out["matches_played"] == len(played)
        assert out["matches_played"] + out["remaining_matches"] == len(fixtures)
        assert sum(c["played"] for c in out["clubs"]) == 2 * len(played)
        assert sum(c["goal_diff"] for c in out["clubs"]) == 0
        assert sorted(c["position"] for c in out["clubs"]) == list(range(1, 37))

    def test_only_clubs_outside_the_tracked_leagues_can_be_unrated(self, out):
        rows = {c["team"]: c for c in out["clubs"]}
        for team in out["ratings"]["unrated"]:
            assert rows[team]["league"] is None and not rows[team]["rated"]
            assert rows[team]["country"] not in ucl.TRACKED_COUNTRIES
        assert all(c["rated"] for c in out["clubs"] if c["league"])

    def test_bracket_block_names_candidates_for_all_24_positions(self, out):
        slots = out["bracket"]["slots"]
        assert [s["position"] for s in slots] == list(range(1, 25))
        for s in slots:
            ps = [c["p"] for c in s["candidates"]]
            assert ps == sorted(ps, reverse=True) and ps
        assert len(out["bracket"]["paths"]) == len(ucl.PATHS)

    def test_same_seed_reproduces(self, state, fixtures):
        run = lambda: F.forecast(fixtures, state.engines, state.history,
                                 state.score_params, n_sims=60, seed=9)
        a, b = run(), run()
        assert [c["p_title"] for c in a["clubs"]] == [c["p_title"] for c in b["clubs"]]

    def test_an_unknown_club_stops_the_forecast_with_a_reason(self, state, fixtures):
        broken = fixtures.replace({"home_team": {"Arsenal": "Arsenal Reserves"},
                                   "away_team": {"Arsenal": "Arsenal Reserves"}})
        res = F.forecast(broken, state.engines, state.history, state.score_params,
                         n_sims=10)
        assert res["status"] == "unresolved_clubs"
        assert any("Arsenal Reserves" in p for p in res["problems"])


class TestOutsiderRatings:
    def test_the_fit_lands_inside_the_grid_and_rates_the_usual_suspects(self, state):
        uefa = pd.read_csv(F.UEFA_CSV)
        ratings, fit = F.outsider_ratings(uefa, state.history, 60.0)
        assert fit["prior"] in F.PRIOR_GRID and fit["k"] in F.K_GRID
        # Better than quoting 50% at everyone (0.25), on plenty of matches.
        assert fit["matches"] > 500 and fit["brier"] < 0.25
        for club in ("Porto", "Club Brugge", "Galatasaray", "Sporting CP"):
            assert club in ratings, club
        # A perennial knockout side should rate above the fitted prior.
        assert ratings["Porto"] > fit["prior"]

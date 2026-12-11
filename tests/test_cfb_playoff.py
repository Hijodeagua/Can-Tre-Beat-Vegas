"""Tests for the 12-team College Football Playoff field and bracket
(`CFB/daily/playoff.py`)."""

import json

import pytest

from CFB.daily import playoff
from CFB.daily.config import SITE_LATEST
from CFB.model.elo import INDEPENDENT


def _board(n_power=5, n_other=3):
    """A toy FBS: `n_power` sides in each power conference, `n_other` in
    each of two outside ones, plus one independent. Ratings fall with
    position, power conferences first, so the Elo order is known."""
    ratings, rank = [], 0
    for i in range(n_power):
        for conf in playoff.POWER_CONFERENCES:
            rank += 1
            ratings.append({"team": f"{conf} {i + 1}", "conference": conf,
                            "elo": 2000.0 - 10 * rank, "rank": rank,
                            "wins": 10, "losses": 2})
    rank += 1
    ratings.append({"team": "Indy", "conference": INDEPENDENT,
                    "elo": 2000.0 - 10 * rank, "rank": rank, "wins": 10, "losses": 2})
    for i in range(n_other):
        for conf in ("Sun Belt", "Mid-American"):
            rank += 1
            ratings.append({"team": f"{conf} {i + 1}", "conference": conf,
                            "elo": 2000.0 - 10 * rank, "rank": rank,
                            "wins": 10, "losses": 2})
    return ratings


def _futures(ratings, champions):
    """Season-sim rows in which `champions` (conference -> team) are the
    title favourites."""
    return {"teams": [{
        "team": r["team"], "conference": r["conference"],
        "p_conf_title": (None if r["conference"] == INDEPENDENT
                         else 0.7 if champions.get(r["conference"]) == r["team"]
                         else 0.1),
    } for r in ratings]}


class TestProjectedChampions:
    def test_the_title_favourite_of_each_conference(self):
        ratings = _board()
        champs = playoff.projected_champions(
            _futures(ratings, {"SEC": "SEC 3", "Sun Belt": "Sun Belt 2"})["teams"])
        assert champs["SEC"] == {"team": "SEC 3", "p": 0.7}
        assert champs["Sun Belt"]["team"] == "Sun Belt 2"
        assert INDEPENDENT not in champs


class TestBracketOdds:
    SEEDS = [f"T{i}" for i in range(1, 13)]

    def test_level_sides_split_every_round_evenly(self):
        elo = {t: 1500.0 for t in self.SEEDS}
        out = playoff.bracket_odds(self.SEEDS, elo, home_advantage=0.0)
        by = {t["team"]: t for t in out["teams"]}
        # A bye is worth exactly one round: twice the title chance.
        assert by["T1"]["p_title"] == pytest.approx(1 / 8)
        assert by["T5"]["p_title"] == pytest.approx(1 / 16)
        assert by["T1"]["p_quarterfinal"] == 1.0
        assert by["T12"]["p_quarterfinal"] == pytest.approx(0.5)

    def test_each_round_holds_the_right_number_of_sides(self):
        elo = {t: 1900.0 - 25 * i for i, t in enumerate(self.SEEDS)}
        out = playoff.bracket_odds(self.SEEDS, elo, home_advantage=60.0)
        total = lambda key: sum(t[key] for t in out["teams"])
        assert total("p_quarterfinal") == pytest.approx(8.0, abs=1e-3)
        assert total("p_semifinal") == pytest.approx(4.0, abs=1e-3)
        assert total("p_final") == pytest.approx(2.0, abs=1e-3)
        assert total("p_title") == pytest.approx(1.0, abs=1e-3)
        for t in out["teams"]:
            assert (t["p_title"] <= t["p_final"] <= t["p_semifinal"]
                    <= t["p_quarterfinal"] <= 1.0)

    def test_first_round_is_on_campus_and_pairs_five_with_twelve(self):
        elo = {t: 1500.0 for t in self.SEEDS}
        out = playoff.bracket_odds(self.SEEDS, elo, home_advantage=60.0)
        pairs = {(g["high_seed"], g["low_seed"]): g for g in out["first_round"]}
        assert set(pairs) == {(5, 12), (6, 11), (7, 10), (8, 9)}
        # Level ratings, so anything above a coin flip is the home field.
        assert all(g["p_high"] > 0.5 for g in pairs.values())
        assert pairs[(8, 9)]["winner_meets_seed"] == 1
        assert pairs[(5, 12)]["winner_meets_seed"] == 4
        assert pairs[(7, 10)]["winner_meets_seed"] == 2
        assert pairs[(6, 11)]["winner_meets_seed"] == 3

    def test_one_and_two_can_only_meet_in_the_final(self):
        """Give seeds 1 and 2 an unbeatable rating: both must reach the
        final, which only works if they are in opposite halves."""
        elo = {t: 1000.0 for t in self.SEEDS}
        elo["T1"] = elo["T2"] = 4000.0
        by = {t["team"]: t for t in
              playoff.bracket_odds(self.SEEDS, elo, 0.0)["teams"]}
        assert by["T1"]["p_final"] == pytest.approx(1.0, abs=1e-3)
        assert by["T2"]["p_final"] == pytest.approx(1.0, abs=1e-3)

    def test_rejects_a_field_that_is_not_twelve(self):
        with pytest.raises(ValueError):
            playoff.bracket_odds(self.SEEDS[:11], {t: 1500.0 for t in self.SEEDS}, 0.0)

    def test_a_played_game_is_a_certainty_not_a_probability(self):
        """The 12 seed wins at the 5 seed: it is in the quarterfinal for
        sure, the 5 seed is out of every later round, and the game comes
        back with its score."""
        elo = {t: 1900.0 - 25 * i for i, t in enumerate(self.SEEDS)}
        played = [{"home": "T5", "away": "T12", "home_points": 17, "away_points": 24,
                   "date": "2026-12-19"}]
        out = playoff.bracket_odds(self.SEEDS, elo, 60.0, played)
        by = {t["team"]: t for t in out["teams"]}
        assert by["T12"]["p_quarterfinal"] == 1.0
        assert by["T5"]["p_quarterfinal"] == 0.0 == by["T5"]["p_title"]
        game = next(g for g in out["first_round"] if g["high_seed"] == 5)
        assert game["p_high"] == 0.0
        assert game["result"] == {"winner": "T12", "loser": "T5", "winner_points": 24,
                                  "loser_points": 17, "date": "2026-12-19"}
        # The other first-round games are still to play.
        assert [g["result"] for g in out["first_round"] if g["high_seed"] != 5] == [None] * 3
        assert sum(t["p_title"] for t in out["teams"]) == pytest.approx(1.0, abs=1e-3)

    def test_later_rounds_report_their_results_in_bracket_order(self):
        elo = {t: 1500.0 for t in self.SEEDS}
        g = lambda home, away, hp, ap: {"home": home, "away": away, "home_points": hp,
                                        "away_points": ap, "date": "2027-01-01"}
        played = [g("T8", "T9", 30, 20), g("T5", "T12", 21, 3),
                  g("T7", "T10", 10, 13), g("T6", "T11", 20, 10),
                  g("T1", "T8", 21, 28),      # quarterfinal: 1 v the 8/9 winner
                  g("T4", "T5", 28, 24),      # quarterfinal: 4 v the 5/12 winner
                  g("T10", "T2", 3, 35),      # quarterfinal: 2 v the 7/10 winner
                  g("T4", "T8", 14, 7)]       # semifinal in the 1/4 half
        out = playoff.bracket_odds(self.SEEDS, elo, 0.0, played)
        games = out["games"]
        assert [q and q["winner"] for q in games["quarterfinals"]] == ["T8", "T4", "T2", None]
        assert [s and s["winner"] for s in games["semifinals"]] == ["T4", None]
        assert games["final"] is None
        by = {t["team"]: t for t in out["teams"]}
        assert by["T4"]["p_final"] == 1.0 and by["T4"]["p_title"] == pytest.approx(0.5)
        assert by["T1"]["p_semifinal"] == 0.0 and by["T8"]["p_final"] == 0.0
        assert by["T2"]["p_semifinal"] == 1.0 and by["T2"]["p_final"] == pytest.approx(0.5)

        # Played to the end: the champion is certain and the final has a score.
        played += [g("T3", "T6", 24, 21), g("T2", "T3", 17, 10), g("T2", "T4", 31, 30)]
        out = playoff.bracket_odds(self.SEEDS, elo, 0.0, played)
        assert [s["winner"] for s in out["games"]["semifinals"]] == ["T4", "T2"]
        assert out["games"]["final"]["winner"] == "T2"
        assert out["games"]["final"]["loser_points"] == 30
        by = {t["team"]: t for t in out["teams"]}
        assert by["T2"]["p_title"] == 1.0 and by["T4"]["p_title"] == 0.0

    def test_a_game_outside_the_field_is_ignored(self):
        elo = {t: 1500.0 for t in self.SEEDS}
        played = [{"home": "T5", "away": "Somebody Else", "home_points": 3,
                   "away_points": 40, "date": "2026-12-19"}]
        out = playoff.bracket_odds(self.SEEDS, elo, 0.0, played)
        assert all(g["result"] is None for g in out["first_round"])
        assert {t["team"]: t for t in out["teams"]}["T5"]["p_quarterfinal"] == pytest.approx(0.5)


class TestCommitteeField:
    def _build(self, top25, champions, unranked_order=()):
        ratings = _board()
        futures = _futures(ratings, champions)
        rankings = {"season": 2026, "release": "2026-11-24", "top25": top25,
                    "unranked_champion_order": list(unranked_order)}
        return playoff.build(ratings, futures, 60.0, rankings, 2026)["brackets"]["committee"]

    CHAMPS = {"SEC": "SEC 1", "Big Ten": "Big Ten 1", "Big 12": "Big 12 1",
              "ACC": "ACC 4", "Sun Belt": "Sun Belt 1", "Mid-American": "Mid-American 1"}
    # Top 12 are the first three of every power conference; the ACC
    # champion (ACC 4) and both outside champions are ranked lower or not
    # at all.
    TOP = [f"{c} {i}" for i in (1, 2, 3) for c in playoff.POWER_CONFERENCES] + ["ACC 4"]

    def test_five_highest_ranked_champions_get_in_and_bump_the_last_at_large(self):
        b = self._build(self.TOP, self.CHAMPS, unranked_order=["Mid-American 1"])
        teams = [f["team"] for f in b["field"]]
        auto = [f["team"] for f in b["field"] if f["bid"] == "auto"]
        assert len(teams) == 12 and len(auto) == playoff.AUTO_BIDS
        # ACC 4 is ranked 13th but is a champion; the committee's stated
        # order puts Mid-American 1 ahead of Sun Belt 1 for the last bid.
        assert set(auto) == {"SEC 1", "Big Ten 1", "Big 12 1", "ACC 4", "Mid-American 1"}
        assert "Sun Belt 1" not in teams
        # Two champions from outside the top 12 displaced ranks 11 and 12.
        assert [f["team"] for f in b["first_out"]][:2] == ["Big 12 3", "ACC 3"]

    def test_seeding_follows_the_ranking_with_unranked_champions_last(self):
        b = self._build(self.TOP, self.CHAMPS, unranked_order=["Mid-American 1"])
        assert [f["team"] for f in b["field"]][:4] == self.TOP[:4]
        assert [f["team"] for f in b["field"]][-2:] == ["ACC 4", "Mid-American 1"]
        assert b["field"][-1]["committee_rank"] is None
        assert [f["seed"] for f in b["field"]] == list(range(1, 13))

    def test_unranked_champions_fall_back_to_elo_when_the_committee_gave_no_order(self):
        b = self._build(self.TOP, self.CHAMPS)
        # Sun Belt 1 is rated above Mid-American 1 on the toy board.
        assert b["field"][-1]["team"] == "Sun Belt 1"

    def test_a_ranking_for_another_season_is_ignored(self):
        ratings = _board()
        out = playoff.build(ratings, _futures(ratings, self.CHAMPS), 60.0,
                            {"season": 2025, "top25": self.TOP}, 2026)
        assert "committee" not in out["brackets"]
        assert "elo" in out["brackets"]

    def test_an_unknown_name_is_reported_and_no_bracket_is_drawn(self):
        ratings = _board()
        out = playoff.build(ratings, _futures(ratings, self.CHAMPS), 60.0,
                            {"season": 2026, "top25": ["Nowhere State"] + self.TOP},
                            2026)
        assert any("Nowhere State" in p for p in out["problems"])
        assert "committee" not in out["brackets"]


class TestAnnouncedField:
    """Once the committee has announced the bracket, the file's `field`
    is the bracket: its seeds are used as given."""
    CHAMPS = TestCommitteeField.CHAMPS
    TOP = TestCommitteeField.TOP
    # What the rule reads off TOP, with two seeds swapped by the committee.
    FIELD = (TOP[:2] + [TOP[3], TOP[2]] + TOP[4:10]
             + ["ACC 4", "Mid-American 1"])

    def _build(self, field, results=None, release="2026-12-06", schedule=None):
        ratings = _board()
        rankings = {"season": 2026, "release": release, "top25": self.TOP,
                    "unranked_champion_order": ["Mid-American 1"], "field": field}
        if schedule:
            rankings["schedule"] = schedule
        return playoff.build(ratings, _futures(ratings, self.CHAMPS), 60.0, rankings,
                             2026, results)

    def test_the_announced_seeds_are_used_as_given(self):
        out = self._build(self.FIELD)
        b = out["brackets"]["committee"]
        assert [f["team"] for f in b["field"]] == self.FIELD
        assert [f["seed"] for f in b["field"]] == list(range(1, 13))
        assert out["committee_ranking"]["official"] is True
        # Labels still come from the rule: five champions, seven at-large.
        assert {f["team"] for f in b["field"] if f["bid"] == "auto"} == {
            "SEC 1", "Big Ten 1", "Big 12 1", "ACC 4", "Mid-American 1"}
        # The swapped seeds keep their committee ranks.
        assert b["field"][2]["committee_rank"] == 4 and b["field"][3]["committee_rank"] == 3
        assert [f["team"] for f in b["first_out"]][:2] == ["Big 12 3", "ACC 3"]

    def test_a_ranking_without_a_field_is_not_official(self):
        ratings = _board()
        out = playoff.build(ratings, _futures(ratings, self.CHAMPS), 60.0,
                            {"season": 2026, "release": "2026-11-24", "top25": self.TOP,
                             "schedule": {"final": {"name": "x"}}}, 2026)
        assert out["committee_ranking"]["official"] is False
        assert out["schedule"] is None

    def test_a_field_that_is_not_twelve_known_sides_draws_no_bracket(self):
        for bad in (self.FIELD[:11], self.FIELD[:11] + [self.FIELD[0]],
                    self.FIELD[:11] + ["Nowhere State"]):
            out = self._build(bad)
            assert out["problems"] and "committee" not in out["brackets"]

    def test_only_games_after_the_announcement_count(self):
        """Seeds 5 and 12 also met in the regular season; only the playoff
        game decides the bracket, and only the committee's bracket."""
        five, twelve = self.FIELD[4], self.FIELD[11]
        game = lambda date, hp, ap: {"home": five, "away": twelve, "home_points": hp,
                                     "away_points": ap, "date": date}
        early = self._build(self.FIELD, [game("2026-10-10", 10, 20)])
        fr = next(g for g in early["brackets"]["committee"]["first_round"]
                  if g["high_seed"] == 5)
        assert fr["result"] is None and 0.0 < fr["p_high"] < 1.0

        out = self._build(self.FIELD, [game("2026-10-10", 10, 20), game("2026-12-19", 27, 13)])
        fr = next(g for g in out["brackets"]["committee"]["first_round"]
                  if g["high_seed"] == 5)
        assert fr["result"]["winner"] == five and fr["p_high"] == 1.0
        # The model's own field is a different bracket: nothing is decided.
        assert all(g["result"] is None for g in out["brackets"]["elo"]["first_round"])

    def test_the_schedule_comes_through_with_an_official_field(self):
        schedule = {"final": {"name": "National Championship", "date": "2027-01-25"}}
        assert self._build(self.FIELD, schedule=schedule)["schedule"] == schedule


class TestEloField:
    def _field(self, champions):
        ratings = _board()
        return playoff.build(ratings, _futures(ratings, champions), 60.0)["brackets"]["elo"]

    def test_plain_top_twelve_when_every_protected_side_is_already_in(self):
        b = self._field({c: f"{c} 1" for c in playoff.POWER_CONFERENCES})
        elo_order = [r["team"] for r in _board()]
        # Eleven by rating, and the best outside side in the last place.
        assert [f["team"] for f in b["field"]][:11] == elo_order[:11]
        last = b["field"][-1]
        assert last["team"] == "Sun Belt 1"
        assert last["bid"] == "top_non_power" and last["protected_in"]

    def test_a_low_rated_power_champion_takes_the_last_unprotected_place(self):
        champs = {c: f"{c} 1" for c in playoff.POWER_CONFERENCES}
        champs["ACC"] = "ACC 5"          # 20th by rating
        b = self._field(champs)
        teams = [f["team"] for f in b["field"]]
        elo_order = [r["team"] for r in _board()]
        assert "ACC 5" in teams and "Sun Belt 1" in teams
        # Ten on rating alone now; the 11th and 12th by rating are out.
        assert teams[:10] == elo_order[:10]
        assert [f["team"] for f in b["first_out"]][:2] == elo_order[10:12]
        row = next(f for f in b["field"] if f["team"] == "ACC 5")
        assert row["bid"] == "power_champion" and row["protected_in"]

    def test_the_independent_is_at_large_not_the_outside_place(self):
        b = self._field({c: f"{c} 1" for c in playoff.POWER_CONFERENCES})
        assert all(f["team"] != "Indy" or f["bid"] == "at_large" for f in b["field"])
        assert next(f for f in b["field"]
                    if f["bid"] == "top_non_power")["conference"] == "Sun Belt"

    def test_seeded_by_rating(self):
        b = self._field({c: f"{c} 1" for c in playoff.POWER_CONFERENCES})
        elos = [f["elo"] for f in b["field"]]
        assert elos == sorted(elos, reverse=True)


def _published(latest):
    """(futures, champions) as the committed site JSON has them. While the
    season is being simulated the champions come from the futures; once
    it is over there are no futures and the playoff block's own decided
    champions are the source."""
    if latest["futures"].get("teams"):
        return latest["futures"], playoff.projected_champions(latest["futures"]["teams"])
    return None, {conf: {"team": c["team"], "p": c["p"]} for conf, c in latest["playoff"]["champions"].items()}


class TestBuild:
    def test_nothing_without_a_season_simulation(self):
        assert playoff.build(_board(), None, 60.0) is None
        assert playoff.build(_board(), {"status": "no_games"}, 60.0) is None

    def test_the_ranking_on_file_fits_the_published_board(self):
        """Every team in the committed committee ranking has to be a name
        the FBS board uses, or the committee bracket silently disappears
        from the site."""
        latest = json.loads(SITE_LATEST.read_text(encoding="utf-8"))
        rankings = playoff.load_rankings()
        if rankings is None or rankings["season"] != latest["season"]:
            pytest.skip("no committee ranking on file for the published season")
        assert len(rankings["top25"]) == len(set(rankings["top25"])) == 25
        futures, champions = _published(latest)
        out = playoff.build(latest["ratings"], futures,
                            latest["params"]["home_advantage"], rankings,
                            latest["season"], champions=None if futures else champions)
        assert out["problems"] == []
        for kind in ("committee", "elo"):
            b = out["brackets"][kind]
            assert len({f["team"] for f in b["field"]}) == playoff.FIELD_SIZE
            assert sum(f["p_title"] for f in b["field"]) == pytest.approx(1.0, abs=1e-3)
            # Every power-conference champion is in either field.
            in_field = {f["team"] for f in b["field"]}
            for conf in playoff.POWER_CONFERENCES:
                assert out["champions"][conf]["team"] in in_field

    def test_an_announced_field_on_file_agrees_with_its_own_ranking(self):
        """The announced bracket and the final ranking are typed in
        separately; the selection rule applied to the ranking has to give
        the same twelve in the same order, or one of the two is mistyped."""
        latest = json.loads(SITE_LATEST.read_text(encoding="utf-8"))
        rankings = playoff.load_rankings()
        if (rankings is None or rankings["season"] != latest["season"]
                or not rankings.get("field")):
            pytest.skip("no announced field on file for the published season")
        elo = {r["team"]: float(r["elo"]) for r in latest["ratings"]}
        _, champions = _published(latest)
        ruled, _, problems = playoff.committee_field(rankings, champions, elo)
        assert problems == []
        assert [e["team"] for e in ruled] == rankings["field"]

    def test_the_schedule_on_file_covers_the_bracket(self):
        rankings = playoff.load_rankings()
        schedule = (rankings or {}).get("schedule")
        if not schedule:
            pytest.skip("no playoff schedule on file")
        hosts = {high for _, (high, _) in playoff.QUARTERFINALS}
        byes = {bye for bye, _ in playoff.QUARTERFINALS}
        assert {g["host_seed"] for g in schedule["first_round"]} == hosts
        assert {g["bye_seed"] for g in schedule["quarterfinals"]} == byes
        assert len(schedule["semifinals"]) == 2 and schedule["final"]["date"]


class TestPlayoffOnly:
    """Round 6: once the regular season and the conference title games
    are played there is no season simulation. The champions are who won,
    and the bracket is built from them and the announced field alone."""
    CHAMPS = TestCommitteeField.CHAMPS
    FIELD = TestAnnouncedField.FIELD

    def _build(self, results=None):
        ratings = _board()
        rankings = {"season": 2026, "release": "2026-12-06", "top25": TestCommitteeField.TOP,
                    "unranked_champion_order": ["Mid-American 1"], "field": self.FIELD}
        champions = {conf: {"team": team, "p": 1.0} for conf, team in self.CHAMPS.items()}
        return ratings, playoff.build(ratings, None, 60.0, rankings, 2026, results, champions=champions)

    def test_the_bracket_is_the_same_one_the_simulation_would_have_led_to(self):
        ratings, out = self._build()
        with_sim = playoff.build(ratings, _futures(ratings, self.CHAMPS), 60.0,
                                 {"season": 2026, "release": "2026-12-06", "top25": TestCommitteeField.TOP,
                                  "unranked_champion_order": ["Mid-American 1"], "field": self.FIELD}, 2026)
        a, b = out["brackets"]["committee"], with_sim["brackets"]["committee"]
        assert [f["team"] for f in a["field"]] == self.FIELD
        assert [(f["team"], f["p_title"]) for f in a["field"]] == [(f["team"], f["p_title"]) for f in b["field"]]
        assert a["first_round"] == b["first_round"]
        assert all(c["p"] == 1.0 for c in out["champions"].values())       # decided, not projected
        assert abs(sum(f["p_title"] for f in a["field"]) - 1.0) < 2e-3

    def test_a_played_playoff_game_moves_every_teams_odds(self):
        five, twelve = self.FIELD[4], self.FIELD[11]
        _, before = self._build()
        _, after = self._build([{"home": five, "away": twelve, "home_points": 13, "away_points": 27,
                                 "date": "2026-12-19"}])
        b = {f["team"]: f for f in before["brackets"]["committee"]["field"]}
        a = {f["team"]: f for f in after["brackets"]["committee"]["field"]}
        assert a[five]["p_title"] == 0.0 and a[twelve]["p_title"] > b[twelve]["p_title"]
        assert a[twelve]["p_quarterfinal"] == 1.0 and a[five]["p_quarterfinal"] == 0.0
        assert abs(sum(f["p_title"] for f in a.values()) - 1.0) < 2e-3
        four = self.FIELD[3]                                # the seed waiting for the 5 v 12 winner
        assert a[four]["p_semifinal"] != b[four]["p_semifinal"]

    def test_nothing_is_built_without_champions_or_a_simulation(self):
        assert playoff.build(_board(), None, 60.0) is None
        assert playoff.build(_board(), None, 60.0, champions={}) is not None      # the Elo field needs none

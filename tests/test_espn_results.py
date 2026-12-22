"""ESPN finals: the scoreboard parser, the fetch's fallback behaviour, and
its place in the results overlay. All offline."""

from __future__ import annotations

import csv
from datetime import date

import pytest

from soccer.clubs.daily import run
from soccer.clubs.data import espn_results as er, results_overlay as ro
from soccer.clubs.data.leagues import season_for_date

SEASON = "2026-27"


def event(home, away, score=(2, 1), status="STATUS_FULL_TIME",
          when="2026-12-19T15:00Z", year=2026):
    side = lambda ha, name, s: {"homeAway": ha, "team": {"displayName": name}, "score": str(s)}
    return {"id": f"{home}-{away}", "date": when, "season": {"year": year},
            "competitions": [{"status": {"type": {"name": status}},
                              "competitors": [side("home", home, score[0]),
                                              side("away", away, score[1])]}]}


def parse(*events, league="epl"):
    return er.parse_scoreboard({"events": list(events)}, league, SEASON)


class TestParse:
    def test_final_is_written_under_our_names(self):
        rows, unknown = parse(event("Arsenal", "Chelsea"))
        assert rows == [{"league": "epl", "season": SEASON, "date": "2026-12-19",
                         "home_team": "Arsenal FC", "away_team": "Chelsea FC",
                         "home_score": 2, "away_score": 1}]
        assert unknown == set()

    def test_sides_come_from_home_away_not_from_order(self):
        e = event("Arsenal", "Chelsea")
        e["competitions"][0]["competitors"].reverse()
        assert parse(e)[0][0]["home_team"] == "Arsenal FC"

    @pytest.mark.parametrize("status", [
        "STATUS_FIRST_HALF", "STATUS_HALFTIME", "STATUS_SECOND_HALF",
        "STATUS_SCHEDULED", "STATUS_POSTPONED", "STATUS_ABANDONED", "STATUS_CANCELED"])
    def test_unfinished_match_is_not_a_row(self, status):
        assert parse(event("Arsenal", "Chelsea", status=status)) == ([], set())

    def test_unknown_club_is_reported_and_skipped(self):
        rows, unknown = parse(event("Arsenal", "Arsenal U21"), event("Everton", "Fulham"))
        assert [r["home_team"] for r in rows] == ["Everton FC"]
        assert unknown == {"Arsenal U21"}

    def test_final_without_a_score_is_left_for_the_next_run(self):
        assert parse(event("Arsenal", "Chelsea", score=("", "")))[0] == []

    def test_other_seasons_on_the_same_board_are_ignored(self):
        assert parse(event("Arsenal", "Chelsea", when="2026-03-01T15:00Z", year=2025))[0] == []

    @pytest.mark.parametrize("utc,league,day", [
        ("2026-08-21T23:30Z", "la_liga", "2026-08-22"),     # 01:30 in Madrid
        ("2026-08-21T23:30Z", "epl", "2026-08-22"),         # 00:30 BST
        ("2026-12-19T23:30Z", "epl", "2026-12-19"),         # GMT in winter
        ("2026-12-19T23:30Z", "serie_a", "2026-12-20"),     # CET in winter
        ("2026-12-19T20:00Z", "ligue_1", "2026-12-19")])
    def test_date_is_the_local_one(self, utc, league, day):
        assert er.local_date(utc, league) == day


class TestAliases:
    def test_every_name_is_one_results_csv_uses(self):
        with ro.RESULTS_CSV.open(encoding="utf-8") as f:
            known = {}
            for r in csv.DictReader(f):
                known.setdefault(r["league"], set()).add(r["home_team"])
        english = known["epl"] | known["championship"]
        for league, table in er.ESPN_ALIASES.items():
            names = english if league in ("epl", "championship") else known[league]
            assert set(table.values()) <= names, league

    def test_two_espn_names_never_share_a_club(self):
        for league, table in er.ESPN_ALIASES.items():
            assert len(set(table.values())) == len(table), league


class TestMain:
    @pytest.fixture
    def out(self, tmp_path):
        """A committed file holding one Premier League final."""
        path = tmp_path / "espn_results.csv"
        season = season_for_date(date.today().isoformat())
        path.write_text(",".join(er.COLUMNS) + "\n"
                        f"epl,{season},{season[:4]}-08-22,Arsenal FC,Fulham FC,1,0\n",
                        encoding="utf-8")
        return path

    def _serve(self, monkeypatch, respond):
        monkeypatch.setattr(er, "_get", lambda session, url, **kw: respond(url, kw["dates"]))

    def test_espn_down_keeps_the_committed_rows(self, out, monkeypatch, capsys):
        def down(url, year):
            raise RuntimeError("ESPN 503")
        self._serve(monkeypatch, down)
        before = out.read_bytes()
        assert er.main([], out) == 1
        assert out.read_bytes() == before
        assert "ESPN 503" in capsys.readouterr().out

    def test_one_league_down_costs_only_that_league(self, out, monkeypatch):
        start = int(season_for_date(date.today().isoformat())[:4])

        def respond(url, year):
            if "eng.1" in url:
                raise RuntimeError("ESPN 503")
            if year != start:
                return {"events": []}
            return {"events": [event("Lecce", "Como", when=f"{start}-08-23T18:45Z", year=start)]}
        self._serve(monkeypatch, respond)
        assert er.main(["--leagues", "epl", "serie_a"], out) == 0
        assert [(r["league"], r["home_team"]) for r in er.read_committed(out)] == [
            ("epl", "Arsenal FC"), ("serie_a", "US Lecce")]

    def test_short_response_does_not_shrink_the_file(self, out, monkeypatch):
        self._serve(monkeypatch, lambda url, year: {"events": []})
        before = out.read_bytes()
        assert er.main(["--leagues", "epl"], out) == 1
        assert out.read_bytes() == before

    def test_half_a_season_is_never_written(self, monkeypatch):
        def respond(url, year):
            if year == 2027:
                raise RuntimeError("ESPN 503")
            return {"events": [event("Arsenal", "Chelsea")]}
        self._serve(monkeypatch, respond)
        with pytest.raises(RuntimeError):
            er.fetch_league("epl", SEASON, None, date(2027, 1, 5))
        assert len(er.fetch_league("epl", SEASON, None, date(2026, 12, 21))[0]) == 1


class TestOverlay:
    FIXTURE = {"date": "2026-12-20", "season": SEASON, "league": "epl",
               "home_team": "Arsenal FC", "away_team": "Chelsea FC",
               "home_score": "", "away_score": ""}

    def _apply(self, earlier=()):
        espn = [{**r, "home_score": str(r["home_score"]), "away_score": str(r["away_score"])}
                for r in parse(event("Arsenal", "Chelsea"))[0]]     # as read back from the CSV
        return ro.apply([dict(self.FIXTURE)],
                        [("football-data", list(earlier)), ("espn", espn)], log=lambda *_: None)

    def _fd(self, hs, as_):
        return {**self.FIXTURE, "home_score": hs, "away_score": as_}

    def test_fills_what_the_others_have_not(self):
        rows, rep = self._apply()
        assert (rows[0]["home_score"], rows[0]["away_score"], rows[0]["date"]) == (
            "2", "1", "2026-12-19")
        assert rep["sources"]["espn"]["filled"] == 1

    def test_agreement_is_counted(self):
        _, rep = self._apply([self._fd("2", "1")])
        assert rep["sources"]["espn"]["agree"] == 1 and rep["conflicts"] == []

    def test_conflict_keeps_the_earlier_score_and_is_logged(self):
        rows, rep = self._apply([self._fd("3", "1")])
        assert (rows[0]["home_score"], rows[0]["away_score"]) == ("3", "1")
        assert rep["conflicts"][0]["source"] == "espn"
        assert rep["conflicts"][0]["source_score"] == [2, 1]

    def test_espn_is_last_in_precedence(self):
        assert [name for name, _ in ro.default_sources()] == [
            "understat", "football-data", "espn"]


def test_daily_run_survives_a_failed_fetch_and_fetches_before_the_merge(monkeypatch):
    ran = []

    class Failed:
        returncode = 1

    monkeypatch.setattr(run.subprocess, "run", lambda cmd, **kw: ran.append(cmd[-1]) or Failed())
    run.refresh_data()
    assert ran.index("soccer.clubs.data.espn_results") < ran.index("soccer.clubs.data.fetch_results")
    assert ran[-1] == "soccer.clubs.data.fetch_shots"       # nothing aborted the list

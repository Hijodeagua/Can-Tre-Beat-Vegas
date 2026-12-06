"""Tests for the ESPN box-score player export
(soccer/clubs/data/espn_players.py), on payloads cut down from the
scoreboard, match summary and roster responses. No network: everything
between the fetch and the file is pure."""

import json

from soccer.clubs.data import espn_players as e
from soccer.clubs.data import understat_players as up


def _stat(**values):
    return [{"name": k, "value": float(v)} for k, v in values.items()]


def _play(minute, **flags):
    return {"clock": {"displayValue": minute}, **flags}


def _man(pid, name, pos, *, starter=False, came_on=False, went_off=False, plays=(), **stats):
    stats.setdefault("appearances", 1 if starter or came_on else 0)
    return {"athlete": {"id": str(pid), "displayName": name}, "starter": starter,
            "subbedIn": came_on, "subbedOut": went_off, "position": {"abbreviation": pos},
            "plays": list(plays), "stats": _stat(**stats)}


def _summary():
    home = [
        _man(1, "Keeper One", "G", starter=True, saves=4, goalsConceded=1),
        _man(2, "Back Two", "CD-L", starter=True, went_off=True, yellowCards=1,
             plays=[_play("31'", yellowCard=True), _play("60'", substitution=True)]),
        _man(3, "Striker Three", "F", starter=True, totalGoals=2, totalShots=5, shotsOnTarget=3,
             foulsSuffered=4, goalsConceded=1,
             plays=[_play("12'", scoringPlay=True, didScore=True, penaltyKick=True),
                    _play("70'", scoringPlay=True, didScore=True, penaltyKick=False)]),
        _man(4, "Sub Four", "SUB", came_on=True, goalAssists=1, foulsCommitted=2,
             plays=[_play("60'", substitution=True)]),
        _man(5, "Sent-Off Five", "RM", starter=True, redCards=1,
             plays=[_play("45'+2'", redCard=True)]),
        _man(6, "On-And-Off Six", "SUB", came_on=True, went_off=True,
             plays=[_play("46'", substitution=True), _play("80'", substitution=True)]),
        _man(7, "Late Seven", "SUB", came_on=True, plays=[_play("90'+3'", substitution=True)]),
        _man(8, "Unused Eight", "SUB"),
    ]
    away = [_man(21, "Away Keeper", "G", starter=True, saves=1, goalsConceded=2)]
    return {"rosters": [{"team": {"displayName": "Home FC"}, "roster": home},
                        {"team": {"displayName": "Away FC"}, "roster": away}]}


def _lines():
    return {line["id"]: line for line in e.parse_summary(_summary())}


class TestSmallParsers:
    def test_clock(self):
        assert e.clock_minute("80'") == 80
        assert e.clock_minute("45'+4'") == 45        # stoppage time is not counted
        assert e.clock_minute("") is None and e.clock_minute(None) is None

    def test_position_group(self):
        assert e.position_group("G") == "GK"
        assert [e.position_group(a) for a in ("CD-L", "LB", "RWB", "D")] == ["DF"] * 4
        assert [e.position_group(a) for a in ("CM", "DM", "AM-R", "LM")] == ["MF"] * 4
        assert [e.position_group(a) for a in ("F", "CF-L", "RF", "LW")] == ["FW"] * 4
        assert e.position_group("SUB") is None and e.position_group(None) is None

    def test_names(self):
        assert e.fold("Fermín López") == "fermin lopez"
        assert e.name_score("Vinícius Júnior", "Vinicius Junior") == 3
        assert e.name_score("Rodrigo De Paul", "De Paul") == 2
        assert e.name_score("Alejandro Balde", "Alex Balde") == 1
        assert e.name_score("Dani Olmo", "Pau Cubarsí") == 0
        assert e.name_score("Li Na", "Na Yu") == 0     # a two-letter word is no evidence

    def test_teams(self):
        assert e.team_alike("Alavés", "Deportivo Alavés")
        assert not e.team_alike("Real Madrid", "Real Sociedad")


class TestFinalEvents:
    @staticmethod
    def _event(eid, year, status, slug="2026-27-laliga", teams=("A", "B")):
        return {"id": eid, "date": "2026-12-05T20:00Z", "season": {"year": year, "slug": slug},
                "competitions": [{"status": {"type": {"name": status}},
                                  "competitors": [{"team": {"displayName": t}} for t in teams]}]}

    def test_only_this_seasons_finished_matches(self):
        board = {"events": [
            self._event("1", 2026, "STATUS_FULL_TIME"),
            self._event("2", 2025, "STATUS_FULL_TIME"),       # last season, same calendar year
            self._event("3", 2026, "STATUS_SCHEDULED"),
            self._event("4", 2026, "STATUS_SECOND_HALF"),
            self._event("5", 2026, "STATUS_POSTPONED"),
        ]}
        assert e.final_events(board, "la_liga", 2026) == {"1": "2026-12-05"}

    def test_mls_is_the_regular_season_without_the_all_star_game(self):
        board = {"events": [
            self._event("1", 2026, "STATUS_FULL_TIME", "regular-season"),
            self._event("2", 2026, "STATUS_FULL_TIME", "eastern-conference-playoffs---round-one"),
            self._event("3", 2026, "STATUS_FULL_TIME", "regular-season",
                        ("MLS All-Stars", "Liga MX All-Stars")),
        ]}
        assert list(e.final_events(board, "mls", 2026)) == ["1"]


class TestParseSummary:
    def test_who_played(self):
        assert sorted(_lines()) == ["1", "2", "21", "3", "4", "5", "6", "7"]   # unused sub left out

    def test_minutes(self):
        lines = _lines()
        assert lines["1"]["min"] == 90                 # full match
        assert lines["2"]["min"] == 60                 # replaced on the hour
        assert lines["4"]["min"] == 30                 # came on for him
        assert lines["5"]["min"] == 45                 # sent off in first-half stoppage
        assert lines["6"]["min"] == 34                 # on at 46, off at 80
        assert lines["7"]["min"] == 1                  # on in stoppage time: not zero

    def test_a_lost_substitution_minute_is_a_late_sub(self):
        summary = {"rosters": [{"team": {"displayName": "T"}, "roster": [
            _man(9, "No Clock", "SUB", came_on=True)]}]}
        assert e.parse_summary(summary)[0]["min"] == 15

    def test_stats(self):
        lines = _lines()
        s = lines["3"]
        assert (s["goals"], s["pens"], s["shots"], s["sot"], s["fouled"]) == (2, 1, 5, 3, 4)
        assert s["team"] == "Home FC" and s["group"] == "FW" and s["started"]
        assert (lines["4"]["assists"], lines["4"]["fouls"], lines["4"]["group"]) == (1, 2, None)
        assert lines["2"]["yellow"] == 1 and lines["5"]["red"] == 1

    def test_goals_conceded_is_a_keepers_number(self):
        lines = _lines()
        assert (lines["1"]["saves"], lines["1"]["ga"]) == (4, 1)
        assert "ga" not in lines["3"] and "saves" not in lines["3"]


class TestLedger:
    def _ledger(self):
        ledger = e.new_ledger("la_liga", 2026)
        assert e.add_match(ledger, "100", "2026-08-16", e.parse_summary(_summary()))
        return ledger

    def test_a_match_is_added_once(self):
        ledger = self._ledger()
        assert not e.add_match(ledger, "100", "2026-08-16", e.parse_summary(_summary()))
        assert ledger["players"]["3"]["goals"] == 2 and ledger["players"]["3"]["games"] == 1

    def test_totals_add_up_over_matches(self):
        ledger = self._ledger()
        e.add_match(ledger, "101", "2026-08-23", e.parse_summary(_summary()))
        p = ledger["players"]["3"]
        assert (p["games"], p["starts"], p["min"], p["goals"], p["pens"]) == (2, 2, 180, 4, 2)
        assert p["pos"] == {"FW": 2} and p["teams"] == {"Home FC": {"first": "2026-08-16", "min": 180}}

    def test_round_trip(self, tmp_path):
        ledger = self._ledger()
        ledger["bios"]["3"] = {"dob": "2000-01-02", "shirt": 9}
        ledger["ids"] = {"3": "777"}
        path = e.save_ledger(ledger, tmp_path)
        assert path.name == "la_liga_2026.json"
        assert e.load_ledger("la_liga", 2026, tmp_path) == json.loads(path.read_text())
        assert e.load_ledger("la_liga", 2026, tmp_path)["players"] == ledger["players"]
        assert e.load_ledger("serie_a", 2026, tmp_path)["events"] == {}     # none yet


class TestSeasonRows:
    def _rows(self, ids=None):
        ledger = e.new_ledger("la_liga", 2026)
        e.add_match(ledger, "100", "2026-08-16", e.parse_summary(_summary()))
        ledger["bios"]["4"] = {"position": "M"}
        return {r["name"]: r for r in e.season_rows(ledger, ids)}

    def test_every_column_is_set_and_xg_is_blank(self):
        r = self._rows()["Striker Three"]
        assert set(r) == set(up.COLUMNS)
        assert r["xg"] is None and r["key_passes"] is None and r["tackles"] is None
        assert (r["goals"], r["npg"], r["shots"], r["sot"], r["games"], r["min"]) == (2, 1, 5, 3, 1, 90)
        assert r["league"] == "la_liga" and r["team"] == "Home FC"

    def test_ids(self):
        rows = self._rows({"3": "8260"})
        assert rows["Striker Three"]["id"] == "8260" and rows["Keeper One"]["id"] == "espn1"

    def test_position(self):
        rows = self._rows()
        assert (rows["Striker Three"]["pos"], rows["Striker Three"]["group"]) == ("F", "FW")
        assert (rows["Keeper One"]["group"], rows["Keeper One"]["saves"], rows["Keeper One"]["ga"]) \
            == ("GK", 4, 1)
        assert rows["Striker Three"]["ga"] is None
        # Bench only: "S", with the group ESPN's roster gives him, or none.
        assert (rows["Sub Four"]["pos"], rows["Sub Four"]["group"]) == ("S", "MF")
        assert (rows["Late Seven"]["pos"], rows["Late Seven"]["group"]) == ("S", None)

    def test_a_movers_clubs_are_in_the_order_he_played_for_them(self):
        ledger = e.new_ledger("la_liga", 2026)
        line = {"id": "9", "name": "Mover", "group": "MF", "started": True, "min": 90}
        e.add_match(ledger, "1", "2026-09-01", [dict(line, team="Second FC")])
        e.add_match(ledger, "2", "2026-08-20", [dict(line, team="First FC")])
        assert e.season_rows(ledger)[0]["team"] == "First FC, Second FC"


class TestMatchIds:
    KNOWN = {
        "100": {"names": ["Alex Balde"], "dob": "2003-10-18", "rank": 0, "group": "DF",
                "last": (2025, "Barcelona")},
        # The same man under a second id: equal on name, so rank decides.
        "fpl5": {"names": ["Alex Balde"], "dob": "2003-10-18", "rank": 1, "group": "DF",
                 "last": (2025, "Barcelona")},
        "200": {"names": ["Jurriën Timber"], "dob": "2001-06-17", "rank": 0, "group": "DF",
                "last": (2025, "Arsenal")},
        "201": {"names": ["Quinten Timber"], "dob": "2001-06-17", "rank": 0, "group": "MF",
                "last": (2025, "Feyenoord")},
        "300": {"names": ["Javier Guerra"], "dob": "2003-05-13", "rank": 0, "group": "MF",
                "last": (2025, "Valencia")},
        "400": {"names": ["Javi Hernández"], "dob": "1998-05-02", "rank": 0, "group": "DF",
                "last": (2024, "Leganés")},
        "500": {"names": ["Some Keeper"], "dob": "1995-01-01", "rank": 0, "group": "GK",
                "last": (2025, "Getafe")},
    }

    @staticmethod
    def _person(name, dob, minutes=900, group="DF", teams=("Barcelona",)):
        return {"name": name, "dob": dob, "min": minutes, "group": group, "teams": list(teams)}

    def test_birth_date_plus_a_name_word_prefers_the_understat_id(self):
        ids = e.match_ids({"e1": self._person("Alejandro Balde", "2003-10-18")}, self.KNOWN, 2026)
        assert ids == {"e1": "100"}

    def test_the_closer_name_beats_the_preferred_id(self):
        known = dict(self.KNOWN, fpl5=dict(self.KNOWN["fpl5"], names=["Alejandro Balde"]))
        ids = e.match_ids({"e1": self._person("Alejandro Balde", "2003-10-18")}, known, 2026)
        assert ids == {"e1": "fpl5"}

    def test_same_birthday_strangers_do_not_match(self):
        assert e.match_ids({"e1": self._person("Pau Torres", "2003-10-18")}, self.KNOWN, 2026) == {}

    def test_twins_go_to_the_right_brother_or_to_nobody(self):
        people = {"e1": self._person("Quinten Timber", "2001-06-17", group="MF"),
                  "e2": self._person("Timber", "2001-06-17")}
        assert e.match_ids(people, self.KNOWN, 2026) == {"e1": "201"}

    def test_keeper_never_matches_an_outfield_player(self):
        people = {"e1": self._person("Some Keeper", "1995-01-01", group="FW", teams=("Elche",))}
        assert e.match_ids(people, self.KNOWN, 2026) == {}

    def test_same_name_same_club_last_season_covers_a_disputed_birth_date(self):
        guerra = self._person("Javier Guerra", "2004-04-06", group="MF", teams=("Valencia",))
        assert e.match_ids({"e1": guerra}, self.KNOWN, 2026) == {"e1": "300"}
        assert e.match_ids({"e1": dict(guerra, dob=None)}, self.KNOWN, 2026) == {"e1": "300"}
        # ...but not at another club, not two birth years apart, not after a gap year.
        assert e.match_ids({"e1": dict(guerra, teams=["Sevilla"])}, self.KNOWN, 2026) == {}
        assert e.match_ids({"e1": dict(guerra, dob="2006-04-06")}, self.KNOWN, 2026) == {}
        other = self._person("Javi Hernandez", "2004-01-30", teams=("Leganés",))
        assert e.match_ids({"e1": other}, self.KNOWN, 2026) == {}

    def test_one_of_ours_is_given_to_one_player_only(self):
        people = {"e1": self._person("Alejandro Balde", "2003-10-18", minutes=100),
                  "e2": self._person("Alex Balde", "2003-10-18", minutes=900)}
        assert e.match_ids(people, self.KNOWN, 2026) == {"e2": "100"}


class TestKnownPlayers:
    def test_reads_names_teams_and_birth_dates_before_the_season_being_written(self, tmp_path):
        row = {"id": "1", "name": "A One", "team": "Old FC", "league": "la_liga", "group": "MF",
               "min": 900}
        up.write_season(2025, {"la_liga": [dict(row), dict(row, id="espn9", name="E Nine")]},
                        tmp_path)
        up.write_season(2026, {"la_liga": [dict(row, team="New FC")]}, tmp_path, source="espn")
        (tmp_path / "bio.json").write_text(json.dumps(
            {"columns": ["dob", "height_cm"], "players": {"1": ["2000-01-02"]}}))
        known = e.known_players(tmp_path, since=2022, before=2026)
        assert known == {"1": {"names": ["A One"], "dob": "2000-01-02", "rank": 0, "group": "MF",
                               "last": (2025, "Old FC")}}


class TestDisciplineForAsa:
    def _setup(self, tmp_path):
        ledger = e.new_ledger("mls", 2026)
        for pid, name, minutes in (("1", "Dated One", 900), ("2", "Roster-Less Two", 1000),
                                   ("3", "Namesake", 500), ("4", "Far Off", 200)):
            line = {"id": pid, "name": name, "team": "T", "group": "MF", "started": True,
                    "min": minutes, "yellow": int(pid), "red": 0, "fouls": 10, "fouled": 20}
            e.add_match(ledger, f"m{pid}", "2026-03-01", [line])
        ledger["bios"]["1"] = {"dob": "1999-09-09"}
        e.save_ledger(ledger, tmp_path)
        asa = {
            "a1": {"player_name": "Dated A. One", "birth_date": "1999-09-09"},
            "a2": {"player_name": "Roster-Less Two", "birth_date": "1990-01-01"},
            "a3": {"player_name": "Namesake", "birth_date": None},
            "a3b": {"player_name": "Namesake", "birth_date": None},
            "a4": {"player_name": "Far Off", "birth_date": None},
        }
        minutes = {"a1": 950, "a2": 1100, "a3": 500, "a3b": 500, "a4": 2000}
        return asa, minutes

    def test_join(self, tmp_path):
        asa, minutes = self._setup(tmp_path)
        cards = e.discipline_for_asa(2026, asa, minutes, tmp_path)
        assert cards["a1"] == {"yellow": 1, "red": 0, "fouls": 10, "fouled": 20}   # birth date
        assert cards["a2"]["yellow"] == 2             # same name, one of a kind, minutes agree
        assert "a3" not in cards and "a3b" not in cards    # two of the name: nobody
        assert "a4" not in cards                      # minutes nowhere near: a different player
        assert e.load_ledger("mls", 2026, tmp_path)["ids"] == {"1": "asaa1", "2": "asaa2"}

    def test_no_ledger_is_none_not_empty(self, tmp_path):
        assert e.discipline_for_asa(2020, {}, {}, tmp_path) is None


class TestUnderstatIsCurrent:
    LEDGER = {"players": {"1": {"games": 15}, "2": {"games": 9}}}

    def test_only_understat_rows_that_have_kept_up(self):
        assert e.understat_is_current([{"games": 15}], "understat", self.LEDGER)
        assert e.understat_is_current([{"games": 14}], "understat", self.LEDGER)
        assert not e.understat_is_current([{"games": 12}], "understat", self.LEDGER)
        assert not e.understat_is_current([{"games": 15}], "espn", self.LEDGER)
        assert not e.understat_is_current([], "understat", self.LEDGER)


class TestRosterBios:
    def test_units_and_blanks(self):
        roster = {"athletes": [
            {"id": "1", "dateOfBirth": "2007-07-13T07:00Z", "height": 70.0, "weight": 168.0,
             "citizenship": "Spain", "jersey": "10", "position": {"abbreviation": "F"}},
            {"id": "2", "height": 0, "jersey": ""},
        ]}
        bios = e.roster_bios(roster)
        assert bios["1"] == {"dob": "2007-07-13", "height_cm": 178, "weight_kg": 76,
                             "nation": "Spain", "position": "F", "shirt": 10}
        assert bios["2"] == {}

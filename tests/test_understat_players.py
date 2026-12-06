"""Tests for the Understat player-season export
(soccer/clubs/data/understat_players.py), on fixtures in the shapes the
league payload has been seen in. The site itself is unreachable from the
development sandbox."""

import json

from soccer.clubs.data import understat_players as up


def _player(pid, name, team, pos, minutes, **over):
    line = {"id": str(pid), "player_name": name, "games": "30", "time": str(minutes),
            "goals": "10", "xG": "9.25", "assists": "5", "xA": "4.1234567",
            "shots": "80", "key_passes": "40", "yellow_cards": "3", "red_cards": "0",
            "position": pos, "team_title": team, "npg": "8", "npxG": "7.7",
            "xGChain": "15.5", "xGBuildup": "5.5"}
    line.update(over)
    return line


def _players():
    return [
        _player(1, "Striker One", "Arsenal", "F S", 2700),
        _player(2, "Mid Two", "Chelsea,Arsenal", "M D S", 1800),
        _player(3, "Keeper Three", "Arsenal", "GK", 3420, goals="0", shots="0"),
        _player(4, "Bench Four", "Arsenal", "S", 40),
        _player(5, "Unused Five", "Arsenal", "D", 0),
    ]


class TestParse:
    def test_list_dict_and_encoded_shapes(self):
        players = _players()
        assert len(up.parse_players({"players": players})) == 5
        assert len(up.parse_players({"players": {p["id"]: p for p in players}})) == 5
        assert len(up.parse_players({"playersData": json.dumps(players)})) == 5

    def test_missing_block_is_empty(self):
        assert up.parse_players({"dates": [], "teams": {}}) == []


class TestPositionGroup:
    def test_first_real_position_wins(self):
        assert up.position_group("F M S") == "FW"
        assert up.position_group("S D M") == "DF"
        assert up.position_group("GK") == "GK"
        assert up.position_group("M") == "MF"

    def test_bench_only_or_blank_has_no_group(self):
        assert up.position_group("S") is None
        assert up.position_group("") is None
        assert up.position_group(None) is None


class TestBuildRows:
    def test_types_and_dropped_lines(self):
        rows = up.build_rows("epl", up.parse_players({"players": _players()}))
        assert [r["id"] for r in rows] == ["3", "1", "2", "4"]   # by minutes; 0-min dropped
        s = next(r for r in rows if r["id"] == "1")
        assert s["league"] == "epl" and s["group"] == "FW" and s["min"] == 2700
        assert s["goals"] == 10 and isinstance(s["goals"], int)
        assert s["xg"] == 9.25 and s["xa"] == 4.123 and s["npxg"] == 7.7
        assert next(r for r in rows if r["id"] == "4")["group"] is None

    def test_mid_season_move_keeps_both_clubs(self):
        rows = up.build_rows("epl", _players())
        assert next(r for r in rows if r["id"] == "2")["team"] == "Chelsea, Arsenal"

    def test_unreadable_number_is_none_not_zero(self):
        rows = up.build_rows("epl", [_player(9, "Odd", "Arsenal", "F", 900, xGChain="n/a")])
        assert rows[0]["xgchain"] is None


class TestWrite:
    def test_season_file_and_index(self, tmp_path):
        rows = up.build_rows("epl", _players())
        assert up.write_season(2024, {"epl": rows}, tmp_path) == 4
        body = json.loads((tmp_path / "2024.json").read_text())
        assert body["season"] == "2024-25" and body["columns"] == up.COLUMNS
        assert body["sources"] == {"epl": "understat"}
        assert len(body["rows"]) == 4
        # A row stops at its last known value: Understat fills nothing
        # past the cards, so the blanks after them are not written.
        assert len(body["rows"][0]) == up.COLUMNS.index("red") + 1
        assert all(r[-1] is not None for r in body["rows"])

        index = up.write_index(tmp_path)
        assert index["seasons"] == [{"key": 2024, "label": "2024-25", "file": "2024.json",
                                     "players": 4, "leagues": ["epl"],
                                     "sources": {"epl": "understat"}}]
        assert index["source"] == up.SOURCE

    def test_short_rows_read_back_as_blanks(self, tmp_path):
        up.write_season(2024, {"epl": up.build_rows("epl", _players())}, tmp_path)
        rows, sources = up.read_season(2024, tmp_path)
        assert sources == {"epl": "understat"}
        assert rows[0]["goals"] == 0 and rows[0].get("gplus") is None
        assert up.read_season(1999, tmp_path) == ([], {})

    def test_failed_league_keeps_its_committed_rows(self, tmp_path):
        epl = up.build_rows("epl", _players())
        liga = up.build_rows("la_liga", [_player(7, "Liga Seven", "Barcelona", "F", 2000)])
        up.write_season(2024, {"epl": epl, "la_liga": liga}, tmp_path)
        # Next run: only EPL answered, with one player fewer.
        up.write_season(2024, {"epl": epl[:2]}, tmp_path)
        body = json.loads((tmp_path / "2024.json").read_text())
        leagues = [dict(zip(body["columns"], r))["league"] for r in body["rows"]]
        assert leagues.count("epl") == 2 and leagues.count("la_liga") == 1

    def test_index_orders_newest_first(self, tmp_path):
        rows = up.build_rows("epl", _players())
        up.write_season(2023, {"epl": rows}, tmp_path)
        up.write_season(2025, {"epl": rows}, tmp_path)
        assert [s["key"] for s in up.write_index(tmp_path)["seasons"]] == [2025, 2023]


class TestCarriedColumns:
    def test_refetch_keeps_columns_the_fetcher_does_not_know(self, tmp_path):
        """Understat has no tackles: re-fetching a league must not blank the
        defensive numbers another source wrote for the same player."""
        base = {"id": "1", "name": "A", "team": "T", "league": "epl", "min": 900}
        up.write_season(2025, {"epl": [dict(base, tackles=40, saves=None)]}, tmp_path)
        up.write_season(2025, {"epl": [dict(base, min=990)]}, tmp_path)
        body = json.loads((tmp_path / "2025.json").read_text(encoding="utf-8"))
        row = dict(zip(body["columns"], body["rows"][0]))
        assert row["min"] == 990 and row["tackles"] == 40


class TestSources:
    BASE = {"id": "1", "name": "A", "team": "T", "league": "la_liga", "min": 900}

    def test_each_league_keeps_its_own_source(self, tmp_path):
        up.write_season(2026, {"la_liga": [dict(self.BASE)]}, tmp_path, source="espn")
        up.write_season(2026, {"mls": [dict(self.BASE, league="mls")]}, tmp_path, source="asa")
        up.write_season(2026, {"epl": [dict(self.BASE, league="epl")]}, tmp_path,
                        source={"epl": "opta"})
        _, sources = up.read_season(2026, tmp_path)
        assert sources == {"la_liga": "espn", "mls": "asa", "epl": "opta"}
        assert up.write_index(tmp_path)["seasons"][0]["sources"] == sources

    def test_a_new_source_starts_clean(self, tmp_path):
        """Understat taking a league back from the box scores must not
        keep the box-score shots-on-target next to its own shot count."""
        up.write_season(2026, {"la_liga": [dict(self.BASE, sot=12, shots=30)]}, tmp_path,
                        source="espn")
        up.write_season(2026, {"la_liga": [dict(self.BASE, shots=31, xg=4.2)]}, tmp_path)
        rows, sources = up.read_season(2026, tmp_path)
        assert sources["la_liga"] == "understat"
        assert rows[0]["shots"] == 31 and rows[0]["xg"] == 4.2 and rows[0].get("sot") is None

    def test_files_from_before_the_map_get_a_default(self, tmp_path):
        old = {"season": "2024-25", "columns": ["id", "name", "league", "min"],
               "rows": [["1", "A", "epl", 900], ["asa9", "B", "mls", 800]]}
        (tmp_path / "2024.json").write_text(json.dumps(old))
        assert up.read_season(2024, tmp_path)[1] == {"epl": "understat", "mls": "asa"}
        assert up.write_index(tmp_path)["seasons"][0]["sources"] == {
            "epl": "understat", "mls": "asa"}

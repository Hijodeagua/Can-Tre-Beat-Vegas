"""Tests for the player bio export (soccer/clubs/data/player_bio.py), on
small fixtures in each source's real shape: the footyseasons SQLite
tables, the transfermarkt-datasets players CSV, a pl-catalogue season
folder and the ASA players JSON."""

import csv
import gzip
import json
import sqlite3
from datetime import datetime, timezone

import pytest

from soccer.clubs.data import player_bio as pb


@pytest.fixture
def footy(tmp_path):
    root = tmp_path / "footyseasons"
    (root / "backend").mkdir(parents=True)
    db = sqlite3.connect(root / "backend" / "football.db")
    db.executescript("""
        CREATE TABLE seasons (season_id INTEGER, league_id INTEGER, start_year INTEGER);
        CREATE TABLE player_profiles (understat_player_id INTEGER, fotmob_id INTEGER,
            photo_url TEXT, transfermarkt_id INTEGER, date_of_birth TEXT, position TEXT,
            display_name TEXT);
        CREATE TABLE transfermarkt_players (transfermarkt_id INTEGER, name TEXT,
            country TEXT, height_cm INTEGER, sub_position TEXT);
        CREATE TABLE squad_players (season_id INTEGER, club_id INTEGER,
            transfermarkt_id INTEGER, shirt_number INTEGER, market_value_eur INTEGER);
        CREATE TABLE understat_player_stats (id INTEGER, season_id INTEGER,
            understat_player_id INTEGER);
        CREATE TABLE understat_player_clubs (player_stats_id INTEGER, club_id INTEGER,
            last_match_date TEXT);
        INSERT INTO seasons VALUES (1, 1, 2024), (2, 1, 2025), (3, 2, 2025);
        -- Premier League forward, La Liga forward, a keeper with no TM row,
        -- and a player with a profile but nothing in it.
        INSERT INTO player_profiles VALUES
            (8260, 737066, 'x', 418560, '2000-07-21', 'FW', NULL),
            (3423, 701154, 'x', 342229, '1998-12-20', 'FW', NULL),
            (9676, 562727, 'x', NULL, '1995-09-15', 'GK', NULL),
            (5555, NULL, NULL, NULL, NULL, NULL, NULL);
        INSERT INTO transfermarkt_players VALUES
            (418560, 'Erling Haaland', 'Norway', 195, 'CF'),
            (342229, 'Kylian Mbappe', 'France', 0, 'CF');
        -- Haaland: one club each season. Mbappe 2025: two squad lines, the
        -- second club is where he finished.
        INSERT INTO squad_players VALUES
            (1, 65, 418560, 9, 1), (2, 65, 418560, 9, 1),
            (3, 10, 342229, 7, 1), (3, 20, 342229, 10, 1);
        INSERT INTO understat_player_stats VALUES (100, 3, 3423);
        INSERT INTO understat_player_clubs VALUES
            (100, 10, '2025-09-01'), (100, 20, '2026-05-20');
    """)
    db.commit()
    db.close()
    return root


@pytest.fixture
def tm_csv(tmp_path):
    path = tmp_path / "players.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["player_id", "date_of_birth", "height_in_cm", "foot",
                                           "country_of_citizenship", "sub_position"])
        w.writeheader()
        w.writerow({"player_id": "418560", "date_of_birth": "2000-07-21 00:00:00",
                    "height_in_cm": "195", "foot": "left",
                    "country_of_citizenship": "Norway", "sub_position": "Centre-Forward"})
        w.writerow({"player_id": "342229", "date_of_birth": "1998-12-20 00:00:00",
                    "height_in_cm": "178", "foot": "right",
                    "country_of_citizenship": "France", "sub_position": "Centre-Forward"})
        w.writerow({"player_id": "777", "date_of_birth": "", "height_in_cm": "",
                    "foot": "", "country_of_citizenship": "", "sub_position": "Left Winger"})
    return path


@pytest.fixture
def pl(tmp_path):
    root = tmp_path / "pl-catalogue"
    season = root / "data" / "2026-27"
    season.mkdir(parents=True)
    cols = ["code", "date_of_birth", "dob_tm", "nationality", "height_cm", "squad_number",
            "foot", "key_understat", "key_fotmob", "tm_id", "position_detail"]
    with (season / "players.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        # Known to Understat (and to footyseasons): only fills gaps.
        w.writerow({"code": "223094", "date_of_birth": "2000-07-21", "nationality": "Norway",
                    "height_cm": "194.0", "foot": "left", "key_understat": "8260.0",
                    "key_fotmob": "737066.0", "tm_id": "418560.0"})
        # New this season: no Understat id, a TM id that carries his position.
        w.writerow({"code": "600001", "date_of_birth": "2007-03-02", "nationality": "England",
                    "height_cm": "", "foot": "", "key_understat": "", "key_fotmob": "",
                    "tm_id": "777"})
    return root


@pytest.fixture
def asa(tmp_path):
    path = tmp_path / "asa_players.json"
    path.write_text(json.dumps([
        {"player_id": "vzqowm7qap", "player_name": "Lionel Messi", "birth_date": "1987-06-24",
         "height_ft": 5, "height_in": 7, "weight_lb": 159, "nationality": "Argentina",
         "primary_general_position": "ST"},
        {"player_id": "nobio", "player_name": "No Bio"},
    ]))
    return path


@pytest.fixture
def bios(footy, tm_csv, pl, asa):
    wanted = ["8260", "3423", "9676", "5555", "fpl600001", "asavzqowm7qap", "asanobio", "404"]
    return pb.build(wanted, footy=pb.footyseasons_bios(footy), tm=pb.transfermarkt_bios(tm_csv),
                    pl=pb.pl_catalogue_bios(pl), asa=pb.asa_bios(asa))


class TestKnownPlayers:
    def test_premier_league(self, bios):
        assert bios["8260"] == {
            "dob": "2000-07-21", "height_cm": 195, "nation": "Norway", "position": "CF",
            "fotmob_id": 737066, "foot": "left", "shirts": {"2024": 9, "2025": 9}}

    def test_la_liga_gaps_filled_from_transfermarkt(self, bios):
        b = bios["3423"]
        assert b["dob"] == "1998-12-20" and b["foot"] == "right"
        assert b["height_cm"] == 178          # footyseasons had 0 = unknown

    def test_shirt_number_is_the_club_he_finished_at(self, bios):
        assert bios["3423"]["shirts"] == {"2025": 10}

    def test_current_season_only_player(self, bios):
        b = bios["fpl600001"]
        assert b["dob"] == "2007-03-02" and b["nation"] == "England"
        assert b["position"] == "LW"          # via his Transfermarkt id
        assert b.get("height_cm") is None and "shirts" not in b

    def test_mls(self, bios):
        assert bios["asavzqowm7qap"] == {
            "dob": "1987-06-24", "height_cm": 170, "weight_kg": 72,
            "nation": "Argentina", "position": "ST"}


class TestMissing:
    def test_no_transfermarkt_row_leaves_blanks(self, bios):
        b = bios["9676"]
        assert b["dob"] == "1995-09-15" and b["fotmob_id"] == 562727
        assert b.get("height_cm") is None and b.get("foot") is None and "shirts" not in b

    def test_unknown_or_empty_players_get_no_entry(self, bios):
        assert "404" not in bios and "5555" not in bios and "asanobio" not in bios

    def test_weight_is_never_invented_outside_mls(self, bios):
        assert all(b.get("weight_kg") is None for pid, b in bios.items()
                   if not pid.startswith("asa"))

    def test_bad_values_are_blank(self):
        assert pb._date("not a date") is None and pb._date(None) is None
        assert pb._pos_int("0") is None and pb._pos_int("nan") is None
        assert pb._foot("Left") == "left" and pb._foot("unknown") is None


class TestWrite:
    def test_file_shape_and_trimmed_rows(self, bios, tmp_path):
        out = tmp_path / "bio.json"
        pb.write(bios, out, now=datetime(2026, 11, 29, tzinfo=timezone.utc))
        body = json.loads(out.read_text())
        assert body["columns"] == pb.COLUMNS and body["generated_at"] == "2026-11-29T00:00:00Z"
        messi = dict(zip(body["columns"], body["players"]["asavzqowm7qap"]))
        assert messi["weight_kg"] == 72 and "fotmob_id" not in messi   # trailing blanks cut
        haaland = dict(zip(body["columns"], body["players"]["8260"]))
        assert haaland["shirts"] == {"2024": 9, "2025": 9} and haaland["weight_kg"] is None

    def test_coverage_is_weighted_by_minutes(self, bios):
        cov = pb.coverage(bios, {"8260": {"epl": 3000}, "404": {"epl": 1000},
                                 "asavzqowm7qap": {"mls": 500}})
        assert cov["epl"]["dob"] == 0.75 and cov["epl"]["weight_kg"] == 0
        assert cov["mls"]["weight_kg"] == 1 and cov["mls"]["fotmob_id"] == 0

    def test_careers_list_every_league_season(self, bios, tmp_path):
        cols = ["id", "league", "min"]
        (tmp_path / "2024.json").write_text(json.dumps(
            {"columns": cols, "rows": [["8260", "epl", 2500]]}))
        (tmp_path / "2025.json").write_text(json.dumps(
            {"columns": cols, "rows": [["8260", "epl", 2900], ["asavzqowm7qap", "mls", 2000]]}))
        seasons = pb.careers(tmp_path)
        assert seasons == {"8260": ["2024:epl", "2025:epl"], "asavzqowm7qap": ["2025:mls"]}
        assert pb.season_ids(tmp_path)["8260"] == {"epl": 5400}
        pb.write(bios, tmp_path / "bio.json", seasons=seasons)
        body = json.loads((tmp_path / "bio.json").read_text())
        assert body["career_leagues"] == ["epl", "mls"]
        assert body["careers"] == {"8260": [20240, 20250], "asavzqowm7qap": [20251]}


class TestEspnLedgers:
    @staticmethod
    def _ledger(tmp_path, league, ids):
        body = {"league": league, "season": 2026, "ids": ids, "players": {},
                "bios": {"11": {"dob": "2007-07-13", "height_cm": 178, "weight_kg": 76,
                                "nation": "Spain", "shirt": 10},
                         "12": {"dob": "2004-02-02", "shirt": 31},
                         "13": {}}}
        (tmp_path / f"{league}_2026.json").write_text(json.dumps(body))

    def test_filed_under_the_id_the_ledger_matched(self, tmp_path):
        self._ledger(tmp_path, "la_liga", {"11": "11527"})
        bios = pb.espn_bios(tmp_path)
        assert bios["11527"] == {"dob": "2007-07-13", "height_cm": 178, "weight_kg": 76,
                                 "nation": "Spain", "shirts": {"2026": 10}}
        assert bios["espn12"]["shirts"] == {"2026": 31}       # nobody we knew: his own id

    def test_mls_only_describes_players_asa_has(self, tmp_path):
        self._ledger(tmp_path, "mls", {"11": "asaabc"})
        assert set(pb.espn_bios(tmp_path)) == {"asaabc"}

    def test_fills_blanks_only(self, footy, tm_csv, tmp_path):
        self._ledger(tmp_path, "la_liga", {"11": "8260"})
        bios = pb.build(["8260", "espn12"], footy=pb.footyseasons_bios(footy),
                        tm=pb.transfermarkt_bios(tm_csv), espn=pb.espn_bios(tmp_path))
        assert bios["8260"]["dob"] == "2000-07-21"            # the earlier source wins
        assert bios["8260"]["weight_kg"] == 76                # nobody else had one
        assert bios["espn12"] == {"dob": "2004-02-02", "shirts": {"2026": 31}}

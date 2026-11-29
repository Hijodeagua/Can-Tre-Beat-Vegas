"""Tests for the NFL, NBA and college football player exports
(NFL/players/export.py, nba/players/export.py, CFB/players/export.py)
and the shared writer (common/player_pages.py), on small frames in each
source's real column layout."""

import json

import pandas as pd
import pytest

from CFB.players import export as cfb
from NFL.players import export as nfl
from common import player_pages as pp
from nba.players import export as nba


# --------------------------------------------------------------------------
# shared writer
# --------------------------------------------------------------------------
class TestWriter:
    def test_season_rows_are_trimmed_and_nan_is_null(self, tmp_path):
        rows = [{"id": "a", "name": "A", "x": 1.23456, "y": float("nan")},
                {"id": "b", "name": "B", "x": None, "y": None}]
        assert pp.write_season(tmp_path, 2025, "2025", ["id", "name", "x", "y"], rows) == 2
        body = json.loads((tmp_path / "2025.json").read_text())
        assert body["rows"] == [["a", "A", 1.235], ["b", "B"]]
        assert pp.read_season(tmp_path / "2025.json")[1] == {"id": "b", "name": "B"}

    def test_an_empty_build_leaves_the_existing_file(self, tmp_path):
        pp.write_season(tmp_path, 2025, "2025", ["id"], [{"id": "a"}])
        before = (tmp_path / "2025.json").read_text()
        assert pp.write_season(tmp_path, 2025, "2025", ["id"], []) == 0
        assert (tmp_path / "2025.json").read_text() == before

    def test_failed_download_returns_none_and_writes_nothing(self, tmp_path):
        assert pp.fetch("http://127.0.0.1:9/releases/download/tag/missing.parquet",
                        tmp_path, timeout=2) is None
        assert list(tmp_path.iterdir()) == []
        assert pp.read_parquet(None) is None

    def test_bio_keeps_old_values_a_new_build_lacks(self, tmp_path):
        pp.write_season(tmp_path, 2024, "2024", ["id"], [{"id": "a"}])
        pp.write_season(tmp_path, 2025, "2025", ["id"], [{"id": "a"}, {"id": "b"}])
        pp.write_bio(tmp_path, ["dob", "height_in"], {"a": {"dob": "2000-01-01", "height_in": 74}})
        pp.write_bio(tmp_path, ["dob", "height_in"], {"a": {"height_in": 75}, "zzz": {"dob": "x"}})
        body = json.loads((tmp_path / "bio.json").read_text())
        assert body["players"] == {"a": ["2000-01-01", 75]}       # dob carried over; no stray ids
        assert body["careers"] == {"a": [2024, 2025], "b": [2025]}

    def test_index_lists_what_is_on_disk(self, tmp_path):
        pp.write_season(tmp_path, 2024, "2024-25", ["id"], [{"id": "a"}])
        pp.write_season(tmp_path, 2025, "2025-26", ["id"], [{"id": "a"}, {"id": "b"}])
        index = pp.write_index(tmp_path, "src")
        assert [(s["key"], s["label"], s["players"]) for s in index["seasons"]] == [
            (2025, "2025-26", 2), (2024, "2024-25", 1)]


# --------------------------------------------------------------------------
# NFL
# --------------------------------------------------------------------------
@pytest.fixture
def nfl_frames():
    players = pd.DataFrame([
        {"gsis_id": "00-QB", "pfr_id": "QbQb00", "pff_position": "QB", "birth_date": "1995-09-17",
         "height": 74.0, "weight": 225.0, "college_name": "Texas Tech", "draft_year": 2017.0,
         "draft_round": 1.0, "draft_pick": 10.0, "draft_team": "KC", "years_of_experience": 10,
         "headshot": nfl.HEADSHOT_PREFIX + "abc123"},
        {"gsis_id": "00-ED", "pfr_id": "EdEd00", "pff_position": "ED", "birth_date": None,
         "height": None, "weight": None, "college_name": None, "draft_year": None,
         "draft_round": None, "draft_pick": None, "draft_team": None,
         "years_of_experience": None, "headshot": None},
        {"gsis_id": "00-OL", "pfr_id": "OlOl00", "pff_position": "T"},
        # Two players sharing one PFR id: that id must be dropped.
        {"gsis_id": "00-X1", "pfr_id": "DupDu00"}, {"gsis_id": "00-X2", "pfr_id": "DupDu00"},
    ])
    stats = pd.DataFrame([
        {"player_id": "00-QB", "player_display_name": "Pat Passer", "position": "QB",
         "recent_team": "KC", "season_type": "REG", "games": 11, "attempts": 366,
         "completions": 242, "passing_yards": 2883, "sacks_suffered": 14, "passing_epa": 65.35,
         "fg_made_0_19": 0, "fg_missed_0_19": 0},
        {"player_id": "00-ED", "player_display_name": "Ed Rusher", "position": "LB",
         "recent_team": "CLE", "season_type": "REG", "games": 17, "def_sacks": 23.0},
        {"player_id": "00-OL", "player_display_name": "Otto Line", "position": "OT",
         "recent_team": "DET", "season_type": "REG", "games": 2, "penalties": 2},
        {"player_id": "00-K", "player_display_name": "Kip Kicker", "position": "K",
         "recent_team": "BAL", "season_type": "REG", "games": 17, "fg_made": 9, "fg_att": 11,
         "fg_made_30_39": 4, "fg_missed_30_39": 1, "fg_made_40_49": 3, "fg_missed_40_49": 0,
         "fg_made_50_59": 1, "fg_missed_50_59": 1, "fg_made_60_": 1, "fg_missed_60_": 0},
        {"player_id": "00-QB", "player_display_name": "Pat Passer", "position": "QB",
         "recent_team": "KC", "season_type": "POST", "games": 3, "attempts": 99},
    ])
    roster = pd.DataFrame([{"gsis_id": "00-QB", "jersey_number": 15}])
    snaps = pd.DataFrame(
        [{"pfr_player_id": "OlOl00", "game_type": "REG", "offense_snaps": 60, "offense_pct": 1.0,
          "defense_snaps": 0, "defense_pct": 0.0, "st_snaps": 1} for _ in range(16)]
        + [{"pfr_player_id": "DupDu00", "game_type": "REG", "offense_snaps": 5, "offense_pct": 0.1,
            "defense_snaps": 0, "defense_pct": 0.0, "st_snaps": 0}])
    pfr = {"pass": pd.DataFrame([{"season": 2025, "pfr_id": "QbQb00", "pressure_pct": 20.4},
                                 {"season": 2024, "pfr_id": "QbQb00", "pressure_pct": 99.0}])}
    ngs = {"passing": pd.DataFrame([
        {"season": 2025, "week": 0, "season_type": "REG", "player_gsis_id": "00-QB",
         "avg_time_to_throw": 2.725},
        {"season": 2025, "week": 3, "season_type": "REG", "player_gsis_id": "00-QB",
         "avg_time_to_throw": 9.9}])}
    return players, stats, roster, snaps, pfr, ngs


class TestNfl:
    def rows(self, f):
        players, stats, roster, snaps, pfr, ngs = f
        return {r["id"]: r for r in nfl.build_season(2025, stats, players, roster, snaps, pfr, ngs)}

    def test_known_quarterback(self, nfl_frames):
        qb = self.rows(nfl_frames)["00-QB"]
        assert (qb["name"], qb["team"], qb["group"], qb["jersey"]) == ("Pat Passer", "KC", "QB", 15)
        assert qb["games"] == 11 and qb["attempts"] == 366      # regular season only, not POST
        assert qb["passing_epa"] == 65.35
        assert qb["pfr_pressure_pct"] == 20.4                   # the season's row, not 2024's
        assert qb["ngs_time_to_throw"] == 2.725                 # week 0 = season summary

    def test_edge_rusher_listed_as_linebacker_joins_the_line(self, nfl_frames):
        assert self.rows(nfl_frames)["00-ED"]["group"] == "DL"

    def test_lineman_games_come_from_snaps_not_stat_lines(self, nfl_frames):
        ol = self.rows(nfl_frames)["00-OL"]
        assert ol["group"] == "OL" and ol["games"] == 16 and ol["off_snaps"] == 960
        assert ol["off_snap_pct"] == 100.0

    def test_kicker_distance_bands(self, nfl_frames):
        k = self.rows(nfl_frames)["00-K"]
        assert (k["fg_made_0_39"], k["fg_att_0_39"]) == (4, 5)
        assert (k["fg_made_40_49"], k["fg_att_40_49"]) == (3, 3)
        assert (k["fg_made_50"], k["fg_att_50"]) == (2, 3)

    def test_missing_fields_are_blank_not_zero(self, nfl_frames):
        rows = self.rows(nfl_frames)
        assert rows["00-ED"]["attempts"] is None and rows["00-ED"].get("jersey") is None
        assert rows["00-K"].get("off_snaps") is None and rows["00-K"].get("pfr_pressure_pct") is None

    def test_ambiguous_pfr_id_is_dropped(self, nfl_frames):
        mapping, dropped = nfl.pfr_to_gsis(nfl_frames[0])
        assert dropped == 1 and "DupDu00" not in mapping and mapping["QbQb00"] == "00-QB"

    def test_optional_sources_can_all_be_missing(self, nfl_frames):
        players, stats = nfl_frames[0], nfl_frames[1]
        rows = nfl.build_season(2025, stats, players)
        assert len(rows) == 4 and all(r.get("off_snaps") is None for r in rows)

    def test_bios(self, nfl_frames):
        bios = nfl.build_bios(nfl_frames[0])
        assert bios["00-QB"] == {
            "dob": "1995-09-17", "height_in": 74.0, "weight_lb": 225.0, "college": "Texas Tech",
            "draft_year": 2017.0, "draft_round": 1.0, "draft_pick": 10.0, "draft_team": "KC",
            "experience": 10.0, "headshot": "abc123"}
        assert all(v is None for v in bios["00-ED"].values())


# --------------------------------------------------------------------------
# NBA
# --------------------------------------------------------------------------
@pytest.fixture
def nba_frames():
    base = pd.DataFrame([
        {"player_id": 203999, "player_name": "Nik Center", "team_abbreviation": "DEN",
         "season_type": "Regular Season", "gp": 65, "min": 2264.855, "pts": 1799, "fga": 1132},
        {"player_id": 203999, "player_name": "Nik Center", "team_abbreviation": "DEN",
         "season_type": "Playoffs", "gp": 7, "min": 280.0, "pts": 200, "fga": 120},
        {"player_id": 111, "player_name": "Traded Guard", "team_abbreviation": "LAL",
         "season_type": "Regular Season", "gp": 30, "min": 600.0, "pts": 240, "fga": 200},
        {"player_id": 222, "player_name": "No Position", "team_abbreviation": "UTA",
         "season_type": "Regular Season", "gp": 5, "min": 40.0, "pts": 10, "fga": 12},
        {"player_id": 333, "player_name": "Never Played", "team_abbreviation": "UTA",
         "season_type": "Regular Season", "gp": 0, "min": 0.0, "pts": 0, "fga": 0},
    ])
    advanced = pd.DataFrame([{"player_id": 203999, "season_type": "Regular Season",
                              "min": 34.8, "poss": 4854, "ts_pct": 0.67}])
    # `season_type` holds team ids upstream; it must not be used as a filter.
    rosters = pd.DataFrame([{"player_id": 203999, "season_type": "1610612743", "position": "C",
                             "num": "15", "birth_date": "FEB 19, 1995"}])
    crosswalk = pd.DataFrame([{"nba_player_id": 111, "nba_position": None, "espn_position": "PG"}])
    impact = pd.DataFrame([{"player_id": 203999, "season_type": "Regular Season", "war": 18.3}])
    bio = pd.DataFrame([
        {"player_id": 203999, "season_type": "Regular Season", "player_height_inches": 83,
         "player_weight": 284, "college": None, "country": "Serbia", "draft_year": "2014",
         "draft_round": "2", "draft_number": "41"},
        {"player_id": 111, "season_type": "Regular Season", "player_height_inches": 76,
         "player_weight": None, "college": "Michigan", "country": "USA",
         "draft_year": "Undrafted", "draft_round": "Undrafted", "draft_number": "Undrafted"},
    ])
    return base, advanced, rosters, crosswalk, impact, bio


class TestNba:
    def test_known_player_and_regular_season_only(self, nba_frames):
        base, advanced, rosters, crosswalk, impact, _ = nba_frames
        rows = {r["id"]: r for r in nba.build_season(base, advanced, rosters, crosswalk, impact)}
        c = rows["203999"]
        assert (c["name"], c["team"], c["pos"], c["group"], c["jersey"]) == (
            "Nik Center", "DEN", "C", "B", "15")
        assert c["gp"] == 65 and c["pts"] == 1799             # not the playoff line
        assert c["min"] == 2264.855                            # base total, not advanced per-game
        assert c["poss"] == 4854 and c["ts_pct"] == 0.67 and c["war"] == 18.3

    def test_position_falls_back_to_the_crosswalk(self, nba_frames):
        base, advanced, rosters, crosswalk, impact, _ = nba_frames
        rows = {r["id"]: r for r in nba.build_season(base, advanced, rosters, crosswalk, impact)}
        assert (rows["111"]["pos"], rows["111"]["group"]) == ("PG", "G")
        assert rows["222"]["pos"] is None and rows["222"]["group"] is None
        assert rows["111"]["poss"] is None and rows["111"]["jersey"] is None

    def test_players_with_no_minutes_are_left_out(self, nba_frames):
        assert "333" not in {r["id"] for r in nba.build_season(nba_frames[0])}

    def test_bios_and_undrafted(self, nba_frames):
        bios = nba.build_bios(nba_frames[5], nba_frames[2])
        assert bios["203999"] == {"height_in": 83.0, "weight_lb": 284.0, "college": None,
                                  "country": "Serbia", "draft_year": 2014.0, "draft_round": 2.0,
                                  "draft_pick": 41.0, "dob": "1995-02-19"}
        assert bios["111"]["draft_year"] == 0 and bios["111"]["weight_lb"] is None
        assert "dob" not in bios["111"]

    def test_season_label_is_the_start_year(self):
        assert nba.label(2025) == "2025-26" and nba.label(1999) == "1999-00"


# --------------------------------------------------------------------------
# College football
# --------------------------------------------------------------------------
@pytest.fixture
def cfb_frames():
    teams = pd.DataFrame([
        {"team_id": 194, "location": "Ohio State", "display_name": "Ohio State Buckeyes",
         "conference_short_name": "Big Ten", "is_fbs": True},
        {"team_id": 249, "location": "North Texas", "display_name": "North Texas Mean Green",
         "conference_short_name": "American", "is_fbs": True},
        {"team_id": 999, "location": "Small College", "display_name": "Small College",
         "conference_short_name": "Big Sky", "is_fbs": False},
    ])
    box = pd.DataFrame([
        # ids arrive as strings in older files
        {"athlete_id": "501", "athlete_name": "Jay Passer", "team_id": "194", "game_id": 1,
         "category": "passing", "jersey": "10", "completions/passingAttempts": "20/25",
         "passingYards": "250", "passingTouchdowns": "3", "interceptions": "1"},
        {"athlete_id": "501", "athlete_name": "Jay Passer", "team_id": "194", "game_id": 2,
         "category": "passing", "jersey": "10", "completions/passingAttempts": "10/15",
         "passingYards": "100", "passingTouchdowns": "0", "interceptions": "0"},
        {"athlete_id": 502, "athlete_name": "Sam Catcher", "team_id": 194, "game_id": 1,
         "category": "receiving", "receptions": "6", "receivingYards": "90",
         "receivingTouchdowns": "1"},
        # Two Ohio State players with the same name: name-keyed lines must not attach.
        {"athlete_id": 503, "athlete_name": "Twin Name", "team_id": 194, "game_id": 1,
         "category": "rushing", "rushingAttempts": "8", "rushingYards": "40", "rushingTouchdowns": "0"},
        {"athlete_id": 504, "athlete_name": "Twin Name", "team_id": 194, "game_id": 1,
         "category": "rushing", "rushingAttempts": "6", "rushingYards": "30", "rushingTouchdowns": "1"},
        {"athlete_id": 505, "athlete_name": "Kip Kicker", "team_id": 249, "game_id": 3,
         "category": "kicking", "fieldGoalsMade/fieldGoalAttempts": "2/3",
         "extraPointsMade/extraPointAttempts": "4/4"},
        {"athlete_id": 900, "athlete_name": "Fcs Guy", "team_id": 999, "game_id": 4,
         "category": "passing", "completions/passingAttempts": "9/9", "passingYards": "99"},
        # One garbage carry: under the listing minimum.
        {"athlete_id": 506, "athlete_name": "One Carry", "team_id": 194, "game_id": 1,
         "category": "rushing", "rushingAttempts": "1", "rushingYards": "2", "rushingTouchdowns": "0"},
    ])
    adv = {
        "passing": pd.DataFrame([
            {"pos_team_id": 194, "passer_player_name": "Jay Passer", "Att": 25, "EPA": 10.0,
             "CPOE": 0.2, "Sck": 1, "AirYds": 200, "SR": 0.6},
            {"pos_team_id": 194, "passer_player_name": "Jay Passer", "Att": 15, "EPA": -2.0,
             "CPOE": 0.0, "Sck": 0, "AirYds": 90, "SR": 0.4},
            {"pos_team_id": 194, "passer_player_name": "Nobody Known", "Att": 5, "EPA": 1.0}]),
        "rushing": pd.DataFrame([{"pos_team_id": 194, "rusher_player_name": "Twin Name",
                                  "Car": 8, "EPA": 3.0, "SR": 0.5}]),
        "receiving": pd.DataFrame([{"pos_team_id": 194, "receiver_player_name": "Sam Catcher",
                                    "Tar": 9, "EPA": 4.5, "AirYds": 80, "YAC": 30, "SR": 0.55}]),
    }
    tackles = pd.DataFrame([
        {"player_id": "601", "def_pos_team_id": 249, "player_name": "Lin Backer", "game_id": 3,
         "tackles": 7, "assists": 3},
        {"player_id": "601", "def_pos_team_id": 249, "player_name": "Lin Backer", "game_id": 5,
         "tackles": 4, "assists": 2}])
    kickers = pd.DataFrame([{"player_id": 505, "pos_team_id": 249, "fg_0_39_made": 2,
                             "fg_0_39_attempts": 2, "fg_40_49_made": 0, "fg_40_49_attempts": 1,
                             "fg_50_plus_made": 0, "fg_50_plus_attempts": 0}])
    usage = pd.DataFrame([{"player_id": "502", "pos_team_id": 194, "target_share": 0.25,
                           "touch_share": 0.1},
                          {"player_id": "601", "pos_team_id": 249, "target_share": 0.0,
                           "touch_share": 0.0}])
    rosters = pd.DataFrame([
        {"athlete_id": 501, "team_id": 194, "position_abbreviation": "QB", "jersey": "10",
         "full_name": "Jay Passer", "experience_display_value": "Sophomore", "height": 73.0,
         "weight": 214.0, "birth_place_city": "Carlsbad", "birth_place_state": "CA",
         "date_of_birth": None, "division": "fbs"},
        {"athlete_id": 601, "team_id": 249, "position_abbreviation": "LB",
         "full_name": "Lin Backer", "experience_display_value": "Senior", "division": "fbs"},
        {"athlete_id": 701, "team_id": 194, "position_abbreviation": "OT",
         "full_name": "Otto Tackle", "experience_display_value": "Junior", "height": 78.0,
         "weight": 310.0, "division": "fbs"},
    ])
    return teams, box, adv, tackles, kickers, usage, rosters


class TestCfb:
    def rows(self, f):
        teams, box, adv, tackles, kickers, usage, rosters = f
        return {r["id"]: r for r in cfb.build_season(
            2025, box, teams, rosters, adv=adv, usage=usage, tackles=tackles, kickers=kickers)}

    def test_known_quarterback_sums_string_box_scores(self, cfb_frames):
        qb = self.rows(cfb_frames)["501"]
        assert (qb["name"], qb["team"], qb["conf"], qb["p5"], qb["group"]) == (
            "Jay Passer", "Ohio State", "Big Ten", 1, "QB")
        assert (qb["pass_cmp"], qb["pass_att"], qb["pass_yds"], qb["pass_td"], qb["pass_int"]) == (
            30, 40, 350, 3, 1)
        assert qb["games"] == 2 and qb["jersey"] == "10" and qb["class"] == "Sophomore"

    def test_name_keyed_tables_join_on_team_and_name(self, cfb_frames):
        rows = self.rows(cfb_frames)
        qb = rows["501"]
        assert qb["pass_epa"] == 8.0 and qb["pass_sacks"] == 1 and qb["pass_air_yds"] == 290
        assert qb["pass_cpoe"] == pytest.approx(0.125)        # attempt-weighted
        wr = rows["502"]
        assert wr["targets"] == 9 and wr["rec_epa"] == 4.5 and wr["target_share"] == 0.25

    def test_shared_name_is_not_guessed(self, cfb_frames):
        rows = self.rows(cfb_frames)
        assert rows["503"]["rush_att"] == 8 and rows["504"]["rush_att"] == 6
        assert rows["503"].get("rush_epa") is None and rows["504"].get("rush_epa") is None

    def test_tackles_alone_make_a_defender_row(self, cfb_frames):
        lb = self.rows(cfb_frames)["601"]
        assert (lb["tackles"], lb["tackle_assists"], lb["games"], lb["group"]) == (11, 5, 2, "LB")
        assert lb["p5"] == 0 and lb["conf"] == "American"
        assert lb.get("target_share") is None                  # a zero share is not stored
        assert lb.get("tfl") is None                            # box score had no defensive line

    def test_kicker_and_bands(self, cfb_frames):
        k = self.rows(cfb_frames)["505"]
        assert (k["fg_made"], k["fg_att"], k["xp_made"], k["xp_att"]) == (2, 3, 4, 4)
        assert (k["fg_made_0_39"], k["fg_att_40_49"], k["group"]) == (2, 1, "K")

    def test_fbs_only_minimum_to_list_and_linemen(self, cfb_frames):
        rows = self.rows(cfb_frames)
        assert "900" not in rows                 # FCS
        assert "506" not in rows                 # one carry
        ol = rows["701"]
        assert ol["group"] == "OL" and ol["name"] == "Otto Tackle" and ol.get("games") is None

    def test_power_conferences(self):
        assert cfb.is_power("SEC", "Georgia", 2025) and cfb.is_power("FBS Indep.", "Notre Dame", 2025)
        assert cfb.is_power("Pac-12", "USC", 2023) and not cfb.is_power("Pac-12", "Oregon State", 2025)
        assert not cfb.is_power("American", "North Texas", 2025)

    def test_helpers(self):
        assert cfb.pair("11/17") == (11.0, 17.0) and cfb.pair(None) == (None, None)
        assert cfb.fold("José Núñez Jr.") == "josenunezjr"

    def test_bios(self, cfb_frames):
        bios = cfb.build_bios(cfb_frames[6])
        assert bios["501"] == {"height_in": 73.0, "weight_lb": 214.0,
                               "hometown": "Carlsbad, CA", "dob": None}
        assert bios["601"]["hometown"] is None and bios["601"]["height_in"] is None

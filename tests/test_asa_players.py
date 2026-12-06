"""Tests for the MLS player export from American Soccer Analysis
(soccer/clubs/data/asa_players.py), on payloads in the shape its API
returns. No network: the row builder is pure."""

from soccer.clubs.data import asa_players as asa
from soccer.clubs.data import understat_players as up

PLAYERS = {
    "p1": {"player_id": "p1", "player_name": " Forward One "},
    "p2": {"player_id": "p2", "player_name": "Traded Two"},
    "k1": {"player_id": "k1", "player_name": "Keeper One"},
}
TEAMS = {"A": "Alpha FC", "B": "Beta SC"}


def _xg(pid, team, pos, minutes, **over):
    line = {"player_id": pid, "team_id": team, "general_position": pos,
            "minutes_played": minutes, "shots": 0, "shots_on_target": 0, "goals": 0,
            "xgoals": 0.0, "key_passes": 0, "primary_assists": 0, "xassists": 0.0}
    line.update(over)
    return line


def _added(pid, team, **by_action):
    return {"player_id": pid, "team_id": team, "data": [
        {"action_type": a, "goals_added_above_avg": v, "goals_added_raw": 9.9, "count_actions": 1}
        for a, v in by_action.items()]}


def _payload():
    return {
        "xgoals": [
            _xg("p1", "A", "ST", 2700, shots=100, shots_on_target=45, goals=20, xgoals=18.5,
                key_passes=30, primary_assists=6, xassists=5.25),
            _xg("p2", "A", "CM", 400, shots=5, goals=1, xgoals=0.6, key_passes=8),
            _xg("p2", "B", "DM", 1600, shots=10, shots_on_target=3, goals=1, xgoals=1.1,
                key_passes=20, primary_assists=2, xassists=2.0),
            _xg("k1", "B", "GK", 3060),
            _xg("p9", "B", "W", 0),
        ],
        "penalties": [_xg("p1", "A", "ST", 2700, shots=4, goals=3, xgoals=3.12)],
        "xpass": [
            {"player_id": "p1", "team_id": "A", "count_games": 30, "attempted_passes": 600,
             "pass_completion_percentage": 0.75, "passes_completed_over_expected": 12.345},
            {"player_id": "p2", "team_id": "A", "count_games": 6, "attempted_passes": 200,
             "pass_completion_percentage": 0.9, "passes_completed_over_expected": 1.0},
            {"player_id": "p2", "team_id": "B", "count_games": 20, "attempted_passes": 800,
             "pass_completion_percentage": 0.85, "passes_completed_over_expected": -3.5},
        ],
        "goals_added": [
            _added("p1", "A", Shooting=2.0, Receiving=1.0, Passing=0.5, Dribbling=0.25,
                   Interrupting=-0.5, Fouling=0.1),
            _added("p2", "A", Passing=0.2, Interrupting=0.3),
            _added("p2", "B", Passing=0.4, Interrupting=0.7),
        ],
        "keepers": [{"player_id": "k1", "team_id": "B", "saves": 110, "goals_conceded": 40,
                     "goals_minus_xgoals_gk": -4.5}],
        "keeper_goals_added": [_added("k1", "B", Shotstopping=4.5, Passing=0.5, Claiming=-1.0)],
    }


def _rows(**kw):
    return {r["id"]: r for r in asa.build_rows(_payload(), PLAYERS, TEAMS, **kw)}


class TestBuildRows:
    def test_order_ids_and_dropped_lines(self):
        rows = asa.build_rows(_payload(), PLAYERS, TEAMS)
        assert [r["id"] for r in rows] == ["asak1", "asap1", "asap2"]   # by minutes; 0-min dropped
        assert all(r["league"] == "mls" for r in rows)

    def test_shooting_and_penalty_split(self):
        r = _rows()["asap1"]
        assert r["name"] == "Forward One" and r["team"] == "Alpha FC"
        assert (r["pos"], r["group"], r["min"], r["games"]) == ("ST", "FW", 2700, 30)
        assert (r["goals"], r["npg"], r["shots"], r["sot"]) == (20, 17, 100, 45)
        assert r["xg"] == 18.5 and r["npxg"] == 15.38
        assert (r["assists"], r["xa"], r["key_passes"]) == (6, 5.25, 30)

    def test_no_penalty_line_means_no_penalties(self):
        r = _rows()["asap2"]
        assert r["npg"] == r["goals"] == 2 and r["npxg"] == r["xg"] == 1.7

    def test_traded_player_is_summed_most_minutes_first(self):
        r = _rows()["asap2"]
        assert r["team"] == "Beta SC, Alpha FC" and r["pos"] == "DM" and r["group"] == "MF"
        assert r["min"] == 2000 and r["games"] == 26
        assert r["passes"] == 1000 and r["pass_cmp"] == 860 and r["pass_oe"] == -2.5
        assert r["gp_pass"] == 0.6 and r["gp_interrupt"] == 1.0 and r["gplus"] == 1.6

    def test_goals_added_is_above_average_by_action(self):
        r = _rows()["asap1"]
        assert (r["gp_shoot"], r["gp_receive"], r["gp_dribble"], r["gp_foul"]) == (2.0, 1.0, 0.25, 0.1)
        assert r["gplus"] == 3.35

    def test_keeper(self):
        r = _rows()["asak1"]
        assert r["group"] == "GK" and (r["saves"], r["ga"]) == (110, 40)
        assert r["goals_prevented"] == 4.5          # ASA's goals minus xG, flipped
        assert r["gplus"] == 4.0 and r["gp_shoot"] is None

    def test_cards_come_from_espn_or_are_left_for_write_season(self):
        bare = _rows()["asap1"]
        assert not {"yellow", "red", "fouls", "fouled"} & set(bare)
        carded = _rows(discipline={"p1": {"yellow": 4, "red": 1, "fouls": 30, "fouled": 50}})
        assert (carded["asap1"]["yellow"], carded["asap1"]["fouled"]) == (4, 50)
        assert "yellow" not in carded["asap2"]

    def test_a_run_without_espn_keeps_the_cards_already_written(self, tmp_path):
        with_cards = asa.build_rows(_payload(), PLAYERS, TEAMS,
                                    {"p1": {"yellow": 4, "red": 0, "fouls": 30, "fouled": 50}})
        up.write_season(2026, {"mls": with_cards}, tmp_path, source=asa.SOURCE_KEY)
        up.write_season(2026, {"mls": asa.build_rows(_payload(), PLAYERS, TEAMS)}, tmp_path,
                        source=asa.SOURCE_KEY)
        rows, sources = up.read_season(2026, tmp_path)
        assert sources == {"mls": "asa"}
        assert next(r for r in rows if r["id"] == "asap1")["yellow"] == 4

    def test_missing_tables_leave_blanks_not_zeros(self):
        payload = {"xgoals": _payload()["xgoals"]}
        r = {x["id"]: x for x in asa.build_rows(payload, PLAYERS, TEAMS)}["asap1"]
        assert r["goals"] == 20 and r["npg"] is None and r["games"] is None
        assert r["passes"] is None and r["gplus"] is None

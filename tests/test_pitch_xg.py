"""The stand-in for Understat: reading PitchAPI's payloads, putting its
numbers on Understat's scale, and which model inputs it may move. Offline."""

import numpy as np
import pandas as pd
import pytest

from soccer.clubs.data import pitch_xg, understat
from soccer.clubs.model import advanced as adv


def _match(mid="m_1", home="Arsenal", away="Chelsea", status="finished", day="2026-11-02"):
    return {"id": mid, "date": day, "status": status, "score_home": 2, "score_away": 1,
            "home_team": {"id": "t_h", "name": home}, "away_team": {"id": "t_a", "name": away}}


STATS = {"periods": [
    {"period": "FirstHalf", "groups": [{"items": [{"key": "expected_goals", "home": "0.1", "away": "0.1"}]}]},
    {"period": "All", "groups": [{"items": [
        {"key": "expected_goals", "home": "1.50", "away": "0.70"},
        {"key": "expected_goals_non_penalty", "home": "0.72", "away": "0.70"}]}]}]}
ADVANCED = {"teams": [  # away listed first: sides go by team id, not order
    {"team": {"id": "t_a"}, "defending": {"opponent_passes": 300, "defensive_actions": 20}},
    {"team": {"id": "t_h"}, "defending": {"opponent_passes": 200, "defensive_actions": 25}}]}
SHOTS = {"periods": [
    {"period": "FirstHalf", "shots": [{"team_id": "t_h", "expected_goals": 0.5},
                                      {"team_id": "t_a", "expected_goals": 0.5}]},
    {"period": "PenaltyShootout", "shots": [{"team_id": "t_h", "expected_goals": 0.78}]}]}


def _api(matches, broken=()):
    def get(path, key):
        if path.startswith("/leagues/"):
            return {"matches": matches}
        _, _, mid, part = path.split("/")
        if mid in broken:
            raise pitch_xg.Unavailable(f"{path}: HTTP 500")
        return {"stats": STATS, "advanced": ADVANCED, "shots": SHOTS}[part]
    return get


def test_expected_points():
    assert pitch_xg.expected_points([], []) == (1.0, 1.0)
    # 1-0, 0-1, 0-0 and 1-1 are equally likely.
    assert pitch_xg.expected_points([0.5], [0.5]) == pytest.approx((1.25, 1.25))
    assert sum(pitch_xg.expected_points([1.0], [])) == pytest.approx(3.0)


def test_parse_match_reads_full_match_values_by_side():
    row = pitch_xg.parse_match("epl", "2026-27", _match(), STATS, ADVANCED, SHOTS)
    assert (row["home_team"], row["away_team"]) == ("Arsenal FC", "Chelsea FC")
    assert (row["xg_home"], row["npxg_home"], row["xg_away"]) == (1.5, 0.72, 0.7)
    assert (row["ppda_att_home"], row["ppda_def_home"], row["ppda_att_away"]) == (200, 25, 300)
    assert row["xpts_home"] == pytest.approx(1.25)      # the shootout isn't counted


def test_a_match_without_published_numbers_is_left_out():
    assert pitch_xg.parse_match("epl", "2026-27", _match(), STATS, ADVANCED, {"periods": []}) is None
    assert pitch_xg.parse_match("epl", "2026-27", _match(), STATS, {"teams": []}, SHOTS) is None


def test_fetch_skips_known_unplayed_unmapped_and_broken_matches(monkeypatch, capsys):
    monkeypatch.setattr(pitch_xg, "_get", _api(
        [_match("m_known"), _match("m_next", status="scheduled"), _match("m_odd", home="Nowhere"),
         _match("m_bad"), _match("m_new")], broken={"m_bad"}))
    rows = pitch_xg.fetch_league("epl", "2026-27", "k", {"m_known"})
    assert [r["match_id"] for r in rows] == ["m_new"]
    out = capsys.readouterr().out
    assert "Nowhere" in out and "HTTP 500" in out


def test_failed_runs_leave_the_committed_file_alone(tmp_path, monkeypatch):
    out = tmp_path / "pitch_xg.csv"
    out.write_text("untouched")
    monkeypatch.setattr(pitch_xg, "OUT_CSV", out)
    monkeypatch.setattr(pitch_xg, "_committed", lambda path: [])
    monkeypatch.delenv(pitch_xg.KEY_ENV, raising=False)
    assert pitch_xg.main([]) == 1

    def down(path, key):
        raise pitch_xg.Unavailable(f"{path}: HTTP 403")
    monkeypatch.setenv(pitch_xg.KEY_ENV, "k")
    monkeypatch.setattr(pitch_xg, "_get", down)
    assert pitch_xg.main([]) == 1
    assert out.read_text() == "untouched"


def test_write_replaces_refetched_matches_and_keeps_the_rest(tmp_path):
    out = tmp_path / "pitch_xg.csv"
    old = pitch_xg.parse_match("epl", "2026-27", _match("m_1"), STATS, ADVANCED, SHOTS)
    pitch_xg.write([old, {**old, "match_id": "m_2"}], out)
    assert pitch_xg.write([{**old, "xg_home": 9.0}], out) == 2
    df = pd.read_csv(out).set_index("match_id")
    assert df["xg_home"].to_dict() == {"m_1": 9.0, "m_2": 1.5}


def test_a_corrected_date_moves_the_committed_row_even_without_a_fetch(tmp_path, monkeypatch):
    out = tmp_path / "pitch_xg.csv"
    row = pitch_xg.parse_match("epl", "2026-27", _match(), STATS, ADVANCED, SHOTS)
    pitch_xg.write([row], out)
    monkeypatch.setattr(pitch_xg, "OUT_CSV", out)
    monkeypatch.setattr(pitch_xg, "_results_index", lambda: {
        ("epl", "2026-27", "Arsenal FC", "Chelsea FC"): ("2026-11-03", 2, 1)})
    monkeypatch.delenv(pitch_xg.KEY_ENV, raising=False)
    assert pitch_xg.main([]) == 1
    df = pd.read_csv(out)
    assert df["date"].tolist() == ["2026-11-03"] and df["xg_home"].tolist() == [1.5]


def test_matches_understat_missed_on_its_last_day_are_used_once(tmp_path):
    base = pitch_xg.parse_match("epl", "2026-27", _match(day="2026-11-01"), STATS, ADVANCED, SHOTS)
    rows = [{**base, "match_id": f"{h}{a}{d}", "home_team": h, "away_team": a, "date": d} for h, a, d in (
        ("A", "B", "2026-11-01"),       # Understat has it
        ("C", "D", "2026-11-01"),       # Understat has it the other way round
        ("E", "F", "2026-11-01"),       # missed
        ("G", "H", "2026-10-31"))]      # missed, but before its last day
    ours, theirs = tmp_path / "p.csv", tmp_path / "us.csv"
    pitch_xg.write(rows, ours)
    pd.DataFrame({"league": "epl", "date": "2026-11-01", "home_team": ["A", "D"],
                  "away_team": ["B", "C"]}).to_csv(theirs, index=False)
    assert pitch_xg.load_scaled(ours, theirs)["home_team"].tolist() == ["E"]


def test_only_matches_after_understat_stopped_are_used_and_scaled(tmp_path):
    base = pitch_xg.parse_match("epl", "2026-27", _match(), STATS, ADVANCED, SHOTS)
    rows = [{**base, "league": lg, "date": d, "match_id": f"{lg}{d}"} for lg, d in
            (("epl", "2026-10-31"), ("epl", "2026-11-02"), ("serie_a", "2026-11-02"))]
    ours, theirs = tmp_path / "p.csv", tmp_path / "us.csv"
    pitch_xg.write(rows, ours)
    pd.DataFrame({"league": ["epl", "serie_a"], "date": ["2026-10-31", "2026-11-08"],
                  "home_team": "Arsenal FC", "away_team": "Chelsea FC"}).to_csv(theirs, index=False)
    out = pitch_xg.load_scaled(ours, theirs)
    assert list(zip(out["league"], out["date"])) == [("epl", "2026-11-02")]
    slope, intercept = pitch_xg.SCALE["xg"]
    assert out["xg_home"][0] == pytest.approx(slope * 1.5 + intercept, abs=1e-3)
    slope, intercept = pitch_xg.SCALE["ppda"]
    assert out["ppda_att_home"][0] / out["ppda_def_home"][0] == pytest.approx(slope * 8 + intercept, abs=1e-2)


def test_committed_rows_all_land_on_a_result():
    df = pd.read_csv(pitch_xg.OUT_CSV)
    assert list(df.columns) == pitch_xg.COLUMNS and df.notna().all().all()
    index = pitch_xg._results_index()
    for r in df.itertuples():
        assert index[r.league, r.season, r.home_team, r.away_team] == (r.date, r.goals_home, r.goals_away)


def _metrics(stand_in_rounds):
    """Ten weekly A-B matches; the last `stand_in_rounds` have no deep completions."""
    rows = []
    for w in range(10):
        day = (pd.Timestamp("2026-09-05") + pd.Timedelta(days=7 * w)).date().isoformat()
        rows.append({"league": "epl", "season": "2026-27", "date": day, "match_id": str(w),
                     "home_team": "A", "away_team": "B", "goals_home": 1, "goals_away": 0,
                     "xg_home": 1.0 + w, "xg_away": 1.0, "npxg_home": 0.5 + w, "npxg_away": 0.9,
                     "xpts_home": 1.0 + w / 10, "xpts_away": 0.7, "ppda_att_home": 100.0,
                     "ppda_def_home": 10.0 + w, "ppda_att_away": 100.0, "ppda_def_away": 10.0,
                     "deep_home": 10.0 + w, "deep_away": 4.0})
    proc = pd.DataFrame(rows, columns=understat.COLUMNS)
    shots = proc[["league", "date", "home_team", "away_team"]].assign(
        shots_home=10, shots_away=10, sot_home=4, sot_away=3)
    m = adv.match_metrics(proc, legacy_xg=proc.iloc[0:0], shots=shots)
    late = m.index[len(m) - stand_in_rounds:]
    m.loc[late, ["deep_home", "deep_away"]] = np.nan
    m.loc[late, "source"] = adv.STAND_IN
    return m


def test_stand_in_moves_everything_but_deep_completions():
    fixture = pd.DataFrame([{"league": "epl", "season": "2026-27", "date": "2026-11-14",
                             "home_team": "A", "away_team": "B"}])
    m = _metrics(4)
    frozen = adv.attach_advanced(fixture, matches=m[m["source"] != adv.STAND_IN],
                                 calendar=adv._calendar(), keep_sides=True)
    live = adv.attach_advanced(fixture, matches=m, calendar=adv._calendar(), keep_sides=True)
    for col in ("home_xg_for_r10", "home_npxg_for_r10", "home_xpts_for_r10"):
        assert live[col][0] > frozen[col][0]
    assert live["home_ppda_for_r10"][0] < frozen["home_ppda_for_r10"][0]
    deep = [c for c in adv.ALL_ADVANCED_SIDES if "deep" in c] + ["deep_diff", "deep_share_diff"]
    pd.testing.assert_frame_equal(live[deep], frozen[deep])
    assert frozen[deep].notna().all().all()

"""The stand-in xG layer: parsing football-data.co.uk's HxG/AxG, putting it
on Understat's scale, and which model inputs it may move. All offline."""

import numpy as np
import pandas as pd
import pytest

from soccer.clubs.data import fd_xg, understat
from soccer.clubs.model import advanced as adv

HEAD = "Date,HomeTeam,AwayTeam,FTHG,FTAG,HxG,AxG\n"


def test_parse_maps_names_and_skips_rows_without_xg():
    rows, unknown = fd_xg.parse_csv(
        HEAD + "02/11/2026,Arsenal,Chelsea,2,1,1.5,0.7\n"
               "03/11/2026,Everton,Fulham,1,1,,\n"
               "04/11/2026,Nowhere,Fulham,1,1,1.0,1.0\n", "epl", "2026-27")
    assert [(r["date"], r["home_team"], r["xg_home"], r["xg_away"]) for r in rows] == [
        ("2026-11-02", "Arsenal FC", 1.5, 0.7)]
    assert unknown == {"Nowhere"}


def test_file_without_the_xg_columns_gives_nothing():
    assert fd_xg.parse_csv("Date,HomeTeam,AwayTeam,FTHG,FTAG\n"
                           "02/11/2025,Arsenal,Chelsea,2,1\n", "epl", "2025-26") == ([], set())


def test_only_matches_after_understat_stopped_are_used_and_scaled(tmp_path):
    def rows(*days):
        return pd.DataFrame([{"league": lg, "season": "2026-27", "date": d, "home_team": "A",
                              "away_team": "B", "xg_home": 1.0, "xg_away": 2.0} for lg, d in days])
    ours, theirs = tmp_path / "fd.csv", tmp_path / "us.csv"
    rows(("epl", "2026-10-31"), ("epl", "2026-11-02"), ("serie_a", "2026-11-02")).to_csv(ours, index=False)
    rows(("epl", "2026-10-31"), ("serie_a", "2026-11-08")).to_csv(theirs, index=False)
    out = fd_xg.load_scaled(ours, theirs)
    assert list(zip(out["league"], out["date"])) == [("epl", "2026-11-02")]
    assert out["xg_home"][0] == pytest.approx(fd_xg.SLOPE + fd_xg.INTERCEPT)


def _metrics(stand_in_rounds):
    """Ten weekly A-B matches; the last `stand_in_rounds` carry only xG."""
    rows = []
    for w in range(10):
        day = (pd.Timestamp("2026-09-05") + pd.Timedelta(days=7 * w)).date().isoformat()
        rows.append({"league": "epl", "season": "2026-27", "date": day, "match_id": str(w),
                     "home_team": "A", "away_team": "B", "goals_home": 1, "goals_away": 0,
                     "xg_home": 1.0 + w, "xg_away": 1.0, "npxg_home": 0.5 + w, "npxg_away": 0.9,
                     "xpts_home": 2.0, "xpts_away": 0.7, "ppda_att_home": 100.0,
                     "ppda_def_home": 10.0 + w, "ppda_att_away": 100.0, "ppda_def_away": 10.0,
                     "deep_home": 10.0 + w, "deep_away": 4.0})
    proc = pd.DataFrame(rows)
    shots = proc[["league", "date", "home_team", "away_team"]].assign(
        shots_home=10, shots_away=10, sot_home=4, sot_away=3)
    m = adv.match_metrics(proc, legacy_xg=proc.iloc[0:0], shots=shots)
    late = m.index[len(m) - stand_in_rounds:] if stand_in_rounds else m.index[:0]
    only_xg = [c for c in understat.COLUMNS if c.startswith(("npxg", "xpts", "ppda", "deep"))]
    m.loc[late, only_xg + ["ppda_home", "ppda_away"]] = np.nan
    m.loc[late, "source"] = adv.STAND_IN
    return m


def test_stand_in_moves_total_xg_and_nothing_else():
    fixture = pd.DataFrame([{"league": "epl", "season": "2026-27", "date": "2026-11-14",
                             "home_team": "A", "away_team": "B"}])
    m = _metrics(4)
    frozen = adv.attach_advanced(fixture, matches=m[m["source"] != adv.STAND_IN],
                                 calendar=adv._calendar(), keep_sides=True)
    live = adv.attach_advanced(fixture, matches=m, calendar=adv._calendar(), keep_sides=True)
    assert live["home_xg_for_r10"][0] > frozen["home_xg_for_r10"][0]
    others = [c for c in adv.ALL_ADVANCED_SIDES if any(k in c for k in ("npxg", "xpts", "ppda", "deep"))]
    pd.testing.assert_frame_equal(live[others], frozen[others])
    assert frozen[others].notna().all().all()

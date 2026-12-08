"""Tests for the college-football daily pipeline: score model, slate,
idempotent grading with the paired always-home baseline, rolling ledger
windows, and the season Monte Carlo's probability-mass identities."""

import math

import pandas as pd
import pytest

from CFB.daily import grade, predict, scoring, simulate
from CFB.daily.config import ALWAYS_HOME_P, BOWL_ELIGIBLE_WINS
from CFB.daily.state import DailyState, as_of
from CFB.model.elo import CfbEloEngine

COLS = ["game_id", "season", "week", "season_type", "date", "start_utc",
        "home_team", "away_team", "home_conference", "away_conference",
        "home_division", "away_division", "home_points", "away_points",
        "neutral_site", "conference_game", "completed", "notes"]


def _row(gid, date, home, away, hp=None, ap=None, hconf="SEC", aconf="SEC",
         hdiv="fbs", adiv="fbs", neutral=False, notes="", week=1,
         season_type="regular"):
    completed = hp is not None
    return [gid, 2026, week, season_type, date, f"{date}T20:00:00Z", home, away,
            hconf, aconf, hdiv, adiv, hp, ap, neutral,
            hconf == aconf and hdiv == "fbs" and adiv == "fbs", completed, notes]


def _games(rows):
    df = pd.DataFrame(rows, columns=COLS)
    df["completed"] = df["completed"].astype(bool)
    return df


def _state(games, ratings, conferences):
    engine = CfbEloEngine(k=30.0, home_advantage=60.0, fcs_rating=1000.0,
                          entry_rating=1300.0)
    engine.roll_season(2026, conferences)
    engine.ratings.update(ratings)
    params = scoring.ScoreParams(margin_a=0.0, margin_b=0.05, league_total=52.0)
    return DailyState(engine=engine, history=None, games=games,
                      score_params=params, rates=scoring.TeamRates(), season=2026)


class TestScoring:
    def test_expected_score_splits_total_and_margin(self):
        p = scoring.ScoreParams(margin_a=0.0, margin_b=0.05, league_total=52.0)
        home, away = p.expected_score(200.0)          # +10 points
        assert home + away == pytest.approx(52.0, abs=0.11)
        assert home - away == pytest.approx(10.0, abs=0.11)
        assert p.elo_per_point == pytest.approx(20.0)

    def test_team_rates_shrink_toward_league_and_clip(self):
        r = scoring.TeamRates()
        assert r.attack("Nobody") == pytest.approx(1.0)
        for _ in range(30):
            r.observe("Hot", "Cold", 60, 3)
        assert r.attack("Hot") > 1.3 and r.defense("Hot") < 0.6
        assert scoring.TOTAL_MIN <= r.matchup_total("Hot", "Cold") <= scoring.TOTAL_MAX


class TestAsOf:
    def test_results_on_or_after_run_date_are_masked(self):
        g = _games([_row(1, "2026-09-05", "A", "B", 20, 10),
                    _row(2, "2026-09-06", "C", "D", 7, 3)])
        m = as_of(g, "2026-09-06")
        assert bool(m.loc[0, "completed"]) and not bool(m.loc[1, "completed"])
        assert pd.isna(m.loc[1, "home_points"])


class TestSlate:
    def test_slate_window_pick_and_fcs_flag(self):
        g = _games([
            _row(1, "2026-09-05", "A", "B"),
            _row(2, "2026-09-05", "C", "Podunk", adiv="fcs", aconf=None),
            _row(3, "2026-09-08", "A", "C"),          # outside the 2-day window
            _row(4, "2026-09-04", "B", "C", 21, 7),   # already played
        ])
        st = _state(g, {"A": 1500.0, "B": 1650.0, "C": 1500.0},
                    {"A": "SEC", "B": "SEC", "C": "SEC"})
        slate = predict.build_slate(st, "2026-09-05")
        assert list(slate["game_id"]) == [1, 2]
        ab = slate.iloc[0]
        assert ab["pick"] == "B" and ab["p_home"] < 0.5
        assert ab["pick_prob"] == pytest.approx(1 - ab["p_home"], abs=1e-4)
        fcs = slate.iloc[1]
        assert bool(fcs["away_fcs"]) and fcs["elo_away_pre"] == 1000.0
        assert fcs["pred_home_score"] > fcs["pred_away_score"]


class TestGrading:
    @pytest.fixture(autouse=True)
    def _tmp_paths(self, tmp_path, monkeypatch):
        monkeypatch.setattr(grade, "PREDICTIONS_DIR", tmp_path)
        monkeypatch.setattr(grade, "GRADES_CSV", tmp_path / "grades.csv")
        self.dir = tmp_path

    def _write_slate(self, name="slate_2026-09-05.csv"):
        pd.DataFrame([
            {"game_id": 1, "date": "2026-09-05", "season": 2026, "week": 1,
             "home_team": "A", "away_team": "B", "neutral": False,
             "home_fcs": False, "away_fcs": False,
             "pick": "A", "p_home": 0.6, "pick_prob": 0.6,
             "pred_home_score": 30.0, "pred_away_score": 20.0},
            {"game_id": 2, "date": "2026-09-06", "season": 2026, "week": 1,
             "home_team": "C", "away_team": "D", "neutral": True,
             "home_fcs": False, "away_fcs": False,
             "pick": "D", "p_home": 0.3, "pick_prob": 0.7,
             "pred_home_score": 20.0, "pred_away_score": 28.0},
        ]).to_csv(self.dir / name, index=False)

    def test_grades_only_played_and_scores_paired_baseline(self):
        self._write_slate()
        games = _games([_row(1, "2026-09-05", "A", "B", 24, 21),
                        _row(2, "2026-09-06", "C", "D")])
        graded = grade.grade_all(games, "2026-09-06")
        assert len(graded) == 1
        r = graded.iloc[0]
        assert bool(r["pick_correct"]) and r["home_win"] == 1.0
        assert r["log_loss"] == pytest.approx(-math.log(0.6), abs=1e-3)
        assert r["home_log_loss"] == pytest.approx(-math.log(ALWAYS_HOME_P), abs=1e-3)
        assert r["d_ll"] == pytest.approx(r["log_loss"] - r["home_log_loss"], abs=1e-3)
        assert r["margin_err"] == pytest.approx(7.0)

    def test_neutral_baseline_is_coin_flip_and_grading_is_idempotent(self):
        self._write_slate()
        games = _games([_row(1, "2026-09-05", "A", "B", 24, 21),
                        _row(2, "2026-09-06", "C", "D", 10, 31, neutral=True)])
        first = grade.grade_all(games, "2026-09-07")
        assert len(first) == 2
        neutral = first[first["game_id"] == 2].iloc[0]
        assert neutral["home_log_loss"] == pytest.approx(-math.log(0.5), abs=1e-3)
        assert bool(neutral["pick_correct"])
        again = grade.grade_all(games, "2026-09-08")
        assert len(again) == 0
        # A second slate file carrying the same game (overlapping windows)
        # must not double count either.
        self._write_slate("slate_2026-09-06.csv")
        assert len(grade.grade_all(games, "2026-09-09")) == 0
        summary = grade.ledger_summary("2026-09-09")
        assert summary["graded"] == 2 and summary["correct"] == 2
        assert summary["rolling"]["7d"]["graded"] == 2
        assert summary["d_ll_se"] is not None

    def test_recent_grades_window(self):
        self._write_slate()
        games = _games([_row(1, "2026-09-05", "A", "B", 24, 21),
                        _row(2, "2026-09-06", "C", "D", 10, 31, neutral=True)])
        grade.grade_all(games, "2026-09-07")
        recent = grade.recent_grades("2026-09-12", days=7)
        assert list(recent["game_id"]) == [1, 2]
        assert grade.recent_grades("2026-09-20", days=7).empty


class TestSimulate:
    def _league(self):
        teams = list("ABCDEFGH")
        confs = {t: ("East" if t in "ABCD" else "West") for t in teams}
        rows = [_row(1, "2026-09-05", "A", "B", 28, 10, hconf="East", aconf="East")]
        gid = 2
        for h in teams:
            for a in teams:
                if h != a and (h, a) not in (("A", "B"), ("B", "A")) and gid <= 30:
                    rows.append(_row(gid, "2026-10-01", h, a,
                                     hconf=confs[h], aconf=confs[a]))
                    gid += 1
        rows.append(_row(99, "2026-11-20", "A", "Podunk", adiv="fcs", aconf=None,
                         hconf="East"))
        games = _games(rows)
        ratings = {t: 1650 - 40 * i for i, t in enumerate(teams)}
        return _state(games, ratings, confs)

    def test_records_and_mass_identities(self):
        st = self._league()
        rec = simulate.current_records(st.games, 2026, st.fbs_teams()).set_index("team")
        assert rec.loc["A", "wins"] == 1 and rec.loc["A", "conf_wins"] == 1
        assert rec.loc["B", "losses"] == 1 and rec.loc["B", "pts_diff"] == -18
        sim = simulate.simulate_season(st, n_sims=400, seed=3)
        teams = sim["teams"]
        assert len(teams) == 8
        by_conf = {}
        for t in teams:
            by_conf.setdefault(t["conference"], []).append(t)
        for conf, members in by_conf.items():
            assert sum(m["p_conf_title"] for m in members) == pytest.approx(1.0, abs=1e-6)
            assert sum(m["p_ccg"] for m in members) == pytest.approx(2.0, abs=1e-6)
        a = next(t for t in teams if t["team"] == "A")
        assert a["wins"] == 1 and a["exp_wins"] >= 1.0
        assert 0.0 <= a["p_bowl"] <= 1.0 and 0.0 <= a["p_undefeated"] <= 1.0
        # Strongest team should be the most likely East champion.
        east = sorted(by_conf["East"], key=lambda t: -t["p_conf_title"])
        assert east[0]["team"] == "A"

    def test_projection_checkpoints_and_payload(self):
        from CFB.daily.export_site import elo_projection_payload
        st = self._league()
        futures = simulate.simulate_season(st, n_sims=400, seed=3)
        proj = futures["projection"]
        # Two remaining game dates in the fixture set, both checkpoints;
        # the FCS opponent's date is one of them and never updates Podunk.
        assert proj["dates"] == ["2026-10-01", "2026-11-20"]
        assert set(proj["median"]) == set(st.fbs_teams())
        for team, median in proj["median"].items():
            assert len(median) == 2
            for value, (lo, hi) in zip(median, proj["band"][team]):
                assert lo <= value <= hi
        payload = elo_projection_payload(futures, "2026-09-20")
        assert futures.get("projection") is None
        a = payload["teams"]["A"]
        now = next(t for t in futures["teams"] if t["team"] == "A")["elo"]
        assert a[0] == ["2026-09-20", now, now, now]
        assert [p[0] for p in a[1:]] == proj["dates"]
        # Sample seasons line up point-for-point with the median run and
        # open on the same actual rating.
        paths = payload["samples"]["A"]
        assert len(paths) == 12
        assert all(len(path) == len(a) and path[0] == now for path in paths)

    def test_as_of_keeps_checkpoints_in_the_future(self):
        st = self._league()
        sim = simulate.simulate_season(st, n_sims=200, seed=3, as_of="2026-10-15")
        # The October games are still simulated; they just fold into the
        # first checkpoint after the run date instead of dating one.
        assert sim["projection"]["dates"] == ["2026-11-20"]

    def test_played_ccg_is_final(self):
        st = self._league()
        extra = _games([_row(200, "2026-12-05", "C", "A", 30, 27, hconf="East",
                             aconf="East", neutral=True, notes="East Championship",
                             week=14)])
        st.games = pd.concat([st.games, extra], ignore_index=True)
        sim = simulate.simulate_season(st, n_sims=50, seed=1)
        got = {t["team"]: t for t in sim["teams"]}
        assert got["C"]["p_conf_title"] == 1.0 and got["A"]["p_conf_title"] == 0.0
        assert got["A"]["p_ccg"] == 1.0 and got["B"]["p_ccg"] == 0.0
        assert BOWL_ELIGIBLE_WINS == 6


class TestSitePayload:
    def test_conference_bands_and_preseason(self):
        from CFB.daily.export_site import conferences_payload, ratings_payload
        rows = [
            _row(1, "2026-09-05", "A", "B", 20, 10, hconf="East", aconf="East"),
            _row(2, "2026-09-12", "C", "D", hconf="West", aconf="West"),
        ]
        confs = {"A": "East", "B": "East", "C": "West", "D": "West", "E": "East"}
        st = _state(_games(rows), {"A": 1600.0, "B": 1500.0, "C": 1450.0,
                                   "D": 1350.0, "E": 1400.0}, confs)
        pre = {"A": 1580.0, "B": 1520.0, "C": 1450.0, "D": 1350.0, "E": 1400.0}
        ratings = ratings_payload(st, preseason=pre)
        a = next(r for r in ratings if r["team"] == "A")
        assert a["rank"] == 1 and a["preseason_rank"] == 1 and a["preseason_elo"] == 1580.0
        b = next(r for r in ratings if r["team"] == "B")
        assert b["wins"] == 0 and b["losses"] == 1 and b["preseason_rank"] == 2
        conf = conferences_payload(ratings, top_n=3)
        east = conf["East"]
        assert east["teams"] == 3 and east["medianElo"] == 1500.0
        assert east["avgElo"] == pytest.approx(1500.0)
        assert east["preseasonAvgElo"] == pytest.approx(1500.0)
        assert east["top4Elo"] is None            # fewer than four programs
        assert east["topN"] == 2 and east["bestTeam"] == "A" and east["worstTeam"] == "E"
        west = conf["West"]
        assert west["medianElo"] == 1400.0 and west["topN"] == 1

    def test_interconference_payload(self):
        from CFB.daily.export_site import interconference_payload
        base = dict(home_fcs=False, away_fcs=False, neutral=False, elo_home_pre=1500.0,
                    elo_away_pre=1500.0, elo_diff=60.0, week=1, season_type="regular",
                    date="2026-09-05")
        h = pd.DataFrame([
            # interconference, this season and last
            {**base, "game_id": 1, "season": 2026, "home_team": "A", "away_team": "C",
             "home_conference": "East", "away_conference": "West", "p_home": 0.7,
             "home_win": 1.0, "home_points": 30.0, "away_points": 20.0},
            {**base, "game_id": 2, "season": 2025, "date": "2025-09-06", "home_team": "C", "away_team": "B",
             "home_conference": "West", "away_conference": "East", "p_home": 0.6,
             "home_win": 0.0, "home_points": 10.0, "away_points": 14.0},
            # in-conference -> baseline only
            {**base, "game_id": 3, "season": 2026, "home_team": "A", "away_team": "B",
             "home_conference": "East", "away_conference": "East", "p_home": 0.8,
             "home_win": 1.0, "home_points": 21.0, "away_points": 7.0},
            # FCS opponent and an older season -> dropped
            {**base, "game_id": 4, "season": 2026, "home_team": "A", "away_team": "F",
             "home_conference": "East", "away_conference": "Big Sky", "away_fcs": True,
             "p_home": 0.95, "home_win": 1.0, "home_points": 50.0, "away_points": 0.0},
            {**base, "game_id": 5, "season": 2024, "home_team": "A", "away_team": "C",
             "home_conference": "East", "away_conference": "West", "p_home": 0.5,
             "home_win": 1.0, "home_points": 3.0, "away_points": 0.0},
        ])
        out = interconference_payload(h, 2026)
        assert out["seasons"] == [2025, 2026]
        assert [g["game_id"] for g in out["games"]] == [2, 1]
        assert out["games"][1]["home_conference"] == "East"
        (f,) = out["fcs_games"]
        assert f["game_id"] == 4 and f["away_fcs"] and not f["home_fcs"]
        assert all(g["game_id"] != 4 for g in out["games"])
        (b,) = out["conference_baseline"]
        assert b["season"] == 2026 and b["games"] == 1 and b["correct"] == 1
        assert b["ll_sum"] == pytest.approx(-math.log(0.8), abs=1e-4)
        assert b["brier_sum"] == pytest.approx(0.04, abs=1e-4)


class TestSeasonOver:
    """Round 6: no regular-season or conference title game left means no
    season simulation, and the champions are read off the results."""

    def _finished(self):
        teams = list("ABCDEFGH")
        confs = {t: ("East" if t in "ABCD" else "West") for t in teams}
        rows, gid = [], 1
        for conf in ("ABCD", "EFGH"):
            for i, h in enumerate(conf):
                for a in conf[i + 1:]:
                    rows.append(_row(gid, "2026-10-01", h, a, 30, 10 + 3 * i, hconf=confs[h], aconf=confs[a]))
                    gid += 1
        st = _state(_games(rows), {t: 1650 - 40 * i for i, t in enumerate(teams)}, confs)
        return st, gid

    def test_the_season_is_over_only_when_every_regular_season_game_is_final(self):
        st, gid = self._finished()
        assert simulate.season_over(st)
        st.games = pd.concat([st.games, _games([_row(gid, "2026-12-12", "A", "E", hconf="East", aconf="West")])],
                             ignore_index=True)
        assert not simulate.season_over(st)                  # one game left (Army-Navy, in real life)
        st.games.loc[st.games["game_id"] == gid, ["home_points", "away_points", "completed"]] = [21, 17, True]
        assert simulate.season_over(st)
        bowl = _games([_row(gid + 1, "2026-12-20", "A", "F", hconf="East", aconf="West", season_type="postseason")])
        st.games = pd.concat([st.games, bowl], ignore_index=True)
        assert simulate.season_over(st)                      # bowls and the playoff do not count

    def test_an_unplayed_title_game_keeps_the_season_open(self):
        st, gid = self._finished()
        ccg = _games([_row(gid, "2026-12-05", "A", "B", hconf="East", aconf="East", neutral=True,
                           notes="East Championship", week=14)])
        st.games = pd.concat([st.games, ccg], ignore_index=True)
        assert not simulate.season_over(st)

    def test_champions_are_the_title_game_winners_else_the_best_record(self):
        st, gid = self._finished()
        ccg = _games([_row(gid, "2026-12-05", "A", "B", 20, 23, hconf="East", aconf="East", neutral=True,
                           notes="East Championship", week=14)])
        st.games = pd.concat([st.games, ccg], ignore_index=True)
        champs = simulate.decided_champions(st)
        assert champs["East"] == {"team": "B", "p": 1.0}     # B won the title game; A had the better record
        assert champs["West"] == {"team": "E", "p": 1.0, "by": "record"}     # no title game on the spine

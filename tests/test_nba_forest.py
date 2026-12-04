"""Tests for the NBA forest model's building blocks (nba/model/forest.py
and friends): shot zones and shot quality, the player-value as-of rule
and team versions, the closing line, the margin-to-probability model, and
the backward-elimination loop with its 10-feature floor."""

import numpy as np
import pandas as pd
import pytest

from nba.model import forest as FR
from nba.model import odds, player_value as PV, shotstats as SS

BOS, NYK = "Boston Celtics", "New York Knicks"


# --------------------------------------------------------------------------
# shot zones and shot quality
# --------------------------------------------------------------------------
def shot(game, team, x, y, made, kind="Jump Shot"):
    return {"game_id": game, "team_id": team, "coordinate_x_raw": x, "coordinate_y_raw": y,
            "scoring_play": made, "type_text": kind}


class TestShots:
    def test_zones_from_coordinates(self):
        s = pd.DataFrame([
            shot(1, 2, 25, 1, True, "Driving Layup Shot"),     # at the rim
            shot(1, 2, 25, 8, False),                          # short
            shot(1, 2, 25, 14, False),                         # mid-range
            shot(1, 2, 25, 20, True),                          # long two
            shot(1, 2, 2, 3, True),                            # corner three (23 ft across)
            shot(1, 2, 25, 25, False),                         # above the break
            shot(1, 2, 25, 30, False),                         # deep three
            shot(1, 2, 25, 14, True, "Free Throw - 1 of 2"),   # not a field goal
        ])
        c = SS.classify(s)
        assert c["zone"].tolist() == ["rim", "short", "mid", "long2", "corner3", "arc3", "deep3"]
        assert c["three"].tolist() == [False, False, False, False, True, True, True]
        assert c["layup"].tolist()[0] and not c["dunk"].any()

    def test_league_rates_use_earlier_dates_only(self):
        fga = pd.DataFrame({
            "date": pd.to_datetime(["2025-11-01"] * 4 + ["2025-11-02"] * 2 + ["2025-11-03"]),
            "zone": ["rim"] * 7, "made": [True, True, True, False, False, False, True]})
        old = SS.MIN_ZONE_SHOTS
        SS.MIN_ZONE_SHOTS = 1
        try:
            r = SS.zone_rates(fga)["rim"]
        finally:
            SS.MIN_ZONE_SHOTS = old
        assert np.isnan(r.loc["2025-11-01"])                    # nothing before day one
        assert r.loc["2025-11-02"] == pytest.approx(0.75)       # day one only
        assert r.loc["2025-11-03"] == pytest.approx(0.5)        # days one and two, not today

    def test_team_game_rates_and_quality_gap(self, monkeypatch):
        monkeypatch.setattr(SS, "MIN_ZONE_SHOTS", 1)
        d1, d2 = pd.Timestamp("2025-11-01"), pd.Timestamp("2025-11-03")
        spine = pd.DataFrame([
            {"game_id": 1, "date": d1, "tip": d1, "played": True},
            {"game_id": 2, "date": d2, "tip": d2, "played": True}])
        shots = pd.DataFrame(
            [shot(1, 2, 25, 1, True, "Layup Shot")] * 6 + [shot(1, 2, 25, 1, False, "Layup Shot")] * 4
            + [shot(1, 18, 25, 1, True, "Dunk Shot")] * 5 + [shot(1, 18, 25, 1, False, "Layup Shot")] * 5
            # game 2: Boston takes ten rim shots and makes them all
            + [shot(2, 2, 25, 1, True, "Driving Dunk Shot")] * 10
            + [shot(2, 18, 25, 1, False, "Layup Shot")] * 10)
        box = pd.DataFrame([{"game_id": g, "team_id": t, "team_display_name": n}
                            for g in (1, 2) for t, n in ((2, BOS), (18, NYK))])
        t = SS.team_games(shots, box, spine).set_index(["game_id", "team"])
        assert np.isnan(t.loc[(1, BOS), "xefg"])                 # no earlier shots to learn from
        assert t.loc[(1, BOS), "layup_rate"] == 1.0 and t.loc[(1, BOS), "rim_pct"] == pytest.approx(0.6)
        assert t.loc[(1, NYK), "dunk_rate"] == pytest.approx(0.5)
        # Going into game 2 the league rim rate is 11 of 20.
        assert t.loc[(2, BOS), "xefg"] == pytest.approx(0.55)
        assert t.loc[(2, BOS), "sq_gap"] == pytest.approx(0.45)   # made everything
        assert t.loc[(2, NYK), "sq_gap"] == pytest.approx(-0.55)  # made nothing, same shots
        assert t.loc[(2, NYK), "opp_xefg"] == pytest.approx(0.55)
        assert t.loc[(2, BOS), "opp_rim_pct"] == 0.0


# --------------------------------------------------------------------------
# player value
# --------------------------------------------------------------------------
class TestPlayerValue:
    def test_as_of_first_of_month_never_later(self):
        ratings = pd.DataFrame({
            "athlete_id": [1, 1, 1, 2],
            "date": pd.to_datetime(["2025-10-15", "2025-11-01", "2025-11-20", "2025-11-02"]),
            "value": [1.0, 2.0, 9.0, 5.0]})
        games = pd.Series(pd.to_datetime(["2025-11-25", "2025-12-03", "2025-10-28"]))
        d = PV.as_of(ratings, games).set_index(["athlete_id", "month"])["value"]
        nov, dec, octo = pd.Timestamp("2025-11-01"), pd.Timestamp("2025-12-01"), pd.Timestamp("2025-10-01")
        assert d.loc[(1, nov)] == 2.0          # the 20 Nov rating is later than 1 Nov: not used
        assert d.loc[(1, dec)] == 9.0
        assert (2, nov) not in d.index         # his first rating is dated 2 Nov
        assert d.loc[(2, dec)] == 5.0
        assert (1, octo) not in d.index        # nothing on or before 1 Oct

    def test_team_versions(self):
        cand = pd.DataFrame({
            "game_id": 1, "side": ["home"] * 6 + ["away"],
            "athlete_id": [1, 2, 3, 4, 5, 6, 7], "mpg": [30.0] * 7})
        p = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.1, 0.9])          # player 6 is out
        month = pd.Timestamp("2025-11-01")
        dated = pd.DataFrame({"athlete_id": [1, 2, 3, 4, 5, 6], "month": month,
                              "value": [8.0, 4.0, 2.0, 1.0, 0.0, 10.0]})
        dates = pd.DataFrame({"game_id": [1], "date": [pd.Timestamp("2025-11-10")]})
        t = PV.team_values(cand, p, dated, dates, "x").iloc[0]
        assert t["home_x_single"] == 8.0          # the 10.0 player is not expected to play
        assert t["home_x_top3"] == 14.0 and t["home_x_top5"] == 15.0
        assert t["home_x_star_gap"] == 4.0
        assert t["home_x_top3_gap"] == pytest.approx(14 / 3 - 0.5)
        share = np.array([27, 27, 27, 27, 27, 3]) / 138
        assert t["home_x_total"] == pytest.approx(5 * (np.array([8, 4, 2, 1, 0, 10]) * share).sum())
        assert t["away_x_single"] == PV.REPLACEMENT   # no rating on file

    def test_prior_season_rating_is_dated_at_the_next_season_start(self):
        impact = {2025: pd.DataFrame({"player_id": [100, 200], "min": [2000.0, 500.0],
                                      "bpm": [6.0, 6.0], "season_type": "Regular Season"})}
        start = {2026: pd.Timestamp("2025-10-21")}
        r = PV.prior_season_bpm(impact, {(2026, 100): 1, (2025, 200): 2}, start).set_index("athlete_id")
        assert (r["date"] == start[2026]).all()
        assert r.loc[1, "value"] == pytest.approx(0.8 * 6 + 0.2 * PV.REPLACEMENT)
        assert r.loc[2, "value"] == pytest.approx(0.5 * 6 + 0.5 * PV.REPLACEMENT)   # shrunk harder

    def test_columns(self):
        assert PV.columns("darko", ("top3",)) == ["home_darko_top3", "away_darko_top3"]
        assert len(FR.PV_F) == 12 and all("_bpm_" in c for c in FR.PV_F)


# --------------------------------------------------------------------------
# closing line
# --------------------------------------------------------------------------
class TestOdds:
    def test_no_vig(self):
        assert odds.no_vig_home([-110], [-110])[0] == pytest.approx(0.5)
        h = odds.no_vig_home([-300], [250])[0]
        assert h == pytest.approx(0.75 / (0.75 + 100 / 350))

    def test_close_is_the_last_snapshot_before_tip(self):
        tip = pd.Timestamp("2025-11-01 19:00")
        snaps = pd.DataFrame({
            "pulled": pd.to_datetime(["2025-11-01 10:00", "2025-11-01 17:00", "2025-11-01 20:00"]),
            "tip": tip, "home": BOS, "away": NYK,
            "Avg Home H2H Odds": [-150.0, -200.0, -900.0], "Avg Away H2H Odds": [130.0, 170.0, 600.0]})
        spine = pd.DataFrame([{"game_id": 7, "date": tip.normalize(), "home": BOS, "away": NYK, "tip": tip}])
        c = odds.closing(snaps, spine).iloc[0]
        assert c["close_prob"] == pytest.approx(odds.no_vig_home([-200], [170])[0])
        assert c["hours_before_tip"] == pytest.approx(2.0)


# --------------------------------------------------------------------------
# model and elimination
# --------------------------------------------------------------------------
def toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    margin = 8 * x + rng.normal(scale=10, size=n)
    return pd.DataFrame({"x": x, "noise": rng.normal(size=n), "margin": margin,
                         "home_win": (margin > 0).astype(float),
                         "season": np.repeat([2023, 2024, 2025, 2026], n // 4)})


class TestModel:
    def test_margin_to_calibrated_probability(self):
        df = toy()
        train, test = df[df.season < 2026], df[df.season == 2026]
        m = FR.MarginModel(["x", "noise"], trees=60).fit(train)
        p = m.predict_proba(test)
        assert ((p > 0) & (p < 1)).all() and m.sd > 5
        # Bigger predicted margin, bigger probability.
        order = np.argsort(m.predict_margin(test))
        assert (np.diff(p[order]) >= -1e-9).all()
        s = FR.metrics(test["home_win"].to_numpy(), p, test["margin"].to_numpy(), m.predict_margin(test))
        assert s["log_loss"] < 0.66 and s["accuracy"] > 0.6 and s["margin_mae"] < 12

    def test_folds_are_forward_in_time(self):
        df = toy()
        train = df[df.season < 2026].reset_index(drop=True)
        f = FR.folds(train)
        assert len(f) == 2
        for tr, va in f:
            assert train.loc[tr, "season"].max() < train.loc[va, "season"].min()

    def test_matchup_columns(self):
        frame = pd.DataFrame({f"{side}_{s}_{tag}": [v] for tag in FR.TAGS for side, v in
                              (("home", 0.4), ("away", 0.3)) for s in FR.TEAM_STATS})
        out = FR.add_matchups(frame)
        assert out["m_3pa_home_season"].iloc[0] == pytest.approx(0.4 * 0.3)
        assert out["m_rim_away_g10"].iloc[0] == pytest.approx((0.3 + 0.3) * (0.4 + 0.4))
        assert out["m_rtg_home_season"].iloc[0] == pytest.approx(0.35)
        assert set(FR.MATCH_F) <= set(out.columns)


class TestElimination:
    def test_step_size_and_floor(self):
        assert FR.step_size(157) == 3 and FR.step_size(32) == 2 and FR.step_size(31) == 1
        assert FR.step_size(30) == 1 and FR.step_size(11) == 1
        assert FR.step_size(10) == 0 and FR.step_size(4) == 0

    def test_never_goes_below_ten_and_drops_the_least_useful_first(self):
        cols = [f"f{i:02d}" for i in range(36)]

        def score(_train, current):
            # Lower-numbered features are worth more; losing one costs its weight.
            lost = sum(1.0 / (1 + int(c[1:])) for c in cols if c not in current)
            return {"log_loss": 0.5 + lost, "accuracy": 0.6, "margin_mae": 10.0, "n": 1}

        curve = FR.eliminate(None, cols, score=score, jobs=1, log=lambda *_: None)
        sizes = [c["n"] for c in curve]
        assert sizes[0] == 36 and sizes[-1] == FR.FLOOR == 10 and min(sizes) == 10
        assert sizes[:4] == [36, 33, 30, 29]                      # three at a time above 30
        assert curve[0]["dropped"] == ["f35", "f34", "f33"]
        assert curve[-1]["features"] == cols[:10] and curve[-1]["dropped"] == []
        dropped = [d for c in curve for d in c["dropped"]]
        assert len(dropped) == len(set(dropped)) == 26

    def test_choose_smallest_within_noise(self):
        curve = [{"n": 40, "log_loss": 0.600}, {"n": 20, "log_loss": 0.598},
                 {"n": 12, "log_loss": 0.5995}, {"n": 10, "log_loss": 0.610}]
        assert FR.choose(curve, noise=0.002)["n"] == 12
        assert FR.choose(curve, noise=0.0)["n"] == 20
        assert FR.choose(curve, noise=0.05)["n"] == 10

    def test_closing_line_is_not_a_feature(self):
        assert not any("close" in c or "odds" in c or "spread" in c for c in FR.ALL_F)
        assert len(FR.ALL_F) == len(set(FR.ALL_F))

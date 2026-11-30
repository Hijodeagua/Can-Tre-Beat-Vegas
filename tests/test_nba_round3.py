"""Round 3 of the NBA model: long history and the report-free play model."""

import numpy as np
import pandas as pd

from nba.model import data
from nba.model import forest as FO
from nba.model import history as H
from nba.model import playmodel as PM
from nba.model import round3_models as M

A, B, C = "Boston Celtics", "Chicago Bulls", "Denver Nuggets"


def _spine(n=30, season=2020):
    """A and B play each other every other day; C never plays them."""
    rows = []
    for i in range(n):
        tip = pd.Timestamp("2019-11-01 19:00") + pd.Timedelta(days=2 * i)
        rows.append({"game_id": 100 + i, "season": season, "date": tip.normalize(), "tip": tip,
                     "home": A if i % 2 == 0 else B, "away": B if i % 2 == 0 else A,
                     "home_score": 100.0 + i % 3, "away_score": 99.0, "neutral": False,
                     "city": "x", "played": True, "home_win": 1.0})
    return pd.DataFrame(rows)


def _box(spine, lines):
    """lines: {(game index, team): {athlete: minutes}}"""
    rows = []
    for (i, team), players in lines.items():
        for a, m in players.items():
            rows.append({"game_id": int(spine["game_id"].iloc[i]), "athlete_id": a,
                         "team_display_name": team, "minutes": m})
    return pd.DataFrame(rows)


def _everyone(spine, skip=None):
    lines = {}
    for i in range(len(spine)):
        lines[(i, A)] = {1: 30.0, 2: 20.0}
        lines[(i, B)] = {11: 30.0, 12: 20.0}
    for key, athlete in (skip or []):
        lines[key].pop(athlete)
    return lines


# ---- walk-forward ----------------------------------------------------------
class _Spy:
    seen = []

    def fit(self, x, y):
        _Spy.seen.append(set(x[:, 0].tolist()))
        self.rate = float(y.mean())
        return self

    def predict_proba(self, x):
        return np.column_stack([np.full(len(x), 1 - self.rate), np.full(len(x), self.rate)])


def test_walk_forward_never_trains_on_its_own_week_or_later():
    week = np.repeat(np.arange(6), 5).astype(float)
    x = week.reshape(-1, 1).copy()                 # the only input is the row's week
    y = np.tile([1.0, 0.0, 1.0, 1.0, 0.0], 6)
    y[week == 5] = 1.0                             # a later week with a different answer
    _Spy.seen = []
    fits = []
    p = PM.walk_forward(x, y, week, [2, 3, 4], _Spy, on_fit=lambda w, last: fits.append((w, last)))
    assert all(last < w for w, last in fits) and [w for w, _ in fits] == [2, 3, 4]
    for target, trained in zip([2, 3, 4], _Spy.seen):
        assert max(trained) < target and trained == set(range(target))
    assert np.isnan(p[week < 2]).all() and np.isnan(p[week == 5]).all()
    assert np.allclose(p[(week >= 2) & (week <= 4)], 0.6)      # week 5's labels never leak back


def test_walk_forward_ignores_unlabelled_rows_and_baselines_look_back_only():
    week = np.repeat(np.arange(4), 4).astype(float)
    y = np.array([1, 1, 0, 0, np.nan, np.nan, np.nan, np.nan, 1, 1, 1, 1, 0, 0, 0, 0], float)
    p = PM.walk_forward(week.reshape(-1, 1), y, week, [2, 3], _Spy)
    assert np.allclose(p[week == 2], 0.5) and np.allclose(p[week == 3], 0.75)
    c = pd.DataFrame({"played": y, "played_last": [1, 0] * 8})
    b = PM.baselines(c, week, [2, 3])
    assert np.allclose(b.loc[week == 2, "p_base"], 0.5) and np.allclose(b.loc[week == 3, "p_base"], 0.75)
    assert b.loc[week < 2].isna().all().all()


def test_week_of_is_the_monday():
    d = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-07", "2024-01-08"]))
    assert list(PM.week_of(d)) == list(pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-08"]))


# ---- durability ------------------------------------------------------------
def test_durability_moves_up_when_he_plays_and_down_when_he_sits():
    a = np.array([7, 7, 7, 7])
    r = PM.durability(a, np.array([1.0, 0.0, 0.0, 1.0]), np.zeros(4), k=0.2, b2b_mult=2.0, start=0.8)
    assert r[0] == 0.8                                   # the rating before his first game
    assert np.isclose(r[1], 0.8 + 0.2 * (1 - 0.8))       # up after playing
    assert r[2] < r[1] and r[3] < r[2]                   # down after each game he sat


def test_durability_moves_more_on_a_back_to_back_and_skips_blank_labels():
    a = np.array([7, 7])
    plain = PM.durability(a, np.array([0.0, 1.0]), np.array([0, 0]), 0.1, 2.0, 0.8)
    b2b = PM.durability(a, np.array([0.0, 1.0]), np.array([1, 0]), 0.1, 2.0, 0.8)
    assert np.isclose(0.8 - plain[1], 0.08) and np.isclose(0.8 - b2b[1], 0.16)
    blank = PM.durability(a, np.array([np.nan, 1.0]), np.array([1, 0]), 0.1, 2.0, 0.8)
    assert blank[1] == 0.8
    two = PM.durability(np.array([1, 2, 1]), np.array([0.0, 0.0, 1.0]), np.zeros(3), 0.5, 1.0, 0.8)
    assert two[1] == 0.8 and np.isclose(two[2], 0.4)     # players do not share a rating


def test_durability_never_sees_the_game_it_rates():
    a, b = np.array([7, 7, 7]), np.zeros(3)
    one = PM.durability(a, np.array([1.0, 1.0, 1.0]), b, 0.3, 1.0)
    other = PM.durability(a, np.array([1.0, 1.0, 0.0]), b, 0.3, 1.0)
    assert np.array_equal(one, other)


# ---- candidates and inputs -------------------------------------------------
def test_candidates_follow_the_last_twenty_games_rule():
    spine = _spine(30)
    lines = _everyone(spine)
    for i in range(5, 30):                               # player 2 stops after game 5
        lines[(i, A)].pop(2)
    lines[(12, A)][3] = 15.0                              # player 3 debuts in game 13
    c = PM.candidates(spine, _box(spine, lines))
    two = c[c["athlete_id"] == 2].sort_values("tidx")
    assert list(two["tidx"]) == list(range(1, 25))        # games 2..5 played, then 20 more as a candidate
    assert list(two["played"]) == [1.0] * 4 + [0.0] * 20
    assert list(two["missed"])[:6] == [0, 0, 0, 0, 0, 1]
    three = c[c["athlete_id"] == 3]
    assert three["tidx"].min() == 13                      # not a candidate for his own debut
    assert (three["played"] == 0.0).all() and len(three) == 17
    assert set(c[c["team"] == A]["athlete_id"]) == {1, 2, 3}


def test_a_player_who_moved_is_only_his_new_teams_candidate():
    spine = _spine(20)
    lines = _everyone(spine)
    for i in range(6, 20):                                # player 2 joins B from game 7
        lines[(i, A)].pop(2)
        lines[(i, B)][2] = 20.0
    c = PM.candidates(spine, _box(spine, lines))
    two = c[c["athlete_id"] == 2]
    assert set(two[two["tidx"] <= 5]["team"]) == {A}
    assert set(two[two["tidx"] >= 7]["team"]) == {B}      # dropped by A once he has played for B
    assert set(two[two["tidx"] == 6]["team"]) == {A}      # A still lists him for the game he first misses


def test_inputs_come_from_before_the_game_and_exclude_the_label():
    spine = _spine(30)
    box = _box(spine, _everyone(spine))
    sched = pd.DataFrame({"game_id": spine["game_id"], **{f"{s}_{k}": 1 for s in ("home", "away")
                                                           for k in ("rest", "b2b", "miles", "games_6d")}})
    elo = pd.DataFrame({"game_id": spine["game_id"], "home_elo": 1500.0, "away_elo": 1480.0})
    bios = pd.DataFrame({"athlete_id": [1], "birth": [pd.Timestamp("1990-11-01")], "rookie_season": [2012.0]})
    ratings = pd.DataFrame({"athlete_id": [1], "date": [pd.Timestamp("2019-10-01")], "value": [4.0]})

    def build(b):
        c = PM.add_inputs(PM.candidates(spine, b), b, spine, sched, elo, bios, ratings)
        return c[c["game_id"] == 120].set_index(["team", "athlete_id"]).sort_index()

    full = build(box)
    hidden = build(box[box["game_id"] != 120])            # that game's box score removed
    inputs = [f for f in PM.PLAY_F if f != "durability"]
    assert full.index.equals(hidden.index)
    assert np.allclose(full[inputs].to_numpy(float), hidden[inputs].to_numpy(float), equal_nan=True)
    assert hidden["played"].isna().all() and full["played"].notna().all()
    one = full.loc[(A, 1)]
    assert np.isclose(one["age"], 29.11, atol=0.02) and one["exp"] == 8 and one["value"] == 4.0
    assert one["played_last"] == 1 and one["min_7d"] == 90.0 and one["share_season"] == 1.0
    assert not any(bad in f for f in PM.PLAY_F for bad in PM.FORBIDDEN)
    assert "played" not in PM.PLAY_F


# ---- team rollup -----------------------------------------------------------
def test_expected_top_matches_the_certain_cases():
    v = np.array([5.0, 3.0, 1.0, -1.0])
    assert np.isclose(PM.expected_top(v, np.ones(4), 3, -2.0), 9.0)
    assert np.isclose(PM.expected_top(v, np.zeros(4), 3, -2.0), -6.0)
    assert np.isclose(PM.expected_top(v, np.array([0.5, 1, 1, 1]), 1, -2.0), 4.0)
    assert np.isclose(PM.expected_top(v[:2], np.ones(2), 3, -2.0), 6.0)       # a short roster is padded


def test_team_rollup_columns():
    c = pd.DataFrame({"game_id": [1] * 4, "side": ["home", "home", "away", "away"],
                      "value": [5.0, 1.0, 2.0, np.nan], "mpg10": [36.0, 12.0, 30.0, 18.0]})
    out = PM.team_rollup(c, np.array([1.0, 0.5, 1.0, 1.0]), np.array([1.0, 0, 0, 0])).iloc[0]
    assert list(PM.team_rollup(c, np.ones(4), np.zeros(4)).columns) == ["game_id"] + PM.AVL_F
    assert out["home_avl_stars"] == 1.0 and np.isclose(out["home_avl_minutes"], 42 / 48)
    assert np.isclose(out["home_avl_best"], 5.0) and np.isclose(out["away_avl_best"], 2.0)


# ---- era-relative stats ----------------------------------------------------
def test_league_average_uses_earlier_dates_of_the_same_season_only():
    tips = pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-02", "2020-01-03", "2020-01-03"])
    tg = pd.DataFrame({"tip": tips, "season": 2020, "off_rtg": [100.0, 110.0, 120.0, 130.0, 500.0, 500.0]})
    H_MIN, H.MIN_LEAGUE_GAMES = H.MIN_LEAGUE_GAMES, 2
    try:
        lg = H.league_average(tg, stats=["off_rtg"]).set_index("date")["off_rtg"]
    finally:
        H.MIN_LEAGUE_GAMES = H_MIN
    assert np.isnan(lg["2020-01-01"]) and lg["2020-01-02"] == 105.0 and lg["2020-01-03"] == 115.0


def test_era_relative_subtracts_the_league_average_and_swaps_columns():
    frame = pd.DataFrame({"season": [2020], "date": [pd.Timestamp("2020-01-02")]})
    for tag in H.TAGS:
        for side in ("home", "away"):
            for s in H.TEAM_STATS:
                frame[f"{side}_{s}_{tag}"] = 110.0 if s == "off_rtg" else 1.0
    league = pd.DataFrame({"season": [2020], "date": [pd.Timestamp("2020-01-02")],
                           **{s: [105.0 if s == "off_rtg" else 0.5] for s in H.TEAM_STATS}})
    out = H.add_era_relative(frame, league).iloc[0]
    assert out["home_off_rtg_season_rel"] == 5.0 and out["away_pace_g10_rel"] == 0.5
    assert np.isclose(out["m_rtg_home_season_rel"], (5.0 + 0.5) / 2)
    cols = H.era_relative(["home_elo", "home_off_rtg_season", "m_rtg_home_g10", "m_3pa_home_season"])
    assert cols == ["home_elo", "home_off_rtg_season_rel", "m_rtg_home_g10_rel", "m_3pa_home_season", "season"]
    assert H.era_relative(["home_elo", "away_elo"]) == ["home_elo", "away_elo"]


# ---- game models -----------------------------------------------------------
def test_round3_families_drop_the_injury_report_columns():
    fam = M.families()
    assert fam["availability"] == PM.AVL_F and len(M.ALL3) == 165 == len(set(M.ALL3))
    assert not set(FO.AVAIL_F) & set(M.ALL3)
    assert not any("close" in c or "status" in c for c in M.ALL3 + PM.PLAY_F)


def test_windows_and_decay():
    assert M.window_seasons(2025, 3) == [2023, 2024, 2025]
    assert M.window_seasons(2025, "all")[0] == 1999 and len(M.window_seasons(2025, "all")) == 27
    assert M.window_seasons(2001, 8) == [1999, 2000, 2001]
    w = M.decay_weights(np.array([2025, 2023, 2021]), 2)
    assert np.allclose(w, [1.0, 0.5, 0.25]) and M.decay_weights(np.array([2025]), None) is None
    folds = M.cv_folds(M.window_seasons(2025, 8), 8)
    assert [v for _, v in folds] == [[2021], [2022], [2023], [2024], [2025]]
    assert all(max(fit) < v[0] and len(fit) == 8 for fit, v in folds)


def test_weighted_forest_matches_the_plain_one_without_weights():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 2))
    frame = pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "margin": 8 * x[:, 0] + rng.normal(scale=6, size=300)})
    plain = FO.MarginModel(["a", "b"], 40).fit(frame)
    weighted = M.WeightedMargin(["a", "b"], 40).fit(frame)
    assert np.allclose(plain.predict_proba(frame), weighted.predict_proba(frame))
    flat = M.WeightedMargin(["a", "b"], 40).fit(frame, np.ones(300))       # the hand-built forest
    assert np.corrcoef(plain.predict_margin(frame), flat.predict_margin(frame))[0, 1] > 0.97
    assert abs(flat.sd - plain.sd) < 1.0
    # decay must change the fit: old rows carry a different relationship
    frame.loc[:149, "margin"] = -8 * frame.loc[:149, "a"]
    even = M.WeightedMargin(["a", "b"], 40).fit(frame, np.ones(300))
    recent = M.WeightedMargin(["a", "b"], 40).fit(frame, np.r_[np.full(150, 0.01), np.ones(150)])
    probe = pd.DataFrame({"a": [2.0], "b": [0.0]})
    assert recent.predict_margin(probe)[0] > even.predict_margin(probe)[0] + 3


def test_historic_arenas_and_name_matching():
    assert data.arena("Oklahoma City Thunder", 2005) != data.ARENAS["Oklahoma City Thunder"]
    assert data.arena("Oklahoma City Thunder", 2012) == data.ARENAS["Oklahoma City Thunder"]
    assert data.arena("Boston Celtics", 1997) == data.arena("Boston Celtics") == data.ARENAS["Boston Celtics"]
    assert H.norm_name("Nikola Jokić") == "nikola jokic" and H.norm_name("Tim Hardaway Jr.") == "tim hardaway"

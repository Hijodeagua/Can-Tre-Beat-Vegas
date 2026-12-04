"""Round 5 of the NBA model: the star absence sub-model."""

import numpy as np
import pandas as pd

from nba.model import player_value as PV
from nba.model import star_data as SD
from nba.model import star_inputs as SI

A, B = "Boston Celtics", "Chicago Bulls"


def _tg(n=12, start="2025-01-28 19:00", season=2025, step=2):
    """A hosts B every `step` days: one row per team per game, as ``star_data.team_games`` lays them out."""
    rows = []
    for i in range(n):
        tip = pd.Timestamp(start) + pd.Timedelta(days=step * i)
        for team, opp, side in ((A, B, "home"), (B, A, "away")):
            rows.append({"game_id": 100 + i, "season": season, "tip": tip, "date": tip.normalize(), "team": team,
                         "opp": opp, "side": side, "played": True, "gno": i, "sgno": i, "sched_no": i,
                         "neutral": False})
    return pd.DataFrame(rows)


def _roster(tg, players):
    """Every listed player on team A's roster for every game."""
    a = tg[tg["team"] == A]
    return pd.DataFrame([{"game_id": g, "team": A, "athlete_id": p, "seen": pd.Timestamp("2025-01-01")}
                         for g in a["game_id"] for p in players])


# ---- the star selection rule ------------------------------------------------
def test_stars_are_the_top_three_by_rating_with_rank_recorded():
    tg = _tg(4)
    ratings = pd.DataFrame({"athlete_id": [1, 2, 3, 4, 5], "date": pd.Timestamp("2024-10-01"),
                            "value": [6.0, 1.0, 4.0, -1.0, 2.5]})
    r = SD.rank_stars(_roster(tg, [1, 2, 3, 4, 5]), tg, ratings)
    first = r[r["game_id"] == 100].set_index("athlete_id")["rank"].to_dict()
    assert first == {1: 1, 3: 2, 5: 3, 2: 4, 4: 5}
    stars = r[r["rank"] <= SD.STARS]
    assert stars.groupby("game_id").size().eq(3).all()
    assert set(stars["athlete_id"]) == {1, 3, 5}


def test_star_ranks_only_change_at_the_first_of_a_month():
    tg = _tg(8)                                    # 28 Jan to 11 Feb
    ratings = pd.DataFrame({"athlete_id": [1, 2, 2, 1], "value": [5.0, 3.0, 9.0, 0.0],
                            "date": pd.to_datetime(["2024-10-01", "2024-10-01", "2025-01-15", "2025-02-05"])})
    r = SD.rank_stars(_roster(tg, [1, 2]), tg, ratings)
    top = r[r["rank"] == 1].set_index("game_id")["athlete_id"]
    january = tg.loc[(tg["team"] == A) & (tg["date"] < "2025-02-01"), "game_id"]
    february = tg.loc[(tg["team"] == A) & (tg["date"] >= "2025-02-01"), "game_id"]
    # The rating dated 15 January is not seen until 1 February; the one dated 5 February not at all.
    assert (top[january] == 1).all()
    assert (top[february] == 2).all()
    assert (r.loc[r["athlete_id"] == 1, "value"] == 5.0).all()


def test_unrated_players_rank_as_replacement_and_ties_go_to_the_lower_id():
    tg = _tg(2)
    ratings = pd.DataFrame({"athlete_id": [1, 2, 3], "date": pd.Timestamp("2024-10-01"),
                            "value": [PV.REPLACEMENT - 1.0, 0.0, 0.0]})
    r = SD.rank_stars(_roster(tg, [1, 2, 3, 9]), tg, ratings)
    g = r[r["game_id"] == 100].set_index("athlete_id")
    assert g.loc[2, "rank"] == 1 and g.loc[3, "rank"] == 2          # tie: lower id first
    assert g.loc[9, "rank"] == 3 and g.loc[9, "rated"] == 0          # no rating = replacement level
    assert g.loc[9, "value"] == PV.REPLACEMENT and g.loc[1, "rank"] == 4


def test_impact_rule_weighs_the_rating_by_minutes():
    tg = _tg(2)
    ratings = pd.DataFrame({"athlete_id": [1, 2], "date": pd.Timestamp("2024-10-01"), "value": [6.0, 4.0]})
    minutes = pd.DataFrame({"athlete_id": [1, 2], "season": 2025, "mpg_prev": [10.0, 36.0]})
    by_rating = SD.rank_stars(_roster(tg, [1, 2]), tg, ratings, "rating", minutes)
    by_impact = SD.rank_stars(_roster(tg, [1, 2]), tg, ratings, "impact", minutes)
    assert by_rating[by_rating["rank"] == 1]["athlete_id"].eq(1).all()
    assert by_impact[by_impact["rank"] == 1]["athlete_id"].eq(2).all()


# ---- rosters from dated evidence -----------------------------------------------
def test_roster_follows_the_newest_evidence_and_forgets_the_silent():
    tg = _tg(16, step=1)
    tip = tg.drop_duplicates("game_id").set_index("game_id")["tip"]
    ev = pd.DataFrame([
        {"athlete_id": 1, "team": A, "time": tip[100] - pd.Timedelta(days=3)},      # seen once, then silent
        {"athlete_id": 2, "team": A, "time": tip[100] - pd.Timedelta(days=3)},      # moves to B before game 3
        {"athlete_id": 2, "team": B, "time": tip[103] - pd.Timedelta(hours=5)},
        {"athlete_id": 3, "team": A, "time": tip[105] - pd.Timedelta(minutes=30)},  # after game 5's cut-off
    ]).sort_values("time")
    m = SD.members(tg, ev, first_season=2025, window=10)
    on = lambda a, team: set(m[(m["athlete_id"] == a) & (m["team"] == team)]["game_id"])   # noqa: E731
    assert on(2, A) == {100, 101, 102} and min(on(2, B)) == 103
    assert 105 not in on(3, A) and 106 in on(3, A)
    # Player 1's only evidence predates game 0: he stays for ten games, then is forgotten.
    assert on(1, A) == set(range(100, 110))


# ---- the injury report --------------------------------------------------------
def _reports(tg):
    tip = tg.drop_duplicates("game_id").set_index("game_id")["tip"]
    day = tip[101].normalize()
    rows = [
        # (published, player, status)
        (tip[101] - pd.Timedelta(days=1, hours=2), 1, "Questionable"),      # the day before
        (tip[101] - pd.Timedelta(hours=6), 1, "Probable"),                  # game day, in time
        (tip[101] - pd.Timedelta(hours=6), 2, "Out"),
        (tip[101] - pd.Timedelta(minutes=30), 1, "Out"),                    # too late: inside the hour
        (tip[101] - pd.Timedelta(minutes=30), 2, "Out"),
    ]
    return pd.DataFrame([{"team": A, "date": day, "report_datetime": t, "athlete_id": float(a), "status": s,
                          "reason": "Injury/Illness - Left Knee; Soreness", "has_person": True, "submitted": True}
                         for t, a, s in rows])


def test_final_report_is_the_last_one_an_hour_before_tip():
    tg = _tg(4)
    lines, teams = SD.game_reports(_reports(tg), tg)
    one = lines[(lines["game_id"] == 101) & (lines["athlete_id"] == 1)].iloc[0]
    assert one["status"] == "Probable"            # not the late "Out"
    assert one["pd_status"] == "Questionable"
    two = lines[(lines["game_id"] == 101) & (lines["athlete_id"] == 2)].iloc[0]
    assert two["status"] == "Out" and pd.isna(two["pd_status"])
    t = teams[(teams["game_id"] == 101) & (teams["team"] == A)].iloc[0]
    tip = tg.loc[tg["game_id"] == 101, "tip"].iloc[0]
    assert t["final_time"] <= tip - SD.CUTOFF and t["pd_time"] < tip.normalize()


def test_reason_text_is_sorted_into_category_and_body_part():
    assert SD.parse_reason("Injury/Illness - Left Knee; Soreness") == ("injury", "knee", 0, 1)
    assert SD.parse_reason("Injury/Illness - Right Achilles Tendon; Surgery")[:3] == ("injury", "foot", 1)
    assert SD.parse_reason("Injury/Illness - N/A; Illness")[:2] == ("illness", "illness")
    assert SD.parse_reason("Rest")[0] == "rest"
    assert SD.parse_reason("Injury/Illness - Left Knee; Injury Management")[:2] == ("rest", "knee")
    assert SD.parse_reason("Personal Reasons")[0] == "other"
    assert SD.parse_reason("G League - Two-Way")[0] == "other"
    assert SD.parse_reason(None) == ("none", "none", 0, 0)


# ---- injury-report counts ------------------------------------------------------
def _listed(tg, picks):
    """picks: {game index: status} for player 1 on team A, in the final report."""
    a = tg[tg["team"] == A].reset_index(drop=True)
    return pd.DataFrame([{"game_id": int(a["game_id"].iloc[i]), "team": A, "athlete_id": 1, "status": s,
                          "reason": "Injury/Illness - Left Ankle; Sprain", "pd_status": None, "pd_reason": None}
                         for i, s in picks.items()])


def test_report_counts_use_only_earlier_days_and_the_right_window():
    tg = _tg(12)                                   # every 2 days from 28 Jan
    box = pd.DataFrame([{"game_id": 100 + i, "athlete_id": 1, "season_type": 2,
                         "minutes": 0.0 if i in (0, 1, 5) else 30.0} for i in range(12)])
    lst = SI.listings(_listed(tg, {0: "Out", 1: "Out", 2: "Questionable", 5: "Questionable", 6: "Probable"}), tg, box)
    assert lst["stint_start"].tolist() == [1, 0, 0, 1, 0]            # games 0-2 are one stint, 5-6 another
    assert lst["did_play"].tolist() == [0.0, 0.0, 1.0, 0.0, 1.0]

    a = tg[tg["team"] == A].reset_index(drop=True)
    s = a.assign(athlete_id=1, prev_game=a["game_id"].shift(1))
    h = SI.report_history(s, lst, {2025: pd.Timestamp("2024-10-22"), 2024: pd.Timestamp("2023-10-24"),
                                   2023: pd.Timestamp("2022-10-18"), 2022: pd.Timestamp("2021-10-19")})
    row = lambda i: h.iloc[i]                                        # noqa: E731
    assert row(0)["listed_30d"] == 0                                 # nothing before the first game
    assert row(2)["listed_30d"] == 2 and row(2)["out_30d"] == 2      # tonight's own listing is not counted
    assert row(7)["listed_30d"] == 5 and row(7)["quest_30d"] == 2 and row(7)["prob_30d"] == 1
    assert row(7)["stints_30d"] == 2                                 # five listed days, two separate stints
    # Game 7 is on 11 Feb. The 7 days before it (4 to 10 Feb) hold the listings of 7 and 9 Feb;
    # the 14 days before it reach back to 28 Jan and hold all five.
    assert row(7)["listed_7d"] == 2 and row(7)["listed_14d"] == 5
    assert row(9)["listed_7d"] == 1 and row(9)["listed_14d"] == 3      # 15 Feb: 9 Feb; then 1, 7, 9 Feb
    assert row(7)["listed_season"] == 5 and row(7)["listed_last_season"] == 0
    assert row(7)["listed_played_share"] == 2 / 5
    assert row(7)["quest_played_share"] == 1 / 2
    assert row(7)["listed_streak"] == 2 and row(8)["listed_streak"] == 0
    assert row(7)["last_status"] == SD.STATUS_ORDER["Probable"]
    assert row(11)["days_since_listed"] == 10.0


def test_counts_for_seasons_the_report_does_not_reach_are_blank():
    tg = _tg(3, start="2021-11-01 19:00", season=2022)
    a = tg[tg["team"] == A].reset_index(drop=True)
    s = a.assign(athlete_id=1, prev_game=a["game_id"].shift(1))
    lst = SI.listings(_listed(tg, {0: "Out"}), tg, pd.DataFrame(
        columns=["game_id", "athlete_id", "season_type", "minutes"]).astype({"minutes": float, "season_type": int}))
    h = SI.report_history(s, lst, {2022: pd.Timestamp("2021-10-19"), 2021: pd.Timestamp("2020-12-22")})
    assert h["listed_last_season"].isna().all() and h["listed_2_seasons"].isna().all()
    assert h["listed_season"].tolist() == [0.0, 1.0, 1.0]


def test_window_counter_matches_a_plain_loop():
    rng = np.random.default_rng(0)
    who, day = rng.integers(0, 5, 300), rng.integers(0, 200, 300)
    c = SI.Counter(who, day)
    q_who, q_day = rng.integers(0, 7, 50), rng.integers(0, 220, 50)
    got = c.between(q_who, q_day - 30, q_day, c.prefix(np.ones(300)))
    want = [((who == a) & (day >= d - 30) & (day < d)).sum() for a, d in zip(q_who, q_day)]
    assert got.tolist() == want


def test_tonight_group_is_everything_that_reads_tonights_report():
    assert not set(SI.HISTORY_INPUTS) & set(SI.GROUPS["tonight"])
    assert set(SI.STATUS_ONLY) <= set(SI.GROUPS["tonight"])
    assert set(SI.ALL_INPUTS) == set(SI.HISTORY_INPUTS) | set(SI.GROUPS["tonight"])
    assert SI.TEAM_LABEL not in SI.ALL_INPUTS                         # the raw team label is its own arm
    assert set(SI.ALL_INPUTS) <= set(SI.LABELS)


# ---- the weekly walk-forward loop ----------------------------------------------
from nba.model import star_play as SP        # noqa: E402
from nba.model import star_swing as SW       # noqa: E402


class _Mean:
    """A stand-in learner: predicts the play rate it was fitted on."""

    def fit(self, x, y):
        self.rate = float(np.mean(y))
        return self

    def predict_proba(self, x):
        return np.column_stack([np.full(len(x), 1 - self.rate), np.full(len(x), self.rate)])


def _weeks(n_weeks=8, per_week=40, seed=0):
    rng = np.random.default_rng(seed)
    week = np.repeat(np.arange(n_weeks), per_week)
    y = (rng.random(len(week)) < 0.3 + 0.05 * week).astype(float)
    return rng.normal(size=(len(week), 2)), y, week


def test_walk_forward_fits_on_earlier_weeks_only():
    x, y, week = _weeks()
    fits = []
    p = SP.walk_forward(x, y, week, range(8), _Mean, on_fit=lambda w, last, n: fits.append((w, last, n)))
    assert all(last < w for w, last, _ in fits)                       # nothing from the week itself or later
    assert [n for _, _, n in fits] == sorted(n for _, _, n in fits)   # the training set only grows
    assert np.isnan(p[week < 2]).all()                                # 40 rows behind week 1: too few to fit
    for w in range(2, 8):
        assert np.allclose(p[week == w], y[week < w].mean())


def test_walk_forward_ignores_the_labels_it_is_about_to_predict():
    x, y, week = _weeks()
    before = SP.walk_forward(x, y, week, range(8), _Mean)
    changed = y.copy()
    changed[week >= 5] = 1 - changed[week >= 5]
    after = SP.walk_forward(x, changed, week, range(8), _Mean)
    assert np.array_equal(before[week <= 5], after[week <= 5], equal_nan=True)
    assert not np.array_equal(before[week > 5], after[week > 5])


def test_walk_forward_predicts_unlabelled_rows_but_never_trains_on_them():
    x, y, week = _weeks()
    y[week == 7] = np.nan                                             # games not played yet
    y[(week == 3)] = np.nan
    p = SP.walk_forward(x, y, week, range(8), _Mean)
    assert not np.isnan(p[week == 7]).any()
    assert np.allclose(p[week == 5], np.nanmean(y[week < 5]))
    only = SP.walk_forward(x, y, week, range(8), _Mean, usable=(x[:, 0] > 0))
    keep = (week < 6) & (x[:, 0] > 0) & ~np.isnan(y)
    assert np.allclose(only[week == 6], y[keep].mean())


def test_boosting_tolerates_an_input_with_no_value_yet():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, 3))
    x[:, 1] = np.nan
    y = (x[:, 0] + rng.normal(scale=0.5, size=300) > 0).astype(float)
    model = SP.make_model("boosting").fit(x, y)
    p = model.predict_proba(x)[:, 1]
    assert p.shape == (300,) and SP.log_loss(y, p) < 0.5


def test_versions_use_the_right_inputs():
    assert SP.version_columns("report") == SI.STATUS_ONLY
    assert not set(SP.version_columns("history")) & set(SI.GROUPS["tonight"])
    assert set(SP.version_columns("day_before")) - set(SP.version_columns("history")) == set(SI.PREVIOUS_DAY)
    assert SP.version_columns("full") == SI.ALL_INPUTS
    ids = [s["id"] for s in SP.specs()]
    assert len(ids) == len(set(ids))
    x = pd.DataFrame({"a": [1.0, 2.0], SI.TEAM_LABEL: [0, 29]})
    assert SP.design(x, ["a"]).shape == (2, 1) and SP.design(x, ["a"], team=True).shape == (2, 31)


def test_clustered_bootstrap_is_zero_for_identical_models_and_signed():
    rng = np.random.default_rng(2)
    y = (rng.random(400) < 0.7).astype(float)
    good, bad = np.where(y == 1, 0.8, 0.3), np.full(400, 0.5)
    who = rng.integers(0, 20, 400)
    assert SP.clustered(y, good, good, who) == (0.0, 0.0)
    d, se = SP.clustered(y, good, bad, who)
    assert d < 0 and se > 0 and abs(d) > 3 * se


# ---- the swing and its shrinkage -------------------------------------------------
def _player_games(on, adj, season=None, team=None):
    n = len(on)
    return pd.DataFrame({"athlete_id": 7, "team": team if team is not None else A,
                         "season": season if season is not None else 2025,
                         "tip": pd.Timestamp("2024-11-01") + pd.to_timedelta(np.arange(n), unit="D"),
                         "on": np.asarray(on, float), "adj": np.asarray(adj, float), "valid": True})


def test_shrink_is_the_prior_without_games_and_the_raw_swing_without_a_prior():
    assert SW.shrink(np.nan, 0.0, 3.0, 40.0) == 3.0
    assert SW.shrink(8.0, 25.0, 3.0, 0.0) == 8.0
    assert np.isclose(SW.shrink(8.0, 40.0, 3.0, 40.0), 5.5)           # as many games as k: halfway
    more = [float(SW.shrink(8.0, n, 3.0, 40.0)) for n in (1, 10, 100, 1000)]
    assert more == sorted(more) and 3.0 < more[0] and more[-1] < 8.0   # more games, closer to the raw swing
    harder = [float(SW.shrink(8.0, 20.0, 3.0, k)) for k in (0, 10, 40, 160)]
    assert harder == sorted(harder, reverse=True)                      # a heavier prior pulls further


def test_raw_swing_is_on_minus_off_from_earlier_games_only():
    on = [1, 1, 0, 0, 1, 0, 1, 1]
    adj = [10, 12, 0, 2, 11, 1, 30, -30]
    r = SW.raw_swings(_player_games(on, adj), decays=(1.0,))
    assert np.isnan(r["raw_1.0"].iloc[:3]).all() and (r["n_1.0"].iloc[:3] == 0).all()   # no sit seen yet
    assert r["raw_1.0"].iloc[3] == 11.0 - 0.0                          # (10+12)/2 - 0
    assert r["raw_1.0"].iloc[6] == 11.0 - 1.0                          # (10+12+11)/3 - (0+2+1)/3
    assert np.isclose(r["n_1.0"].iloc[6], 3 * 3 / 6)
    assert r["sat_before"].tolist() == [0, 0, 0, 1, 2, 2, 3, 3]
    later = SW.raw_swings(_player_games(on, adj[:6] + [-99, 99]), decays=(1.0,))
    assert np.array_equal(r["raw_1.0"].iloc[:7], later["raw_1.0"].iloc[:7], equal_nan=True)


def test_swing_is_taken_inside_each_team_season_and_older_seasons_fade():
    on = [1, 0, 1, 0] + [1, 0, 1, 0] + [1]
    adj = [20, 10, 20, 10] + [4, 0, 4, 0] + [0]       # +10 two seasons ago on a strong team, +4 last season
    season = [2023] * 4 + [2024] * 4 + [2025]
    r = SW.raw_swings(_player_games(on, adj, season), decays=(1.0, 0.5))
    last = r.iloc[-1]
    assert np.isclose(last["raw_1.0"], 7.0)                            # equal weight: (10 + 4) / 2
    assert np.isclose(last["raw_0.5"], (0.25 * 10 + 0.5 * 4) / 0.75)   # two seasons ago counts a quarter
    assert np.isclose(last["n_0.5"], 0.25 * 1 + 0.5 * 1)
    # The same games as ONE team-season would mix the two teams' levels into the difference.
    mixed = SW.raw_swings(_player_games(on, adj), decays=(1.0,)).iloc[-1]
    assert np.isclose(mixed["raw_1.0"], 12.0 - 5.0) and np.isclose(mixed["n_1.0"], 2.0)


def test_rating_swing_is_rating_above_replacement_times_share_of_the_game():
    assert np.isclose(SW.rating_swing(6.0, 36.0), (6.0 - PV.REPLACEMENT) * 0.75)
    assert SW.rating_swing(PV.REPLACEMENT - 1.0, 30.0) == 0.0          # never a negative cost
    assert SW.rating_swing(6.0, 0.0) == 0.0


def test_team_features_add_up_chance_of_sitting_times_swing():
    table = pd.DataFrame({"game_id": 1, "team": [A, A, A, B, B, B], "side": ["home"] * 3 + ["away"] * 3,
                          "athlete_id": [1, 2, 3, 4, 5, 6], "rank": [1, 2, 3, 1, 2, 3],
                          "share_recent": [1.0, 1.0, 0.0, 1.0, 1.0, 1.0]})
    p = {"full": np.array([0.0, 0.5, 1.0, 1.0, 1.0, 1.0]), "history": np.full(6, 0.9), "report": np.full(6, 1.0)}
    swing = pd.DataFrame({"game_id": 1, "team": [A, A, A, B, B, B], "athlete_id": [1, 2, 3, 4, 5, 6],
                          "swing": [6.0, 4.0, 2.0, 5.0, 3.0, 1.0], "rating_swing": [5.0, 3.0, 1.0, 5.0, 3.0, 1.0]})
    f = SW.team_features(table, p, swing).iloc[0]
    assert f["home_p_top1"] == 0.0 and f["home_p_top2"] == 0.5 and f["away_p_top1"] == 1.0
    assert f["home_epl"] == 1.0 * 6.0 + 0.5 * 4.0 and f["away_epl"] == 0.0
    assert f["home_epl_rating"] == 2 * (1.0 * 5.0 + 0.5 * 3.0)
    # Against recent form: stars 1 and 2 have been playing (lost: 6 + 2), star 3 has been out and is back (gained: 2).
    assert f["home_epl_rel"] == 6.0 * (1.0 - 0.0) + 4.0 * (1.0 - 0.5) + 2.0 * (0.0 - 1.0)
    assert np.isclose(f["home_epl_history"], 0.1 * 12.0) and f["home_epl_report"] == 0.0
    assert f["diff_epl"] == f["home_epl"] - f["away_epl"]


def test_scale_is_fitted_on_earlier_seasons_only():
    seg = pd.DataFrame({"season": [2020] * 60 + [2021] * 60, "rank": 1, "weight": 10.0,
                        "rating_swing": 2.0, "actual": [1.0] * 60 + [9.0] * 60})
    assert np.isclose(SW.scale_for(seg, 2021), 0.5)                    # 2021's own results are not in it
    assert np.isclose(SW.scale_for(seg, 2022), 2.5)
    assert SW.scale_for(seg, 2020) == 1.0                              # nothing earlier: the rating as it is

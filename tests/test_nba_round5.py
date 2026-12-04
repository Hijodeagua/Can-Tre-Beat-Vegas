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

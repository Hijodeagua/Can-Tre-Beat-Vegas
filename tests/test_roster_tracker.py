"""Roster trackers: what counts as out, what each row may see, and what a
missing feed does. Small invented leagues, no network."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from CFB.daily import shadow as cfb_shadow
from CFB.data import availability as cfb
from common import roster_report, shadow, signal_eval
from common import roster_tracker as rt
from NFL.daily import shadow as nfl_shadow
from NFL.data import availability as nfl
from NFL.elo.engine import NflEloEngine, load_games, load_params, replay

NOW = pd.Timestamp("2024-12-01T00:00:00Z")
AWARDS = {k: pd.DataFrame() for k in ("allpro", "probowl", "top100")}
LINE = [f"L{i}" for i in range(1, 7)]           # L6 is the backup


# --------------------------------------------------------------------------
# an NFL of two teams
# --------------------------------------------------------------------------
def nfl_games(weeks=5, played=5) -> pd.DataFrame:
    rows = []
    for w in range(1, weeks + 1):
        day = pd.Timestamp("2024-09-08") + pd.Timedelta(weeks=w - 1)
        rows.append({"season": 2024, "week": w, "game_id": f"2024_{w:02d}_BUF_KC", "date": str(day.date()),
                     "gametime": "13:00", "home_team": "KC", "away_team": "BUF", "completed": w <= played})
    return pd.DataFrame(rows)


def nfl_snaps(games, line=lambda week: LINE[:5], partial=None) -> pd.DataFrame:
    """Every KC lineman plays every snap, unless `partial[(week, id)]` says less."""
    rows = []
    for g in games[games["completed"]].itertuples():
        for team in ("KC", "BUF"):
            ids = line(g.week) if team == "KC" else LINE[:5]
            for p in ids:
                pct = (partial or {}).get((g.week, p), 1.0) if team == "KC" else 1.0
                rows.append({"game_id": g.game_id, "season": 2024, "week": g.week, "team": team,
                             "pfr_player_id": f"{team}{p}", "position": "T", "offense_pct": pct,
                             "defense_pct": 0.0})
            rows.append({"game_id": g.game_id, "season": 2024, "week": g.week, "team": team,
                         "pfr_player_id": f"{team}Q", "position": "QB", "offense_pct": 1.0, "defense_pct": 0.0})
    return pd.DataFrame(rows)


def nfl_players() -> pd.DataFrame:
    ids = [f"{t}{p}" for t in ("KC", "BUF") for p in LINE + ["Q"]]
    return pd.DataFrame({"gsis_id": ids, "pfr_id": ids})


def nfl_rosters(weeks=5, status=None, rookies=()) -> pd.DataFrame:
    return pd.DataFrame([
        {"season": 2024, "week": w, "team": t, "gsis_id": f"{t}{p}", "full_name": f"{t} {p}",
         "position": "QB" if p == "Q" else "T", "status": (status or {}).get((w, f"{t}{p}"), "ACT"),
         "years_exp": 0 if f"{t}{p}" in rookies else 5, "draft_number": 1.0 if f"{t}{p}" in rookies else None}
        for w in range(1, weeks + 1) for t in ("KC", "BUF") for p in LINE + ["Q"]])


def nfl_injuries(weeks=5, status=None, stamp=None) -> pd.DataFrame:
    """A report every week for both teams, with one harmless line each."""
    rows = []
    for w in range(1, weeks + 1):
        sunday = pd.Timestamp("2024-09-08T17:00:00Z") + pd.Timedelta(weeks=w - 1)
        for t in ("KC", "BUF"):
            said = {f"{t}Q": None, **{p: s for (wk, p), s in (status or {}).items() if wk == w and p.startswith(t)}}
            for p, s in said.items():
                rows.append({"season": 2024, "week": w, "team": t, "gsis_id": p, "report_status": s,
                             "date_modified": (stamp or {}).get((w, p), sunday - pd.Timedelta(hours=44))})
    return pd.DataFrame(rows)


def run_nfl(games, now=NOW, updated=NOW, **over):
    feeds = {"snaps": nfl_snaps(games), "rosters": nfl_rosters(), "injuries": nfl_injuries(), **over}
    return nfl.build(games, feeds["snaps"], feeds["rosters"], feeds["injuries"], nfl_players(), AWARDS,
                     [2024], now, updated)


def row(table, week, team="KC"):
    return table[(table["week"] == week) & (table["team"] == team)].iloc[0]


class TestNflOut:
    def test_out_and_doubtful_count_questionable_does_not(self):
        g = nfl_games()
        t, people = run_nfl(g, injuries=nfl_injuries(status={
            (5, "KCL1"): "Out", (5, "KCL2"): "Doubtful", (5, "KCL3"): "Questionable"}))
        assert row(t, 5)["ol_out"] == 2
        assert row(t, 5)["ol_out_names"] == "KC L1; KC L2"
        assert row(t, 5, "BUF")["ol_out"] == 0
        l3 = people[(people["week"] == 5) & (people["player_id"] == "KCL3") & (people["role"] == "OL")].iloc[0]
        assert l3["status"] == "Questionable" and not l3["out"]

    def test_reserve_list_counts_and_traded_away_does_not(self):
        t, _ = run_nfl(nfl_games(), rosters=nfl_rosters(status={(5, "KCL1"): "RES", (5, "KCL2"): "TRD"}))
        assert row(t, 5)["ol_out_names"] == "KC L1"
        assert row(t, 5)["ol_regulars"] == 4

    def test_hurt_during_the_game_is_not_out_for_that_game(self):
        # L1 leaves week 4 after a handful of snaps and is ruled out for week 5.
        g = nfl_games()
        t, _ = run_nfl(g, snaps=nfl_snaps(g, partial={(4, "L1"): 0.08}),
                       injuries=nfl_injuries(status={(5, "KCL1"): "Out"}))
        assert row(t, 4)["ol_out"] == 0
        assert row(t, 5)["ol_out"] == 1

    def test_report_stamped_after_kickoff_is_ignored(self):
        late = {(5, "KCL1"): pd.Timestamp("2024-10-06T19:00:00Z")}
        t, _ = run_nfl(nfl_games(), injuries=nfl_injuries(status={(5, "KCL1"): "Out"}, stamp=late))
        assert row(t, 5)["ol_out"] == 0

    def test_backup_below_the_share_floor_is_not_a_regular(self):
        g = nfl_games()
        s = nfl_snaps(g, line=lambda w: LINE, partial={(w, "L6"): 0.2 for w in range(1, 6)})
        _, people = run_nfl(g, snaps=s)
        ol = people[(people["week"] == 5) & (people["team"] == "KC") & (people["role"] == "OL")]
        assert set(ol["player_id"]) == {f"KCL{i}" for i in range(1, 6)}

    def test_missing_stars_are_named_and_scored(self):
        t, _ = run_nfl(nfl_games(), injuries=nfl_injuries(status={(5, "KCQ"): "Out", (5, "KCL1"): "Out"}))
        r = row(t, 5)
        assert r["stars_out"] >= 1 and r["star_score_missing"] > 0
        assert r["star_score_available"] + r["star_score_missing"] == pytest.approx(5.0)

    def test_star_quarterback_is_counted_on_its_own(self, monkeypatch):
        # An honored quarterback is always in the top five.
        monkeypatch.setattr(nfl, "honors", lambda season, awards: {"KCQ": 3.0})
        t, _ = run_nfl(nfl_games(), injuries=nfl_injuries(status={
            (4, "KCL1"): "Out", (5, "KCQ"): "Out", (5, "KCL1"): "Out"}))
        assert row(t, 5)["stars_out_qb"] == 1 and row(t, 5)["stars_out"] == 2
        assert row(t, 4)["stars_out_qb"] == 0 and row(t, 4)["stars_out"] == 1


class TestNflLeakage:
    def test_later_rows_do_not_change_a_week(self):
        """Drop week W and later snaps, scores, rosters and reports, keeping
        only week W's own report and roster: week W must not move."""
        g = nfl_games()
        s = nfl_snaps(g, line=lambda w: LINE[1:] if w >= 4 else LINE[:5])
        inj = nfl_injuries(status={(3, "KCL2"): "Out", (4, "KCL3"): "Out", (5, "KCL4"): "Out"})
        ros = nfl_rosters(rookies=("KCL5",))
        full, _ = run_nfl(g, snaps=s, injuries=inj, rosters=ros)
        W = 4
        cut, _ = run_nfl(g, snaps=s[s["week"] < W], injuries=inj[inj["week"] <= W],
                         rosters=ros[ros["week"] <= W])
        a, b = full[full["week"] == W], cut[cut["week"] == W]
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))

    def test_as_of_is_before_kickoff(self):
        t, _ = run_nfl(nfl_games(weeks=6, played=5), now=pd.Timestamp("2024-10-12T12:00:00Z"),
                       updated=pd.Timestamp("2024-10-12T07:00:00Z"),
                       rosters=nfl_rosters(6), injuries=nfl_injuries(6))
        assert len(t) == 12
        assert (pd.to_datetime(t["as_of"]) < pd.to_datetime(t["kickoff"])).all()
        assert row(t, 6)["as_of_basis"] == rt.LIVE

    def test_rookies_have_no_share_before_they_have_played(self):
        t, _ = run_nfl(nfl_games(), rosters=nfl_rosters(rookies=("KCL1",)))
        assert pd.isna(row(t, 1)["young_snap_share"])
        assert row(t, 2)["young_snap_share_ol"] == pytest.approx(0.2)
        assert row(t, 2)["young_quality"] == pytest.approx(1.0)      # first overall pick


class TestNflMissing:
    @pytest.mark.parametrize("feed", ["snaps", "rosters", "injuries"])
    def test_missing_feed_is_blank_never_zero(self, feed):
        t, _ = run_nfl(nfl_games(), **{feed: None})
        assert t["ol_out"].isna().all()
        assert not t["source_ok"].any()

    def test_practice_report_alone_is_not_a_clean_bill(self):
        """Wednesday: names are listed, game statuses are not out yet."""
        g = nfl_games(weeks=6, played=5)
        kw = dict(rosters=nfl_rosters(6, status={(6, "KCL1"): "RES"}), injuries=nfl_injuries(6))
        wed = pd.Timestamp("2024-10-09T12:00:00Z")
        early, people = run_nfl(g, now=wed, updated=wed, **kw)
        assert pd.isna(row(early, 6)["ol_out"]) and not row(early, 6)["source_ok"]
        known = people[(people["week"] == 6) & (people["player_id"] == "KCL1") & (people["role"] == "OL")]
        assert known["out"].tolist() == [True]                       # the reserve list is certain
        sat = pd.Timestamp("2024-10-12T12:00:00Z")
        # A feed that stopped on Wednesday still says nothing on Saturday.
        stale, _ = run_nfl(g, now=sat, updated=wed, **kw)
        assert pd.isna(row(stale, 6)["ol_out"])
        final, _ = run_nfl(g, now=sat, updated=sat, **kw)
        assert row(final, 6)["ol_out"] == 1

    @pytest.mark.parametrize("lagging", [("KC", "BUF"), ("KC",)])
    def test_snaps_one_game_behind_blank_the_next_game(self, lagging):
        g = nfl_games(weeks=6, played=5)
        kw = dict(rosters=nfl_rosters(6), injuries=nfl_injuries(6))
        sat = pd.Timestamp("2024-10-12T12:00:00Z")
        s = nfl_snaps(g)
        s = s[~((s["week"] == 5) & s["team"].isin(lagging))]
        t, people = run_nfl(g, now=sat, updated=sat, snaps=s, **kw)
        for team in ("KC", "BUF"):
            r = row(t, 6, team)
            late = team in lagging
            assert bool(r["source_ok"]) is not late
            assert all(pd.isna(r[c]) is late for c in ("ol_out", "stars_out", "stars_out_qb", "young_snap_share"))
        # The same hole in a played game's window does not blank that row.
        past, _ = run_nfl(g, now=pd.Timestamp("2024-10-20T00:00:00Z"), snaps=s, **kw)
        assert row(past, 6)["ol_out"] == 0
        current, _ = run_nfl(g, now=sat, updated=sat, **kw)
        assert row(current, 6)["source_ok"]

    def test_feed_stamp_is_eastern(self):
        assert nfl.parse_stamp('{"last_updated":"2026-12-28 12:01:26 EST"}') == pd.Timestamp("2026-12-28T17:01:26Z")
        assert nfl.parse_stamp("not json") is None


class TestFreeze:
    def rows(self, ol, basis, kickoff, ok=True):
        return pd.DataFrame([{"season": 2024, "week": 1, "team": "KC", "ol_out": ol, "kickoff": kickoff,
                              "as_of_basis": basis, "source_ok": ok}])

    def test_live_row_survives_a_later_rebuild_only_after_kickoff(self):
        keys = ["season", "week", "team"]
        old = self.rows(2, rt.LIVE, "2024-09-08T17:00:00Z")
        new = self.rows(0, "league_deadline", "2024-09-08T17:00:00Z")
        after, frozen = rt.merge_season(old, new, keys, pd.Timestamp("2024-09-09T00:00:00Z"))
        assert after["ol_out"].tolist() == [2] and len(frozen) == 1
        before, frozen = rt.merge_season(old, new, keys, pd.Timestamp("2024-09-08T10:00:00Z"))
        assert before["ol_out"].tolist() == [0] and not frozen

    def test_dead_feed_does_not_erase_played_games(self):
        keys, now = ["season", "week", "team"], pd.Timestamp("2024-09-09T00:00:00Z")
        old = self.rows(2, "report_timestamp", "2024-09-08T17:00:00Z")
        blank = self.rows(None, "league_deadline", "2024-09-08T17:00:00Z", ok=False)
        kept, _ = rt.merge_season(old, blank, keys, now)
        assert kept["ol_out"].tolist() == [2]


# --------------------------------------------------------------------------
# college
# --------------------------------------------------------------------------
def cfb_world(starters=True, weeks=5):
    games = pd.DataFrame([{
        "game_id": 100 + w, "season": 2025, "season_type": "regular", "week": w,
        "start_utc": f"2025-09-{6 + 7 * (w - 1):02d}T17:00:00Z" if w < 5 else "2025-10-04T17:00:00Z",
        "completed": w < weeks, "home_team": "Home", "away_team": "Away", "home_id": 1, "away_id": 2,
        "home_division": "fbs", "away_division": "fbs"} for w in range(1, weeks + 1)])
    ros, sr = [], []
    for t in (1, 2):
        for i in range(1, 25):
            ros.append({"team_id": t, "athlete_id": t * 1000 + i, "full_name": f"Player {chr(96 + i)}x{t * 'y'}",
                        "position_abbreviation": "OL" if i <= 6 else "WR",
                        "experience_abbreviation": "FR" if i == 2 else "SR"})
    roster = pd.DataFrame(ros)
    for g in games[games["completed"]].itertuples():
        for t in (1, 2):
            # Team 1's lineman 1 misses week 4; lineman 6 steps in.
            on = set(range(1, 6)) | set(range(7, 24))
            if t == 1 and g.week == 4:
                on = (on - {1}) | {6}
            for r in roster[roster["team_id"] == t].itertuples():
                sr.append({"game_id": g.game_id, "team_id": t, "athlete_id": r.athlete_id, "full_name": r.full_name,
                           "starter": starters and (r.athlete_id - t * 1000) in on,
                           "experience_abbreviation": r.experience_abbreviation})
    feeds = {k: None for k in cfb.FEEDS}
    lines = [{"game_id": g.game_id, "pos_team_id": t, "receiver_player_name": f"Player {c}x{t * 'y'}",
              "Tar": n, "EPA": n / 2} for g in games[games["completed"]].itertuples() for t in (1, 2)
             for c, n in (("g", 10), ("h", 5)) if not (t == 1 and g.week == 4 and c == "g")]
    feeds["receiving"] = pd.DataFrame(lines)
    feeds["passing"] = pd.DataFrame(columns=["game_id", "pos_team_id", "passer_player_name", "Att", "EPA"])
    feeds["rushing"] = pd.DataFrame(columns=["game_id", "pos_team_id", "rusher_player_name", "Car", "EPA"])
    feeds["rosters"], feeds["game_rosters"] = roster, pd.DataFrame(sr)
    feeds["recruits"] = pd.DataFrame([
        {"team_id": 1.0, "player_name": "Player hxy", "grade": 95.0},
        {"team_id": 1.0, "player_name": "Twin Name", "grade": 90.0},
        {"team_id": 1.0, "player_name": "Twin Name Jr.", "grade": 80.0},
        {"team_id": 1.0, "player_name": "Player bxy", "grade": 88.0}]
        + [{"team_id": 1.0, "player_name": f"Signee {c}", "grade": 85.0} for c in "abc"])
    feeds["returning"] = pd.DataFrame([{"team_id": t, "overall_returning": 0.6, "is_estimated": False} for t in (1, 2)])
    return games, feeds


CFB_NOW = pd.Timestamp("2025-10-01T00:00:00Z")
NO_PRIOR = {k: None for k in cfb.FEEDS}


def build_cfb(games, feeds, now=CFB_NOW):
    return cfb.build_season(2025, games, feeds, NO_PRIOR, now)


class TestCfb:
    def test_out_means_missed_the_last_game(self):
        t, _ = build_cfb(*cfb_world())
        assert row(t, 5, "Home")["ol_out"] == 1 and row(t, 5, "Home")["ol_out_names"] == "Player axy"
        assert row(t, 5, "Away")["ol_out"] == 0
        # Week 4 is the game he missed: nobody knew that beforehand.
        assert row(t, 4, "Home")["ol_out"] == 0

    def test_star_with_no_touch_last_game(self):
        t, _ = build_cfb(*cfb_world())
        assert row(t, 5, "Home")["stars_out_names"] == "Player gxy"
        assert row(t, 4, "Home")["stars_out"] == 0

    def test_freshman_columns(self):
        t, people = build_cfb(*cfb_world())
        r = row(t, 5, "Home")
        assert (r["fr_starters"], r["fr_starters_ol"], r["young_quality"]) == (1, 1, 88.0)
        assert r["fr_touch_quality"] == 95.0
        assert r["fr_touch_share"] == pytest.approx(15 / 35, abs=1e-4)      # weeks 2-4 only
        fr = people[(people["week"] == 5) & (people["role"] == "FR_STARTER") & (people["team"] == "Home")]
        assert fr["true_freshman"].tolist() == [True]

    def test_no_starter_list_is_blank_not_healthy(self):
        t, _ = build_cfb(*cfb_world(starters=False))
        for c in ("ol_out", "fr_starters", "fr_starters_ol", "young_quality"):
            assert t[c].isna().all()

    def test_shared_names_are_dropped(self):
        _, feeds = cfb_world()
        grades = cfb.recruit_grades(feeds["recruits"])
        assert (1, "twinname") not in grades and (1, "playerhxy") in grades

    def test_missing_play_data_is_blank(self):
        games, feeds = cfb_world()
        t, _ = build_cfb(games, {**feeds, "receiving": None})
        assert t["stars_out"].isna().all() and not t.loc[t["week"] > 1, "source_ok"].any()

    def test_later_games_do_not_change_a_week(self):
        games, feeds = cfb_world()
        full, _ = build_cfb(games, feeds)
        cut = {k: v[v["game_id"] < 104] if k in ("receiving", "game_rosters") else v for k, v in feeds.items()}
        part, _ = build_cfb(games, cut)
        a, b = (x[x["week"] == 4].reset_index(drop=True) for x in (full, part))
        pd.testing.assert_frame_equal(a, b)

    def test_as_of_is_before_kickoff(self):
        t, _ = build_cfb(*cfb_world())
        assert (pd.to_datetime(t["as_of"]) < pd.to_datetime(t["kickoff"])).all()
        assert row(t, 5, "Home")["as_of_basis"] == rt.LIVE


# --------------------------------------------------------------------------
# engine switch, shadow ledger, report
# --------------------------------------------------------------------------
class TestPenalty:
    def test_zero_penalty_changes_nothing_even_with_counts(self):
        games = load_games()
        games = games[games["season"] >= 2022]
        _, plain = replay(games)
        counts = {(g, t): 3.0 for g, t in zip(games["game_id"], games["home_team"])}
        _, off = replay(games, ol_out=counts)
        pd.testing.assert_frame_equal(plain, off)
        assert load_params()["ol_out_penalty"] == 0.0

    def test_penalty_lowers_the_short_handed_side(self):
        e = NflEloEngine(ol_out_penalty=10.0)
        even = e.pregame("KC", "BUF")[2]
        assert e.pregame("KC", "BUF", home_ol_out=2, away_ol_out=0)[2] < even
        assert e.pregame("KC", "BUF", home_ol_out=0, away_ol_out=2)[2] > even
        assert e.pregame("KC", "BUF", home_ol_out=None, away_ol_out=float("nan"))[2] == even


class TestShadow:
    def entry(self, p, s):
        return {"game_id": "g1", "season": 2024, "week": 1, "kickoff": "2024-09-08T17:00:00Z", "home_team": "KC",
                "away_team": "BUF", "adjustment": "x", "inputs": "", "p_current": p, "p_shadow": s, "as_of": "a"}

    def test_locks_at_kickoff_then_grades(self, tmp_path):
        path = tmp_path / "shadow.csv"
        early, late = pd.Timestamp("2024-09-08T10:00:00Z"), pd.Timestamp("2024-09-09T10:00:00Z")
        shadow.update(path, [self.entry(0.6, None)], {}, early)
        shadow.update(path, [self.entry(0.6, 0.7)], {}, early)
        book = shadow.update(path, [self.entry(0.1, 0.1)], {"g1": 1.0}, late)
        r = book.iloc[0]
        assert (r["p_current"], r["p_shadow"], r["home_win"]) == (0.6, 0.7, 1.0)
        assert r["ll_shadow"] < r["ll_current"]

    def test_no_adjustment_is_exact(self):
        assert shadow.shift(0.6123, 0.55, 0.55) == 0.6123
        assert shadow.shift(0.5, 0.6, 0.5) == pytest.approx(0.6)


class TestNflShadow:
    def world(self, home, away, ok=True):
        games = load_games()
        games = games[games["season"] == 2025]
        g = games.iloc[-1]
        slate = pd.DataFrame([{"game_id": "next", "season": 2026, "week": 1, "home_team": g["home_team"],
                               "away_team": g["away_team"], "neutral": False, "home_rest": 7, "away_rest": 7,
                               "p_home": 0.6}])
        tracker = pd.DataFrame([{"game_id": "next", "team": t, "kickoff": "2026-09-10T00:00:00Z", "ol_out": 0.0,
                                 "stars_out_qb": v, "source_ok": ok} for t, v in ((g["home_team"], home), (g["away_team"], away))])
        return slate, games, tracker, NOW, nfl_shadow.QUARTERBACK

    def test_missing_quarterback_lowers_his_side_only(self):
        assert nfl_shadow.rows_for(*self.world(1.0, 0.0))[0]["p_shadow"] < 0.6
        assert nfl_shadow.rows_for(*self.world(0.0, 1.0))[0]["p_shadow"] > 0.6
        same = nfl_shadow.rows_for(*self.world(0.0, 0.0))[0]
        assert same["p_shadow"] == 0.6 and same["p_current"] == 0.6

    def test_unknown_is_blank(self):
        assert nfl_shadow.rows_for(*self.world(None, 0.0))[0]["p_shadow"] is None
        assert nfl_shadow.rows_for(*self.world(1.0, 0.0, ok=False))[0]["p_shadow"] is None

    def test_each_adjustment_has_its_own_ledger(self):
        assert nfl_shadow.LINEMEN.ledger != nfl_shadow.QUARTERBACK.ledger


class TestCfbShadowWeeks:
    def test_only_regular_season_weeks_one_to_five_get_a_number(self, monkeypatch):
        """A bowl is week 1 of the postseason, so week alone is not enough."""
        cases = [(1, "regular", 1), (2, "regular", 5), (3, "regular", 6), (4, "postseason", 1)]
        slate = pd.DataFrame([{"game_id": i, "season": 2026, "week": w, "season_type": s, "home_team": "H",
                               "away_team": "A", "home_fcs": False, "away_fcs": False, "p_home": 0.6}
                              for i, s, w in cases])
        tracker = pd.DataFrame({"game_id": [1, 2, 3, 4], "kickoff": "2026-09-05T17:00:00Z"})
        asked = []

        def fake(rows, games, tracker):
            asked.extend(rows["game_id"])
            return {g: (0.7, 0.6, "gap") for g in rows["game_id"]}
        monkeypatch.setattr(cfb_shadow, "_probabilities", fake)
        out = cfb_shadow.rows_for(slate, None, tracker, NOW)
        assert asked == [1, 2]
        assert [r["p_shadow"] is not None for r in out] == [True, True, False, False]
        assert {r["adjustment"] for r in out} == {"fr_class_grade"}


def test_walk_forward_fits_on_every_earlier_season_and_no_later_one(monkeypatch):
    table = pd.DataFrame({"season": np.repeat([2002, 2023, 2024, 2025, 2026], 4), "y": [0, 1] * 10,
                          "x": np.arange(20.0), "d_s": 0.0})
    fits = []

    def fake(kind, train, tests, features):
        fits.append((sorted(train["season"].unique()), sorted({s for t in tests.values() for s in t["season"]})))
        return {k: np.full(len(t), 0.5) for k, t in tests.items()}
    monkeypatch.setattr(signal_eval, "_predict", fake)
    signal_eval.compare(table, ["s"], {"forest": ["x"]}, [("test", (2018, 2023), (2024, 2025))],
                        walk_from={"forest": 2002})
    assert fits[:2] == [([2002, 2023], [2024]), ([2002, 2023, 2024], [2025])]


class TestReport:
    def table(self, values, ok=True):
        base = dict(season=2024, week=1, kickoff="2024-09-08T17:00:00Z", as_of="2024-09-08T10:00:00Z",
                    as_of_basis=rt.LIVE, source_ok=ok, stars_out=0, stars_out_names=None, young_snap_share=0.1,
                    fr_starters=0, fr_touch_share=0.0)
        return pd.DataFrame([{**base, "game_id": g, "team": t, "ol_out": v, "ol_out_names": n}
                             for g, t, v, n in values])

    def test_sorted_by_gap_and_unknown_is_not_zero(self):
        t = self.table([("a", "A1", 1, "x"), ("a", "A2", 0, None), ("b", "B1", 0, None), ("b", "B2", 3, "y"),
                        ("c", "C1", None, None), ("c", "C2", 4, "z")])
        text = roster_report.render(t, t.iloc[0:0], pd.Timestamp("2024-09-08T10:00:00Z"))
        lines = [x for x in text.split("### Best")[0].splitlines() if x.startswith("| ") and "Team" not in x]
        assert [x.split("|")[1].strip() for x in lines] == ["B2", "A1", "C1"]
        assert "unknown" in lines[2]


def test_report_lists_a_player_once_when_the_team_has_two_games_ahead():
    rows = pd.DataFrame({"game_id": [2, 3], "season": 2026, "week": 1, "team": "Miami"})
    players = pd.DataFrame({"game_id": [1, 2, 3], "season": 2026, "week": 1, "team": "Miami", "role": "FR_STARTER",
                            "player_id": [7, 8, 8], "name": ["Early", "Now", "Now"], "pos": "DB",
                            "grade": [99.0, 95.0, 95.0]})
    out = roster_report.biggest_roles(rows, players, "FR_STARTER", "grade", "T", "n", "{:.1f}".format)
    assert out[4:-1] == ["- Now (Miami, DB): 95.0"]

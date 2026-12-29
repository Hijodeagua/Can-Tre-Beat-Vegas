"""Player grades: lineups, injuries, and no peeking at the game being graded."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from NFL.daily import playoff_grades as sheet
from NFL.data import player_grades as pg
from NFL.data import unit_grades as ug
from NFL.model import advanced as adv
from NFL.model import eval_grades as eg


def lineup(rows):
    cols = ["game_id", "team", "unit", "pid", "full_name", "spot", "grade", "starter", "first_choice", "out"]
    return pd.DataFrame(rows, columns=cols)


class StillOut(unittest.TestCase):
    def setUp(self):
        self.games = pd.DataFrame({"game_id": ["w16", "w17"], "completed": [True, False]})
        self.c = pd.DataFrame({"game_id": ["w17"] * 3, "season": 2026, "week": 17, "team": "NE",
                               "pid": ["hurt", "back", "scratch"], "status": ["INA", "ACT", "INA"]})
        self.last = pd.DataFrame({"season": 2026, "week": 16, "team": "NE", "pid": ["hurt", "back"],
                                  "report_status": ["Out", "Out"]})

    def test_carries_last_weeks_out_until_a_report_exists(self):
        self.assertEqual(pg._still_out(self.c, self.games, self.last).tolist(), [True, False, False])

    def test_a_new_report_replaces_it(self):
        new = pd.concat([self.last, pd.DataFrame({"season": [2026], "week": [17], "team": ["NE"], "pid": ["x"],
                                                  "report_status": [None]})])
        self.assertFalse(pg._still_out(self.c, self.games, new).any())

    def test_never_applies_to_a_finished_game(self):
        done = self.games.assign(completed=True)
        self.assertFalse(pg._still_out(self.c, done, self.last).any())


class Form(unittest.TestCase):
    def test_a_game_only_reaches_later_ones(self):
        """Changing a player's last game must not change what earlier dates see."""
        nums = sorted({c for m in pg.METRICS.values() for x in m for c in x[:2]} | {"snaps"})
        base = pd.DataFrame({c: 10.0 for c in nums}, index=range(4)).assign(
            pid="a", date=["2025-09-07", "2025-09-14", "2025-09-21", "2025-09-28"], share=0.9,
            game_id=list("abcd"), season=2025, week=range(1, 5), team="KC", position="WR")
        other = base.copy()
        other.loc[3, nums] = 999.0
        a, b = pg.form_table(base).reset_index(drop=True), pg.form_table(other).reset_index(drop=True)
        pd.testing.assert_frame_equal(a.iloc[:3], b.iloc[:3])


class Units(unittest.TestCase):
    def setUp(self):
        self.d = lineup([
            ["g", "KC", "QB", "q1", "Pat One", None, 80.0, False, True, True],
            ["g", "KC", "QB", "q2", "Bo Two", None, 50.0, True, False, False],
            ["g", "KC", "OL", "t1", "Lee Star", "T", 82.0, False, True, True],
            ["g", "KC", "OL", "t2", "Al Sub", "G", 50.0, True, False, False],
            ["g", "KC", "OL", "g1", "Ed Guard", "G", 70.0, True, True, False]])

    def test_measures(self):
        u = eg.add_rest(eg.unit_table(self.d), self.d).loc[("g", "KC")]
        self.assertEqual((u.OL_mean, u.OL_worst, u.OL_bad, u.OL_drop), (60.0, 50.0, 1, 16.0))
        self.assertEqual((u.QB_mean, u.REST_mean, u.REST_bad, u.REST_star), (50.0, 60.0, 1, 0))

    def test_an_out_of_date_quarterback_listing_is_ignored(self):
        g = pd.DataFrame({"game_id": ["g"], "home_team": ["KC"], "away_team": ["LV"], "home_qb_id": ["q1"], "away_qb_id": [None]})
        got = eg.use_announced_qb(self.d, g)
        self.assertEqual(got.loc[got.unit.eq("QB") & got.starter, "pid"].tolist(), ["q2"])

    def test_named_quarterback(self):
        got = ug.set_quarterbacks(self.d, {"KC": "One"})
        self.assertEqual(got.loc[got.unit.eq("QB") & got.starter, "pid"].tolist(), ["q1"])
        with self.assertRaises(ValueError):
            ug.set_quarterbacks(self.d, {"KC": "Nobody"})

    def test_sheet_lists_starters_fill_ins_and_injured(self):
        p, u = sheet.sheet(self.d.assign(reputation=0.0, performance=1.0, trust=0.0), {"KC": 1.0}, {"KC": "g"})
        self.assertEqual(dict(zip(p.full_name, p.status)), {"Bo Two": "fill-in", "Pat One": "out", "Ed Guard": "starter",
                                                          "Al Sub": "fill-in", "Lee Star": "out"})
        self.assertEqual(len(u), 1)

    def test_site_file(self):
        d = self.d.assign(game_id="2026_17_KC_LAC", reputation=0.0, performance=1.0, trust=0.0)
        p, u = sheet.sheet(d, {"KC": 1.0}, {"KC": "2026_17_KC_LAC"})
        t = sheet.site_payload(p, u.fillna(0), "2026-12-29")["teams"][0]
        self.assertEqual((t["opponent"], t["home"], t["week"], t["qb"], t["weak"], t["stars"]), ("LAC", False, 17, 50.0, 1, 0))
        self.assertEqual(len(t["players"]), 5)      # the injured are listed but not counted


class Model(unittest.TestCase):
    def test_held_out_never_uses_its_own_season_or_later_check_seasons(self):
        rng = np.random.default_rng(0)
        t = pd.DataFrame({"season": np.repeat(range(2018, 2027), 40)})
        t["lf"], t["QB_mean"] = rng.normal(size=len(t)), rng.normal(size=len(t))
        t["margin"] = 5 * t["lf"] + 3 * t["QB_mean"] + rng.normal(size=len(t))
        m, _ = eg.held_out(t, ["lf", "QB_mean"])
        for season in (2020, 2025):
            changed = t.assign(margin=t["margin"].where(t["season"].ne(season), -99.0))
            m2, _ = eg.held_out(changed, ["lf", "QB_mean"])
            k = t["season"].eq(season).to_numpy()
            np.testing.assert_allclose(m[k], m2[k])


class LiveInputs(unittest.TestCase):
    def setUp(self):
        self.d = lineup([[g, t, u, f"{t}{u}", f"{t} {u}", None, v, True, True, False]
                         for g in ("g", "h") for t, q, o in (("KC", 80.0, 70.0), ("LV", 50.0, 60.0))
                         for u, v in (("QB", q), ("OL", o))]).assign(season=2026, week=17)

    def test_table_and_gaps(self):
        t = ug.table(self.d)
        self.assertEqual(t[t.game_id.eq("g") & t.team.eq("KC")][["qb_grade", "rest_grade"]].values.tolist(), [[80.0, 70.0]])
        games = pd.DataFrame({"game_id": ["g", "old"], "home_team": ["LV", "KC"], "away_team": ["KC", "LV"]})
        got = adv.add_grades(games, t)
        self.assertEqual(got.loc[0, ["qb_grade_net", "rest_grade_net"]].tolist(), [-30.0, -10.0])
        self.assertTrue(got.loc[1, ["qb_grade_net", "rest_grade_net"]].isna().all())

    def test_override_reaches_only_its_game_and_a_typo_is_skipped(self):
        extra = self.d[self.d.unit.eq("QB") & self.d.team.eq("KC")].assign(full_name="New Guy", starter=False)
        d = pd.concat([self.d, extra], ignore_index=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "o.json"
            path.write_text(json.dumps({"g": {"KC": "Guy"}, "h": {"KC": "Nobody"}}))
            got = ug.apply_overrides(d, path)
        qb = got[got.unit.eq("QB") & got.team.eq("KC") & got.starter].set_index("game_id")["full_name"]
        self.assertEqual(qb.to_dict(), {"g": "New Guy", "h": "KC QB"})


if __name__ == "__main__":
    unittest.main()

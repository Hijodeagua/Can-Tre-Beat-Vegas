import unittest

import numpy as np
import pandas as pd

from NFL.model import eval_feature_count as fc


class FeatureCount(unittest.TestCase):
    def test_vif_and_cap(self):
        rng = np.random.default_rng(0)
        x = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500)})
        x["a_twin"] = x["a"] + rng.normal(scale=0.1, size=500)
        self.assertLess(fc.vif(x, ["a"], "b"), 1.1)
        self.assertGreater(fc.vif(x, ["a"], "a_twin"), 50)
        self.assertEqual(fc.capped(x, ["a_twin", "a", "b"], 5.0), ["a_twin", "b"])

    def test_unit_gaps_and_matchups(self):
        rows = [("g", t, u, v, True) for t, v0 in (("KC", 70.0), ("LV", 60.0)) for u, n in
                (("QB", 1), ("OL", 5), ("RB", 1), ("WR", 3), ("TE", 1), ("FRONT", 4), ("LB", 2), ("DB", 5))
                for v in v0 + np.arange(n)]
        d = pd.DataFrame(rows, columns=["game_id", "team", "unit", "grade", "starter"])
        t, sets = fc.add_units(pd.DataFrame({"game_id": ["g"], "home_team": ["KC"], "away_team": ["LV"]}), fc.measures(d))
        r = t.iloc[0]
        self.assertEqual((r.gap_OL, r.home_OL_best, r.away_OL_worst), (10.0, 74.0, 60.0))
        self.assertEqual(r.home_WR_v_DB, 71.0 - 62.0)
        self.assertEqual(r.net_WR_v_DB, (71.0 - 62.0) - (61.0 - 72.0))
        self.assertEqual(len(set(sum(sets.values(), []))), len(sum(sets.values(), [])))


if __name__ == "__main__":
    unittest.main()

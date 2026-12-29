import unittest

import numpy as np
import pandas as pd

from common import model_explorer as mx
from NFL.model import advanced as adv
from NFL.model import explain


def toy(n=1600):
    rng = np.random.default_rng(1)
    t = pd.DataFrame({"season": np.repeat([1, 2, 3, 4], n // 4), "good": rng.normal(size=n), "junk": rng.normal(size=n),
                      "playoff": rng.random(n) < 0.1})
    return t.assign(copy=t["good"] + rng.normal(scale=0.1, size=n), y=(t["good"] + rng.normal(size=n) > 0).astype(int))


class Explorer(unittest.TestCase):
    def test_mixes(self):
        t = toy()
        got = mx.combinations(t, {"g": ["good"], "j": ["junk"]}, ["j"], 3, 1, 4, trees=30, upcoming=t.head(2), jobs=1)
        self.assertEqual(set(got), {"11", "10", "01"})
        self.assertEqual(got["01"]["scores"]["all"]["se"], 0.0)
        self.assertGreater(got["10"]["scores"]["all"]["se"], 2)
        self.assertEqual(set(got["10"]["lean"]), {"g"})
        self.assertEqual(len(got["11"]["upcoming"]), 2)
        self.assertGreater(got["11"]["lean"]["g"][0], got["11"]["lean"]["j"][0])

    def test_dropping_a_twin_costs_little_but_adding_it_helps(self):
        got = mx.one_feature(toy(), ["junk", "good", "copy"], ["junk"], 3, 1, 4, trees=30, jobs=1)
        self.assertLess(got["drop"]["good"]["all"], got["add"]["good"]["all"] / 3)

    def test_importance_ranks_the_real_feature(self):
        try:
            import shap  # noqa: F401
        except ImportError:
            self.skipTest("shap not installed")
        got = mx.importance(toy(), ["good", "junk"], 3, 1, 4, trees=30, repeats=2, sample=20, jobs=1)
        for k in ("shap", "perm"):
            self.assertGreater(got["good"][k]["all"], got["junk"][k]["all"])
        self.assertGreater(got["good"]["direction"], 0.5)

    def test_groups_cover_the_live_features_once(self):
        self.assertEqual(sorted(explain.FEATURES), sorted(adv.PRODUCTION_FEATURES + list(adv.GRADE_FEATURES)))

    def test_every_elo_part_is_on_in_the_tuned_engine(self):
        full = explain.elo_params(dict.fromkeys(explain.ELO_PARTS, True), 3.0)
        for part in explain.ELO_PARTS:
            self.assertNotEqual(explain.elo_params({**dict.fromkeys(explain.ELO_PARTS, True), part: False}, 3.0), full)


if __name__ == "__main__":
    unittest.main()

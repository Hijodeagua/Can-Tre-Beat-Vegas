"""Round 2 of the NBA forest: families, variants, the combination grid."""

from collections import Counter

import numpy as np
import pandas as pd

from nba.model import forest as FO
from nba.model import tournament as T


def test_every_feature_is_in_exactly_one_family():
    fam = T.families()
    counts = Counter(c for cols in fam.values() for c in cols)
    assert set(counts) == set(FO.ALL_F)
    assert set(counts.values()) == {1}
    assert sum(len(v) for v in fam.values()) == len(FO.ALL_F) == 157
    assert list(fam) == T.FAMILY_ORDER and len(fam) == 10


def test_no_family_holds_the_closing_line_or_noise():
    cols = [c for v in T.families().values() for c in v]
    assert not any("close" in c or "odds" in c or c.startswith("noise") for c in cols)


def test_variants_have_a_full_version_and_stay_inside_the_family():
    fam = T.families()
    for name in T.FAMILY_ORDER:
        v = T.variants(name)
        assert sorted(v["full"]) == sorted(fam[name])
        allowed = set(fam[name]) | ({"elo_diff"} if name == "elo" else set())
        for label, cols in v.items():
            assert cols, (name, label)
            assert set(cols) <= allowed, (name, label)
            assert len(cols) == len(set(cols)), (name, label)


def test_offence_and_defence_variants_split_the_family():
    v = T.variants("efficiency")
    off = v["both windows / both sides / offence"]
    de = v["both windows / both sides / defence"]
    assert not set(off) & set(de) and sorted(off + de) == sorted(v["full"])
    assert all("def_rtg" in c or "_opp_" in c for c in de)


def test_combination_generator_is_complete_and_paired():
    combos = T.combos(T.FAMILY_ORDER)
    assert len(combos) == 2 ** 10 == len(set(combos))
    assert combos[0] == () and combos[-1] == tuple(T.FAMILY_ORDER)
    with_elo = {frozenset(c) - {"elo"} for c in combos if "elo" in c}
    without = {frozenset(c) for c in combos if "elo" not in c}
    assert with_elo == without and len(without) == 512


def test_grid_specs_use_champion_features_and_pair_up():
    champs = {f: {"features": T.variants(f)["full"][:2]} for f in T.FAMILY_ORDER}
    specs = T.grid_specs("frame.parquet", champs)
    assert len(specs) == 1024 and len({s["id"] for s in specs}) == 1024
    by = {s["families"]: s for s in specs}
    assert by[""]["cols"] == [] and by["elo"]["has_elo"]
    for s in specs:
        if s["has_elo"]:
            partner = "+".join(f for f in s["families"].split("+") if f != "elo")
            assert partner in by and not by[partner]["has_elo"]
            assert set(by[partner]["cols"]) == set(s["cols"]) - set(champs["elo"]["features"])


def test_champions_come_from_cross_validation_only():
    rows = []
    for name in T.FAMILY_ORDER:
        for i, variant in enumerate(T.variants(name)):
            for context in ("alone", "swapped into all-in"):
                rows.append({"phase": "1 playoff", "family": name, "variant": variant,
                             "context": context, "cv_log_loss": 0.61 + 0.01 * i,
                             "test_log_loss": 0.70 - 0.01 * i})
    champs = T.champions(rows)
    assert all(champs[f]["variant"] == "full" for f in T.FAMILY_ORDER)
    assert not champs["elo"]["toss_up"]


def test_base_rate_model_and_lottery_specs():
    train = pd.DataFrame({"home_win": [1.0, 1.0, 0.0, 1.0], "margin": [4.0, 2.0, -3.0, 5.0]})
    m = T.BaseRate().fit(train)
    assert np.allclose(m.predict_proba(train), 0.75) and np.allclose(m.predict_margin(train), 2.0)
    specs = T.lottery_specs("frame.parquet", n=50)
    assert len(specs) == 50 and all(3 <= len(s["cols"]) <= 157 for s in specs)
    assert all(set(s["cols"]) <= set(FO.ALL_F) for s in specs)
    assert specs == T.lottery_specs("frame.parquet", n=50)

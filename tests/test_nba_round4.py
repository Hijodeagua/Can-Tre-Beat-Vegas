"""Round 4 of the NBA model: blending and stacking."""

from pathlib import Path

import numpy as np
import pandas as pd

from nba.model import blend as B
from nba.model import blend_analysis as A
from nba.model import forest as FO
from nba.model import tournament as T

OUT = Path(__file__).resolve().parents[1] / "nba" / "model" / "artifacts"


def _games(n=400, seed=0):
    rng = np.random.default_rng(seed)
    truth = rng.uniform(0.2, 0.8, n)
    y = (rng.random(n) < truth).astype(float)
    noisy = lambda s: np.clip(truth + rng.normal(0, s, n), 0.02, 0.98)   # noqa: E731
    return y, np.vstack([noisy(0.05), noisy(0.15), noisy(0.30)])


def test_a_blend_of_one_member_is_that_member_exactly():
    y, p = _games()
    assert np.array_equal(B.average(p[:1]), p[0])
    assert np.array_equal(B.average(p[0]), p[0])
    assert B.log_loss(y, B.average(p[:1])) == B.log_loss(y, p[0])


def test_average_and_weights():
    p = np.array([[0.2, 0.8], [0.6, 0.4]])
    assert np.allclose(B.average(p), [0.4, 0.6])
    assert np.allclose(B.average(p, [3, 1]), [0.3, 0.7])
    assert np.allclose(B.average(p, [2, 0]), p[0])


def test_best_weight_favours_the_better_member():
    y, p = _games()
    w = B.best_weight(p[0], p[2], y)
    assert 0.5 < w <= 1.0
    assert B.log_loss(y, w * p[0] + (1 - w) * p[2]) <= min(B.log_loss(y, p[0]), B.log_loss(y, p[2])) + 1e-12
    assert B.best_weight(p[0], p[0], y) in B.WEIGHT_GRID


def test_stack_trusts_the_sharper_member_more():
    y, p = _games(2000)
    s = B.Stack().fit(p, y)
    assert s.weights[0] > s.weights[2] and len(s.weights) == 3
    out = s.predict(p)
    assert out.shape == (2000,) and ((out > 0) & (out < 1)).all()


def test_greedy_starts_from_the_best_single_and_stops_when_nothing_helps():
    y, p = _games(1500)
    counts = B.greedy(p, y)
    best = int(np.argmin([B.log_loss(y, q) for q in p]))
    assert counts[best] >= 1 and counts.sum() >= 1
    assert B.log_loss(y, B.average(p, counts)) <= B.log_loss(y, p[best]) + 1e-12
    alone = B.greedy(p[:1], y)
    assert alone.tolist() == [1.0]                       # adding the same model again cannot help


def test_crossfit_never_fits_on_the_fold_it_scores():
    y, p = _games(200)
    fold = np.repeat([2024, 2025], 100)
    seen = []

    def fit_predict(train_p, train_y, held_p):
        seen.append((train_p.shape[1], held_p.shape[1], float(train_y.sum())))
        return np.full(held_p.shape[1], train_y.mean())

    out = B.crossfit(fit_predict, p, y, fold)
    assert [s[:2] for s in seen] == [(100, 100), (100, 100)]
    assert np.allclose(out[:100], y[100:].mean()) and np.allclose(out[100:], y[:100].mean())
    assert seen[0][2] == y[100:].sum() and seen[1][2] == y[:100].sum()


def test_folds_never_predict_a_season_they_trained_on_and_never_fit_on_test():
    for frame in ("r2", "r3"):
        folds = B.folds(frame)
        assert [held for _, held in folds] == [[2024], [2025], list(FO.TEST)]
        for fit, held in folds:
            assert not set(fit) & set(held) and max(fit) < min(held)
            assert not set(fit) & set(FO.TEST)
    assert B.folds("r2")[0][0] == [2023] and B.folds("r3")[0][0][0] == 1999


def test_members_cover_every_family_and_never_include_the_closing_line():
    specs = B.member_specs(OUT)
    ids = [s["id"] for s in specs]
    assert len(ids) == len(set(ids))
    spec = [s for s in specs if s["group"] == "specialist"]
    assert sorted({s["family"] for s in spec}) == sorted(T.FAMILY_ORDER) and len(spec) == 50
    assert sum(s["group"] == "round 2 grid" for s in specs) == 50
    assert sum(s["group"] == "round 3 grid" for s in specs) == 50
    cols = {c for s in specs for c in s["cols"]}
    assert not any("close" in c or "odds" in c or c.startswith("noise") for c in cols)
    r3 = {c for s in specs if s["frame"] == "r3" for c in s["cols"]}
    assert not r3 & set(FO.AVAIL_F)                      # no injury-report column in a long-history member


def test_bootstrap_is_zero_for_identical_forecasts():
    y, p = _games()
    d, se = B.bootstrap(y, p[0], p[0])
    assert d == 0.0 and se == 0.0
    d, se = B.bootstrap(y, p[2], p[0])
    assert d > 0 and se > 0


# ---- road trips ------------------------------------------------------------
def _spine():
    rows = [("A", "B", 1), ("C", "B", 3), ("D", "B", 4), ("B", "A", 8), ("C", "B", 10)]
    return pd.DataFrame([{"game_id": i, "season": 2026, "date": pd.Timestamp("2025-11-01") + pd.Timedelta(days=d),
                          "home": h, "away": a, "neutral": False, "played": True}
                         for i, (h, a, d) in enumerate(rows)])


def test_road_trip_counter_resets_at_home():
    where = {"A": (40.0, -75.0), "B": (41.9, -87.6), "C": (34.0, -118.2), "D": (39.7, -105.0)}
    trips = A.road_trips(_spine(), arena=lambda team, season: where[team]).set_index("game_id")
    # B is away for games 0-2, hosts A in game 3 (A's own first road game), then goes out again
    assert list(trips["trip_game"]) == [1, 2, 3, 1, 1]
    assert list(trips["trip_days"]) == [0, 2, 3, 0, 0]
    assert trips.loc[0, "trip_zones"] == 1 and trips.loc[1, "trip_zones"] == 4   # CT -> ET, then ET -> PT
    assert trips.loc[2, "trip_miles"] > trips.loc[1, "trip_miles"] > trips.loc[0, "trip_miles"] > 0


def test_time_zone_bands():
    assert A.zone(-71.0) == 0 and A.zone(-87.6) == 1 and A.zone(-105.0) == 2 and A.zone(-122.4) == 3


def test_calibration_error_and_bucketing():
    y = np.array([1.0, 0.0, 1.0, 1.0])
    p = np.array([0.75, 0.75, 0.75, 0.75])
    assert A.hit_rate(y, p) == 0.75 and np.isclose(A.calibration_gap(y, p), 0.0)
    assert A.hit_rate(y, 1 - p) == 0.25
    assert np.isclose(A.calibration_gap(y, np.full(4, 0.95)), 0.2)

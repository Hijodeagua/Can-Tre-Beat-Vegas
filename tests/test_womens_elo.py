"""Women's international Elo (soccer_women/): data hygiene, K tiers,
2027 tournament files, simulator sanity and the backtest acceptance bar."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from soccer_women.data.clean import (RAW_DIR, DATA_DIR, clean_results, load_aliases,
                                     load_clean)
from soccer_women.model import k_tiers
from soccer_women.model.elo import FIFA_REPLICA, WomenEloConfig, mov_multiplier

ROOT = Path(__file__).resolve().parents[1]
TOURN = ROOT / "soccer_women" / "tournament"


# -- aliases ---------------------------------------------------------------
def test_alias_variants_point_at_canonical_names():
    a = load_aliases()
    variants, iso = a["variants"], a["iso3"]
    # No chains: a canonical target is never itself a variant.
    assert not set(variants.values()) & set(variants)
    for k in ("USA", "China PR", "Korea DPR", "Korea Republic", "Ireland", "Türkiye",
              "Czechia", "Côte d'Ivoire", "Chinese Taipei"):
        assert k in variants
    assert len(set(iso.values())) == len(iso), "duplicate ISO-3 codes"


def test_aliases_collapse_variant_rows():
    raw = pd.DataFrame([
        {"date": "2020-01-01", "home_team": "USA", "away_team": "Korea DPR", "home_score": 1,
         "away_score": 0, "tournament": "Friendly", "city": "x", "country": "USA", "neutral": "FALSE"},
    ])
    out = clean_results(raw, load_aliases()["variants"])
    assert out.iloc[0]["home_team"] == "United States"
    assert out.iloc[0]["away_team"] == "North Korea"
    assert out.iloc[0]["country"] == "United States"


def test_clean_data_has_no_variant_spellings():
    df = load_clean()
    teams = set(df["home_team"]) | set(df["away_team"])
    assert not teams & set(load_aliases()["variants"])


# -- K tiers ---------------------------------------------------------------
def test_every_tournament_string_is_mapped():
    raw = pd.read_csv(RAW_DIR / "results.csv")
    manual = pd.read_csv(DATA_DIR / "manual_results.csv")
    assert k_tiers.unmapped(pd.concat([raw, manual])["tournament"]) == []


def test_unknown_tournament_fails_loudly():
    with pytest.raises(k_tiers.UnmappedTournament):
        k_tiers.tier_for("Made-up Cup")


def test_k_tiers_cover_config_keys():
    tiers = set(k_tiers.TIER_OF.values()) - {"excluded"}
    assert tiers == set(WomenEloConfig().k) == set(FIFA_REPLICA.k)


def test_mov_multiplier():
    cfg = WomenEloConfig()
    assert mov_multiplier(0, 0, cfg) == 1.0
    assert mov_multiplier(1, 0, cfg) == pytest.approx(1.0)
    assert mov_multiplier(6, 0, cfg) == mov_multiplier(9, 0, cfg)  # capped at 6
    # a favourite's blowout counts for less than an underdog's
    assert mov_multiplier(3, 300, cfg) < mov_multiplier(3, -300, cfg)


# -- 2027 tournament files ---------------------------------------------------
def test_fixtures_2027_round_robin():
    fx = json.loads((TOURN / "fixtures-2027.json").read_text())
    assert len(fx["fixtures"]) == 48
    assert [f["match"] for f in fx["fixtures"]] == list(range(1, 49))
    for g, teams in fx["groups"].items():
        pairs = {frozenset((f["home"], f["away"])) for f in fx["fixtures"] if f["group"] == g}
        assert pairs == {frozenset(p) for p in combinations(teams, 2)}
    names = [t for ts in fx["groups"].values() for t in ts]
    assert len(set(names)) == 32
    df = load_clean()
    known = set(df["home_team"]) | set(df["away_team"])
    real = [t for t in names if t not in fx["playoffs"]]
    real += [t for po in fx["playoffs"].values() for t in po["teams"]]
    assert set(real) <= known


def test_bracket_2027_lineage():
    br = json.loads((TOURN / "bracket-2027.json").read_text())
    nums = [m["match"] for m in br["matches"]]
    assert nums == list(range(49, 65))
    r16 = [s for m in br["matches"] if m["match"] <= 56 for s in (m["home"], m["away"])]
    assert sorted(r16) == sorted(f"{p}{g}" for g in "ABCDEFGH" for p in "12")
    for m in br["matches"]:
        for s in (m["home"], m["away"]):
            if s[0] in "WL":
                assert int(s[1:]) < m["match"]


# -- simulator -----------------------------------------------------------------
def test_simulation_probabilities_are_coherent():
    from soccer_women.model import simulate as sim
    from soccer_women.model.goals import PARAMS_PATH

    fx, br, _ = sim.load_inputs()
    params = json.loads(PARAMS_PATH.read_text())
    field = [m for g in fx["groups"].values() for m in g if m not in fx["playoffs"]]
    field += [t for po in fx["playoffs"].values() for t in po["teams"]]
    elo = {t: 1800.0 + 10 * i for i, t in enumerate(field)}
    model = sim.Model(field, elo, params, 100.0)
    p = sim.simulate(fx, br, model, 4000, seed=1)
    assert p["champion"].sum() == pytest.approx(1.0)
    assert p["final"].sum() == pytest.approx(2.0)
    assert p["r16"].sum() == pytest.approx(16.0)
    assert p["qualify"].sum() == pytest.approx(32.0)
    assert np.all(p["r16"] >= p["qf"]) and np.all(p["qf"] >= p["sf"])
    assert np.all(p["sf"] >= p["final"]) and np.all(p["final"] >= p["champion"])


def test_head_to_head_breaks_ties():
    from soccer_women.model.simulate import rank_group
    rng = np.random.default_rng(0)
    slots = np.array([[0, 1, 2, 3]])
    g = lambda x: np.array([x])
    # 0 and 1 both finish on 6 pts, GD +2, 3 goals; 1 won the meeting 1-0.
    results = [(0, 1, g(0), g(1)), (0, 2, g(2), g(0)), (0, 3, g(1), g(0)),
               (1, 2, g(2), g(0)), (1, 3, g(0), g(1)), (2, 3, g(0), g(0))]
    for seed in range(20):
        order = rank_group(np.random.default_rng(seed), slots, results)
        assert order[0, :2].tolist() == [1, 0]


# -- backtest acceptance -----------------------------------------------------
def test_backtest_beats_fifa_replica():
    from soccer_women.model.backtest import events, predict_events, score
    from soccer_women.model.tuned import tuned_config

    df = load_clean()
    evs = events(df)
    model = score(predict_events(tuned_config(), df, evs))
    fifa = score(predict_events(FIFA_REPLICA, df, evs))
    assert model["log_loss"] < fifa["log_loss"]


# -- tournament tracking: locked-in results, freeze, grade ---------------------
def _toy_model():
    from soccer_women.model import simulate as sim
    from soccer_women.model.goals import PARAMS_PATH

    fx, br, _ = sim.load_inputs()
    params = json.loads(PARAMS_PATH.read_text())
    field = [m for g in fx["groups"].values() for m in g if m not in fx["playoffs"]]
    field += [t for po in fx["playoffs"].values() for t in po["teams"]]
    elo = {t: 1900.0 for t in field}
    return sim, fx, br, sim.Model(field, elo, params, 100.0), params


def test_played_results_are_locked_in():
    sim, fx, br, model, _ = _toy_model()
    i = model.idx
    played = {
        ("playoff", frozenset(("Austria", "El Salvador"))):
            {"Austria": 0, "El Salvador": 1, "winner": "El Salvador", "date": "2027-02-20"},
        ("group", frozenset(("Spain", "Australia"))):
            {"Spain": 0, "Australia": 5, "winner": "Australia", "date": "2027-06-26"},
    }
    p = sim.simulate(fx, br, model, 3000, seed=3, played=played)
    assert p["qualify"][i["El Salvador"]] == 1.0
    assert p["qualify"][i["Austria"]] == 0.0
    # A 5-0 loss leaves Spain clearly worse off than Australia among equals.
    assert p["group_win"][i["Australia"]] > p["group_win"][i["Spain"]] + 0.2


def test_grade_scores_played_matches():
    from soccer_women.model.grade import grade_snapshot

    _, _, _, model, params = _toy_model()
    snap = {"label": "t", "frozenAt": "x", "data_through": "2027-06-20", "host": "Brazil",
            "home_advantage": 100.0, "goal_model": {k: params[k] for k in ("a", "b", "rho")},
            "elo": {t: 2000.0 for t in model.teams} | {"Spain": 2400.0},
            "teams": [{"team": "Spain", "p_champion": 0.3, "market_espn": 0.26,
                       "market_kalshi": 0.39}]}
    played = {
        ("group", frozenset(("Spain", "Australia"))):
            {"Spain": 2, "Australia": 0, "winner": "Spain", "date": "2027-06-26"},
        ("2027-07-25", frozenset(("Spain", "England"))):
            {"Spain": 1, "England": 1, "winner": "Spain", "date": "2027-07-25"},
    }
    g = grade_snapshot(snap, played)
    assert g["summary"]["n"] == 2
    first = next(m for m in g["matches"] if m["date"] == "2027-06-26")
    assert first["pick_correct"] and first["log_loss"] < np.log(3)
    assert g["champion"] == {"team": "Spain", "p_champion": 0.3,
                             "market_espn": 0.26, "market_kalshi": 0.39}


def test_freeze_refuses_a_forecast_that_saw_the_tournament(tmp_path):
    from soccer_women.model.freeze import freeze

    fc = {"generatedAt": "x", "data_through": "2027-06-25"}
    with pytest.raises(SystemExit):
        freeze("pre-tournament", path=tmp_path / "frozen.json", fc=fc)
    assert not (tmp_path / "frozen.json").exists()


def test_build_forecast_as_of_uses_only_earlier_results():
    from soccer_women.model.simulate import build_forecast

    fc = build_forecast(sims=500, seed=1, as_of="2026-06-01")
    assert fc["data_through"] < "2026-06-01"
    assert fc["as_of"] == "2026-06-01"


def test_grade_skips_matches_the_snapshot_already_saw():
    from soccer_women.model.grade import grade_snapshot

    _, _, _, model, params = _toy_model()
    snap = {"label": "late", "frozenAt": "x", "data_through": "2027-06-26", "host": "Brazil",
            "home_advantage": 100.0, "goal_model": {k: params[k] for k in ("a", "b", "rho")},
            "elo": {t: 2000.0 for t in model.teams}, "teams": []}
    played = {("group", frozenset(("Spain", "Australia"))):
              {"Spain": 2, "Australia": 0, "winner": "Spain", "date": "2027-06-26"}}
    assert grade_snapshot(snap, played)["summary"] is None

"""Round 2: a feature-family tournament for the v1 forest.

Same model, split and scoring as ``nba.model.forest``. Every model that
is fitted is written to a results log as it finishes, so a stopped run
picks up where it left off.

    python -m nba.model.tournament prepare   --cache <dir>   # build and save the frame once
    python -m nba.model.tournament baseline  --cache <dir>   # reproduce all-in and Elo-only
    python -m nba.model.tournament playoff   --cache <dir>   # phase 1: variants inside each family
    python -m nba.model.tournament grid      --cache <dir>   # phase 2: every combination of families
    python -m nba.model.tournament refit     --cache <dir>   # top 20 of the grid at full size
    python -m nba.model.tournament residual  --cache <dir>   # bonus: what Elo gets wrong
    python -m nba.model.tournament noise     --cache <dir>   # bonus: noise floor
    python -m nba.model.tournament lottery   --cache <dir>   # bonus: random feature subsets
    python -m nba.model.tournament stability --cache <dir>   # bonus: leave one training season out
    python -m nba.model.tournament seeds     --cache <dir>   # addition: seed-to-seed spread
    python -m nba.model.tournament export    --cache <dir>   # write tournament_results.csv

The closing line is carried in the saved frame for scoring only. It is in
no family and is never passed to a model.
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor

from . import data, odds
from . import forest as FO

LIGHT, FULL = FO.TREES_SEARCH, FO.TREES_FINAL
TOP_REFIT = 20
TOSS_UP = 0.0024              # twice the seed-to-seed sd measured in round 1
NOISE_COLS, NOISE_SEEDS = 5, 5
LOTTERY_MODELS = 2000
CHUNK = 48
SEASON_LABEL = {2026: "2025_26", 2027: "2026_27"}

SIDES = ("home", "away")
FAMILY_STATS = {
    "efficiency": ["off_rtg", "def_rtg", "pace", "efg", "opp_efg", "tov_pct", "opp_tov_pct", "ft_rate"],
    "shot_profile": ["fg3_rate", "opp_fg3_rate", "layups", "layup_pct", "dunks", "opp_layups",
                     "opp_dunks", "layup_rate", "dunk_rate", "rim_pct", "opp_layup_rate",
                     "opp_dunk_rate", "opp_rim_pct"],
    "shot_quality": ["xefg", "sq_gap", "opp_xefg", "opp_sq_gap"],
    "rebounding": ["oreb_pct", "opp_oreb_pct"],
}
FAMILY_ORDER = ["elo", "efficiency", "shot_profile", "shot_quality", "rebounding", "schedule",
                "roster", "availability", "player_value", "matchup"]
FAMILY_LABEL = {"elo": "Elo", "efficiency": "Efficiency", "shot_profile": "Shot profile",
                "shot_quality": "Shot quality", "rebounding": "Rebounding",
                "schedule": "Schedule and travel", "roster": "Roster",
                "availability": "Availability", "player_value": "Player value",
                "matchup": "Matchup products"}
# sub-groups worth a playoff of their own
STAT_GROUPS = {
    "efficiency": {"ratings only": ["off_rtg", "def_rtg"],
                   "ratings and pace": ["off_rtg", "def_rtg", "pace"],
                   "four factors only": ["efg", "opp_efg", "tov_pct", "opp_tov_pct", "ft_rate"]},
    "shot_profile": {"threes only": ["fg3_rate", "opp_fg3_rate"],
                     "rim only": [s for s in FAMILY_STATS["shot_profile"] if "fg3" not in s],
                     "rates only": ["fg3_rate", "opp_fg3_rate", "layup_rate", "dunk_rate",
                                    "opp_layup_rate", "opp_dunk_rate"]},
    "shot_quality": {"expected eFG only": ["xefg", "opp_xefg"],
                     "gap only": ["sq_gap", "opp_sq_gap"]},
}


# --------------------------------------------------------------------------
# families and variants
# --------------------------------------------------------------------------
def _team_cols(stats, tags=FO.TAGS, sides=SIDES) -> list[str]:
    return [f"{side}_{s}_{tag}" for tag in tags for side in sides for s in stats]


def families() -> dict[str, list[str]]:
    """Every one of the all-in features, in exactly one family."""
    fam = {"elo": list(FO.ELO_F), "schedule": list(FO.SCHED_F), "roster": list(FO.ROSTER_F),
           "availability": list(FO.AVAIL_F), "player_value": list(FO.PV_F),
           "matchup": list(FO.MATCH_F)}
    for name, stats in FAMILY_STATS.items():
        fam[name] = _team_cols(stats)
    return {k: fam[k] for k in FAMILY_ORDER}


def _is_allowed(stat: str) -> bool:
    """A stat describing what the team allows (its defence)."""
    return stat.startswith("opp_") or stat == "def_rtg"


def _stat_variants(family: str) -> dict[str, list[str]]:
    stats = FAMILY_STATS[family]
    out = {}
    for w, tags in (("both windows", FO.TAGS), ("season", ("season",)), ("last 10", ("g10",))):
        for sd, sides in (("both sides", SIDES), ("home", ("home",)), ("away", ("away",))):
            for who in ("offence and defence", "offence", "defence"):
                keep = [s for s in stats if who == "offence and defence"
                        or _is_allowed(s) == (who == "defence")]
                name = f"{w} / {sd} / {who}"
                out["full" if name == "both windows / both sides / offence and defence" else name] = \
                    _team_cols(keep, tags, sides)
    for name, keep in STAT_GROUPS.get(family, {}).items():
        out[name] = _team_cols(keep)
    return out


def _pick(cols: list[str], *needles: str, side: str | None = None) -> list[str]:
    return [c for c in cols if any(n in c for n in needles) and (side is None or c.startswith(side))]


def variants(family: str) -> dict[str, list[str]]:
    """The natural versions of one family; "full" is the whole family."""
    full = families()[family]
    if family in FAMILY_STATS:
        return _stat_variants(family)
    if family == "elo":
        return {"full": full, "difference only": ["elo_diff"],
                "separate and difference": full + ["elo_diff"],
                "home only": ["home_elo"], "away only": ["away_elo"]}
    if family == "schedule":
        return {"full": full,
                "rest only": _pick(full, "_rest", "_b2b", "_games_6d"),
                "back-to-back flags only": _pick(full, "_b2b"),
                "travel only": _pick(full, "_miles"),
                "home only": _pick(full, "_", side="home"), "away only": _pick(full, "_", side="away")}
    if family == "roster":
        return {"full": full, "veterans only": _pick(full, "veterans"),
                "All-Stars only": _pick(full, "all_stars"),
                "home only": _pick(full, "_", side="home"), "away only": _pick(full, "_", side="away")}
    if family == "availability":
        return {"full": full, "availability only": _pick(full, "_avail"),
                "expected All-Stars only": _pick(full, "all_stars_exp"),
                "home only": _pick(full, "_", side="home"), "away only": _pick(full, "_", side="away")}
    if family == "player_value":
        four = _pick(full, "_total", "_top5", "_top3", "_single")
        four = [c for c in four if "gap" not in c]
        return {"full": full, "total only": _pick(full, "_total"), "top 5 only": _pick(full, "_top5"),
                "top 3 only": [c for c in _pick(full, "_top3") if "gap" not in c],
                "single best only": _pick(full, "_single"), "gaps only": _pick(full, "_gap"),
                "all four, no gaps": four, "total and gaps": _pick(full, "_total", "_gap"),
                "home only": _pick(full, "_", side="home"), "away only": _pick(full, "_", side="away")}
    if family == "matchup":
        out = {}
        for w, tags in (("both windows", ("_season", "_g10")), ("season", ("_season",)), ("last 10", ("_g10",))):
            for sd, sides in (("both offences", ("_home_", "_away_")), ("home offence", ("_home_",)),
                              ("away offence", ("_away_",))):
                for grp, keys in (("all products", ("m_",)), ("ratings", ("m_rtg",)),
                                  ("style", ("m_3pa", "m_orb", "m_rim"))):
                    cols = [c for c in full if c.endswith(tags) and any(s in c for s in sides)
                            and c.startswith(keys)]
                    name = f"{w} / {sd} / {grp}"
                    out["full" if name == "both windows / both offences / all products" else name] = cols
        return out
    raise KeyError(family)


def combos(names: list[str]) -> list[tuple[str, ...]]:
    """Every subset of `names`, the empty one included, smallest first."""
    return [c for k in range(len(names) + 1) for c in combinations(names, k)]


# --------------------------------------------------------------------------
# frame
# --------------------------------------------------------------------------
def frame_path(cache: Path) -> Path:
    return cache / "tournament_frame.parquet"


def prepare(cache: Path) -> Path:
    frame = FO.build(cache)
    frame["elo_diff"] = frame["home_elo"] - frame["away_elo"]
    played = frame[frame["played"] & frame["season"].isin(FO.TRAIN + FO.TEST)].reset_index(drop=True)
    close = odds.closing(odds.load_snapshots(), played[played["season"].isin(FO.TEST)])
    played = played.merge(close[["game_id", "close_prob"]], on="game_id", how="left")
    for s in range(NOISE_SEEDS):
        rng = np.random.default_rng(9000 + s)
        for j in range(NOISE_COLS):
            played[f"noise_s{s}_{j}"] = rng.normal(size=len(played))
    keep = (["game_id", "season", "date", "margin", "home_win", "elo_prob", "close_prob", "elo_diff"]
            + FO.ALL_F + [c for c in played.columns if c.startswith("noise_")])
    played = played[keep].copy()
    played["home_win"] = played["home_win"].astype(float)
    played.to_parquet(frame_path(cache), index=False)
    return frame_path(cache)


_STATE: dict = {}


def load(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if _STATE.get("path") != path:
        frame = pd.read_parquet(path)
        _STATE.update(path=path,
                      train=frame[frame["season"].isin(FO.TRAIN)].reset_index(drop=True),
                      test=frame[frame["season"].isin(FO.TEST)].reset_index(drop=True))
    return _STATE["train"], _STATE["test"]


# --------------------------------------------------------------------------
# scoring one model
# --------------------------------------------------------------------------
class BaseRate:
    """The model with no features: the training home win rate and mean margin."""

    def fit(self, train: pd.DataFrame) -> "BaseRate":
        self.p, self.m = float(train["home_win"].mean()), float(train["margin"].mean())
        return self

    def predict_proba(self, frame):
        return np.full(len(frame), self.p)

    def predict_margin(self, frame):
        return np.full(len(frame), self.m)


def _model(cols: list[str], trees: int, seed: int):
    return FO.MarginModel(cols, trees, seed=seed) if cols else BaseRate()


def _cv(train: pd.DataFrame, cols: list[str], trees: int, seed: int) -> dict:
    p, m, idx = [], [], []
    for tr, va in FO.folds(train):
        model = _model(cols, trees, seed).fit(train.iloc[tr])
        part = train.iloc[va]
        p.append(model.predict_proba(part)); m.append(model.predict_margin(part)); idx.append(va)
    part = train.iloc[np.concatenate(idx)]
    return FO.metrics(part["home_win"].to_numpy(), np.concatenate(p),
                      part["margin"].to_numpy(float), np.concatenate(m))


def test_metrics(test: pd.DataFrame, p: np.ndarray, margin_hat: np.ndarray) -> dict:
    y = test["home_win"].to_numpy()
    out = FO.metrics(y, p, test["margin"].to_numpy(float), margin_hat)
    row = {"test_log_loss": out["log_loss"], "test_brier": float(np.mean((p - y) ** 2)),
           "test_margin_mae": out["margin_mae"], "test_accuracy": out["accuracy"]}
    for s, label in SEASON_LABEL.items():
        mask = (test["season"] == s).to_numpy()
        row[f"acc_{label}"] = float(np.mean((p[mask] >= 0.5) == (y[mask] > 0.5)))
    priced = test["close_prob"].notna().to_numpy()
    row["close_subset_log_loss"] = FO.metrics(y[priced], p[priced])["log_loss"]
    row["closing_line_log_loss"] = FO.metrics(y[priced], test["close_prob"].to_numpy()[priced])["log_loss"]
    row["close_subset_games"] = int(priced.sum())
    return row


def score(spec: dict) -> dict:
    """Fit and score one model. `spec` carries id, cols, trees and labels."""
    train, test = load(spec["frame"])
    cols, trees, seed = spec["cols"], spec["trees"], spec.get("seed", FO.SEED)
    row = {k: v for k, v in spec.items() if k not in ("frame", "cols")}
    row.update(n_features=len(cols), features=" ".join(cols), target="margin")
    fit = train
    if spec.get("drop_season"):
        fit = train[train["season"] != spec["drop_season"]].reset_index(drop=True)
        row["train_seasons"] = " ".join(str(s) for s in FO.TRAIN if s != spec["drop_season"])
    else:
        row["train_seasons"] = " ".join(str(s) for s in FO.TRAIN)
        cv = _cv(train, cols, trees, seed)
        row.update(cv_log_loss=cv["log_loss"], cv_accuracy=cv["accuracy"], cv_margin_mae=cv["margin_mae"])
    model = _model(cols, trees, seed).fit(fit)
    p = model.predict_proba(test)
    row.update(test_metrics(test, p, model.predict_margin(test)))
    row["_p"] = np.asarray(p, dtype=np.float32)
    return row


def elo_line(fit: pd.DataFrame) -> tuple[float, float]:
    """Elo's margin forecast: a straight line on the rating difference."""
    b, a = np.polyfit(fit["elo_diff"].to_numpy(float), fit["margin"].to_numpy(float), 1)
    return float(a), float(b)


def score_residual(spec: dict) -> dict:
    """Bonus round: how well a feature set predicts Elo's error
    (actual margin minus Elo's forecast margin)."""
    train, test = load(spec["frame"])
    cols, trees = spec["cols"], spec["trees"]

    def run(fit, held):
        a, b = elo_line(fit)
        y_fit = fit["margin"].to_numpy(float) - (a + b * fit["elo_diff"].to_numpy(float))
        y = held["margin"].to_numpy(float) - (a + b * held["elo_diff"].to_numpy(float))
        rf = RandomForestRegressor(n_estimators=trees, min_samples_leaf=FO.MIN_LEAF,
                                   max_features=FO.MAX_FEATURES, random_state=FO.SEED)
        return y, rf.fit(fit[cols], y_fit).predict(held[cols])

    ys, hats = zip(*[run(train.iloc[tr], train.iloc[va]) for tr, va in FO.folds(train)])
    y_cv, hat_cv = np.concatenate(ys), np.concatenate(hats)
    y_te, hat_te = run(train, test)
    row = {k: v for k, v in spec.items() if k not in ("frame", "cols")}
    row.update(n_features=len(cols), features=" ".join(cols), target="elo_error",
               train_seasons=" ".join(map(str, FO.TRAIN)),
               cv_r2=float(1 - np.sum((y_cv - hat_cv) ** 2) / np.sum(y_cv ** 2)),
               test_r2=float(1 - np.sum((y_te - hat_te) ** 2) / np.sum(y_te ** 2)),
               cv_resid_mae=float(np.mean(np.abs(y_cv - hat_cv))),
               cv_resid_mae_elo=float(np.mean(np.abs(y_cv))),
               test_resid_mae=float(np.mean(np.abs(y_te - hat_te))),
               test_resid_mae_elo=float(np.mean(np.abs(y_te))))
    return row


# --------------------------------------------------------------------------
# results log
# --------------------------------------------------------------------------
class Store:
    """Append-only log of finished models plus their test probabilities."""

    def __init__(self, cache: Path):
        self.dir = cache / "tournament"
        (self.dir / "probs").mkdir(parents=True, exist_ok=True)
        self.log = self.dir / "results.jsonl"

    def rows(self) -> list[dict]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines() if line.strip()]

    def done(self) -> set[str]:
        return {r["id"] for r in self.rows()}

    def add(self, rows: list[dict]) -> None:
        probs = {r["id"]: r.pop("_p") for r in rows if "_p" in r}
        if probs:
            ids = list(probs)
            np.savez_compressed(self.dir / "probs" / f"{int(time.time() * 1000)}.npz",
                                ids=np.array(ids), p=np.stack([probs[i] for i in ids]))
        with self.log.open("a") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    def probs(self) -> dict[str, np.ndarray]:
        out = {}
        for f in sorted((self.dir / "probs").glob("*.npz")):
            z = np.load(f)
            out.update(zip(z["ids"].tolist(), z["p"]))
        return out


def run_specs(store: Store, specs: list[dict], jobs: int, fn=score) -> None:
    done = store.done()
    todo = [s for s in specs if s["id"] not in done]
    print(f"{len(specs)} models, {len(todo)} to run", flush=True)
    t0 = time.time()
    for i in range(0, len(todo), CHUNK):
        rows = Parallel(n_jobs=jobs)(delayed(fn)(s) for s in todo[i:i + CHUNK])
        store.add(rows)
        print(f"  {min(i + CHUNK, len(todo))}/{len(todo)}  {(time.time() - t0) / 60:.1f} min", flush=True)


# --------------------------------------------------------------------------
# phases
# --------------------------------------------------------------------------
def spec(frame: Path, id_: str, phase: str, cols: list[str], trees: int, **extra) -> dict:
    return {"id": id_, "phase": phase, "frame": str(frame), "cols": list(cols), "trees": trees, **extra}


def baseline_specs(frame: Path) -> list[dict]:
    return [spec(frame, "p0/all_in", "0 baseline", FO.ALL_F, FULL, label="all in (157)"),
            spec(frame, "p0/elo_only", "0 baseline", FO.ELO_F, FULL, label="Elo only"),
            spec(frame, "p0/all_in_light", "0 baseline", FO.ALL_F, LIGHT, label="all in (157), light"),
            spec(frame, "p0/elo_only_light", "0 baseline", FO.ELO_F, LIGHT, label="Elo only, light")]


def playoff_specs(frame: Path) -> list[dict]:
    fam, out = families(), []
    for name in FAMILY_ORDER:
        rest = [c for c in FO.ALL_F if c not in fam[name]]
        for variant, cols in variants(name).items():
            contexts = {"alone": cols, "swapped into all-in": rest + cols}
            if name != "elo":
                contexts["with Elo"] = list(FO.ELO_F) + cols
            for context, use in contexts.items():
                out.append(spec(frame, f"p1/{name}/{variant}/{context}", "1 playoff", use, LIGHT,
                                family=name, variant=variant, context=context,
                                variant_features=len(cols)))
    return out


def champions(rows: list[dict]) -> dict:
    """Per family, the variant with the lowest cross-validated log loss
    averaged over the contexts it was scored in. Test numbers play no part."""
    table = pd.DataFrame([r for r in rows if r["phase"] == "1 playoff"])
    out = {}
    for name in FAMILY_ORDER:
        mean = (table[table["family"] == name].groupby("variant")["cv_log_loss"].mean().sort_values())
        best, second = mean.index[0], mean.index[1]
        within = [v for v in mean.index if mean[v] - mean[best] <= TOSS_UP]
        out[name] = {"variant": best, "features": variants(name)[best],
                     "mean_cv_log_loss": float(mean[best]), "runner_up": second,
                     "runner_up_mean_cv_log_loss": float(mean[second]),
                     "toss_up": bool(mean[second] - mean[best] <= TOSS_UP),
                     "variants_within_noise": len(within), "variants_tested": int(len(mean))}
    return out


def grid_specs(frame: Path, champs: dict, trees: int = LIGHT, phase: str = "2 grid",
               prefix: str = "p2", **extra) -> list[dict]:
    out = []
    for combo in combos(FAMILY_ORDER):
        cols = [c for f in combo for c in champs[f]["features"]]
        out.append(spec(frame, f"{prefix}/{'+'.join(combo) or 'none'}", phase, cols, trees,
                        families="+".join(combo), n_families=len(combo),
                        has_elo="elo" in combo, **extra))
    return out


def refit_specs(frame: Path, rows: list[dict], champs: dict) -> list[dict]:
    grid = sorted([r for r in rows if r["phase"] == "2 grid"], key=lambda r: r["cv_log_loss"])
    keep = [r["families"] for r in grid[:TOP_REFIT]]
    no_elo = [r["families"] for r in grid if not r["has_elo"]][:5]
    return [s | {"id": s["id"].replace("p2/", "p2full/"), "phase": "2 refit", "trees": FULL}
            for s in grid_specs(frame, champs) if s["families"] in set(keep + no_elo)]


def residual_specs(frame: Path, champs: dict) -> list[dict]:
    fam, out = families(), []
    for name in FAMILY_ORDER:
        out.append(spec(frame, f"p3r/{name}/full", "3 elo error", fam[name], FULL,
                        family=name, variant="full"))
        if champs[name]["variant"] != "full":
            out.append(spec(frame, f"p3r/{name}/champion", "3 elo error", champs[name]["features"],
                            FULL, family=name, variant=champs[name]["variant"]))
    out.append(spec(frame, "p3r/all_in", "3 elo error", FO.ALL_F, FULL, family="all in", variant="full"))
    out.append(spec(frame, "p3r/all_but_elo", "3 elo error",
                    [c for c in FO.ALL_F if c not in fam["elo"]], FULL,
                    family="all but Elo", variant="full"))
    return out


def noise_specs(frame: Path) -> list[dict]:
    return [spec(frame, f"p3n/seed{s}", "3 noise floor",
                 FO.ALL_F + [f"noise_s{s}_{j}" for j in range(NOISE_COLS)], FULL,
                 seed=FO.SEED + s, label=f"all in + {NOISE_COLS} noise columns, draw {s}")
            for s in range(NOISE_SEEDS)]


def lottery_specs(frame: Path, n: int = LOTTERY_MODELS, seed: int = 77) -> list[dict]:
    rng, out = np.random.default_rng(seed), []
    for i in range(n):
        share = rng.uniform(0.05, 0.5)
        mask = rng.random(len(FO.ALL_F)) < share
        while mask.sum() < 3:
            mask = rng.random(len(FO.ALL_F)) < share
        out.append(spec(frame, f"p3l/{i:04d}", "3 lottery",
                        [c for c, m in zip(FO.ALL_F, mask) if m], LIGHT))
    return out


def stability_specs(frame: Path, champs: dict) -> list[dict]:
    return [s for year in FO.TRAIN
            for s in grid_specs(frame, champs, phase="3 stability", prefix=f"p3s/{year}",
                                drop_season=year)]


def seed_specs(frame: Path, rows: list[dict], champs: dict) -> list[dict]:
    full = sorted([r for r in rows if r["phase"] == "2 refit"], key=lambda r: r["cv_log_loss"])
    picks = {r["families"] for r in full[:5]}
    picks |= {next(r["families"] for r in full if not r["has_elo"]), "elo"}
    sets = {s["families"]: s["cols"] for s in grid_specs(frame, champs)}
    out = [spec(frame, f"p3x/{f}/seed{k}", "3 seed spread", sets[f], FULL, families=f,
                has_elo="elo" in f.split("+"), n_families=len(f.split("+")), seed=FO.SEED + 100 + k)
           for f in sorted(picks) for k in range(5)]
    out += [spec(frame, f"p3x/all_in_157/seed{k}", "3 seed spread", FO.ALL_F, FULL,
                 label="all in (157)", seed=FO.SEED + 100 + k) for k in range(5)]
    return out


COLUMNS = {
    "id": "Unique model id; the prefix is the phase.",
    "phase": "Which experiment the model belongs to.",
    "family": "Phase 1 and the Elo-error round: the family under test.",
    "variant": "Phase 1: the version of that family.",
    "context": "Phase 1: alone, with Elo (raw home and away Elo added), or swapped into all-in in place of the full family.",
    "variant_features": "Phase 1: number of columns in the variant itself.",
    "families": "Phase 2 and later: the families in the model, joined by +. 'none' is the no-feature base rate.",
    "n_families": "Number of families in the model.",
    "has_elo": "Whether the Elo family is in the model.",
    "label": "Free-text name for one-off models.",
    "n_features": "Number of input columns.",
    "trees": "Trees in the forest (100 = light, 500 = full size).",
    "seed": "Forest seed when it is not the default.",
    "drop_season": "Stability round: the training season left out (end year).",
    "train_seasons": "Seasons the scored model was fitted on (end years).",
    "target": "margin (the usual model) or elo_error (actual margin minus Elo's forecast).",
    "cv_log_loss": "SELECTION. Cross-validated log loss inside the training seasons (forward-chained folds). The only number used to choose champions and rank models.",
    "cv_accuracy": "Cross-validated accuracy. Not used to choose.",
    "cv_margin_mae": "Cross-validated mean absolute error of the margin, points. Not used to choose.",
    "test_log_loss": "REPORT ONLY. Log loss on the 1,511 test games.",
    "test_brier": "REPORT ONLY. Brier score on the test games.",
    "test_margin_mae": "REPORT ONLY. Mean absolute margin error on the test games, points.",
    "test_accuracy": "REPORT ONLY. Accuracy on all test games.",
    "acc_2025_26": "REPORT ONLY. Accuracy on the 1,230 games of 2025-26.",
    "acc_2026_27": "REPORT ONLY. Accuracy on the 281 games of 2026-27.",
    "close_subset_log_loss": "REPORT ONLY. The model's log loss on the test games that have a closing line.",
    "closing_line_log_loss": "The closing line's own log loss on those games (no vig). Never a feature.",
    "close_subset_games": "Number of test games with a closing line.",
    "cv_r2": "Elo-error round: share of Elo's squared error explained, cross-validated.",
    "test_r2": "Elo-error round: the same on the test games.",
    "cv_resid_mae": "Elo-error round: mean absolute error left after the model, cross-validated.",
    "cv_resid_mae_elo": "Elo-error round: Elo's own mean absolute error on the same games.",
    "test_resid_mae": "Elo-error round: error left after the model, test games.",
    "test_resid_mae_elo": "Elo-error round: Elo's own error, test games.",
    "features": "The input columns, space separated.",
}


def export(store: Store, out: Path) -> pd.DataFrame:
    table = pd.DataFrame(store.rows())
    table = table[[c for c in COLUMNS if c in table.columns]]
    table.to_csv(out / "tournament_results.csv", index=False)
    lines = ["# Columns of tournament_results.csv", "",
             "One row per model fitted in round 2. Columns marked SELECTION were used to choose;",
             "columns marked REPORT ONLY were never used to choose anything.", "",
             "| Column | Meaning |", "|---|---|"]
    lines += [f"| `{c}` | {COLUMNS[c]} |" for c in table.columns]
    (out / "tournament_columns.md").write_text("\n".join(lines) + "\n")
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase")
    parser.add_argument("--cache", type=Path, default=data.CACHE)
    parser.add_argument("--out", type=Path, default=data.ARTIFACTS)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    store, frame = Store(args.cache), frame_path(args.cache)
    champ_path = args.out / "tournament_champions.json"
    champs = json.loads(champ_path.read_text()) if champ_path.exists() else None

    if args.phase == "prepare":
        print(prepare(args.cache))
        (args.out / "feature_families.json").write_text(json.dumps(
            {"families": {k: {"label": FAMILY_LABEL[k], "count": len(v), "features": v}
                          for k, v in families().items()},
             "feature_to_family": {c: k for k, v in families().items() for c in v}}, indent=1))
    elif args.phase == "baseline":
        run_specs(store, baseline_specs(frame), args.jobs)
    elif args.phase == "playoff":
        run_specs(store, playoff_specs(frame), args.jobs)
        champ_path.write_text(json.dumps(champions(store.rows()), indent=1))
    elif args.phase == "grid":
        run_specs(store, grid_specs(frame, champs), args.jobs)
    elif args.phase == "refit":
        run_specs(store, refit_specs(frame, store.rows(), champs), args.jobs)
    elif args.phase == "residual":
        run_specs(store, residual_specs(frame, champs), args.jobs, fn=score_residual)
    elif args.phase == "noise":
        run_specs(store, noise_specs(frame), args.jobs)
    elif args.phase == "lottery":
        run_specs(store, lottery_specs(frame), args.jobs)
    elif args.phase == "stability":
        run_specs(store, stability_specs(frame, champs), args.jobs)
    elif args.phase == "seeds":
        run_specs(store, seed_specs(frame, store.rows(), champs), args.jobs)
    elif args.phase != "export":
        parser.error(f"unknown phase {args.phase}")
    table = export(store, args.out)
    print(f"{len(table)} rows in tournament_results.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

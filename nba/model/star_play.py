"""Round 5: will the star play tonight?

Three versions of one model, so the worth of each kind of input shows:

* **report only**  tonight's status in the last report before the cut-off,
* **history only** every input except tonight's report (could run the day before),
* **full**         everything.

Two additions of mine sit beside them: **day before** (history plus the
report published the previous day) and **full plus the team label** (the
30-level team as an arm, to see whether it overfits).

Each is fitted as a logistic regression and as gradient boosting, pooled
over ranks 1 to 3 with rank as an input, and again on the top player's
rows alone and the second player's alone. Every prediction comes from a
weekly walk-forward loop: a week is predicted by a model fitted on the
labelled rows of EARLIER weeks only (``walk_forward`` below, the same
rule as ``playmodel.walk_forward``).

The learner of each version is chosen by walk-forward log loss on the
training seasons (2022-23 to 2024-25). The test seasons choose nothing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data
from . import star_inputs as SI

KINDS = ("logistic", "boosting")
TRAIN_SEASONS = [2023, 2024, 2025]          # scored walk-forward, used to choose
TEST_SEASONS = [2026, 2027]
WARMUP_SEASON = 2022                         # fitted on, never scored
SCOPES = {"pooled": (1, 2, 3), "top": (1,), "second": (2,), "third": (3,)}
EPS = 1e-6
BOOT = 2000
VERSION_LABEL = {"report": "Report only", "history": "History only", "full": "Full",
                 "day_before": "Day before", "full_team": "Full + team label"}
STATUS_LABEL = {"Out": "Out", "Doubtful": "Doubtful", "Questionable": "Questionable",
                "Probable": "Probable", "Available": "Available", "None": "Not listed"}
STATUS_ORDER = ["Out", "Doubtful", "Questionable", "Probable", "Available", "None"]
N_TEAMS = len(data.ARENAS)


def version_columns(version: str) -> list[str]:
    if version == "report":
        return list(SI.STATUS_ONLY)
    if version == "history":
        return list(SI.HISTORY_INPUTS)
    if version == "day_before":
        return list(SI.HISTORY_INPUTS) + list(SI.PREVIOUS_DAY)
    if version in ("full", "full_team"):
        return list(SI.ALL_INPUTS)
    raise KeyError(version)


def design(x: pd.DataFrame, cols: list[str], team: bool = False) -> np.ndarray:
    """The inputs as a float matrix; with `team`, 30 team columns are added."""
    m = x[cols].to_numpy(float)
    if team:
        code = x[SI.TEAM_LABEL].to_numpy(int)
        m = np.hstack([m, np.eye(N_TEAMS)[code]])
    return m


class Boosting:
    """Gradient boosting that tolerates an input with no value yet. Early
    in the walk-forward some inputs are blank on every training row (the
    two-season counts, the 65-game rule before it existed); such a column
    is held at zero for that fit, which makes it a constant the trees
    cannot split on."""

    def __init__(self, **settings):
        self.model = HistGradientBoostingClassifier(**settings)
        self.dead = None

    def _clean(self, x: np.ndarray) -> np.ndarray:
        if self.dead.any():
            x = x.copy()
            x[:, self.dead] = 0.0
        return x

    def fit(self, x: np.ndarray, y: np.ndarray) -> "Boosting":
        self.dead = np.isnan(x).all(axis=0)
        self.model.fit(self._clean(x), y)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self._clean(x))


def make_model(kind: str):
    if kind == "logistic":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                             StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    if kind == "boosting":
        return Boosting(max_iter=150, learning_rate=0.06, max_leaf_nodes=8, min_samples_leaf=40,
                        l2_regularization=1.0, random_state=0)
    raise ValueError(kind)


def walk_forward(x: np.ndarray, y: np.ndarray, week: np.ndarray, predict_weeks, factory,
                 usable: np.ndarray | None = None, on_fit=None) -> np.ndarray:
    """For each week in `predict_weeks`: fit on the labelled rows of
    earlier weeks (those marked `usable`) and predict that week's rows.
    A week with too little behind it to fit a model is left blank."""
    out = np.full(len(x), np.nan)
    ok = ~np.isnan(y) if usable is None else (~np.isnan(y) & usable)
    for w in sorted(predict_weeks):
        train = (week < w) & ok
        test = week == w
        if not test.any() or train.sum() < 50 or len(np.unique(y[train])) < 2:
            continue
        model = factory().fit(x[train], y[train])
        if on_fit is not None:
            on_fit(w, week[train].max(), int(train.sum()))
        out[test] = model.predict_proba(x[test])[:, 1]
    return out


# --------------------------------------------------------------------------
# the runs
# --------------------------------------------------------------------------
def specs(count_study: bool = True) -> list[dict]:
    """Every walk-forward run: versions x learners x scopes, plus the
    injury-report count study (history model with one count at a time)."""
    out = []
    for version in ("report", "history", "full", "day_before", "full_team"):
        scopes = ("pooled", "top", "second", "third") if version in ("report", "history", "full") else ("pooled",)
        for kind in KINDS:
            for scope in scopes:
                out.append({"id": f"{version}/{kind}/{scope}", "version": version, "kind": kind,
                            "scope": scope, "cols": version_columns(version), "team": version == "full_team"})
    if count_study:
        rest = [c for c in SI.HISTORY_INPUTS if c not in SI.COUNT_VARIANTS]
        out.append({"id": "counts/none", "version": "counts", "kind": "boosting", "scope": "pooled",
                    "cols": rest, "team": False, "count": "none"})
        for c in SI.COUNT_VARIANTS:
            out.append({"id": f"counts/{c}", "version": "counts", "kind": "boosting", "scope": "pooled",
                        "cols": rest + [c], "team": False, "count": c})
    return out


def run_spec(spec: dict, table: str, out_dir: str, first_predicted: int = min(TRAIN_SEASONS)) -> str:
    target = Path(out_dir) / (spec["id"].replace("/", "__") + ".parquet")
    if target.exists():
        return spec["id"]
    x = pd.read_parquet(table)
    rows = x["rank"].isin(SCOPES[spec["scope"]]).to_numpy()
    xm = design(x, spec["cols"], spec.get("team", False))
    y, week = x["played"].to_numpy(float), x["week"].to_numpy()
    weeks = np.unique(week[rows & (x["season"] >= first_predicted).to_numpy()])
    p = walk_forward(xm, y, week, weeks, lambda: make_model(spec["kind"]), usable=rows)
    p[~rows] = np.nan
    pd.DataFrame({"row": np.flatnonzero(rows), "p": p[rows]}).to_parquet(target, index=False)
    return spec["id"]


def load_predictions(out_dir: Path, n: int, ids: list[str]) -> dict[str, np.ndarray]:
    got = {}
    for id_ in ids:
        f = Path(out_dir) / (id_.replace("/", "__") + ".parquet")
        if not f.exists():
            continue
        part = pd.read_parquet(f)
        p = np.full(n, np.nan)
        p[part["row"].to_numpy()] = part["p"].to_numpy()
        got[id_] = p
    return got


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))) if len(y) else np.nan


def score(y: np.ndarray, p: np.ndarray) -> dict:
    return {"n": int(len(y)), "play_rate": float(y.mean()) if len(y) else np.nan,
            "log_loss": log_loss(y, p), "brier": float(np.mean((p - y) ** 2)) if len(y) else np.nan,
            "accuracy": float(np.mean((p >= 0.5) == (y > 0.5))) if len(y) else np.nan}


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return [{"bucket": f"{edges[b]:.1f} to {edges[b + 1]:.1f}", "n": int((which == b).sum()),
             "predicted": float(p[which == b].mean()), "actual": float(y[which == b].mean())}
            for b in range(bins) if (which == b).any()]


def paired_bootstrap(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, seed: int = 1) -> tuple[float, float]:
    """Log loss of a minus log loss of b on the same rows: (difference, standard error)."""
    def ll(p):
        p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    d = ll(pa) - ll(pb)
    if not len(d):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(BOOT, len(d)))].mean(axis=1)
    return float(d.mean()), float(means.std())


def choose_learners(x: pd.DataFrame, preds: dict[str, np.ndarray], versions, scope: str = "pooled") -> dict:
    """Per version, the learner with the lower walk-forward log loss on
    the training seasons. Test rows play no part."""
    rows = (x["season"].isin(TRAIN_SEASONS) & x["played"].notna()).to_numpy()
    y = x["played"].to_numpy(float)
    out = {}
    for v in versions:
        table = {}
        for kind in KINDS:
            p = preds.get(f"{v}/{kind}/{scope}")
            if p is None:
                continue
            ok = rows & ~np.isnan(p)
            table[kind] = log_loss(y[ok], p[ok])
        if table:
            out[v] = {"kind": min(table, key=table.get), "validation": table}
    return out


def test_rows(x: pd.DataFrame, games: set[int]) -> np.ndarray:
    """The star rows of the fixed test games that have a label."""
    return (x["game_id"].isin(games) & x["played"].notna()).to_numpy()


# --------------------------------------------------------------------------
# importance
# --------------------------------------------------------------------------
def fit_final(x: pd.DataFrame, cols: list[str], kind: str, upto_season: int = max(TRAIN_SEASONS)):
    """One model on every labelled row through the last training season
    (for the importance charts; the scores come from the walk-forward)."""
    rows = ((x["season"] <= upto_season) & x["played"].notna()).to_numpy()
    return make_model(kind).fit(design(x, cols)[rows], x["played"].to_numpy(float)[rows])


def shuffle_importance(model, xm: np.ndarray, y: np.ndarray, cols: list[str], groups: dict[str, list[str]],
                       repeats: int = 10, seed: int = 0) -> tuple[dict, dict]:
    """Rise in log loss when one input (then one whole group) is shuffled
    among the rows, averaged over `repeats` shuffles."""
    rng = np.random.default_rng(seed)
    base = log_loss(y, model.predict_proba(xm)[:, 1])
    pos = {c: i for i, c in enumerate(cols)}

    def rise(idx: list[int]) -> float:
        total = 0.0
        for _ in range(repeats):
            shuffled = xm.copy()
            order = rng.permutation(len(xm))
            shuffled[:, idx] = xm[order][:, idx]
            total += log_loss(y, model.predict_proba(shuffled)[:, 1]) - base
        return total / repeats

    by_feature = {c: rise([pos[c]]) for c in cols}
    by_group = {g: rise([pos[c] for c in members if c in pos]) for g, members in groups.items()
                if any(c in pos for c in members)}
    return by_feature, by_group


def shap_importance(model, xm: np.ndarray, cols: list[str], groups: dict[str, list[str]]) -> tuple[dict, dict]:
    """Mean absolute SHAP value per input, and per group (the group's
    values are summed row by row before the absolute value is taken)."""
    import shap
    values = shap.TreeExplainer(model.model).shap_values(model._clean(xm))
    values = values[1] if isinstance(values, list) else values
    if values.ndim == 3:
        values = values[:, :, -1]
    pos = {c: i for i, c in enumerate(cols)}
    by_feature = {c: float(np.abs(values[:, pos[c]]).mean()) for c in cols}
    by_group = {g: float(np.abs(values[:, [pos[c] for c in members if c in pos]].sum(axis=1)).mean())
                for g, members in groups.items() if any(c in pos for c in members)}
    return by_feature, by_group

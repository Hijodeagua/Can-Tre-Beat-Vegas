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
                 "day_before": "Day before", "full_team": "Full + team label",
                 "tonight": "Tonight's report, every detail"}
MAIN = ("report", "history", "full")
FRINGE_MINUTES = 20.0                        # under this over his last ten games: not a regular
AWAY_GAMES = 3                               # team games in a row he has already missed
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
    if version == "tonight":
        return list(SI.GROUPS["tonight"])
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
    for version in ("report", "history", "full", "day_before", "full_team", "tonight"):
        scopes = ("pooled", "top", "second", "third") if version in MAIN else ("pooled",)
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


def clustered(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, cluster: np.ndarray, seed: int = 1) -> tuple[float, float]:
    """Log loss of a minus log loss of b, with a standard error from
    resampling whole players: one player's games are not independent
    (a long absence is the same fact fifty times)."""
    def ll(p):
        p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    d = ll(pa) - ll(pb)
    if not len(d):
        return np.nan, np.nan
    codes, _ = pd.factorize(cluster)
    total, count = np.bincount(codes, weights=d), np.bincount(codes).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(total), size=(BOOT, len(total)))
    return float(d.mean()), float((total[pick].sum(axis=1) / count[pick].sum(axis=1)).std())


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


# --------------------------------------------------------------------------
# everything the report says about the play model
# --------------------------------------------------------------------------
RANK_NAME = {"top": "Top player", "second": "Second player", "third": "Third player", "pooled": "All three"}


def chosen(x: pd.DataFrame, preds: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict]:
    """The pooled model of each version, on the learner the training
    seasons prefer: ({version: chances}, the choices)."""
    versions = [v for v in VERSION_LABEL if any(k.startswith(f"{v}/") for k in preds)]
    choice = choose_learners(x, preds, versions)
    return {v: preds[f"{v}/{c['kind']}/pooled"] for v, c in choice.items()}, choice


def analyse(x: pd.DataFrame, preds: dict[str, np.ndarray], games: set[int]) -> dict:
    """Scores of every version on the test games (and, walk-forward, on
    the training seasons): by rank, pooled against rank-specific, by
    tonight's status, calibration, the team-label arm and the count study."""
    y = x["played"].to_numpy(float)
    who = x["athlete_id"].to_numpy()
    rank = x["rank"].to_numpy()
    test = test_rows(x, games)
    train = (x["season"].isin(TRAIN_SEASONS) & x["played"].notna()).to_numpy()
    p, choice = chosen(x, preds)
    rank_rows = {"top": rank == 1, "second": rank == 2, "third": rank == 3, "pooled": rank <= 3}
    out: dict = {"choice": choice, "test_rows": int(test.sum()), "train_rows": int(train.sum()),
                 "test_games": int(x.loc[test, "game_id"].nunique()),
                 "weekly_fits": int(x.loc[x["season"] >= min(TRAIN_SEASONS), "week"].nunique())}

    # 1. each version, by whose rows are scored; pooled model against the rank's own model
    scores, pooling = [], []
    for v in p:
        for scope, rows in rank_rows.items():
            for part, mask in (("test", test), ("training seasons", train)):
                m = mask & rows & ~np.isnan(p[v])
                scores.append({"version": v, "label": VERSION_LABEL[v], "model": "pooled", "rows": RANK_NAME[scope],
                               "part": part, "learner": choice[v]["kind"], **score(y[m], p[v][m])})
            if v not in MAIN or scope == "pooled":
                continue
            own = choose_learners(x, preds, [v], scope).get(v)
            if own is None:                       # the side run fits pooled models only
                continue
            q = preds[f"{v}/{own['kind']}/{scope}"]
            for part, mask in (("test", test), ("training seasons", train)):
                m = mask & rows & ~np.isnan(q) & ~np.isnan(p[v])
                scores.append({"version": v, "label": VERSION_LABEL[v], "model": "rank-specific", "rows": RANK_NAME[scope],
                               "part": part, "learner": own["kind"], **score(y[m], q[m])})
                d, se = clustered(y[m], p[v][m], q[m], who[m])
                pooling.append({"version": v, "rows": RANK_NAME[scope], "part": part, "n": int(m.sum()),
                                "pooled": log_loss(y[m], p[v][m]), "rank_specific": log_loss(y[m], q[m]),
                                "pooled_minus_specific": d, "se": se})
    out["scores"], out["pooling"] = scores, pooling

    # 2. calibration of the three versions, top and second player and all three
    out["calibration"] = {v: {RANK_NAME[scope]: calibration(y[test & rows], p[v][test & rows])
                              for scope, rows in rank_rows.items()} for v in MAIN if v in p}

    # 3. by tonight's status
    status = x["status"].to_numpy()
    by_status, on_status = [], []
    for st in STATUS_ORDER:
        for part, mask in (("test", test), ("training seasons", train)):
            m = mask & (status == st)
            if not m.any():
                continue
            row = {"status": STATUS_LABEL[st], "part": part, "n": int(m.sum()), "play_rate": float(y[m].mean())}
            for v in p:
                row[f"log_loss_{v}"] = log_loss(y[m], p[v][m])
                row[f"brier_{v}"] = float(np.mean((p[v][m] - y[m]) ** 2))
                row[f"mean_chance_{v}"] = float(p[v][m].mean())
            by_status.append(row)
            for a, b in (("full", "report"), ("full", "tonight"), ("history", "report"), ("full", "history"),
                         ("tonight", "report"), ("day_before", "history")):
                if a in p and b in p:
                    d, se = clustered(y[m], p[a][m], p[b][m], who[m])
                    on_status.append({"status": STATUS_LABEL[st], "part": part, "n": int(m.sum()), "a": a, "b": b,
                                      "a_minus_b": d, "se": se})
    out["by_status"], out["status_differences"] = by_status, on_status

    # 3b. who sits without being listed: regulars, fringe players, players already out for a while
    listed_none = status == "None"
    fringe = (x["mpg10"].fillna(0.0) < FRINGE_MINUTES).to_numpy()
    away = (x["missed_row"].fillna(0.0) >= AWAY_GAMES).to_numpy()
    cells = [("Regular, playing lately", ~fringe & ~away), ("Regular, out for 3+ games", ~fringe & away),
             ("Under 20 minutes a game, playing lately", fringe & ~away),
             ("Under 20 minutes a game, out for 3+ games", fringe & away)]
    out["not_listed"] = []
    for label, cell in cells:
        m = test & listed_none & cell
        if m.any():
            out["not_listed"].append({"who": label, "n": int(m.sum()), "play_rate": float(y[m].mean()),
                                      "sat": int((1 - y[m]).sum()),
                                      **{f"log_loss_{v}": log_loss(y[m], p[v][m]) for v in p}})
    for part, mask in (("test", test), ("training seasons", train)):
        m = mask & ~fringe
        out.setdefault("regulars", []).append(
            {"part": part, "n": int(m.sum()), **{f"log_loss_{v}": log_loss(y[m], p[v][m]) for v in p},
             "full_minus_report": clustered(y[m], p["full"][m], p["report"][m], who[m])})

    # 4. version against version on all rows
    versus = []
    for a, b in (("full", "report"), ("history", "report"), ("full", "history"), ("full", "tonight"),
                 ("day_before", "history"), ("full_team", "full")):
        if a in p and b in p:
            for scope, rows in rank_rows.items():
                for part, mask in (("test", test), ("training seasons", train)):
                    m = mask & rows
                    d, se = clustered(y[m], p[a][m], p[b][m], who[m])
                    versus.append({"a": a, "b": b, "rows": RANK_NAME[scope], "part": part, "n": int(m.sum()),
                                   "a_minus_b": d, "se": se})
    out["versus"] = versus

    # 5. the injury-report count study: the history model with no count, then one count at a time
    none = preds.get("counts/none")
    if none is not None:
        counts = []
        for c in SI.COUNT_VARIANTS:
            q = preds.get(f"counts/{c}")
            if q is None:
                continue
            row = {"count": c, "label": SI.LABELS[c]}
            for part, mask in (("test", test), ("train", train), ("all", test | train)):
                d, se = clustered(y[mask], q[mask], none[mask], who[mask])
                row[f"gain_{part}"], row[f"gain_{part}_se"] = -d, se
            counts.append(row)
        full_hist = p.get("history")
        d, se = clustered(y[test | train], full_hist[test | train], none[test | train], who[test | train])
        out["counts"] = {"rows": sorted(counts, key=lambda r: -r["gain_all"]),
                         "no_counts": {"test": log_loss(y[test], none[test]), "train": log_loss(y[train], none[train])},
                         "all_counts_gain": -d, "all_counts_gain_se": se}
    return out


def importance(x: pd.DataFrame, games: set[int], version: str = "full", kind: str = "boosting") -> dict:
    """SHAP and shuffle importance of one version, by input and by group.
    The model is fitted on every labelled row through 2024-25 and
    explained on the test rows."""
    cols = version_columns(version)
    model = fit_final(x, cols, kind)
    rows = test_rows(x, games)
    xm, y = design(x, cols)[rows], x["played"].to_numpy(float)[rows]
    groups = {g: [c for c in members if c in cols] for g, members in SI.GROUPS.items()}
    groups = {g: m for g, m in groups.items() if m}
    by_shuffle, group_shuffle = shuffle_importance(model, xm, y, cols, groups)
    out = {"version": version, "learner": kind, "rows": int(rows.sum()),
           "base_log_loss": log_loss(y, model.predict_proba(xm)[:, 1])}
    if kind == "boosting":
        by_shap, group_shap = shap_importance(model, xm, cols, groups)
    else:
        by_shap, group_shap = {c: np.nan for c in cols}, {g: np.nan for g in groups}
    group_of = {c: g for g, members in SI.GROUPS.items() for c in members}
    out["features"] = sorted(({"input": c, "label": SI.LABELS[c], "group": SI.GROUP_LABEL[group_of[c]],
                               "shap": by_shap[c], "shuffle": by_shuffle[c]} for c in cols),
                             key=lambda r: -(r["shap"] if kind == "boosting" else r["shuffle"]))
    out["groups"] = sorted(({"group": SI.GROUP_LABEL[g], "inputs": len(groups[g]), "shap": group_shap[g],
                             "shuffle": group_shuffle[g]} for g in groups), key=lambda r: -r["shuffle"])
    return out


def team_label_check(x: pd.DataFrame, kind: str = "boosting") -> dict:
    """Does the raw team label overfit? One fit on the seasons through
    2024-25 with and without it: in-sample log loss against the log loss
    on the seasons after."""
    cols = version_columns("full")
    y = x["played"].to_numpy(float)
    fit = ((x["season"] <= max(TRAIN_SEASONS)) & x["played"].notna()).to_numpy()
    later = ((x["season"] > max(TRAIN_SEASONS)) & x["played"].notna()).to_numpy()
    out = {}
    for name, team in (("without", False), ("with", True)):
        xm = design(x, cols, team)
        model = make_model(kind).fit(xm[fit], y[fit])
        out[name] = {"in_sample": log_loss(y[fit], model.predict_proba(xm[fit])[:, 1]),
                     "later_seasons": log_loss(y[later], model.predict_proba(xm[later])[:, 1])}
    return out

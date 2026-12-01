"""The weekly models-check email's soccer importance section must keep
working against whatever the production learner and feature set are.

It broke twice over without anyone noticing until the scheduled job
failed: it imported a constant from a module that no longer re-exported
it, and it refit a learner that cannot take the missing values the
feature set had since gained. Both are exercised here."""

import numpy as np
import pandas as pd

from data_jobs.reports import models_check
from soccer.clubs.model import train


def _history(n=400, seed=0):
    """A toy replay history with every production feature column, some
    of them partly or wholly missing, as the real one has."""
    rng = np.random.default_rng(seed)
    data = {f: rng.normal(size=n) for f in train.FEATURES}
    frame = pd.DataFrame(data)
    frame.loc[frame.index[::3], train.FEATURES[5]] = np.nan     # sparse
    frame[train.FEATURES[-1]] = np.nan                           # no feed yet
    # An outcome the first feature actually explains.
    signal = frame[train.FEATURES[0]] + rng.normal(scale=0.5, size=n)
    frame["outcome"] = np.where(signal > 0.4, "H", np.where(signal < -0.4, "A", "D"))
    frame["date"] = pd.date_range("2024-01-01", periods=n).strftime("%Y-%m-%d")
    return frame


def test_soccer_importances_runs_on_the_production_learner(monkeypatch):
    from common import learners
    from soccer.clubs.daily import state as daily_state

    class _State:
        history = _history()

    monkeypatch.setattr(daily_state, "build_state", lambda: _State())
    # The production learner, just smaller: same pipeline, fewer trees.
    monkeypatch.setattr(train, "make_model", lambda kind=train.LEARNER: learners.make(
        kind, C=train.LOGISTIC_C, **({"n_estimators": 20, "min_samples_leaf": 5}
                                     if kind == "random_forest" else {})))
    monkeypatch.setattr(models_check, "PERM_REPEATS", 2)

    html = models_check.soccer_importances()
    assert "Permutation importance" in html
    # The feature that drives the toy outcome leads the chart.
    assert html.index(train.FEATURES[0]) < html.index("</table>")
    assert learners.describe(train.LEARNER) in html


def test_production_learner_accepts_missing_values():
    """The reason the old logistic refit died: FEATURES has NaNs."""
    frame = _history(n=120)
    model = train.make_model()
    model.fit(frame[train.FEATURES], frame["outcome"])
    assert model.predict_proba(frame[train.FEATURES]).shape == (120, 3)

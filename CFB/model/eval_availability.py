"""
Does the roster tracker improve the college models?

The split is the one in `CFB/model/eval_advanced.py`, cut to the seasons the
tracker covers:

    fit          2014-2022   scored on validation season 2023
    fit          2014-2023   scored on test seasons 2024-2025, and on 2026

FBS-vs-FBS games only: the tracker has nothing on FCS sides. Every window is
also scored on regular-season weeks 1-5 alone, the games shadow mode covers,
and on the rest.

Missing linemen and freshman starters are not tested. Starter lists exist
for parts of 2025 and 2026 only, which is too little to fit and check
anything on. They are tracked, and that is all.

    python -m CFB.model.eval_availability
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from common import signal_eval
from CFB.data.availability import load_tracker
from CFB.model import advanced as adv
from CFB.model.eval_advanced import TEST, VALIDATION, build_table

OUT = Path(__file__).resolve().parent / "artifacts" / "availability_eval.json"
FROM = 2014
SIGNALS = ["fr_class_grade", "fr_touch_share", "fr_touch_quality", "returning_production",
           "stars_out", "star_score_missing", "star_score_available"]

# What shadow mode logs, and when. Both were chosen after every window here had
# been seen, so these numbers are not a clean holdout result.
SHADOW_SIGNALS = ["fr_class_grade"]
SHADOW_WEEKS = (1, 5)         # regular season only

# Tested, not logged: returning production may carry hindsight (docs/ROSTER_TRACKER.md).
PAIR = {"class grade + returning": ["fr_class_grade", "returning_production"]}


def in_shadow_weeks(frame: pd.DataFrame) -> pd.Series:
    """Bowls and playoff games are numbered from week 1 again, so the week
    alone does not say early season."""
    return frame["season_type"].eq("regular") & frame["week"].between(*SHADOW_WEEKS)


def main() -> None:
    table = build_table()
    table = table[(table["season"] >= FROM) & table["fbs_vs_fbs"]].copy()
    table = signal_eval.attach(table, load_tracker(), SIGNALS)
    table["early"] = in_shadow_weeks(table)
    table["later"] = ~table["early"]
    windows = [("validation_2023", (FROM, VALIDATION - 1), (VALIDATION, VALIDATION)),
               ("test_2024_25", (FROM, VALIDATION), TEST), ("live_2026", (FROM, VALIDATION), (2026, 2026))]
    windows += [(f"{label}_{part}", fit, test, part) for label, fit, test in windows for part in ("early", "later")]
    res = signal_eval.compare(table, SIGNALS, {"elo": adv.ELO, "forest": adv.PRODUCTION_FEATURES},
                              windows, combos=PAIR)
    print(res.to_string(index=False))
    tried = f"{len(SIGNALS)} signals and two combinations, each on 2 bases"
    print("tried:", tried)
    OUT.write_text(json.dumps({"fit_from": FROM, "validation": VALIDATION, "test": TEST,
                               "through": str(table["date"].max()), "tried": tried,
                               "signals": json.loads(res.to_json(orient="records"))}, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

"""
Does the roster tracker improve the college models?

The split is the one in `CFB/model/eval_advanced.py`, cut to the seasons the
tracker covers:

    fit          2014-2022   scored on validation season 2023
    fit          2014-2023   scored on test seasons 2024-2025, and on 2026

FBS-vs-FBS games only: the tracker has nothing on FCS sides.

Missing linemen and freshman starters are not tested. Starter lists exist
for parts of 2025 and 2026 only, which is too little to fit and check
anything on. They are tracked, and that is all.

    python -m CFB.model.eval_availability
"""

from __future__ import annotations

import json
from pathlib import Path

from common import signal_eval
from CFB.data.availability import load_tracker
from CFB.model import advanced as adv
from CFB.model.eval_advanced import TEST, VALIDATION, build_table

OUT = Path(__file__).resolve().parent / "artifacts" / "availability_eval.json"
FROM = 2014
SIGNALS = ["fr_class_grade", "fr_touch_share", "fr_touch_quality", "returning_production",
           "stars_out", "star_score_missing", "star_score_available"]

# What shadow mode logs: the two largest forest gains on validation season 2023.
# Chosen after the later windows had been seen, so not a clean holdout result.
SHADOW_SIGNALS = ["fr_class_grade", "returning_production"]
SHADOW_NAME = "class grade + returning"


def main() -> None:
    table = build_table()
    table = table[(table["season"] >= FROM) & table["fbs_vs_fbs"]].copy()
    table = signal_eval.attach(table, load_tracker(), SIGNALS)
    res = signal_eval.compare(
        table, SIGNALS, {"elo": adv.ELO, "forest": adv.PRODUCTION_FEATURES},
        [("validation_2023", (FROM, VALIDATION - 1), (VALIDATION, VALIDATION)),
         ("test_2024_25", (FROM, VALIDATION), TEST), ("live_2026", (FROM, VALIDATION), (2026, 2026))],
        combos={SHADOW_NAME: SHADOW_SIGNALS})
    print(res.to_string(index=False))
    tried = f"{len(SIGNALS)} signals and two combinations, each on 2 bases"
    print("tried:", tried)
    OUT.write_text(json.dumps({"fit_from": FROM, "validation": VALIDATION, "test": TEST,
                               "through": str(table["date"].max()), "tried": tried,
                               "signals": json.loads(res.to_json(orient="records"))}, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

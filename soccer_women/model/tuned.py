"""The Elo config the backtest grid picked (artifacts/tuned_config.json),
falling back to the WomenEloConfig defaults before the first backtest run."""

import json
from pathlib import Path

from soccer_women.model.elo import WomenEloConfig

TUNED_PATH = Path(__file__).resolve().parent / "artifacts" / "tuned_config.json"


def tuned_config() -> WomenEloConfig:
    if not TUNED_PATH.exists():
        return WomenEloConfig()
    p = json.loads(TUNED_PATH.read_text())["params"]
    return WomenEloConfig().with_(**p)

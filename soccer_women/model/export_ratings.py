"""
Export the women's international Elo as a portable JSON snapshot, the
women's twin of soccer/model/export_ratings.py (same payload shape plus
confederation and a provisional flag), for other sites to consume.

Usage:
    python -m soccer_women.model.export_ratings [--min-matches 5] [--out PATH]
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from soccer_women.model.elo import run_history
from soccer_women.model.tuned import tuned_config

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
DEFAULT_OUT = ARTIFACTS / "elo_ratings_women.json"


def export(min_matches: int = 5, out: Path = DEFAULT_OUT) -> Path:
    cfg = tuned_config()
    engine, history, _ = run_history(cfg)
    table = engine.table(min_matches=min_matches)
    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "Can-Tre-Beat-Vegas women's soccer Elo (soccer_women/model/elo.py)",
        "startDate": cfg.start_date,
        "baseRating": cfg.base,
        "homeAdvantage": cfg.home_advantage,
        "minMatches": min_matches,
        "matchesProcessed": int(len(history)),
        "dataThrough": history["date"].max(),
        "ratings": [
            {"team": r["team"], "elo": round(float(r["elo"]), 1), "matches": int(r["matches"]),
             "confederation": r["confederation"], "provisional": bool(r["provisional"])}
            for _, r in table.iterrows()
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-matches", type=int, default=5)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    path = export(args.min_matches, args.out)
    payload = json.loads(path.read_text())
    print(f"Wrote {len(payload['ratings'])} ratings to {path} (data through {payload['dataThrough']})")
    for r in payload["ratings"][:10]:
        print(f"  {r['elo']:>7.1f}  {r['team']}  ({r['matches']} matches)")


if __name__ == "__main__":
    main()

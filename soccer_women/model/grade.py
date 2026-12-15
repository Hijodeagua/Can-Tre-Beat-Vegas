"""
Grade frozen 2027 Women's World Cup forecasts against results.

Every played 2027 finals match is scored with the frozen ratings of each
snapshot taken before the tournament (the same Elo + Poisson/Dixon-Coles
model that produced the frozen group-match odds; knockout matches use the
frozen ratings too). Scores include extra time; a shootout counts as a draw.
Once the final is played, the champion's frozen title probability is added,
next to the market's.

Writes web/public/data/soccer/womens_wc_2027_accuracy.json.

Usage:
    python -m soccer_women.model.grade
"""

import json
import math
from datetime import datetime, timezone

import numpy as np

from soccer_women.model.freeze import load_frozen
from soccer_women.model.goals import wdl
from soccer_women.model.simulate import GROUP_END, OUT as FORECAST, played_results

ACCURACY = FORECAST.parent / "womens_wc_2027_accuracy.json"
OPENER = "2027-06-24"
FINAL_DATE = "2027-07-25"


def grade_snapshot(snap: dict, played: dict) -> dict:
    matches = []
    for (stage, pair), r in sorted(played.items(), key=lambda kv: kv[1]["date"]):
        if stage == "playoff" or r["date"] < OPENER or r["date"] <= snap["data_through"]:
            continue  # never grade a match the snapshot's ratings already saw
        home, away = sorted(pair, key=lambda t: (t != snap["host"], t))
        if home not in snap["elo"] or away not in snap["elo"]:
            continue
        adv = snap["home_advantage"] * ((home == snap["host"]) - (away == snap["host"]))
        p = wdl(snap["goal_model"], [snap["elo"][home] + adv - snap["elo"][away]])[0]
        hs, as_ = r[home], r[away]
        y = 0 if hs > as_ else 1 if hs == as_ else 2
        onehot = np.eye(3)[y]
        matches.append({
            "date": r["date"], "stage": "group" if stage == "group" else "knockout",
            "home": home, "away": away, "score": f"{hs}-{as_}",
            "p_home": round(float(p[0]), 4), "p_draw": round(float(p[1]), 4),
            "p_away": round(float(p[2]), 4),
            "pick_correct": bool(int(np.argmax(p)) == y),
            "log_loss": round(float(-math.log(max(p[y], 1e-12))), 4),
            "brier": round(float(((p - onehot) ** 2).sum()), 4),
        })
    summary = None
    if matches:
        summary = {
            "n": len(matches),
            "pick_rate": round(sum(m["pick_correct"] for m in matches) / len(matches), 4),
            "log_loss": round(float(np.mean([m["log_loss"] for m in matches])), 4),
            "brier": round(float(np.mean([m["brier"] for m in matches])), 4),
            "naive_log_loss": round(math.log(3), 4),
        }
    final = next((r for (st, _), r in played.items() if st == FINAL_DATE), None)
    champion = None
    if final and final["winner"]:
        t = next((x for x in snap["teams"] if x["team"] == final["winner"]), {})
        champion = {"team": final["winner"], "p_champion": t.get("p_champion"),
                    "market_espn": t.get("market_espn"), "market_kalshi": t.get("market_kalshi")}
    return {"label": snap["label"], "frozenAt": snap["frozenAt"],
            "data_through": snap["data_through"], "summary": summary,
            "champion": champion, "matches": matches}


def main() -> None:
    frozen = load_frozen()
    played = played_results()
    out = {
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "played": sum(1 for (st, _), r in played.items() if st != "playoff" and r["date"] >= OPENER),
        "snapshots": [grade_snapshot(s, played) for s in frozen["snapshots"]],
    }
    ACCURACY.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"Graded {out['played']} played matches across {len(out['snapshots'])} snapshot(s) -> {ACCURACY}")


if __name__ == "__main__":
    main()

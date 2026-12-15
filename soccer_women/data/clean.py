"""
Clean the raw women's results into the table the Elo engine reads.

Steps:
1. Apply the alias map (data/aliases.json) to team names in results and
   shootouts, so variant spellings collapse to one team.
2. Apply the known-error fixes from martj42/womens-international-results
   issue #3. Each fix is idempotent: the 15 Dec 2026 pull already carries
   most of them upstream, and the fix only rewrites a row that still needs it.
   Rows in data/manual_results.csv (matches upstream is missing, each with a
   source) are appended first.
3. Drop non-FIFA events (Island Games, Inter Games, CONIFA) and any listed
   forfeit.
4. Infer each team's confederation from the confederation-specific
   tournaments it plays, for debutant seeding and inactivity regression.
5. Write reports/tournaments.txt (tournament value counts with K tier).

Usage:
    python -m soccer_women.data.clean
"""

import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Dict

import pandas as pd

from soccer_women.model.k_tiers import EXCLUDED, tier_for

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
REPORTS = DATA_DIR.parent / "reports"

# Duplicate tournament strings reported in issue #3.
TOURNAMENT_FIXES = {
    "UEFA Women's Nations League": "UEFA Nations League",
    "WAFF Women's Championship": "WAFF Championship",
    "Olympic qualifcation": "Olympic qualification",
    "Olympic Qualification": "Olympic qualification",
}

# (date, home, away) -> column overrides. Issue #3 rows.
ROW_FIXES = [
    # Faroe Islands' 2013 home qualifiers played in Vilnius.
    (("2013-04-04", "Faroe Islands", "Montenegro"), {"neutral": True}),
    (("2013-04-09", "Faroe Islands", "Georgia"), {"neutral": True}),
    # June 2026 friendlies in Antequera, Spain.
    (("2026-06-05", "New Zealand", "Haiti"), {"neutral": True}),
    (("2026-06-08", "Equatorial Guinea", "Haiti"), {"neutral": True}),
    (("2026-06-09", "New Zealand", "Morocco"), {"neutral": True}),
    # Listed as "Ikenne, Senegal".
    (("2026-06-08", "Nigeria", "Senegal"), {"country": "Nigeria", "neutral": False}),
]

# Awarded / forfeited results to drop: (date, home, away). None identified in
# the 15 Dec 2026 pull (no rows with a missing city); add here as found.
FORFEITS: list = []

CONFED_TOURNAMENTS = {
    "UEFA": ["UEFA Euro", "UEFA Euro qualification", "UEFA Nations League",
             "UEFA Olympic Qualifying Tournament", "UEFA Olympic Qualifying play-off",
             "Baltic Cup", "Nordic Championship"],
    "CONMEBOL": ["Copa América", "CONMEBOL Nations League"],
    "AFC": ["AFC Asian Cup", "AFC Asian Cup qualification", "AFC Championship",
            "AFC Olympic Qualifying Tournament", "AFC Olympic qualification",
            "Asian Games", "Southeast Asian Games", "AFF Championship",
            "AFF Women's Cup", "ASEAN Championship", "SAFF Championship",
            "WAFF Championship", "EAFF E-1 Championship", "EAFF Championship",
            "EAFF East Asian Cup", "EAFF E-1 Championship qualification",
            "CAFA Championship", "South Asian Games"],
    "CAF": ["Africa Cup of Nations", "Africa Cup of Nations qualification",
            "African Championship", "African Championship qualification",
            "CAF Olympic Qualifying Tournament", "COSAFA Championship",
            "CECAFA Championship", "WAFU Zone A Cup", "WAFU Zone B Cup",
            "UNIFFAC Cup", "African Games", "UNAF Tournament"],
    "CONCACAF": ["CONCACAF Championship", "CONCACAF Championship qualification",
                 "CONCACAF Gold Cup", "CONCACAF Gold Cup qualification",
                 "CONCACAF Olympic Qualifying Tournament",
                 "CONCACAF Olympic Qualifying Tournament qualification",
                 "CONCACAF Olympic Qualifying play-off",
                 "CONCACAF Pre-Olympic Tournament",
                 "CONCACAF Pre-Olympic Tournament qualification",
                 "Central American and Caribbean Games", "Central American Games",
                 "Windward Islands Tournament"],
    "OFC": ["OFC Championship", "OFC Nations Cup", "OFC Nations Cup qualification",
            "OFC Olympic Qualifying Tournament", "Pacific Games"],
}
_CONFED_OF_TOURNAMENT = {t: c for c, ts in CONFED_TOURNAMENTS.items() for t in ts}


def load_aliases() -> dict:
    return json.loads((DATA_DIR / "aliases.json").read_text())


def canonical(name: str, variants: Dict[str, str]) -> str:
    return variants.get(name, name)


def _apply_aliases(df: pd.DataFrame, cols, variants) -> pd.DataFrame:
    for c in cols:
        df[c] = df[c].map(lambda n: canonical(n, variants))
    return df


def clean_results(raw: pd.DataFrame, variants: Dict[str, str]) -> pd.DataFrame:
    df = raw.copy()
    df["neutral"] = df["neutral"].astype(str).str.upper().eq("TRUE")
    df = _apply_aliases(df, ["home_team", "away_team", "country"], variants)
    df["tournament"] = df["tournament"].replace(TOURNAMENT_FIXES)
    for (date, home, away), fix in ROW_FIXES:
        m = (df["date"] == date) & (df["home_team"] == home) & (df["away_team"] == away)
        for col, val in fix.items():
            df.loc[m, col] = val
    for date, home, away in FORFEITS:
        df = df[~((df["date"] == date) & (df["home_team"] == home) & (df["away_team"] == away))]
    df = df[~df["tournament"].isin(EXCLUDED)]
    df = df.dropna(subset=["home_score", "away_score"])
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df = df.drop_duplicates(subset=["date", "home_team", "away_team"])
    return df.sort_values("date", kind="stable").reset_index(drop=True)


def infer_confederations(df: pd.DataFrame) -> Dict[str, str]:
    """Most frequent confederation-specific tournament per team, counting
    matches since 2006 first (Australia moved OFC -> AFC in 2006), falling
    back to all time."""
    out = {}
    for since in ("2006-01-01", "0000"):
        counts = defaultdict(Counter)
        sub = df[df["date"] >= since]
        for t, h, a in zip(sub["tournament"], sub["home_team"], sub["away_team"]):
            c = _CONFED_OF_TOURNAMENT.get(t)
            if c:
                counts[h][c] += 1
                counts[a][c] += 1
        for team, cnt in counts.items():
            out.setdefault(team, cnt.most_common(1)[0][0])
    return out


@lru_cache(maxsize=1)
def load_clean() -> pd.DataFrame:
    variants = load_aliases()["variants"]
    raw = pd.read_csv(RAW_DIR / "results.csv")
    manual = DATA_DIR / "manual_results.csv"
    if manual.exists():
        # Matches upstream hasn't added yet (the 2026 CONCACAF W Championship
        # knockouts as of the 15 Dec 2026 pull). Upstream wins on a clash:
        # drop_duplicates keeps the first row.
        extra = pd.read_csv(manual).drop(columns=["source"])
        raw = pd.concat([raw, extra], ignore_index=True)
    return clean_results(raw, variants)


@lru_cache(maxsize=1)
def load_shootouts() -> pd.DataFrame:
    variants = load_aliases()["variants"]
    s = pd.read_csv(RAW_DIR / "shootouts.csv")
    return _apply_aliases(s, ["home_team", "away_team", "winner"], variants)


@lru_cache(maxsize=1)
def confederations() -> Dict[str, str]:
    return infer_confederations(load_clean())


def write_tournament_report(df: pd.DataFrame) -> Path:
    REPORTS.mkdir(exist_ok=True)
    vc = df["tournament"].value_counts()
    lines = [f"{n:>6}  {tier_for(t):<13} {t}" for t, n in vc.items()]
    path = REPORTS / "tournaments.txt"
    path.write_text("matches  tier          tournament\n" + "\n".join(lines) + "\n")
    return path


def main() -> None:
    df = load_clean()
    conf = confederations()
    path = write_tournament_report(df)
    print(f"{len(df)} matches {df['date'].min()} .. {df['date'].max()}, "
          f"{df['tournament'].nunique()} tournaments -> {path}")
    print("Confederations inferred:", Counter(conf.values()))


if __name__ == "__main__":
    main()

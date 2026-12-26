"""
Refresh `fd_xg.csv`: per-match xG for the five top flights from
football-data.co.uk, standing in for Understat while it is down.

Understat has served a maintenance page for every URL since early November
2026, so the xG form the model reads stopped at 2026-11-01.
football-data.co.uk added `HxG` / `AxG` to the season files the shots feed
already downloads, from 2026-27 on.

The two are different xG models, so the values are put on Understat's
scale before anything reads them:

    understat = SLOPE * football-data + INTERCEPT

fitted on the 436 matches of 2026-27 both cover (872 team values,
correlation 0.935). The file keeps the publisher's own numbers and
`load_scaled` applies the scale, so refitting never needs a refetch.

Understat always wins: `load_scaled` returns only matches played after its
last one. When the site is back and its rows are fetched, this layer drops
out by itself.

It is total xG only. The publisher has no npxG, xPts, PPDA or deep
completions, so the features built on those stay where Understat left them.

The publisher says its files are for private individuals, not commercial or
data training products.

    python -m soccer.clubs.data.fd_xg
"""

from __future__ import annotations

import csv
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from soccer.clubs.data import understat
from soccer.clubs.data.fetch_shots import (
    FD_ALIASES,
    PUBLISHER_BASE,
    SOURCES,
    _get,
    _iso_date,
    _results_index,
    align,
    season_code,
)
from soccer.clubs.data.leagues import season_for_date

OUT_CSV = Path(__file__).resolve().parent / "fd_xg.csv"
COLUMNS = ["league", "season", "date", "home_team", "away_team", "xg_home", "xg_away"]

SLOPE = 1.02
INTERCEPT = 0.10


def parse_csv(text: str, league: str, season: str) -> tuple[list[dict], set[str]]:
    """xG rows from one publisher file, plus the names we couldn't map."""
    aliases = FD_ALIASES[league]
    rows, unmatched = [], set()
    for r in csv.DictReader(text.lstrip("\ufeff").splitlines()):
        home, away = (r.get("HomeTeam") or "").strip(), (r.get("AwayTeam") or "").strip()
        iso = _iso_date(r.get("Date") or "")
        if not home or not away or iso is None:
            continue
        missing = {n for n in (home, away) if n not in aliases}
        if missing:
            unmatched |= missing
            continue
        try:
            xg = float(r["HxG"]), float(r["AxG"])
            score = int(r["FTHG"]), int(r["FTAG"])
        except (KeyError, TypeError, ValueError):
            continue    # not played, or no xG published for it
        rows.append({"league": league, "season": season, "date": iso,
                     "home_team": aliases[home], "away_team": aliases[away],
                     "xg_home": xg[0], "xg_away": xg[1], "_score": score})
    return rows, unmatched


def load_scaled(path: Path = OUT_CSV, understat_path: Path = understat.OUT_CSV) -> pd.DataFrame:
    """The matches played after Understat's last one in the same league, on
    Understat's scale. Earlier matches are Understat's even where it lacks
    one, so a match the two sources date or orient differently is never
    used twice."""
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path)
    if understat_path.exists():
        u = pd.read_csv(understat_path, usecols=["league", "date"])
        newest = df["league"].map(u.groupby("league")["date"].max()).fillna("")
        df = df[df["date"] > newest].copy()
    for c in ("xg_home", "xg_away"):
        df[c] = (SLOPE * df[c] + INTERCEPT).round(3)
    return df.reset_index(drop=True)


def write(rows: list[dict], out: Path = OUT_CSV) -> int:
    """Refetched league-seasons replace the committed ones."""
    refetched = {(r["league"], r["season"]) for r in rows}
    kept = []
    if out.exists():
        with out.open(encoding="utf-8") as f:
            kept = [r for r in csv.DictReader(f) if (r["league"], r["season"]) not in refetched]
    combined = sorted(kept + rows, key=lambda r: (r["date"], r["league"], r["home_team"]))
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(combined)
    return len(combined)


def main() -> int:
    season = season_for_date(date.today().isoformat())
    index = _results_index()
    print("Fetching per-match xG from football-data.co.uk…")
    all_rows: list[dict] = []
    for league, (code, _) in SOURCES.items():
        text = _get(f"{PUBLISHER_BASE}/{season_code(season)}/{code}.csv", 30)
        if text is None:
            print(f"  ! {league} {season}: fetch failed; keeping committed rows")
            continue
        rows, unmatched = parse_csv(text, league, season)
        for name in sorted(unmatched):
            print(f"  ! {league}: unmapped name {name!r} - add it to FD_ALIASES")
        rows, unknown, mismatched = align(rows, index)
        print(f"  + {league} {season}: {len(rows)} matches with xG "
              f"({unknown} not in results.csv, {mismatched} score mismatch)")
        all_rows.extend(rows)
    if not all_rows:
        print("Nothing fetched; keeping the committed fd_xg.csv untouched.")
        return 1
    print(f"Wrote {write(all_rows)} rows to {OUT_CSV}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)

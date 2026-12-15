"""
Refresh the women's international results from martj42/womens-international-results.

Same shape as soccer/data/fetch_results.py (the men's feed): pulls
results.csv + shootouts.csv into soccer_women/data/raw/. Best-effort: a failed
fetch keeps the committed copy.

The upstream repo is public domain (Unlicense, maintainer agreed to CC0 1.0 in
issue #2).

Usage:
    python -m soccer_women.data.fetch_results
"""

import sys
from pathlib import Path

import requests

RAW_DIR = Path(__file__).resolve().parent / "raw"
RAW_BASE = "https://raw.githubusercontent.com/martj42/womens-international-results/master"
FILES = ("results.csv", "shootouts.csv")


def fetch(timeout: int = 30) -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    updated = 0
    for name in FILES:
        try:
            resp = requests.get(f"{RAW_BASE}/{name}", timeout=timeout)
            resp.raise_for_status()
        except requests.RequestException as exc:
            print(f"  ! {name}: fetch failed ({exc}); keeping committed copy")
            continue
        dest = RAW_DIR / name
        before = dest.read_bytes() if dest.exists() else b""
        if resp.content == before:
            print(f"  = {name}: unchanged")
            continue
        dest.write_bytes(resp.content)
        rows = max(0, resp.content.count(b"\n") - 1)
        print(f"  + {name}: updated ({rows} rows)")
        updated += 1
    return updated


def main() -> None:
    print("Fetching women's international results from martj42…")
    print(f"Done ({fetch()} file(s) changed).")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)

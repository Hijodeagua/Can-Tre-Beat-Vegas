"""Shared plumbing for the roster trackers (`NFL/data/availability.py`,
`CFB/data/availability.py`): downloads, the freeze rule, and file writes.

Two rules live here because both sports depend on them:

- **A row is frozen at kickoff.** Upstream files keep changing after a game
  is played, so once a row has been captured live before kickoff, a later
  run may not replace it (`merge_season`). A played game is also kept when
  today's download failed and the rebuilt row would be blank.
- **Missing is blank.** Nothing here ever fills a gap with zero.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from common import player_pages as pp

LIVE = "live"           # captured by a run that happened before kickoff


def utc_now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc)).floor("s")


def iso(ts) -> str | None:
    return None if ts is None or pd.isna(ts) else pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%SZ")


def download(repo: str, tag: str, name: str, cache: Path, refresh: bool = False) -> Path | None:
    """A release asset through the cache. `refresh` fetches a new copy; when
    that fails the answer is None, never yesterday's file, so a dead feed
    reads as missing and not as current."""
    if not refresh:
        return pp.release(repo, tag, name, cache)
    incoming = cache / "incoming"
    (incoming / f"{tag}__{name}").unlink(missing_ok=True)
    got = pp.release(repo, tag, name, incoming)
    if got is None:
        return None
    dest = cache / got.name
    got.replace(dest)
    return dest


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write beside the target, then swap, so a crash can't leave half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.part")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def merge_season(existing: pd.DataFrame | None, fresh: pd.DataFrame,
                 keys: list[str], now: pd.Timestamp) -> tuple[pd.DataFrame, set]:
    """Replace the seasons in `fresh`, keep every other season, and keep any
    row that was captured live and has since kicked off.

    Returns the merged table and the frozen keys, so the caller can keep the
    matching player rows too."""
    if existing is None or existing.empty:
        return fresh.sort_values(["season", "kickoff", "team"]).reset_index(drop=True), set()
    if fresh.empty:
        return existing.reset_index(drop=True), set()
    seasons = set(fresh["season"].unique())
    old = existing[existing["season"].isin(seasons)]
    good = set(map(tuple, fresh.loc[fresh["source_ok"].astype(bool), keys].to_numpy().tolist()))
    rebuilt = pd.Series([tuple(k) in good for k in old[keys].to_numpy().tolist()], index=old.index, dtype=bool)
    locked = old[((old["as_of_basis"] == LIVE) | ~rebuilt) & old["source_ok"].astype(bool)
                 & (pd.to_datetime(old["kickoff"], utc=True) <= now)]
    frozen = set(map(tuple, locked[keys].to_numpy().tolist()))
    is_frozen = [tuple(k) in frozen for k in fresh[keys].to_numpy().tolist()]
    out = pd.concat([existing[~existing["season"].isin(seasons)],
                     fresh[[not f for f in is_frozen]], locked], ignore_index=True)
    return out.sort_values(["season", "kickoff", "team"]).reset_index(drop=True), frozen

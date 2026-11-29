"""
Shared plumbing for the player-profile data exports (NFL, NBA, college
football) behind the site's Player comparisons tab.

Every sport writes the same three kinds of file under
`web/public/data/<sport>/players/`, in the format the soccer page
introduced:

* `<season>.json` - `{"season": label, "columns": [...], "rows": [[...]]}`,
  one row per player-season. Rows are written with trailing nulls
  trimmed, so a player with only bio columns costs a few bytes; the page
  reads cells by column name and treats a short row's missing cells as
  null.
* `index.json`    - the seasons on disk, newest first, plus the source line.
* `bio.json`      - one entry per player id (who he is), plus `careers`:
  the season keys each player has a row in.

The rule every exporter follows: **a failed download never blanks a
file.** `fetch` returns None on any failure, the exporter skips what it
could not build, and a season file is only rewritten when its rows were
actually produced. `write_index` then lists whatever is on disk.
"""

from __future__ import annotations

import json
import math
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DATA = REPO_ROOT / "web" / "public" / "data"
RELEASE = "https://github.com/{repo}/releases/download/{tag}/{name}"


def out_dir(sport: str) -> Path:
    return WEB_DATA / sport / "players"


def fetch(url: str, cache: Path, timeout: int = 180) -> Path | None:
    """Download `url` into `cache` (once) and return the local path, or
    None when it cannot be had. Never raises: callers treat None as "this
    source is missing today" and keep what is already committed."""
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / url.split("/download/")[-1].replace("/", "__")
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "player-pages-export"})
        token = os.environ.get("GITHUB_TOKEN")
        if token and "api.github.com" in url:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as fh:
            while chunk := resp.read(1 << 20):
                fh.write(chunk)
        tmp.replace(dest)
        return dest
    except Exception as exc:  # noqa: BLE001 - any failure means "not available"
        tmp.unlink(missing_ok=True)
        print(f"  ! {url.rsplit('/', 1)[-1]}: {type(exc).__name__}: {exc}")
        return None


def release(repo: str, tag: str, name: str, cache: Path) -> Path | None:
    return fetch(RELEASE.format(repo=repo, tag=tag, name=name), cache)


def read_parquet(path: Path | None, columns: list[str] | None = None):
    """A DataFrame, or None for a missing/unreadable file. `columns` are
    selected by name and the ones a file lacks are simply absent - the
    upstream schemas grow and occasionally shrink."""
    if path is None:
        return None
    import pandas as pd
    try:
        df = pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        print(f"  ! {path.name}: unreadable ({exc})")
        return None
    if columns is not None:
        df = df[[c for c in columns if c in df.columns]]
    return df


def clean(v, digits: int = 3):
    """A JSON-safe cell: NaN/None/'' -> None, whole floats -> int, other
    floats rounded. Strings are stripped."""
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip()
        return s if s and s.lower() not in ("nan", "none", "<na>") else None
    if isinstance(v, bool):
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    if f == int(f) and abs(f) < 1e12:
        return int(f)
    return round(f, digits)


def num(v) -> float | None:
    """A float, or None for anything that is not a finite number
    (including the strings ESPN ships: '', '--', 'nan')."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else f


def write_season(directory: Path, key: int, label: str, columns: list[str],
                 rows: list[dict], digits: int = 3) -> int:
    """Write `<key>.json`. Refuses an empty season: that is a failed
    build, and the file already on disk is better than nothing."""
    if not rows:
        print(f"  ! {label}: no rows built; existing file left as is")
        return 0
    directory.mkdir(parents=True, exist_ok=True)
    out = []
    for r in rows:
        values = [clean(r.get(c), digits) for c in columns]
        while values and values[-1] is None:
            values.pop()
        out.append(values)
    body = {"season": label, "columns": columns, "rows": out}
    (directory / f"{key}.json").write_text(
        json.dumps(body, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return len(out)


def read_season(path: Path) -> list[dict]:
    body = json.loads(path.read_text(encoding="utf-8"))
    cols = body["columns"]
    return [dict(zip(cols, row)) for row in body["rows"]]


def season_files(directory: Path) -> list[Path]:
    return sorted(directory.glob("[0-9][0-9][0-9][0-9].json"))


def write_index(directory: Path, source: str, extra: dict | None = None,
                now: datetime | None = None) -> dict:
    """Rebuild index.json from the season files on disk, newest first."""
    seasons = []
    for path in reversed(season_files(directory)):
        body = json.loads(path.read_text(encoding="utf-8"))
        seasons.append({"key": int(path.stem), "label": body.get("season") or path.stem,
                        "file": path.name, "players": len(body.get("rows", []))})
    index = {
        "generated_at": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": source,
        **(extra or {}),
        "seasons": seasons,
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    return index


def careers(directory: Path) -> dict[str, list[int]]:
    """{player id: [season keys he has a row in]}, oldest first."""
    seen: dict[str, list[int]] = {}
    for path in season_files(directory):
        body = json.loads(path.read_text(encoding="utf-8"))
        i = body["columns"].index("id")
        for row in body["rows"]:
            seen.setdefault(str(row[i]), []).append(int(path.stem))
    return seen


def write_bio(directory: Path, columns: list[str], bios: dict[str, dict],
              now: datetime | None = None) -> int:
    """Write bio.json for the players that have a season row. Values a
    new build lacks are carried over from the file already on disk, so a
    source that is down for a day does not erase what it supplied."""
    path = directory / "bio.json"
    wanted = careers(directory)
    old: dict[str, dict] = {}
    if path.exists():
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
            old = {pid: dict(zip(body.get("columns", []), vals))
                   for pid, vals in body.get("players", {}).items()}
        except json.JSONDecodeError:
            old = {}
    players = {}
    for pid in sorted(wanted):
        merged = {**{k: v for k, v in old.get(pid, {}).items() if v is not None},
                  **{k: v for k, v in bios.get(pid, {}).items() if clean(v) is not None}}
        values = [clean(merged.get(c)) for c in columns]
        while values and values[-1] is None:
            values.pop()
        if values:
            players[pid] = values
    body = {
        "generated_at": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "columns": columns,
        "players": players,
        "careers": wanted,
    }
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, ensure_ascii=False, separators=(",", ":")),
                    encoding="utf-8")
    return len(players)

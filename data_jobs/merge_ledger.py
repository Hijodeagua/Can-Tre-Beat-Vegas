"""Merge two copies of an append-only ledger, for git-push-retry.sh.

When two workflow runs both append to the same ledger and the second
one's push has to be rebased onto the first, git sees a conflict at the
end of the file. Neither side is wrong: the file is the union.

    python -m data_jobs.merge_ledger --ours A.csv --theirs B.csv --out F.csv --key game_id
    python -m data_jobs.merge_ledger --ours A.json --theirs B.json --out F.json --json

`ours` is the copy already on the remote, `theirs` the one this run is
pushing (the stage numbers 2 and 3 of a rebase). CSV: every row of
`ours`, then the rows of `theirs` whose key `ours` does not have, in
order. With no `--key` the whole line is the key. JSON: one object, the
remote's value kept where both have the key. Exits nonzero, writing
nothing, if the two CSV headers differ.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def merge_csv(ours: str, theirs: str, key: list[str] | None = None) -> str:
    a, b = ours.splitlines(), theirs.splitlines()
    if not a:
        return theirs
    if not b:
        return ours
    if a[0] != b[0]:
        raise ValueError("the two ledgers have different headers")
    header = next(csv.reader([a[0]]))
    idx = [header.index(k) for k in key] if key else None

    def ident(line: str):
        if idx is None:
            return line
        cells = next(csv.reader([line]))
        return tuple(cells[i] if i < len(cells) else "" for i in idx)

    seen = {ident(line) for line in a[1:] if line}
    out = [line for line in a if line]
    for line in b[1:]:
        if line and ident(line) not in seen:
            seen.add(ident(line))
            out.append(line)
    return "\n".join(out) + "\n"


def merge_json(ours: str, theirs: str) -> str:
    a, b = json.loads(ours or "{}"), json.loads(theirs or "{}")
    return json.dumps({**b, **a}, indent=1, sort_keys=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--theirs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", default="", help="comma-separated key columns (CSV)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    ours, theirs = Path(args.ours).read_text(encoding="utf-8"), Path(args.theirs).read_text(encoding="utf-8")
    try:
        text = merge_json(ours, theirs) if args.json else merge_csv(ours, theirs,
                                                                    [k for k in args.key.split(",") if k] or None)
    except ValueError as exc:
        print(f"merge_ledger: {exc}", file=sys.stderr)
        return 1
    Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

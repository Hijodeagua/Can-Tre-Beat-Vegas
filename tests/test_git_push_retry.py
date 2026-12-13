"""End-to-end tests for .github/scripts/git-push-retry.sh and the usage
merge it calls.

Each test builds a bare "origin", two clones, and a race: clone B pushes a
commit first, then clone A commits and runs the retry script, which is
exactly the situation the scheduled jobs hit when they all push around the
same time. The script must rebase and push (no conflict), merge the
generated file and push (known generated file), or exit nonzero with
nothing pushed (a real conflict)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from data_jobs.odds_api.merge_usage import merge_usage

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "git-push-retry.sh"

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _git(cwd: Path, *args: str) -> str:
    env = {**os.environ,
           "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@x",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@x"}
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True,
                          capture_output=True, text=True).stdout


def _setup(tmp_path: Path) -> tuple[Path, Path, Path]:
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "--bare", "-q", "-b", "main", str(origin))
    seed = tmp_path / "seed"
    _git(tmp_path, "clone", "-q", str(origin), str(seed))
    (seed / "README").write_text("seed\n")
    (seed / "data").mkdir()
    (seed / "data" / "api_usage.json").write_text(json.dumps({
        "history": [{"timestamp": "2026-11-01T00:00:00", "sport": "nfl",
                     "games_fetched": 1, "requests_remaining": 500, "requests_used": 0}],
        "last_remaining": 500}, indent=2))
    _git(seed, "add", "-A")
    _git(seed, "commit", "-q", "-m", "seed")
    _git(seed, "push", "-q", "-u", "origin", "main")
    a = tmp_path / "a"
    b = tmp_path / "b"
    _git(tmp_path, "clone", "-q", str(origin), str(a))
    _git(tmp_path, "clone", "-q", str(origin), str(b))
    return origin, a, b


def _run_script(cwd: Path, attempts: int = 3) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT),
           "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@x",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@x"}
    return subprocess.run(["bash", str(SCRIPT), "main", str(attempts)], cwd=cwd,
                          env=env, capture_output=True, text=True)


def _commit_file(clone: Path, rel: str, text: str, msg: str) -> None:
    path = clone / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    _git(clone, "add", rel)
    _git(clone, "commit", "-q", "-m", msg)


def _bare_push_is_rejected(clone: Path) -> bool:
    proc = subprocess.run(["git", "push"], cwd=clone, capture_output=True, text=True)
    return proc.returncode != 0 and "fetch first" in (proc.stderr + proc.stdout)


def _remote_files(origin: Path) -> set[str]:
    return set(_git(origin, "ls-tree", "-r", "--name-only", "main").split())


def test_rejected_push_is_rebased_and_pushed(tmp_path):
    origin, a, b = _setup(tmp_path)
    _commit_file(b, "data/odds_b.csv", "b\n", "B: odds")
    _git(b, "push", "-q")
    _commit_file(a, "reports/nfl.html", "a\n", "A: report")
    assert _bare_push_is_rejected(a), "the race must reproduce the real failure first"

    proc = _run_script(a)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "push succeeded" in proc.stdout
    files = _remote_files(origin)
    assert {"data/odds_b.csv", "reports/nfl.html"} <= files
    assert _git(origin, "rev-list", "--count", "main").strip() == "3"


def test_api_usage_conflict_is_merged_not_dropped(tmp_path):
    origin, a, b = _setup(tmp_path)
    base = json.loads((a / "data" / "api_usage.json").read_text())

    def with_entry(ts: str, sport: str, remaining: int) -> str:
        d = json.loads(json.dumps(base))
        d["history"].append({"timestamp": ts, "sport": sport, "games_fetched": 5,
                             "requests_remaining": remaining, "requests_used": 500 - remaining})
        d["last_remaining"] = remaining
        return json.dumps(d, indent=2)

    _commit_file(b, "data/api_usage.json", with_entry("2026-11-02T10:00:00", "nba", 490), "B: usage")
    _git(b, "push", "-q")
    _commit_file(a, "data/api_usage.json", with_entry("2026-11-02T10:00:01", "nfl", 488), "A: usage")
    assert _bare_push_is_rejected(a)

    proc = _run_script(a)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "resolved generated-file conflict" in proc.stdout
    merged_text = _git(origin, "show", "main:data/api_usage.json")
    merged = json.loads(merged_text)
    stamps = {(e["timestamp"], e["sport"]) for e in merged["history"]}
    assert ("2026-11-02T10:00:00", "nba") in stamps
    assert ("2026-11-02T10:00:01", "nfl") in stamps
    assert ("2026-11-01T00:00:00", "nfl") in stamps
    assert merged["last_remaining"] == 488


def test_whole_file_refresh_keeps_this_runs_copy(tmp_path):
    origin, a, b = _setup(tmp_path)
    _commit_file(b, "data/schedules/nflverse_games.csv", "game,score\n1,older\n", "B: schedule")
    _git(b, "push", "-q")
    _commit_file(a, "data/schedules/nflverse_games.csv", "game,score\n1,newer\n", "A: schedule")
    assert _bare_push_is_rejected(a)

    proc = _run_script(a)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "whole-file refresh" in proc.stdout
    assert _git(origin, "show", "main:data/schedules/nflverse_games.csv") == "game,score\n1,newer\n"


def test_real_conflict_fails_loudly_and_pushes_nothing(tmp_path):
    origin, a, b = _setup(tmp_path)
    _commit_file(b, "README", "theirs\n", "B: readme")
    _git(b, "push", "-q")
    _commit_file(a, "README", "ours\n", "A: readme")
    assert _bare_push_is_rejected(a)

    proc = _run_script(a, attempts=2)
    assert proc.returncode != 0
    assert "unresolvable conflict in README" in proc.stdout
    assert "::error::" in proc.stdout
    assert _git(origin, "show", "main:README") == "theirs\n"
    assert _git(origin, "rev-list", "--count", "main").strip() == "2"
    # the working clone is left on its own commit, not mid-rebase
    assert not (a / ".git" / "rebase-merge").exists()


def test_merge_usage_unions_and_caps():
    ours = {"history": [{"timestamp": f"2026-11-01T00:00:{i:02d}", "sport": "nfl",
                         "requests_remaining": 500 - i} for i in range(100)],
            "last_remaining": 401}
    theirs = {"history": [{"timestamp": "2026-11-01T00:01:40", "sport": "nba",
                           "requests_remaining": 399}],
              "last_remaining": 399}
    merged = merge_usage(ours, theirs)
    assert len(merged["history"]) == 100
    assert merged["history"][-1]["sport"] == "nba"
    assert merged["last_remaining"] == 399
    # duplicates collapse
    again = merge_usage(merged, merged)
    assert len(again["history"]) == 100


# --------------------------------------------------------------------------
# Two NBA runs started from the same commit (round 6). The workflow now
# checks out the branch as it is when the job starts, so this should not
# happen; if it does, the second run's push must still go through with
# nothing lost.
# --------------------------------------------------------------------------
NBA_LEDGERS = {
    "data/nba/predictions/grades.csv": ("game_id,date,pick\n", "{n},2026-12-0{n},Team {n}\n"),
    "data/nba/tracker/picks.csv": ("run_id,game_id,p_home\n", "run{n},10{n},0.5{n}\n"),
    "data/nba/tracker/run_log.csv": ("run_id,slate_date,label\n", "run{n},2026-12-08,pm\n"),
    "data/nba/tracker/graded.csv": ("game_id,date,p_last\n", "{n},2026-12-0{n},0.6{n}\n"),
    "data/nba/tracker/stars.csv": ("run_id,game_id,athlete_id,p_report\n", "run{n},10{n},7,0.9{n}\n"),
    "data/nba/tracker/stars_graded.csv": ("game_id,athlete_id,played\n", "10{n},7,1\n"),
}
NBA_REFRESHES = ["web/public/data/nba/latest.json", "web/public/data/nba/history/2026-12-08.json",
                 "data/nba/predictions/slate_2026-12-08.csv", "data/nba/injuries/2026-12-08_pm.json",
                 "data/nba/tracker/feed.csv", "reports/nba/manifest_latest.json",
                 "reports/nba/2026-12-08/update.html", "web/public/emails/nba/2026-12-08_update.html"]


def _nba_run(clone: Path, n: int, msg: str) -> None:
    """What one NBA run commits: a row on every ledger, its own copy of
    every refreshed file, its own snapshot, and a delivery record."""
    for rel, (_, row) in NBA_LEDGERS.items():
        path = clone / rel
        path.write_text(path.read_text() + row.format(n=n))
    for rel in NBA_REFRESHES:
        (clone / rel).write_text(f"run {n}\n")
    snap = clone / "data" / "nba" / "injuries" / "log" / f"run{n}.json"
    snap.parent.mkdir(parents=True, exist_ok=True)
    snap.write_text(f'{{"run": {n}}}\n')
    sent = json.loads((clone / "reports" / "nba" / "sent.json").read_text())
    sent[f"update:2026-12-0{n}"] = {"hash": f"h{n}"}
    (clone / "reports" / "nba" / "sent.json").write_text(json.dumps(sent, indent=1, sort_keys=True))
    _git(clone, "add", "-A")
    _git(clone, "commit", "-q", "-m", msg)


def _setup_nba(tmp_path: Path) -> tuple[Path, Path, Path]:
    origin, a, b = _setup(tmp_path)
    for rel, (header, row) in NBA_LEDGERS.items():
        (b / rel).parent.mkdir(parents=True, exist_ok=True)
        (b / rel).write_text(header + row.format(n=0))
    for rel in NBA_REFRESHES:
        (b / rel).parent.mkdir(parents=True, exist_ok=True)
        (b / rel).write_text("run 0\n")
    (b / "reports" / "nba" / "sent.json").write_text(json.dumps({"update:2026-12-00": {"hash": "h0"}}, indent=1))
    _git(b, "add", "-A")
    _git(b, "commit", "-q", "-m", "NBA daily: seed")
    _git(b, "push", "-q")
    _git(a, "pull", "-q")
    return origin, a, b


def test_two_overlapping_nba_runs_both_commit_cleanly(tmp_path):
    origin, a, b = _setup_nba(tmp_path)
    _nba_run(b, 1, "NBA daily: run 1")
    _git(b, "push", "-q")
    _nba_run(a, 2, "NBA daily: run 2")          # started from the same commit as run 1
    assert _bare_push_is_rejected(a), "the race must reproduce the real failure first"

    proc = _run_script(a)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "resolved generated-file conflict" in proc.stdout
    for rel, (header, row) in NBA_LEDGERS.items():       # every ledger keeps both runs' rows, in order
        assert _git(origin, "show", f"main:{rel}") == header + "".join(row.format(n=n) for n in (0, 1, 2)), rel
    for rel in NBA_REFRESHES:                             # every refreshed file is the later run's
        assert _git(origin, "show", f"main:{rel}") == "run 2\n", rel
    sent = json.loads(_git(origin, "show", "main:reports/nba/sent.json"))
    assert set(sent) == {"update:2026-12-00", "update:2026-12-01", "update:2026-12-02"}
    files = _remote_files(origin)
    assert {"data/nba/injuries/log/run1.json", "data/nba/injuries/log/run2.json"} <= files
    assert _git(origin, "rev-list", "--count", "main").strip() == "4"       # seed, NBA seed, run 1, run 2

    # And the usual case, a run that starts from what the last one pushed: no conflict at all.
    _git(b, "pull", "-q")
    _nba_run(b, 3, "NBA daily: run 3")
    proc = _run_script(b)
    assert proc.returncode == 0 and "push succeeded" in proc.stdout, proc.stdout + proc.stderr


def test_a_game_both_nba_runs_graded_is_kept_once(tmp_path):
    origin, a, b = _setup_nba(tmp_path)
    rel = "data/nba/predictions/grades.csv"
    _commit_file(b, rel, (b / rel).read_text() + "5,2026-12-05,Team 5\n", "NBA daily: run 1")
    _git(b, "push", "-q")
    _commit_file(a, rel, (a / rel).read_text() + "5,2026-12-05,Team 5 again\n6,2026-12-06,Team 6\n",
                 "NBA daily: run 2")
    proc = _run_script(a)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _git(origin, "show", f"main:{rel}") == (
        "game_id,date,pick\n0,2026-12-00,Team 0\n5,2026-12-05,Team 5\n6,2026-12-06,Team 6\n")


def test_merge_ledger_refuses_two_different_headers():
    from data_jobs.merge_ledger import merge_csv
    with pytest.raises(ValueError):
        merge_csv("a,b\n1,2\n", "a,c\n1,2\n", ["a"])
    assert merge_csv("a,b\n1,2\n", "a,b\n1,9\n3,4\n", ["a"]) == "a,b\n1,2\n3,4\n"
    assert merge_csv("a,b\n1,2\n", "a,b\n1,9\n") == "a,b\n1,2\n1,9\n"          # no key: the whole line

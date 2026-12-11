#!/usr/bin/env bash
# Retry `git pull --rebase && git push` a few times with exponential
# backoff, for workflow steps that commit generated data back to the repo.
#
#   git-push-retry.sh <branch> [max_attempts]
#
# Exits 0 ONLY when a push actually reached the remote. Exits nonzero with a
# ::error annotation once max_attempts is exhausted, so the calling step -
# and the workflow run - fail loudly instead of quietly finishing "green"
# with the local commit never pushed (the previous version of this loop hit
# `break` only on success and otherwise fell through to a bare `sleep`,
# whose own exit 0 became the loop's exit status - a real commit could sit
# unpushed while the step still reported success). No sleep after the final
# attempt, since there is nothing left to wait for.
set -euo pipefail

BRANCH="${1:?usage: git-push-retry.sh <branch> [max_attempts]}"
MAX_ATTEMPTS="${2:-4}"

# The daily jobs are triggered by the same push and all write the same
# generated files (the email archive index, the cross-sport summary), so
# a rebase onto a sibling's commit can conflict on them. Those files are
# derived, never hand-edited: the index is the union of both sides and
# the summary is rebuilt from the data, so the conflict is resolved here
# rather than dropping the whole commit.
#
# During a rebase, stage 2 (":2:") is the side already on the remote and
# stage 3 (":3:") is this run's commit being replayed. Three kinds of
# generated file are resolved:
#   - append-only ledgers (the email index, the odds API usage log): the
#     union of both sides, so no delivery or usage record is lost;
#   - derived summaries (summary.json): rebuilt from the data on disk;
#   - whole-file refreshes from one upstream (the nflverse schedule, the
#     squad features, the odds snapshot exports): this run's copy is the
#     newer fetch of the same thing, so it wins outright.
#   - the NBA pipeline's outputs. It runs several times a day, and a run
#     that starts from an older commit than the one before it pushed
#     rewrites the same files. Its ledgers (graded picks, the per-run
#     tracker, the send ledger) are appended to and never rewritten: the
#     union, by key. Everything else it writes (the site JSON, the day's
#     slate, the email render, the injury snapshots, the rebuilt feed
#     table) is a whole-file refresh, and this run's copy is the newer one.
# Anything else is a real conflict and fails the push loudly.
merge_ledger() {            # merge_ledger <file> <key columns, or --json>
  local f="$1" tmp
  tmp="$(mktemp -d)"
  git show ":2:$f" > "$tmp/ours"
  git show ":3:$f" > "$tmp/theirs"
  if [ "$2" = "--json" ]; then
    python -m data_jobs.merge_ledger --ours "$tmp/ours" --theirs "$tmp/theirs" --out "$f" --json
  else
    python -m data_jobs.merge_ledger --ours "$tmp/ours" --theirs "$tmp/theirs" --out "$f" --key "$2"
  fi
}

resolve_generated_conflicts() {
  local resolved=1
  for f in $(git diff --name-only --diff-filter=U); do
    case "$f" in
      web/public/emails/index.json)
        git show ":2:$f" > /tmp/index.ours.json
        git show ":3:$f" > /tmp/index.theirs.json
        python -m data_jobs.email_archive merge-index \
          --ours /tmp/index.ours.json --theirs /tmp/index.theirs.json --out "$f" \
          && git add "$f" || resolved=0
        ;;
      data/api_usage.json)
        git show ":2:$f" > /tmp/usage.ours.json
        git show ":3:$f" > /tmp/usage.theirs.json
        python -m data_jobs.odds_api.merge_usage \
          --ours /tmp/usage.ours.json --theirs /tmp/usage.theirs.json --out "$f" \
          && git add "$f" || resolved=0
        ;;
      web/public/data/summary.json)
        python -m data_jobs.build_summary && git add "$f" || resolved=0
        ;;
      data/schedules/nflverse_games.csv|data/rosters/squad_features.csv|\
      data/fetch_status.json|web/public/data/slate.json|web/public/data/meta.json|\
      web/public/data/importance.json|data/*_latest.csv|data/*/*_latest.csv)
        echo "git-push-retry: $f is a whole-file refresh; keeping this run's copy"
        git checkout --theirs -- "$f" && git add "$f" || resolved=0
        ;;
      data/nba/predictions/grades.csv|data/nba/tracker/graded.csv)
        merge_ledger "$f" "game_id" && git add "$f" || resolved=0
        ;;
      data/nba/tracker/picks.csv)
        merge_ledger "$f" "run_id,game_id" && git add "$f" || resolved=0
        ;;
      data/nba/tracker/run_log.csv)
        merge_ledger "$f" "run_id,slate_date" && git add "$f" || resolved=0
        ;;
      data/nba/tracker/stars.csv)
        merge_ledger "$f" "run_id,game_id,athlete_id" && git add "$f" || resolved=0
        ;;
      data/nba/tracker/stars_graded.csv)
        merge_ledger "$f" "game_id,athlete_id" && git add "$f" || resolved=0
        ;;
      reports/nba/sent.json)
        merge_ledger "$f" --json && git add "$f" || resolved=0
        ;;
      web/public/data/nba/latest.json|web/public/data/nba/history/*.json|\
      data/nba/predictions/slate_*.csv|data/nba/injuries/*.json|data/nba/injuries/log/*.json|\
      data/nba/tracker/feed.csv|reports/nba/manifest_latest.json|reports/nba/*/update.html|\
      web/public/emails/nba/*.html)
        echo "git-push-retry: $f is a whole-file refresh; keeping this run's copy"
        git checkout --theirs -- "$f" && git add "$f" || resolved=0
        ;;
      *)
        echo "git-push-retry: unresolvable conflict in $f"
        resolved=0
        ;;
    esac
  done
  return $(( 1 - resolved ))
}

attempt=1
while (( attempt <= MAX_ATTEMPTS )); do
  if git pull --rebase origin "$BRANCH" && git push; then
    echo "git-push-retry: push succeeded on attempt $attempt"
    exit 0
  fi
  if [ -d "$(git rev-parse --git-path rebase-merge)" ] || [ -d "$(git rev-parse --git-path rebase-apply)" ]; then
    if resolve_generated_conflicts && GIT_EDITOR=true git rebase --continue && git push; then
      echo "git-push-retry: resolved generated-file conflict and pushed on attempt $attempt"
      exit 0
    fi
    git rebase --abort || true
  fi
  echo "git-push-retry: attempt $attempt/$MAX_ATTEMPTS failed"
  if (( attempt < MAX_ATTEMPTS )); then
    sleep "$(( 2 ** attempt ))"
  fi
  attempt=$(( attempt + 1 ))
done

echo "::error::git push to $BRANCH failed after $MAX_ATTEMPTS attempts - the commit was NOT pushed"
exit 1

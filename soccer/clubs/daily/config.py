"""Paths and defaults for the club-soccer daily pipeline."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
CLUBS_DIR = REPO_ROOT / "soccer" / "clubs"
ARTIFACTS = CLUBS_DIR / "model" / "artifacts"

# Persisted slates + graded ledger, mirroring data/mlb/predictions/.
PREDICTIONS_DIR = REPO_ROOT / "data" / "soccer_clubs" / "predictions"
GRADES_CSV = PREDICTIONS_DIR / "grades.csv"

# Site JSON, next to the MLB card's data.
SITE_DIR = REPO_ROOT / "web" / "public" / "data" / "soccer"
SITE_LATEST = SITE_DIR / "latest.json"
SITE_HISTORY = SITE_DIR / "history"

# Matches dated [D, D + SLATE_WINDOW_DAYS) make the slate for a run dated D.
SLATE_WINDOW_DAYS = 2

# Rest-of-season Monte Carlo.
# 30k sims. Measured seed-to-seed spread of the published odds (worst
# club, 3 seeds): ±4.1pts at 1k, still ±2pts at 10k, ±0.6pts at 30k —
# at ~19s/league (~1.6 min/day for five leagues) the displayed
# percentages stop wobbling between runs. Beyond 30k, model error (the
# ~3pt independent-Poisson draw deficit) dominates sampling noise, so
# more sims buy nothing visible.
#
# Round 6 looked at running these larger, as the other sports now do, and
# left all three soccer sizes where they are (docs/SIMULATION_SIZES.md).
# These sims loop over replays one at a time in Python (about 3 ms a
# replay for five full leagues), so on the first day of a season the
# pipeline step is already close to five minutes at these sizes. Going
# bigger means vectorizing the loop across replays first.
SEASON_SIMS = 30000
MAX_GOALS = 8            # Poisson scoreline grid is [0, MAX_GOALS] per side
# Checkpoint dates the sim reports projected Elo at, spread over the
# remaining fixtures. Eight is enough for a readable curve per club and
# keeps the exported block small; the site draws them as the projected
# continuation of the Elo trend chart.
PROJECTION_POINTS = 8
# Individual simulated seasons exported alongside the mean, so the site's
# projection reads as a fan of possible seasons rather than one flat line.
# Every team's path with the same index comes from the same simulated
# season, so the crossings on the chart are a coherent season, not
# unrelated draws. The chart draws three at a time (more turns it into
# spaghetti) and lets the viewer shuffle through the twelve.
PROJECTION_SAMPLES = 12
# MLS forecast sims (`soccer/clubs/model/mls_forecast.py`). Lower than
# SEASON_SIMS because each MLS replay costs more than a European one — it
# draws its own cross-conference pairing and then plays a 33-match
# playoff bracket on top of the run-in — and because the headline numbers
# it publishes are coarser: a Cup probability quoted to the nearest point
# is already finer than a six-match bracket can support.
MLS_SIMS = 20000
# Champions League forecast sims (`soccer/clubs/model/ucl_forecast.py`):
# 54 league-phase matches and a 45-match knockout bracket per replay.
UCL_SIMS = 10000
MIN_LAMBDA = 0.2
RELEGATION_SPOTS = 3     # bottom-3 = drop zone (incl. any playoff spot)
UCL_SPOTS = 4
UEL_SPOTS = 2            # the next band down (5th-6th) = Europa League

# Twice-weekly update email: rendered every run, but the manifest only
# marks it sendable on these UTC weekdays (Mon=0 ... Sun=6). Monday wraps
# the weekend round; Thursday wraps midweek and previews the weekend.
EMAIL_WEEKDAYS = (0, 3)
EMAIL_FIXTURE_DAYS = 7   # "games this week" horizon for the email
ROLLING_WINDOWS = (7, 30)  # rolling performance windows, in days

# Email HTML + manifest + send ledger, mirroring reports/mlb_daily/.
EMAIL_REPORTS_DIR = REPO_ROOT / "reports" / "soccer"

# League goal rates are estimated from this many most recent completed
# seasons (COVID-era home rates argue against reaching further back).
GOAL_RATE_SEASONS = 2

# --- Results freshness (state.results_status) ---------------------------
# openfootball stalled on 2026-09-20 and every run stayed green for six
# weeks: the fetch "succeeded" with the same frozen file, the form feeds'
# 130-day guard still read fresh, and the email kept printing a September
# table. These thresholds make that loud. A league fixture is OVERDUE when
# it is dated more than RESULTS_GRACE_DAYS before the run date and still
# has no score (the 10:00 UTC run grades the prior evening; two days
# covers a late upstream commit). A league is STALE when more than
# RESULTS_OVERDUE_MAX fixtures are overdue: a stalled feed accumulates a
# whole round (8-10 fixtures) within days, while a genuinely postponed
# match - Rayo Vallecano v Athletic Club, 2026-10-10, scoreless in every
# source - stays a lone overdue row and never trips it. The overdue rows
# are listed in the status so a lone one is still visible. Because the
# test is built on fixtures that *should* have a score, it is naturally
# season-aware: an international break or a winter break schedules
# nothing and so overdues nothing.
RESULTS_GRACE_DAYS = 2
RESULTS_OVERDUE_MAX = 3
RESULTS_OVERDUE_LIST = 10   # how many overdue fixtures to list per league

# The form feeds' freshness *report* (state.feed_status). The model's own
# staleness guard (MAX_AGE_DAYS = 130 in model/xg.py etc.) spans a summer
# break and is a tuned model parameter, so it is left alone; but as a
# report tolerance it let a six-week-old shots feed print "fresh: true"
# mid-season. While league fixtures are being played (any top-flight
# fixture dated inside the last SEASON_ACTIVE_LOOKBACK_DAYS), a feed
# older than FEED_TOLERANCE_IN_SEASON_DAYS reads STALE in the log, the
# site JSON and the weekly review; off-season the guard's own tolerance
# applies.
FEED_TOLERANCE_IN_SEASON_DAYS = 10
SEASON_ACTIVE_LOOKBACK_DAYS = 14

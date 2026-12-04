"""Paths and defaults for the NBA daily pipeline: the NBA sibling of
`NFL/daily/config.py`."""

import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = REPO_ROOT / "nba" / "model" / "artifacts"
CHAMPIONS_JSON = ARTIFACTS / "tournament_champions.json"

# Raw downloads (SportsDataverse release files) and the per-run overlay.
CACHE = Path(tempfile.gettempdir()) / "nba-daily"

DATA_DIR = REPO_ROOT / "data" / "nba"
PREDICTIONS_DIR = DATA_DIR / "predictions"
GRADES_CSV = PREDICTIONS_DIR / "grades.csv"
INJURIES_DIR = DATA_DIR / "injuries"          # each run's injury snapshot
ODDS_DIR = DATA_DIR                             # nba_odds_api_data_*.csv, written by unified-odds.yml

SITE_DIR = REPO_ROOT / "web" / "public" / "data" / "nba"
SITE_LATEST = SITE_DIR / "latest.json"
SITE_HISTORY = SITE_DIR / "history"
EMAIL_REPORTS_DIR = REPO_ROOT / "reports" / "nba"

# The model on the board: round 2's best forest. Five families, 43 columns.
FAMILIES = ["elo", "efficiency", "availability", "player_value", "matchup"]
FIRST_TRAIN_SEASON = 2023        # 2022-23, the first season with the injury report
FIRST_FEATURE_SEASON = 2022      # one warm-up season for the rolling stats
ELO_FIRST_SEASON = 2015          # the Elo replay starts here, as in the research
TREES = 500

# Two runs a day. The morning run goes with the other sports; the afternoon
# run re-predicts every game that has not tipped, once statuses have settled.
RUNS = ("am", "pm")
PM_FROM_UTC_HOUR = 18            # a live run at or after this hour is the afternoon run
# How long before tip a backdated run stops reading injury reports, so it
# sees what the afternoon run would have seen (the research cut-off).
REPORT_CUTOFF_MIN = 60

# Freshness gate. A stale feed turns the forest off for the run; picks are Elo.
BOX_LOOKBACK_DAYS = 10           # every final in this window must have a box score
INJURY_MAX_AGE_HOURS = 30        # newest injury information may be this old at most
STAR_COUNT = 5                   # players per team (by recent minutes) checked for "star status"

ROLLING_WINDOWS = (7, 30)
EMAIL_RUN = "pm"                 # the daily email goes out from the afternoon run

SEASON_SIMS = 10000
PLAYOFF_TEAMS = 8                # per conference, after the play-in
HOME_GAMES_BEST_OF_7 = (True, True, False, False, True, False, True)   # 2-2-1-1-1

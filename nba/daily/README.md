# nba/daily: the NBA daily pipeline

The NBA sibling of `NFL/daily/`: predicts tonight's games, grades
yesterday's, forecasts the rest of the season and the NBA Cup, and writes
the site JSON and the update email. The model is round 2's best forest
from `nba/model/` (43 features from five families: Elo, efficiency,
availability, player value, matchup products), refitted every run, with
plain Elo as the fallback when a feed is stale. Betting-blind: the
closing line is used for grading and display only.

    python -m nba.daily.run [--date YYYY-MM-DD] [--run eve|am|pm] [--skip-fetch] [--force-email] [--no-sub-model]

## Module map

| File | What it does |
|---|---|
| `run.py` | Orchestrator. One run = fetch, build, grade, predict, track, simulate, export, email; from 6 PM Eastern also tomorrow's night-before picks. |
| `runs.py` | What a run is, decided when it starts: its label, its delay, whether it sends the email. |
| `tracker.py` | The live tracker: every run's pick for every game, graded arm by arm; the injury feed's scorecard; the switch rule. |
| `stars.py` | The star play model, refitted every run, and the sub-model arm built on it. Tracked, never the pick. |
| `config.py` | Paths and constants (freshness tolerances, sim size and chunk, projection settings). |
| `sources.py` | SportsDataverse release files, the ESPN top-up, injury snapshots, and the as-of mask that keeps hindsight out. |
| `state.py` | The research feature build behind the as-of mask, the Elo replay, the freshness gate, and the refitted forest. |
| `availability.py` | **The availability slot** (see below) and the placeholder star-status field. |
| `predict.py` | Tonight's slate, the market beside it, and the morning/afternoon merge. |
| `grade.py` | The running ledger: model against Elo alone and the closing line. |
| `simulate.py` | Rest-of-season Monte Carlo with the play-in and best-of-seven rounds. |
| `cup.py` | NBA Cup knockout simulator. |
| `export_site.py` | `web/public/data/nba/latest.json` and per-day history snapshots. |
| `emails.py` | The update email. |
| `backfill.py` | Seeds the ledger with backdated slates (labelled `run = backfill`). |
| `backtest.py` | Backtests the season forecast on a finished season. |
| `verify.py` | Slow checks that the pipeline reproduces the research and uses no hindsight. |
| `teams.py` | The thirty teams: abbreviation, conference, division. |

## Data flow for a run dated D (US Eastern)

1. **Load** the SportsDataverse release files (the same ones `nba/model`
   reads). They are rebuilt about once a day around 13:00 UTC and were
   found one to two days behind: on 2026-12-04 at 05:30 UTC the schedule
   and box scores stopped at the games of 2026-12-01, and the injury file's
   newest report was more than a day old.
2. **Top up** from ESPN's public scoreboard and game summaries (live runs
   only): every final the release files do not have yet gets its score,
   box score and shots, converted to the release files' columns. Tonight's
   games, tip times and NBA Cup notes come from the same feed.
3. **Injuries.** If the official report in the release file covers today
   it is used (that is what a backdated run sees). Otherwise a live run
   reads ESPN's injuries feed, maps it onto the report's statuses (Out and
   suspensions are Out; a day-to-day player takes the word in his newest
   note, or Questionable), and saves the snapshot to
   `data/nba/injuries/{D}_{run}.json` so a rerun sees the same thing.
4. **Mask.** Every game dated on or after D is made unplayed, with no
   score, box score or shots. A backdated `--date` therefore reproduces
   what that day's run would have produced.
5. **Freshness gate.** The forest is off for the run, and picks are plain
   Elo, if any final in the last 10 days has no box score, or if the
   newest injury information is not from today (afternoon run) or last
   night (morning run). Every slate row records `model` (`forest` or
   `elo`), with `p_home_elo` beside `p_home`.
6. **Fit.** The forest is refitted on every finished game from 2022-23 to
   the day before D.
7. **Grade** persisted slates whose finals have landed (idempotent by game
   id), **predict** tonight's slate, **simulate** the season and the Cup,
   **export** the site JSON, **render** the email.

### Runs: when they start and what they are

GitHub starts scheduled workflows late on this repo. In December 2026 the
NBA runs began 5 to 13.5 hours after their cron time (median about 8.4):
the `0 10 * * *` run fired around 18:30 UTC and the `30 21 * * *` run
around 02:30 to 03:00 UTC, after most tips. So the schedule is built to
be late, and nothing depends on which cron fired.

**The crons** (`.github/workflows/nba-daily.yml`), each set 6.5 to 7 hours
ahead of when the run is wanted:

| Cron (UTC) | Wanted | For |
|---|---|---|
| `7 20 * * *` | about 10:00 PM ET | the night-before picks |
| `37 6 * * *` | about 8:00 AM ET | the morning run, once last night's finals are in |
| `47 12 * * *` | about 2:15 PM ET | first afternoon attempt |
| `17 14 * * *` | about 3:45 PM ET | second afternoon attempt |
| `43 15 * * *` | about 5:15 PM ET | third afternoon attempt |

During daylight time every run lands an hour later by the Eastern clock.

**What a run is** is decided when it starts, from the Eastern clock and
the slate's tip times (`runs.py`):

- `eve` (night before): it started on an earlier Eastern date than the
  games it is predicting.
- `pm` (afternoon): it started at or after noon Eastern on game day, or
  within four hours of the slate's first tip.
- `am` (morning): anything else on game day.

Every run does the full pass for today's slate. A run that starts at or
after 6 PM Eastern then also makes tomorrow's night-before picks: the same
state build as of tomorrow, tomorrow's picks into the tracker ledger, and
nothing else (no slate file, no site JSON, no email).

**Delay on file.** The workflow hands the run the cron that fired it; the
run records the scheduled time (the latest moment at or before its start
that matches that cron) and its real start in
`data/nba/tracker/run_log.csv`, so the crons can be moved when the delay
changes.

**One run at a time, from the latest commit.** Runs share a concurrency
group, so a second one waits for the first. The job checks out the branch
as it is when the job starts, not the commit the event was created on, so
a run that waited starts from what the run before it pushed. If two runs
do start from the same commit, `.github/scripts/git-push-retry.sh` merges
the ledgers (union by key) and keeps the later run's copy of everything
else, so both pushes land.

**The slate file and the graded pick are unchanged.** A morning run writes
`slate_{D}.csv`; an afternoon run re-predicts every game that has not
tipped and keeps the morning pick beside it (`p_home_am`, `pick_am`,
`model_am`). The row in the slate file is the one that gets graded.

**The email goes out once a day.** From the first afternoon run that
starts before the slate's first tip. If no afternoon run makes it before
the first tip, the first run after it sends the render the last run
before the tip left on disk. Once the day's email is in the send ledger
(`reports/nba/sent.json`) no later run sends again.

## The tracker (round 6)

`nba/model/INJURY_TIMING_REPORT.md` measured, on official reports after
the fact, what predicting from an early injury report costs. The tracker
measures it live, where the injuries come from ESPN's feed and a run
starts when GitHub starts it. None of it changes the pick on the board.

Every run appends one row per game not yet tipped to
`data/nba/tracker/picks.csv` (the model's probability, Elo's, the
sub-model's, the market at that moment, the run's label and delay) and
saves the injuries feed as it read it to `data/nba/injuries/log/`. Once a
game is final it is graded side by side in `data/nba/tracker/graded.csv`:

| Arm | What it is |
|---|---|
| Night-before pick | the last pick a run made on an earlier Eastern date than the game |
| Morning pick | the last pick a morning run made |
| Last pick before tip | the last pick any run made before the game tipped |
| History-only sub-model | the star sub-model's number from that same last run (and from the night-before run) |
| Blend | the last pick and the sub-model, mixed with weights that follow recent log loss |
| Elo alone | from the last run |
| Closing line | scoring only, never an input |

The site's Grades tab and the email carry the table (games graded, and
log loss and accuracy for each arm), with the feed's accuracy beside it.

**How accurate the feed is** (`data/nba/tracker/feed.csv`), per kind of
run, against who played: the share of players listed Out who played; the
share of each team's eight highest-minute players not listed Out or
Doubtful who sat; the same for the top three; and, once the official
report file has caught up, how often the feed agreed with the official
report at the same moment. The backtest's numbers for the official report
(`nba/model/artifacts/round6_official_report_rates.json`) sit beside them.

**The star play model** is refitted every run on all games to date
(`stars.py`): a history-only version and a report-based one (history plus
tonight's status). Each night's star rows are scored once the games are
played (`stars_graded.csv`: log loss, Brier and calibration buckets, for
last night and running), with a blend of the two as a third arm. Its
weights are exponential weights with forgetting, updated each night from
recent log loss. This is supervised retraining; nothing chooses actions.

**The sub-model arm** is the forest refitted with the history-only
model's expected points lost (`home_epl`, `away_epl`) beside availability
and player-value columns built with no injury report at all. It reads no
report for tonight's game. It is the "history only" arm of the backtest.

### The switch rule

Read once 150 live games have been graded with both the last pick before
tip and the sub-model. The email prints its status from then on. **It
never switches anything. It reports, and TW decides.**

Switch the live model to the history-only sub-model arm when both hold:

1. On the games both were graded on, the sub-model's log loss is within
   one standard error of the last pick before tip's: the paired
   difference (sub-model minus last pick) is no larger than its standard
   error.
2. The live feed is clearly worse than the official report was in the
   backtest. At the last run before tip, either the share of players the
   feed listed Out who played, or the share of top-eight players it had
   not ruled out who sat, is more than two standard errors above the
   official report's rate an hour before tip (0.03% and 4.6% on the
   1,511 test games).

## The availability slot (for the star-absence sub-model)

Everything the forest knows about who is playing tonight comes through
one function in `availability.py`:

    features(cand, p_play) -> DataFrame[game_id, home_all_stars_exp, home_avail,
                                        away_all_stars_exp, away_avail]

- `cand` is the roster table from `nba.model.features.candidates`: one row
  per game, side and player on the pre-game roster, with `status` (his
  injury status), `mpg` (recent minutes), `all_star`, `exp`, `team`,
  `side` and `athlete_id`.
- `p_play` is each row's chance of playing.
- The function returns exactly one row per game with those four columns.
  `features` checks that, so a replacement cannot drop a column or a game.

Today `availability.PROVIDER` is `injury_report_features`, the round 1
features. To plug the sub-model in, assign a function with the same
signature to `availability.PROVIDER` (or pass `provider=` to
`state.build_state`). Nothing else changes: the forest, the slate, the
site JSON and the email read the same four columns.

`star_status(cand, game_ids, names)` fills the `home_star_status` and
`away_star_status` fields on the slate, the site JSON and the email. It
is a **placeholder**: each team's five highest-minute players who are
listed Out, Doubtful or Questionable tonight. Replace it in the same file.

## NBA Cup

`cup.py` reads the bracket from the schedule (games whose note names a Cup
round), honours games already final, and simulates the rest 100,000 times.
A Cup game being played today uses the forest's probability; later rounds
use Elo with in-sim updates.

Format used (schedule data plus the published 2026 bracket): quarter-finals
at the higher seed; from this season the semi-finals are also at the
higher seed's arena; the final is at a neutral site. Quarter-finals and
semi-finals count as regular-season games. The final does not (schedule
type `CC`, dropped by `nba.model.data.build_spine`), so it never reaches
the standings or the season forecast. Seeds come from `cup.SEEDS` when the
season has an entry, otherwise from group-play records in the schedule.

## Season forecast

100,000 replays of the remaining schedule with live in-sim Elo, then the
play-in (7 v 8, 9 v 10, loser of the first against winner of the second)
and four best-of-seven rounds with home court to the higher seed
(2-2-1-1-1; the Finals go to the better record). Elo drives it because
the forest's inputs do not exist for future games. The replays run in
chunks of 25,000 and are added up, so memory does not grow with the
total; the sizes come from `docs/SIMULATION_SIZES.md`. One standard error
of sampling noise on any probability is at most 0.16 points.

**Projection.** The sim also reports every team's live in-sim Elo at
eight checkpoint dates through the end of the regular season: a median
simulated season, the 10th to 90th percentile band and twelve whole
simulated seasons. `export_site.py` writes it as `elo_projection`, and the
Forecast tab's Elo chart, under the table, draws it as the continuation of the season
so far (three whole seasons at a time, with a shuffle control).

**Tiebreakers, simplified.** Ties are broken on head-to-head results among
the tied teams, then conference record, then a coin flip. The
division-winner rule and the deeper steps (record against playoff teams,
point differential) are left out, and a multi-team tie is not re-broken
after the first team is placed.

**Known gap.** Cup semi-final games and the make-up games for teams that
are knocked out are added to the schedule only once the teams are known,
so until then a few teams have 81 scheduled games in the forecast.

### Backtest on 2025-26 (`python -m nba.daily.backtest`)

| Run date | Games played | Win-total error (mean, wins) | Correlation with final wins | Final wins inside the 10-90% band | Playoff Brier | Playoff teams among the 16 likeliest | Champion's title odds (rank) |
|---|---|---|---|---|---|---|---|
| 2025-10-21 | 0 | 9.9 | 0.48 | 70% | 0.245 | 9 of 16 | 4.1% (10th) |
| 2025-12-01 | 299 | 5.7 | 0.84 | 83% | 0.116 | 14 of 16 | 5.4% (8th) |
| 2026-01-15 | 602 | 4.8 | 0.92 | 80% | 0.084 | 14 of 16 | 4.0% (9th) |
| 2026-03-01 | 895 | 2.4 | 0.98 | 80% | 0.095 | 13 of 16 | 6.4% (6th) |
| 2026-04-01 | 1,134 | 0.9 | 1.00 | 93% | 0.064 | 14 of 16 | 5.5% (5th) |

The favourite at every date was Oklahoma City (13% to 28%); New York won.
The preseason forecast is weak because Elo knows nothing about off-season
roster moves.

## Checks (`python -m nba.daily.verify`, results in `data/nba/backtests/verification.json`)

- **Reproduces the research.** Backdated runs for five dates in 2025-26 and
  three in 2026-27, with the training window capped at the backtest's
  three seasons, give the research forest's probability for every game
  (largest gap 0.000 on seven dates and 0.002 on 2026-11-27, where the
  release files have since been revised). Elo matches the research on all
  5,201 games compared, exactly.
- **The refit window moves the picks a little.** Refitting on everything
  up to the run date, as the live pipeline does, changes a game's
  probability by 0.01 to 0.04 on average and by at most 0.08.
- **No hindsight.** A day's feature rows are identical whether or not the
  games of that day and after are hidden (236 values compared, 0 changed).
- **Freshness gate.** With no injury information for the day the run falls
  back to Elo and every slate row says `elo`.
- **Grading.** A week of slates scored directly gives the ledger's log loss
  (0.5584 on 51 games).
- **The cron does not matter** (`--only crons`). Backdated runs for
  2026-01-28, 2026-11-12 and 2026-11-27, once for each of the five crons
  and once with none: the slate comes out identical every time (9, 4 and
  11 games), and a run starting at 3:30 PM Eastern labels itself an
  afternoon run whichever cron set it off.

## The ledger so far

The ledger was seeded with backdated slates for 2026-10-20 to 2026-12-03
(`run = backfill`, 325 games). Those picks read the official injury
report up to an hour before tip, which the live afternoon run cannot (the
file lags; live runs read ESPN's feed), so they flatter the live pipeline
slightly. Live picks carry `run = am` or `pm`.

The tracker's picks ledger was seeded the same way from the first live
days (2026-12-04 on): one row per pick the slate files hold, timed by the
injury snapshot that run saved. The sub-model did not exist yet, so its
column is blank on those rows.

## Modeling notes

- The 43 columns and their order come from
  `nba/model/artifacts/tournament_champions.json`.
- Play probabilities use `nba.model.forest.play_probabilities` unchanged,
  so they match the research.
- The model's line is the forest's predicted home margin. Under the Elo
  fallback it is a straight line on the Elo difference, fitted each run.
- Player value is still the box plus-minus stand-in, not DARKO.
- The blend from round 4 is not shipped: its gain was under 0.001.
- No Odds API calls are made here. Market lines come from the files
  `unified-odds.yml` commits to `data/nba/`.

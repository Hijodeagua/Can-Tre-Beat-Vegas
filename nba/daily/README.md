# nba/daily: the NBA daily pipeline

The NBA sibling of `NFL/daily/`: predicts tonight's games, grades
yesterday's, forecasts the rest of the season and the NBA Cup, and writes
the site JSON and the update email. The model is round 2's best forest
from `nba/model/` (43 features from five families: Elo, efficiency,
availability, player value, matchup products), refitted every run, with
plain Elo as the fallback when a feed is stale. Betting-blind: the
closing line is used for grading and display only.

    python -m nba.daily.run [--date YYYY-MM-DD] [--run am|pm] [--skip-fetch] [--force-email]

## Module map

| File | What it does |
|---|---|
| `run.py` | Orchestrator. One run = fetch, build, grade, predict, simulate, export, email. |
| `config.py` | Paths and constants (two runs a day, freshness tolerances, sim size). |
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

### Two runs a day

- **Morning** (10:00 UTC, with the other sports): writes `slate_{D}.csv`.
- **Afternoon** (21:30 UTC, once statuses have settled): re-predicts every
  game that has not tipped and keeps the morning pick beside it
  (`p_home_am`, `pick_am`, `model_am`). A game that tipped before the
  afternoon run keeps its morning row.
- The row in the slate file is the one that gets graded: the afternoon
  pick when there was an afternoon run for that game, else the morning's.
- The update email is rendered every run and marked sendable only from the
  afternoon run, and only when there are games. The shared send ledger
  (`reports/nba/sent.json`) stops a rerun from sending twice.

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
round), honours games already final, and simulates the rest 10,000 times.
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

10,000 replays of the remaining schedule with live in-sim Elo, then the
play-in (7 v 8, 9 v 10, loser of the first against winner of the second)
and four best-of-seven rounds with home court to the higher seed
(2-2-1-1-1; the Finals go to the better record). Elo drives it because
the forest's inputs do not exist for future games.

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

## The ledger so far

The ledger was seeded with backdated slates for 2026-10-20 to 2026-12-03
(`run = backfill`, 325 games). Those picks read the official injury
report up to an hour before tip, which the live afternoon run cannot (the
file lags; live runs read ESPN's feed), so they flatter the live pipeline
slightly. Live picks carry `run = am` or `pm`.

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

# NBA model

A betting-blind NBA game model: an Elo engine, with each side's **raw
pre-game rating** fed to a logistic model as two separate features, plus
schedule and travel, roster make-up, and how likely each team's players
are to suit up. Regular season only; no playoff or play-in games.

    python -m nba.model.run      # rebuilds artifacts/results.json and games_features.csv

This is a model and a scored backtest. It is not wired into the site, the
slate or a daily workflow yet.

## What goes in

| Family | Features (one per side unless noted) | Source |
|---|---|---|
| Elo | `home_elo`, `away_elo` (raw ratings, not the difference) | ESPN schedule and scores, 2014-15 on |
| Schedule and travel | days of rest, back-to-back flag, games in the previous six days, miles since the last game, miles in the last seven days; `away_b2b_road` | the schedule, plus arena coordinates |
| Roster | veterans (8+ seasons of experience), All-Stars (played in last season's All-Star game) | ESPN rosters and All-Star box scores |
| Likelihood of playing | expected All-Stars playing, share of the top-8 rotation's minutes expected to be available | official NBA injury report, ESPN box scores |

All files are SportsDataverse release assets; see `data.py` for the table.

**Elo.** K = 16, home advantage 55 points, 0.7 carried
across the off-season, FiveThirtyEight's margin-of-victory multiplier.
Tuned by log loss on 2015-16 to 2024-25; the two evaluation seasons were
never shown to the tuner.

**Likelihood of playing.** A logistic model of "did he play" on the last
injury-report status at least an hour before tip, whether it is the
second night of a back-to-back, experience, All-Star status and recent
minutes. Fitted on 2023-24 and 2024-25 (87,723 player-games) and
applied, unchanged, to the two evaluation seasons, where it scores
0.310 log loss and 85.2% accuracy on 53,082 player-games.
How often rotation players (15+ recent minutes) actually played, by status:

| Last report status | Played | Player-games |
|---|---|---|
| Not listed | 91.6% | 25,192 |
| Available | 95.6% | 1,675 |
| Probable | 94.8% | 289 |
| Questionable | 64.2% | 676 |
| Doubtful | 0.0% | 94 |
| Out | 0.0% | 7,796 |

All-Stars on a roster played 58.8% of second nights of back-to-backs
(444 player-games) against 66.9% of other games. That is the
pattern Tom Haberstroh has written about (star availability near 60% and
worst on back-to-backs), and it is why the play model has back-to-back
terms for veterans and All-Stars. Both shares include long-term injuries.

## Results: last season and this season

1,511 regular-season games: 1,230 from 2025-26 and 281 from 2026-27 (through
the latest final in the data). Home teams won 54.7%. Lower log loss is
better; 0.693 is a coin flip.

### 1. Shuffled 60 / 20 / 20, both seasons mixed

906 train, 302 validation, 303 test, stratified by season. The
regularisation strength was picked on the validation set.

| Model | Train log loss | Validation log loss | Test log loss | Test accuracy |
|---|---|---|---|---|
| Home-court rate only | | 0.6888 | 0.6886 | 54.8% |
| Elo engine's own probability | | 0.6182 | 0.5904 | 70.0% |
| Elo only (home Elo, away Elo) | 0.5996 | 0.6191 | 0.5907 | 69.0% |
| + schedule and travel | 0.5915 | 0.6135 | 0.5936 | 70.6% |
| + veterans and All-Stars | 0.5915 | 0.6169 | 0.6055 | 69.3% |
| + likelihood of playing | 0.5832 | 0.6206 | 0.6056 | 64.0% |

One 303-game test set is noisy: its log loss moves by about 0.02 from one
shuffle to the next, more than the gaps between these rows. The
cross-validation below is the steadier read.

### 2. Repeated cross-validation of the same pool

5-fold, 20 repeats, stratified by season and result.

| Model | Log loss | Accuracy | vs Elo only | Better than Elo only in |
|---|---|---|---|---|
| Home-court rate only | 0.6888 | 54.7% | | |
| Elo engine's own probability | 0.6014 | 67.9% | | |
| Elo only (home Elo, away Elo) | 0.6023 | 68.5% |  |  |
| + schedule and travel | 0.6029 | 68.1% | +0.0006 | 8 of 20 repeats |
| + veterans and All-Stars | 0.6053 | 68.0% | +0.0030 | 0 of 20 repeats |
| + likelihood of playing | 0.6005 | 68.1% | -0.0018 | 18 of 20 repeats |

### 3. Forward: train on 2025-26, test on 2026-27

1,230 games to fit, 281 to test. This is the split that matches how
the model would be used.

| Model | Log loss | Accuracy |
|---|---|---|
| home-court rate only | 0.6964 | 51.2% |
| Elo engine's own probability | 0.6151 | 63.3% |
| Elo only (home Elo, away Elo) | 0.6130 | 64.1% |
| + schedule and travel | 0.6253 | 64.4% |
| + veterans and All-Stars | 0.6223 | 65.8% |
| + likelihood of playing | 0.6223 | 66.2% |

## What the results say

- **Elo does nearly all the work.** Two raw ratings get to about 0.602 log
  loss and 68% straight up over the two seasons, against 0.689 for
  home-court alone.
- **Likelihood of playing is the only addition that helps, and only a
  little.** In cross-validation it lowers log loss by about 0.002 and wins
  18 of 20 repeats. In the forward test it does not lower log loss at all
  (it does pick more winners, 66.2% against 64.1%, on 281 games).
- **Schedule, travel, veterans and All-Star counts add nothing measurable
  on 1,500 games.** Their effects are real but small, and the Elo ratings
  already absorb most of what a roster is.
- The largest standardised weights in the full model: `home_elo` +0.36, `away_elo` -0.34, `home_avail` +0.25, `away_avail` -0.17, `away_all_stars` -0.10, `home_all_stars_exp` +0.10.

## Known limits

- **Sample.** Two seasons is 1,511 games. Effects the size of a
  back-to-back need several seasons to show up reliably; the schedule and
  roster features can be built back to 2014-15, the injury report back to
  2022-23.
- **All-Stars** are players who appeared in last season's All-Star game.
  A selected player who sat out injured is missed, because the box score
  is the only free machine-readable list.
- **Availability weights minutes, not quality.** A star and a
  30-minute role player count the same per minute. Weighting by a player
  value number is the obvious next step.
- **Injury-report timing.** The model uses the last report at least an
  hour before tip. A pick made the morning of a game would see an earlier,
  less certain report.
- **Not compared with the betting market yet.** The repo has NBA odds
  snapshots for both seasons; lining the closing consensus up against
  these probabilities is the comparison that matters and has not been run.

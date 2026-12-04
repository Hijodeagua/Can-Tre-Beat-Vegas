# Columns of the round 5 files

SELECTION columns chose a learner or an arm; REPORT ONLY columns never chose anything.

## round5_results.csv

One row per model: every walk-forward play model, then every game-model arm with the earlier rounds' reference rows.

| Column | Meaning |
|---|---|
| `stage` | play model or game model. |
| `model` | Model id. Play models: version/learner/rows it was fitted on (`counts/...` are the count study). Game models: the arm. |
| `label` | Plain-language name. |
| `source` | brief = asked for in the brief; mine = an addition of mine; reference, earlier round, market = comparison rows. |
| `learner` | logistic, boosting, or random forest. |
| `inputs` | Number of input columns. |
| `chosen` | Play models: the learner the training seasons preferred for that version (pooled model). Game models: the arm named "the new model". |
| `selection_log_loss` | SELECTION. Play models: walk-forward log loss on 2022-23 to 2024-25. Game models: forward-chained log loss on the same seasons (mean of five forest seeds). |
| `selection_seed_sd` | Game models: spread of that number over the five seeds. |
| `selection_vs_refit` | Game models: training-season log loss minus the refitted round 2 best, paired. Negative = better. |
| `selection_vs_refit_se` | Standard error of that difference. |
| `test_n` | REPORT ONLY. Rows scored: star rows of the 1,511 test games (play), or test games (game). |
| `test_log_loss` | REPORT ONLY. Log loss on them. |
| `test_brier` | REPORT ONLY. Brier score. |
| `test_accuracy` | REPORT ONLY. Share called right at 50%. |
| `n_top` | Play models: test rows of the team's top player. |
| `log_loss_top` | Play models: log loss on those rows. |
| `brier_top` | Play models: Brier score on those rows. |
| `n_second` | Play models: test rows of the second player. |
| `log_loss_second` | Play models: log loss on those rows. |
| `brier_second` | Play models: Brier score on those rows. |
| `n_third` | Play models: test rows of the third player. |
| `log_loss_third` | Play models: log loss on those rows. |
| `brier_third` | Play models: Brier score on those rows. |
| `accuracy_2025_26` | Game models: accuracy on the 1,230 games of 2025-26. |
| `accuracy_2026_27` | Game models: accuracy on the 281 games of 2026-27 to date. |
| `lined_games` | Game models: test games with a closing line. |
| `lined_log_loss` | Game models: log loss on those games. |
| `lined_accuracy` | Game models: accuracy on those games. |
| `vs_round2` | Game models: test log loss minus the round 2 best forest's (as saved in round4_games.csv), paired bootstrap. Negative = better. |
| `vs_round2_se` | Standard error of that difference. |
| `vs_round2_lined` | The same on the games with a line. |
| `vs_round2_lined_se` | Standard error of that difference. |
| `vs_closing_line` | Game models: log loss minus the closing line's on the games with a line. Negative = better than the line. |
| `vs_closing_line_se` | Standard error of that difference. |
| `test_log_loss_seed_mean` | Game models: mean test log loss over five forest seeds (the headline number is the seed every earlier round used). |
| `test_log_loss_seed_sd` | Spread over those seeds. |

## round5_star_games.csv

One row per star per team game from 2022-23 on (36,948 rows). Every chance is from a model fitted on earlier weeks only.

| Column | Meaning |
|---|---|
| `game_id` | ESPN game id. |
| `date` | US-eastern date of the game. |
| `season` | Season by end year (2026 = 2025-26). |
| `team` | The star's team. |
| `opponent` | The other team. |
| `home` | 1 if his team is at home. |
| `athlete_id` | ESPN athlete id. |
| `player` | Name. |
| `rank` | His rank on the team that night by rating: 1, 2 or 3. |
| `rating` | The rating he was ranked on, as of the first of the month. |
| `status` | Tonight's status in the last report at least an hour before tip; None = not listed. |
| `reason` | The report's reason text, when listed. |
| `body_part` | Body part read from the reason. |
| `played` | TARGET. 1 if he logged a minute, 0 if not; blank for a game not played yet. |
| `in_test` | 1 if the game is one of the 1,511 test games. |
| `p_report` | Chance he plays, report-only model (weekly walk-forward). |
| `p_history` | Chance he plays, history-only model: nothing from tonight's report. |
| `p_full` | Chance he plays, full model. |
| `p_day_before` | Mine: history plus the previous day's report. |
| `p_tonight` | Mine: everything on tonight's report and no history. |
| `swing` | Points of team margin his absence is estimated to cost (shrunk on/off swing), from earlier games only. |
| `rating_swing` | The same from the rating alone: rating above replacement times his share of a game. |
| `swing_games` | Games the on/off evidence behind `swing` is worth. |

## round5_star_out.csv

One row per star-out group per model, on the test games with a closing line.

| Column | Meaning |
|---|---|
| `group` | Round 4's `trait_star_out` (a top-24 player by rating sat), plus `any star out` and `all games`. |
| `model` | round2 = round 2 best forest, new = this round's new model, closing = closing line, blend = round 4 best blend, others = named arms. |
| `games` | Games in the group. |
| `hit_rate` | Share of winners picked. |
| `hit_rate_se` | Its standard error. |
| `log_loss` | Log loss in the group. |
| `log_loss_vs_round2`, `log_loss_vs_round2_se` | Log loss minus round 2 best's on the same games, paired bootstrap, and its standard error. |
| `hit_rate_vs_round2`, `hit_rate_vs_round2_se` | The same for the hit rate. |
| `log_loss_vs_closing_line`, `hit_rate_vs_closing_line` (+ `_se`) | The same against the closing line. |

## round5_swing_stars.csv

One row per star with test games both played and sat.

| Column | Meaning |
|---|---|
| `athlete_id`, `player`, `team` | Who, and the team he had most of those games with. |
| `rank` | His usual rank on the team in those games. |
| `games_played`, `games_sat` | Test games he played and sat while one of the team's three stars. |
| `weight` | Games his on/off difference is worth: played x sat / (played + sat), summed over team-seasons. |
| `actual` | Team's adjusted margin when he played minus when he sat, inside each team-season. |
| `actual_se` | Rough standard error of `actual`. |
| `predicted` | The shrunk swing as it stood at his first test game of each team-season. |
| `predicted_when_sat` | Mean of the estimate over the games he sat (it updates through a season). |
| `predicted_prior` | The scaled rating swing alone. |
| `predicted_rating` | The plain rating swing (unscaled). |
| `predicted_raw` | His raw on/off swing from earlier seasons, unshrunk. |

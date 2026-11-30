# Columns of round3_results.csv

One row per game model fitted in round 3. SELECTION columns chose things; REPORT ONLY columns never did.

| Column | Meaning |
|---|---|
| `id` | Unique model id; the prefix is the phase. |
| `phase` | C windows, D grid, D refit, D refit era (the refitted models again on era-relative stats) or reference. |
| `model` | Phase C and reference: which feature set. |
| `window` | Training seasons before the test seasons (a count, or 'all'). |
| `arm` | raw, era-relative, raw + decay or era-relative + decay. |
| `half_life` | Seasons after which a training game counts half as much; blank = every game equal. |
| `availability` | Reference rows: report-based, report-free or none. |
| `families` | Phase D: the families in the model, joined by +. |
| `n_families` | Phase D: number of families. |
| `has_elo` | Phase D: whether Elo is in the model. |
| `n_features` | Number of input columns. |
| `trees` | Trees in the forest. |
| `row_share` | Phase D grid: share of the training games each tree is grown on (blank = all of them). |
| `train_first` | First training season (end year). |
| `train_last` | Last training season (end year). |
| `train_seasons` | Number of training seasons. |
| `train_games` | Number of training games. |
| `cv_log_loss` | SELECTION. Phase C: log loss on 2023-24 and 2024-25, each predicted by the same recipe fitted to the seasons before it. Phase D: pooled over five season-forward folds (2020-21 to 2024-25). Never the test games. |
| `cv_accuracy` | Accuracy on the same held-out training seasons. |
| `cv_margin_mae` | Margin error on the same held-out training seasons, points. |
| `cv_games` | Games behind the selection score. |
| `cv_folds` | Folds behind the selection score. |
| `test_log_loss` | REPORT ONLY. Log loss on the 1,511 test games. |
| `test_brier` | REPORT ONLY. Brier score on the test games. |
| `test_margin_mae` | REPORT ONLY. Mean absolute margin error on the test games, points. |
| `test_accuracy` | REPORT ONLY. Accuracy on the test games. |
| `acc_2025_26` | REPORT ONLY. Accuracy on 2025-26. |
| `acc_2026_27` | REPORT ONLY. Accuracy on 2026-27 to date. |
| `close_subset_log_loss` | REPORT ONLY. Log loss on the test games with a closing line. |
| `closing_line_log_loss` | The closing line's own log loss on those games. Never a feature. |
| `close_subset_games` | Test games with a closing line. |
| `features` | The input columns, space separated. |

# Columns of round3_play_weekly.csv

One row per week of the play model's walk-forward.

- week: the Monday that starts the week
- season: end year
- players: candidate player-games scored that week
- play_rate: share who played
- log_loss_*, brier_*, accuracy_*: for logistic, boosting, base (league base rate so far) and rule (played-last-game rates so far), each fitted only on earlier weeks

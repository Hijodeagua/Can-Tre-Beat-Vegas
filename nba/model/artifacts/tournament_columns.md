# Columns of tournament_results.csv

One row per model fitted in round 2. Columns marked SELECTION were used to choose;
columns marked REPORT ONLY were never used to choose anything.

| Column | Meaning |
|---|---|
| `id` | Unique model id; the prefix is the phase. |
| `phase` | Which experiment the model belongs to. |
| `family` | Phase 1 and the Elo-error round: the family under test. |
| `variant` | Phase 1: the version of that family. |
| `context` | Phase 1: alone, with Elo (raw home and away Elo added), or swapped into all-in in place of the full family. |
| `variant_features` | Phase 1: number of columns in the variant itself. |
| `families` | Phase 2 and later: the families in the model, joined by +. 'none' is the no-feature base rate. |
| `n_families` | Number of families in the model. |
| `has_elo` | Whether the Elo family is in the model. |
| `label` | Free-text name for one-off models. |
| `n_features` | Number of input columns. |
| `trees` | Trees in the forest (100 = light, 500 = full size). |
| `seed` | Forest seed when it is not the default. |
| `drop_season` | Stability round: the training season left out (end year). |
| `train_seasons` | Seasons the scored model was fitted on (end years). |
| `target` | margin (the usual model) or elo_error (actual margin minus Elo's forecast). |
| `cv_log_loss` | SELECTION. Cross-validated log loss inside the training seasons (forward-chained folds). The only number used to choose champions and rank models. |
| `cv_accuracy` | Cross-validated accuracy. Not used to choose. |
| `cv_margin_mae` | Cross-validated mean absolute error of the margin, points. Not used to choose. |
| `test_log_loss` | REPORT ONLY. Log loss on the 1,511 test games. |
| `test_brier` | REPORT ONLY. Brier score on the test games. |
| `test_margin_mae` | REPORT ONLY. Mean absolute margin error on the test games, points. |
| `test_accuracy` | REPORT ONLY. Accuracy on all test games. |
| `acc_2025_26` | REPORT ONLY. Accuracy on the 1,230 games of 2025-26. |
| `acc_2026_27` | REPORT ONLY. Accuracy on the 281 games of 2026-27. |
| `close_subset_log_loss` | REPORT ONLY. The model's log loss on the test games that have a closing line. |
| `closing_line_log_loss` | The closing line's own log loss on those games (no vig). Never a feature. |
| `close_subset_games` | Number of test games with a closing line. |
| `cv_r2` | Elo-error round: share of Elo's squared error explained, cross-validated. |
| `test_r2` | Elo-error round: the same on the test games. |
| `cv_resid_mae` | Elo-error round: mean absolute error left after the model, cross-validated. |
| `cv_resid_mae_elo` | Elo-error round: Elo's own mean absolute error on the same games. |
| `test_resid_mae` | Elo-error round: error left after the model, test games. |
| `test_resid_mae_elo` | Elo-error round: Elo's own error, test games. |
| `features` | The input columns, space separated. |

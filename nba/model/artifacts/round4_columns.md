# Columns of round4_blends.csv

One row per blend (and per single reference model).
SELECTION columns chose the best blend; REPORT ONLY columns never chose anything.

| Column | Meaning |
|---|---|
| `id` | Unique blend id. |
| `kind` | single model, simple average, round 2 + round 3, family specialist, stack, specialist average, specialist pair, mixed learners, or one of my additions. |
| `label` | Short name used in the charts. |
| `n_members` | Models in the blend. |
| `members` | Member ids, separated by '; '. r2/ and r3/ are grid models, ref/ reference models, spec/<family>/<rank> a family variant, specialist/<family> the average of that family's five variants, learn/ the boosted and logistic versions. |
| `weights` | Weight on each member, same order. Stack rows give each member's influence: its logistic coefficient times the spread (standard deviation) of its log-odds. |
| `learned` | What the blend had to learn from the out-of-fold predictions: nothing, one weight, stack weights, or members and weights. |
| `val_log_loss` | SELECTION. Log loss on the 2,460 training games of 2023-24 and 2024-25, from out-of-fold member predictions. Blends that learn something are cross-fitted between the two seasons, so no game scores a blend it helped fit. |
| `val_accuracy` | Accuracy on the same games. |
| `test_log_loss` | REPORT ONLY. Log loss on the 1,511 test games. |
| `test_brier` | REPORT ONLY. Brier score on the test games. |
| `test_accuracy` | REPORT ONLY. Accuracy on the test games. |
| `acc_2025_26` | REPORT ONLY. Accuracy on 2025-26. |
| `acc_2026_27` | REPORT ONLY. Accuracy on 2026-27 to date. |
| `close_subset_log_loss` | REPORT ONLY. Log loss on the test games with a closing line. |
| `closing_line_log_loss` | The closing line's own log loss on those games. Never a member of any blend. |
| `vs_best_single` | Test log loss minus the best single model's (best by validation), paired bootstrap. Negative = the blend is better. |
| `vs_best_single_se` | Standard error of that difference. |
| `vs_closing_line` | Log loss minus the closing line's on the games with a line. Negative = better than the line. |
| `vs_closing_line_se` | Standard error of that difference. |
| `top_n` | Simple averages: models taken from each grid. |
| `source` | Simple averages: r2, r3 or both. |
| `family` | Specialist rows: the family (first family of a pair). |
| `family_b` | Specialist pairs: the second family. |

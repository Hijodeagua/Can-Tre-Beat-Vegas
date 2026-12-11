# NBA model round 5: the star absence sub-model

Test set: the same 1,511 games as rounds 1 to 4 (1,230 from 2025-26, 281 from 2026-27 to date). Nothing in this report was chosen on them: learners, the shrinkage and the game-model arm were all chosen on 2022-23 to 2024-25. Lower log loss and Brier score are better. "±" is one standard error.

## Summary

**What was built.** For each team's three best players by rating, on every game since 2021-22: (1) a model of whether he plays tonight, in three versions (tonight's report only, everything except tonight's report, and everything); (2) an estimate of the points of margin the team loses when he sits, from earlier games only; (3) team features made from the two, fed to the round 2 best forest. Everything is scored on the same 1,511 test games as the earlier rounds.

**The short answer.** The sub-model itself works: the play chances are sharp and well calibrated, and the swing it predicts when a star sits (2.1 points) is close to what happened (2.3 ± 0.5). Fed into the game model it moves the test log loss from 0.5899 to 0.5882 (-0.0017 ± 0.0015: better, but by less than two standard errors). The closing line is still 0.0158 ahead on the 1,214 games it prices (it was 0.0170 ahead). In games with a star out the gap to the line went from 0.0231 to 0.0203: no different within one standard error.

| Rows scored | n | Report only: log loss | Brier | History only: log loss | Brier | Full: log loss | Brier |
|---|---|---|---|---|---|---|---|
| Top player | 3,022 | 0.0941 | 0.0216 | 0.3033 | 0.0885 | 0.0500 | 0.0135 |
| Second player | 3,022 | 0.1862 | 0.0476 | 0.3157 | 0.0941 | 0.0794 | 0.0234 |
| All three | 9,066 | 0.1554 | 0.0390 | 0.3205 | 0.0949 | 0.0744 | 0.0214 |

1. **Play model.** On all three stars the full model's log loss is 0.0744 against 0.1554 for the report alone (-0.0809 ± 0.0187) and 0.3205 for history alone. The full model's worst calibration gap in any bucket of 100 or more rows is 6.4% (report only 9.8%, history only 6.5%). One pooled model for ranks 1 to 3 was at least as good as a model per rank for the full and history versions and made no difference for the report-only version, so pooling is kept.
2. **By tonight's status.** Out and Doubtful rows are settled by the report alone. On Questionable rows the full model beats the report alone by -0.0286 ± 0.0188, and the history inputs' own share of that (full against a model with every detail of tonight's report and no history) is -0.0186 ± 0.0185 on the test rows and -0.0084 ± 0.0096 on the training seasons: **history inputs do not clearly earn their place on Questionable rows.** They earn it on Not listed rows (-0.1267 ± 0.0277), but 71% of that gain is on players who average under 20 minutes or have already missed three games in a row without being listed: it is about who is in the rotation, not about who is hurt (see finding 7).
3. **Inputs.** The five most important inputs of the full model are: Tonight: Out, Minutes, last 7 days, Status the day before, Share of season games played, Tonight: Questionable. By group: Tonight's report (4.42), Recent workload (0.80), Injury-report history (0.14), Team and incentives (0.11), Player (0.07), Schedule (0.01) (mean absolute SHAP). None of the 18 injury-report count variations matters: the best one added alone to the history model (Listed Questionable, last 30 days) lowers the log loss by 0.00013 ± 0.00016 and all 18 together raise the log loss by 0.00015 ± 0.00032. What carries the report history is the status for the last game and the days since he was last listed, not any count.
4. **Swing.** Predicted against actual on the test seasons: top player 2.8 against 3.1 ± 0.9, second 2.0 against 2.0 ± 1.0, third 1.4 against 1.7 ± 1.0. The half-size problem was never in the rating: a point of rating swing has been worth 0.81 points of real swing, so doubling it overshoots. It was in how little the forest moved. Round 4's check, repeated: when a top-24 star sits the round 2 forest expects 1.7 points, the new model 2.6, and the actual swing is 3.7 ± 0.8: 46% of the shortfall is closed.
5. **Game model.** The arm with the best training-season score is "Round 2 margin, corrected for points lost" (an addition of mine); the best of the brief's own arms is "+ expected points lost". Test log loss 0.5882 against 0.5899 for round 2 best (-0.0017 ± 0.0015); on the lined games 0.5729 against 0.5741 and 0.5571 for the closing line (+0.0158 ± 0.0052 behind it). Replacing the availability family instead of adding to it is worse (+0.0015 ± 0.0016).
6. **Star-out gap.** With any star out (406 lined games) the log loss is 0.5924 for round 2 best, 0.5897 for the new model and 0.5693 for the line; winners picked 68.0%, 67.7% and 69.0%. The new model's change there is -0.0027 ± 0.0037. The gain is concentrated in the 46 games with stars out on both sides (-0.0260 ± 0.0095). Worth knowing: the line's lead is 0.0139 even with no star out, so the extra lead in star-out games accounts for only about 0.003 of the 0.017 overall gap. Star absences were never most of the gap.
7. **A flaw in the star rule, flagged.** With the box plus-minus stand-in as the rating, "top three by rating" picks low-minute players with good per-minute numbers: 13.6% of test star rows belong to players averaging under 20 minutes over their last ten games. They sit as coach's decisions without ever being listed, which is why "Not listed" stars play only 94.6% of the time and why the history inputs look so useful there. A side run that ranks stars by rating times minutes (section 7) cuts that share to 9.0% and tells the same story: full play model 0.0591, and the same game-model arm changes the test log loss by -0.0007 ± 0.0017.

## 1. Checks before building

* **Round 2 best forest.** As saved in `round4_games.csv`: log loss 0.5899 on the 1,511 test games (1,230 from 2025-26, 281 from 2026-27) and 0.5741 on the 1,214 with a closing line (closing line 0.5571; round 4 best blend 0.5891 and 0.5727). Refitted here from round 2's frame with the same 43 features and seed: 0.5899 and 0.5741. The largest difference in any one game's probability between the refit and the saved column is 0.0085; every comparison below uses the saved column.
* **Star-out hit rates.** Recomputed from `round4_games.csv` on the lined games:

| Group | Games | Round 2 best | Round 4 best blend | Closing line |
|---|---|---|---|---|
| No star out | 808 | 71.8% | 73.3% | 71.4% |
| Home star out | 167 | 75.4% | 73.1% | 70.1% |
| Away star out | 193 | 64.2% | 63.7% | 67.9% |
| Stars out on both sides | 46 | 56.5% | 56.5% | 69.6% |

  Round 4's star-out trait, rebuilt here from the earlier rounds' own code, matches the saved column on 100.00% of the test games.
* **Status rates.** The README's table (rotation players of the test games, last report an hour before tip), rerun with the code that made it:

| Status | Played | Rows |
|---|---|---|
| Not listed | 91.6% | 25,192 |
| Available | 95.6% | 1,675 |
| Probable | 94.8% | 289 |
| Questionable | 64.2% | 676 |
| Doubtful | 0.0% | 94 |
| Out | 0.0% | 7,796 |

  The same split on this round's star rows (three per team per test game):

| Status | Played | Rows |
|---|---|---|
| Not listed | 94.6% | 5,716 |
| Available | 97.1% | 414 |
| Probable | 98.3% | 115 |
| Questionable | 72.5% | 222 |
| Doubtful | 0.0% | 19 |
| Out | 0.0% | 2,580 |

## 2. Part A: stars and rows

One row per star per team game: 44,394 rows, 38,766 of them with a result. The target is `played`: 1 if he logged a minute in the box score.

| Season | Rows with a result | Share who played | Use |
|---|---|---|---|
| 2021-22 | 7,380 | 68.1% | warm-up: fitted on, never scored |
| 2022-23 | 7,380 | 73.1% | training seasons (walk-forward; choose learners here) |
| 2023-24 | 7,380 | 73.2% | training seasons (walk-forward; choose learners here) |
| 2024-25 | 7,380 | 70.1% | training seasons (walk-forward; choose learners here) |
| 2025-26 | 7,380 | 65.0% | test |
| 2026-27 | 1,866 | 75.4% | test |

* **Stars** are the three best players on the roster by rating, the rating being the latest one dated on or before the first of the month, with the rank (1, 2, 3) recorded. Who counts changes only when the month or the roster does, never because somebody got hurt.
* **Rating.** No DARKO export is in `data/nba/darko/`, so the rating is the earlier rounds' stand-in: box plus-minus stand-in (last season's box plus-minus, shrunk toward replacement for low minutes).
* **Rosters** have no dated source, so each one is rebuilt before every game from three kinds of dated evidence: a line in an earlier box score, a line on an injury report published before the cut-off, and the date in the league roster file's "how acquired" text. A player belongs to the team of his newest evidence for as long as it is no older than the team's tenth game back. A long-term injury stays on the roster because the team keeps listing him.
* **Seasons.** The injury-report files reach back to 2021-22, a season further than the brief assumed, so 2021-22 is the warm-up and the first scored week has a full season behind it.

Things found on the way, each of which changes how the numbers should be read:

1. **Low-minute "stars".** 13.6% of test star rows belong to players averaging under 20 minutes over their last ten games (7.3% of top-player rows, 14.0% of second, 19.5% of third). Box plus-minus is a per-minute rate, so a backup centre with a good one outranks a 34-minute starter. The brief's rule is kept as the main run; a side run ranks by rating times minutes.
2. **October ratings in the earlier rounds are a season stale.** Earlier rounds date the stand-in at opening night, and the as-of-the-first-of-the-month rule then cannot see it until November: October games use the rating from two seasons back, and October 2022 has none at all (every player at replacement level). For the star rows here the rating is dated the day after the regular season it was measured in ended, which fixes it. Earlier rounds' code and features are untouched.
3. **Ghost rows.** A player who is waived and signs nowhere stays on his old roster for up to ten games, and ESPN box scores sometimes carry a departed player as a DNP. They are a small share of rows and they sit without being listed, which the history inputs pick up.
4. **Most absences are long ones.** 28.5% of test star rows are listed Out (36.4% of top-player rows), and 40.1% of those Out rows belong to a player who had already missed ten or more games in a row (65.3% three or more). Under the brief's rule a star does not stop being a star because he is hurt, so a player out for the season is his team's top player all season. Those games are easy for the play model and mostly old news to the game model, whose Elo and efficiency numbers have long since absorbed the absence.

## 3. Part B: inputs

110 inputs in six groups, every one known an hour before tip. A value comes from games that tipped earlier or from a report published at least 60 minutes before this game's tip (the same cut-off as `features.py`). The full list with plain names is in the appendix.

| Group | Inputs | What is in it |
|---|---|---|
| Player | 13 | Age, rating, rank, seasons with the team and in the league, position, height, weight, weight per inch, career minutes, games missed last season. |
| Injury-report history | 21 | Times listed in the last 7, 14, 30 and 60 days, this season, last season and the last two; the same by status; separate stints as well as listed days; share of listed games he then played; days since last listed; status for the last game. |
| Tonight's report | 31 | Status in the last report before the cut-off; the previous day's status and whether tonight is an upgrade or downgrade; reason (injury, illness, rest, other) and body part; days since the same body part was last listed; other stars Out or Questionable tonight. |
| Recent workload | 14 | Played the last game, games missed in a row, games since returning, minutes in the last 7 and 14 days, season minutes per game, a sharp minutes drop, round 3's durability rating. |
| Schedule | 12 | Back-to-back and which night, home or road, third game in four nights, fourth in six, miles from the home arena and since the last game, time zones crossed, altitude (Denver, Utah). |
| Team and incentives | 19 | Share of healthy players the team rested on back-to-backs last season, conference standing, national TV, games still needed for 65, games left, other stars who missed the last game, clinched, eliminated, lottery position, Elo edge. |

* **Position, height and weight** come from the league's public roster file (already in the data release the earlier rounds use), so nothing was left out.
* **National TV** comes from the broadcast column of the public schedule file.
* **The raw team label** is not an input of any of the three versions. It is tested as its own arm in Part C.
* **Counts for seasons the report files do not reach** are left blank rather than zero: the last-season counts are complete from 2022-23 and the two-season counts from 2023-24.
* Additions of mine inside the groups: minutes per game over his last ten games, share of the team's last 20 games he played, games in a row listed, whether the reason mentions surgery or a tear (or only soreness), days on the report in the current stint, first night of a back-to-back, visiting at altitude, games he can still miss and reach 65, and "late and losing" (season progress times how far under .500 the team is).

## 4. Part C: will he play?

Three versions of one model, so the worth of each kind of input shows:

* **Report only**: tonight's status and nothing else (5 inputs). The baseline.
* **History only**: every input except the group that reads tonight's report (79 inputs). It could run the day before.
* **Full**: everything (110 inputs).

Three more of mine sit beside them: **day before** (history plus the previous day's report), **tonight's report, every detail** (the whole tonight group and no history, to isolate what history adds) and **full + team label** (the raw 30-level team, to see whether it overfits).

Each is fitted as a logistic regression and as gradient boosting, pooled over ranks 1 to 3 with rank as an input. Every chance comes from a weekly walk-forward loop: 125 weekly refits from October 2022, each fitted only on rows from earlier weeks. The learner of each version is the one with the lower walk-forward log loss on 2022-23 to 2024-25; the test rows choose nothing.

| Version | Logistic | Boosting | Chosen |
|---|---|---|---|
| Report only | 0.1609 | 0.1617 | logistic |
| History only | 0.3332 | 0.3171 | boosting |
| Full | 0.1029 | 0.0965 | boosting |
| Day before | 0.2445 | 0.2109 | boosting |
| Full + team label | 0.1047 | 0.0964 | boosting |
| Tonight's report, every detail | 0.1588 | 0.1583 | boosting |

### Scores on the test rows

9,066 star rows: six per game on the 1,511 test games.

| Version | Rows | n | Played | Log loss | Brier | Called right |
|---|---|---|---|---|---|---|
| Report only | Top player | 3,022 | 60.9% | 0.0941 | 0.0216 | 97.6% |
| Report only | Second player | 3,022 | 69.7% | 0.1862 | 0.0476 | 95.0% |
| Report only | Third player | 3,022 | 70.7% | 0.1858 | 0.0477 | 94.7% |
| Report only | All three | 9,066 | 67.1% | 0.1554 | 0.0390 | 95.8% |
| History only | Top player | 3,022 | 60.9% | 0.3033 | 0.0885 | 88.3% |
| History only | Second player | 3,022 | 69.7% | 0.3157 | 0.0941 | 87.3% |
| History only | Third player | 3,022 | 70.7% | 0.3424 | 0.1021 | 86.6% |
| History only | All three | 9,066 | 67.1% | 0.3205 | 0.0949 | 87.4% |
| Full | Top player | 3,022 | 60.9% | 0.0500 | 0.0135 | 98.1% |
| Full | Second player | 3,022 | 69.7% | 0.0794 | 0.0234 | 96.8% |
| Full | Third player | 3,022 | 70.7% | 0.0939 | 0.0272 | 96.2% |
| Full | All three | 9,066 | 67.1% | 0.0744 | 0.0214 | 97.0% |

![Play-model log loss by rank](artifacts/round5_play_log_loss.png)

Log loss of each version on the top, second and third player's rows. The report alone is twice as good on the top player as on the others, because a team's best player is rarely a healthy scratch; the full model closes most of that difference.

![Play-model Brier score by rank](artifacts/round5_play_brier.png)

The same comparison in Brier score. The order of the versions is the same on every rank.

My three extra versions, all three stars:

| Version | Learner | Log loss | Brier |
|---|---|---|---|
| Day before | boosting | 0.2000 | 0.0587 |
| Tonight's report, every detail | boosting | 0.1548 | 0.0389 |
| Full + team label | boosting | 0.0746 | 0.0214 |

The previous day's report is worth -0.1205 ± 0.0076 over history alone, about half of what the final report is worth. A day-before forecast is possible but much blunter.

### Did pooling help?

The same version fitted on one rank's rows alone, against the pooled model scored on that rank. Negative means the pooled model is better. Standard errors resample whole players, because one player's games are not independent.

| Version | Rows | Pooled | Rank-specific | Difference, test | Difference, training seasons |
|---|---|---|---|---|---|
| Report only | Top player | 0.0941 | 0.0923 | +0.0018 ± 0.0067 | +0.0085 ± 0.0026 |
| Report only | Second player | 0.1862 | 0.1846 | +0.0016 ± 0.0038 | -0.0001 ± 0.0025 |
| Report only | Third player | 0.1858 | 0.1848 | +0.0010 ± 0.0042 | +0.0001 ± 0.0015 |
| History only | Top player | 0.3033 | 0.3042 | -0.0008 ± 0.0027 | -0.0039 ± 0.0023 |
| History only | Second player | 0.3157 | 0.3221 | -0.0064 ± 0.0020 | -0.0027 ± 0.0016 |
| History only | Third player | 0.3424 | 0.3486 | -0.0062 ± 0.0023 | -0.0050 ± 0.0022 |
| Full | Top player | 0.0500 | 0.0545 | -0.0045 ± 0.0044 | -0.0055 ± 0.0020 |
| Full | Second player | 0.0794 | 0.0845 | -0.0051 ± 0.0031 | -0.0085 ± 0.0024 |
| Full | Third player | 0.0939 | 0.0938 | +0.0001 ± 0.0014 | -0.0095 ± 0.0026 |

![Pooled against rank-specific](artifacts/round5_pooling.png)

**Pooling helped the full model.** On the training seasons the pooled model is better by 0.0055 on the top player and 0.0085 on the second (both more than two standard errors), and the test rows agree in sign. The history-only version is the same story. The one exception is the report-only version on the top player, where a model of his own is better by 0.0085 on the training seasons: with nothing but the status to go on, a rank input cannot say that a not-listed top player almost always plays while a not-listed third player sometimes does not, and a separate model can.

### Calibration

![Calibration, top player](artifacts/round5_calibration_top.png)

Top player: predicted chance against the share who played, in ten buckets. On the diagonal is perfect. Largest gap in a bucket of 100 or more rows: report only 1.9%, history only 7.8%, full 0.5%.

![Calibration, second player](artifacts/round5_calibration_second.png)

Second player: predicted chance against the share who played, in ten buckets. On the diagonal is perfect. Largest gap in a bucket of 100 or more rows: report only 1.8%, history only 12.5%, full 0.4%.

![Calibration, all three](artifacts/round5_calibration.png)

All three: predicted chance against the share who played, in ten buckets. On the diagonal is perfect. Largest gap in a bucket of 100 or more rows: report only 9.8%, history only 6.5%, full 6.4%.

Calibration table, top player:

| Predicted chance | Report only: n | predicted | played | History only: n | predicted | played | Full: n | predicted | played |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 to 0.1 | 1,107 | 0.0% | 0.0% | 678 | 4.5% | 2.7% | 1,105 | 0.1% | 0.0% |
| 0.1 to 0.2 | 0 | — | — | 166 | 14.5% | 12.0% | 5 | 16.4% | 0.0% |
| 0.2 to 0.3 | 0 | — | — | 78 | 24.7% | 21.8% | 9 | 25.9% | 11.1% |
| 0.3 to 0.4 | 0 | — | — | 50 | 35.3% | 24.0% | 10 | 35.6% | 50.0% |
| 0.4 to 0.5 | 0 | — | — | 54 | 45.4% | 59.3% | 16 | 45.3% | 31.2% |
| 0.5 to 0.6 | 0 | — | — | 91 | 55.2% | 60.4% | 17 | 53.9% | 47.1% |
| 0.6 to 0.7 | 76 | 62.7% | 67.1% | 110 | 65.1% | 57.3% | 35 | 65.5% | 57.1% |
| 0.7 to 0.8 | 0 | — | — | 129 | 75.3% | 68.2% | 29 | 74.0% | 72.4% |
| 0.8 to 0.9 | 0 | — | — | 400 | 86.6% | 87.0% | 34 | 85.8% | 85.3% |
| 0.9 to 1.0 | 1,839 | 95.5% | 97.3% | 1,266 | 93.8% | 93.8% | 1,762 | 99.0% | 99.4% |

Calibration table, second player:

| Predicted chance | Report only: n | predicted | played | History only: n | predicted | played | Full: n | predicted | played |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 to 0.1 | 767 | 0.0% | 0.0% | 368 | 4.9% | 5.2% | 765 | 0.1% | 0.0% |
| 0.1 to 0.2 | 0 | — | — | 188 | 14.3% | 14.9% | 25 | 15.9% | 12.0% |
| 0.2 to 0.3 | 0 | — | — | 103 | 24.8% | 23.3% | 42 | 25.1% | 26.2% |
| 0.3 to 0.4 | 0 | — | — | 59 | 35.7% | 42.4% | 34 | 34.9% | 26.5% |
| 0.4 to 0.5 | 0 | — | — | 61 | 44.9% | 44.3% | 21 | 45.5% | 47.6% |
| 0.5 to 0.6 | 0 | — | — | 97 | 54.7% | 51.5% | 16 | 54.3% | 56.2% |
| 0.6 to 0.7 | 66 | 62.6% | 86.4% | 92 | 65.0% | 63.0% | 31 | 64.4% | 64.5% |
| 0.7 to 0.8 | 0 | — | — | 119 | 75.5% | 63.0% | 54 | 74.9% | 74.1% |
| 0.8 to 0.9 | 0 | — | — | 422 | 86.3% | 83.9% | 53 | 85.5% | 69.8% |
| 0.9 to 1.0 | 2,189 | 95.4% | 93.6% | 1,513 | 94.0% | 95.5% | 1,981 | 98.8% | 99.2% |

### By tonight's status

| Tonight's status | Rows | Played | Report only | History only | Full | Tonight, every detail | Day before |
|---|---|---|---|---|---|---|---|
| Out | 2,580 | 0.0% | 0.0003 | 0.5226 | 0.0005 | 0.0003 | 0.2796 |
| Doubtful | 19 | 0.0% | 0.0076 | 1.2233 | 0.0740 | 0.0259 | 0.6640 |
| Questionable | 222 | 72.5% | 0.6102 | 1.0125 | 0.5816 | 0.6002 | 0.8479 |
| Probable | 115 | 98.3% | 0.0883 | 0.4695 | 0.1101 | 0.0891 | 0.3178 |
| Available | 414 | 97.1% | 0.1326 | 0.6733 | 0.1140 | 0.1168 | 0.3997 |
| Not listed | 5,716 | 94.6% | 0.2112 | 0.1708 | 0.0845 | 0.2117 | 0.1204 |

![Log loss by tonight's status](artifacts/round5_log_loss_by_status.png)

Log loss of the three versions inside each status. Out and Doubtful are certainties once the report is read, and a disaster without it (history only does not know he was ruled out). Questionable is the one status where nobody does well.

![Brier score by tonight's status](artifacts/round5_brier_by_status.png)

Brier score for the four statuses where the outcome is open.

**The report-only version reproduces the known rates.** Its mean chance next to the share who played:

| Tonight's status | Rows | Report-only chance | Played |
|---|---|---|---|
| Out | 2,580 | 0.0% | 0.0% |
| Doubtful | 19 | 0.8% | 0.0% |
| Questionable | 222 | 62.7% | 72.5% |
| Probable | 115 | 98.1% | 98.3% |
| Available | 414 | 97.6% | 97.1% |
| Not listed | 5,716 | 95.2% | 94.6% |

#### Do the history inputs earn their place on Questionable rows?

Paired differences in log loss on Questionable rows only (negative = the first is better):

| Comparison | Test (222 rows) | Training seasons (1,078 rows) |
|---|---|---|
| Full against report only | -0.0286 ± 0.0188 | -0.0503 ± 0.0265 |
| Tonight's detail against report only | -0.0100 ± 0.0222 | -0.0419 ± 0.0266 |
| Full against tonight's detail: what history adds | -0.0186 ± 0.0185 | -0.0084 ± 0.0096 |
| History only against report only | +0.4024 ± 0.0647 | +0.3263 ± 0.0545 |

![Log loss on Questionable rows](artifacts/round5_questionable.png)

**Plainly: no, not clearly.** A Questionable star played 72.5% of the time on the test rows, and saying exactly that for every one of them would score 0.5880; the full model's 0.5816 is barely better. What history adds once every detail of tonight's report is in is -0.0186 ± 0.0185 on the test rows and -0.0084 ± 0.0096 on the training seasons: the right sign both times, one standard error both times. The larger part of the full model's edge over the bare status on these rows is tonight's own detail (the reason, the body part, the day-before status), not history. On their own the history inputs are far worse than the status.

#### Where the full model's gain really is

Almost all of the full model's advantage over the report is on stars who are **not listed**. Splitting those test rows by whether he is a regular (20 or more minutes a game over his last ten) and whether he has already missed three or more team games in a row:

| Not-listed star | Rows | Played | Did not play | Report only | Full | Share of the full model's gain |
|---|---|---|---|---|---|---|
| Regular, playing lately | 4,691 | 99.0% | 47 | 0.0790 | 0.0345 | 29% |
| Regular, out for 3+ games | 119 | 52.1% | 57 | 1.4777 | 0.3906 | 18% |
| Under 20 minutes a game, playing lately | 790 | 85.7% | 113 | 0.4767 | 0.2720 | 22% |
| Under 20 minutes a game, out for 3+ games | 116 | 19.8% | 93 | 2.4499 | 0.5167 | 31% |

A regular who has been playing and is not on the report plays 99.0% of the time, and no input improves much on that. 71% of the gain is in the other three rows: players who have already been out without being listed (a long absence the team stopped reporting, a player who has left) and low-minute players who are simply not in the rotation. Those are facts about who the rule calls a star, not forecasts of injury. On regulars only, the full model's edge over the report shrinks to -0.0445 ± 0.0082 (0.0473 against 0.0919).

### Which inputs matter

Two measures, both on the test rows, for a model fitted on every labelled row through 2024-25: **SHAP** (mean absolute contribution to the log-odds) and a **shuffle test** (rise in log loss when the input is scrambled among the rows, averaged over ten shuffles). For groups, SHAP values are summed inside the group row by row and the whole group is shuffled together.

| Group (full model) | Inputs | SHAP | Shuffle |
|---|---|---|---|
| Tonight's report | 31 | 4.422 | 2.0583 |
| Recent workload | 14 | 0.796 | 0.1460 |
| Injury-report history | 21 | 0.140 | 0.0114 |
| Team and incentives | 19 | 0.112 | 0.0027 |
| Player | 13 | 0.074 | 0.0021 |
| Schedule | 12 | 0.013 | 0.0002 |

| Group (history-only model) | Inputs | SHAP | Shuffle |
|---|---|---|---|
| Recent workload | 14 | 1.456 | 0.4777 |
| Injury-report history | 21 | 0.391 | 0.0244 |
| Team and incentives | 19 | 0.168 | 0.0124 |
| Schedule | 12 | 0.114 | 0.0077 |
| Player | 13 | 0.032 | 0.0004 |

![Full model, importance by group (SHAP)](artifacts/round5_importance_groups_full.png)

Tonight's report dwarfs everything else in the full model; recent workload is second.

![Full model, importance by group (shuffle)](artifacts/round5_importance_groups_full_shuffle.png)

The shuffle test agrees on the order. Schedule and the team-and-incentive group are close to nothing once the report is known.

![Full model, every input (SHAP)](artifacts/round5_importance_full.png)

Every one of the 110 inputs of the full model, ranked by SHAP. "Tonight: Out" is most of the model. After it come the minutes he has played in the last week, yesterday's status, how much of the season he has played and whether he is Questionable. 40 of the inputs have a SHAP value of exactly zero: the boosted trees never split on them (position, weight, most body parts, most schedule flags, clinched and eliminated among them).

![Full model, every input (shuffle test)](artifacts/round5_importance_full_shuffle.png)

The same inputs by the shuffle test. An input with no bar made no difference, or a difference below zero (noise), when scrambled. Both charts use a log scale, because "Tonight: Out" is a hundred times the size of the next input and would flatten everything else.

Top 20 inputs of the full model:

| Rank | Input | Group | SHAP | Shuffle |
|---|---|---|---|---|
| 1 | Tonight: Out | Tonight's report | 4.079 | 1.7616 |
| 2 | Minutes, last 7 days | Recent workload | 0.279 | 0.0153 |
| 3 | Status the day before | Tonight's report | 0.265 | 0.0076 |
| 4 | Share of season games played | Recent workload | 0.229 | 0.0110 |
| 5 | Tonight: Questionable | Tonight's report | 0.226 | 0.0212 |
| 6 | Minutes per game, last 10 | Recent workload | 0.171 | 0.0106 |
| 7 | Durability rating | Recent workload | 0.157 | 0.0075 |
| 8 | Season minutes per game | Recent workload | 0.098 | 0.0028 |
| 9 | Late and losing | Team and incentives | 0.069 | 0.0015 |
| 10 | Days on the report in this stint | Tonight's report | 0.066 | -0.0001 |
| 11 | Minutes in the last game | Recent workload | 0.060 | 0.0017 |
| 12 | Played the last game | Recent workload | 0.059 | 0.0024 |
| 13 | Days since last listed | Injury-report history | 0.058 | 0.0029 |
| 14 | Rating | Player | 0.057 | 0.0018 |
| 15 | Age | Player | 0.039 | 0.0003 |
| 16 | Tonight: Doubtful | Tonight's report | 0.038 | 0.0093 |
| 17 | Listed, last 14 days | Injury-report history | 0.034 | 0.0009 |
| 18 | Change since the day before | Tonight's report | 0.030 | 0.0004 |
| 19 | Reason: injury | Tonight's report | 0.027 | -0.0000 |
| 20 | Minutes, last 14 days | Recent workload | 0.022 | 0.0003 |

![History-only model, importance by group (SHAP)](artifacts/round5_importance_groups_history.png)

Without tonight's report the model leans on recent workload (did he play the last game, how many has he missed in a row), then on report history.

![History-only model, importance by group (shuffle)](artifacts/round5_importance_groups_history_shuffle.png)

The shuffle test on the history-only model: workload first by a wide margin.

![History-only model, every input (SHAP)](artifacts/round5_importance_history.png)

Every input of the history-only model. Schedule inputs finally show up here (second night of a back-to-back), but they are small next to "played the last game".

![History-only model, every input (shuffle test)](artifacts/round5_importance_history_shuffle.png)

The shuffle-test version of the same ranking (log scale; no bar means no rise in log loss).

### Injury-report count variations

The brief asks which way of counting matters: the window (7, 14, 30, 60 days, this season, last season, two seasons), the status counted, listed days against separate stints, and the share of listed games he then played. The variants overlap so heavily that SHAP splits credit among them arbitrarily, so each was tested on its own: the history-only model with all 18 counts removed, then with one count added back, as a full weekly walk-forward each time.

![Injury-report counts, ranked](artifacts/round5_count_variations.png)

Drop in walk-forward log loss (thousandths) when one count is added alone to the history-only model, over all scored seasons, with one standard error either side. Every bar is inside its own error bar of zero.

| Count | Gain, all seasons | Gain, training seasons | Gain, test |
|---|---|---|---|
| Listed Questionable, last 30 days | +0.00013 ± 0.00016 | +0.00001 | +0.00040 |
| Listed Questionable, last season | +0.00010 ± 0.00016 | +0.00013 | +0.00004 |
| Listed, last 7 days | +0.00010 ± 0.00007 | +0.00014 | +0.00000 |
| Listed, last 14 days | +0.00007 ± 0.00012 | +0.00011 | -0.00003 |
| Separate stints, last two seasons | +0.00006 ± 0.00021 | -0.00005 | +0.00032 |
| Listed Out, last 30 days | +0.00001 ± 0.00019 | -0.00009 | +0.00028 |
| Share of Questionable games played | +0.00000 ± 0.00017 | +0.00013 | -0.00031 |
| Listed, last 30 days | -0.00000 ± 0.00017 | -0.00003 | +0.00006 |
| Listed, last 60 days | -0.00003 ± 0.00016 | -0.00007 | +0.00008 |
| Separate stints, last season | -0.00004 ± 0.00021 | -0.00010 | +0.00011 |
| Listed, this season | -0.00007 ± 0.00019 | -0.00007 | -0.00006 |
| Listed Probable, last season | -0.00007 ± 0.00020 | -0.00006 | -0.00009 |
| Separate stints, last 30 days | -0.00009 ± 0.00014 | -0.00002 | -0.00025 |
| Listed Probable, last 30 days | -0.00009 ± 0.00012 | -0.00013 | -0.00000 |
| Listed, last two seasons | -0.00012 ± 0.00023 | -0.00007 | -0.00024 |
| Listed Out, last season | -0.00013 ± 0.00023 | -0.00015 | -0.00007 |
| Share of listed games played | -0.00017 ± 0.00019 | -0.00015 | -0.00023 |
| Listed, last season | -0.00022 ± 0.00025 | -0.00022 | -0.00022 |

**None of the count variations matters.** Without any count the history-only model scores 0.3207 on the test rows; all 18 together change the walk-forward log loss by -0.00015 ± 0.00032. The window, the status and days-against-stints make no measurable difference. The report history that does matter is not a count: the status for his last game and the days since he was last listed.

### The raw team label

Adding the 30-level team label to the full model changes the walk-forward log loss by +0.0002 ± 0.0002 on the test rows and -0.0001 ± 0.0001 on the training seasons. Fitted once on everything through 2024-25, the model with the label fits those seasons slightly better (0.08676 against 0.08685) and the seasons after slightly worse (0.07824 against 0.07694). That is the shape of overfitting, at a size too small to matter. The label is left out.

![Play-model log loss by month](artifacts/round5_play_by_month.png)

Walk-forward log loss by calendar month since October 2022 (months with 200 or more rows). The order of the three versions never changes; all three get worse late in a season, when teams rest players and the report says less.

## 5. Part D: what an absence costs

For every star and every game, from **earlier games only**:

1. **Adjusted margin.** The team's margin with the opponent's strength and the venue taken out (opponent Elo and home court, turned into points at 23.6 Elo points per point, a slope fitted on seasons before the test seasons). The team's own strength stays in.
2. **Raw swing.** Inside each team-season he has been part of: the team's mean adjusted margin when he played minus when he sat. A team-season with *p* played and *s* sat games is worth *p·s/(p+s)* games, times *decay* to the power of how many seasons ago it was. The current season counts as it goes.
3. **Rating swing.** What the rating alone says: rating above replacement, times his share of a game (minutes per game over his last ten games, out of 48). Box plus-minus is per 100 possessions and a game is close to 100 possessions, so this is in points.
4. **Shrunk swing** = (n × raw + k × prior) / (n + k), where n is the games the raw swing is worth and the prior is *scale × rating swing*. `scale` is refitted before each season on the seasons before it. `k` is how many games of evidence the prior counts for.

`decay` and `k` were chosen on the stars' team-seasons of 2013-14 to 2024-25 (1,175 of them, worth 11,182 games): the estimate standing at the start of a season against the on/off difference that season then produced, as weighted squared error.

| k \ decay | 0.25 | 0.5 | 0.7 | 0.85 | 1 |
|---|---|---|---|---|---|
| 0 | 36.097 | 30.882 | 29.029 | 28.448 | 28.444 |
| 5 | 23.377 | 24.352 | 24.872 | 25.269 | 25.847 |
| 10 | 22.722 | 23.262 | 23.786 | 24.261 | 24.913 |
| 20 | 22.561 | 22.700 | 23.008 | 23.386 | 23.980 |
| 40 | 22.603 | 22.557 | 22.646 | 22.840 | 23.244 |
| 80 | 22.681 | 22.602 | 22.584 | 22.633 | 22.823 |
| 160 | 22.741 | 22.681 | 22.641 | 22.629 | 22.676 |
| 320 | 22.777 | 22.741 | 22.710 | 22.687 | 22.677 |

![Choosing the shrinkage](artifacts/round5_swing_tuning.png)

Each line is one decay; the x-axis is how heavily the rating prior counts. The lowest point is decay 0.5 with k = 40 (22.557). The curve is flat around it: anything from k = 20 to 160 is within one percent.

| Estimate | Weighted squared error |
|---|---|
| No swing at all | 28.312 |
| Rating swing | 22.970 |
| Doubled rating swing | 33.761 |
| Scaled rating swing (the prior) | 22.818 |
| Raw swing alone | 28.464 |
| Shrunk swing (decay 0.5, k 40) | 22.557 |

Three things stand out. A player's own on/off record with no prior is **no better than assuming no swing at all** (28.46 against 28.31): a season of on/off is mostly noise. The rating swing does nearly all the work. And **doubling the rating swing is the worst option on the table** (33.76): a point of rating swing has been worth between 0.68 and 0.82 points of real swing in every season tested, not two. The shrunk estimate improves on the scaled rating by about one percent.

### Predicted against actual on the test seasons

122 stars had test games both played and sat. `Predicted` is the estimate as it stood at his first test game of each team-season, so none of the games behind `actual` are in it. Standard errors resample stars.

| Group | Stars | Games sat | Actual swing | Predicted (shrunk) | Scaled rating alone | Plain rating | Doubled rating |
|---|---|---|---|---|---|---|---|
| Top player | 35 | 953 | 3.14 ± 0.94 | 2.79 ± 0.28 | 2.82 | 3.46 | 6.92 |
| Second player | 38 | 776 | 1.98 ± 1.02 | 2.04 ± 0.20 | 1.89 | 2.32 | 4.63 |
| Third player | 49 | 881 | 1.71 ± 0.99 | 1.41 ± 0.16 | 1.32 | 1.62 | 3.24 |
| All three | 122 | 2,610 | 2.29 ± 0.55 | 2.08 ± 0.14 | 2.02 | 2.48 | 4.95 |

![Swing by rank on the team](artifacts/round5_swing_groups.png)

Predicted and actual swing by the star's rank on his team, with one standard error on the actual. Every prediction is inside the error bar. Over all three ranks the prediction is 2.08 points and the actual 2.29 ± 0.55.

![Swing when a star sits: predicted against actual](artifacts/round5_swing.png)

One dot per star, for the 45 with the most evidence. On the diagonal the prediction was exact. Single players are very noisy: a star with 20 games' worth of evidence has a standard error near 3 points on his actual swing, wider than the whole range of predictions. Across the 67 stars with 8 or more games' worth, predicted and actual correlate at 0.25.

| Star | Team | Rank | Played | Sat | Actual | ± se | Predicted | Rating alone |
|---|---|---|---|---|---|---|---|---|
| Stephen Curry | Golden State Warriors | 1 | 53 | 48 | +10.4 | 2.8 | +4.0 | +4.3 |
| Joel Embiid | Philadelphia 76ers | 2 | 53 | 49 | +6.7 | 2.8 | +2.5 | +1.4 |
| Austin Reaves | Los Angeles Lakers | 3 | 64 | 37 | +4.0 | 2.9 | +3.6 | +3.1 |
| Giannis Antetokounmpo | Milwaukee Bucks | 1 | 53 | 47 | +5.4 | 3.0 | +4.7 | +5.9 |
| Darius Garland | Cleveland Cavaliers | 2 | 45 | 39 | +0.4 | 3.1 | +1.2 | +3.5 |
| Zach LaVine | Sacramento Kings | 3 | 39 | 43 | +4.9 | 3.1 | +0.7 | +1.8 |
| Jordan Poole | New Orleans Pelicans | 2 | 39 | 43 | -0.6 | 3.1 | +0.8 | +1.1 |
| Santi Aldama | Memphis Grizzlies | 3 | 43 | 39 | +10.7 | 3.1 | +1.6 | +2.0 |
| Jimmy Butler III | Golden State Warriors | 2 | 38 | 44 | +9.1 | 3.1 | +3.0 | +3.8 |
| Jarrett Allen | Cleveland Cavaliers | 1 | 72 | 29 | +3.8 | 3.1 | +2.4 | +2.6 |
| Jakob Poeltl | Toronto Raptors | 1 | 46 | 36 | +3.0 | 3.1 | +2.4 | +1.6 |
| Franz Wagner | Orlando Magic | 3 | 34 | 48 | +4.9 | 3.1 | +2.9 | +2.5 |
| Jalen Williams | Oklahoma City Thunder | 2 | 33 | 49 | +2.8 | 3.1 | +1.2 | +2.7 |
| Tyler Herro | Miami Heat | 1 | 33 | 49 | -5.8 | 3.1 | +2.5 | +3.2 |
| LeBron James | Los Angeles Lakers | 1 | 76 | 26 | +0.7 | 3.2 | +3.6 | +4.8 |
| Matisse Thybulle | Portland Trail Blazers | 3 | 30 | 52 | +3.8 | 3.2 | +1.5 | +1.4 |
| Anthony Edwards | Minnesota Timberwolves | 1 | 65 | 37 | +0.0 | 3.2 | +2.6 | +3.3 |
| Kristaps Porzingis | Atlanta Hawks | 2 | 31 | 51 | +3.2 | 3.2 | +1.7 | +2.0 |
| Josh Giddey | Chicago Bulls | 1 | 54 | 28 | -0.2 | 3.2 | +2.1 | +3.3 |
| Cameron Johnson | Denver Nuggets | 2 | 54 | 28 | +7.2 | 3.2 | +2.9 | +2.4 |

### Is the half-size problem fixed?

Round 4 found the *game model* expecting 1.7 points when a top-24 player sat against 3.7 actual. Two different things could cause that, and this round separates them:

* **The estimate of the swing is not half-size.** Top player: 2.8 predicted against 3.1 ± 0.9 actual. If anything the plain rating is slightly too big, which is why it is scaled down, not doubled.
* **The forest's reaction was half-size**, and Part E shows the new model's reaction to the same games.

(The two sets of numbers are not on the same scale: round 4's uses raw margins and the 24 best ratings in the league; the table above uses schedule-adjusted margins and each team's own top three.)

### Team features

For the home and the away team of every game:

* `p_top1`, `p_top2`: the full play model's chance that the top and the second player play.
* `epl`, expected points lost: over the three stars, the sum of (chance he sits × his shrunk swing).
* `epl_rating`: the same with twice the plain rating swing (the brief's "doubled rating swing"). To a forest the factor of two changes nothing, since a tree only uses the order of a column; what this arm really tests is the rating swing against the shrunk one.
* `epl_rel` (mine): points lost **against the team's recent form**: the sum of swing × (share of the last 20 games he played − chance he plays tonight). A star who has been out for two months is already in the team's Elo and efficiency numbers; this column is only non-zero when tonight differs from lately.
* `epl_history`, `epl_report` (mine): `epl` with the history-only and the report-only chances.

## 6. Part E: the game model

The round 2 best forest (43 features, 500 trees, trained on the 3,690 games of 2022-23 to 2024-25) is refitted with the new features added in different ways. Earlier rounds are not refitted: their numbers come from `round4_games.csv`. The play chances a training game sees are walk-forward ones, the same kind the test games get.

The arm named **the new model** is the one with the lowest forward-chained log loss on the training seasons (fit on 2022-23, score 2023-24; fit on both, score 2024-25), averaged over five forest seeds. The test games choose nothing.

| Model | Features | Training-season log loss | vs refit, training seasons | Test log loss | Brier | Accuracy | 2025-26 | 2026-27 | Log loss, 1,214 lined games | vs round 2 best | vs closing line |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Round 2 best, refitted here | 43 | 0.6032 | — | 0.5899 | 0.2023 | 68.6% | 69.2% | 65.8% | 0.5741 | +0.0000 ± 0.0000 | +0.0170 ± 0.0055 |
| + play chances | 47 | 0.6028 | -0.0005 ± 0.0007 | 0.5901 | 0.2024 | 68.8% | 68.9% | 68.7% | 0.5752 | +0.0002 ± 0.0012 | +0.0181 ± 0.0054 |
| + expected points lost | 45 | 0.6022 | -0.0010 ± 0.0005 | 0.5882 | 0.2015 | 69.1% | 69.3% | 68.3% | 0.5724 | -0.0018 ± 0.0010 | +0.0153 ± 0.0054 |
| + play chances and points lost | 49 | 0.6024 | -0.0009 ± 0.0008 | 0.5885 | 0.2018 | 68.9% | 68.9% | 69.0% | 0.5727 | -0.0014 ± 0.0014 | +0.0156 ± 0.0054 |
| Both, replacing the availability family | 45 | 0.6049 | +0.0017 ± 0.0012 | 0.5914 | 0.2028 | 69.1% | 69.3% | 68.0% | 0.5764 | +0.0015 ± 0.0016 | +0.0193 ± 0.0056 |
| + points lost from doubled rating swing | 45 | 0.6023 | -0.0010 ± 0.0005 | 0.5874 | 0.2013 | 69.2% | 69.5% | 68.0% | 0.5715 | -0.0025 ± 0.0011 | +0.0144 ± 0.0054 |
| + play chances and doubled-rating points lost | 49 | 0.6026 | -0.0006 ± 0.0008 | 0.5883 | 0.2016 | 69.0% | 69.0% | 69.0% | 0.5724 | -0.0016 ± 0.0014 | +0.0153 ± 0.0054 |
| + points lost against recent form *(mine)* | 45 | 0.6023 | -0.0009 ± 0.0006 | 0.5886 | 0.2015 | 69.4% | 69.7% | 68.3% | 0.5729 | -0.0013 ± 0.0011 | +0.0158 ± 0.0054 |
| + play chances, points lost, and against recent form *(mine)* | 51 | 0.6024 | -0.0009 ± 0.0009 | 0.5876 | 0.2013 | 69.1% | 69.1% | 69.0% | 0.5720 | -0.0024 ± 0.0016 | +0.0149 ± 0.0054 |
| + home-minus-away play chances and points lost *(mine)* | 46 | 0.6026 | -0.0006 ± 0.0008 | 0.5879 | 0.2015 | 69.0% | 69.2% | 68.0% | 0.5725 | -0.0021 ± 0.0016 | +0.0154 ± 0.0054 |
| + both, from the history-only play model *(mine)* | 49 | 0.6031 | -0.0001 ± 0.0006 | 0.5887 | 0.2018 | 69.4% | 69.5% | 69.0% | 0.5735 | -0.0012 ± 0.0010 | +0.0164 ± 0.0054 |
| + points lost, from the report-only play model *(mine)* | 45 | 0.6025 | -0.0007 ± 0.0005 | 0.5888 | 0.2018 | 69.0% | 69.3% | 67.6% | 0.5730 | -0.0011 ± 0.0010 | +0.0159 ± 0.0054 |
| Round 2 margin, corrected for points lost *(mine)* **(new model)** | 43 | 0.6011 | -0.0021 ± 0.0008 | 0.5882 | 0.2016 | 69.0% | 69.0% | 68.7% | 0.5729 | -0.0017 ± 0.0015 | +0.0158 ± 0.0052 |
| Round 2 margin, corrected for points lost against recent form *(mine)* | 43 | 0.6024 | -0.0009 ± 0.0010 | 0.5888 | 0.2019 | 69.6% | 69.8% | 68.7% | 0.5736 | -0.0011 ± 0.0014 | +0.0165 ± 0.0052 |
| Round 2 margin, corrected for both *(mine)* | 43 | 0.6027 | -0.0005 ± 0.0011 | 0.5881 | 0.2016 | 69.3% | 69.4% | 68.7% | 0.5730 | -0.0018 ± 0.0016 | +0.0159 ± 0.0052 |
| Round 2 best forest (saved in round 4) | — | — | — | 0.5899 | 0.2023 | 68.6% | 69.2% | 65.8% | 0.5741 | — | +0.0170 ± 0.0055 |
| Round 4 best blend (saved) | — | — | — | 0.5891 | 0.2018 | 69.1% | 69.5% | 67.3% | 0.5727 | -0.0008 ± 0.0026 | +0.0155 ± 0.0052 |
| Closing line | — | — | — | — | — | — | — | — | 0.5571 | — | — |

Differences are paired bootstraps on the same games; negative is better. "vs round 2 best" is on all 1,511 test games; "vs closing line" on the lined games. One forest seed moves the test log loss by about 0.0005, so differences of a few ten-thousandths between arms are seed noise. Over five seeds: Round 2 best, refitted here 0.5898 ± 0.0005; + expected points lost 0.5888 ± 0.0004; Round 2 margin, corrected for points lost 0.5880 ± 0.0005.

![Game model: log loss on the test games](artifacts/round5_game_log_loss.png)

Every arm on the 1,511 test games, best at the top. All the arms that add expected points lost sit a little ahead of round 2 best; play chances alone do nothing; replacing the availability family is the only arm that is worse.

![Game model: log loss on the lined games](artifacts/round5_game_log_loss_lined.png)

The same on the games with a closing line, with the line itself. The distance between any two arms is small next to the distance from all of them to the line.

![Training-season score against test score](artifacts/round5_game_cv_vs_test.png)

Each dot is an arm: its score on the training seasons (which chose the new model) against its score on the test games (which chose nothing).

* **The new model is "Round 2 margin, corrected for points lost".** It keeps the round 2 forest as it is and moves its predicted margin by -0.32 points for every point of expected points lost (home minus away), a slope fitted on the forest's out-of-bag misses on the training games. In words: the forest's margin already falls when stars are expected to sit, but it has been coming up 0.32 points short for every point the sub-model says the absence costs, and this adds that back.
* **Test result:** 0.5882 against 0.5899 (-0.0017 ± 0.0015), better, but by less than two standard errors. On the training seasons the same arm was ahead by -0.0021 ± 0.0008.
* **Best of the brief's own arms** by training-season score: "+ expected points lost", test 0.5882 (-0.0018 ± 0.0010).
* **Play chances alone** do nothing (+0.0002 ± 0.0012): the forest needs to know what the absence costs, not just how likely it is.
* **Replacing the availability family** is worse than adding to it (+0.0015 ± 0.0016): that family covers the whole rotation, the new features only three players.
* **The doubled rating swing** scores 0.5874 on the test games against 0.5882 for the shrunk swing, and they are level on the training seasons (0.6023 and 0.6022). The two columns rank games almost identically, so the forest cannot tell them apart.
* **Against the closing line:** +0.0158 ± 0.0052 (round 2 best was +0.0170 ± 0.0055). The line is still clearly ahead.

### By star-out group

Round 4's `trait_star_out`: a top-24 player by rating sat. Games with a closing line only, so the three can be compared on the same games.

| Group | Games | Hit rate: round 2 best | new model | closing line | new − round 2 (points) | Log loss: round 2 best | new model | closing line | new − round 2 | Round 2's gap to the line | New model's gap to the line |
|---|---|---|---|---|---|---|---|---|---|---|---|
| No star out | 808 | 71.8% | 72.0% | 71.4% | +0.2 ± 0.5 | 0.5649 | 0.5645 | 0.5510 | -0.0004 ± 0.0016 | +0.0139 ± 0.0062 | +0.0135 ± 0.0060 |
| Home star out | 167 | 75.4% | 74.9% | 70.1% | -0.6 ± 1.6 | 0.5523 | 0.5531 | 0.5433 | +0.0008 ± 0.0054 | +0.0090 ± 0.0160 | +0.0098 ± 0.0150 |
| Away star out | 193 | 64.2% | 62.7% | 67.9% | -1.6 ± 1.9 | 0.6183 | 0.6180 | 0.5957 | -0.0003 ± 0.0058 | +0.0226 ± 0.0165 | +0.0224 ± 0.0152 |
| Stars out on both sides | 46 | 56.5% | 63.0% | 69.6% | +6.5 ± 3.7 | 0.6296 | 0.6037 | 0.5536 | -0.0260 ± 0.0095 | +0.0760 ± 0.0313 | +0.0500 ± 0.0282 |
| Any star out | 406 | 68.0% | 67.7% | 69.0% | -0.2 ± 1.2 | 0.5924 | 0.5897 | 0.5693 | -0.0027 ± 0.0037 | +0.0231 ± 0.0107 | +0.0203 ± 0.0098 |
| All games | 1,214 | 70.5% | 70.6% | 70.6% | +0.1 ± 0.5 | 0.5741 | 0.5729 | 0.5571 | -0.0012 ± 0.0016 | +0.0170 ± 0.0055 | +0.0158 ± 0.0052 |

![Winners picked, by star-out group](artifacts/round5_hit_star_out.png)

Winners picked by round 2 best, the new model and the closing line, with one standard error either side (the axis does not start at zero). The one visible change is in the 46 games with stars out on both sides, where the new model picks 63.0% against 56.5% (+6.5 ± 3.7 points). With an away star out it picks slightly fewer.

![Log loss, by star-out group](artifacts/round5_log_loss_star_out.png)

Log loss in the same groups. **Did the star-out gap shrink?** In the 406 games with any star out, round 2 best was 0.0231 behind the line and the new model is 0.0203 behind: a change of -0.0027 ± 0.0037, which is no different within one standard error. In the both-sides games the change is -0.0260 ± 0.0095, the only group where it is clear, and it is the smallest group.

The premise deserves a second look too. Round 2 best trails the line by 0.0139 ± 0.0062 when **no** star is out and by 0.0231 ± 0.0107 when one is. The difference between those two is inside their standard errors, and star-out games are a third of the schedule, so even a model that matched its no-star form in star-out games would recover only about 0.003 of the 0.017 overall gap. Round 4's hit rates made the star-out gap look bigger than it is in log loss, because two of the four groups are small.

### What the game model now expects when a star sits

Round 4's check, with its own method and players: for each player, the model's expected team margin in the games he plays minus the games he sits, against the actual difference, weighted by games sat.

| Group | Players | Games sat | Actual | Round 2 best expects | New model expects | "+ expected points lost" expects | "+ play chances and points lost" expects | "Both, replacing the availability family" expects | "Round 2 margin, corrected for both" expects |
|---|---|---|---|---|---|---|---|---|---|
| Stars (top 24 by rating) | 23 | 657 | 3.69 ± 0.80 | 1.74 | 2.65 | 2.04 | 2.18 | 2.09 | 2.80 |
| Other starters and rotation (next 126) | 109 | 3,105 | 1.77 ± 0.40 | 0.69 | 0.85 | 0.74 | 0.76 | 0.65 | 0.87 |

![What the game model expects when a player sits](artifacts/round5_implied_swing.png)

For the 24 best ratings in the league, round 2 best expects a swing of 1.7 points (round 4 reported 1.7) and the new model 2.6, against 3.7 ± 0.8 actual. The new model now expects 72% of the actual swing instead of 47%, which closes 46% of the shortfall; what remains is 1.3 standard errors of the actual. For other starters the model still expects 48% of the actual swing.

## 7. Side run: stars ranked by rating times minutes (mine)

The brief's rule ranks by the rating alone, and with a per-minute rating that lets low-minute players in (section 2). The side run changes one thing: players are ranked by **(rating − replacement level) × last season's minutes per game ÷ 48**, the points the rating says the team loses without him. It is still fixed at the start of each month. Rows, inputs, the weekly loop, the swing and the game-model arms are then rerun unchanged (pooled play models only; no rank-specific models, count study or importance).

| On the test games | Top three by rating (main run) | Top three by rating × minutes (side run) |
|---|---|---|
| Star rows on the test games | 9,066 | 9,066 |
| Same player picked by both rules | — | 85.4% |
| Averaging under 20 minutes over the last ten games | 13.6% | 9.0% |
| Average minutes over the last ten games | 28.1 | 29.1 |
| Share who played | 67.1% | 67.1% |
| Not listed: rows, share who played | 5,716, 94.6% | 5,597, 96.3% |
| Questionable: rows, share who played | 222, 72.5% | 231, 71.4% |
| Out: rows, share who played | 2,580, 0.0% | 2,678, 0.0% |

![Stars averaging under 20 minutes a game](artifacts/round5_side_low_minutes.png)

Share of star rows that belong to a player averaging under 20 minutes lately, by rank, under the two rules. Weighting by minutes removes about 34% of them (13.6% down to 9.0%), and unevenly: the top player's rows go from 7.3% to 0.5% and the second player's from 14.0% to 4.6%, but the third player's go from 19.5% to 21.7%. The rule uses last season's minutes, so a player whose role shrank this season still gets through, and on a thin roster the third-best is a bench player under any rule. The two rules pick the same player on 85.4% of rows. Not-listed stars play 96.3% of the time instead of 94.6%.

### Play model

The rows differ between the two runs (different players), so these are side by side, not paired.

| Rows scored | Main run: report only | history only | full | Side run: report only | history only | full |
|---|---|---|---|---|---|---|
| Top player | 0.0941 | 0.3033 | 0.0500 | 0.0793 | 0.2846 | 0.0374 |
| Second player | 0.1862 | 0.3157 | 0.0794 | 0.0887 | 0.3027 | 0.0477 |
| Third player | 0.1858 | 0.3424 | 0.0939 | 0.1916 | 0.3523 | 0.0921 |
| All three | 0.1554 | 0.3205 | 0.0744 | 0.1199 | 0.3132 | 0.0591 |

![Full play model under the two star rules](artifacts/round5_side_play_log_loss.png)

Log loss of the full model by rank under each rule. With these stars the report alone is a better baseline (0.1199 against 0.1554), most of all on the second player, and every version scores better. The full model's edge over the report is -0.0608 ± 0.0137 here against -0.0809 ± 0.0187 in the main run, and on Not listed rows -0.0962 ± 0.0210 against -0.1267 ± 0.0277: smaller, and still the bulk of what the full model adds.

**Questionable rows, side run** (231 test rows): full against the report alone -0.0412 ± 0.0195; the history inputs' own share (full against every detail of tonight's report) -0.0198 ± 0.0170 on the test rows and -0.0178 ± 0.0101 on the training seasons, which is better, but by less than two standard errors on the test rows.

### Swing

| Group | Main run: stars | games sat | actual | predicted | Side run: stars | games sat | actual | predicted |
|---|---|---|---|---|---|---|---|---|
| Top player | 35 | 953 | 3.14 ± 0.94 | 2.79 | 32 | 897 | 2.57 ± 0.96 | 2.83 |
| Second player | 38 | 776 | 1.98 ± 1.02 | 2.04 | 42 | 845 | 3.66 ± 0.93 | 1.99 |
| Third player | 49 | 881 | 1.71 ± 0.99 | 1.41 | 45 | 788 | 1.28 ± 0.84 | 1.45 |
| All three | 122 | 2610 | 2.29 ± 0.55 | 2.08 | 119 | 2530 | 2.53 ± 0.54 | 2.07 |

![Swing by rank, side run](artifacts/round5_side_swing_groups.png)

Predicted and actual swing by rank with the side run's stars. The shrinkage was chosen the same way and lands on decay 0.25, k = 20 (loss 22.642; the main run's decay 0.5, k = 40 scores 22.652 here: the surface is as flat as before). Over all three ranks: predicted 2.07, actual 2.53 ± 0.54. Rank by rank the actual numbers move around by a point or more between the two runs while the predictions barely change, which is the size of the noise in a season and a bit of on/off data.

### Game model

| Arm | Side run: training-season log loss | test log loss | vs round 2 best | lined games | Main run: test log loss | vs round 2 best |
|---|---|---|---|---|---|---|
| Round 2 best, refitted here | 0.6032 | 0.5899 | +0.0000 ± 0.0000 | 0.5741 | 0.5899 | +0.0000 ± 0.0000 |
| + play chances | 0.6025 | 0.5889 | -0.0010 ± 0.0013 | 0.5728 | 0.5901 | +0.0002 ± 0.0012 |
| + expected points lost | 0.6022 | 0.5882 | -0.0017 ± 0.0011 | 0.5723 | 0.5882 | -0.0018 ± 0.0010 |
| + play chances and points lost | 0.6019 | 0.5875 | -0.0025 ± 0.0016 | 0.5714 | 0.5885 | -0.0014 ± 0.0014 |
| Both, replacing the availability family | 0.6041 | 0.5923 | +0.0024 ± 0.0016 | 0.5764 | 0.5914 | +0.0015 ± 0.0016 |
| + points lost from doubled rating swing | 0.6021 | 0.5881 | -0.0018 ± 0.0011 | 0.5721 | 0.5874 | -0.0025 ± 0.0011 |
| + play chances and doubled-rating points lost | 0.6019 | 0.5869 | -0.0030 ± 0.0017 | 0.5703 | 0.5883 | -0.0016 ± 0.0014 |
| + points lost against recent form | 0.6025 | 0.5896 | -0.0003 ± 0.0011 | 0.5735 | 0.5886 | -0.0013 ± 0.0011 |
| + play chances, points lost, and against recent form | 0.6024 | 0.5881 | -0.0019 ± 0.0016 | 0.5720 | 0.5876 | -0.0024 ± 0.0016 |
| + home-minus-away play chances and points lost | 0.6016 | 0.5888 | -0.0011 ± 0.0018 | 0.5723 | 0.5879 | -0.0021 ± 0.0016 |
| + both, from the history-only play model | 0.6027 | 0.5885 | -0.0014 ± 0.0012 | 0.5721 | 0.5887 | -0.0012 ± 0.0010 |
| + points lost, from the report-only play model | 0.6024 | 0.5892 | -0.0007 ± 0.0011 | 0.5734 | 0.5888 | -0.0011 ± 0.0010 |
| Round 2 margin, corrected for points lost **(chosen)** | 0.6012 | 0.5892 | -0.0007 ± 0.0017 | 0.5740 | 0.5882 | -0.0017 ± 0.0015 |
| Round 2 margin, corrected for points lost against recent form | 0.6022 | 0.5897 | -0.0003 ± 0.0014 | 0.5745 | 0.5888 | -0.0011 ± 0.0014 |
| Round 2 margin, corrected for both | 0.6023 | 0.5892 | -0.0007 ± 0.0017 | 0.5740 | 0.5881 | -0.0018 ± 0.0016 |

![Game model with the side run's stars](artifacts/round5_side_game_log_loss.png)

Every arm on the test games with the side run's stars. The training seasons choose "Round 2 margin, corrected for points lost" again; its test log loss is 0.5892 (-0.0007 ± 0.0017 against round 2 best), against 0.5882 (-0.0017 ± 0.0015) for the main run's new model. Looking at the test column after the fact, the best of the brief's arms under this rule is "+ play chances and doubled-rating points lost" at 0.5869 (-0.0030 ± 0.0017). With any star out the chosen arm's change against round 2 best is -0.0020 ± 0.0040 (main run -0.0027 ± 0.0037), and when a top-24 star sits it expects 2.7 points (main run 2.6, actual 3.7 ± 0.8).

**Read together**, the two runs agree on the size and disagree on the arm. Every arm that carries expected points lost improves on round 2 best by between 0.0003 and 0.0030 under this rule, each within about two standard errors of zero; replacing the availability family is worse under both rules; and which arm comes out on top on the test games changes with the star rule. The gain from the sub-model is real-looking but small, one to three thousandths of log loss, and no single arm should be read as the winner.

## 8. Leak checks and tests

All run on the real data (`python -m nba.model.round5 leak`); the verdict is **clean**.

* **Report cut-off.** 12,994 team-games have a report before the cut-off. The closest any report used comes to tip is 60 minutes; 0 are inside the hour, and 0 "day before" reports are from the day of the game.
* **Walk-forward order.** 125 weekly fits; 0 have a training row from the week they predict or later (the first fit has 7,380 rows, the last 38,766). Flipping every label from the week of 2025-12-15 on changes 0 chances up to that week and 12,228 after it, as it should.
* **Rebuild.** The star table rebuilt from the raw files matches the stored one on all 111 columns: yes.
* **Hide one game.** The game's result and box score are removed from the raw files and everything is rebuilt: rosters, star rows, inputs, swing, the three play models refitted for that week, and the game-model features made from them.

| Game | Date | Star-out group | Result hidden | Inputs changed | Swing columns changed | Largest move in a play chance | Game features changed |
|---|---|---|---|---|---|---|---|
| 401810845 | 2026-03-16 | Home star out | yes | 0 of 111 | 0 of 7 | 0.0e+00 | 0 of 27 |
| 401810681 | 2026-02-22 | Home star out | yes | 0 of 111 | 0 of 7 | 0.0e+00 | 0 of 27 |
| 401810847 | 2026-03-17 | No star out | yes | 0 of 111 | 0 of 7 | 0.0e+00 | 0 of 27 |
| 401909924 | 2026-11-04 | Home star out | yes | 0 of 111 | 0 of 7 | 0.0e+00 | 0 of 27 |
| 401909903 | 2026-11-01 | No star out | yes | 0 of 111 | 0 of 7 | 0.0e+00 | 0 of 27 |

* **Hide everything from a date on.** Stronger: every game on or after a date is removed, and every star row up to and including that date must be unchanged. This catches an input that reads a later game, which hiding one game cannot.

| Cut date | Games that day | Results hidden that day | Star rows compared | Inputs changed | Swing columns changed |
|---|---|---|---|---|---|
| 2026-01-15 | 9 | yes | 33,306 | 0 of 111 | 0 of 7 |
| 2026-11-20 | 9 | yes | 38,448 | 0 of 111 | 0 of 7 |

* **The 43 round 2 features** are the earlier rounds' and were leak-tested there; they are read from round 2's frame unchanged.
* **The closing line** is used only to score. It is not a column of any model here.

**Tests.** `tests/test_nba_round5.py` has 23 tests (23 passed in 2.16s): the star selection rule (top three by rating, fixed at the month start, replacement level for the unrated, ties), the roster evidence window, the report cut-off, reason and body-part parsing, the injury-report counts (windows, stints, blanks before the files begin), the weekly walk-forward loop (order, skipped weeks, unlabelled rows), the paired bootstrap, the swing (earlier games only, team-season weights, decay, shrinkage, scale from earlier seasons only) and the team features. The full suite: 717 passed, 1 skipped, 22 warnings in 77.44s (0:01:17).

## 9. Choices, changes and what is not built

### Assumptions in the brief that turned out different

* **Injury-report seasons.** The files reach back to 2021-22, not 2022-23. 2021-22 is used as a warm-up season (fitted on, never scored), so the first scored week has a season of history behind it. Last-season counts are complete from 2022-23 and two-season counts from 2023-24; before that they are blank, not zero.
* **Rating.** There is no DARKO export in `data/nba/darko/`, so "rating" is the earlier rounds' box plus-minus stand-in. For the star rows it is re-dated to the day after the season it was measured in, because the earlier rounds' opening-night date makes October games use a rating two seasons old.
* **"Top three by rating"** with a per-minute rating picks low-minute players (section 2). The brief's rule is the main run; the minutes-weighted rule is the side run.
* **"Doubled rating swing".** Built as asked, but the data say a point of rating swing is worth about 0.81 points, not two, and to a forest the doubling changes nothing anyway.
* **The half-size problem** is not in the swing estimate. It is in how far the forest moves (section 6).
* **The star-out gap** is real in hit rates but small in log loss: most of the line's lead is there with no star out.

### Routine choices

* A player "played" if he logged any minutes. A game not yet played has a blank target and is never fitted on.
* Roster membership is rebuilt from dated evidence with a ten-game window (section 2).
* The weekly loop refits every Monday on every labelled row from earlier weeks, 2021-22 included. No recency weights.
* Learners: a logistic regression (median fill plus a was-blank flag for every input with blanks, scaled, C = 1) and gradient boosting (150 rounds, learning rate 0.06, 8 leaves, at least 40 rows a leaf). No tuning beyond choosing between the two per version on the training seasons' walk-forward log loss.
* Standard errors for the play model resample **players**, not rows, because one player's rows are not independent. Game-model standard errors are paired bootstraps over games, as in the earlier rounds.
* SHAP values are from the boosting model fitted on everything before the test seasons, explained on the test rows; the shuffle test shuffles one input (or one whole group) on the test rows and reports the rise in log loss.
* Swing: decay 0.5 a season and a prior worth 40 games, chosen on seasons up to 2024-25; the scale on the rating swing is refitted before each season from earlier seasons.
* The game-model arm named the new model is chosen on training-season score over five seeds; the headline test number uses seed 2026, the seed of every earlier round.

### Additions of mine (labelled wherever they appear)

* Play-model versions: **day before**, **tonight's report, every detail**, **full + team label**.
* Inputs: the ones listed at the end of section 3.
* Game features: points lost against recent form (`epl_rel`), expected points lost with the history-only and report-only chances.
* Game arms: home-minus-away differences only; day-before and report-only arms; and the **margin correction** arms, which leave the forest alone and correct its predicted margin with a straight line fitted on its out-of-bag misses.
* Round 4's "what does the model expect when he sits" check, rerun for every arm.
* The side run with stars ranked by rating times minutes.
* The leak check that hides every game from a date on.

### Not built

* **DARKO ratings**: no export in the repository, and nothing was downloaded.
* **Stars beyond the top three**: the third player's rows are built, scored and used in the expected points lost, but ranks four and five were not added.
* **A "no report submitted yet" input**: 25 of the 3,022 team-games on the test set (0.8%) had not submitted a report by the cut-off, too few to matter.
* **Rank-specific models, the count study and importance for the side run**: the side run uses pooled models only.
* **Earlier rounds were not refitted or changed.** The October rating date is a finding, not a fix, outside the star rows.

### What to test next

1. **Fix the star rule.** The side run is the evidence. A real impact rating (DARKO) or a minutes floor would remove the healthy-scratch rows that make the main run's "Not listed" numbers look worse than they are.
2. **Re-date the stand-in rating in the earlier rounds' features** so October stops using a two-season-old rating (395 of round 2's 5,231 games), then rerun the round 2 forest.
3. **Let the correction see more than three players.** The forest still expects under half the actual swing for other starters. The same expected-points-lost sum over the top eight by minutes is the natural next arm.
4. **Look for the rest of the gap elsewhere.** The line leads by about as much with every star playing. Whatever it knows there (lineups, form, travel, motivation) is worth more log loss than star absences.
5. **Questionable rows are still a coin weighted 73/27.** No input here separates them. Beat-writer and shootaround news published before the cut-off would be the thing to try, if a source with clear terms exists.
6. **Score the play model as a product of its own**: the day-before version already knows most of what the final report says, and could feed an early-line model.

### Open questions for TW

* Add DARKO exports to `data/nba/darko/`? The star rule and the swing prior would both use them.
* Extend the stars to the top five? Section 6's "other starters" row says the game model would have something to gain.

## 10. Files

Code: `nba/model/round5.py` (command line), `star_data.py` (rosters, stars, rows), `star_inputs.py` (inputs), `star_play.py` (play model), `star_swing.py` (swing and team features), `star_game.py` (game arms), `star_leak.py` (leak checks), `star_report.py` (this report). Tests: `tests/test_nba_round5.py`.

Everything below is in `nba/model/artifacts/` and comes from the run described here.

| File | What it holds |
|---|---|
| `round5_results.csv` | One row per model: every walk-forward play model and every game-model arm. |
| `round5_star_games.csv` | One row per star per team game with the three versions' chances and the swing. |
| `round5_star_out.csv` | Star-out groups: hit rate and log loss per model with paired differences. |
| `round5_swing_stars.csv` | One row per star: predicted and actual swing on the test seasons. |
| `round5_columns.md` | Column dictionary for the four CSVs. |
| `round5_play.json` | Part C in full: learner choice, scores, pooling, calibration, by status, importance, count study. |
| `round5_swing.json` | Part D: the tuning grid, baselines, scale by season, predicted against actual by rank. |
| `round5_game.json` | Part E: every arm, references, seeds, what each model expects when a star sits. |
| `round5_verify.json` | The checks before building. |
| `round5_leak.json` | The leak checks. |
| `round5_side_run.json` | The side run's results. |
| `round5_tests.json` | Test counts from the run behind this report. |

| Chart | File |
|---|---|
| Play-model Brier score by tonight's status | `round5_brier_by_status.png` |
| Calibration, all three stars | `round5_calibration.png` |
| Calibration, second player | `round5_calibration_second.png` |
| Calibration, top player | `round5_calibration_top.png` |
| Injury-report counts, ranked | `round5_count_variations.png` |
| Training-season score against test score | `round5_game_cv_vs_test.png` |
| Game model: log loss, all arms | `round5_game_log_loss.png` |
| Game model: log loss on lined games | `round5_game_log_loss_lined.png` |
| Winners picked by star-out group | `round5_hit_star_out.png` |
| What the game model expects when a player sits | `round5_implied_swing.png` |
| Full model: every input (SHAP) | `round5_importance_full.png` |
| Full model: every input (shuffle test) | `round5_importance_full_shuffle.png` |
| Full model: input groups (SHAP) | `round5_importance_groups_full.png` |
| Full model: input groups (shuffle test) | `round5_importance_groups_full_shuffle.png` |
| History-only model: input groups (SHAP) | `round5_importance_groups_history.png` |
| History-only model: input groups (shuffle test) | `round5_importance_groups_history_shuffle.png` |
| History-only model: every input (SHAP) | `round5_importance_history.png` |
| History-only model: every input (shuffle test) | `round5_importance_history_shuffle.png` |
| Play-model log loss by tonight's status | `round5_log_loss_by_status.png` |
| Log loss by star-out group | `round5_log_loss_star_out.png` |
| Play-model Brier score by rank | `round5_play_brier.png` |
| Play-model log loss by month | `round5_play_by_month.png` |
| Play-model log loss by rank | `round5_play_log_loss.png` |
| Pooled against rank-specific | `round5_pooling.png` |
| Log loss on Questionable rows | `round5_questionable.png` |
| Side run: game model arms | `round5_side_game_log_loss.png` |
| Side run: low-minute stars by rule | `round5_side_low_minutes.png` |
| Side run: full play model by rule | `round5_side_play_log_loss.png` |
| Side run: swing by rank | `round5_side_swing_groups.png` |
| Swing: predicted against actual, one dot per star | `round5_swing.png` |
| Swing by rank on the team | `round5_swing_groups.png` |
| Choosing the shrinkage | `round5_swing_tuning.png` |

## Appendix: every input

Play-model inputs by group. "Report only" uses the status columns of the tonight group; "history only" uses every group except tonight's report; "full" uses all of them.

**Player** (13)

| Input | Column | SHAP (full model) | Shuffle (full model) |
|---|---|---|---|
| Age | `age` | 0.0390 | +0.00029 |
| Rating | `value` | 0.0570 | +0.00180 |
| Rank on team | `rank` | 0.0027 | +0.00000 |
| Seasons with team | `seasons_team` | 0.0085 | +0.00007 |
| Seasons in league | `exp` | 0.0000 | +0.00000 |
| Guard | `pos_g` | 0.0000 | +0.00000 |
| Forward | `pos_f` | 0.0000 | +0.00000 |
| Center | `pos_c` | 0.0000 | +0.00000 |
| Height | `height` | 0.0034 | -0.00003 |
| Weight | `weight` | 0.0000 | +0.00000 |
| Weight per inch | `weight_per_inch` | 0.0078 | +0.00002 |
| Career minutes | `career_min` | 0.0096 | -0.00012 |
| Games missed last season | `missed_last` | 0.0000 | +0.00000 |

**Injury-report history** (21)

| Input | Column | SHAP (full model) | Shuffle (full model) |
|---|---|---|---|
| Listed, last 7 days | `listed_7d` | 0.0007 | -0.00001 |
| Listed, last 14 days | `listed_14d` | 0.0339 | +0.00085 |
| Listed, last 30 days | `listed_30d` | 0.0157 | +0.00016 |
| Listed, last 60 days | `listed_60d` | 0.0076 | +0.00007 |
| Listed, this season | `listed_season` | 0.0089 | -0.00013 |
| Listed, last season | `listed_last_season` | 0.0029 | +0.00000 |
| Listed, last two seasons | `listed_2_seasons` | 0.0017 | +0.00001 |
| Listed Out, last 30 days | `out_30d` | 0.0120 | +0.00025 |
| Listed Questionable, last 30 days | `quest_30d` | 0.0007 | +0.00001 |
| Listed Probable, last 30 days | `prob_30d` | 0.0012 | -0.00001 |
| Listed Out, last season | `out_last_season` | 0.0000 | +0.00000 |
| Listed Questionable, last season | `quest_last_season` | 0.0044 | -0.00001 |
| Listed Probable, last season | `prob_last_season` | 0.0192 | +0.00010 |
| Separate stints, last 30 days | `stints_30d` | 0.0000 | +0.00000 |
| Separate stints, last season | `stints_last_season` | 0.0014 | +0.00002 |
| Separate stints, last two seasons | `stints_2_seasons` | 0.0098 | +0.00002 |
| Share of listed games played | `listed_played_share` | 0.0062 | -0.00002 |
| Share of Questionable games played | `quest_played_share` | 0.0114 | +0.00013 |
| Days since last listed | `days_since_listed` | 0.0575 | +0.00288 |
| Games in a row listed | `listed_streak` | 0.0194 | +0.00078 |
| Status for the last game | `last_status` | 0.0197 | +0.00103 |

**Tonight's report** (31)

| Input | Column | SHAP (full model) | Shuffle (full model) |
|---|---|---|---|
| Tonight: Out | `st_out` | 4.0789 | +1.76159 |
| Tonight: Doubtful | `st_doubtful` | 0.0384 | +0.00930 |
| Tonight: Questionable | `st_questionable` | 0.2265 | +0.02120 |
| Tonight: Probable | `st_probable` | 0.0000 | +0.00000 |
| Tonight: Available | `st_available` | 0.0165 | +0.00011 |
| Team had reported the day before | `pd_reported` | 0.0005 | -0.00000 |
| Status the day before | `pd_status` | 0.2645 | +0.00756 |
| Change since the day before | `st_change` | 0.0300 | +0.00040 |
| Upgraded | `upgraded` | 0.0000 | +0.00000 |
| Downgraded | `downgraded` | 0.0000 | +0.00000 |
| Reason: injury | `rsn_injury` | 0.0271 | -0.00003 |
| Reason: illness | `rsn_illness` | 0.0004 | +0.00000 |
| Reason: rest or management | `rsn_rest` | 0.0000 | +0.00000 |
| Reason: other | `rsn_other` | 0.0000 | +0.00000 |
| Reason mentions surgery, tear or fracture | `rsn_severe` | 0.0000 | +0.00000 |
| Reason mentions soreness or management | `rsn_mild` | 0.0000 | +0.00000 |
| Body part: head | `part_head` | 0.0000 | +0.00000 |
| Body part: back or neck | `part_back` | 0.0000 | +0.00000 |
| Body part: knee | `part_knee` | 0.0002 | -0.00001 |
| Body part: ankle | `part_ankle` | 0.0000 | +0.00000 |
| Body part: foot or Achilles | `part_foot` | 0.0000 | +0.00000 |
| Body part: hip or core | `part_hip` | 0.0000 | +0.00000 |
| Body part: leg muscle | `part_leg_muscle` | 0.0000 | +0.00000 |
| Body part: lower leg | `part_lower_leg` | 0.0000 | +0.00000 |
| Body part: hand or wrist | `part_hand` | 0.0000 | +0.00000 |
| Body part: shoulder or arm | `part_arm` | 0.0000 | +0.00000 |
| Body part: other | `part_other` | 0.0000 | +0.00000 |
| Days since same body part listed | `days_since_same_part` | 0.0000 | +0.00000 |
| Days on the report in this stint | `days_in_stint` | 0.0663 | -0.00007 |
| Other stars Out tonight | `other_stars_out` | 0.0000 | +0.00000 |
| Other stars Questionable tonight | `other_stars_quest` | 0.0021 | -0.00001 |

**Recent workload** (14)

| Input | Column | SHAP (full model) | Shuffle (full model) |
|---|---|---|---|
| Played the last game | `played_last` | 0.0589 | +0.00236 |
| Games missed in a row | `missed_row` | 0.0104 | +0.00024 |
| Games since returning | `streak` | 0.0000 | +0.00000 |
| Minutes, last 7 days | `min_7d` | 0.2792 | +0.01527 |
| Minutes, last 14 days | `min_14d` | 0.0224 | +0.00033 |
| Season minutes per game | `mpg_season` | 0.0977 | +0.00283 |
| Minutes per game, last 10 | `mpg10` | 0.1709 | +0.01059 |
| Minutes in the last game | `last_min` | 0.0605 | +0.00171 |
| Minutes change in the last game | `min_drop` | 0.0136 | +0.00012 |
| Sharp minutes drop last game | `sharp_drop` | 0.0027 | +0.00003 |
| Days since he last played | `player_rest` | 0.0157 | +0.00031 |
| Share of season games played | `share_season` | 0.2295 | +0.01103 |
| Share of the team's last 20 games played | `share_recent` | 0.0039 | -0.00002 |
| Durability rating | `durability` | 0.1572 | +0.00748 |

**Schedule** (12)

| Input | Column | SHAP (full model) | Shuffle (full model) |
|---|---|---|---|
| Second night of a back-to-back | `b2b` | 0.0000 | +0.00000 |
| First night of a back-to-back | `b2b_first` | 0.0000 | +0.00000 |
| Home game | `home` | 0.0000 | +0.00000 |
| Second night, on the road | `b2b_road` | 0.0000 | +0.00000 |
| Third game in four nights | `three_in_four` | 0.0004 | -0.00001 |
| Fourth game in six nights | `four_in_six` | 0.0034 | -0.00001 |
| Team days of rest | `team_rest` | 0.0059 | +0.00008 |
| Miles from home arena | `miles_home` | 0.0047 | +0.00002 |
| Miles since the last game | `miles_last` | 0.0049 | +0.00009 |
| Time zones crossed | `zones_crossed` | 0.0000 | +0.00000 |
| Game at altitude | `altitude` | 0.0000 | +0.00000 |
| Visiting at altitude | `altitude_visitor` | 0.0000 | +0.00000 |

**Team and incentives** (19)

| Input | Column | SHAP (full model) | Shuffle (full model) |
|---|---|---|---|
| Team's back-to-back rest rate last season | `team_rest_rate` | 0.0064 | -0.00008 |
| Conference standing | `conf_rank` | 0.0033 | +0.00001 |
| Team win rate | `win_pct` | 0.0056 | +0.00006 |
| Games behind tenth place | `games_back_10` | 0.0042 | -0.00000 |
| National TV | `national_tv` | 0.0190 | +0.00013 |
| Major national TV | `major_tv` | 0.0098 | +0.00004 |
| Games still needed for 65 | `to_65` | 0.0081 | +0.00002 |
| Games he can still miss for 65 | `slack_65` | 0.0203 | +0.00031 |
| 65 games still reachable | `can_65` | 0.0000 | +0.00000 |
| Team games left | `games_left` | 0.0115 | -0.00001 |
| Other stars missed the last game | `other_stars_missed_last` | 0.0000 | +0.00000 |
| Clinched a top-six seed | `clinched_6` | 0.0035 | +0.00004 |
| Clinched the top ten | `clinched_10` | 0.0000 | +0.00000 |
| Eliminated from the top ten | `eliminated_10` | 0.0000 | +0.00000 |
| Lottery position | `lottery_pos` | 0.0000 | +0.00000 |
| Share of season played | `progress` | 0.0025 | -0.00001 |
| Late and losing | `late_losing` | 0.0694 | +0.00153 |
| Elo edge | `elo_edge` | 0.0100 | +0.00021 |
| Elo gap, either way | `elo_abs` | 0.0155 | +0.00011 |

**New game-model columns** (each for the home team, the away team, and home minus away)

| Column | Meaning |
|---|---|
| `p_top1` | Chance the top player plays (full model) |
| `p_top2` | Chance the second player plays (full model) |
| `epl` | Expected points lost: sum over the three stars of chance he sits × shrunk swing |
| `epl_rating` | Expected points lost with twice the plain rating swing |
| `epl_rel` | Points lost against recent form (mine) |
| `epl_history` | Expected points lost, history-only chances (mine) |
| `epl_report` | Expected points lost, report-only chances (mine) |
| `p_top1_history` | Chance the top player plays, history-only model (mine) |
| `p_top2_history` | Chance the second player plays, history-only model (mine) |


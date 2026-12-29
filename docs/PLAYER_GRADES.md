# NFL player grades

Every expected starter gets a pregame grade, and the grades are averaged by
unit. **The live forest reads two of them:** the starting quarterback's grade and
the average of the other 21 starters, home minus away. The contenders' lineups are on the site at `/vegas/nfl?tab=starters`, refreshed by the NFL daily job.

- `NFL/data/player_grades.py`: the grades and the expected lineup
- `NFL/data/unit_grades.py`: the two live inputs → `data/nfl/unit_grades.csv`, refreshed before each daily forecast
- `NFL/model/eval_grade_inputs.py`: the test of those inputs → `data/nfl/grade_inputs_eval.json`
- `NFL/model/eval_grades.py`: the tests → `data/nfl/player_grades_eval.json`
- `NFL/daily/playoff_grades.py`: the contenders' lineups → `data/nfl/playoff_starters.csv`, `data/nfl/playoff_units.csv`

```
python -m NFL.model.eval_grades
python -m NFL.daily.playoff_grades
```

When a coach has named a starter and the schedule file is behind, add him to
`data/nfl/qb_overrides.json` under the game id.

## The grade

65 is an average starter at the position. 10 points is one standard deviation.
60% performance (stats per snap, recent games counting more), 30% reputation
(contract, draft slot, honors), 10% trust (share of snaps). The weights are a
judgment call, not fitted. They were 40/40/20 at first (see below). Players are compared with every projected starter at
their position since 2018, so this is not an all-time scale. Grades stop at 35
and 95. A player ruled out is removed and the next man starts.

The tests below call 75+ a star, which is one standard deviation above average
and about 17% of starters. That is a loose use of the word, so the site uses 80+
(about 8%). Under 55, about 16% of starters, is weak in both.

There is no public blocking stat for one lineman. His performance number is how
the team protected and ran in the games he played, plus his penalties. No PFF.

## In the live forest

Each season predicted by a forest fit on every season before it. Log loss,
with the gain over the forest without grades in standard errors:

| | 2019-23 (1,385) | 2024-26 (806) | Playoffs (89) |
|---|---|---|---|
| Without grades | 0.6392 | 0.6155 | 0.6280 |
| Final injury reports | 0.6375 (+2.7) | 0.6121 (+2.3) | 0.6292 (-0.4) |
| Tuesday, starting QB known | 0.6377 (+2.4) | 0.6139 (+1.2) | 0.6310 (-0.9) |
| Tuesday, QB guessed | 0.6379 (+2.1) | 0.6142 (+1.0) | 0.6316 (-1.1) |

The official pick locks on Tuesday, so the Tuesday rows are the fair guide to
the graded record. There is no sign of a playoff gain. Seasons before 2018 have
no grades; the forest fills those with the median gap.

A separate step on top of the forest did better in 2019-23 (0.6252) but was
worse than no grades in 2024-26 with Tuesday's information (0.6186), so the
grades went into the forest.

### Unit grades, and how many inputs to use

`python -m NFL.model.eval_feature_count` → `data/nfl/feature_count_eval.json`.
Log loss, single forests of 500 trees:

| | Inputs | 2019-23 | 2024-26 |
|---|---|---|---|
| Live | 49 | 0.6399 | 0.6166 |
| Two grades | 51 | 0.6384 | 0.6111 |
| Two grades + unit averages, gaps | 58 | 0.6360 | 0.6123 |
| Two grades + unit averages, raw | 67 | 0.6360 | 0.6124 |
| Two grades + best and worst lineman and receiver, gaps | 55 | 0.6370 | 0.6123 |
| Two grades + offense against the defense it faces, gaps | 56 | 0.6351 | 0.6114 |

Extra unit grades helped in 2019-23 and added nothing in 2024-26. Raw values
did not beat gaps.

For the number of inputs, 101 candidates were cut a few at a time and each size
was scored on seasons that did not choose the inputs. All 2,191 games: 101
inputs 0.6263, 51 0.6248, 40 0.6250, 25 0.6260, 12 0.6280, 7 0.6256, 2 0.6318.
The curve is flat and sizes from 7 to 101 are within noise. Capping the
variance inflation factor did worse: a cap of 5 scored 0.6283, a cap of 2
0.6381. The live set was left alone.

### Against the older quarterback number

The live forest had no quarterback input before this, only team passing
efficiency. The v2 research model has `qb_epa_prior`: passing EPA per attempt in
the quarterback's last season with 50 attempts. Unknown quarterbacks are set to
the 0.0 that `elo_variants.py` uses.

| | Grade | `qb_epa_prior` |
|---|---|---|
| Correlation with his passing EPA per dropback in the game | 0.29 | 0.19 |
| Points per standard deviation beyond the forest, 2018-23 (t) | 2.1 (5.1) | 0.6 (1.6) |
| The same, 2024-26 | 2.5 (4.1) | 0.6 (1.2) |
| The same, games with a new starter | 3.6 (5.2) | 1.1 (1.8) |
| Starts with a value | all | 86% |

## Results

2018-2023 chose the model; 2024-2026 (806 games, through week 16) is the check.
Lower log loss is better.

| | 2018-23 | 2024-26 | Playoffs (100 games) |
|---|---|---|---|
| Our forest | 0.6373 | 0.6155 | 0.6378 |
| Forest + QB grade + average of the other 21 | 0.6253 | 0.6111 | 0.6329 |
| Betting market (moneyline) | 0.6127 | 0.6010 | 0.6133 |
| Closing spread + the same grades | 0.6134 | 0.6035 | 0.6192 |

- The grades improve our forest by 3.3 standard errors in 2018-23 and 0.9 in the
  check. In the playoffs the gain is 0.4, which is no evidence either way.
- We are still behind the market, and adding the grades to the closing spread
  does not beat the market. This is not a proven betting edge.
- Games where this model differs from the closing spread by 3+ points went
  226-179 in 2018-23, 97-87 in the check and 19-17 in the playoffs. Break-even
  at -110 is 52.4%. The 3-point cutoff was one of several looked at.

### Which unit matters most

Points of margin per standard deviation of the unit's average grade, all units
together, 2018-2026 (t value in brackets):

| | QB | OL | DB | WR | FRONT | LB | TE | RB |
|---|---|---|---|---|---|---|---|---|
| Grades alone | 3.2 (9.6) | 1.7 (5.4) | 1.4 (5.3) | 1.3 (4.6) | 1.0 (3.6) | 0.8 (2.9) | 0.5 (1.7) | 0.1 (0.2) |
| Beyond our forest | 2.2 (5.9) | 0.8 (2.5) | 0.9 (3.3) | 0.9 (3.1) | 0.7 (2.5) | 0.6 (2.0) | 0.2 (0.8) | 0.0 (0.1) |

The line is second to the quarterback, but its lead over the secondary and
receivers is within noise. With the first weights it ranked below the secondary
and the front four in 2024-26 alone.

### Bad starters or stars

Points per non-QB starter, given the forest and the QB grade (t value):

| | under 55 | 75 or better |
|---|---|---|
| 2018-23 | -0.37 (-3.0) | +0.50 (3.8) |
| 2024-26 | -0.58 (-3.1) | -0.05 (-0.2) |

In 2018-23 both counted. In the check only bad starters did. With the first
weights this also held at cutoffs of 50/80 and 60/70.

### Injured starter, by replacement

Across the 21 non-QB spots, a good starter (70+) replaced by someone at 55+ cost
nothing measurable (-0.2 points, t -0.6). Replaced by someone under 55 he cost
0.9 points (t -2.0). For the line alone the same split shows no pattern, and
neither does playing out of position. Single-lineman grades are the weakest
ones here, so that is not proof the idea is wrong for the line.

### The weights

With 40% reputation, 40% performance and 20% trust the same model scored 0.6267
in 2018-23, 0.6080 in 2024-26 and 0.6343 in the playoffs. 60/30/10 is better in
the first and third and worse in the second. The drop in
2024-26 is 2.4 standard errors. Over all seasons the two are level (0.6206 each).

A player with few snaps is pulled toward average on performance, so a heavier
performance weight lifts unproven players: Drew Allar went from 52 to 58.

## Limits

- About 45 signals were tried, so some will look good by luck.
- Contracts are dated by year only, so an in-season extension shows from week 1.
  With the first weights, delaying every contract a season left the findings standing.
- Grade scales use all seasons' spread of grades, not only earlier ones.
- For finished games the starting quarterback is the one who started.
- Before a week's first injury report, a player ruled out last week and still
  inactive is treated as out. Rerun after Friday's report.

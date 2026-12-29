# NFL player grades

Every expected starter gets a pregame grade, and the grades are averaged by
unit. This is a test and a report. **No live pick uses it.** The contenders'
lineups are on the site at `/vegas/nfl?tab=starters`, refreshed by the NFL daily job.

- `NFL/data/player_grades.py`: the grades and the expected lineup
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
40% reputation (contract, draft slot, honors), 40% performance (stats per snap,
recent games counting more), 20% trust (share of snaps). The weights were set
in advance, not fitted. Players are compared with every projected starter at
their position since 2018, so this is not an all-time scale. Grades stop at 35
and 95. A player ruled out is removed and the next man starts.

The tests below call 75+ a star, which is one standard deviation above average
and about 17% of starters. That is a loose use of the word, so the site uses 80+
(about 9%). Under 55, about 17% of starters, is weak in both.

There is no public blocking stat for one lineman. His performance number is how
the team protected and ran in the games he played, plus his penalties. No PFF.

## Results

2018-2023 chose the model; 2024-2026 (806 games, through week 16) is the check.
Lower log loss is better.

| | 2018-23 | 2024-26 | Playoffs (100 games) |
|---|---|---|---|
| Our forest | 0.6373 | 0.6155 | 0.6378 |
| Forest + QB grade + average of the other 21 | 0.6267 | 0.6080 | 0.6343 |
| Betting market (moneyline) | 0.6127 | 0.6010 | 0.6133 |
| Closing spread + the same grades | 0.6144 | 0.6034 | 0.6187 |

- The grades improve our forest by 3.0 standard errors in 2018-23 and 1.6 in the
  check. In the playoffs the gain is 0.3, which is no evidence either way.
- We are still behind the market, and adding the grades to the closing spread
  does not beat the market. This is not a proven betting edge.
- Games where this model differs from the closing spread by 3+ points went
  216-172 in 2018-23, 85-66 in the check and 15-16 in the playoffs. Break-even
  at -110 is 52.4%. The 3-point cutoff was one of several looked at.

### Which unit matters most

Points of margin per standard deviation of the unit's average grade, all units
together, 2018-2026 (t value in brackets):

| | QB | OL | DB | WR | FRONT | LB | TE | RB |
|---|---|---|---|---|---|---|---|---|
| Grades alone | 3.2 (10.5) | 1.8 (6.0) | 1.5 (5.4) | 1.2 (4.3) | 1.0 (3.6) | 0.8 (3.0) | 0.6 (2.3) | 0.1 (0.3) |
| Beyond our forest | 2.2 (6.4) | 0.8 (2.6) | 0.9 (3.2) | 0.8 (2.8) | 0.7 (2.4) | 0.6 (2.1) | 0.3 (1.0) | 0.0 (0.0) |

The line is second to the quarterback, but its lead over the secondary and
receivers is within noise. In 2024-26 alone it ranks below the secondary and
the front four.

### Bad starters or stars

Points per non-QB starter, given the forest and the QB grade (t value):

| | under 55 | 75 or better |
|---|---|---|
| 2018-23 | -0.40 (-3.3) | +0.28 (2.0) |
| 2024-26 | -0.68 (-3.6) | -0.02 (-0.1) |

Bad starters matter more, and it holds with cutoffs of 50/80 and 60/70.

### Injured starter, by replacement

Across the 21 non-QB spots, a good starter (70+) replaced by someone at 55+ cost
nothing measurable (+0.2 points, t 0.6). Replaced by someone under 55 he cost
1.0 point (t -2.8). For the line alone the same split shows no pattern, and
neither does playing out of position. Single-lineman grades are the weakest
ones here, so that is not proof the idea is wrong for the line.

## Limits

- About 45 signals were tried, so some will look good by luck.
- Contracts are dated by year only, so an in-season extension shows from week 1.
  Delaying every contract a season leaves the findings standing.
- Grade scales use all seasons' spread of grades, not only earlier ones.
- For finished games the starting quarterback is the one who started.
- Before a week's first injury report, a player ruled out last week and still
  inactive is treated as out. Rerun after Friday's report.

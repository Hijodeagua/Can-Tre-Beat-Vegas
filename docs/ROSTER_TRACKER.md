# Roster tracker

Weekly availability numbers for every NFL and college team, and the tests of
whether they improve the forecasts. **Tracking only: no live pick, published
probability or email reads any of this.** The adjusted probabilities are
logged beside the current ones in a shadow ledger.

| | NFL | College |
|---|---|---|
| Builder | `python -m NFL.data.availability` | `python -m CFB.data.availability` |
| Team table | `data/nfl/roster_tracker.csv` (2018 on) | `data/college_football/roster_tracker.csv` (2014 on) |
| Players behind it | `data/nfl/roster_tracker_players/` | `data/college_football/roster_tracker_players/` |
| Signal tests | `python -m NFL.model.eval_availability` | `python -m CFB.model.eval_availability` |
| Shadow ledger | `data/nfl/predictions/shadow.csv` | `data/college_football/predictions/shadow.csv` |

`--from YEAR` backfills. `python -m common.roster_report` writes
`reports/roster_tracker/latest.md`. Column definitions and sources are in each
builder's docstring. Blank means unknown and is never a zero.

## Coverage

NFL, share of team-games with a value:

| | 2018-2026 |
|---|---|
| `ol_out` | 97 to 100% each season |
| All five regular linemen identified | 95 to 97% (80.5% in 2020) |
| Rookie snap share | 93 to 94% (blank in week 1, when there are no snaps yet) |

College:

| | 2014-2024 | 2025 | 2026 |
|---|---|---|---|
| `ol_out` | none | 21.5% | 51.1% |
| Freshman starters | none | 37.1% | 72.5% |
| Best players | 87 to 92% | 87 to 92% | 92.2% |
| Freshman class grade | about 99% | about 99% | 98.6% |
| Returning production | 98 to 100% | 98 to 100% | 100% |

College starter lists only exist from 2025. That is too little data to test
missing linemen or freshman starters, so those are tracked and not tested.

### Hand checks

Eleven NFL team-weeks were compared with public injury reports: 2018 week 10
WAS, 2019 week 6 SEA, 2021 week 5 NE, 2022 week 11 LA, 2023 week 2 BAL and
SEA, 2025 week 3 TB, 2025 week 15 ARI, 2026 week 8 GB, 2026 week 16 TB, and
2020 week 6 PHI. Ten matched in full. For PHI, Lane Johnson matched and Jason
Peters' reserve status could not be confirmed from what was found.

## What each row may see

- Snaps, touches and starters come only from earlier games, so a lineman hurt
  during a game does not count as out for that game.
- NFL injury rows must be stamped before kickoff. The 2025 and later files have
  no stamps, so the league's 4 PM ET filing deadline is used and marked
  `league_deadline`.
- Honors come from earlier seasons, plus the preseason Top 100. The Top 100
  file ends at 2025, so that list stands in for 2026.
- A row is frozen at kickoff. A failed download blanks upcoming rows and leaves
  played rows, and the forecast, as they were.

## Results

Each cell is log loss / Brier, then the paired gain in log loss over the
current model on the same games and that gain in standard errors. Positive is
better.

### NFL

Tried: 8 signals and their combination on 2 bases, plus a 9-step penalty grid.
Fit on 2018-23. Penalty 0 reproduces 0.62952 (2005-23) and 0.62358 (2024-25).

`ol_out_penalty`, Elo points per regular lineman out:

| Penalty (Elo) | Fit 2018-23 | Test 2024-25 | 2026 to date |
|---|---|---|---|
| 0 | 0.64096 / 0.22368 | 0.62358 / 0.21671 | 0.61410 / 0.21241 |
| 5 | 0.64079 / 0.22361 (+0.67 SE) | 0.62337 / 0.21661 (+0.49 SE) | 0.61363 / 0.21219 (+0.74 SE) |
| 10 | 0.64072 / 0.22359 (+0.46 SE) | 0.62326 / 0.21655 (+0.38 SE) | 0.61326 / 0.21201 (+0.66 SE) |
| 15 | 0.64076 / 0.22362 (+0.26 SE) | 0.62324 / 0.21653 (+0.26 SE) | 0.61298 / 0.21187 (+0.59 SE) |
| 20 | 0.64091 / 0.22370 (+0.05 SE) | 0.62333 / 0.21656 (+0.14 SE) | 0.61281 / 0.21178 (+0.51 SE) |
| 25 | 0.64117 / 0.22382 (-0.16 SE) | 0.62352 / 0.21663 (+0.03 SE) | 0.61273 / 0.21174 (+0.43 SE) |
| 30 | 0.64153 / 0.22399 (-0.37 SE) | 0.62381 / 0.21674 (-0.09 SE) | 0.61275 / 0.21173 (+0.36 SE) |
| 35 | 0.64200 / 0.22420 (-0.57 SE) | 0.62419 / 0.21689 (-0.21 SE) | 0.61286 / 0.21178 (+0.28 SE) |
| 40 | 0.64257 / 0.22445 (-0.78 SE) | 0.62467 / 0.21708 (-0.32 SE) | 0.61307 / 0.21186 (+0.20 SE) |

**Elo base**

| Signal | Test 2024-25 | 2026 to date |
|---|---|---|
| current model | 0.62316 / 0.21679 | 0.61182 / 0.21291 |
| `ol_out` | 0.62287 / 0.21664 (+0.00029, +0.30 SE) | 0.61063 / 0.21231 (+0.00119, +0.80 SE) |
| `ol_returning_starters` | 0.62310 / 0.21672 (+0.00007, +0.10 SE) | 0.61145 / 0.21279 (+0.00037, +0.31 SE) |
| `young_snap_share` | 0.62336 / 0.21688 (-0.00020, -0.26 SE) | 0.61088 / 0.21254 (+0.00095, +0.79 SE) |
| `young_snap_share_ol` | 0.62659 / 0.21856 (-0.00342, -1.76 SE) | 0.61533 / 0.21449 (-0.00351, -1.04 SE) |
| `young_quality` | 0.62323 / 0.21689 (-0.00007, -0.07 SE) | 0.61174 / 0.21292 (+0.00008, +0.05 SE) |
| `stars_out` | 0.61887 / 0.21481 (+0.00429, +1.97 SE) | 0.61631 / 0.21476 (-0.00449, -1.17 SE) |
| `star_score_missing` | 0.61965 / 0.21515 (+0.00351, +2.41 SE) | 0.61401 / 0.21380 (-0.00218, -0.82 SE) |
| `star_score_available` | 0.62091 / 0.21561 (+0.00225, +1.01 SE) | 0.61826 / 0.21586 (-0.00644, -1.73 SE) |
| all together | 0.62971 / 0.22008 (-0.00655, -1.39 SE) | 0.62104 / 0.21715 (-0.00922, -1.39 SE) |

**Forest base**

| Signal | Test 2024-25 | 2026 to date |
|---|---|---|
| current model | 0.62640 / 0.21820 | 0.63169 / 0.22091 |
| `ol_out` | 0.62625 / 0.21813 (+0.00015, +0.36 SE) | 0.63130 / 0.22080 (+0.00039, +0.59 SE) |
| `ol_returning_starters` | 0.62583 / 0.21794 (+0.00057, +1.23 SE) | 0.63150 / 0.22088 (+0.00019, +0.26 SE) |
| `young_snap_share` | 0.62575 / 0.21791 (+0.00065, +1.20 SE) | 0.63002 / 0.22027 (+0.00167, +1.91 SE) |
| `young_snap_share_ol` | 0.62612 / 0.21808 (+0.00028, +0.55 SE) | 0.63112 / 0.22074 (+0.00057, +0.70 SE) |
| `young_quality` | 0.62647 / 0.21822 (-0.00007, -0.14 SE) | 0.63153 / 0.22087 (+0.00016, +0.19 SE) |
| `stars_out` | 0.62547 / 0.21778 (+0.00093, +2.05 SE) | 0.63132 / 0.22080 (+0.00037, +0.52 SE) |
| `star_score_missing` | 0.62513 / 0.21760 (+0.00127, +2.37 SE) | 0.63158 / 0.22090 (+0.00011, +0.12 SE) |
| `star_score_available` | 0.62472 / 0.21746 (+0.00168, +1.63 SE) | 0.63186 / 0.22108 (-0.00017, -0.10 SE) |
| all together | 0.62347 / 0.21687 (+0.00293, +2.34 SE) | 0.63087 / 0.22059 (+0.00082, +0.39 SE) |

**Nothing here is worth shipping yet.** The lineman penalty points the right
way in every window but never clears one standard error. Best players out
helped in 2024-25 and then reversed on the Elo base in 2026. With this many
comparisons, one or two results near 2 standard errors are expected by chance.

### College football

Tried: 7 signals and two combinations on 2 bases. Fit 2014-22, FBS against FBS.
The pair was chosen after all three windows had been seen, so its numbers are
not a clean holdout test. (It has the two largest forest gains on 2023;
`star_score_available` also helped on both bases that year and was left out.)

**Elo base**

| Signal | Validation 2023 | Test 2024-25 | 2026 to date |
|---|---|---|---|
| current model | 0.54436 / 0.18355 | 0.55362 / 0.18889 | 0.56010 / 0.18919 |
| `fr_class_grade` | 0.53790 / 0.18149 (+0.00646, +2.41 SE) | 0.55211 / 0.18846 (+0.00152, +0.75 SE) | 0.55427 / 0.18678 (+0.00583, +2.04 SE) |
| `fr_touch_share` | 0.54526 / 0.18383 (-0.00090, -0.72 SE) | 0.55383 / 0.18899 (-0.00021, -0.25 SE) | 0.55857 / 0.18877 (+0.00153, +1.33 SE) |
| `fr_touch_quality` | 0.54514 / 0.18385 (-0.00078, -0.80 SE) | 0.55321 / 0.18874 (+0.00042, +0.77 SE) | 0.55905 / 0.18881 (+0.00105, +1.44 SE) |
| `returning_production` | 0.53483 / 0.17989 (+0.00953, +1.90 SE) | 0.55310 / 0.18909 (+0.00052, +0.13 SE) | 0.56146 / 0.18924 (-0.00136, -0.24 SE) |
| `stars_out` | 0.54537 / 0.18395 (-0.00101, -1.27 SE) | 0.55366 / 0.18885 (-0.00003, -0.09 SE) | 0.55949 / 0.18890 (+0.00061, +1.18 SE) |
| `star_score_missing` | 0.54605 / 0.18425 (-0.00169, -1.85 SE) | 0.55393 / 0.18898 (-0.00030, -0.95 SE) | 0.55952 / 0.18893 (+0.00058, +1.11 SE) |
| `star_score_available` | 0.54060 / 0.18193 (+0.00376, +1.37 SE) | 0.55184 / 0.18788 (+0.00179, +0.92 SE) | 0.55541 / 0.18715 (+0.00469, +1.66 SE) |
| all together | 0.52500 / 0.17634 (+0.01936, +3.19 SE) | 0.55013 / 0.18786 (+0.00350, +0.74 SE) | 0.55146 / 0.18569 (+0.00864, +1.23 SE) |
| class grade + returning | 0.52724 / 0.17742 (+0.01712, +3.08 SE) | 0.55226 / 0.18897 (+0.00136, +0.30 SE) | 0.55899 / 0.18821 (+0.00111, +0.15 SE) |

**Forest base**

| Signal | Validation 2023 | Test 2024-25 | 2026 to date |
|---|---|---|---|
| current model | 0.54678 / 0.18414 | 0.54989 / 0.18646 | 0.55955 / 0.18928 |
| `fr_class_grade` | 0.54295 / 0.18284 (+0.00383, +2.39 SE) | 0.54751 / 0.18562 (+0.00237, +1.86 SE) | 0.55537 / 0.18773 (+0.00418, +2.39 SE) |
| `fr_touch_share` | 0.54727 / 0.18432 (-0.00049, -1.03 SE) | 0.54988 / 0.18646 (+0.00001, +0.04 SE) | 0.55884 / 0.18903 (+0.00070, +1.51 SE) |
| `fr_touch_quality` | 0.54785 / 0.18459 (-0.00107, -2.06 SE) | 0.54990 / 0.18646 (-0.00002, -0.05 SE) | 0.55863 / 0.18890 (+0.00091, +1.89 SE) |
| `returning_production` | 0.54433 / 0.18319 (+0.00245, +1.97 SE) | 0.54791 / 0.18571 (+0.00198, +1.93 SE) | 0.55683 / 0.18830 (+0.00272, +1.86 SE) |
| `stars_out` | 0.54743 / 0.18438 (-0.00064, -1.55 SE) | 0.55026 / 0.18661 (-0.00037, -1.38 SE) | 0.55906 / 0.18908 (+0.00049, +1.18 SE) |
| `star_score_missing` | 0.54734 / 0.18434 (-0.00055, -1.24 SE) | 0.55024 / 0.18657 (-0.00036, -1.21 SE) | 0.55914 / 0.18911 (+0.00040, +0.84 SE) |
| `star_score_available` | 0.54657 / 0.18404 (+0.00022, +0.27 SE) | 0.55018 / 0.18655 (-0.00030, -0.53 SE) | 0.55785 / 0.18865 (+0.00169, +2.07 SE) |
| all together | 0.54006 / 0.18157 (+0.00672, +3.18 SE) | 0.54601 / 0.18499 (+0.00388, +2.25 SE) | 0.55199 / 0.18647 (+0.00755, +2.95 SE) |
| class grade + returning | 0.53918 / 0.18135 (+0.00760, +3.72 SE) | 0.54528 / 0.18481 (+0.00461, +2.63 SE) | 0.55268 / 0.18671 (+0.00687, +2.60 SE) |

**Freshman class grade plus returning production is the one to watch.** On the
forest, which makes the live college picks, the pair improved all three
windows. Three reasons it is in shadow mode and not a ship recommendation: the
pair was picked with the later results in view; the gain nearly disappears on
the Elo base in 2024-26; and the returning production file does not document how "returning" is decided. If it uses that season's
game rosters, players lost before the opener leak in. Forward logging settles
the first and third, because the shadow row is written before kickoff.

The other college signals are not worth shipping.

## Shadow mode

- NFL: `ol_out_penalty` = 10, the value picked on 2018-23.
- College: the production forest refit with class grade and returning
  production. The shipped probability moves by the difference it makes.

The ledgers are separate files because `grades.csv` is append-only and new
columns would rewrite it. To turn a signal on for live picks, that is a
separate change that needs approval. `ol_out_penalty` defaults to 0.0 in
`NFL/elo/engine.py`. To stop logging, delete the "Refresh roster tracker" step
in the two daily workflows.

## Sunday timing

nflverse refreshes injuries and rosters at about 07:00 and 17:00 UTC, so the
final Friday and Saturday reports are in the file by our 10:00 UTC Sunday run.
The problem is our run: GitHub starts it late. On Sundays from Nov 1 to Dec 27,
2026 it started between 15:29 and 18:25 UTC, and the Dec 13 run started at
01:30 UTC on Dec 14, after the games. The 1 PM ET games kick off at 18:00 UTC.
A run that starts after kickoff logs nothing for those games.

Proposed fix, not applied because it also moves the live emails: start the
workflow from an outside scheduler through `workflow_dispatch`, or move the
cron to an earlier off-peak minute.

## Choices made

- Regular lineman: top five by average snap share over the last three games,
  above 30%. Early in a season the window reaches into last season.
- Questionable does not count as out. Neither do game-day inactives, which post
  90 minutes before kickoff. Practice-squad and cut players are not counted.
- Kickers, punters and long snappers are excluded from best players. Five per
  team.
- Redshirt freshmen count as freshmen, and true freshmen are flagged. The
  roster file's class year is only reliable from 2025, so earlier seasons use
  recruiting-class matches, which are true freshmen only.
- College "out" means the player missed the team's last game. There is no
  public injury report in the data.

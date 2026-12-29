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
| Shadow ledger | `data/nfl/predictions/shadow.csv` and `shadow_qb.csv` | `data/college_football/predictions/shadow.csv` |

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
| Returning production (possible hindsight) | 98 to 100% | 98 to 100% | 100% |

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
- An upcoming NFL game stays blank until the team's latest finished game is in
  the snap counts, so a feed running behind cannot pass old lineups as current.
- A row is frozen at kickoff. A failed download blanks upcoming rows and leaves
  played rows, and the forecast, as they were.

## Results

Each cell is log loss / Brier, then the paired gain in log loss over the
current model on the same games and that gain in standard errors. Positive is
better.

### NFL

Tried: 10 signals and one combination, each on 2 bases, plus penalty grids of 9 (linemen) and 16 (quarterbacks) steps.

The Elo base is fit on 2018-23. The forest is refit for each test season on
2002 through the season before it, close to how the live forest trains (live
also uses this season's finished games). Penalty 0 reproduces 0.62952
(2005-23) and 0.62358 (2024-25).

**What shadow mode logs.** The forest's probability, moved by each penalty the
way the shadow ledger moves the shipped one:

| Shadow adjustment | Test 2024-25 | 2026 to date |
|---|---|---|
| forest, unadjusted | 0.61737 / 0.21461 | 0.61108 / 0.21226 |
| linemen, 10 Elo each | 0.61694 / 0.21440 (+0.00043, +0.51 SE) | 0.61035 / 0.21194 (+0.00073, +0.56 SE) |
| quarterback, 70 Elo | 0.61377 / 0.21289 (+0.00360, +1.60 SE) | 0.60800 / 0.21060 (+0.00308, +0.74 SE) |

**Taking Elo off for a quarterback out is the one to watch in the NFL.** It
points the right way in every window, on the Elo and on the forest, but is
still under 2 standard errors on the forest. Its games are few and come from a
handful of teams: 23 games and 6 teams in 2024, 39 and 7 in 2025, 31 and 9 in
2026. They are not independent, so the standard errors are too generous.

`qb_out_penalty`, Elo points for a top-five quarterback out. 70 was picked on
2018-23 alone:

| Penalty (Elo) | Fit 2018-23 | Test 2024-25 | 2026 to date |
|---|---|---|---|
| 0 | 0.64096 / 0.22368 | 0.62358 / 0.21671 | 0.61410 / 0.21241 |
| 10 | 0.64053 / 0.22349 (+2.29 SE) | 0.62273 / 0.21632 (+2.52 SE) | 0.61339 / 0.21205 (+1.20 SE) |
| 20 | 0.64016 / 0.22334 (+2.13 SE) | 0.62194 / 0.21596 (+2.44 SE) | 0.61275 / 0.21172 (+1.14 SE) |
| 30 | 0.63986 / 0.22322 (+1.97 SE) | 0.62121 / 0.21562 (+2.36 SE) | 0.61219 / 0.21142 (+1.07 SE) |
| 40 | 0.63961 / 0.22312 (+1.81 SE) | 0.62054 / 0.21531 (+2.28 SE) | 0.61170 / 0.21115 (+1.01 SE) |
| 50 | 0.63943 / 0.22305 (+1.65 SE) | 0.61993 / 0.21502 (+2.20 SE) | 0.61129 / 0.21091 (+0.95 SE) |
| 60 | 0.63930 / 0.22301 (+1.49 SE) | 0.61939 / 0.21477 (+2.11 SE) | 0.61096 / 0.21070 (+0.88 SE) |
| 70 | 0.63923 / 0.22299 (+1.33 SE) | 0.61890 / 0.21453 (+2.03 SE) | 0.61070 / 0.21052 (+0.82 SE) |
| 80 | 0.63923 / 0.22301 (+1.17 SE) | 0.61846 / 0.21433 (+1.95 SE) | 0.61052 / 0.21037 (+0.76 SE) |
| 90 | 0.63928 / 0.22304 (+1.01 SE) | 0.61809 / 0.21415 (+1.86 SE) | 0.61041 / 0.21025 (+0.69 SE) |
| 100 | 0.63939 / 0.22311 (+0.85 SE) | 0.61778 / 0.21399 (+1.78 SE) | 0.61038 / 0.21016 (+0.63 SE) |
| 110 | 0.63956 / 0.22320 (+0.69 SE) | 0.61753 / 0.21386 (+1.69 SE) | 0.61041 / 0.21010 (+0.57 SE) |
| 120 | 0.63978 / 0.22331 (+0.53 SE) | 0.61733 / 0.21376 (+1.61 SE) | 0.61052 / 0.21006 (+0.51 SE) |
| 130 | 0.64006 / 0.22345 (+0.37 SE) | 0.61720 / 0.21368 (+1.52 SE) | 0.61069 / 0.21005 (+0.44 SE) |
| 140 | 0.64040 / 0.22360 (+0.22 SE) | 0.61712 / 0.21363 (+1.43 SE) | 0.61093 / 0.21007 (+0.38 SE) |
| 150 | 0.64079 / 0.22378 (+0.06 SE) | 0.61710 / 0.21361 (+1.34 SE) | 0.61123 / 0.21010 (+0.32 SE) |

`ol_out_penalty`, Elo points per regular lineman out. 10 was picked on 2018-23:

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

`stars_out_qb` and `stars_out_non_qb` split `stars_out`. "All together" uses
`stars_out`, not the two halves.

**Elo base**

| Signal | Test 2024-25 | 2026 to date |
|---|---|---|
| current model | 0.62316 / 0.21679 | 0.61182 / 0.21291 |
| `ol_out` | 0.62287 / 0.21664 (+0.00029, +0.30 SE) | 0.61063 / 0.21231 (+0.00119, +0.80 SE) |
| `ol_returning_starters` | 0.62310 / 0.21672 (+0.00007, +0.10 SE) | 0.61145 / 0.21279 (+0.00037, +0.31 SE) |
| `young_snap_share` | 0.62336 / 0.21688 (-0.00020, -0.26 SE) | 0.61088 / 0.21254 (+0.00095, +0.79 SE) |
| `young_snap_share_ol` | 0.62659 / 0.21856 (-0.00342, -1.76 SE) | 0.61533 / 0.21449 (-0.00351, -1.04 SE) |
| `young_quality` | 0.62323 / 0.21689 (-0.00007, -0.07 SE) | 0.61174 / 0.21292 (+0.00008, +0.05 SE) |
| `stars_out` | 0.61887 / 0.21481 (+0.00429, +1.97 SE) | 0.61588 / 0.21455 (-0.00406, -1.06 SE) |
| `stars_out_qb` | 0.61737 / 0.21417 (+0.00579, +2.26 SE) | 0.60764 / 0.21060 (+0.00419, +0.94 SE) |
| `stars_out_non_qb` | 0.62115 / 0.21585 (+0.00201, +1.29 SE) | 0.61567 / 0.21459 (-0.00385, -1.49 SE) |
| `star_score_missing` | 0.61965 / 0.21515 (+0.00351, +2.41 SE) | 0.61384 / 0.21371 (-0.00202, -0.76 SE) |
| `star_score_available` | 0.62091 / 0.21561 (+0.00225, +1.01 SE) | 0.61799 / 0.21573 (-0.00616, -1.68 SE) |
| all together | 0.62971 / 0.22008 (-0.00655, -1.39 SE) | 0.62018 / 0.21672 (-0.00836, -1.25 SE) |

**Forest base**

| Signal | Test 2024-25 | 2026 to date |
|---|---|---|
| current model | 0.61737 / 0.21461 | 0.61108 / 0.21226 |
| `ol_out` | 0.61741 / 0.21458 (-0.00004, -0.08 SE) | 0.61222 / 0.21274 (-0.00113, -1.69 SE) |
| `ol_returning_starters` | 0.61741 / 0.21458 (-0.00004, -0.09 SE) | 0.61221 / 0.21272 (-0.00112, -1.54 SE) |
| `young_snap_share` | 0.61747 / 0.21459 (-0.00010, -0.20 SE) | 0.61224 / 0.21276 (-0.00116, -1.55 SE) |
| `young_snap_share_ol` | 0.61757 / 0.21463 (-0.00020, -0.40 SE) | 0.61227 / 0.21278 (-0.00119, -1.59 SE) |
| `young_quality` | 0.61764 / 0.21467 (-0.00027, -0.55 SE) | 0.61228 / 0.21279 (-0.00119, -1.53 SE) |
| `stars_out` | 0.61750 / 0.21461 (-0.00013, -0.28 SE) | 0.61236 / 0.21281 (-0.00128, -1.76 SE) |
| `stars_out_qb` | 0.61730 / 0.21454 (+0.00007, +0.16 SE) | 0.61239 / 0.21281 (-0.00130, -1.96 SE) |
| `stars_out_non_qb` | 0.61760 / 0.21465 (-0.00023, -0.47 SE) | 0.61247 / 0.21287 (-0.00139, -2.06 SE) |
| `star_score_missing` | 0.61733 / 0.21451 (+0.00004, +0.08 SE) | 0.61231 / 0.21279 (-0.00123, -1.35 SE) |
| `star_score_available` | 0.61683 / 0.21430 (+0.00054, +0.90 SE) | 0.61235 / 0.21284 (-0.00127, -1.25 SE) |
| all together | 0.61542 / 0.21369 (+0.00195, +2.41 SE) | 0.61290 / 0.21304 (-0.00182, -1.26 SE) |

What the split shows, on the Elo base: the quarterback part helped in both
windows, and the rest of the list helped in 2024-25 and hurt in 2026. That is
why `stars_out` as a whole reversed.

As forest inputs, none of these signals helps. The forest gains reported
earlier came from a baseline trained on 2018-23 only (0.62640 and 0.63169);
trained like live it scores 0.61737 and 0.61108, and the gains are gone. Two
cautions on the forest table:

- **Differences under about 0.001 are noise.** Each number averages six random
  seeds. Repeating the unchanged 2026 baseline with other seeds moved it
  between 0.61097 and 0.61170, and adding an empty column cost about 0.0005 at
  six seeds. The standard errors do not include this, so the small losses on
  every 2026 row are not evidence that the signals hurt.
- The tracker starts in 2018, so the 2002-17 training games carry no signal,
  which makes a real effect harder for the forest to learn.

### College football

Tried: 7 signals and two combinations on 2 bases. Fit 2014-22 for 2023 and
2014-23 for later seasons, FBS against FBS.

**Freshman class grade, early in the season, is the one to watch.** Gain from
`fr_class_grade` alone, by part of the season:

| Base | Games | Validation 2023 | Test 2024-25 | 2026 to date |
|---|---|---|---|---|
| forest | weeks 1-5 | +0.00790, +2.83 SE (n=272) | +0.00925, +3.81 SE (n=492) | +0.00745, +2.59 SE (n=271) |
| forest | later | +0.00170, +0.87 SE (n=520) | -0.00067, -0.45 SE (n=1114) | +0.00250, +1.14 SE (n=529) |
| elo | weeks 1-5 | +0.00900, +2.11 SE (n=272) | +0.00973, +2.81 SE (n=492) | +0.01448, +3.45 SE (n=271) |
| elo | later | +0.00513, +1.50 SE (n=520) | -0.00211, -0.85 SE (n=1114) | +0.00140, +0.37 SE (n=529) |

"Later" is everything after week 5, bowls and playoffs included. The gain is
in the first five weeks, before results have told the models much. Both the
signal and the week limit were chosen after all three windows had been seen,
so this is not a clean holdout test. Forward logging is.

† marks rows that use returning production and **may carry hindsight** (next
section). Do not read them as forecasts.

**Elo base**, all weeks

| Signal | Validation 2023 | Test 2024-25 | 2026 to date |
|---|---|---|---|
| current model | 0.54436 / 0.18355 | 0.55362 / 0.18889 | 0.56010 / 0.18919 |
| `fr_class_grade` | 0.53790 / 0.18149 (+0.00646, +2.41 SE) | 0.55211 / 0.18846 (+0.00152, +0.75 SE) | 0.55427 / 0.18678 (+0.00583, +2.04 SE) |
| `fr_touch_share` | 0.54526 / 0.18383 (-0.00090, -0.72 SE) | 0.55383 / 0.18899 (-0.00021, -0.25 SE) | 0.55857 / 0.18877 (+0.00153, +1.33 SE) |
| `fr_touch_quality` | 0.54514 / 0.18385 (-0.00078, -0.80 SE) | 0.55321 / 0.18874 (+0.00042, +0.77 SE) | 0.55905 / 0.18881 (+0.00105, +1.44 SE) |
| `returning_production` † | 0.53483 / 0.17989 (+0.00953, +1.90 SE) | 0.55310 / 0.18909 (+0.00052, +0.13 SE) | 0.56146 / 0.18924 (-0.00136, -0.24 SE) |
| `stars_out` | 0.54537 / 0.18395 (-0.00101, -1.27 SE) | 0.55366 / 0.18885 (-0.00003, -0.09 SE) | 0.55949 / 0.18890 (+0.00061, +1.18 SE) |
| `star_score_missing` | 0.54605 / 0.18425 (-0.00169, -1.85 SE) | 0.55393 / 0.18898 (-0.00030, -0.95 SE) | 0.55952 / 0.18893 (+0.00058, +1.11 SE) |
| `star_score_available` | 0.54060 / 0.18193 (+0.00376, +1.37 SE) | 0.55184 / 0.18788 (+0.00179, +0.92 SE) | 0.55541 / 0.18715 (+0.00469, +1.66 SE) |
| all together † | 0.52500 / 0.17634 (+0.01936, +3.19 SE) | 0.55013 / 0.18786 (+0.00350, +0.74 SE) | 0.55146 / 0.18569 (+0.00864, +1.23 SE) |
| class grade + returning † | 0.52724 / 0.17742 (+0.01712, +3.08 SE) | 0.55226 / 0.18897 (+0.00136, +0.30 SE) | 0.55899 / 0.18821 (+0.00111, +0.15 SE) |

**Forest base**, all weeks

| Signal | Validation 2023 | Test 2024-25 | 2026 to date |
|---|---|---|---|
| current model | 0.54678 / 0.18414 | 0.54989 / 0.18646 | 0.55955 / 0.18928 |
| `fr_class_grade` | 0.54295 / 0.18284 (+0.00383, +2.39 SE) | 0.54751 / 0.18562 (+0.00237, +1.86 SE) | 0.55537 / 0.18773 (+0.00418, +2.39 SE) |
| `fr_touch_share` | 0.54727 / 0.18432 (-0.00049, -1.03 SE) | 0.54988 / 0.18646 (+0.00001, +0.04 SE) | 0.55884 / 0.18903 (+0.00070, +1.51 SE) |
| `fr_touch_quality` | 0.54785 / 0.18459 (-0.00107, -2.06 SE) | 0.54990 / 0.18646 (-0.00002, -0.05 SE) | 0.55863 / 0.18890 (+0.00091, +1.89 SE) |
| `returning_production` † | 0.54433 / 0.18319 (+0.00245, +1.97 SE) | 0.54791 / 0.18571 (+0.00198, +1.93 SE) | 0.55683 / 0.18830 (+0.00272, +1.86 SE) |
| `stars_out` | 0.54743 / 0.18438 (-0.00064, -1.55 SE) | 0.55026 / 0.18661 (-0.00037, -1.38 SE) | 0.55906 / 0.18908 (+0.00049, +1.18 SE) |
| `star_score_missing` | 0.54734 / 0.18434 (-0.00055, -1.24 SE) | 0.55024 / 0.18657 (-0.00036, -1.21 SE) | 0.55914 / 0.18911 (+0.00040, +0.84 SE) |
| `star_score_available` | 0.54657 / 0.18404 (+0.00022, +0.27 SE) | 0.55018 / 0.18655 (-0.00030, -0.53 SE) | 0.55785 / 0.18865 (+0.00169, +2.07 SE) |
| all together † | 0.54006 / 0.18157 (+0.00672, +3.18 SE) | 0.54601 / 0.18499 (+0.00388, +2.25 SE) | 0.55199 / 0.18647 (+0.00755, +2.95 SE) |
| class grade + returning † | 0.53918 / 0.18135 (+0.00760, +3.72 SE) | 0.54528 / 0.18481 (+0.00461, +2.63 SE) | 0.55268 / 0.18671 (+0.00687, +2.60 SE) |

The other college signals are not worth shipping.

### Returning production: possible hindsight

**It cannot be shown to be preseason only, so it is out of the shadow.**
Checked on 2026-12-29 in the source's own code
(`cfb_returning_production.py` in sportsdataverse-py, and the build scripts
and logs in cfbfastR-cfb-data).

- **How a player counts as returned:** he produced for the team last season
  and is on this season's roster in *either* of two lists. One is ESPN's
  roster file, which is built from game rosters and only lists players who
  have dressed. The other is a College Football Data roster file that the code
  calls preseason.
- **The file changes in season.** The current season is rebuilt by the daily
  job. The 2026 file was last replaced on 2026-12-28. The row count stayed at
  236 through December; whether individual values moved was not checked,
  because old copies are not kept.
- **Past seasons are not snapshots either.** The "preseason" rosters are
  rewritten later: the 2018 file was first added in September 2021, and the
  2025 file was rewritten in July and August 2026.
- **Size of the known leak**, from rebuilding the offensive half (it matches
  the published numbers at 0.998 correlation or better): the share of returning
  players who are on the game rosters only was 4.0% in 2018, 0.2% in 2022, 2.4%
  in 2024, 0.4% in 2025 and 1.0% in 2026. Most teams do not move, but single
  teams move by up to 0.73 (2018) and 0.42 (2024) on a 0 to 1 scale.

The tracker still records the column. It should not go into a forecast
unless it is captured before week 1 and frozen.

## Shadow mode

| Ledger | Adjustment | Covers |
|---|---|---|
| `data/nfl/predictions/shadow.csv` | 10 Elo per regular lineman out | every game with a final injury report |
| `data/nfl/predictions/shadow_qb.csv` | 70 Elo for a top-five quarterback out | the same |
| `data/college_football/predictions/shadow.csv` | production forest refit with `fr_class_grade` | regular season weeks 1-5 |

Outside that coverage the game is still logged, with a blank `p_shadow`. Bowls
are numbered from week 1 again, so the college rule checks the season type as
well as the week. **The next college number comes in week 1 of 2027.**

"Top-five quarterback" means one of the team's five best players in this
tracker. About half of teams have one; a starter outside the top five is not
counted. A quarterback who has been out for weeks keeps counting as out, even
though the team's rating has partly adjusted by then.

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

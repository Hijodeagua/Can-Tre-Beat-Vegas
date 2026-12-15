# Women's international Elo + 2027 Women's World Cup forecast

The women's twin of [`soccer/`](../soccer/SPEC.md). Same martj42 schema,
women-specific rules, tuned by a walk-forward backtest, feeding a 50,000-run
Monte Carlo of the 2027 Women's World Cup (Brazil, 24 June to 25 July 2027).
Site: the "Women's World Cup" tab on `/vegas/soccer`
(`web/app/components/WomensWorldCup.tsx`).

## Pipeline

```bash
python -m soccer_women.data.fetch_results   # martj42/womens-international-results -> data/raw/
python -m soccer_women.data.clean           # aliases, issue #3 fixes, reports/tournaments.txt
python -m soccer_women.model.backtest       # grid + walk-forward backtest -> reports/, artifacts/tuned_config.json
python -m soccer_women.model.goals          # Poisson + Dixon-Coles fit -> artifacts/params.json
python -m soccer_women.model.export_ratings # artifacts/elo_ratings_women.json
python -m soccer_women.model.export_history # month-by-month Elo since Dec 2018 -> womens_elo_history.json
python -m soccer_women.model.simulate       # web/public/data/soccer/womens_wc_2027.json (played 2027 results locked in)
python -m soccer_women.model.freeze --auto  # snapshot -> womens_wc_2027_frozen.json (pre-tournament on/after 23 Jun 2027)
python -m soccer_women.model.grade          # frozen picks vs results -> womens_wc_2027_accuracy.json
ODDS_API_KEY=... python -m soccer_women.data.fetch_odds   # optional, by hand
```

`.github/workflows/womens-wc-daily.yml` runs daily at 11:00 UTC (after the
soccer job). It does the full run only when the results feed changed, the
pre-tournament snapshot is due, or it is run by hand. The grid and goal fit
are run by hand.

Site: the "Women's World Cup" tab on `/vegas/soccer`, and
`/vegas/soccer/womens` with the forecast, an Elo-over-time chart (since 2018
or since 2022), frozen picks (a "post-draw"
snapshot from 15 Dec 2026, then "pre-tournament") and accuracy, graded from
24 June 2027.

## Data

- `data/raw/results.csv`, `shootouts.csv`: martj42 (public domain), pulled
  15 Dec 2026, last match 5 Dec 2026.
- `data/manual_results.csv`: matches upstream is missing, each with a source.
  Today: the four 2026 CONCACAF W Championship knockout games. Its earlier
  games (27 Nov onward) are still missing.
- `data/aliases.json`: variant names -> martj42 names, plus ISO-3 codes.
- `clean.py`: issue #3 fixes (idempotent; most are already fixed upstream),
  drops Island Games / Inter Games / CONIFA, infers confederations.
  Great Britain is its own team. No forfeits found yet (`FORFEITS` list).
- `model/k_tiers.py`: every tournament string -> K tier. Unknown strings
  raise, and a test checks the committed data.

## Elo (`model/elo.py`, `WomenEloConfig`)

| Setting | Value | How chosen |
|---|---|---|
| Start | 1971, all 1500 | grid (1971 beat 1991 and 2006) |
| Home advantage | +120 | grid (60/80/100/120; 100 within 0.001) |
| K | WC 60, Olympics 60, continental finals 50, Finalissima 40, WC/Olympic qualifying 40, continental qualifying + Nations Leagues 30, invitationals 20, regional 20, friendlies 15 | friendlies by grid (5/10/15) |
| Margin of victory | ln(GD+1)/ln 2 x 2.2/(0.001 x winner edge + 2.2), no cap | grid (cap 4/6/none; 6 within 0.001) |
| Debutants | confederation median, K x 1.5 for 15 matches | fixed |
| Inactivity regression | 0 | grid (10% and 20% per idle year both hurt) |
| Shootouts | draw | fixed |

Several winners sit on the edge of the grid (H 120, friendly K 15), but the
margins are about 0.001 log loss, which is noise.

## Goal model (`model/goals.py`)

log lambda = a + b x Elo diff / 100, fitted on 2011-2023 major finals:
a = 0.229, b = 0.215, base 1.26 goals per team in an even match, Dixon-Coles
rho = 0.13. Predicted draw rate 15.8% vs 17.0% observed in that sample:
slightly too few draws. Scores include extra time.

## Backtest (`reports/backtest_women.md`)

44 major-finals events 2007-2026 (1,052 matches), ratings frozen the day
before each event, goal model refitted on earlier finals only.

| | log loss | RPS |
|---|---|---|
| Women's Elo (frozen) | 0.823 | 0.169 |
| FIFA-formula replica | 0.838 | 0.170 |
| Naive | 1.099 | 0.252 |

World Cups only: 0.861 vs 0.899. Passes the acceptance bar against the FIFA
baseline. The FIFA baseline is a replica of FIFA's formula run on the same
data (no goal table, no top-10 friendly bump), because historical official
ranking snapshots aren't in the repo.

## 2027 tournament files (`tournament/`)

- `fixtures-2027.json`: 8 groups, 48 matches, 3 play-off slots.
  Match numbers 1-16 are from Bleacher Report. 17-48 are inferred.
  Group A's matchday 2 and 3 venues follow Olympics.com and The World Cup
  Guide over Sports Illustrated. Check both against FIFA's schedule PDF.
  Venues don't change the forecast: only Brazil gets home advantage.
- `bracket-2027.json`: matches 49-64 by FIFA number.
- `reference-2027.json`: FIFA ranking (7 Dec 2026) and market snapshots
  (ESPN post-draw, Kalshi), display only.

## Open items

- Bookmaker baseline for 2019 / 2023 (needs historical women's odds).
- Tournament-level backtest (log loss of P(champion), P(semi-final)).
- Squad-quality features (EA FC covers too few women's national teams).
- TW chose (15 Dec 2026) to keep the women's pages in this repo rather than
  World_Cup_Tickets.
- Fair-play tiebreaker isn't modelled (lots instead).

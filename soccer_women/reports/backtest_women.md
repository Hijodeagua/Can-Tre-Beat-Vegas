# Women's Elo backtest

44 major-finals events, 1052 matches, 2007-04-09 to 2026-08-16. Frozen = ratings frozen the day before each event opens; live = ratings update during the event. W/D/L from the Poisson + Dixon-Coles goal model refitted on earlier finals only.

## Chosen config

```json
{
  "home_advantage": 120.0,
  "friendly_k": 15.0,
  "mov_cap": null,
  "start_date": "1971-01-01",
  "inactivity_regress": 0.0
}
```

## Pooled results

| Model | log loss | Brier | RPS | ECE |
|---|---|---|---|---|
| Women's Elo, frozen | 0.8228 | 0.4672 | 0.1691 | 0.0431 |
| Women's Elo, live | 0.7998 | 0.4559 | 0.1637 | 0.0407 |
| FIFA-formula replica, frozen | 0.8381 | 0.4698 | 0.1697 | 0.0445 |
| Naive 1/3 each | 1.0986 | 0.6667 | 0.2518 | 0.0000 |

**Acceptance (beats FIFA replica on pooled frozen log loss): PASS** (0.8228 vs 0.8381).

Bookmaker comparison for the 2019 and 2023 World Cups is not run: no historical women's odds are in this repo yet (see SPEC.md, open items).

## By event (frozen log loss)

| Event | n | Women's Elo | FIFA replica | Naive |
|---|---|---|---|---|
| OFC Championship 2007 | 6 | 0.588 | 0.687 | 1.099 |
| FIFA World Cup 2007 | 32 | 0.771 | 0.825 | 1.099 |
| AFC Asian Cup 2008 | 16 | 0.551 | 0.516 | 1.099 |
| Olympic Games 2008 | 26 | 0.683 | 0.722 | 1.099 |
| African Championship 2008 | 16 | 1.236 | 1.156 | 1.099 |
| UEFA Euro 2009 | 25 | 0.785 | 0.784 | 1.099 |
| AFC Asian Cup 2010 | 16 | 0.664 | 0.733 | 1.099 |
| OFC Championship 2010 | 16 | 0.710 | 0.702 | 1.099 |
| CONCACAF Gold Cup 2010 | 16 | 0.557 | 0.694 | 1.099 |
| African Championship 2010 | 16 | 0.566 | 0.692 | 1.099 |
| Copa América 2010 | 26 | 0.784 | 0.703 | 1.099 |
| FIFA World Cup 2011 | 32 | 0.971 | 1.023 | 1.099 |
| Olympic Games 2012 | 26 | 1.077 | 0.999 | 1.099 |
| African Championship 2012 | 16 | 0.764 | 0.768 | 1.099 |
| UEFA Euro 2013 | 25 | 1.201 | 1.242 | 1.099 |
| AFC Asian Cup 2014 | 17 | 0.542 | 0.581 | 1.099 |
| African Championship 2014 | 16 | 0.800 | 0.784 | 1.099 |
| CONCACAF Championship 2014 | 16 | 0.422 | 0.437 | 1.099 |
| OFC Championship 2014 | 6 | 0.406 | 0.513 | 1.099 |
| FIFA World Cup 2015 | 52 | 0.859 | 0.892 | 1.099 |
| Olympic Games 2016 | 26 | 1.147 | 1.244 | 1.099 |
| Africa Cup of Nations 2016 | 16 | 0.737 | 0.683 | 1.099 |
| UEFA Euro 2017 | 31 | 1.186 | 1.227 | 1.099 |
| Copa América 2018 | 26 | 0.619 | 0.621 | 1.099 |
| AFC Asian Cup 2018 | 17 | 0.901 | 0.908 | 1.099 |
| CONCACAF Championship 2018 | 16 | 0.617 | 0.586 | 1.099 |
| Africa Cup of Nations 2018 | 16 | 1.278 | 1.244 | 1.099 |
| OFC Nations Cup 2018 | 16 | 0.682 | 0.677 | 1.099 |
| FIFA World Cup 2019 | 52 | 0.659 | 0.656 | 1.099 |
| Olympic Games 2021 | 26 | 1.211 | 1.349 | 1.099 |
| AFC Asian Cup 2022 | 25 | 0.624 | 0.654 | 1.099 |
| Africa Cup of Nations 2022 | 28 | 0.978 | 0.940 | 1.099 |
| CONCACAF Championship 2022 | 16 | 0.511 | 0.550 | 1.099 |
| UEFA Euro 2022 | 31 | 0.634 | 0.630 | 1.099 |
| Copa América 2022 | 25 | 0.314 | 0.361 | 1.099 |
| OFC Nations Cup 2022 | 17 | 1.094 | 1.001 | 1.099 |
| FIFA World Cup 2023 | 64 | 1.016 | 1.078 | 1.099 |
| Olympic Games 2024 | 26 | 0.724 | 0.721 | 1.099 |
| UEFA Euro 2025 | 31 | 0.752 | 0.746 | 1.099 |
| OFC Nations Cup 2025 | 18 | 1.117 | 1.033 | 1.099 |
| Africa Cup of Nations 2025 | 26 | 0.924 | 0.933 | 1.099 |
| Copa América 2025 | 25 | 0.816 | 0.805 | 1.099 |
| AFC Asian Cup 2026 | 27 | 0.385 | 0.421 | 1.099 |
| Africa Cup of Nations 2026 | 34 | 1.110 | 1.097 | 1.099 |

World Cups only (2007-2023, n=232): Elo 0.8610 | 0.4823 | 0.1697 | 0.0730 vs FIFA replica 0.8991 | 0.4961 | 0.1754 | 0.0847 (log loss | Brier | RPS | ECE).

## Calibration

![calibration](calibration_women.png)

## Grid search (top 15 of 324 by frozen log loss)

| home_advantage | friendly_k | mov_cap | start_date | inactivity_regress | frozen_log_loss | frozen_rps | live_log_loss |
|---|---|---|---|---|---|---|---|
| 120.0 | 15.0 | none | 1971-01-01 | 0.0 | 0.8228 | 0.1691 | 0.7998 |
| 100.0 | 15.0 | none | 1971-01-01 | 0.0 | 0.8234 | 0.1690 | 0.7998 |
| 120.0 | 10.0 | none | 1971-01-01 | 0.0 | 0.8235 | 0.1693 | 0.8003 |
| 120.0 | 15.0 | 6 | 1971-01-01 | 0.0 | 0.8236 | 0.1691 | 0.8007 |
| 100.0 | 10.0 | none | 1971-01-01 | 0.0 | 0.8242 | 0.1692 | 0.8004 |
| 120.0 | 10.0 | 6 | 1971-01-01 | 0.0 | 0.8242 | 0.1693 | 0.8012 |
| 100.0 | 15.0 | 6 | 1971-01-01 | 0.0 | 0.8243 | 0.1690 | 0.8009 |
| 80.0 | 15.0 | none | 1971-01-01 | 0.0 | 0.8247 | 0.1690 | 0.8004 |
| 120.0 | 5.0 | none | 1971-01-01 | 0.0 | 0.8248 | 0.1696 | 0.8013 |
| 100.0 | 10.0 | 6 | 1971-01-01 | 0.0 | 0.8250 | 0.1692 | 0.8013 |
| 120.0 | 15.0 | 4 | 1971-01-01 | 0.0 | 0.8251 | 0.1693 | 0.8026 |
| 120.0 | 5.0 | 6 | 1971-01-01 | 0.0 | 0.8255 | 0.1696 | 0.8021 |
| 80.0 | 10.0 | none | 1971-01-01 | 0.0 | 0.8255 | 0.1692 | 0.8009 |
| 100.0 | 5.0 | none | 1971-01-01 | 0.0 | 0.8256 | 0.1695 | 0.8014 |
| 80.0 | 15.0 | 6 | 1971-01-01 | 0.0 | 0.8257 | 0.1690 | 0.8015 |

Full grid: `backtest_grid.csv`.
- best log loss by `home_advantage`: 100.0: 0.8234, 120.0: 0.8228, 60.0: 0.8268, 80.0: 0.8247
- best log loss by `friendly_k`: 10.0: 0.8235, 15.0: 0.8228, 5.0: 0.8248
- best log loss by `mov_cap`: 4.0: 0.8251, 6.0: 0.8236, none: 0.8228
- best log loss by `start_date`: 1971-01-01: 0.8228, 1991-01-01: 0.8271, 2006-01-01: 0.8283
- best log loss by `inactivity_regress`: 0.0: 0.8228, 0.1: 0.8371, 0.2: 0.85

Tournament-level scoring (log loss of P(champion), P(semi-final) from per-event Monte Carlo) is not in this version.

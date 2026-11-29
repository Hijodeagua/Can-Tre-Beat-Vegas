"""
Champions League forecast: where the league phase ends up and how far
each club goes in the knockout bracket, from a Monte Carlo over the
fixtures still to play.

Same engine as the league and MLS forecasts — every simulated season
carries its own ratings and updates them as sampled results come in, and
scorelines come from the same Poisson grid driven by the Elo home
expectancy. Three things are particular to this competition.

**Fifteen of the 36 clubs have no league rating.** Clubs from the five
tracked leagues bring their glued league Elo with them. The rest (Porto,
Galatasaray, Club Brugge, ...) play in leagues this repo does not
follow, so their ratings are built from the only matches that say
anything about them on this scale: their UEFA results since 2014-15
(`uefa_results.csv`), replayed in date order against the tracked clubs'
ratings as they stood on each matchday. The two knobs of that replay —
the rating a club starts on and how fast it moves — are picked by how
well they predicted those same matches, not by hand, and are reported in
the payload. A club with no UEFA history at all starts on the fitted
prior, which is an honest "we know nothing" and should be read as one.

**This season's matches are not in the league ratings yet.** The UEFA
results log that glues the league pools stops at last season's final, so
before anything is simulated the league-phase matches already played are
applied to a private copy of the ratings, with the same cross-league
update the glue uses.

**The bracket is decided by position, in pairs.** Positions 1-8 skip a
round; 9-24 play off; and the route from there is fixed by where a club
finished (`data/ucl.py`), with the draw only choosing between the two
positions of a pair. Each simulation makes that draw at random. Every
tie is two legs on aggregate and the final is one neutral match; a tie
or final still level goes to extra time and penalties, which the sim
treats as a coin flip for the same reason the MLS one does — the
stronger side's edge is already in the 180 minutes.

Deliberately absent: results of knockout ties once they have been
played. The fixture source carries the league phase only, so from the
play-off round on this forecast would re-simulate ties that have
happened. It is a league-phase forecast until that source is extended.

    python -m soccer.clubs.model.ucl_forecast [--sims N]
"""

from __future__ import annotations

import argparse
import bisect
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from soccer.clubs.daily import scoring
from soccer.clubs.daily.config import MAX_GOALS
from soccer.clubs.data import ucl
from soccer.clubs.model.elo import expected_score, mov_multiplier
from soccer.clubs.model.europe import UEFA_WEIGHT
from soccer.clubs.model.mls_forecast import EXP_BINS, _score_table

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FIXTURES_CSV = DATA_DIR / "ucl_league_phase.csv"
UEFA_CSV = DATA_DIR / "uefa_results.csv"

DEFAULT_SIMS = 10000
LEAGUE_KEY = "ucl"
# Candidate (starting rating, K) pairs for clubs outside the tracked
# leagues, scored on their own UEFA matches. Wide on purpose: the right
# prior is an empirical question about how strong the average Porto or
# Slovan is on this scale, and the grid should not answer it in advance.
PRIOR_GRID = (1350.0, 1400.0, 1450.0, 1500.0, 1550.0, 1600.0)
K_GRID = (10.0, 20.0, 30.0, 40.0)
# Each new season pulls an outside club this far back toward the prior,
# as the league engines do for their own clubs.
OUTSIDER_REGRESSION = 0.2
# Matches before this season only warm the ratings up; the fit is scored
# on the ones from here on.
FIT_FROM_SEASON = "2020-21"
# Seasons of Champions League matches the goals-per-match rate is read from.
GOAL_RATE_SEASONS = 3
# A tie or final still level after two legs / 90 minutes: P(the side
# listed first goes through).
LEVEL_TIE_EDGE = 0.5
# How many clubs to name per league position in the bracket block.
SLOT_CANDIDATES = 3


# --------------------------------------------------------------------------
# Ratings
# --------------------------------------------------------------------------

class _TrackedHistory:
    """A tracked club's rating as of any date, read off the league replay.

    The history frame holds each club's rating going into every league
    match it has played; the rating "as of" a date is the one it carried
    into its last league match on or before it.
    """

    def __init__(self, history: pd.DataFrame):
        league = history[~history["league"].astype(str).str.startswith("uefa:")]
        self._dates: dict[str, list[str]] = {}
        self._elos: dict[str, list[float]] = {}
        stacked = pd.concat([
            league[["date", "home_team", "elo_home_pre"]].set_axis(
                ["date", "team", "elo"], axis=1),
            league[["date", "away_team", "elo_away_pre"]].set_axis(
                ["date", "team", "elo"], axis=1),
        ]).sort_values("date", kind="stable")
        for team, sub in stacked.groupby("team", sort=False):
            self._dates[team] = [str(d) for d in sub["date"]]
            self._elos[team] = [float(e) for e in sub["elo"]]

    def at(self, team: str, date: str) -> float | None:
        dates = self._dates.get(team)
        if not dates:
            return None
        i = bisect.bisect_right(dates, date) - 1
        return self._elos[team][max(i, 0)]


def _replay_outsiders(rows: list[tuple], tracked: _TrackedHistory,
                      home_adv: float, prior: float, k: float) -> tuple[dict, float, int]:
    """Replay UEFA matches for the clubs outside the tracked leagues.

    Returns (ratings, summed squared error, matches scored). Only outside
    clubs move: a tracked club's rating is whatever the league replay
    says it was that day.
    """
    ratings: dict[str, float] = {}
    season = None
    sq_err, scored = 0.0, 0
    for date, row_season, home, home_lg, away, away_lg, hs, as_, neutral in rows:
        if row_season != season:
            season = row_season
            for t in ratings:
                ratings[t] += OUTSIDER_REGRESSION * (prior - ratings[t])
        r_home = tracked.at(home, date) if home_lg else ratings.get(home, prior)
        r_away = tracked.at(away, date) if away_lg else ratings.get(away, prior)
        if r_home is None or r_away is None:
            continue
        exp = expected_score(r_home + (0.0 if neutral else home_adv), r_away)
        actual = 1.0 if hs > as_ else (0.0 if hs < as_ else 0.5)
        if row_season >= FIT_FROM_SEASON:
            sq_err += (actual - exp) ** 2
            scored += 1
        delta = k * mov_multiplier(hs - as_) * (actual - exp)
        if not home_lg:
            ratings[home] = r_home + delta
        if not away_lg:
            ratings[away] = r_away - delta
    return ratings, sq_err, scored


def outsider_ratings(uefa: pd.DataFrame, history: pd.DataFrame,
                     home_adv: float) -> tuple[dict[str, float], dict]:
    """Ratings for clubs outside the tracked leagues, plus how they were
    fitted: the prior and K that best predicted those clubs' own matches.
    """
    tracked = _TrackedHistory(history)
    played = uefa.dropna(subset=["home_score", "away_score"])
    involved = played[played["home_league"].isna() | played["away_league"].isna()
                      | (played["home_league"] == "") | (played["away_league"] == "")]
    rows = []
    for r in involved.sort_values("date", kind="stable").itertuples(index=False):
        home_lg = r.home_league if isinstance(r.home_league, str) and r.home_league else None
        away_lg = r.away_league if isinstance(r.away_league, str) and r.away_league else None
        rows.append((
            str(r.date), str(r.season),
            r.home_team if home_lg else ucl.outsider_name(r.home_team), home_lg,
            r.away_team if away_lg else ucl.outsider_name(r.away_team), away_lg,
            int(r.home_score), int(r.away_score),
            str(r.neutral).lower() == "true",
        ))
    best = None
    for prior in PRIOR_GRID:
        for k in K_GRID:
            ratings, sq_err, scored = _replay_outsiders(rows, tracked, home_adv, prior, k)
            if scored and (best is None or sq_err / scored < best[0]):
                best = (sq_err / scored, prior, k, ratings, scored)
    if best is None:
        return {}, {"prior": PRIOR_GRID[len(PRIOR_GRID) // 2], "k": K_GRID[1],
                    "matches": 0, "brier": None}
    mse, prior, k, ratings, scored = best
    return ratings, {"prior": prior, "k": k, "matches": scored,
                     "brier": round(mse, 4)}


# --------------------------------------------------------------------------
# The forecast
# --------------------------------------------------------------------------

def load_fixtures(path: Path = FIXTURES_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"season": str})
    for col in ("home_score", "away_score"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def forecast(fixtures: pd.DataFrame, engines: dict, history: pd.DataFrame,
             score_params: scoring.ScoreParams, uefa: pd.DataFrame | None = None,
             *, n_sims: int = DEFAULT_SIMS, seed: int | None = 0) -> dict:
    """League-phase + knockout Monte Carlo for one Champions League season.

    `engines`, `history` and `score_params` are the daily pipeline's own
    (`DailyState`), so a tracked club is the same club with the same
    rating here as on its league page.
    """
    if uefa is None:
        uefa = pd.read_csv(UEFA_CSV)
    season = str(fixtures["season"].iloc[0])

    # Who is in it, under which name, and with what league.
    names = pd.concat([
        fixtures[["home_team", "home_country"]].set_axis(["team", "country"], axis=1),
        fixtures[["away_team", "away_country"]].set_axis(["team", "country"], axis=1),
    ]).drop_duplicates("team")
    clubs = sorted(names["team"])
    country = dict(zip(names["team"], names["country"]))
    league_of, model_name, problems = {}, {}, []
    for c in clubs:
        league_of[c], model_name[c], problem = ucl.resolve(c, country[c])
        if problem:
            problems.append(problem)
        elif league_of[c] and model_name[c] not in engines[league_of[c]].ratings:
            problems.append(f"{c}: {model_name[c]} has no rating in the "
                            f"{league_of[c]} pool")
    if len(clubs) != ucl.CLUBS:
        problems.append(f"{len(clubs)} clubs in the fixture list, expected {ucl.CLUBS}")
    if problems:
        return {"season": season, "status": "unresolved_clubs", "problems": problems}

    n = len(clubs)
    index = {c: i for i, c in enumerate(clubs)}
    tracked_leagues = sorted(set(ucl.TRACKED_COUNTRIES.values()))
    mean_adv = float(np.mean([engines[lg].home_advantage for lg in tracked_leagues]))
    mean_k = float(np.mean([engines[lg].k for lg in tracked_leagues]))
    outside, fit = outsider_ratings(uefa, history, mean_adv)

    start = np.empty(n, dtype=np.float64)
    home_adv = np.empty(n, dtype=np.float64)
    k_club = np.empty(n, dtype=np.float64)
    known = np.ones(n, dtype=bool)
    for c, i in index.items():
        lg = league_of[c]
        if lg:
            start[i] = engines[lg].rating_for(model_name[c], lg)
            home_adv[i] = engines[lg].home_advantage
            k_club[i] = UEFA_WEIGHT * (engines[lg].k + mean_k) / 2.0
        else:
            known[i] = model_name[c] in outside
            start[i] = outside.get(model_name[c], fit["prior"])
            home_adv[i] = mean_adv
            k_club[i] = fit["k"]

    # The matches already played: into the table, and into the ratings
    # (the league replay behind `engines` has never seen them).
    pts0 = np.zeros(n, dtype=np.int32)
    wins0 = np.zeros(n, dtype=np.int32)
    gf0 = np.zeros(n, dtype=np.int32)
    ga0 = np.zeros(n, dtype=np.int32)
    played0 = np.zeros(n, dtype=np.int32)
    done = fixtures.dropna(subset=["home_score", "away_score"]).sort_values(
        ["date", "matchday"], kind="stable")
    for r in done.itertuples(index=False):
        h, a = index[r.home_team], index[r.away_team]
        hs, as_ = int(r.home_score), int(r.away_score)
        exp = expected_score(start[h] + home_adv[h], start[a])
        actual = 1.0 if hs > as_ else (0.0 if hs < as_ else 0.5)
        swing = mov_multiplier(hs - as_) * (actual - exp)
        start[h] += k_club[h] * swing
        start[a] -= k_club[a] * swing
        played0[[h, a]] += 1
        gf0[h] += hs; ga0[h] += as_; gf0[a] += as_; ga0[a] += hs
        if hs > as_:
            pts0[h] += ucl.WIN_POINTS; wins0[h] += 1
        elif hs < as_:
            pts0[a] += ucl.WIN_POINTS; wins0[a] += 1
        else:
            pts0[h] += ucl.DRAW_POINTS; pts0[a] += ucl.DRAW_POINTS

    todo = fixtures[fixtures["home_score"].isna()].sort_values(
        ["matchday", "date"], kind="stable")
    remaining = [(index[r.home_team], index[r.away_team])
                 for r in todo.itertuples(index=False)]

    # Goals per match from recent Champions League seasons; the margin
    # model is the leagues' own, since it is a function of the Elo
    # expectancy rather than of the competition.
    cl = uefa[(uefa["competition"] == "ucl")].dropna(subset=["home_score", "away_score"])
    recent = sorted(cl["season"].astype(str).unique())[-GOAL_RATE_SEASONS:]
    cl = cl[cl["season"].astype(str).isin(recent)]
    total_goals = (float((cl["home_score"].astype(float) + cl["away_score"].astype(float)).mean())
                   if len(cl) else float(np.mean(list(score_params.league_total.values()))))
    params = replace(score_params, league_total={LEAGUE_KEY: total_goals})
    cum = _score_table(params, league=LEAGUE_KEY)
    width = MAX_GOALS + 1

    rng = np.random.default_rng(seed)

    def play(h: int, a: int, ratings, neutral: bool = False) -> tuple[int, int]:
        """One match: a sampled scoreline, with both ratings updated."""
        exp = expected_score(ratings[h] + (0.0 if neutral else home_adv[h]), ratings[a])
        b = min(int(exp * EXP_BINS), EXP_BINS - 1)
        hs, as_ = divmod(int(np.searchsorted(cum[b], rng.random())), width)
        actual = 1.0 if hs > as_ else (0.0 if hs < as_ else 0.5)
        swing = mov_multiplier(hs - as_) * (actual - exp)
        ratings[h] += k_club[h] * swing
        ratings[a] -= k_club[a] * swing
        return hs, as_

    def tie(first: int, second: int, ratings) -> int:
        """Two legs on aggregate; `second` hosts the return leg."""
        g1, g2 = play(first, second, ratings)
        h2, a2 = play(second, first, ratings)
        agg_first, agg_second = g1 + a2, g2 + h2
        if agg_first != agg_second:
            return first if agg_first > agg_second else second
        return first if rng.random() < LEVEL_TIE_EDGE else second

    counters = {name: np.zeros(n, dtype=np.int64)
                for name in ("top8", "playoff", "r16", "qf", "sf", "final", "title")}
    pos_hist = np.zeros((n, n), dtype=np.int64)
    pts_sum = np.zeros(n, dtype=np.float64)
    pos_sum = np.zeros(n, dtype=np.float64)
    finals: dict[tuple[str, str], int] = {}

    for _ in range(n_sims):
        ratings = start.copy()
        pts, wins, gf, ga = pts0.copy(), wins0.copy(), gf0.copy(), ga0.copy()
        for h, a in remaining:
            hs, as_ = play(h, a, ratings)
            gf[h] += hs; ga[h] += as_; gf[a] += as_; ga[a] += hs
            if hs > as_:
                pts[h] += ucl.WIN_POINTS; wins[h] += 1
            elif hs < as_:
                pts[a] += ucl.WIN_POINTS; wins[a] += 1
            else:
                pts[h] += ucl.DRAW_POINTS; pts[a] += ucl.DRAW_POINTS

        # Points, goal difference, goals scored, wins — UEFA's first
        # tiebreakers that this model carries (away goals and away wins
        # come next and are not tracked); a club still level is separated
        # at random rather than by a pretend rule.
        jitter = rng.random(n)
        order = sorted(range(n), key=lambda i: (-pts[i], -(gf[i] - ga[i]), -gf[i],
                                                 -wins[i], jitter[i]))
        pts_sum += pts
        for pos, c in enumerate(order):
            pos_hist[c, pos] += 1
            pos_sum[c] += pos + 1
        for c in order[:ucl.DIRECT_SPOTS]:
            counters["top8"][c] += 1
            counters["r16"][c] += 1
        for c in order[ucl.DIRECT_SPOTS:ucl.PLAYOFF_SPOTS]:
            counters["playoff"][c] += 1

        # Knockout. Each path supplies one round-of-16 tie to each half
        # of the bracket; the coin decides which of a pair goes where.
        rank = {c: p for p, c in enumerate(order)}
        halves: tuple[list[int], list[int]] = ([], [])
        for top, seeded, unseeded in ucl.PATHS:
            pairs = []
            for group in (top, seeded, unseeded):
                x, y = order[group[0] - 1], order[group[1] - 1]
                pairs.append((x, y) if rng.random() < 0.5 else (y, x))
            for side in (0, 1):
                # The seeded club hosts the play-off return leg, and the
                # top-8 club the round-of-16 one.
                survivor = tie(pairs[2][side], pairs[1][side], ratings)
                counters["r16"][survivor] += 1
                winner = tie(survivor, pairs[0][side], ratings)
                counters["qf"][winner] += 1
                halves[side].append(winner)
        finalists = []
        for side in (0, 1):
            semis = []
            for a, b in ((halves[side][0], halves[side][1]),
                         (halves[side][2], halves[side][3])):
                # From the quarterfinal on, the better league finish
                # hosts the return leg.
                lo, hi = sorted((a, b), key=lambda c: -rank[c])
                w = tie(lo, hi, ratings)
                counters["sf"][w] += 1
                semis.append(w)
            lo, hi = sorted(semis, key=lambda c: -rank[c])
            f = tie(lo, hi, ratings)
            counters["final"][f] += 1
            finalists.append(f)
        a, b = finalists
        hs, as_ = play(a, b, ratings, neutral=True)
        champion = (a if hs > as_ else b if hs < as_
                    else a if rng.random() < LEVEL_TIE_EDGE else b)
        counters["title"][champion] += 1
        pair = tuple(sorted((clubs[a], clubs[b])))
        finals[pair] = finals.get(pair, 0) + 1

    now_order = sorted(range(n), key=lambda i: (-pts0[i], -(gf0[i] - ga0[i]),
                                                 -gf0[i], -wins0[i], clubs[i]))
    now_pos = {c: p + 1 for p, c in enumerate(now_order)}
    share = lambda name, i: round(float(counters[name][i]) / n_sims, 4)
    rows = []
    for c, i in index.items():
        rows.append({
            "team": c,
            "country": country[c],
            # The tracked league this club's rating comes from; None for
            # a club rated off its UEFA results alone.
            "league": league_of[c],
            # False for a club with no UEFA history: it sits on the prior.
            "rated": bool(known[i]),
            "elo": round(float(start[i]), 1),
            "position": now_pos[i],
            "played": int(played0[i]),
            "points": int(pts0[i]),
            "wins": int(wins0[i]),
            "goal_diff": int(gf0[i] - ga0[i]),
            "goals_for": int(gf0[i]),
            "remaining": ucl.MATCHES_PER_CLUB - int(played0[i]),
            "exp_points": round(float(pts_sum[i]) / n_sims, 1),
            "exp_position": round(float(pos_sum[i]) / n_sims, 2),
            "p_top8": share("top8", i),
            "p_playoff": share("playoff", i),
            "p_eliminated": round(1.0 - share("top8", i) - share("playoff", i), 4),
            "p_r16": share("r16", i),
            "p_qf": share("qf", i),
            "p_sf": share("sf", i),
            "p_final": share("final", i),
            "p_title": share("title", i),
        })
    rows.sort(key=lambda r: (-r["p_title"], r["exp_position"]))

    slots = []
    for pos in range(ucl.PLAYOFF_SPOTS):
        ranked = sorted(((float(pos_hist[index[c], pos]) / n_sims, c) for c in clubs),
                        reverse=True)[:SLOT_CANDIDATES]
        slots.append({"position": pos + 1,
                      "candidates": [{"team": c, "p": round(p, 4)}
                                     for p, c in ranked if p > 0]})
    top_finals = sorted(finals.items(), key=lambda kv: -kv[1])[:5]
    played_dates = done["date"].astype(str)
    return {
        "season": season,
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sims": n_sims,
        "matches_played": int(len(done)),
        "remaining_matches": len(remaining),
        "matchdays_played": int(done["matchday"].max()) if len(done) else 0,
        "results_through": played_dates.max() if len(done) else None,
        "source": "Wikipedia league-phase article (fixtures and results)",
        "ratings": {
            "tracked": "glued league Elo, plus this season's league-phase matches",
            "outsiders": "Elo from UEFA results since 2014-15",
            "outsider_prior": fit["prior"],
            "outsider_k": fit["k"],
            "outsider_fit_matches": fit["matches"],
            "outsider_fit_brier": fit["brier"],
            "unrated": sorted(c for c, i in index.items() if not known[i]),
        },
        "format": {
            "direct_spots": ucl.DIRECT_SPOTS,
            "playoff_spots": ucl.PLAYOFF_SPOTS - ucl.DIRECT_SPOTS,
            "ties": "two legs on aggregate, no away-goals rule",
            "final": "single match, neutral ground",
            "goals_per_match": round(total_goals, 2),
        },
        "bracket": {
            # Bracket order: the first two paths' winners meet in one
            # quarterfinal pairing, the last two in the other. Positions
            # are 1-based league finishes; the draw splits each pair
            # across the two halves.
            "paths": [{"top": list(top), "seeded": list(seeded),
                       "unseeded": list(unseeded)}
                      for top, seeded, unseeded in ucl.PATHS],
            "slots": slots,
            "finals": [{"teams": list(pair), "p": round(count / n_sims, 4)}
                       for pair, count in top_finals],
        },
        "clubs": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sims", type=int, default=DEFAULT_SIMS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="-", help="write the payload here; '-' to skip")
    args = ap.parse_args()

    from soccer.clubs.daily.state import build_state
    state = build_state()
    out = forecast(load_fixtures(), state.engines, state.history,
                   state.score_params, n_sims=args.sims, seed=args.seed)
    if out.get("status"):
        print(f"No forecast: {out['status']}")
        for p in out["problems"]:
            print(f"  - {p}")
        return
    r = out["ratings"]
    print(f"Champions League {out['season']}: {out['matches_played']} played, "
          f"{out['remaining_matches']} left, {out['sims']} sims")
    print(f"outsiders: prior {r['outsider_prior']:.0f}, K {r['outsider_k']:.0f}, "
          f"Brier {r['outsider_fit_brier']} on {r['outsider_fit_matches']} matches; "
          f"unrated: {', '.join(r['unrated']) or 'none'}\n")
    hdr = (f"{'club':22s} {'elo':>5s} {'pos':>3s} {'pts':>3s} {'xPts':>5s} "
           f"{'Top8':>6s} {'R16':>6s} {'QF':>6s} {'SF':>6s} {'Final':>6s} {'Title':>6s}")
    print(hdr)
    print("-" * len(hdr))
    for c in out["clubs"]:
        print(f"{c['team']:22s} {c['elo']:5.0f} {c['position']:3d} {c['points']:3d} "
              f"{c['exp_points']:5.1f} {c['p_top8']:6.1%} {c['p_r16']:6.1%} "
              f"{c['p_qf']:6.1%} {c['p_sf']:6.1%} {c['p_final']:6.1%} {c['p_title']:6.1%}")
    if args.out != "-":
        Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n",
                                  encoding="utf-8")
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

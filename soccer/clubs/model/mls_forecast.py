"""
MLS rest-of-season forecast: Supporters' Shield, conference seeding, and
the MLS Cup Playoffs bracket, from a Monte Carlo over the remaining
schedule.

Same engine as every other league's rest-of-season sim
(`soccer/clubs/daily/simulate.py`): each simulated season carries its own
copy of the MLS Elo pool's ratings and updates them live with the pool's
tuned K and margin-of-victory rules as sampled results come in, so a club
that starts hot in a sim keeps mattering in that sim. Scorelines come from
the same independent-Poisson grid parameterized by the live Elo home
expectancy, so home advantage enters the forecast exactly the way it
enters the ratings — one rating per club plus the pool's tuned
`home_advantage` on whichever side is at home.

Three things MLS needs that the European sim does not:

**The schedule has to be reconstructed.** MLS's upstream is a log of
played matches with no fixture list, so `data/mls.py` rebuilds what is
left of the regular season from the format: intra-conference fixtures
exactly, cross-conference ones as per-club home/away quotas. Those ~25
cross-conference opponents are genuinely unknown, so each simulation
draws its own valid pairing of them (`_sample_inter`) rather than every
simulation running the same invented schedule — the uncertainty lands in
the spread of the odds, where it belongs.

**Standings are not just points.** MLS separates equal-points clubs by
wins first, then goal difference, then goals for, and seeding decides who
hosts every playoff round — so the sim tracks wins and goals per club and
orders with `Standing.sort_key`, with a random jitter only for clubs that
tie on all four.

**The playoffs are most of the question.** Winning the Shield and winning
MLS Cup are close to unrelated: the Shield is 34 matches, the Cup is at
most six, and the format hands the top seed a best-of-3 against a Wild
Card survivor rather than a bye. The bracket is simulated match by match
with the same Elo and scoreline model — a drawn playoff match goes to a
shootout, which the sim treats as a coin flip (`SHOOTOUT_HOME_EDGE`),
because that is what the evidence supports and pretending otherwise
would quietly hand home sides a second edge on top of the one already in
the ratings.

**Once the playoffs start, the bracket is conditioned on what happened.**
When the regular season is complete the seeds are fixed, and every
playoff match already in the results log is read into its place in the
bracket (`mls.playoff_bracket`) instead of being re-simulated: a decided
tie returns its real winner, a best-of-3 in progress resumes from its
real series score, and only the matches still to be played are sampled.
The log does not record shootouts, so a drawn match is resolved by who
played on afterwards and, until that is known, by the same coin flip the
sim uses. The live ratings already include the playoff matches, so
nothing is double-counted. If the logged matches ever fail to fit the
bracket the table implies, the forecast says so in `playoffs.status` and
falls back to simulating the whole bracket rather than guessing.

Deliberately absent: the Elo projection block the European sim exports.
That block plots each club's rating at checkpoint *dates*, and the
reconstructed schedule has no dates — MLS publishes them, the results log
does not carry them, and inventing a fixture calendar to draw a smooth
line through would be presenting a guess as data. Match order within the
run-in barely moves final standings, so the sim shuffles the remaining
fixtures per simulation instead.

    python -m soccer.clubs.model.mls_forecast [--season 2026] [--sims N]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd

from soccer.clubs.daily import scoring
from soccer.clubs.daily.config import MAX_GOALS
from soccer.clubs.data import mls
from soccer.clubs.data.mls import EAST, WEST, Standing
from soccer.clubs.model.elo import expected_score, mov_multiplier, run_pool

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
FORECAST_FILE = ARTIFACTS / "mls_forecast.json"

DEFAULT_SIMS = 20000
# Resolution of the scoreline lookup table: the Elo home expectancy is
# rounded into this many bins over (0, 1) and each bin's full scoreline
# grid is precomputed once. At 500 bins two expectancies that share a bin
# differ by at most 0.002, which moves a goal rate by ~0.005 goals — far
# below the model's own error, and it turns every match draw into one
# uniform and a binary search.
EXP_BINS = 500
# P(the home side wins a drawn playoff match's shootout). Half, on
# purpose: a shootout is close to a coin flip, and the home side's real
# advantage is already priced into the 90 minutes through
# `home_advantage`. Exposed as a constant so it can be revisited if a
# study says otherwise rather than being buried in the loop.
SHOOTOUT_HOME_EDGE = 0.5
# How many random pairings of the remaining cross-conference fixtures to
# try before accepting one that repeats a matchup. Collisions are rare
# (each club has at most 3 slots against 15 candidates), so this almost
# never has to give up; the cap only guarantees the sim terminates.
INTER_DRAW_ATTEMPTS = 50
# Projection checkpoints across the remaining schedule, and how many whole
# simulated seasons to export alongside the median run and the band. Same
# three readings as the European projection (`daily/simulate.py`), for the
# same reason: no mean appears, because a fair game's expected Elo change
# is zero and averaging the sims hands back today's rating for everyone.
PROJECTION_POINTS = 8
# The chart draws three of these at a time and lets the viewer shuffle.
PROJECTION_SAMPLES = 12
# How many candidate clubs to name per bracket seed slot. Three covers the
# realistic occupants of a slot without turning a bracket into a table.
SEED_CANDIDATES = 3
# How many distinct MLS Cup matchups to report.
FINAL_MATCHUPS = 5
# How many clubs to name as possible winners of a tie whose sides are not
# both known yet.
TIE_CANDIDATES = 4
# Clubs the site and the email star wherever they appear. Display only —
# a tracked club is simulated exactly like every other one.
TRACKED_CLUBS = ("Charlotte FC",)
# Index of MLS Cup in the per-tie win tally: East's ties, West's, then it.
CUP_TIE = 2 * mls.TIES_PER_CONFERENCE


# --------------------------------------------------------------------------
# Scoreline sampling
# --------------------------------------------------------------------------

def _score_table(params: scoring.ScoreParams, league: str = mls.LEAGUE_KEY,
                 bins: int = EXP_BINS) -> np.ndarray:
    """(bins, (MAX_GOALS+1)^2) cumulative scoreline distributions, indexed
    by binned Elo home expectancy.

    Each row is `scoring.score_grid` for that bin's expectancy, flattened
    and cumulated, so sampling a scoreline is `searchsorted(row, u)` and
    `divmod(idx, MAX_GOALS + 1)`. Same distribution the daily slate
    publishes from, just precomputed — the truncated grid is renormalized
    rather than clipped, so no probability mass piles up on an 8-goal
    scoreline.
    """
    g = np.arange(MAX_GOALS + 1)
    fact = np.array([factorial(int(k)) for k in g], dtype=float)
    centers = (np.arange(bins) + 0.5) / bins
    rows = np.empty((bins, (MAX_GOALS + 1) ** 2), dtype=np.float64)
    for i, exp_home in enumerate(centers):
        lam_h, lam_a = params.lambdas(league, float(exp_home))
        ph = np.exp(-lam_h) * lam_h ** g / fact
        pa = np.exp(-lam_a) * lam_a ** g / fact
        grid = np.outer(ph, pa)
        rows[i] = np.cumsum((grid / grid.sum()).ravel())
    rows[:, -1] = 1.0
    return rows


# --------------------------------------------------------------------------
# Cross-conference fixture sampling
# --------------------------------------------------------------------------

def _sample_inter(rng: np.random.Generator,
                  rem: mls.RemainingSchedule) -> list[tuple[str, str]]:
    """One valid pairing of the remaining cross-conference fixtures.

    The quotas (how many cross-conference matches each club still has at
    home and away) are known exactly; the opponents are not. This draws a
    random pairing that respects the quotas and, where it can, avoids
    giving a club a rematch it has already played this season or drawing
    the same matchup twice in one season.
    """
    fixtures: list[tuple[str, str]] = []
    for hosts, guests in ((EAST, WEST), (WEST, EAST)):
        home_slots = [t for t in hosts for _ in range(rem.inter_home[t])]
        away_slots = [t for t in guests for _ in range(rem.inter_away[t])]
        if len(home_slots) != len(away_slots):
            raise ValueError(
                "cross-conference quotas do not balance; run "
                "mls.verify_structure before forecasting")
        best = None
        for _ in range(INTER_DRAW_ATTEMPTS):
            order = rng.permutation(len(away_slots))
            pairs = [(h, away_slots[j]) for h, j in zip(home_slots, order)]
            drawn = {frozenset(p) for p in pairs}
            if (len(drawn) == len(pairs)
                    and not (drawn & rem.played_inter)):
                best = pairs
                break
            best = best or pairs
        fixtures.extend(best)
    return fixtures


def _history_by_matches(history: pd.DataFrame, season: str,
                        engine) -> dict[str, list]:
    """Each club's Elo through the season so far, indexed by matches
    played rather than by date.

    Matches played is the right x axis for MLS, and not merely a
    workaround for the missing fixture calendar: clubs sit up to three
    matches apart at any moment, and a date axis hides exactly that — a
    club with games in hand looks level with one that has spent them. It
    is also the only axis the projection can honestly use, since the
    remaining fixtures have no dates (see `_projection_block`).

    Point i is the club's rating going into its (i+1)-th match of the
    season; the series closes on its current live rating at its current
    match count.

    The series runs through the playoffs. A playoff match moves a club's
    rating exactly like a league one, and the closing point is the live
    rating, which already includes them — so stopping the line at the end
    of the regular season would either drop the matches that explain the
    last point or leave it floating off the end of the line. A club's
    series is therefore `played + playoff_played + 1` points long, with
    everything past `mls.MATCHES_PER_CLUB` being playoff matches; the
    payload carries both counts so a reader can tell where one ends.
    """
    sub = history[(history["league"] == mls.LEAGUE_KEY)
                  & (history["season"] == season)].sort_values("date",
                                                               kind="stable")
    ratings: dict[str, list[float]] = {}
    for r in sub.itertuples():
        ratings.setdefault(r.home_team, []).append(float(r.elo_home_pre))
        ratings.setdefault(r.away_team, []).append(float(r.elo_away_pre))
    return {
        team: [[i, round(e, 1)] for i, e in enumerate(pre)]
        + [[len(pre), round(float(engine.rating_for(team, mls.LEAGUE_KEY)), 1)]]
        for team, pre in ratings.items()
    }


def _checkpoint_matches(played: int, remaining: int,
                        n: int = PROJECTION_POINTS) -> list[int]:
    """The match counts a club is projected at: its current total, then
    `n` steps spread evenly over its remaining fixtures, ending on the
    full season.

    Every club ends on MATCHES_PER_CLUB but they start from different
    totals, so each club gets its own x positions. That is the honest
    picture — a club with games in hand really does have further to
    travel — and the chart draws each series on its own points anyway.
    """
    if remaining <= 0:
        return [played]
    steps = min(n, remaining)
    return [played] + [played + round(remaining * (i + 1) / steps)
                       for i in range(steps)]


def _projection_block(snaps: np.ndarray, clubs: list[str], index: dict,
                      checkpoints: dict[str, list[int]],
                      start: np.ndarray) -> dict:
    """The projected-Elo payload: per club, the median simulated season
    with a 10th/90th-percentile band, plus a few whole simulated seasons.

    Three readings of the same simulations, because no one of them tells
    the whole truth:

    - **median** — for each club, the single simulated season whose final
      rating is that club's median. A real season, so it moves the way a
      season moves; chosen per club, so two median lines are not the same
      simulated season.
    - **band** — the 10th and 90th percentile at each checkpoint. By the
      end of a run-in this is wider than the gaps between clubs, which is
      the point.
    - **samples** — the first few sims, whole. Path p of every club comes
      from the same simulated season, so the crossings are a coherent
      league rather than unrelated draws.

    The mean is deliberately absent. An Elo update is K x (actual -
    expected) and the sim draws results at its own expected rate, so
    every club's expected rating change is about zero: averaging 20,000
    seasons returns today's rating for everybody, however far single
    seasons swing. A chart led by that average says the table never
    changes, which is the one thing these odds rule out.

    Each series opens on the club's live rating so the projection joins
    the history line instead of floating beside it.
    """
    if snaps.shape[0] == 0:
        # Regular season complete: every club is on MATCHES_PER_CLUB, so
        # there is no run-in to project and no checkpoint to read a
        # median, band or sample from. The chart keeps its history and
        # simply draws no projection.
        return {}
    n_sims = snaps.shape[1]
    mid = n_sims // 2
    median_sim = np.argsort(snaps[-1], axis=0)[mid]
    lo, hi = np.percentile(snaps, [10, 90], axis=1)
    n_paths = min(PROJECTION_SAMPLES, n_sims)
    r1 = lambda x: round(float(x), 1)

    out = {}
    for club in clubs:
        j = index[club]
        xs = checkpoints[club]
        if len(xs) < 2:
            continue  # nothing left to project for this club
        steps = len(xs) - 1
        out[club] = {
            "points": [[xs[0], r1(start[j]), r1(start[j]), r1(start[j])]] + [
                [xs[s + 1], r1(snaps[s, median_sim[j], j]),
                 r1(lo[s, j]), r1(hi[s, j])]
                for s in range(steps)
            ],
            "samples": [
                [r1(start[j])] + [r1(snaps[s, p, j]) for s in range(steps)]
                for p in range(n_paths)
            ],
        }
    return out


def _bracket_block(seed_hist: np.ndarray, clubs: list[str], index: dict,
                   counters: dict, finals: dict, n_sims: int) -> dict:
    """Who is likely to occupy each playoff seed, and which MLS Cup
    matchups the sim keeps producing.

    A bracket is a picture of one season, but the forecast is 20,000 of
    them, so this reports the *distribution* over each slot rather than
    pretending to know the bracket: for each conference seed 1-9, the
    clubs most likely to hold it and how often. Drawing the modal
    occupant of every slot gives a readable bracket; the probabilities
    beside it are what stop it being read as a prediction.
    """
    conferences = {}
    for conf, members in (("East", EAST), ("West", WEST)):
        slots = []
        for pos in range(mls.PLAYOFF_SPOTS):
            ranked = sorted(
                ((float(seed_hist[index[c], pos]) / n_sims, c) for c in members),
                reverse=True,
            )[:SEED_CANDIDATES]
            slots.append({
                "seed": pos + 1,
                "candidates": [{"team": c, "p": round(p, 4)}
                               for p, c in ranked if p > 0],
            })
        champ = max(members, key=lambda c: counters["conf_title"][index[c]])
        conferences[conf] = {
            "seeds": slots,
            "favorite": champ,
            "p_favorite": round(
                float(counters["conf_title"][index[champ]]) / n_sims, 4),
        }

    top = sorted(finals.items(), key=lambda kv: -kv[1])[:FINAL_MATCHUPS]
    return {
        "conferences": conferences,
        "finals": [
            {"east": e, "west": w, "p": round(count / n_sims, 4)}
            for (e, w), count in top
        ],
    }


# --------------------------------------------------------------------------
# The simulation
# --------------------------------------------------------------------------

def _seed_order(idx: list[int], pts, wins, gf, ga,
                rng: np.random.Generator) -> list[int]:
    """Club indices ordered by the MLS tiebreakers, ties broken at random.

    Points, then wins, then goal difference, then goals for — the first
    four of the league's published tiebreakers. Below those come
    disciplinary points and away/home goal splits, which this model does
    not carry, so a club still tied on all four is separated by a jitter
    far smaller than a goal instead of by a pretend rule.
    """
    return sorted(
        idx,
        key=lambda i: (-pts[i], -wins[i], -(gf[i] - ga[i]), -gf[i],
                       rng.random()),
    )


def forecast(results: pd.DataFrame, season: str, *, engine=None,
             score_params: scoring.ScoreParams | None = None,
             history: pd.DataFrame | None = None,
             n_sims: int = DEFAULT_SIMS, seed: int | None = 0) -> dict:
    """Rest-of-season + playoff Monte Carlo for one MLS season.

    `engine`, `score_params` and `history` default to a standalone replay
    of the MLS Elo pool and a score calibration fit on that pool's own
    history — the daily pipeline passes its already-built `DailyState`
    pieces instead so the published odds, the published chart and the
    published slate all come from one set of ratings.
    """
    problems = mls.verify_structure(results, season)
    if problems:
        raise ValueError(
            "MLS season structure does not match the format in "
            "soccer/clubs/data/mls.py:\n  - " + "\n  - ".join(problems))

    if engine is None or score_params is None or history is None:
        built_engine, built_history = run_pool(mls.LEAGUE_KEY, df=results)
        engine = engine or built_engine
        history = built_history if history is None else history
        score_params = score_params or scoring.fit(built_history)

    table = mls.standings(results, season)
    rem = mls.remaining_fixtures(results, season)
    clubs = sorted(mls.CONFERENCE)
    n = len(clubs)
    index = {c: i for i, c in enumerate(clubs)}
    east_idx = [index[c] for c in EAST]
    west_idx = [index[c] for c in WEST]

    # The playoffs as actually played so far. Usable only once the table
    # is final and the logged matches fit the bracket it implies; then the
    # seeds are pinned to the ones the bracket was read with (instead of
    # re-breaking a dead-level tie at random per sim) and every tie the
    # log has settled is replayed as it went.
    bracket = mls.playoff_bracket(results, season, SHOOTOUT_HOME_EDGE)
    fixed_order = known_ties = None
    known_cup = None
    if bracket.usable:
        fixed_order, known_ties = [], []
        for conf, members in (("East", EAST), ("West", WEST)):
            rest = sorted((c for c in members if c not in bracket.seeds[conf]),
                          key=lambda c: (*table[c].sort_key(), c))
            fixed_order.append([index[c] for c in bracket.seeds[conf] + rest])
            known_ties.append([_known(t, index) for t in bracket.ties[conf]])
        known_cup = _known(bracket.cup, index)
    tie_wins = np.zeros((CUP_TIE + 1, n), dtype=np.int64)

    home_adv = engine.home_advantage
    k = engine.k
    start = np.array([engine.rating_for(c, mls.LEAGUE_KEY) for c in clubs],
                     dtype=np.float64)
    base_pts = np.array([table[c].points for c in clubs], dtype=np.int32)
    base_wins = np.array([table[c].wins for c in clubs], dtype=np.int32)
    base_gf = np.array([table[c].goals_for for c in clubs], dtype=np.int32)
    base_ga = np.array([table[c].goals_against for c in clubs], dtype=np.int32)

    cum = _score_table(score_params)
    width = MAX_GOALS + 1
    intra = [(index[h], index[a]) for h, a in rem.intra]

    rng = np.random.default_rng(seed)
    counters = {
        name: np.zeros(n, dtype=np.int64)
        for name in ("shield", "playoffs", "top_seed", "conf_semi",
                     "conf_final", "conf_title", "cup")
    }
    pts_sum = np.zeros(n, dtype=np.float64)
    seed_sum = np.zeros(n, dtype=np.float64)
    seed_hist = np.zeros((n, mls.PLAYOFF_SPOTS + 1), dtype=np.int64)
    finals: dict[tuple[str, str], int] = {}

    # Projection checkpoints. Each club is projected at its own match
    # counts (they are not level on games played), but the snapshots are
    # taken at shared *league* fixture indices, so a checkpoint is "this
    # share of the run-in is done" for everyone at once. A club's match
    # count at that moment varies between sims around the expected value
    # used for the x position; the gap is under a match and does not move
    # a rating line visibly.
    n_fixtures = len(rem)
    checkpoints = {
        c: _checkpoint_matches(table[c].played,
                               mls.MATCHES_PER_CLUB - table[c].played)
        for c in clubs
    }
    steps = max((len(v) - 1 for v in checkpoints.values()), default=0)
    snap_at = {}
    for step in range(steps):
        idx = min(n_fixtures - 1,
                  int(round(n_fixtures * (step + 1) / steps)) - 1)
        snap_at[idx] = step
    snaps = np.zeros((steps, n_sims, n), dtype=np.float32)

    def play(h: int, a: int, ratings, u: float) -> tuple[int, int, float]:
        """One match: sampled scoreline plus the Elo delta it implies."""
        exp = expected_score(ratings[h] + home_adv, ratings[a])
        b = int(exp * EXP_BINS)
        if b >= EXP_BINS:
            b = EXP_BINS - 1
        hs, as_ = divmod(int(np.searchsorted(cum[b], u)), width)
        actual = 1.0 if hs > as_ else (0.0 if hs < as_ else 0.5)
        delta = k * mov_multiplier(hs - as_) * (actual - exp)
        ratings[h] += delta
        ratings[a] -= delta
        return hs, as_, delta

    for sim in range(n_sims):
        fixtures = intra + [(index[h], index[a])
                            for h, a in _sample_inter(rng, rem)]
        # Match order barely moves final standings, but it does change
        # each club's live-Elo path through the run-in, so every sim gets
        # its own order rather than all of them sharing one.
        rng.shuffle(fixtures)

        ratings = start.copy()
        pts = base_pts.copy()
        wins = base_wins.copy()
        gf = base_gf.copy()
        ga = base_ga.copy()

        draws = rng.random(len(fixtures))
        for i, ((h, a), u) in enumerate(zip(fixtures, draws)):
            hs, as_, _ = play(h, a, ratings, float(u))
            step = snap_at.get(i)
            if step is not None:
                # One row assignment per checkpoint rather than one per
                # club: 20k sims x 8 checkpoints x 30 clubs of scalar
                # numpy writes would cost more than the rest of the sim.
                snaps[step, sim] = ratings
            gf[h] += hs
            ga[h] += as_
            gf[a] += as_
            ga[a] += hs
            if hs > as_:
                pts[h] += mls.WIN_POINTS
                wins[h] += 1
            elif hs < as_:
                pts[a] += mls.WIN_POINTS
                wins[a] += 1
            else:
                pts[h] += mls.DRAW_POINTS
                pts[a] += mls.DRAW_POINTS

        pts_sum += pts
        overall = _seed_order(list(range(n)), pts, wins, gf, ga, rng)
        counters["shield"][overall[0]] += 1
        # Regular-season rank across the whole league, used to decide who
        # hosts MLS Cup between two conference champions.
        overall_rank = {c: r for r, c in enumerate(overall)}

        champions = []
        for side, conf in enumerate((east_idx, west_idx)):
            order = (fixed_order[side] if fixed_order is not None
                     else _seed_order(conf, pts, wins, gf, ga, rng))
            for pos, c in enumerate(order):
                seed_sum[c] += pos + 1
                if pos < mls.PLAYOFF_SPOTS:
                    seed_hist[c, pos] += 1
                else:
                    seed_hist[c, mls.PLAYOFF_SPOTS] += 1
            qualified = order[:mls.PLAYOFF_SPOTS]
            for c in qualified:
                counters["playoffs"][c] += 1
            counters["top_seed"][order[0]] += 1
            champions.append(_run_bracket(
                qualified, ratings, rng, play, counters,
                known=known_ties[side] if known_ties is not None else None,
                tie_wins=tie_wins, base=side * mls.TIES_PER_CONFERENCE))

        home, away = (champions if overall_rank[champions[0]]
                      < overall_rank[champions[1]] else champions[::-1])
        winner = _knockout(home, away, ratings, rng, play, known_cup)
        counters["cup"][winner] += 1
        tie_wins[CUP_TIE, winner] += 1
        pair = (clubs[champions[0]], clubs[champions[1]])
        finals[pair] = finals.get(pair, 0) + 1

    return _payload(clubs, table, rem, start, counters, pts_sum, seed_sum,
                    seed_hist, n_sims, season, engine,
                    elo_history=_history_by_matches(history, season, engine),
                    projection=_projection_block(snaps, clubs, index,
                                                 checkpoints, start),
                    bracket=_bracket_block(seed_hist, clubs, index, counters,
                                           finals, n_sims),
                    playoffs=_playoffs_block(bracket, tie_wins, clubs, index,
                                             n_sims),
                    playoff_played=_playoff_played(results, season),
                    playoff_status=_playoff_status(bracket))


@dataclass(frozen=True)
class _Known:
    """What the results log already says about one tie, in club indices.

    `winner` is a decided tie. `shootout` is a single match that was
    played and finished level with nothing later to say who went through:
    (home, away), settled by the shootout coin flip. `scenarios` is a
    best-of-3 in progress: cumulative probability, higher seed's wins,
    lower seed's wins, and the number of games already played.
    """

    winner: int | None = None
    shootout: tuple[int, int] | None = None
    scenarios: tuple[tuple[float, int, int], ...] = ()
    games: int = 0


def _known(tie: mls.PlayoffTie | None, index: dict) -> _Known | None:
    """A parsed tie as the sim reads it; None when nothing is played."""
    if tie is None:
        return None
    if tie.winner:
        return _Known(winner=index[tie.winner])
    if not tie.games:
        return None
    if tie.best_of_three:
        cum, acc = [], 0.0
        for p, hw, lw in tie.scenarios:
            acc += p
            cum.append((acc, hw, lw))
        return _Known(scenarios=tuple(cum), games=len(tie.games))
    g = tie.games[0]
    return _Known(shootout=(index[g.home], index[g.away]))


def _knockout(high: int, low: int, ratings, rng, play,
              known: _Known | None = None) -> int:
    """A single-elimination match hosted by the higher seed; a draw after
    90 (and, in the real thing, extra time) goes to a shootout.

    With `known`, a match that has really been played is not replayed:
    its winner is returned, or — for one that finished level with the
    shootout still unrecorded — only the shootout is sampled."""
    if known is not None:
        if known.winner is not None:
            return known.winner
        if known.shootout is not None:
            h, a = known.shootout
            return h if rng.random() < SHOOTOUT_HOME_EDGE else a
    hs, as_, _ = play(high, low, ratings, float(rng.random()))
    if hs > as_:
        return high
    if hs < as_:
        return low
    return high if rng.random() < SHOOTOUT_HOME_EDGE else low


def _series(high: int, low: int, ratings, rng, play,
            known: _Known | None = None) -> int:
    """Round One's best-of-3: higher seed hosts games 1 and 3, a drawn
    game is decided on penalties and counts as a win in the series, and
    game 3 is only played if the first two split.

    With `known`, the series resumes from the games really played: the
    series score is taken from the log (one of its possible readings is
    drawn when a shootout is unrecorded) and only the games left are
    sampled, at the venue the format gives each one."""
    high_wins = low_wins = start = 0
    if known is not None:
        if known.winner is not None:
            return known.winner
        if known.scenarios:
            u = rng.random()
            _, high_wins, low_wins = next(
                (sc for sc in known.scenarios if u < sc[0]),
                known.scenarios[-1])
            start = known.games
    for home_is_high in mls.ROUND_ONE_HOSTS[start:]:
        if high_wins == mls.ROUND_ONE_WINS or low_wins == mls.ROUND_ONE_WINS:
            break
        h, a = (high, low) if home_is_high else (low, high)
        hs, as_, _ = play(h, a, ratings, float(rng.random()))
        if hs > as_:
            winner = h
        elif hs < as_:
            winner = a
        else:
            winner = h if rng.random() < SHOOTOUT_HOME_EDGE else a
        if winner == high:
            high_wins += 1
        else:
            low_wins += 1
    return high if high_wins > low_wins else low


def _run_bracket(qualified: list[int], ratings, rng, play, counters,
                 known: list | None = None, tie_wins=None,
                 base: int = 0) -> int:
    """One conference's playoffs; returns its MLS Cup finalist.

    `qualified` is seeds 1-9 in order. The 8/9 Wild Card match is played
    first and its winner takes the 8 seed into Round One, so the bracket
    below it is always 1v8, 4v5, 2v7, 3v6.

    `known` is the conference's ties as already played (`_Known` or None
    each, in `mls.TIE_*` order); `tie_wins` tallies who won each tie,
    offset by `base` so both conferences share one array.
    """
    known = known or [None] * mls.TIES_PER_CONFERENCE

    def won(tie: int, club: int) -> int:
        if tie_wins is not None:
            tie_wins[base + tie, club] += 1
        return club

    lo, hi = mls.WILD_CARD_SEEDS
    eight = won(mls.TIE_WILD_CARD, _knockout(
        qualified[lo - 1], qualified[hi - 1], ratings, rng, play,
        known[mls.TIE_WILD_CARD]))
    seeds = qualified[:lo - 1] + [eight]
    # `seeds` is in seed order, so the earlier index is the better seed
    # and hosts every single match from the semifinal on.
    rank = {seeds[i]: i for i in range(len(seeds))}

    finalists = []
    for half in range(2):
        winners = []
        for slot in (2 * half, 2 * half + 1):
            h, l = mls.ROUND_ONE_PAIRS[slot]
            winners.append(won(mls.TIE_ROUND_ONE + slot, _series(
                seeds[h - 1], seeds[l - 1], ratings, rng, play,
                known[mls.TIE_ROUND_ONE + slot])))
        for w in winners:
            counters["conf_semi"][w] += 1
        a, b = sorted(winners, key=lambda c: rank[c])
        finalists.append(won(mls.TIE_CONF_SEMI + half, _knockout(
            a, b, ratings, rng, play, known[mls.TIE_CONF_SEMI + half])))
    for f in finalists:
        counters["conf_final"][f] += 1
    a, b = sorted(finalists, key=lambda c: rank[c])
    champ = won(mls.TIE_CONF_FINAL, _knockout(
        a, b, ratings, rng, play, known[mls.TIE_CONF_FINAL]))
    counters["conf_title"][champ] += 1
    return champ


def _playoff_played(results: pd.DataFrame, season: str) -> dict[str, int]:
    """Playoff matches each club has played, from the results log."""
    rows = mls.playoff_results(results, season)
    counts = pd.concat([rows["home_team"], rows["away_team"]]).value_counts()
    return {str(t): int(c) for t, c in counts.items()}


def _playoff_status(bracket: mls.PlayoffBracket) -> dict[str, str]:
    """Where each club stands in the real bracket: champion, alive,
    eliminated, or missed. Empty until the bracket exists."""
    if not bracket.usable:
        return {}
    out = {c: "missed" for c in mls.CONFERENCE}
    for order in bracket.seeds.values():
        out.update({c: "alive" for c in order})
    out.update({c: "eliminated" for c in bracket.eliminated()})
    if bracket.champion:
        out[bracket.champion] = "champion"
    return out


def _playoffs_block(bracket: mls.PlayoffBracket, tie_wins: np.ndarray,
                    clubs: list[str], index: dict, n_sims: int) -> dict:
    """The real bracket for the site: seeds, every tie with the matches
    played in it, and who the sims send through each one.

    This is the half of the picture `_bracket_block` cannot give. That
    block is the distribution over seeds, which is the whole story in
    July and a column of 100%s in November; this one is the bracket as
    it actually stands, with each undecided tie carrying the share of
    simulations each club wins it in.
    """
    if not bracket.usable:
        out = {"status": bracket.status}
        if bracket.problems:
            out["problems"] = bracket.problems
        return out

    seed_no = {t: i + 1 for order in bracket.seeds.values()
               for i, t in enumerate(order)}

    def tie_block(tie: mls.PlayoffTie, row: int) -> dict:
        advance = sorted(
            ((float(tie_wins[row, index[c]]) / n_sims, c) for c in clubs
             if tie_wins[row, index[c]] > 0),
            key=lambda pc: (-pc[0], pc[1]))[:TIE_CANDIDATES]
        teams = [t for t in (tie.high, tie.low) if t]
        return {
            "round": tie.round,
            "slot": tie.slot,
            "format": "best_of_3" if tie.best_of_three else "single",
            # Both sides, better seed first — who hosts a single match
            # and games 1 and 3 of a series. Empty until both are known.
            "teams": [{"team": t, "seed": seed_no[t]} for t in teams],
            "games": [{
                "date": g.date, "home": g.home, "away": g.away,
                "home_score": g.home_score, "away_score": g.away_score,
                # A level score went to a shootout the log does not
                # record; the tie's `winner` says who came through once
                # a later match makes it knowable.
                "shootout": g.drawn,
            } for g in tie.games],
            # [higher seed's wins, lower seed's wins]; null while a
            # shootout that decides the count is still unrecorded.
            "series": list(tie.series) if tie.series else None,
            "winner": tie.winner,
            "advance": [{"team": c, "p": round(p, 4)} for p, c in advance],
        }

    conferences = {}
    for side, conf in enumerate(("East", "West")):
        conferences[conf] = {
            "seeds": bracket.seeds[conf],
            "ties": [tie_block(t, side * mls.TIES_PER_CONFERENCE + i)
                     for i, t in enumerate(bracket.ties[conf])],
        }
    return {
        "status": bracket.status,
        "matches_played": bracket.matches,
        "champion": bracket.champion,
        "conferences": conferences,
        "cup": tie_block(bracket.cup, CUP_TIE),
    }


def _payload(clubs, table, rem, start, counters, pts_sum, seed_sum,
             seed_hist, n_sims, season, engine, *, elo_history, projection,
             bracket, playoffs, playoff_played, playoff_status) -> dict:
    rows = []
    for i, c in enumerate(clubs):
        s: Standing = table[c]
        rows.append({
            "team": c,
            "conference": mls.conference(c),
            "elo": round(float(start[i]), 1),
            "played": s.played,
            # Playoff matches on top of `played`; the chart's history for
            # this club is played + playoff_played + 1 points long.
            "playoff_played": playoff_played.get(c, 0),
            # champion / alive / eliminated / missed once the bracket
            # exists, None while the regular season is still running.
            "playoff_status": playoff_status.get(c),
            "tracked": c in TRACKED_CLUBS,
            "points": s.points,
            "wins": s.wins,
            "goal_diff": s.goal_diff,
            "remaining": mls.MATCHES_PER_CLUB - s.played,
            "exp_points": round(float(pts_sum[i]) / n_sims, 1),
            "exp_conf_seed": round(float(seed_sum[i]) / n_sims, 2),
            "p_shield": round(float(counters["shield"][i]) / n_sims, 4),
            "p_playoffs": round(float(counters["playoffs"][i]) / n_sims, 4),
            # Finishing 8th or 9th is exactly "has to win a Wild Card
            # match to reach Round One", so it is read off the seed
            # distribution rather than counted separately.
            "p_wild_card": round(
                float(seed_hist[i, mls.WILD_CARD_SEEDS[0] - 1]
                      + seed_hist[i, mls.WILD_CARD_SEEDS[1] - 1]) / n_sims, 4),
            "p_top_seed": round(float(counters["top_seed"][i]) / n_sims, 4),
            "p_conf_semi": round(float(counters["conf_semi"][i]) / n_sims, 4),
            "p_conf_final": round(float(counters["conf_final"][i]) / n_sims, 4),
            "p_conf_title": round(float(counters["conf_title"][i]) / n_sims, 4),
            "p_cup": round(float(counters["cup"][i]) / n_sims, 4),
            "seed_distribution": [int(x) / n_sims for x in seed_hist[i]],
        })
    rows.sort(key=lambda r: (-r["p_cup"], -r["p_shield"], r["exp_conf_seed"]))
    return {
        "season": season,
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sims": n_sims,
        "remaining_matches": len(rem),
        "schedule": {
            "intra_conference": len(rem.intra),
            "cross_conference": rem.inter_count,
            "note": (
                "Intra-conference fixtures are reconstructed exactly from the "
                "round robin; cross-conference fixtures are known only as "
                "per-club home/away counts, and each simulation draws its own "
                "valid pairing of them."
            ),
        },
        "elo": {
            "pool": mls.LEAGUE_KEY,
            "k": engine.k,
            "home_advantage": engine.home_advantage,
            "season_regression": engine.season_regression,
        },
        "format": {
            "playoff_spots_per_conference": mls.PLAYOFF_SPOTS,
            "wild_card": "8 hosts 9, single match",
            "round_one": "best-of-3, higher seed hosts games 1 and 3",
            "later_rounds": "single match, higher seed hosts",
            "mls_cup": "single match, hosted by the finalist with the better regular-season record",
        },
        "bracket": bracket,
        # The bracket as actually played, which the odds above are
        # conditioned on once the regular season is over.
        "playoffs": playoffs,
        "tracked": [c for c in TRACKED_CLUBS if c in mls.CONFERENCE],
        # Chart data for the site, on a matches-played x axis rather than
        # a date one: MLS publishes no machine-readable fixture list, so
        # the remaining matches have no dates to plot against, and clubs
        # are up to three games apart anyway — which a date axis hides
        # and this one shows.
        "chart": {
            "x_axis": "matches_played",
            "season_matches": mls.MATCHES_PER_CLUB,
            # History runs on past `season_matches` once the playoffs
            # start: x > season_matches is a playoff match.
            "history": elo_history,
            "projection": projection,
        },
        "clubs": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--season", default=None,
                    help="MLS season (calendar year); defaults to the latest in results.csv")
    ap.add_argument("--sims", type=int, default=DEFAULT_SIMS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(FORECAST_FILE),
                    help="artifact path; '-' to skip writing")
    args = ap.parse_args()

    from soccer.clubs.model.elo import DATA_DIR

    results = pd.read_csv(DATA_DIR / "results.csv")
    season = args.season or str(
        results[results["league"] == mls.LEAGUE_KEY]["season"].max())

    out = forecast(results, season, n_sims=args.sims, seed=args.seed)
    print(f"MLS {season}: {out['remaining_matches']} matches left, "
          f"{out['sims']} sims\n")
    hdr = f"{'club':26s} {'conf':5s} {'elo':>6s} {'pts':>4s} {'xPts':>6s} " \
          f"{'Shield':>7s} {'Playoff':>8s} {'Conf':>7s} {'Cup':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for r in out["clubs"]:
        print(f"{r['team']:26s} {r['conference']:5s} {r['elo']:6.0f} "
              f"{r['points']:4d} {r['exp_points']:6.1f} "
              f"{r['p_shield']:6.1%} {r['p_playoffs']:7.1%} "
              f"{r['p_conf_title']:6.1%} {r['p_cup']:6.1%}")

    if args.out != "-":
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        print(f"\nWrote {path}")


if __name__ == "__main__":
    main()

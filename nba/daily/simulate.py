"""Rest-of-season Monte Carlo: the NBA sibling of `NFL/daily/simulate.py`.

Elo drives it, because the forest's inputs (injury reports, rolling box
score stats) do not exist for future games. Every replay plays the rest
of the schedule in order with live Elo updates, seeds both conferences,
plays the play-in (7 v 8, 9 v 10, then the loser of the first against the
winner of the second), then four best-of-seven rounds with home court to
the higher seed (2-2-1-1-1).

**Tiebreakers.** Seeding breaks ties on, in order: head-to-head results
among the tied teams, conference record, then a coin flip. The league's
division-winner rule and its deeper steps (record against playoff teams,
point differential) are left out, and multi-team ties use the combined
head-to-head record once without re-breaking the remainder.

The NBA Cup final does not count in the standings and is not in the
spine, so it never touches these numbers.

**Size.** The replays are run in chunks of `SIM_CHUNK` and added up, so
memory is set by the chunk and not by the total (the head-to-head table
alone is 900 bytes a replay). Each chunk has its own seed; the first
chunk's is the run's seed, so a run no larger than one chunk is the same
run it always was.

**Projection.** Alongside the odds the sim reports a `projection` block,
as the NFL and soccer sims do: every team's live in-sim Elo at a handful
of checkpoint dates through the end of the regular season, read three
ways: a median simulated season, the 10th to 90th percentile band, and a
few whole simulated seasons (`_projection_block`). The mean is left out
on purpose: an Elo update is K times (actual minus expected) and the sim
draws results at its own expected rate, so averaging the replays hands
every team its rating of today back. The play-in and the playoffs are
not in it: the postseason is not every team's season.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba.daily.config import (
    HOME_GAMES_BEST_OF_7, PROJECTION_POINTS, PROJECTION_SAMPLES, SEASON_SIMS, SIM_CHUNK,
)
from nba.daily.teams import ABBR, CONFERENCE, NAMES
from nba.model import elo

IDX = {t: i for i, t in enumerate(NAMES)}
CONF = np.array([0 if CONFERENCE[t] == "East" else 1 for t in NAMES])
COUNTS = ("top6", "playin", "playoffs", "one_seed", "conf_title", "title", "seed_sum")


def _checkpoints(dates: list[str], n: int = PROJECTION_POINTS) -> list[str]:
    """Up to `n` evenly spaced dates out of the remaining game dates, the
    last one always included: the x positions the projected Elo line is
    drawn through. The NFL sim's helper, unchanged."""
    uniq = sorted(set(dates))
    if len(uniq) <= n:
        return uniq
    last = len(uniq) - 1
    return [uniq[i] for i in sorted({round(i * last / (n - 1)) for i in range(n)})]


def _projection_block(snaps: np.ndarray, checkpoints: list[str], index: dict[str, int], n_samples: int) -> dict:
    """The projection payload, out of a (checkpoints, replays, teams)
    array of live in-sim ratings. Sibling of the same helper in the NFL,
    college football and soccer pipelines, and the same three readings:

    - `median`: for each team, the one simulated season whose final
      rating is that team's median. A real season, picked per team.
    - `band`: the 10th and 90th percentile at each checkpoint.
    - `samples`: the first `n_samples` replays, whole. Path p of every
      team comes from the same simulated season.
    """
    if not checkpoints:
        return {"dates": [], "median": {}, "band": {}, "samples": {}}
    n_sims = snaps.shape[1]
    median_sim = np.argsort(snaps[-1], axis=0)[n_sims // 2]
    lo, hi = np.percentile(snaps, [10, 90], axis=1)
    n_paths = min(n_samples, n_sims)
    r1 = lambda x: round(float(x), 1)                                           # noqa: E731
    steps = range(len(checkpoints))
    return {
        "dates": checkpoints,
        "median": {t: [r1(snaps[s, median_sim[j], j]) for s in steps] for t, j in index.items()},
        "band": {t: [[r1(lo[s, j]), r1(hi[s, j])] for s in steps] for t, j in index.items()},
        "samples": {t: [[r1(snaps[s, p, j]) for s in steps] for p in range(n_paths)] for t, j in index.items()},
    }


class Sim:
    """Ratings for every replay, and one way to play a game in all of them."""

    def __init__(self, ratings: dict[str, float], params: elo.EloParams, margins: np.ndarray,
                 n_sims: int, seed: int):
        self.n, self.params = n_sims, params
        self.rng = np.random.default_rng(seed)
        self.r = np.tile(np.array([ratings.get(t, elo.MEAN) for t in NAMES], float), (n_sims, 1))
        self.margins = margins if len(margins) else np.array([10.0])
        self.rows = np.arange(n_sims)

    def play(self, home, away, neutral: bool = False, mask=None, p_home=None) -> np.ndarray:
        """Play home v away in every replay (team indices, scalars or one
        per replay). Returns who won at home; ratings move only where
        `mask` is true. `p_home` overrides the Elo probability (the
        forest's number for a game being played today)."""
        home = np.broadcast_to(np.asarray(home), (self.n,))
        away = np.broadcast_to(np.asarray(away), (self.n,))
        h, a = self.r[self.rows, home], self.r[self.rows, away]
        adv = 0.0 if neutral else self.params.home_adv
        p_elo = 1.0 / (1.0 + 10 ** (-(h + adv - a) / 400.0))
        p = p_elo if p_home is None else np.broadcast_to(np.asarray(p_home, float), (self.n,))
        won = self.rng.random(self.n) < p
        margin = self.rng.choice(self.margins, self.n)
        edge = np.where(won, h + adv - a, a - h - adv)
        delta = self.params.k * (margin + 3.0) ** 0.8 / (7.5 + 0.006 * edge) * (won - p_elo)
        if mask is not None:
            delta = np.where(mask, delta, 0.0)
        self.r[self.rows, home] += delta
        self.r[self.rows, away] -= delta
        return won


def records(spine: pd.DataFrame, season: int) -> pd.DataFrame:
    """Season-to-date wins and losses from played regular-season games."""
    g = spine[(spine["season"] == season) & spine["played"]]
    rows = []
    for t in NAMES:
        home, away = g[g["home"] == t], g[g["away"] == t]
        w = int((home["home_win"] == 1).sum() + (away["home_win"] == 0).sum())
        rows.append({"team": t, "wins": w, "losses": int(len(home) + len(away) - w)})
    return pd.DataFrame(rows)


def seed_conference(wins, conf_wins, h2h, conf: int, rng) -> np.ndarray:
    """Team indices in seed order (best first) for one conference, per replay."""
    members = np.flatnonzero(CONF == conf)
    w = wins[:, members]
    net = (h2h[:, members][:, :, members] - h2h[:, members][:, :, members].transpose(0, 2, 1)).astype(float)
    tied = w[:, :, None] == w[:, None, :]
    h2h_score = (net * tied).sum(axis=2)
    key = w * 1e7 + (h2h_score + 500) * 1e4 + conf_wins[:, members] * 1e2 + rng.random(w.shape) * 99
    return members[np.argsort(-key, axis=1)]


def best_of_seven(sim: Sim, high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """The winner of each replay's series; `high` has home court."""
    wh, wl = np.zeros(sim.n, int), np.zeros(sim.n, int)
    for at_high in HOME_GAMES_BEST_OF_7:
        live = (wh < 4) & (wl < 4)
        home, away = (high, low) if at_high else (low, high)
        won = sim.play(home, away, mask=live)
        high_won = won if at_high else ~won
        wh += live & high_won
        wl += live & ~high_won
    return np.where(wh == 4, high, low)


def _replay(played: pd.DataFrame, left: pd.DataFrame, margins: np.ndarray, params: elo.EloParams,
            ratings: dict[str, float], n_sims: int, seed: int, snap_before: dict[int, int]) -> dict:
    """One chunk of replays: the rest of the schedule, the play-in and
    the playoffs. Returns the counts per team, every replay's win total
    and the rating snapshots at the checkpoints."""
    sim = Sim(ratings, params, margins, n_sims, seed)
    n = len(NAMES)
    wins, conf_wins = np.zeros((n_sims, n), np.int16), np.zeros((n_sims, n), np.int16)
    h2h = np.zeros((n_sims, n, n), np.int8)                 # h2h[s, i, j] = wins by i over j
    snaps = np.zeros((len(snap_before), n_sims, n), dtype=np.float32)
    for g in played.itertuples(index=False):
        w, l = (IDX[g.home], IDX[g.away]) if g.home_win == 1 else (IDX[g.away], IDX[g.home])
        wins[:, w] += 1
        h2h[:, w, l] += 1
        if CONF[w] == CONF[l]:
            conf_wins[:, w] += 1
    for i, g in enumerate(left.itertuples(index=False)):
        if i in snap_before:
            snaps[snap_before[i]] = sim.r
        h, a = IDX[g.home], IDX[g.away]
        won = sim.play(h, a, neutral=bool(g.neutral))
        wins[:, h] += won
        wins[:, a] += ~won
        h2h[:, h, a] += won
        h2h[:, a, h] += ~won
        if CONF[h] == CONF[a]:
            conf_wins[:, h] += won
            conf_wins[:, a] += ~won
    if len(left) in snap_before:
        snaps[snap_before[len(left)]] = sim.r

    top6, playin, playoffs, one_seed = (np.zeros(n) for _ in range(4))
    conf_title, title = np.zeros(n), np.zeros(n)
    seed_sum = np.zeros(n)
    champs = []
    rows = sim.rows
    for conf in (0, 1):
        order = seed_conference(wins, conf_wins, h2h, conf, sim.rng)
        for pos in range(order.shape[1]):
            np.add.at(seed_sum, order[:, pos], pos + 1)
        np.add.at(one_seed, order[:, 0], 1)
        for pos in range(6):
            np.add.at(top6, order[:, pos], 1)
        for pos in range(6, 10):
            np.add.at(playin, order[:, pos], 1)
        s7, s8, s9, s10 = (order[:, i] for i in (6, 7, 8, 9))
        a = sim.play(s7, s8)                               # 7 hosts 8: winner is the 7 seed
        seed7, loser78 = np.where(a, s7, s8), np.where(a, s8, s7)
        b = sim.play(s9, s10)                              # 9 hosts 10: loser is out
        winner910 = np.where(b, s9, s10)
        c = sim.play(loser78, winner910)                   # for the 8 seed
        seed8 = np.where(c, loser78, winner910)
        field = [order[:, i] for i in range(6)] + [seed7, seed8]
        for t in field:
            np.add.at(playoffs, t, 1)
        r1 = [best_of_seven(sim, field[hi], field[lo]) for hi, lo in ((0, 7), (3, 4), (1, 6), (2, 5))]
        seed_of = np.zeros((n_sims, n), int)
        for i, t in enumerate(field):
            seed_of[rows, t] = i

        def series(x, y):
            x_high = seed_of[rows, x] < seed_of[rows, y]
            return best_of_seven(sim, np.where(x_high, x, y), np.where(x_high, y, x))

        champ = series(series(r1[0], r1[1]), series(r1[2], r1[3]))
        np.add.at(conf_title, champ, 1)
        champs.append(champ)
    east, west = champs
    coin = sim.rng.random(n_sims) < 0.5
    we, ww = wins[rows, east], wins[rows, west]
    east_high = (we > ww) | ((we == ww) & coin)            # Finals home court: the better record
    winner = best_of_seven(sim, np.where(east_high, east, west), np.where(east_high, west, east))
    np.add.at(title, winner, 1)
    return {"wins": wins, "snaps": snaps, "top6": top6, "playin": playin, "playoffs": playoffs,
            "one_seed": one_seed, "conf_title": conf_title, "title": title, "seed_sum": seed_sum}


def chunks(n_sims: int, chunk: int = SIM_CHUNK) -> list[int]:
    """Chunk sizes adding up to `n_sims`, none above `chunk`."""
    full, rest = divmod(int(n_sims), int(chunk))
    return [chunk] * full + ([rest] if rest else [])


def standard_error(p: float, n_sims: int) -> float:
    """Monte Carlo standard error of a probability estimated from `n_sims` replays."""
    return float(np.sqrt(max(p * (1.0 - p), 0.0) / n_sims)) if n_sims else float("nan")


def simulate(spine: pd.DataFrame, params: elo.EloParams, ratings: dict[str, float], season: int,
             n_sims: int = SEASON_SIMS, seed: int = 20270, as_of: str | None = None,
             chunk: int = SIM_CHUNK) -> dict | None:
    """Replay the rest of `season` from the spine as it stands. With
    `as_of`, an unplayed game dated before it is a postponement that was
    never made up and is left out."""
    cur = spine[spine["season"] == season]
    if cur.empty:
        return None
    played, left = cur[cur["played"]], cur[~cur["played"]].sort_values(["tip", "game_id"])
    if as_of:
        left = left[left["date"] >= pd.Timestamp(as_of)]
    pool = spine[spine["played"] & (spine["season"] >= season - 3)]
    margins = (pool["home_score"] - pool["away_score"]).abs().to_numpy(float)
    margins = margins[margins > 0]

    # Projection checkpoints. A date's ratings are complete once the last
    # game on or before it has been played, so each snapshot is taken on
    # the way into the next game (and after the loop for the last one).
    # Only dates after the run date are checkpoints: today's own slate is
    # unplayed and folds into the first real one.
    dates = [d.date().isoformat() for d in left["date"]]
    checkpoints = _checkpoints([d for d in dates if as_of is None or d > as_of])
    snap_before = {max(i for i, d in enumerate(dates) if d <= cp) + 1: slot
                   for slot, cp in enumerate(checkpoints)}

    parts = [_replay(played, left, margins, params, ratings, size, seed + i, snap_before)
             for i, size in enumerate(chunks(n_sims, chunk))]
    wins = np.concatenate([p["wins"] for p in parts])
    snaps = np.concatenate([p["snaps"] for p in parts], axis=1)
    total = {k: sum(p[k] for p in parts) for k in COUNTS}

    games_now = records(spine, season).set_index("team")
    teams = []
    for t in NAMES:
        i = IDX[t]
        w = wins[:, i]
        teams.append({
            "team": t, "abbr": ABBR[t], "conference": CONFERENCE[t],
            "wins": int(games_now.loc[t, "wins"]), "losses": int(games_now.loc[t, "losses"]),
            "elo": round(float(ratings.get(t, elo.MEAN)), 1),
            "exp_wins": round(float(w.mean()), 1), "wins_p10": int(np.percentile(w, 10)),
            "wins_p90": int(np.percentile(w, 90)), "avg_seed": round(float(total["seed_sum"][i] / n_sims), 1),
            "p_top6": round(float(total["top6"][i] / n_sims), 4),
            "p_playin": round(float(total["playin"][i] / n_sims), 4),
            "p_playoffs": round(float(total["playoffs"][i] / n_sims), 4),
            "p_one_seed": round(float(total["one_seed"][i] / n_sims), 4),
            "p_conf": round(float(total["conf_title"][i] / n_sims), 4),
            "p_title": round(float(total["title"][i] / n_sims), 4),
        })
    teams.sort(key=lambda r: (-r["p_title"], -r["exp_wins"]))
    return {"season": season, "sims": n_sims, "played_games": int(len(played)),
            "remaining_games": int(len(left)), "teams": teams,
            "max_standard_error": round(standard_error(0.5, n_sims), 5),
            "tiebreakers": "head-to-head among tied teams, conference record, coin flip",
            "projection": _projection_block(snaps, checkpoints, IDX, PROJECTION_SAMPLES) if checkpoints else None}


def simulate_season(state, n_sims: int = SEASON_SIMS) -> dict | None:
    return simulate(state.spine, state.elo_params, state.ratings, state.season, n_sims, as_of=state.run_date)


def check(futures: dict) -> dict:
    """The sums a correct forecast must satisfy."""
    t = futures["teams"]
    games = futures["played_games"] + futures["remaining_games"]
    return {"exp_wins_total": round(sum(r["exp_wins"] for r in t), 1), "games": games,
            "champions": round(sum(r["p_title"] for r in t), 3),
            "conference_champions": round(sum(r["p_conf"] for r in t), 3),
            "one_seeds": round(sum(r["p_one_seed"] for r in t), 3),
            "top6": round(sum(r["p_top6"] for r in t), 3), "playin": round(sum(r["p_playin"] for r in t), 3),
            "playoffs": round(sum(r["p_playoffs"] for r in t), 3)}

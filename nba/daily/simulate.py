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
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba.daily.config import HOME_GAMES_BEST_OF_7, SEASON_SIMS
from nba.daily.teams import ABBR, CONFERENCE, NAMES
from nba.model import elo

IDX = {t: i for i, t in enumerate(NAMES)}
CONF = np.array([0 if CONFERENCE[t] == "East" else 1 for t in NAMES])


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


def simulate(spine: pd.DataFrame, params: elo.EloParams, ratings: dict[str, float], season: int,
             n_sims: int = SEASON_SIMS, seed: int = 20270, as_of: str | None = None) -> dict | None:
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
    sim = Sim(ratings, params, margins[margins > 0], n_sims, seed)
    n = len(NAMES)
    wins, conf_wins = np.zeros((n_sims, n), np.int16), np.zeros((n_sims, n), np.int16)
    h2h = np.zeros((n_sims, n, n), np.int8)                 # h2h[s, i, j] = wins by i over j
    for g in played.itertuples(index=False):
        w, l = (IDX[g.home], IDX[g.away]) if g.home_win == 1 else (IDX[g.away], IDX[g.home])
        wins[:, w] += 1
        h2h[:, w, l] += 1
        if CONF[w] == CONF[l]:
            conf_wins[:, w] += 1
    for g in left.itertuples(index=False):
        h, a = IDX[g.home], IDX[g.away]
        won = sim.play(h, a, neutral=bool(g.neutral))
        wins[:, h] += won
        wins[:, a] += ~won
        h2h[:, h, a] += won
        h2h[:, a, h] += ~won
        if CONF[h] == CONF[a]:
            conf_wins[:, h] += won
            conf_wins[:, a] += ~won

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
            "wins_p90": int(np.percentile(w, 90)), "avg_seed": round(float(seed_sum[i] / n_sims), 1),
            "p_top6": round(float(top6[i] / n_sims), 4), "p_playin": round(float(playin[i] / n_sims), 4),
            "p_playoffs": round(float(playoffs[i] / n_sims), 4), "p_one_seed": round(float(one_seed[i] / n_sims), 4),
            "p_conf": round(float(conf_title[i] / n_sims), 4), "p_title": round(float(title[i] / n_sims), 4),
        })
    teams.sort(key=lambda r: (-r["p_title"], -r["exp_wins"]))
    return {"season": season, "sims": n_sims, "played_games": int(len(played)),
            "remaining_games": int(len(left)), "teams": teams,
            "tiebreakers": "head-to-head among tied teams, conference record, coin flip"}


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

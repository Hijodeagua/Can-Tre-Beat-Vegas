"""NBA Cup knockout simulator.

Reads the bracket from the schedule (games whose note names an NBA Cup
round), honours every game already final, and plays the rest.

Format, 2026 edition (schedule data, plus the public bracket): eight
teams, four per conference. Quarter-finals at the higher seed. New this
season, the semi-finals are also at the higher seed's arena, not a neutral
site; the two conference winners meet in the final at a neutral site.
Quarter-finals and semi-finals count as regular-season games; the final
does not (it is type `CC` and is left out of the spine), so it never
moves the standings or the season forecast.

A Cup game being played today uses the forest's probability when the
forest is on; every later game uses Elo with in-sim updates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba.daily.config import SEASON_SIMS
from nba.daily.simulate import IDX, Sim
from nba.daily.teams import ABBR, CONFERENCE
from nba.model import data, elo

ROUNDS = ("Quarterfinals", "Semifinals", "Championship")
# Knockout seeds by season (end year), from the published bracket. Without
# an entry the seeds are worked out from group-play records in the schedule.
SEEDS = {2027: {"East": ["Detroit Pistons", "Atlanta Hawks", "Philadelphia 76ers", "Boston Celtics"],
                "West": ["Dallas Mavericks", "Portland Trail Blazers", "Memphis Grizzlies", "San Antonio Spurs"]}}


def cup_games(schedule: pd.DataFrame) -> pd.DataFrame:
    """Schedule rows that are NBA Cup games, with the round."""
    s = schedule[schedule["notes_headline"].fillna("").str.contains("NBA Cup")].copy()
    s["round"] = "Group Play"
    for r in ROUNDS:
        s.loc[s["notes_headline"].str.contains(r[:-1] if r != "Championship" else r), "round"] = r
    s["home"], s["away"] = s["home_display_name"].map(data.team_name), s["away_display_name"].map(data.team_name)
    s["final"] = s["status_type_completed"].astype(bool)
    s["home_won"] = s["home_score"] > s["away_score"]
    return s.sort_values("game_date_time")


def group_record(games: pd.DataFrame, team: str) -> tuple[int, int]:
    """(wins, point differential) in finished group-play games."""
    g = games[(games["round"] == "Group Play") & games["final"]]
    home, away = g[g["home"] == team], g[g["away"] == team]
    wins = int(home["home_won"].sum() + (~away["home_won"]).sum())
    diff = int((home["home_score"] - home["away_score"]).sum() + (away["away_score"] - away["home_score"]).sum())
    return wins, diff


def seeds(games: pd.DataFrame, season: int) -> dict[str, list[str]]:
    """Each conference's four knockout teams, best seed first."""
    if season in SEEDS:
        return SEEDS[season]
    qf = games[games["round"] == "Quarterfinals"]
    out = {}
    for conf in ("East", "West"):
        rows = qf[qf["home"].map(CONFERENCE) == conf]
        hosts = sorted(rows["home"], key=lambda t: group_record(games, t), reverse=True)
        guests = [rows[rows["home"] == h]["away"].iloc[0] for h in hosts]
        if len(hosts) == 2:                       # 1 hosts 4 (the wild card), 2 hosts 3
            out[conf] = [hosts[0], hosts[1], guests[1], guests[0]]
    return out


def simulate_cup(schedule: pd.DataFrame, ratings: dict[str, float], params: elo.EloParams, season: int,
                 margins: np.ndarray, today_p: dict[int, float] | None = None,
                 n_sims: int = SEASON_SIMS, seed: int = 20271) -> dict | None:
    """Each knockout team's chance to reach the semi-finals, the final and
    to win. `today_p` maps game id -> home win probability for games being
    played today (the forest's number)."""
    games = cup_games(schedule)
    qf = games[games["round"] == "Quarterfinals"]
    if len(qf) < 4:
        return None
    seeding = seeds(games, season)
    if any(len(v) != 4 for v in seeding.values()) or len(seeding) != 2:
        return None
    today_p = today_p or {}
    sim = Sim(ratings, params, margins, n_sims, seed)
    rank = {t: i for v in seeding.values() for i, t in enumerate(v)}
    rank_arr = np.full(len(IDX), 99)
    for t, i in rank.items():
        rank_arr[IDX[t]] = i
    known = {r: games[games["round"] == r] for r in ROUNDS}

    def result(rows: pd.DataFrame, a: str, b: str):
        hit = rows[((rows["home"] == a) & (rows["away"] == b)) | ((rows["home"] == b) & (rows["away"] == a))]
        return hit.iloc[0] if len(hit) else None

    reach_sf, reach_final, win = (np.zeros(len(IDX)) for _ in range(3))
    bracket, finalists = [], []
    for conf, order in seeding.items():
        winners = []
        for hi, lo in ((order[0], order[3]), (order[1], order[2])):
            g = result(known["Quarterfinals"], hi, lo)
            entry = {"round": "Quarterfinals", "conference": conf, "home": hi, "away": lo, "final": False}
            if g is not None:
                entry.update(home=g["home"], away=g["away"], date=str(pd.Timestamp(g["game_date_time"]).date()),
                             game_id=int(g["game_id"]))
            if g is not None and g["final"]:
                w = g["home"] if g["home_won"] else g["away"]
                entry.update(final=True, winner=w, home_score=int(g["home_score"]), away_score=int(g["away_score"]))
                winners.append(np.full(n_sims, IDX[w]))
            else:
                home, away = entry["home"], entry["away"]
                p = today_p.get(entry.get("game_id"))
                won = sim.play(IDX[home], IDX[away], p_home=p)
                entry["p_home"] = round(float(won.mean()), 4)
                entry["model"] = "forest" if p is not None else "elo"
                winners.append(np.where(won, IDX[home], IDX[away]))
            bracket.append(entry)
        for w in winners:
            np.add.at(reach_sf, w, 1)
        a, b = winners
        fixed_a, fixed_b = len(set(a.tolist())) == 1, len(set(b.tolist())) == 1
        sf = None
        if fixed_a and fixed_b:
            names = {v: k for k, v in IDX.items()}
            sf = result(known["Semifinals"], names[int(a[0])], names[int(b[0])])
        if sf is not None and sf["final"]:
            w = IDX[sf["home"] if sf["home_won"] else sf["away"]]
            champ = np.full(n_sims, w)
        else:
            a_high = rank_arr[a] < rank_arr[b]                 # the higher seed hosts
            home, away = np.where(a_high, a, b), np.where(a_high, b, a)
            p = today_p.get(int(sf["game_id"])) if sf is not None else None
            if sf is not None:
                home, away = np.full(n_sims, IDX[sf["home"]]), np.full(n_sims, IDX[sf["away"]])
            won = sim.play(home, away, p_home=p)
            champ = np.where(won, home, away)
        np.add.at(reach_final, champ, 1)
        finalists.append(champ)
    east, west = finalists
    final = known["Championship"]
    done = final[final["final"] & final["home"].isin(IDX) & final["away"].isin(IDX)]
    if len(done):
        g = done.iloc[0]
        champion = np.full(n_sims, IDX[g["home"] if g["home_won"] else g["away"]])
    else:
        won = sim.play(east, west, neutral=True)
        champion = np.where(won, east, west)
    np.add.at(win, champion, 1)
    teams = []
    for conf, order in seeding.items():
        for i, t in enumerate(order):
            teams.append({"team": t, "abbr": ABBR[t], "conference": conf, "seed": i + 1,
                          "elo": round(float(ratings.get(t, elo.MEAN)), 1),
                          "p_semis": round(float(reach_sf[IDX[t]] / n_sims), 4),
                          "p_final": round(float(reach_final[IDX[t]] / n_sims), 4),
                          "p_title": round(float(win[IDX[t]] / n_sims), 4)})
    teams.sort(key=lambda r: -r["p_title"])
    left = [r for r in ROUNDS if not (len(known[r]) and known[r]["final"].all())]
    # The semi-finals and the final as the schedule has them, for the site's
    # bracket: who is at home, when, and the score once played. Kept apart
    # from `bracket`, whose quarter-final rows the email also reads.
    later = []
    for r in ROUNDS[1:]:
        for g in known[r][known[r]["home"].isin(IDX) & known[r]["away"].isin(IDX)].itertuples():
            entry = {"round": r, "home": g.home, "away": g.away, "final": bool(g.final),
                     "date": str(pd.Timestamp(g.game_date_time).date()), "game_id": int(g.game_id)}
            if g.final:
                entry.update(winner=g.home if g.home_won else g.away,
                             home_score=int(g.home_score), away_score=int(g.away_score))
            later.append(entry)
    return {"season": season, "sims": n_sims, "teams": teams, "bracket": bracket, "later": later,
            "live": bool(len(left)) and not len(done), "next_round": left[0] if left else None,
            "final_site": "neutral", "semifinal_site": "higher seed's arena",
            "champion": teams[0]["team"] if len(done) else None}


def simulate_state(state, slate: pd.DataFrame | None = None, n_sims: int = SEASON_SIMS) -> dict | None:
    if state.schedule is None or "notes_headline" not in state.schedule:
        return None
    pool = state.spine[state.spine["played"] & (state.spine["season"] >= state.season - 3)]
    margins = (pool["home_score"] - pool["away_score"]).abs().to_numpy(float)
    today = {}
    if slate is not None and len(slate):
        today = {int(g): float(p) for g, p, m in zip(slate["game_id"], slate["p_home"], slate["model"])
                 if m == "forest"}
    return simulate_cup(state.schedule, state.ratings, state.elo_params, state.season,
                        margins[margins > 0], today, n_sims)

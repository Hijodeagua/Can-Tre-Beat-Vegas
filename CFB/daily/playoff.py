"""The 12-team College Football Playoff: who is in, and how far each
side gets.

`simulate.py` stops at the conference titles on purpose — the field is a
committee's opinion, and a model that invented one would be putting a
made-up number next to honest ones. This module does not invent one. It
takes the field from one of two stated sources and then does the part
that *is* a modelling question: given these twelve, who wins.

Two fields, side by side
------------------------
**committee** — the most recent selection committee ranking
(`CFB/data/cfp_rankings.json`, entered by hand because no feed here
carries it) run through the real selection rule: the five highest-ranked
conference champions are in, the rest of the field is the highest-ranked
teams left, and the twelve are seeded in ranking order. Once the
committee has announced the bracket itself, the file carries that field
(`field`, twelve names in seed order) and it is used as given: from then
on this bracket is the official one, not a reading of a ranking.

**elo** — the same bracket picked by this model's ratings instead of the
committee: the top twelve by Elo, except that the four power-conference
champions are always in, and so is the highest-rated team from outside
the power conferences, each taking the place of the lowest-rated side
that had no such claim. Seeded by Elo.

Both need to know who the conference champions are, and until the title
games are played nobody does. The champion used is the side the season
simulation makes most likely to win the conference (`p_conf_title`),
and every entry says how likely that is, so a bracket built on a 47%
favourite reads as one.

The bracket
-----------
Straight seeding, as the playoff has run since 2025: seeds 1-4 have a
bye, 5 hosts 12, 6 hosts 11, 7 hosts 10 and 8 hosts 9 on campus, and
everything after that is at a neutral site. The quarterfinals are 1 v
8/9, 4 v 5/12, 2 v 7/10 and 3 v 6/11; the first two feed one semifinal
and the last two the other.

With the field fixed there is nothing to sample: each game is one Elo
win probability, so the chance of every side reaching every round is
computed exactly rather than estimated from simulations. Ratings are
held at today's values through the bracket — at most four games, which
is too few for in-bracket rating drift to move a number that is quoted
to the nearest point.

Once the official bracket is being played, its results are honoured: a
game already decided is a certainty rather than a probability, so every
later number is conditional on what has actually happened.
"""

from __future__ import annotations

import json
from pathlib import Path

from CFB.model.elo import INDEPENDENT, expected_score

RANKINGS_FILE = Path(__file__).resolve().parent.parent / "data" / "cfp_rankings.json"

FIELD_SIZE = 12
AUTO_BIDS = 5               # highest-ranked conference champions
BYES = 4
POWER_CONFERENCES = ("SEC", "Big Ten", "Big 12", "ACC")
# First-round pairings (higher seed hosts on campus) and the bye seed
# each winner meets, in bracket order: the first two quarterfinals feed
# one semifinal, the last two the other.
QUARTERFINALS = ((1, (8, 9)), (4, (5, 12)), (2, (7, 10)), (3, (6, 11)))
# How many sides just outside the field to name.
FIRST_OUT = 4


def load_rankings(path: Path = RANKINGS_FILE) -> dict | None:
    """The committee ranking on file, or None when there is none."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def projected_champions(futures_teams: list[dict]) -> dict[str, dict]:
    """Conference -> the side most likely to win it, with that likelihood.

    Read from the season simulation, so a title game already played comes
    through as 1.0 and one still to play as whatever the sim makes it.
    Independents have no title and no entry.
    """
    out: dict[str, dict] = {}
    for t in futures_teams:
        p = t.get("p_conf_title")
        conf = t.get("conference")
        if p is None or not conf or conf == INDEPENDENT:
            continue
        if conf not in out or p > out[conf]["p"]:
            out[conf] = {"team": t["team"], "p": float(p)}
    return out


def committee_field(rankings: dict, champions: dict[str, dict],
                    elo: dict[str, float]) -> tuple[list[dict], list[str], list[str]]:
    """The field the committee ranking implies: (twelve entries in seed
    order, first sides out, problems).

    Every team is placed on one ladder — the top 25 in order, then any
    conference champion outside it (in the committee's stated order where
    it gave one, by Elo otherwise). The five champions highest on that
    ladder take the automatic bids, the best seven of everyone else the
    at-large ones, and the twelve are seeded by ladder position.
    """
    problems = [f"{t} is in the committee ranking but not on the FBS board"
                for t in rankings["top25"] if t not in elo]
    ranked = [t for t in rankings["top25"] if t in elo]
    rank_of = {t: i + 1 for i, t in enumerate(ranked)}

    champ_of = {c["team"]: conf for conf, c in champions.items()}
    stated = [t for t in rankings.get("unranked_champion_order", [])
              if t in champ_of and t not in rank_of]
    others = sorted((t for t in champ_of if t not in rank_of and t not in stated),
                    key=lambda t: -elo.get(t, 0.0))
    ladder = ranked + stated + others
    pos = {t: i for i, t in enumerate(ladder)}

    auto = [t for t in ladder if t in champ_of][:AUTO_BIDS]
    at_large = [t for t in ladder if t not in auto][:FIELD_SIZE - len(auto)]
    field = sorted(auto + at_large, key=lambda t: pos[t])
    out_side = [t for t in ladder if t not in field and t in rank_of][:FIRST_OUT]
    entries = [{
        "team": t,
        "bid": "auto" if t in auto else "at_large",
        "committee_rank": rank_of.get(t),
    } for t in field]
    return entries, out_side, problems


def announced_field(rankings: dict, champions: dict[str, dict],
                    elo: dict[str, float]) -> tuple[list[dict], list[str], list[str]]:
    """The field exactly as the committee announced it (`rankings["field"]`,
    twelve names in seed order): (entries, first sides out, problems).

    Nothing is derived here except the labels. The seeds are the
    committee's; a side is marked as an automatic bid when the selection
    rule gives it one, or when it is a conference champion the rule did
    not expect to see in the field.
    """
    names = list(rankings["field"])
    ruled, _, problems = committee_field(rankings, champions, elo)
    problems += [f"{t} is in the announced field but not on the FBS board"
                 for t in names if t not in elo]
    if len(names) != FIELD_SIZE or len(set(names)) != FIELD_SIZE:
        problems.append(f"the announced field must be {FIELD_SIZE} different sides")
    if problems:
        return [], [], problems
    bid = {e["team"]: e["bid"] for e in ruled}
    champs = {c["team"] for c in champions.values()}
    ranked = [t for t in rankings["top25"] if t in elo]
    rank_of = {t: i + 1 for i, t in enumerate(ranked)}
    entries = [{
        "team": t,
        "bid": bid.get(t, "auto" if t in champs else "at_large"),
        "committee_rank": rank_of.get(t),
    } for t in names]
    first_out = [t for t in ranked if t not in names][:FIRST_OUT]
    return entries, first_out, problems


def elo_field(champions: dict[str, dict], elo: dict[str, float],
              conference: dict[str, str]) -> tuple[list[dict], list[str]]:
    """The field this model's ratings pick: (twelve entries in seed
    order, first sides out).

    The top twelve by Elo, with five protected places: the champion of
    each power conference, and the highest-rated team from a conference
    outside those four (independents are not a conference, so Notre Dame
    is at-large here like everywhere else). A protected side outside the
    top twelve takes the place of the lowest-rated side with no
    protection.
    """
    by_elo = sorted(elo, key=lambda t: -elo[t])
    protected: dict[str, str] = {}
    for conf in POWER_CONFERENCES:
        if conf in champions:
            protected[champions[conf]["team"]] = "power_champion"
    outside = [t for t in by_elo
               if conference.get(t) not in POWER_CONFERENCES
               and conference.get(t) != INDEPENDENT]
    if outside:
        protected.setdefault(outside[0], "top_non_power")

    field = list(protected)
    for t in by_elo:
        if len(field) >= FIELD_SIZE:
            break
        if t not in field:
            field.append(t)
    field.sort(key=lambda t: -elo[t])
    first_out = [t for t in by_elo if t not in field][:FIRST_OUT]
    natural = set(by_elo[:FIELD_SIZE])
    entries = [{
        "team": t,
        "bid": protected.get(t, "at_large"),
        # In on the protection alone: would not be in a plain top twelve.
        "protected_in": t in protected and t not in natural,
    } for t in field]
    return entries, first_out


def _game_between(results: list[dict], left: set[str], right: set[str]) -> dict | None:
    """The played game between a side from `left` and one from `right`,
    as {winner, loser, winner_points, loser_points, date}, or None. Two
    sides meet at most once in a bracket, so the first hit is the game."""
    for g in results:
        home, away = g["home"], g["away"]
        if (home in left and away in right) or (home in right and away in left):
            home_won = g["home_points"] > g["away_points"]
            return {
                "winner": home if home_won else away,
                "loser": away if home_won else home,
                "winner_points": int(max(g["home_points"], g["away_points"])),
                "loser_points": int(min(g["home_points"], g["away_points"])),
                "date": g.get("date"),
            }
    return None


def bracket_odds(seeds: list[str], elo: dict[str, float],
                 home_advantage: float, results: list[dict] | None = None) -> dict:
    """Exact round-by-round odds for twelve sides in seed order.

    Returns the first-round games with the host's win probability and,
    per side, the chance of reaching the quarterfinal, the semifinal and
    the final and of winning it.

    `results` are playoff games already played between sides in this
    field ({home, away, home_points, away_points, date}). Each one
    replaces its Elo probability with what happened, and comes back under
    `games` in the round it belongs to.
    """
    if len(seeds) != FIELD_SIZE:
        raise ValueError(f"a playoff field is {FIELD_SIZE} sides, got {len(seeds)}")
    in_field = set(seeds)
    results = [g for g in (results or [])
               if g["home"] in in_field and g["away"] in in_field
               and g["home_points"] != g["away_points"]]
    won = {}
    for g in results:
        home_won = g["home_points"] > g["away_points"]
        won[frozenset((g["home"], g["away"]))] = g["home"] if home_won else g["away"]

    def beats(a: str, b: str, a_hosts: bool = False) -> float:
        winner = won.get(frozenset((a, b)))
        if winner is not None:
            return 1.0 if winner == a else 0.0
        return expected_score(elo[a] + (home_advantage if a_hosts else 0.0), elo[b])

    def meet(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
        """Who comes out of a neutral-site game between two sets of
        possible entrants, each given as side -> chance of being there."""
        out = {}
        for a, pa in left.items():
            out[a] = pa * sum(pb * beats(a, b) for b, pb in right.items())
        for b, pb in right.items():
            out[b] = pb * sum(pa * beats(b, a) for a, pa in left.items())
        return out

    first_round, quarter_winners, quarter_games = [], [], []
    reach_qf = {seeds[s - 1]: 1.0 for s in range(1, BYES + 1)}
    for bye, (high, low) in QUARTERFINALS:
        host, visitor = seeds[high - 1], seeds[low - 1]
        p = beats(host, visitor, a_hosts=True)
        first_round.append({
            "high_seed": high, "high": host, "low_seed": low, "low": visitor,
            "p_high": round(p, 4), "winner_meets_seed": bye,
            "result": _game_between(results, {host}, {visitor}),
        })
        entrants = {host: p, visitor: 1.0 - p}
        reach_qf.update(entrants)
        quarter_winners.append(meet({seeds[bye - 1]: 1.0}, entrants))
        quarter_games.append(_game_between(results, {seeds[bye - 1]}, {host, visitor}))

    reach_sf = {t: p for q in quarter_winners for t, p in q.items()}
    semis = [meet(quarter_winners[0], quarter_winners[1]),
             meet(quarter_winners[2], quarter_winners[3])]
    reach_final = {t: p for s in semis for t, p in s.items()}
    title = meet(semis[0], semis[1])

    teams = [{
        "team": t, "seed": i + 1,
        "p_quarterfinal": round(reach_qf[t], 4),
        "p_semifinal": round(reach_sf[t], 4),
        "p_final": round(reach_final[t], 4),
        "p_title": round(title[t], 4),
    } for i, t in enumerate(seeds)]
    # Results from the quarterfinals on, in bracket order; None where the
    # game has not been played.
    pods = [set(q) for q in quarter_winners]
    games = {
        "quarterfinals": quarter_games,
        "semifinals": [_game_between(results, pods[0], pods[1]),
                       _game_between(results, pods[2], pods[3])],
        "final": _game_between(results, pods[0] | pods[1], pods[2] | pods[3]),
    }
    return {"first_round": first_round, "teams": teams, "games": games}


def _bracket(kind: str, entries: list[dict], first_out: list[str],
             champions: dict[str, dict], board: dict[str, dict],
             elo: dict[str, float], home_advantage: float,
             results: list[dict] | None = None) -> dict:
    champ_of = {c["team"]: (conf, c["p"]) for conf, c in champions.items()}
    seeds = [e["team"] for e in entries]
    odds = bracket_odds(seeds, elo, home_advantage, results)
    by_team = {t["team"]: t for t in odds["teams"]}
    field = []
    for seed, e in enumerate(entries, start=1):
        t = e["team"]
        row = board.get(t, {})
        conf, p_champ = champ_of.get(t, (None, None))
        field.append({
            "seed": seed,
            **e,
            "conference": row.get("conference"),
            "elo": round(elo[t], 1),
            "elo_rank": row.get("rank"),
            "wins": row.get("wins"),
            "losses": row.get("losses"),
            # Set when this side is the projected champion of its
            # conference; p is how likely the season sim makes that.
            "champion_of": conf,
            "p_champion": None if p_champ is None else round(p_champ, 4),
            **{k: by_team[t][k] for k in ("p_quarterfinal", "p_semifinal",
                                          "p_final", "p_title")},
        })
    favourite = max(field, key=lambda f: f["p_title"])
    return {
        "kind": kind,
        "field": field,
        "first_round": odds["first_round"],
        "games": odds["games"],
        "first_out": [{"team": t, "elo_rank": board.get(t, {}).get("rank"),
                       "elo": round(elo[t], 1)} for t in first_out],
        "favourite": {"team": favourite["team"], "p_title": favourite["p_title"]},
    }


def build(ratings: list[dict], futures: dict | None, home_advantage: float,
          rankings: dict | None = None, season: int | None = None,
          results: list[dict] | None = None, champions: dict[str, dict] | None = None) -> dict | None:
    """The `playoff` block of the site JSON, or None when there is nothing
    to take the conference champions from.

    `ratings` is the exported FBS board (`export_site.ratings_payload`);
    `futures` is `simulate.simulate_season`'s output; `results` is this
    season's played games ({home, away, home_points, away_points, date}),
    of which only those after the announcement of an official field count.
    `champions` (conference -> {"team", "p"}) replaces the simulation as
    the source of the conference champions: once the title games have
    been played there is no season left to simulate, and the champions
    are simply who won (`simulate.decided_champions`).
    """
    if len(ratings) < FIELD_SIZE:
        return None
    if champions is None:
        if not futures or not futures.get("teams"):
            return None
        champions = projected_champions(futures["teams"])
    board = {r["team"]: r for r in ratings}
    elo = {r["team"]: float(r["elo"]) for r in ratings}
    conference = {r["team"]: r.get("conference") for r in ratings}

    brackets = {}
    problems: list[str] = []
    committee = None
    schedule = None
    if rankings and (season is None or rankings.get("season") == season):
        # An announced field is the bracket; without one it is read off
        # the ranking by the selection rule.
        official = bool(rankings.get("field"))
        pick = announced_field if official else committee_field
        entries, first_out, problems = pick(rankings, champions, elo)
        if len(entries) == FIELD_SIZE and not problems:
            # Only playoff games count: field sides also met in the
            # regular season, before the bracket was announced.
            release = str(rankings.get("release") or "")
            played = [g for g in (results or [])
                      if official and release and str(g.get("date") or "") > release]
            brackets["committee"] = _bracket(
                "committee", entries, first_out, champions, board, elo,
                home_advantage, played)
            schedule = rankings.get("schedule") if official else None
        committee = {k: rankings.get(k) for k in ("release", "label", "source")}
        committee["official"] = official

    entries, first_out = elo_field(champions, elo, conference)
    brackets["elo"] = _bracket("elo", entries, first_out, champions, board,
                               elo, home_advantage)
    return {
        "format": {
            "field": FIELD_SIZE,
            "auto_bids": AUTO_BIDS,
            "byes": BYES,
            "first_round": "seeds 5-8 host seeds 9-12 on campus",
            "later_rounds": "neutral site",
            "method": "exact, from current Elo",
        },
        # The committee ranking the first bracket is built on; None when
        # there is no ranking on file for this season.
        "committee_ranking": committee,
        # Dates and sites of the official bracket's games, entered with
        # the field; None until the committee has announced one.
        "schedule": schedule,
        "problems": problems,
        "champions": {conf: {"team": c["team"], "p": round(c["p"], 4),
                             "decided": c["p"] >= 1.0}
                      for conf, c in sorted(champions.items())},
        "brackets": brackets,
    }

"""
MLS season structure: conference alignment, the shape of a regular season,
and the rest-of-season fixture list reconstructed from the results log.

Why this module exists at all
-----------------------------
Every other league in `soccer/clubs/` gets its remaining fixtures for free:
openfootball publishes the whole season up front, so `results.csv` already
carries unplayed rows with blank scores and `daily/simulate.py` just reads
them. MLS does not. Its upstream (philo92/mls-elo, see `fetch_mls.py`) is
an Elo-history log of *played* matches — there is no fixture list in it,
which is exactly why the rest-of-season Monte Carlo has always reported
"no_fixtures" for MLS.

The unusual thing about MLS is that most of the remaining schedule is
recoverable anyway, because the league's format pins it down:

- 30 clubs, 15 per conference, **no** promotion/relegation.
- 34 regular-season matches each: 17 home, 17 away.
- Every club plays each of its **14 conference rivals twice, once at
  home and once away** (28 matches). So an intra-conference fixture is
  remaining if and only if that *ordered* (home, away) pair has not been
  played yet — an exact reconstruction, no guessing.
- The other 6 are cross-conference, **3 at home and 3 away**, against 6
  different opponents out of the 15 in the other conference. Which six a
  club draws is a scheduling decision the results log does not reveal
  until the matches are played, so the remaining cross-conference
  fixtures are *not* individually recoverable — but each club's remaining
  count of them, split home and away, is (3 minus what it has played).

`remaining_fixtures()` returns both parts separately for that reason: the
intra-conference list is fact, the cross-conference part is a set of
per-club home/away quotas that the forecast fills by sampling a valid
pairing per simulation (`model/mls_forecast.py`). Sampling rather than
fixing one arbitrary pairing is the honest treatment — the identity of
those ~25 opponents is genuinely unknown, so it belongs in the sim's
variance rather than in a single made-up schedule.

Every invariant above is checked against the committed data by
`tests/test_mls_forecast.py`, and `verify_structure()` re-checks them at
runtime so a future expansion club (or a move to a 36-match season) fails
loudly here instead of quietly skewing the odds.

Playoff format
--------------
The bracket constants describe the format MLS has used since 2023 and
kept for 2025: 9 clubs per conference qualify, 8 v 9 is a single Wild
Card match at 8's home, Round One is a best-of-3 series with the higher
seed hosting games 1 and 3, and the Conference Semifinal, Conference
Final and MLS Cup are single matches hosted by the higher seed. Any
match level in this format that is drawn in regulation goes straight to
a shootout — Round One never plays extra time, and the single-elimination
rounds play extra time first, but either way no match is left drawn.

The playoffs as played
----------------------
`playoff_bracket()` reads the real bracket back out of the results log
once the table is final, so the forecast can keep what has happened and
simulate only what has not. The log gives it very little to go on — no
round labels, no seeds, and a drawn match's score with no shootout
result — so rounds are inferred from who is playing whom and shootouts
from who plays next; `SHOOTOUT_WINNERS` is the manual override for the
few days in which that is not yet knowable.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from itertools import product

import pandas as pd

LEAGUE_KEY = "mls"

# 2026 alignment. Verified against the committed 2024-26 results: every
# club in those seasons appears here, and the played-match counts split
# 28-intra / 6-inter per club exactly as the format says they should.
EAST = [
    "Atlanta United FC",
    "CF Montréal",
    "Charlotte FC",
    "Chicago Fire FC",
    "Columbus Crew",
    "D.C. United",
    "FC Cincinnati",
    "Inter Miami CF",
    "Nashville SC",
    "New England Revolution",
    "New York City FC",
    "New York Red Bulls",
    "Orlando City SC",
    "Philadelphia Union",
    "Toronto FC",
]
WEST = [
    "Austin FC",
    "Colorado Rapids",
    "FC Dallas",
    "Houston Dynamo FC",
    "LA Galaxy",
    "Los Angeles FC",
    "Minnesota United FC",
    "Portland Timbers",
    "Real Salt Lake",
    "San Diego FC",
    "San Jose Earthquakes",
    "Seattle Sounders FC",
    "Sporting Kansas City",
    "St. Louis City SC",
    "Vancouver Whitecaps FC",
]

CONFERENCE: dict[str, str] = {t: "East" for t in EAST}
CONFERENCE.update({t: "West" for t in WEST})

# Season shape, per club.
MATCHES_PER_CLUB = 34
INTRA_MATCHES = 28          # 14 conference rivals, home and away
INTER_MATCHES = 6           # 6 different cross-conference opponents
INTER_HOME = 3              # of which 3 at home, 3 away
INTER_AWAY = 3

# Playoff format (see module docstring).
PLAYOFF_SPOTS = 9           # per conference
WILD_CARD_SEEDS = (8, 9)    # single match at the 8 seed's home
ROUND_ONE_WINS = 2          # best-of-3: first to 2 wins
ROUND_ONE_HOSTS = (True, False, True)  # higher seed hosts games 1 and 3

# Bracket shape within a conference, as (higher seed, lower seed) Round One
# pairings in bracket order: the first two feed one Conference Semifinal,
# the last two the other. The 8 in "1 v 8" is whoever survives 8 v 9.
ROUND_ONE_PAIRS = ((1, 8), (4, 5), (2, 7), (3, 6))
# Round names in the order a club meets them, and where each of a
# conference's eight ties sits in `PlayoffBracket.ties[conference]`.
PLAYOFF_ROUNDS = ("wild_card", "round_one", "conf_semi", "conf_final", "cup")
TIE_WILD_CARD = 0
TIE_ROUND_ONE = 1           # ..4, in ROUND_ONE_PAIRS order
TIE_CONF_SEMI = 5           # ..6
TIE_CONF_FINAL = 7
TIES_PER_CONFERENCE = 8

# Shootout winners the results log cannot supply, keyed by
# (date, home, away). The log records a playoff match's score and nothing
# about penalties; `playoff_bracket` recovers the winner from who plays
# next, which leaves a gap of a few days after a drawn match in which it
# is honestly unknown — and, for a drawn second game of a best-of-3, in
# which it is not even known whether a third will be played. An entry
# here closes that gap by hand. It is only ever needed until the next
# round is logged, and a wrong entry is caught there: it would contradict
# the side that actually played on and the bracket reports `unparsed`.
SHOOTOUT_WINNERS: dict[tuple[str, str, str], str] = {
    # 2026 Round One, game 2: 2-2, Dallas on penalties — series over 2-0.
    ("2026-11-29", "Portland Timbers", "FC Dallas"): "FC Dallas",
}

# Points for a win / draw. MLS shootout wins in Round One decide the
# *series*, not the table — the regular season has no shootouts.
WIN_POINTS = 3
DRAW_POINTS = 1


def conference(team: str) -> str:
    """East/West for a club, or "" for one this module has never heard of
    (an expansion side upstream added before the alignment here caught up).
    Callers that need a hard failure use `verify_structure`."""
    return CONFERENCE.get(team, "")


def season_results(results: pd.DataFrame, season: str) -> pd.DataFrame:
    """Played MLS rows for one season, score columns as ints.

    Upstream includes playoff matches in the same log as regular-season
    ones with nothing to tell them apart, so this filters them out
    structurally: a playoff match is always a repeat of an ordered
    (home, away) pair that the round robin already used, or a
    cross-conference pair beyond the 6 each club is scheduled, and it is
    always played after every club has reached 34 matches. Keeping only
    the first occurrence of each ordered pair, capped at the scheduled
    match count per club, leaves the regular season exactly.
    """
    sub = results[
        (results["league"] == LEAGUE_KEY)
        & (results["season"] == season)
        & results["home_score"].notna()
        & results["away_score"].notna()
    ].sort_values("date", kind="stable")

    seen: set[tuple[str, str]] = set()
    played = collections.Counter()
    keep = []
    for r in sub.itertuples():
        pair = (r.home_team, r.away_team)
        if pair in seen:
            continue  # a playoff rematch of a fixture already in the table
        if (played[r.home_team] >= MATCHES_PER_CLUB
                or played[r.away_team] >= MATCHES_PER_CLUB):
            continue  # both clubs' regular seasons are already complete
        seen.add(pair)
        played[r.home_team] += 1
        played[r.away_team] += 1
        keep.append(r.Index)

    out = sub.loc[keep].copy()
    out["home_score"] = out["home_score"].astype(int)
    out["away_score"] = out["away_score"].astype(int)
    return out


@dataclass(frozen=True)
class Standing:
    """One club's regular-season record. Ordered by the MLS tiebreakers."""

    team: str
    played: int
    points: int
    wins: int
    goals_for: int
    goals_against: int

    @property
    def goal_diff(self) -> int:
        return self.goals_for - self.goals_against

    def sort_key(self) -> tuple:
        """MLS's published order: points, then wins, then goal difference,
        then goals for. Descending on all four, so negate for a plain
        ascending sort. The tiebreakers below goals for (disciplinary
        points, then away/home goal splits, then a draw of lots) are not
        modeled — the forecast breaks a four-way tie at random instead."""
        return (-self.points, -self.wins, -self.goal_diff, -self.goals_for)


def standings(results: pd.DataFrame, season: str) -> dict[str, Standing]:
    """Regular-season table as of the last played match."""
    rec = {
        t: {"played": 0, "points": 0, "wins": 0, "gf": 0, "ga": 0}
        for t in CONFERENCE
    }
    for r in season_results(results, season).itertuples():
        hs, as_ = int(r.home_score), int(r.away_score)
        for team, gf, ga in ((r.home_team, hs, as_), (r.away_team, as_, hs)):
            d = rec.setdefault(
                team, {"played": 0, "points": 0, "wins": 0, "gf": 0, "ga": 0})
            d["played"] += 1
            d["gf"] += gf
            d["ga"] += ga
            if gf > ga:
                d["points"] += WIN_POINTS
                d["wins"] += 1
            elif gf == ga:
                d["points"] += DRAW_POINTS
    return {
        t: Standing(t, d["played"], d["points"], d["wins"], d["gf"], d["ga"])
        for t, d in rec.items()
    }


def playoff_results(results: pd.DataFrame, season: str) -> pd.DataFrame:
    """Played MLS rows for one season that are *not* regular-season
    matches — the complement of `season_results`, in date order.

    Once every club is on MATCHES_PER_CLUB these are exactly the playoff
    matches. The log records a playoff match's score after regulation (and
    extra time, where the round plays it) and nothing about a shootout, so
    a drawn row here has a winner the row itself does not name; see
    `playoff_bracket` for how that is recovered.
    """
    sub = results[
        (results["league"] == LEAGUE_KEY)
        & (results["season"] == season)
        & results["home_score"].notna()
        & results["away_score"].notna()
    ].sort_values("date", kind="stable")
    reg = season_results(results, season)
    out = sub.loc[~sub.index.isin(reg.index)].copy()
    out["home_score"] = out["home_score"].astype(int)
    out["away_score"] = out["away_score"].astype(int)
    return out


@dataclass(frozen=True)
class RemainingSchedule:
    """What is left of a regular season.

    `intra` is exact — every ordered same-conference pair the round robin
    still owes. `inter_home` / `inter_away` are per-club counts of
    cross-conference matches left to play at home and away; which
    opponents they land against is not knowable from the results log, so
    the forecast samples a pairing consistent with these counts per
    simulation.
    """

    season: str
    intra: list[tuple[str, str]]
    inter_home: dict[str, int]
    inter_away: dict[str, int]
    played_inter: set[frozenset[str]]

    @property
    def inter_count(self) -> int:
        return sum(self.inter_home.values())

    def __len__(self) -> int:
        return len(self.intra) + self.inter_count


def remaining_fixtures(results: pd.DataFrame, season: str) -> RemainingSchedule:
    """Reconstruct the rest of a regular season from the played matches."""
    played = season_results(results, season)
    intra_played: set[tuple[str, str]] = set()
    inter_home = collections.Counter()
    inter_away = collections.Counter()
    played_inter: set[frozenset[str]] = set()
    for r in played.itertuples():
        h, a = r.home_team, r.away_team
        if conference(h) and conference(h) == conference(a):
            intra_played.add((h, a))
        else:
            inter_home[h] += 1
            inter_away[a] += 1
            played_inter.add(frozenset((h, a)))

    intra = [
        (h, a)
        for group in (EAST, WEST)
        for h in group
        for a in group
        if h != a and (h, a) not in intra_played
    ]
    return RemainingSchedule(
        season=season,
        intra=sorted(intra),
        inter_home={t: INTER_HOME - inter_home[t] for t in CONFERENCE},
        inter_away={t: INTER_AWAY - inter_away[t] for t in CONFERENCE},
        played_inter=played_inter,
    )


def verify_structure(results: pd.DataFrame, season: str) -> list[str]:
    """Check the reconstruction against the format. Returns a list of
    problems — empty means the season fits the shape this module assumes,
    and the remaining fixtures are therefore trustworthy.

    Run before publishing odds. A non-empty result means MLS changed
    something (an expansion club, a 36-match season, an unbalanced
    conference) and the constants above need updating; it does not mean
    the data is corrupt.
    """
    problems = []
    played = season_results(results, season)
    seen = set(played["home_team"]) | set(played["away_team"])
    unknown = sorted(seen - set(CONFERENCE))
    if unknown:
        problems.append(f"clubs missing from the conference map: {unknown}")
        return problems
    if len(EAST) != len(WEST):
        problems.append(f"conferences uneven: {len(EAST)} East, {len(WEST)} West")

    rem = remaining_fixtures(results, season)
    gp = collections.Counter()
    for r in played.itertuples():
        gp[r.home_team] += 1
        gp[r.away_team] += 1

    home_left = collections.Counter(h for h, _ in rem.intra)
    away_left = collections.Counter(a for _, a in rem.intra)
    for t in CONFERENCE:
        for label, n in (("inter home", rem.inter_home[t]),
                         ("inter away", rem.inter_away[t])):
            if n < 0:
                problems.append(f"{t}: {label} remaining is {n} (over the scheduled {INTER_HOME})")
        total = (gp[t] + home_left[t] + away_left[t]
                 + rem.inter_home[t] + rem.inter_away[t])
        if total != MATCHES_PER_CLUB:
            problems.append(
                f"{t}: played {gp[t]} + remaining lands on {total} matches, "
                f"not {MATCHES_PER_CLUB}")

    # The two conferences' cross-conference quotas have to clear against
    # each other, or no valid pairing of the remaining inter fixtures
    # exists at all.
    for host, guest, label in ((EAST, WEST, "East-home"), (WEST, EAST, "West-home")):
        h = sum(rem.inter_home[t] for t in host)
        a = sum(rem.inter_away[t] for t in guest)
        if h != a:
            problems.append(
                f"{label} cross-conference quotas do not balance: {h} vs {a}")
    return problems


# --------------------------------------------------------------------------
# The playoff bracket as actually played
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PlayoffGame:
    """One played playoff match, as the results log carries it."""

    date: str
    home: str
    away: str
    home_score: int
    away_score: int

    @property
    def drawn(self) -> bool:
        return self.home_score == self.away_score

    @property
    def winner(self) -> str | None:
        """The side ahead on the logged score. A match level on that
        score went to a shootout the log does not record: its winner is
        None unless `SHOOTOUT_WINNERS` names one."""
        if self.drawn:
            named = SHOOTOUT_WINNERS.get((self.date, self.home, self.away))
            return named if named in (self.home, self.away) else None
        return self.home if self.home_score > self.away_score else self.away


@dataclass
class PlayoffTie:
    """One tie in the bracket: a single match, or Round One's best-of-3.

    `high` / `low` are the participants once both are known (`high` is
    the better seed and hosts a single match, or games 1 and 3 of a
    series). `winner` is set once the tie is decided *and* the log is
    enough to say for whom.

    `scenarios` is only used by an undecided best-of-3 that has been
    started: each entry is (probability, high wins, low wins) for one way
    the games so far can have gone. With every game decisive there is one
    scenario; a drawn game whose shootout the log cannot resolve leaves
    two, weighted by the shootout odds.
    """

    round: str
    slot: int
    high: str | None = None
    low: str | None = None
    games: list[PlayoffGame] = field(default_factory=list)
    winner: str | None = None
    scenarios: list[tuple[float, int, int]] = field(default_factory=list)

    @property
    def best_of_three(self) -> bool:
        return self.round == "round_one"

    @property
    def series(self) -> tuple[int, int] | None:
        """(high wins, low wins) when the games so far admit one reading."""
        if not self.best_of_three or len(self.scenarios) != 1:
            return None
        return self.scenarios[0][1], self.scenarios[0][2]


@dataclass
class PlayoffBracket:
    """A season's playoffs so far.

    `status` is one of:

    - ``regular_season`` — matches are still owed, so there is no bracket.
    - ``not_started`` — the table is final, no playoff match is logged.
    - ``in_progress`` / ``complete`` — parsed cleanly.
    - ``unparsed`` — the logged matches do not fit the bracket the final
      table implies (`problems` says how). The usual cause would be a
      seed decided by a tiebreaker this module does not carry.
    """

    season: str
    status: str
    seeds: dict[str, list[str]] = field(default_factory=dict)
    ties: dict[str, list[PlayoffTie]] = field(default_factory=dict)
    cup: PlayoffTie | None = None
    problems: list[str] = field(default_factory=list)
    matches: int = 0

    @property
    def usable(self) -> bool:
        """True when the forecast can condition on this bracket."""
        return self.status in ("not_started", "in_progress", "complete")

    @property
    def champion(self) -> str | None:
        return self.cup.winner if self.cup is not None else None

    def all_ties(self) -> list[PlayoffTie]:
        out = [t for conf in ("East", "West") for t in self.ties.get(conf, [])]
        return out + ([self.cup] if self.cup is not None else [])

    def eliminated(self) -> set[str]:
        """Clubs that have lost a decided tie."""
        out = set()
        for tie in self.all_ties():
            if tie.winner:
                out |= {t for t in (tie.high, tie.low) if t} - {tie.winner}
        return out


def _series_scenarios(tie: PlayoffTie, advanced: str | None,
                      shootout_home_edge: float) -> list[tuple[float, int, int]]:
    """Every reading of a best-of-3's games so far that the log allows.

    A decisive game has one winner. A drawn one was settled on penalties
    the log does not record, so both winners are tried and a reading is
    kept only if it is consistent with what else is known: the series
    cannot have been clinched before its last logged game (a game 3 means
    the first two split), and if one side is known to have advanced it
    must be the one that clinched.
    """
    options = []
    for g in tie.games:
        if g.winner is not None:
            options.append([(g.winner, 1.0)])
        else:
            options.append([(g.home, shootout_home_edge),
                            (g.away, 1.0 - shootout_home_edge)])
    kept = []
    for combo in product(*options):
        wins = {tie.high: 0, tie.low: 0}
        weight, early = 1.0, False
        for i, (winner, p) in enumerate(combo):
            if ROUND_ONE_WINS in wins.values():
                early = True  # a game was played after the series ended
                break
            wins[winner] += 1
            weight *= p
        if early or weight <= 0:
            continue
        if advanced is not None and wins[advanced] != ROUND_ONE_WINS:
            continue
        kept.append((weight, wins[tie.high], wins[tie.low]))
    total = sum(w for w, _, _ in kept)
    merged: dict[tuple[int, int], float] = collections.defaultdict(float)
    for w, hw, lw in kept:
        merged[(hw, lw)] += w / total
    return [(p, hw, lw) for (hw, lw), p in sorted(merged.items())]


def playoff_bracket(results: pd.DataFrame, season: str,
                    shootout_home_edge: float = 0.5) -> PlayoffBracket:
    """Read the season's playoffs off the results log.

    The log has no round labels, no seeds and no shootout results, so all
    three are reconstructed from the format:

    - **Seeds** are the final table, top `PLAYOFF_SPOTS` per conference.
    - **Rounds** follow from who is playing. The bracket is a tree, so any
      two clubs can meet in exactly one round: 8 v 9 is the Wild Card, a
      `ROUND_ONE_PAIRS` pairing is Round One, two clubs from the same half
      meet in the Conference Semifinal, two from opposite halves in the
      Conference Final, and a cross-conference match is MLS Cup.
    - **Shootouts** are read off what happened next: whichever side shows
      up in a later round won, and a best-of-3 that reached a third game
      must have split the first two. Where nothing later has been played
      yet the winner is left open and the forecast treats it as the coin
      flip a shootout is. MLS Cup itself has no later round, so a final
      level on the logged score stays open until someone fixes the log.

    Anything that does not fit — a club outside the top nine, a decided
    tie whose loser plays on — is reported in `problems` and the bracket
    comes back ``unparsed`` rather than half-trusted.
    """
    if len(remaining_fixtures(results, season)) > 0:
        return PlayoffBracket(season, "regular_season")

    table = standings(results, season)
    seeds = {
        conf: [s.team for s in sorted((table[t] for t in members),
                                      key=lambda s: (*s.sort_key(), s.team))
               ][:PLAYOFF_SPOTS]
        for conf, members in (("East", EAST), ("West", WEST))
    }
    seed_of = {t: i + 1 for order in seeds.values() for i, t in enumerate(order)}
    lo, hi = WILD_CARD_SEEDS

    def round_one_slot(team: str) -> int:
        s = min(seed_of[team], lo)  # the Wild Card survivor plays as the 8
        return next(i for i, pair in enumerate(ROUND_ONE_PAIRS) if s in pair)

    ties = {}
    for conf, order in seeds.items():
        conf_ties = [PlayoffTie("wild_card", 0, order[lo - 1], order[hi - 1])]
        conf_ties += [PlayoffTie("round_one", i) for i in range(len(ROUND_ONE_PAIRS))]
        conf_ties += [PlayoffTie("conf_semi", i) for i in range(2)]
        conf_ties.append(PlayoffTie("conf_final", 0))
        ties[conf] = conf_ties
    cup = PlayoffTie("cup", 0)
    bracket = PlayoffBracket(season, "not_started", seeds, ties, cup)
    problems = bracket.problems

    # Pass 1: put every match in its tie, and note how deep each club got.
    depth: dict[str, int] = {}
    rows = playoff_results(results, season)
    bracket.matches = int(len(rows))
    for r in rows.itertuples():
        game = PlayoffGame(str(r.date), r.home_team, r.away_team,
                           int(r.home_score), int(r.away_score))
        outsiders = [t for t in (game.home, game.away) if t not in seed_of]
        if outsiders:
            problems.append(
                f"{game.date} {game.home} v {game.away}: {outsiders[0]} is "
                f"not in the top {PLAYOFF_SPOTS} of its conference")
            continue
        if conference(game.home) != conference(game.away):
            tie = cup
        else:
            conf_ties = ties[conference(game.home)]
            a, b = round_one_slot(game.home), round_one_slot(game.away)
            if {seed_of[game.home], seed_of[game.away]} == {lo, hi}:
                tie = conf_ties[TIE_WILD_CARD]
            elif a == b:
                tie = conf_ties[TIE_ROUND_ONE + a]
            elif a // 2 == b // 2:
                tie = conf_ties[TIE_CONF_SEMI + a // 2]
            else:
                tie = conf_ties[TIE_CONF_FINAL]
        tie.games.append(game)
        level = PLAYOFF_ROUNDS.index(tie.round)
        for t in (game.home, game.away):
            depth[t] = max(depth.get(t, -1), level)

    # Pass 2: settle each tie in round order, so a later tie's
    # participants are the winners of the ones that feed it.
    def settle(tie: PlayoffTie, label: str) -> None:
        if not tie.games:
            return
        teams = {tie.high, tie.low}
        if None in teams:
            problems.append(f"{label}: played before both sides were decided")
            return
        for g in tie.games:
            if {g.home, g.away} != teams:
                problems.append(
                    f"{label}: {g.date} {g.home} v {g.away} is not "
                    f"{tie.high} v {tie.low}")
                return
        level = PLAYOFF_ROUNDS.index(tie.round)
        beyond = [t for t in (tie.high, tie.low) if depth.get(t, -1) > level]
        if len(beyond) > 1:
            problems.append(f"{label}: both sides appear in a later round")
            return
        advanced = beyond[0] if beyond else None
        if tie.best_of_three:
            if len(tie.games) > len(ROUND_ONE_HOSTS):
                problems.append(f"{label}: {len(tie.games)} games in a best-of-3")
                return
            tie.scenarios = _series_scenarios(tie, advanced, shootout_home_edge)
            if not tie.scenarios:
                problems.append(f"{label}: the logged games cannot produce the "
                                f"side that advanced")
                return
            clinched = {tie.high if hw == ROUND_ONE_WINS
                        else tie.low if lw == ROUND_ONE_WINS else None
                        for _, hw, lw in tie.scenarios}
            if len(clinched) == 1:
                tie.winner = clinched.pop()
            return
        if len(tie.games) > 1:
            problems.append(f"{label}: {len(tie.games)} matches in a single tie")
            return
        decisive = tie.games[0].winner
        if advanced and decisive and advanced != decisive:
            problems.append(f"{label}: {decisive} won but {advanced} played on")
            return
        tie.winner = advanced or decisive

    def pair(tie: PlayoffTie, a: str | None, b: str | None, rank) -> None:
        """Set a tie's sides once both are known, better seed as `high`."""
        if a and b:
            tie.high, tie.low = sorted((a, b), key=rank)

    for conf, order in seeds.items():
        t = ties[conf]
        settle(t[TIE_WILD_CARD], f"{conf} Wild Card")
        # The survivor carries the 8 seed from here on, whichever of the
        # two it was, so everything below ranks it eighth.
        survivor = t[TIE_WILD_CARD].winner
        rank = lambda team: lo - 1 if team == survivor else seed_of[team] - 1
        for i, (h, l) in enumerate(ROUND_ONE_PAIRS):
            tie = t[TIE_ROUND_ONE + i]
            tie.high = order[h - 1]
            tie.low = survivor if l == lo else order[l - 1]
            settle(tie, f"{conf} Round One {h} v {l}")
        for i in range(2):
            tie = t[TIE_CONF_SEMI + i]
            pair(tie, t[TIE_ROUND_ONE + 2 * i].winner,
                 t[TIE_ROUND_ONE + 2 * i + 1].winner, rank)
            settle(tie, f"{conf} Conference Semifinal {i + 1}")
        pair(t[TIE_CONF_FINAL], t[TIE_CONF_SEMI].winner,
             t[TIE_CONF_SEMI + 1].winner, rank)
        settle(t[TIE_CONF_FINAL], f"{conf} Conference Final")

    # MLS Cup is hosted by the finalist with the better regular-season
    # record, across conferences.
    pair(cup, ties["East"][TIE_CONF_FINAL].winner,
         ties["West"][TIE_CONF_FINAL].winner,
         lambda team: (*table[team].sort_key(), team))
    settle(cup, "MLS Cup")

    if problems:
        bracket.status = "unparsed"
    elif cup.winner:
        bracket.status = "complete"
    elif bracket.matches:
        bracket.status = "in_progress"
    return bracket

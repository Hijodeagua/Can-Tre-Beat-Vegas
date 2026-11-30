"""
Champions League structure: the league-phase and knockout format, and
the mapping from the fixture source's club names onto this model's.

Format (since 2024-25)
----------------------
36 clubs in one table, eight matches each against eight different
opponents, four at home and four away. Positions 1-8 go straight to the
round of 16. Positions 9-24 play a two-legged knockout play-off, 9-16
seeded against 17-24, for the other eight places. 25-36 are out.

The knockout bracket is fixed by league position before a ball is
kicked, in pairs — the draw only decides which of a pair goes on which
side:

    play-off   9/10 v 23/24     winner meets 7/8
               11/12 v 21/22    winner meets 5/6
               13/14 v 19/20    winner meets 3/4
               15/16 v 17/18    winner meets 1/2

and from the round of 16 it is a seeded tree: the 1/2 tie's winner meets
the 7/8 tie's winner in the quarterfinal and the 3/4 tie's meets the
5/6 tie's, with each pair split across the two halves so 1 and 2 can
only meet in the final. Every tie is two legs on aggregate with no
away-goals rule (extra time, then penalties); the final is one match at
a neutral ground.

Club names
----------
The fixture list (`fetch_ucl.py`) uses Wikipedia's display names. A club
from one of the five tracked leagues maps onto its canonical name there
so it carries its league Elo into Europe; every other club maps onto the
name the UEFA results history (`uefa_results.csv`) knows it by, which is
where its rating is built from. Both tables are explicit: a name in
neither is reported by `resolve`, never guessed at.
"""

from __future__ import annotations

SEASON = "2026-27"

CLUBS = 36
MATCHES_PER_CLUB = 8
DIRECT_SPOTS = 8            # straight to the round of 16
PLAYOFF_SPOTS = 24          # 9-24 play off; below that is out
WIN_POINTS = 3
DRAW_POINTS = 1

# (seeded pair, unseeded pair, the top-8 pair the winner meets), as
# 1-based league positions, in bracket order: the first two paths meet
# in one quarterfinal pairing, the last two in the other.
PATHS = (
    ((1, 2), (15, 16), (17, 18)),
    ((7, 8), (9, 10), (23, 24)),
    ((3, 4), (13, 14), (19, 20)),
    ((5, 6), (11, 12), (21, 22)),
)

# Wikipedia display name -> (league key, canonical club name).
TRACKED: dict[str, tuple[str, str]] = {
    "Arsenal": ("epl", "Arsenal FC"),
    "Aston Villa": ("epl", "Aston Villa FC"),
    "Liverpool": ("epl", "Liverpool FC"),
    "Manchester City": ("epl", "Manchester City FC"),
    "Manchester United": ("epl", "Manchester United FC"),
    "Atlético Madrid": ("la_liga", "Club Atlético de Madrid"),
    "Barcelona": ("la_liga", "FC Barcelona"),
    "Real Betis": ("la_liga", "Real Betis Balompié"),
    "Real Madrid": ("la_liga", "Real Madrid CF"),
    "Villarreal": ("la_liga", "Villarreal CF"),
    "Bayern Munich": ("bundesliga", "FC Bayern München"),
    "Borussia Dortmund": ("bundesliga", "Borussia Dortmund"),
    "RB Leipzig": ("bundesliga", "RB Leipzig"),
    "VfB Stuttgart": ("bundesliga", "VfB Stuttgart"),
    "Como": ("serie_a", "Como 1907"),
    "Inter Milan": ("serie_a", "FC Internazionale Milano"),
    "Napoli": ("serie_a", "SSC Napoli"),
    "Roma": ("serie_a", "AS Roma"),
    "Lens": ("ligue_1", "Racing Club de Lens"),
    "Lille": ("ligue_1", "Lille OSC"),
    "Paris Saint-Germain": ("ligue_1", "Paris Saint-Germain FC"),
}

# Association codes whose clubs are in a tracked league: a club from one
# of these that is missing from TRACKED is an alias gap, not an outsider.
TRACKED_COUNTRIES = {"ENG": "epl", "ESP": "la_liga", "GER": "bundesliga",
                     "ITA": "serie_a", "FRA": "ligue_1"}

# Spellings the UEFA results history has used for a club outside the
# tracked leagues -> one name, so a club's rating is built from all of
# its history rather than from whichever spelling a season happened to
# use. Only clubs in this season's field need an entry; anyone else's
# variants just stay separate, which costs them nothing here.
OUTSIDER_ALIASES: dict[str, str] = {
    "Slavia Praha": "Slavia Prague", "SK Slavia Praha": "Slavia Prague",
    "AEK Athen": "AEK Athens",
    "Club Brugge KV": "Club Brugge",
    "FC Porto": "Porto",
    "Sporting Clube de Portugal": "Sporting CP",
    "Galatasaray SK": "Galatasaray",
    "FK Shakhtar Donetsk": "Shakhtar Donetsk",
    "PSV": "PSV Eindhoven",
    "Feyenoord Rotterdam": "Feyenoord",
    "FK Bodø/Glimt": "Bodø/Glimt",
    "ŠK Slovan Bratislava": "Slovan Bratislava",
}


def outsider_name(name: str) -> str:
    """One spelling per club outside the tracked leagues."""
    return OUTSIDER_ALIASES.get(name, name)


def resolve(name: str, country: str) -> tuple[str | None, str, str | None]:
    """(league key or None, model name, problem or None) for one club as
    the fixture list names it."""
    if name in TRACKED:
        league, canonical = TRACKED[name]
        return league, canonical, None
    if country in TRACKED_COUNTRIES:
        return None, name, (f"{name} ({country}) plays in a tracked league "
                            f"but has no entry in ucl.TRACKED")
    return None, outsider_name(name), None

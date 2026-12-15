"""
Raw martj42 tournament string -> Elo K tier for the women's model.

Every string in the dataset must be listed here. `tier_for()` raises on an
unknown string so a new upstream tournament can't silently fall into a
default bucket (tests/test_womens_elo.py checks the committed data).

Tiers follow FIFA's women's ranking weights (M = 4/3/2/1) with the
continental-finals and invitational splits from the build plan:

  world_cup     FIFA Women's World Cup finals                     60
  olympics      Olympic tournament (full senior teams)            60
  continental   Euro, Copa América, Asian Cup, WAFCON, CONCACAF W,
                OFC Nations Cup finals                              50
  finalissima   one-off continental champions match                 40
  qualifier     World Cup and Olympic qualifying                    40
  nations       continental qualifiers and Nations Leagues          30
  invitational  SheBelieves, Algarve, Arnold Clark, Pinatar, ...    20
  regional      sub-confederation and multi-sport events            20
  friendly      friendlies                                          10
  excluded      non-FIFA island/CONIFA events, dropped from Elo
"""

from typing import Dict

WORLD_CUP = {"FIFA World Cup"}
OLYMPICS = {"Olympic Games"}
CONTINENTAL = {
    "UEFA Euro",
    "Copa América",
    "AFC Asian Cup",
    "AFC Championship",          # Asian Cup's older name
    "Africa Cup of Nations",     # WAFCON
    "African Championship",      # WAFCON's older name
    "CONCACAF Championship",     # CONCACAF W Championship
    "CONCACAF Gold Cup",         # 2024 W Gold Cup
    "OFC Championship",
    "OFC Nations Cup",
}
FINALISSIMA = {"Finalissima"}
QUALIFIER = {
    "FIFA World Cup qualification",
    "Olympic qualification",
    "AFC Olympic Qualifying Tournament",
    "AFC Olympic qualification",
    "CAF Olympic Qualifying Tournament",
    "CONCACAF Olympic Qualifying Tournament",
    "CONCACAF Olympic Qualifying play-off",
    "CONCACAF Pre-Olympic Tournament",
    "OFC Olympic Qualifying Tournament",
    "UEFA Olympic Qualifying Tournament",
    "UEFA Olympic Qualifying play-off",
}
NATIONS = {
    "UEFA Euro qualification",
    "UEFA Nations League",
    "CONMEBOL Nations League",
    "AFC Asian Cup qualification",
    "African Championship qualification",
    "Africa Cup of Nations qualification",
    "CONCACAF Championship qualification",
    "CONCACAF Gold Cup qualification",
    "CONCACAF Olympic Qualifying Tournament qualification",
    "CONCACAF Pre-Olympic Tournament qualification",
    "OFC Nations Cup qualification",
    "EAFF E-1 Championship qualification",
}
INVITATIONAL = {
    "Algarve Cup", "Cyprus Cup", "SheBelieves Cup", "Arnold Clark Cup",
    "Tournoi de France", "Pinatar Cup", "Four Nations Tournament",
    "Tournament of Nations", "Turkish Women's Cup", "Istria Cup", "Aphrodite Cup",
    "U.S. Cup", "Mundialito", "Peace Queen Cup", "Australian Cup",
    "Yongchuan International Tournament", "Chunghua Cup",
    "FIFA Women's Invitation Tournament", "Pink Ladies Cup", "FIFA Series",
    "Cup of Nations", "International Tournament", "Matchworld Women's Cup",
    "MS&AD Cup", "Kirin Challenge Cup", "Women's Revelations Cup",
    "Valais Women's Cup", "VisitMalta Women's Trophy", "Malta International Tournament",
    "International Women's Championship", "CONCACAF Invitational Tournament",
    "FIFA Unites Women's Series", "Goodwill Games", "Armenia International Friendly Tournament",
    "Aisha Buhari Cup", "Caribbean Queen's Friendly Tournament", "Gold Cup India",
    "SAFF Women's Friendly Tournament", "MSG Prime Minister's Cup", "Slavic Cup",
    "Tri-Nation Cup", "Bangladesh Tri-Nations Cup", "Tri-Nations Series",
    "Three Nations Tournament", "Three Nations", "Tri-Nations Cup", "TAÏFF",
    # Unofficial pre-FIFA "World Cup" (1970-71) and "Euro" (1969-79) events.
    "World Cup", "Euro", "European Championship",
}
REGIONAL = {
    "COSAFA Championship", "AFF Championship", "AFF Women's Cup", "ASEAN Championship",
    "Asian Games", "Southeast Asian Games", "Pacific Games", "Pan American Games",
    "SAFF Championship", "WAFF Championship", "Baltic Cup", "CECAFA Championship",
    "Central American and Caribbean Games", "Central American Games",
    "WAFU Zone A Cup", "WAFU Zone B Cup", "Nordic Championship", "African Games",
    "EAFF E-1 Championship", "EAFF Championship", "EAFF East Asian Cup",
    "South Asian Games", "CAFA Championship", "Arab Championship", "Arab Cup",
    "UNIFFAC Cup", "Indian Ocean Island Games", "Windward Islands Tournament",
    "UNAF Tournament",
}
FRIENDLY = {"Friendly"}
EXCLUDED = {"Island Games", "Inter Games", "CONIFA World Cup"}

_TIERS = {
    "world_cup": WORLD_CUP,
    "olympics": OLYMPICS,
    "continental": CONTINENTAL,
    "finalissima": FINALISSIMA,
    "qualifier": QUALIFIER,
    "nations": NATIONS,
    "invitational": INVITATIONAL,
    "regional": REGIONAL,
    "friendly": FRIENDLY,
    "excluded": EXCLUDED,
}

TIER_OF: Dict[str, str] = {}
for _tier, _names in _TIERS.items():
    for _n in _names:
        if _n in TIER_OF:
            raise RuntimeError(f"{_n!r} is in two K tiers ({TIER_OF[_n]}, {_tier})")
        TIER_OF[_n] = _tier

# Tournaments whose matches are major finals: used to fit the goal model and
# to define backtest events.
MAJOR_FINALS = WORLD_CUP | OLYMPICS | CONTINENTAL


class UnmappedTournament(KeyError):
    pass


def tier_for(tournament: str) -> str:
    try:
        return TIER_OF[str(tournament)]
    except KeyError:
        raise UnmappedTournament(
            f"Tournament {tournament!r} has no K tier. Add it to soccer_women/model/k_tiers.py."
        ) from None


def unmapped(tournaments) -> list:
    return sorted({str(t) for t in tournaments} - set(TIER_OF))

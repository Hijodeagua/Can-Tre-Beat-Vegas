"""The thirty teams: abbreviation, conference and division."""

TEAMS = {
    "Atlanta Hawks": ("ATL", "East", "Southeast"), "Boston Celtics": ("BOS", "East", "Atlantic"),
    "Brooklyn Nets": ("BKN", "East", "Atlantic"), "Charlotte Hornets": ("CHA", "East", "Southeast"),
    "Chicago Bulls": ("CHI", "East", "Central"), "Cleveland Cavaliers": ("CLE", "East", "Central"),
    "Dallas Mavericks": ("DAL", "West", "Southwest"), "Denver Nuggets": ("DEN", "West", "Northwest"),
    "Detroit Pistons": ("DET", "East", "Central"), "Golden State Warriors": ("GSW", "West", "Pacific"),
    "Houston Rockets": ("HOU", "West", "Southwest"), "Indiana Pacers": ("IND", "East", "Central"),
    "LA Clippers": ("LAC", "West", "Pacific"), "Los Angeles Lakers": ("LAL", "West", "Pacific"),
    "Memphis Grizzlies": ("MEM", "West", "Southwest"), "Miami Heat": ("MIA", "East", "Southeast"),
    "Milwaukee Bucks": ("MIL", "East", "Central"), "Minnesota Timberwolves": ("MIN", "West", "Northwest"),
    "New Orleans Pelicans": ("NOP", "West", "Southwest"), "New York Knicks": ("NYK", "East", "Atlantic"),
    "Oklahoma City Thunder": ("OKC", "West", "Northwest"), "Orlando Magic": ("ORL", "East", "Southeast"),
    "Philadelphia 76ers": ("PHI", "East", "Atlantic"), "Phoenix Suns": ("PHX", "West", "Pacific"),
    "Portland Trail Blazers": ("POR", "West", "Northwest"), "Sacramento Kings": ("SAC", "West", "Pacific"),
    "San Antonio Spurs": ("SAS", "West", "Southwest"), "Toronto Raptors": ("TOR", "East", "Atlantic"),
    "Utah Jazz": ("UTA", "West", "Northwest"), "Washington Wizards": ("WAS", "East", "Southeast"),
}
NAMES = sorted(TEAMS)
ABBR = {t: v[0] for t, v in TEAMS.items()}
CONFERENCE = {t: v[1] for t, v in TEAMS.items()}
DIVISION = {t: v[2] for t, v in TEAMS.items()}


def abbr(team: str) -> str:
    return ABBR.get(team, team)

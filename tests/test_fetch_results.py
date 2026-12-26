"""Where fetch_results looks for openfootball's Football.TXT files."""

import pytest

from soccer.clubs.data.fetch_results import TXT_BASE, txt_url


@pytest.mark.parametrize("league,season,path", [
    ("epl", "2026-27", "england/master/2026-27/1-premierleague.txt"),
    ("ligue_1", "2026-27", "france/master/france/2026-27_fr1.txt"),
    ("ligue_2", "2027-28", "france/master/france/2027-28_fr2.txt"),
    # Older French seasons stay on the json layer: see FRANCE_TXT_FROM.
    ("ligue_1", "2025-26", "france/master/2025-26/1-ligue1.txt"),
])
def test_txt_url(league, season, path):
    assert txt_url(league, season) == f"{TXT_BASE}/{path}"

"""Pruebas del mapeo selección -> id de Transfermarkt."""
from predictor.data.tm_teams import TEAM_IDS, get_team_id


def test_known_teams():
    assert get_team_id("Brazil") == "3439"
    assert get_team_id("Argentina") == "3437"


def test_unknown_team_is_none():
    assert get_team_id("Nowhereland") is None


def test_mapping_is_comprehensive():
    assert len(TEAM_IDS) >= 48


def test_newly_added_major_teams():
    # Sudamérica
    assert get_team_id("Ecuador") == "5750"
    assert get_team_id("Paraguay") == "3581"
    # África
    assert get_team_id("Nigeria") == "3444"
    assert get_team_id("Ghana") == "3441"
    # Asia / CONCACAF / Oceanía
    assert get_team_id("Saudi Arabia") == "3807"
    assert get_team_id("Canada") == "3510"
    assert get_team_id("Australia") == "3433"
    # Europa
    assert get_team_id("Norway") == "3440"
    # Alias TM -> nombre dataset
    assert get_team_id("Turkey") == "3381"

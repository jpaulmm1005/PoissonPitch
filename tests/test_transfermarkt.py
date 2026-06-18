"""Pruebas del scraper de Transfermarkt (offline, usan un fixture HTML)."""
import os
import json

import pytest

from predictor.data import transfermarkt as tm

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "tm_brazil.html")


@pytest.fixture(scope="module")
def brazil_html():
    with open(FIXTURE, "r", encoding="utf-8") as f:
        return f.read()


def test_parse_market_value_millions():
    assert tm.parse_market_value("€105.00m") == pytest.approx(105_000_000)


def test_parse_market_value_thousands():
    assert tm.parse_market_value("€700k") == pytest.approx(700_000)


def test_parse_market_value_empty_and_dash():
    assert tm.parse_market_value("-") == 0.0
    assert tm.parse_market_value("") == 0.0
    assert tm.parse_market_value("€0") == 0.0
    assert tm.parse_market_value(None) == 0.0


def test_position_group_mapping():
    assert tm.position_group("Goalkeeper") == "GK"
    assert tm.position_group("Centre-Back") == "DEF"
    assert tm.position_group("Defensive Midfield") == "MID"
    assert tm.position_group("Centre-Forward") == "FWD"
    assert tm.position_group("Right Winger") == "FWD"
    assert tm.position_group("") == "MID"


def test_parse_squad_player_count(brazil_html):
    players = tm.parse_squad(brazil_html)
    assert len(players) >= 20


def test_parse_squad_has_all_position_groups(brazil_html):
    groups = {p.group for p in tm.parse_squad(brazil_html)}
    assert "GK" in groups
    assert "DEF" in groups
    assert "FWD" in groups


def test_parse_squad_names_non_empty(brazil_html):
    players = tm.parse_squad(brazil_html)
    assert all(isinstance(p.name, str) and p.name for p in players)


def test_parse_squad_values_non_negative_and_large(brazil_html):
    players = tm.parse_squad(brazil_html)
    assert all(p.value_eur >= 0 for p in players)
    assert max(p.value_eur for p in players) > 20_000_000


# ---------- _read_cache helper ----------

def test_read_cache_returns_list_for_valid_json(tmp_path):
    """_read_cache devuelve la lista cuando el JSON es válido."""
    data = [{"name": "Messi", "position": "FWD", "group": "FWD", "value_eur": 50_000_000}]
    cache_file = tmp_path / "valid.json"
    cache_file.write_text(json.dumps(data), encoding="utf-8")
    result = tm._read_cache(str(cache_file))
    assert result == data


def test_read_cache_returns_none_for_corrupt_json(tmp_path):
    """_read_cache devuelve None (no lanza) cuando el JSON está corrupto."""
    cache_file = tmp_path / "corrupt.json"
    cache_file.write_text("{not valid json!!!", encoding="utf-8")
    result = tm._read_cache(str(cache_file))
    assert result is None


def test_read_cache_returns_none_for_empty_file(tmp_path):
    """_read_cache devuelve None (no lanza) cuando el archivo está vacío."""
    cache_file = tmp_path / "empty.json"
    cache_file.write_text("", encoding="utf-8")
    result = tm._read_cache(str(cache_file))
    assert result is None


def test_read_cache_returns_none_for_missing_file(tmp_path):
    """_read_cache devuelve None (no lanza) cuando el archivo no existe."""
    missing = tmp_path / "nonexistent.json"
    result = tm._read_cache(str(missing))
    assert result is None

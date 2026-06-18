import numpy as np
from predictor.config import DEFAULT_CONFIG
from predictor.model import dixon_coles
from predictor.markets import markets


def _m():
    return dixon_coles.score_matrix(1.6, 1.0, DEFAULT_CONFIG)


def test_team_over_under_complementary():
    ou = markets.team_over_under(_m(), 1.5, "home")
    assert abs(ou["over"] + ou["under"] + ou["push"] - 1.0) < 1e-9
    # equipo más fuerte (home, lambda 1.6) supera más a menudo el 0.5 que el visitante (1.0)
    h = markets.team_over_under(_m(), 0.5, "home")["over"]
    a = markets.team_over_under(_m(), 0.5, "away")["over"]
    assert h > a


def test_team_over_under_push_on_integer_line():
    ou = markets.team_over_under(_m(), 1.0, "home")
    assert ou["push"] > 0
    assert abs(ou["over"] + ou["under"] + ou["push"] - 1.0) < 1e-9


def test_exact_total_goals_sums_to_one():
    e = markets.exact_total_goals(_m(), max_band=5)
    assert abs(sum(e.values()) - 1.0) < 1e-9
    assert set(e.keys()) == {"0","1","2","3","4","5+"}
    assert all(v >= 0 for v in e.values())


def test_odd_even_complementary():
    oe = markets.odd_even_goals(_m())
    assert abs(oe["even"] + oe["odd"] - 1.0) < 1e-9

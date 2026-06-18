import numpy as np
from predictor.config import DEFAULT_CONFIG
from predictor.model import dixon_coles
from predictor.markets import markets


def _matrix():
    return dixon_coles.score_matrix(1.6, 1.1, DEFAULT_CONFIG)


def test_1x2_sums_to_one():
    r = markets.result_1x2(_matrix())
    assert abs(r["home"] + r["draw"] + r["away"] - 1.0) < 1e-9
    assert r["home"] > r["away"]


def test_over_under_complementary():
    ou = markets.over_under(_matrix(), line=2.5)
    assert abs(ou["over"] + ou["under"] - 1.0) < 1e-9


def test_btts_complementary():
    b = markets.btts(_matrix())
    assert abs(b["yes"] + b["no"] - 1.0) < 1e-9


def test_double_chance_consistent():
    m = _matrix()
    r = markets.result_1x2(m)
    dc = markets.double_chance(m)
    assert abs(dc["1X"] - (r["home"] + r["draw"])) < 1e-9
    assert abs(dc["12"] - (r["home"] + r["away"])) < 1e-9


def test_correct_scores_sorted_and_formatted():
    cs = markets.top_correct_scores(_matrix(), top=3)
    assert len(cs) == 3
    probs = [p for _, p in cs]
    assert probs == sorted(probs, reverse=True)
    assert "-" in cs[0][0]


def test_expected_goals():
    eg = markets.expected_goals(_matrix())
    assert eg["home"] > eg["away"]
    assert abs(eg["total"] - (eg["home"] + eg["away"])) < 1e-9


def test_over_under_half_line_no_push():
    ou = markets.over_under(_matrix(), line=2.5)
    assert ou["push"] == 0.0
    assert abs(ou["over"] + ou["under"] + ou["push"] - 1.0) < 1e-9


def test_over_under_integer_line_has_push():
    ou = markets.over_under(_matrix(), line=2.0)
    assert ou["push"] > 0.0
    assert abs(ou["over"] + ou["under"] + ou["push"] - 1.0) < 1e-9

from predictor.markets import value


def test_positive_ev_is_value():
    # modelo 55%, cuota ofrecida 2.10 -> fair 1.818; 2.10 > 1.818 => valor
    r = value.value_bet(0.55, 2.10)
    assert r["is_value"] is True
    assert r["ev"] > 0
    assert abs(r["fair_odds"] - 1/0.55) < 1e-9
    assert 0 < r["kelly"] <= 1
    assert abs(r["half_kelly"] - r["kelly"]/2) < 1e-12


def test_negative_ev_no_value():
    # modelo 40%, cuota 2.00 -> fair 2.50; 2.00 < 2.50 => sin valor
    r = value.value_bet(0.40, 2.00)
    assert r["is_value"] is False
    assert r["ev"] < 0
    assert r["kelly"] == 0.0


def test_breakeven_is_not_value():
    # cuota == cuota justa => EV 0 => no es valor (estricto >0)
    r = value.value_bet(0.50, 2.00)
    assert abs(r["ev"]) < 1e-9
    assert r["is_value"] is False


def test_invalid_odds():
    r = value.value_bet(0.5, 1.0)
    assert r["is_value"] is False and r["kelly"] == 0.0

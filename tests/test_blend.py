from predictor.markets import blend


def test_implied_probs_demargins():
    # cuotas justas exactas: 2.0/4.0/4.0 -> overround 0, probs 0.5/0.25/0.25
    r = blend.implied_probs({"home": 2.0, "draw": 4.0, "away": 4.0})
    assert abs(r["overround"]) < 1e-9
    assert abs(r["probs"]["home"] - 0.5) < 1e-9
    assert abs(sum(r["probs"].values()) - 1.0) < 1e-9


def test_implied_probs_positive_overround():
    # cuotas con margen: implícitas suman > 1
    r = blend.implied_probs({"home": 1.9, "draw": 3.4, "away": 4.0})
    assert r["overround"] > 0
    assert abs(sum(r["probs"].values()) - 1.0) < 1e-9


def test_blend_alpha_extremes():
    model = {"home": 0.6, "draw": 0.25, "away": 0.15}
    market = {"home": 0.4, "draw": 0.3, "away": 0.3}
    only_model = blend.blend(model, market, 1.0)
    only_market = blend.blend(model, market, 0.0)
    assert abs(only_model["home"] - 0.6) < 1e-9
    assert abs(only_market["home"] - 0.4) < 1e-9
    mid = blend.blend(model, market, 0.5)
    assert 0.4 < mid["home"] < 0.6
    assert abs(sum(mid.values()) - 1.0) < 1e-9


def test_value_edges_sign():
    model = {"home": 0.55, "draw": 0.30, "away": 0.15}
    market = {"home": 0.42, "draw": 0.29, "away": 0.29}
    e = blend.value_edges(model, market)
    assert e["home"] > 0      # modelo ve más probable a home que el mercado
    assert e["away"] < 0      # modelo ve menos probable a away


def test_implied_probs_rejects_zero():
    import pytest
    with pytest.raises(ValueError):
        blend.implied_probs({"home": 0, "draw": 0, "away": 0})

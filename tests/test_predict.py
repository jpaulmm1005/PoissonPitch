from predictor.config import DEFAULT_CONFIG
from predictor.ratings.strength import fit_strength
from predictor import predict


def test_predict_includes_goal_markets(sample_results):
    model = fit_strength(sample_results, ref_date=sample_results["date"].max(), config=DEFAULT_CONFIG)
    rep = predict.predict_match(model, "Brazil", "Chile", host=None, ou_lines=[2.5], config=DEFAULT_CONFIG)
    assert "team_totals" in rep and "home" in rep["team_totals"] and "2.5" in rep["team_totals"]["home"]
    assert abs(sum(rep["exact_total"].values()) - 1.0) < 1e-9
    assert abs(rep["odd_even"]["odd"] + rep["odd_even"]["even"] - 1.0) < 1e-9


def test_predict_match_returns_all_markets(sample_results):
    model = fit_strength(sample_results, ref_date=sample_results["date"].max(), config=DEFAULT_CONFIG)
    rep = predict.predict_match(model, "Brazil", "Chile", host=None,
                                ou_lines=[1.5, 2.5], config=DEFAULT_CONFIG)

    assert rep["team_a"] == "Brazil" and rep["team_b"] == "Chile"
    assert abs(sum(rep["1x2"].values()) - 1.0) < 1e-9
    assert "2.5" in rep["over_under"]
    assert abs(rep["btts"]["yes"] + rep["btts"]["no"] - 1.0) < 1e-9
    assert len(rep["correct_scores"]) >= 1
    assert "fair" in rep["odds_1x2"] and "commercial" in rep["odds_1x2"]
    assert rep["expected_goals"]["home"] > rep["expected_goals"]["away"]

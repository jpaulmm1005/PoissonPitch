import math
from predictor.config import DEFAULT_CONFIG
from predictor.ratings.strength import fit_strength


def test_positive_adj_raises_own_lambda_lowers_opponent(sample_results):
    model = fit_strength(sample_results, ref_date=sample_results["date"].max(), config=DEFAULT_CONFIG)
    base_a, base_b = model.expected_goals("Brazil", "Chile", host=None)
    adj_a, adj_b = model.expected_goals("Brazil", "Chile", host=None, adj_a=0.3, adj_b=0.0)
    assert adj_a > base_a
    assert adj_b < base_b


def test_zero_adjustment_is_noop(sample_results):
    model = fit_strength(sample_results, ref_date=sample_results["date"].max(), config=DEFAULT_CONFIG)
    base = model.expected_goals("Brazil", "Chile", host=None)
    same = model.expected_goals("Brazil", "Chile", host=None, adj_a=0.0, adj_b=0.0)
    assert abs(base[0] - same[0]) < 1e-12 and abs(base[1] - same[1]) < 1e-12


def test_attack_multiplier_scales_only_own_team(sample_results):
    from predictor.ratings.strength import fit_strength
    model = fit_strength(sample_results, ref_date=sample_results["date"].max(), config=DEFAULT_CONFIG)
    base_a, base_b = model.expected_goals("Brazil", "Chile", host=None)
    lo_a, lo_b = model.expected_goals("Brazil", "Chile", host=None, attack_mult_a=0.5)
    assert abs(lo_a - base_a * 0.5) < 1e-9
    assert abs(lo_b - base_b) < 1e-9

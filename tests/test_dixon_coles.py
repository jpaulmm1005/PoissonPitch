import numpy as np
from predictor.config import DEFAULT_CONFIG
from predictor.model import dixon_coles


def test_matrix_sums_to_one():
    m = dixon_coles.score_matrix(1.5, 1.2, DEFAULT_CONFIG)
    assert abs(m.sum() - 1.0) < 1e-6
    assert m.shape == (DEFAULT_CONFIG.max_goals + 1, DEFAULT_CONFIG.max_goals + 1)


def test_higher_lambda_shifts_mass_up():
    low = dixon_coles.score_matrix(0.5, 0.5, DEFAULT_CONFIG)
    high = dixon_coles.score_matrix(2.5, 2.5, DEFAULT_CONFIG)
    assert low[0, 0] > high[0, 0]


def test_rho_adjusts_low_scores():
    import math
    rho = DEFAULT_CONFIG.dixon_coles_rho
    m = dixon_coles.score_matrix(1.3, 1.1, DEFAULT_CONFIG)
    indep_11 = (math.exp(-1.3) * 1.3) * (math.exp(-1.1) * 1.1)
    assert m[1, 1] != indep_11


def test_matrix_non_negative_extreme_lambda():
    m = dixon_coles.score_matrix(8.0, 8.0, DEFAULT_CONFIG)
    assert (m >= 0).all()
    assert abs(m.sum() - 1.0) < 1e-6

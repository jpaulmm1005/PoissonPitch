from predictor.config import DEFAULT_CONFIG, Config


def test_default_config_values():
    assert DEFAULT_CONFIG.half_life_years == 2.0
    assert DEFAULT_CONFIG.importance_weights["friendly"] == 0.5
    assert DEFAULT_CONFIG.replacement_factor == 0.5
    assert isinstance(DEFAULT_CONFIG, Config)

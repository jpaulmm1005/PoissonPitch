from predictor.config import DEFAULT_CONFIG
from predictor.ratings import squad_value as sv


def test_full_strength_is_neutral():
    vals = [100,90,80,70,60,50,40,30,20,10,5]
    r = sv.lineup_strength_delta(vals, vals, DEFAULT_CONFIG)
    assert abs(r["delta"]) < 1e-9 and abs(r["ratio"] - 1.0) < 1e-9


def test_weaker_lineup_negative_delta():
    squad = [100,90,80,70,60,50,40,30,20,10,5, 3,2,1]
    weak = [10,5,3,2,1, 50,40,30,20,10,5]  # mezcla más débil
    r = sv.lineup_strength_delta(squad, weak, DEFAULT_CONFIG)
    assert r["delta"] < 0 and r["ratio"] < 1.0


def test_clamp_respected():
    squad = [1000]*11
    tiny = [1]*11
    r = sv.lineup_strength_delta(squad, tiny, DEFAULT_CONFIG)
    assert r["delta"] >= -DEFAULT_CONFIG.lineup_delta_clamp

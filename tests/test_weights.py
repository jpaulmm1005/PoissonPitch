import pandas as pd
from predictor.config import DEFAULT_CONFIG
from predictor.ratings import weights


def test_importance_weight_matches_substring():
    assert weights.importance_weight("FIFA World Cup", DEFAULT_CONFIG) == 1.0
    assert weights.importance_weight("Friendly", DEFAULT_CONFIG) == 0.5
    assert weights.importance_weight("Some Unknown Cup", DEFAULT_CONFIG) == DEFAULT_CONFIG.default_importance


def test_recency_weight_decays():
    ref = pd.Timestamp("2026-06-01")
    recent = weights.recency_weight(pd.Timestamp("2026-06-01"), ref, DEFAULT_CONFIG)
    old = weights.recency_weight(pd.Timestamp("2024-06-01"), ref, DEFAULT_CONFIG)
    assert recent == 1.0
    assert abs(old - 0.5) < 0.01


def test_match_weights_combines_both():
    df = pd.DataFrame({
        "date": [pd.Timestamp("2026-06-01"), pd.Timestamp("2024-06-01")],
        "tournament": ["FIFA World Cup", "Friendly"],
    })
    ref = pd.Timestamp("2026-06-01")
    w = weights.match_weights(df, ref, DEFAULT_CONFIG)
    assert abs(w.iloc[0] - 1.0) < 1e-9
    assert abs(w.iloc[1] - 0.5 * 0.5) < 0.01


def test_bridge_weight_upweights_cross_confederation():
    import dataclasses
    import pandas as pd
    from predictor.config import DEFAULT_CONFIG
    from predictor.ratings import weights
    df = pd.DataFrame({
        "date": [pd.Timestamp("2026-06-01"), pd.Timestamp("2026-06-01")],
        "tournament": ["Friendly", "Friendly"],
        "home_team": ["Brazil", "Brazil"],     # Brazil-Peru = same confed (CONMEBOL)
        "away_team": ["Peru", "Senegal"],       # Brazil-Senegal = bridge (CONMEBOL vs CAF)
    })
    cfg = dataclasses.replace(DEFAULT_CONFIG, bridge_weight=3.0)
    w = weights.match_weights(df, pd.Timestamp("2026-06-01"), cfg)
    # bridge match (index 1) gets 3x the non-bridge (index 0); both same recency+importance
    assert abs(w.iloc[1] / w.iloc[0] - 3.0) < 1e-9


def test_bridge_weight_default_is_noop():
    import pandas as pd
    from predictor.config import DEFAULT_CONFIG
    from predictor.ratings import weights
    df = pd.DataFrame({
        "date": [pd.Timestamp("2026-06-01")], "tournament": ["Friendly"],
        "home_team": ["Brazil"], "away_team": ["Senegal"],
    })
    w = weights.match_weights(df, pd.Timestamp("2026-06-01"), DEFAULT_CONFIG)
    assert abs(w.iloc[0] - 0.5) < 1e-9  # recency 1.0 * importance(friendly) 0.5, no bridge factor

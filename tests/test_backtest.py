import numpy as np
import pytest
from predictor.validation import backtest


def test_log_loss_perfect_is_low():
    probs = [{"home": 0.98, "draw": 0.01, "away": 0.01}]
    outcomes = ["home"]
    assert backtest.log_loss(probs, outcomes) < 0.05


def test_log_loss_penalizes_wrong():
    probs = [{"home": 0.01, "draw": 0.01, "away": 0.98}]
    outcomes = ["home"]
    assert backtest.log_loss(probs, outcomes) > 2.0


def test_brier_score_range():
    probs = [{"home": 0.5, "draw": 0.3, "away": 0.2}]
    outcomes = ["home"]
    b = backtest.brier_score(probs, outcomes)
    assert 0.0 <= b <= 2.0


def test_actual_outcome_helper():
    assert backtest.actual_outcome(2, 1) == "home"
    assert backtest.actual_outcome(0, 0) == "draw"
    assert backtest.actual_outcome(1, 3) == "away"


def test_run_backtest_on_sample(sample_results):
    res = backtest.run_backtest(sample_results, cutoff_date="2022-06-12",
                                from_date="2022-06-12")
    assert "log_loss" in res and "brier" in res and "n" in res
    assert res["n"] >= 1


def test_run_backtest_rejects_leaky_window(sample_results):
    with pytest.raises(ValueError):
        backtest.run_backtest(sample_results, cutoff_date="2022-06-15", from_date="2022-06-01")


def _rolling_df():
    import pandas as pd
    rows = []
    teams = ["A", "B", "C", "D"]
    # one match per day for 200 days, varied scores
    base = pd.Timestamp("2025-01-01")
    for i in range(200):
        h = teams[i % 4]; a = teams[(i + 1) % 4]
        rows.append((base + pd.Timedelta(days=i), h, a, (i % 3), (i % 2),
                     "Friendly", "C", "X", True))
    cols = ["date", "home_team", "away_team", "home_score", "away_score",
            "tournament", "city", "country", "neutral"]
    df = pd.DataFrame(rows, columns=cols)
    return df


def test_rolling_backtest_runs_and_refits():
    df = _rolling_df()
    res = backtest.run_rolling_backtest(df, start_date="2025-04-01", end_date="2025-07-01",
                                        step_days=30, min_train_matches=10)
    assert res["n_fits"] >= 2          # varias ventanas reajustadas
    assert res["n"] >= 1
    assert res["log_loss"] == res["log_loss"]   # no es NaN
    assert 0.0 <= res["brier"] <= 2.0


def test_rolling_backtest_splits_bridge_and_within():
    import pandas as pd
    rows = []
    base = pd.Timestamp("2025-01-01")
    # within-CONMEBOL matches + bridge (CONMEBOL vs CAF) matches, 180 days
    pairs = [("Brazil","Argentina"), ("Peru","Chile"),      # within CONMEBOL
             ("Brazil","Senegal"), ("Argentina","Morocco")] # bridge CONMEBOL-CAF
    for i in range(180):
        h, a = pairs[i % 4]
        # Marcadores que recorren {0,1,2} en ambos lados: evitan separación
        # perfecta en el GLM Poisson (un (i % 2) constante por emparejamiento
        # haría divergir el ajuste IRLS); no afecta lo que prueba el test.
        rows.append((base + pd.Timedelta(days=i), h, a, (i % 3), ((i + 2) % 3),
                     "Friendly", "C", "X", True))
    cols = ["date","home_team","away_team","home_score","away_score","tournament","city","country","neutral"]
    df = pd.DataFrame(rows, columns=cols)
    res = backtest.run_rolling_backtest(df, start_date="2025-04-01", end_date="2025-07-01",
                                        step_days=30, min_train_matches=10)
    assert res["n_bridge"] >= 1 and res["n_within"] >= 1
    assert res["n_bridge"] + res["n_within"] == res["n"]
    assert res["log_loss_bridge"] == res["log_loss_bridge"]   # not NaN (non-empty)


def test_rolling_backtest_no_data_returns_zero():
    df = _rolling_df()
    # ventana antes de que existan datos -> sin entrenamiento suficiente
    res = backtest.run_rolling_backtest(df, start_date="2025-01-02", end_date="2025-01-05",
                                        step_days=1, min_train_matches=10_000)
    assert res["n"] == 0 and res["n_fits"] == 0

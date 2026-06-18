import pandas as pd
from predictor.data import goalscorers_loader


def test_load_from_path_normalizes(tmp_path):
    raw = pd.DataFrame({
        "date": ["2022-06-01", "2022-06-01"],
        "home_team": ["Brazil", "Brazil"], "away_team": ["Chile", "Chile"],
        "team": ["Brazil", "Brazil"], "scorer": ["Neymar", None],
        "minute": [23, 40], "own_goal": [False, False], "penalty": [True, False],
    })
    csv = tmp_path / "g.csv"
    raw.to_csv(csv, index=False)
    df = goalscorers_loader.load_from_path(str(csv))
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert df["own_goal"].dtype == bool
    assert len(df) == 1  # row with missing scorer dropped
    assert df.loc[0, "scorer"] == "Neymar"

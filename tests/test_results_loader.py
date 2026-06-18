import pandas as pd
from predictor.data import results_loader


def test_normalize_parses_dates_and_neutral(tmp_path):
    raw = pd.DataFrame({
        "date": ["2022-06-01"],
        "home_team": ["Brazil"], "away_team": ["Chile"],
        "home_score": [3], "away_score": [0],
        "tournament": ["Friendly"], "city": ["Rio"],
        "country": ["Brazil"], "neutral": [False],
    })
    csv = tmp_path / "results.csv"
    raw.to_csv(csv, index=False)

    df = results_loader.load_from_path(str(csv))

    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert df.loc[0, "home_team"] == "Brazil"
    assert df.loc[0, "home_score"] == 3
    assert len(df) == 1


def test_load_drops_rows_with_missing_scores(tmp_path):
    raw = pd.DataFrame({
        "date": ["2022-06-01", "2030-01-01"],
        "home_team": ["Brazil", "Peru"], "away_team": ["Chile", "Chile"],
        "home_score": [3, None], "away_score": [0, None],
        "tournament": ["Friendly", "Friendly"], "city": ["Rio", "Lima"],
        "country": ["Brazil", "Peru"], "neutral": [False, False],
    })
    csv = tmp_path / "results.csv"
    raw.to_csv(csv, index=False)

    df = results_loader.load_from_path(str(csv))
    assert len(df) == 1

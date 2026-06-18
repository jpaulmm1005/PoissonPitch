import pandas as pd
import pytest


@pytest.fixture
def sample_results():
    """Pequeño set de partidos internacionales para tests deterministas."""
    rows = [
        ("2022-06-01", "Brazil", "Chile", 3, 0, "FIFA World Cup qualification", "Rio", "Brazil", False),
        ("2022-06-05", "Chile", "Peru", 1, 1, "Friendly", "Santiago", "Chile", False),
        ("2022-06-10", "Peru", "Brazil", 0, 2, "FIFA World Cup qualification", "Lima", "Peru", False),
        ("2022-06-15", "Brazil", "Peru", 4, 1, "Friendly", "Sao Paulo", "Brazil", False),
        ("2022-06-20", "Chile", "Brazil", 0, 1, "FIFA World Cup qualification", "Santiago", "Chile", False),
        ("2022-06-25", "Peru", "Chile", 2, 0, "Friendly", "Lima", "Peru", False),
    ]
    cols = ["date", "home_team", "away_team", "home_score", "away_score",
            "tournament", "city", "country", "neutral"]
    df = pd.DataFrame(rows, columns=cols)
    df["date"] = pd.to_datetime(df["date"])
    return df

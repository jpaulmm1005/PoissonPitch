"""Elo rodante calculado desde los resultados (prior y respaldo del modelo)."""
from typing import Dict
import pandas as pd
from predictor.config import Config


def _expected(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def compute_elo(df: pd.DataFrame, config: Config) -> Dict[str, float]:
    """Procesa partidos en orden cronológico y devuelve rating final por equipo."""
    ratings: Dict[str, float] = {}
    df = df.sort_values("date")
    for _, row in df.iterrows():
        home, away = row["home_team"], row["away_team"]
        ra = ratings.get(home, config.elo_start)
        rb = ratings.get(away, config.elo_start)
        adv = 0.0 if row["neutral"] else config.elo_home_adv
        exp_home = _expected(ra + adv, rb)
        if row["home_score"] > row["away_score"]:
            score_home = 1.0
        elif row["home_score"] < row["away_score"]:
            score_home = 0.0
        else:
            score_home = 0.5
        ratings[home] = ra + config.elo_k * (score_home - exp_home)
        ratings[away] = rb + config.elo_k * ((1 - score_home) - (1 - exp_home))
    return ratings


def get_rating(ratings: Dict[str, float], team: str, config: Config) -> float:
    return ratings.get(team, config.elo_start)

"""Pesos por recencia (decaimiento exponencial) e importancia del torneo."""
import numpy as np
import pandas as pd
from predictor.config import Config
from predictor.data import confederations as _cf


def importance_weight(tournament: str, config: Config) -> float:
    name = str(tournament).lower()
    for key, w in config.importance_weights.items():
        if key in name:
            return w
    return config.default_importance


def recency_weight(match_date: pd.Timestamp, ref_date: pd.Timestamp, config: Config) -> float:
    days = (ref_date - match_date).days
    if days < 0:
        return 0.0
    half_life_days = config.half_life_years * 365.25
    return float(0.5 ** (days / half_life_days))


def match_weights(df: pd.DataFrame, ref_date: pd.Timestamp, config: Config) -> pd.Series:
    """Peso final = recencia * importancia, una fila por partido."""
    rec = df["date"].apply(lambda d: recency_weight(d, ref_date, config))
    imp = df["tournament"].apply(lambda t: importance_weight(t, config))
    w = (rec * imp).astype(float)
    if config.bridge_weight != 1.0:
        bridge = df.apply(lambda r: _cf.is_bridge(r["home_team"], r["away_team"]), axis=1)
        w = w * bridge.map(lambda b: config.bridge_weight if b else 1.0)
    return w

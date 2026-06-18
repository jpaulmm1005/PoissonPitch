"""Backtest temporal: entrena con el pasado, evalúa partidos posteriores."""
import math
from typing import Dict, List
import numpy as np
import pandas as pd

from predictor.config import DEFAULT_CONFIG, Config
from predictor.ratings.strength import fit_strength
from predictor.model import dixon_coles
from predictor.markets import markets
from predictor.data import confederations as _cf

_EPS = 1e-12


def actual_outcome(home_score: int, away_score: int) -> str:
    if home_score > away_score:
        return "home"
    if home_score < away_score:
        return "away"
    return "draw"


def log_loss(probs: List[Dict[str, float]], outcomes: List[str]) -> float:
    total = 0.0
    for p, o in zip(probs, outcomes):
        total += -math.log(max(p[o], _EPS))
    return total / len(outcomes)


def brier_score(probs: List[Dict[str, float]], outcomes: List[str]) -> float:
    total = 0.0
    for p, o in zip(probs, outcomes):
        for k in ("home", "draw", "away"):
            y = 1.0 if k == o else 0.0
            total += (p[k] - y) ** 2
    return total / len(outcomes)


def run_backtest(df: pd.DataFrame, cutoff_date: str, from_date: str,
                 config: Config = DEFAULT_CONFIG) -> Dict:
    """Entrena con partidos < cutoff_date, predice partidos >= from_date."""
    cutoff = pd.Timestamp(cutoff_date)
    start = pd.Timestamp(from_date)
    if start < cutoff:
        raise ValueError("from_date debe ser >= cutoff_date para no filtrar datos de entrenamiento")
    train = df[df["date"] < cutoff]
    test = df[df["date"] >= start]

    model = fit_strength(train, ref_date=cutoff, config=config)
    probs, outcomes = [], []
    for _, row in test.iterrows():
        host = row["home_team"] if not row["neutral"] else None
        lam_a, lam_b = model.expected_goals(row["home_team"], row["away_team"], host)
        m = dixon_coles.score_matrix(lam_a, lam_b, config)
        probs.append(markets.result_1x2(m))
        outcomes.append(actual_outcome(int(row["home_score"]), int(row["away_score"])))

    if not outcomes:
        return {"log_loss": float("nan"), "brier": float("nan"), "n": 0}
    return {"log_loss": log_loss(probs, outcomes),
            "brier": brier_score(probs, outcomes),
            "n": len(outcomes)}


def run_rolling_backtest(df: pd.DataFrame, start_date: str, end_date: str,
                         step_days: int = 90, config: Config = DEFAULT_CONFIG,
                         min_train_matches: int = 200) -> Dict:
    """Backtest rodante: avanza en ventanas de step_days; en cada ventana reajusta
    el modelo SOLO con partidos anteriores al inicio de la ventana y predice los
    partidos de la ventana. Devuelve métricas agregadas (predicción a un paso real).
    """
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    one = pd.Timedelta(days=step_days)
    probs: List[Dict[str, float]] = []
    outcomes: List[str] = []
    is_bridge: List[bool] = []
    n_fits = 0
    t = start
    while t < end:
        train = df[df["date"] < t]
        window = df[(df["date"] >= t) & (df["date"] < t + one)]
        if len(train) < min_train_matches or window.empty:
            t = t + one
            continue
        model = fit_strength(train, ref_date=t, config=config)
        n_fits += 1
        for _, row in window.iterrows():
            host = row["home_team"] if not row["neutral"] else None
            la, lb = model.expected_goals(row["home_team"], row["away_team"], host)
            m = dixon_coles.score_matrix(la, lb, config)
            probs.append(markets.result_1x2(m))
            outcomes.append(actual_outcome(int(row["home_score"]), int(row["away_score"])))
            is_bridge.append(_cf.is_bridge(row["home_team"], row["away_team"]))
        t = t + one
    if not outcomes:
        return {"log_loss": float("nan"), "brier": float("nan"), "n": 0, "n_fits": n_fits,
                "log_loss_bridge": float("nan"), "brier_bridge": float("nan"), "n_bridge": 0,
                "log_loss_within": float("nan"), "brier_within": float("nan"), "n_within": 0}

    def _subset_metrics(keep):
        sub_p = [p for p, k in zip(probs, keep) if k]
        sub_o = [o for o, k in zip(outcomes, keep) if k]
        if not sub_o:
            return float("nan"), float("nan"), 0
        return log_loss(sub_p, sub_o), brier_score(sub_p, sub_o), len(sub_o)

    ll_bridge, br_bridge, n_bridge = _subset_metrics(is_bridge)
    ll_within, br_within, n_within = _subset_metrics([not b for b in is_bridge])

    return {"log_loss": log_loss(probs, outcomes),
            "brier": brier_score(probs, outcomes),
            "n": len(outcomes),
            "n_fits": n_fits,
            "log_loss_bridge": ll_bridge,
            "brier_bridge": br_bridge,
            "n_bridge": n_bridge,
            "log_loss_within": ll_within,
            "brier_within": br_within,
            "n_within": n_within}

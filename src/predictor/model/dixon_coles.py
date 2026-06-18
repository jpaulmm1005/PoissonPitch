"""Matriz de marcadores con corrección Dixon-Coles para marcadores bajos."""
import numpy as np
from scipy.stats import poisson
from predictor.config import Config


def _tau(i: int, j: int, lam_home: float, lam_away: float, rho: float) -> float:
    """Corrección Dixon-Coles para los cuatro marcadores bajos."""
    if i == 0 and j == 0:
        return 1.0 - lam_home * lam_away * rho
    if i == 0 and j == 1:
        return 1.0 + lam_home * rho
    if i == 1 and j == 0:
        return 1.0 + lam_away * rho
    if i == 1 and j == 1:
        return 1.0 - rho
    return 1.0


def score_matrix(lam_home: float, lam_away: float, config: Config) -> np.ndarray:
    """Devuelve matriz (max_goals+1 x max_goals+1) con P(home=i, away=j)."""
    n = config.max_goals + 1
    home_p = poisson.pmf(np.arange(n), lam_home)
    away_p = poisson.pmf(np.arange(n), lam_away)
    matrix = np.outer(home_p, away_p)
    rho = config.dixon_coles_rho
    for i in (0, 1):
        for j in (0, 1):
            matrix[i, j] *= _tau(i, j, lam_home, lam_away, rho)
    matrix = np.clip(matrix, 0.0, None)
    return matrix / matrix.sum()

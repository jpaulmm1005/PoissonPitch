"""Deriva todos los mercados desde la matriz de marcadores."""
from typing import Dict, List, Tuple
import numpy as np


def result_1x2(matrix: np.ndarray) -> Dict[str, float]:
    home = float(np.tril(matrix, -1).sum())
    away = float(np.triu(matrix, 1).sum())
    draw = float(np.trace(matrix))
    return {"home": home, "draw": draw, "away": away}


def double_chance(matrix: np.ndarray) -> Dict[str, float]:
    r = result_1x2(matrix)
    return {"1X": r["home"] + r["draw"],
            "12": r["home"] + r["away"],
            "X2": r["draw"] + r["away"]}


def over_under(matrix: np.ndarray, line: float) -> Dict[str, float]:
    n = matrix.shape[0]
    totals = np.add.outer(np.arange(n), np.arange(n))
    over = float(matrix[totals > line].sum())
    under = float(matrix[totals < line].sum())
    push = float(matrix[totals == line].sum())
    return {"line": line, "over": over, "under": under, "push": push}


def btts(matrix: np.ndarray) -> Dict[str, float]:
    yes = float(matrix[1:, 1:].sum())
    return {"yes": yes, "no": 1.0 - yes}


def top_correct_scores(matrix: np.ndarray, top: int = 5) -> List[Tuple[str, float]]:
    n = matrix.shape[0]
    flat = [(f"{i}-{j}", float(matrix[i, j])) for i in range(n) for j in range(n)]
    flat.sort(key=lambda x: x[1], reverse=True)
    return flat[:top]


def expected_goals(matrix: np.ndarray) -> Dict[str, float]:
    n = matrix.shape[0]
    idx = np.arange(n)
    home = float((matrix.sum(axis=1) * idx).sum())
    away = float((matrix.sum(axis=0) * idx).sum())
    return {"home": home, "away": away, "total": home + away}


def team_over_under(matrix: np.ndarray, line: float, side: str) -> Dict[str, float]:
    """Over/Under de los goles de UN equipo. side='home' (team_a) o 'away' (team_b)."""
    n = matrix.shape[0]
    if side == "home":
        marg = matrix.sum(axis=1)   # P(home = k)
    elif side == "away":
        marg = matrix.sum(axis=0)   # P(away = k)
    else:
        raise ValueError("side debe ser 'home' o 'away'")
    goals = np.arange(n)
    over = float(marg[goals > line].sum())
    under = float(marg[goals < line].sum())
    push = float(marg[goals == line].sum())
    return {"line": line, "over": over, "under": under, "push": push}


def exact_total_goals(matrix: np.ndarray, max_band: int = 5) -> Dict[str, float]:
    """Probabilidad de exactamente N goles totales: '0'..'(max_band-1)' y '{max_band}+'."""
    n = matrix.shape[0]
    totals = np.add.outer(np.arange(n), np.arange(n))  # i+j por celda
    out = {}
    acc = 0.0
    for t in range(max_band):
        p = float(matrix[totals == t].sum())
        out[str(t)] = p
        acc += p
    out[f"{max_band}+"] = float(max(0.0, 1.0 - acc))
    return out


def odd_even_goals(matrix: np.ndarray) -> Dict[str, float]:
    """Par/Impar del total de goles (0 cuenta como par)."""
    n = matrix.shape[0]
    totals = np.add.outer(np.arange(n), np.arange(n))
    even = float(matrix[totals % 2 == 0].sum())
    return {"even": even, "odd": 1.0 - even}

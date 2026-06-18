"""Detección de valor para el apostador: EV, edge y stake de Kelly."""
from typing import Dict


def value_bet(prob: float, decimal_odds: float) -> Dict:
    """Evalúa una apuesta: probabilidad del modelo vs cuota ofrecida.

    EV por unidad apostada = prob*cuota - 1 (también es el 'edge').
    Apuesta con valor si EV > 0 (equivale a: cuota ofrecida > cuota justa 1/prob).
    Kelly (fracción del bankroll) = EV / (cuota - 1), acotada a [0, 1] (negativo => 0).
    """
    p = max(0.0, min(1.0, float(prob)))
    o = float(decimal_odds)
    fair = (1.0 / p) if p > 0 else float("inf")
    if o <= 1.0:
        # cuota inválida o sin riesgo
        return {"prob": p, "offered": o, "fair_odds": fair, "ev": -1.0,
                "edge_pct": -100.0, "kelly": 0.0, "half_kelly": 0.0, "is_value": False}
    ev = p * o - 1.0
    kelly = ev / (o - 1.0)
    kelly = max(0.0, min(1.0, kelly))
    return {
        "prob": p,
        "offered": o,
        "fair_odds": fair,
        "ev": ev,                       # valor esperado por unidad (fracción)
        "edge_pct": ev * 100.0,         # mismo número en %
        "kelly": kelly,                 # fracción del bankroll (Kelly completo)
        "half_kelly": kelly / 2.0,      # media-Kelly (más seguro)
        "is_value": ev > 0.0,
    }

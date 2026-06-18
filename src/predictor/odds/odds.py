"""Cuota justa (1/p) y cuota comercial con margen (overround)."""
from typing import Dict


def fair_odds(prob: float) -> float:
    if prob <= 0:
        return float("inf")
    return 1.0 / prob


def commercial_odds(probs: Dict[str, float], margin: float) -> Dict[str, float]:
    """Reparte el margen proporcionalmente: cuotas con overround = 1 + margin."""
    total = sum(probs.values())
    if total <= 0:
        return {k: float("inf") for k in probs}
    target = 1.0 + margin
    book = {}
    for k, p in probs.items():
        norm_p = (p / total) * target
        book[k] = float("inf") if norm_p <= 0 else 1.0 / norm_p
    return book

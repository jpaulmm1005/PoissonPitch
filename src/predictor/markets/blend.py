"""Mezcla de probabilidades del modelo con las del mercado (cuotas de otra casa)."""
from typing import Dict

KEYS = ("home", "draw", "away")


def implied_probs(odds: Dict[str, float]) -> Dict:
    """Convierte cuotas decimales 1X2 a probabilidad real quitando el margen.

    Devuelve {"probs": {home,draw,away} normalizadas, "raw": {1/cuota},
              "overround": suma(1/cuota)-1}. Método: normalización proporcional.
    """
    raw = {}
    for k in KEYS:
        o = odds.get(k, 0.0)
        raw[k] = (1.0 / o) if o and o > 0 else 0.0
    s = sum(raw.values())
    if s <= 0:
        raise ValueError("cuotas inválidas: la suma de probabilidades implícitas es 0")
    probs = {k: raw[k] / s for k in KEYS}
    return {"probs": probs, "raw": raw, "overround": s - 1.0}


def blend(model_probs: Dict[str, float], market_probs: Dict[str, float], alpha: float) -> Dict[str, float]:
    """alpha = peso al MODELO (0..1); (1-alpha) al mercado. Resultado normalizado."""
    a = max(0.0, min(1.0, alpha))
    raw = {k: a * model_probs.get(k, 0.0) + (1 - a) * market_probs.get(k, 0.0) for k in KEYS}
    s = sum(raw.values())
    if s <= 0:
        return {k: 0.0 for k in KEYS}
    return {k: raw[k] / s for k in KEYS}


def value_edges(model_probs: Dict[str, float], market_probs: Dict[str, float]) -> Dict[str, float]:
    """Edge por resultado = prob_modelo - prob_mercado (positivo = el modelo ve más valor)."""
    return {k: model_probs.get(k, 0.0) - market_probs.get(k, 0.0) for k in KEYS}

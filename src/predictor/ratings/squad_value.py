"""Convierte el once en cancha (valores de mercado) en un ajuste de fuerza simétrico."""
import math
from typing import Iterable, List, Dict
from predictor.config import Config


def best_xi_value(values: List[float], n: int = 11) -> float:
    return float(sum(sorted(values, reverse=True)[:n]))


def lineup_strength_delta(squad_values: List[float], on_pitch_values: List[float], config: Config) -> Dict[str, float]:
    """delta simétrico (negativo = más débil) a partir del ratio de talento en cancha.

    ratio = (suma de los mejores 11 en cancha) / (mejores 11 del plantel)
    delta = gamma * ln(ratio), acotado a +-clamp. Si falta info -> delta 0.
    """
    best = best_xi_value(squad_values, 11)
    on = best_xi_value(on_pitch_values, 11)  # los mejores 11 de los seleccionados
    if best <= 0 or on <= 0:
        return {"ratio": 1.0, "delta": 0.0}
    ratio = on / best
    delta = config.lineup_value_gamma * math.log(ratio)
    delta = max(-config.lineup_delta_clamp, min(config.lineup_delta_clamp, delta))
    return {"ratio": ratio, "delta": delta}

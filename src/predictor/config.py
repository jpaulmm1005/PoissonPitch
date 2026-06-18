"""Parámetros del modelo. Se ajustan en backtesting, no a ojo."""
from dataclasses import dataclass, field
from typing import Dict


@dataclass(frozen=True)
class Config:
    # Vida media (en años) para el decaimiento por recencia.
    half_life_years: float = 2.0
    # Peso por tipo de partido (sustring del campo 'tournament', en minúsculas).
    importance_weights: Dict[str, float] = field(default_factory=lambda: {
        "world cup": 1.0,
        "qualification": 0.9,
        "uefa euro": 0.9,
        "copa américa": 0.9,
        "copa america": 0.9,
        "african cup": 0.8,
        "gold cup": 0.8,
        "confederations": 0.8,
        "nations league": 0.7,
        "friendly": 0.5,
    })
    default_importance: float = 0.6
    # Mínimo de partidos jugados (conteo, no ponderado) para confiar en el GLM; si no, respaldo Elo.
    min_matches_for_glm: int = 3
    # Corrección Dixon-Coles para marcadores bajos.
    dixon_coles_rho: float = -0.13
    # Goles máximos por equipo en la matriz de marcadores.
    max_goals: int = 10
    # Margen comercial (overround) por defecto para cuotas comerciales.
    margin: float = 0.06
    # Parámetros Elo.
    elo_start: float = 1500.0
    elo_k: float = 40.0
    elo_home_adv: float = 65.0
    # Auto-ajuste por jugadores ausentes:
    # cuánto del aporte de un ausente compensa el equipo (0..1; 0.5 = compensa la mitad).
    replacement_factor: float = 0.5
    # Shrinkage por tamaño de muestra de goles del equipo (más goles -> más confianza).
    scorer_shrinkage_k: float = 15.0
    # Piso del multiplicador de ataque para que un ajuste no sea absurdo.
    min_attack_mult: float = 0.4
    # Amortiguación del once: delta_fuerza = gamma * ln(valor_en_cancha / mejor_xi).
    lineup_value_gamma: float = 0.5
    # Tope absoluto del ajuste de fuerza por once (|delta| <= clamp).
    lineup_delta_clamp: float = 0.5
    # Multiplicador de peso para partidos entre confederaciones (calibración inter-confederación).
    bridge_weight: float = 1.0


DEFAULT_CONFIG = Config()

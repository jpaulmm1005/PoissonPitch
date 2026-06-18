"""Fuerzas de ataque/defensa por regresión de Poisson ponderada y regularizada."""
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from predictor.config import Config
from predictor.ratings import weights as W
from predictor.ratings import elo as E


@dataclass
class StrengthModel:
    intercept: float
    home_coef: float
    attack: Dict[str, float]
    defense: Dict[str, float]
    teams: set
    elo: Dict[str, float]
    config: Config

    def _team_lambda(self, team: str, opponent: str, is_home: bool) -> float:
        log_lambda = self.intercept
        log_lambda += self.home_coef if is_home else 0.0
        log_lambda += self.attack.get(team, 0.0)
        log_lambda += self.defense.get(opponent, 0.0)
        return float(np.exp(log_lambda))

    def _elo_lambda(self, team: str, opponent: str, is_home: bool) -> float:
        base = float(np.exp(self.intercept))
        ra = E.get_rating(self.elo, team, self.config) + (self.config.elo_home_adv if is_home else 0.0)
        rb = E.get_rating(self.elo, opponent, self.config)
        factor = 1.1 ** ((ra - rb) / 100.0)
        return float(np.clip(base * factor, 0.05, 8.0))

    def expected_goals(self, team_a: str, team_b: str, host: Optional[str],
                       adj_a: float = 0.0, adj_b: float = 0.0,
                       attack_mult_a: float = 1.0, attack_mult_b: float = 1.0) -> Tuple[float, float]:
        a_home = host == team_a
        b_home = host == team_b
        if team_a in self.teams and team_b in self.teams:
            lam_a = self._team_lambda(team_a, team_b, a_home)
            lam_b = self._team_lambda(team_b, team_a, b_home)
        else:
            lam_a = self._elo_lambda(team_a, team_b, a_home)
            lam_b = self._elo_lambda(team_b, team_a, b_home)
        # Ajuste manual simétrico de log-fuerza (bajas/jugadores en cancha).
        lam_a *= float(np.exp(adj_a - adj_b))
        lam_b *= float(np.exp(adj_b - adj_a))
        # Multiplicador de ataque asimétrico (cada uno escala solo a su equipo).
        lam_a *= attack_mult_a
        lam_b *= attack_mult_b
        return (lam_a, lam_b)


def _long_format(df: pd.DataFrame, w: pd.Series) -> pd.DataFrame:
    home = pd.DataFrame({
        "goals": df["home_score"].values,
        "team": df["home_team"].values,
        "opponent": df["away_team"].values,
        "home": np.where(df["neutral"].values, 0, 1),
        "weight": w.values,
    })
    away = pd.DataFrame({
        "goals": df["away_score"].values,
        "team": df["away_team"].values,
        "opponent": df["home_team"].values,
        "home": 0,
        "weight": w.values,
    })
    return pd.concat([home, away], ignore_index=True)


def fit_strength(df: pd.DataFrame, ref_date: pd.Timestamp, config: Config) -> StrengthModel:
    elo_ratings = E.compute_elo(df, config)
    w = W.match_weights(df, ref_date, config)

    # Fiabilidad del GLM: se mide por número de partidos disputados (conteo
    # crudo), no por la suma de pesos. min_matches_for_glm es un entero que
    # representa "partidos"; usar la suma ponderada penalizaría injustamente a
    # equipos cuyo historial son amistosos (peso 0.5) y los echaría al respaldo
    # Elo aun teniendo suficientes partidos para estimar fuerza.
    appearances = pd.concat([df["home_team"], df["away_team"]], ignore_index=True)
    match_counts = appearances.value_counts()
    reliable = set(match_counts[match_counts >= config.min_matches_for_glm].index)

    long = _long_format(df, w)
    long = long[long["team"].isin(reliable) & long["opponent"].isin(reliable)].copy()

    if long.empty:
        return StrengthModel(intercept=float(np.log(1.3)), home_coef=0.0,
                             attack={}, defense={}, teams=set(),
                             elo=elo_ratings, config=config)

    model = smf.glm("goals ~ home + C(team) + C(opponent)",
                    data=long,
                    family=sm.families.Poisson(),
                    freq_weights=long["weight"].values)
    # IRLS ponderado (sin regularización). OJO: NO usar fit_regularized aquí: en
    # statsmodels la verosimilitud se normaliza por nº de observaciones, así que
    # con ~100k filas cualquier alpha razonable domina y aplasta TODAS las fuerzas
    # de ataque/defensa a ~0 -> todos los partidos colapsan al promedio (bug real
    # detectado: Brasil vs San Marino daban lo mismo). Los equipos con pocos datos
    # ya se protegen con el filtro `reliable` (min_matches_for_glm) y el respaldo Elo.
    res = model.fit()
    params = res.params

    intercept = float(params.get("Intercept", 0.0))
    home_coef = float(params.get("home", 0.0))
    attack, defense = {}, {}
    for name, val in params.items():
        if name.startswith("C(team)[T."):
            attack[name[len("C(team)[T."):-1]] = float(val)
        elif name.startswith("C(opponent)[T."):
            defense[name[len("C(opponent)[T."):-1]] = float(val)

    return StrengthModel(intercept=intercept, home_coef=home_coef,
                         attack=attack, defense=defense, teams=reliable,
                         elo=elo_ratings, config=config)

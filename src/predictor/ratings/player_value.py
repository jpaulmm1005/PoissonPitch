"""Peso de cada goleador (share de goles del equipo) y multiplicador de ataque por ausencias."""
from dataclasses import dataclass
from typing import Dict, Iterable
import pandas as pd
from predictor.config import Config
from predictor.ratings.weights import recency_weight


@dataclass
class TeamScorers:
    team: str
    shares: Dict[str, float]   # scorer -> fracción del peso de goles del equipo (suma ~1 si hay goles)
    weighted_goals: float      # total de goles ponderados (para shrinkage de confianza)


def goal_shares(goalscorers_df: pd.DataFrame, team: str, ref_date, config: Config) -> TeamScorers:
    """Goles del equipo (excluye autogoles), ponderados por recencia; share por jugador."""
    ref = pd.Timestamp(ref_date)
    df = goalscorers_df[(goalscorers_df["team"] == team) & (~goalscorers_df["own_goal"].astype(bool))].copy()
    if df.empty:
        return TeamScorers(team=team, shares={}, weighted_goals=0.0)
    df["w"] = df["date"].apply(lambda d: recency_weight(pd.Timestamp(d), ref, config))
    total = float(df["w"].sum())
    if total <= 0:
        return TeamScorers(team=team, shares={}, weighted_goals=0.0)
    grouped = df.groupby("scorer")["w"].sum()
    shares = {scorer: float(w / total) for scorer, w in grouped.items()}
    return TeamScorers(team=team, shares=shares, weighted_goals=total)


def attack_multiplier(scorers: TeamScorers, out_players: Iterable[str], config: Config) -> float:
    """Multiplicador (<=1) para el ataque del equipo dado los jugadores ausentes.

    pérdida = sum(share de ausentes) * (1 - replacement_factor) * confianza
    confianza = weighted_goals / (weighted_goals + k)   (muestra chica -> menos ajuste)
    """
    out = set(out_players or [])
    if not out or not scorers.shares:
        return 1.0
    lost_share = sum(scorers.shares.get(p, 0.0) for p in out)
    confidence = scorers.weighted_goals / (scorers.weighted_goals + config.scorer_shrinkage_k)
    effective = lost_share * (1.0 - config.replacement_factor) * confidence
    return max(1.0 - effective, config.min_attack_mult)


def top_scorers(scorers: TeamScorers, n: int = 12):
    """Lista [(scorer, share), ...] ordenada desc, top n."""
    items = sorted(scorers.shares.items(), key=lambda kv: kv[1], reverse=True)
    return items[:n]

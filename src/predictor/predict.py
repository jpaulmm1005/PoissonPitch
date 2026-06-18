"""Orquesta el pipeline: fuerzas -> matriz -> mercados -> cuotas para 2 equipos."""
from typing import Dict, List, Optional
from predictor.config import Config
from predictor.ratings.strength import StrengthModel
from predictor.model import dixon_coles
from predictor.markets import markets
from predictor.odds import odds


def predict_match(model: StrengthModel, team_a: str, team_b: str,
                  host: Optional[str], ou_lines: List[float],
                  config: Config, adj_a: float = 0.0, adj_b: float = 0.0,
                  attack_mult_a: float = 1.0, attack_mult_b: float = 1.0) -> Dict:
    lam_a, lam_b = model.expected_goals(team_a, team_b, host, adj_a=adj_a, adj_b=adj_b,
                                        attack_mult_a=attack_mult_a, attack_mult_b=attack_mult_b)
    matrix = dixon_coles.score_matrix(lam_a, lam_b, config)

    r1x2 = markets.result_1x2(matrix)
    dc = markets.double_chance(matrix)
    ou = {str(line): markets.over_under(matrix, line) for line in ou_lines}
    both = markets.btts(matrix)
    scores = markets.top_correct_scores(matrix, top=5)
    eg = markets.expected_goals(matrix)

    team_lines = [0.5, 1.5, 2.5]
    team_totals = {
        "home": {str(l): markets.team_over_under(matrix, l, "home") for l in team_lines},
        "away": {str(l): markets.team_over_under(matrix, l, "away") for l in team_lines},
    }

    return {
        "team_a": team_a,
        "team_b": team_b,
        "host": host,
        "lambdas": {"home": lam_a, "away": lam_b},
        "1x2": r1x2,
        "double_chance": dc,
        "over_under": ou,
        "btts": both,
        "correct_scores": scores,
        "expected_goals": eg,
        "team_totals": team_totals,
        "exact_total": markets.exact_total_goals(matrix, max_band=5),
        "odd_even": markets.odd_even_goals(matrix),
        "odds_1x2": {
            "fair": {k: odds.fair_odds(v) for k, v in r1x2.items()},
            "commercial": odds.commercial_odds(r1x2, config.margin),
        },
    }

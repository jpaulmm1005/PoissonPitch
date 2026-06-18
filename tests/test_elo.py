from predictor.config import DEFAULT_CONFIG
from predictor.ratings import elo


def test_elo_winner_gains_loser_loses(sample_results):
    ratings = elo.compute_elo(sample_results, DEFAULT_CONFIG)
    assert ratings["Brazil"] > DEFAULT_CONFIG.elo_start
    assert ratings["Chile"] < DEFAULT_CONFIG.elo_start


def test_elo_unknown_team_returns_start():
    ratings = elo.compute_elo(__import__("pandas").DataFrame(
        columns=["date", "home_team", "away_team", "home_score", "away_score",
                 "tournament", "city", "country", "neutral"]), DEFAULT_CONFIG)
    assert elo.get_rating(ratings, "Nobody", DEFAULT_CONFIG) == DEFAULT_CONFIG.elo_start

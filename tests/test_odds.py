from predictor.odds import odds


def test_fair_odds_is_inverse_probability():
    assert abs(odds.fair_odds(0.5) - 2.0) < 1e-9
    assert abs(odds.fair_odds(0.25) - 4.0) < 1e-9


def test_fair_odds_zero_prob_is_inf():
    assert odds.fair_odds(0.0) == float("inf")


def test_commercial_odds_apply_margin_and_keep_complement():
    probs = {"home": 0.5, "draw": 0.3, "away": 0.2}
    book = odds.commercial_odds(probs, margin=0.06)
    overround = sum(1.0 / o for o in book.values())
    assert abs(overround - 1.06) < 1e-6
    for k, p in probs.items():
        assert book[k] < odds.fair_odds(p)

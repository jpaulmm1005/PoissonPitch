from predictor.data import confederations as cf


def test_conmebol_members():
    for t in ["Argentina","Brazil","Peru","Uruguay","Colombia","Chile","Ecuador","Paraguay","Bolivia","Venezuela"]:
        assert cf.get_confederation(t) == "CONMEBOL", t


def test_special_cases():
    assert cf.get_confederation("Australia") == "AFC"
    assert cf.get_confederation("Haiti") == "CONCACAF"
    assert cf.get_confederation("New Zealand") == "OFC"
    assert cf.get_confederation("Israel") == "UEFA"
    assert cf.get_confederation("Morocco") == "CAF"


def test_bridge_detection():
    assert cf.is_bridge("Peru", "Senegal") is True       # CONMEBOL vs CAF
    assert cf.is_bridge("Peru", "Brazil") is False        # both CONMEBOL
    assert cf.is_bridge("Haiti", "New Zealand") is True   # CONCACAF vs OFC


def test_unknown_returns_none():
    assert cf.get_confederation("Nowhereland") is None
    assert cf.same_confederation("Brazil", "Nowhereland") is None
    assert cf.is_bridge("Brazil", "Nowhereland") is False  # not a known bridge


def test_coverage_of_frequent_teams():
    from predictor.data import results_loader
    import pandas as pd
    df = results_loader.load()
    counts = pd.concat([df["home_team"], df["away_team"]]).value_counts()
    frequent = counts[counts >= 10].index
    unmapped = [t for t in frequent if cf.get_confederation(t) is None]
    assert len(unmapped) == 0, f"sin mapear (>=10 partidos): {unmapped[:20]}"

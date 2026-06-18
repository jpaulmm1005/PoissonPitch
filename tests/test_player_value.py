import pandas as pd
from predictor.config import DEFAULT_CONFIG
from predictor.ratings import player_value as pv


def _df():
    rows = [
        # date, home, away, team, scorer, minute, own_goal, penalty
        ("2025-06-01", "Brazil", "Chile", "Brazil", "Star", 10, False, False),
        ("2025-06-01", "Brazil", "Chile", "Brazil", "Star", 20, False, False),
        ("2025-06-01", "Brazil", "Chile", "Brazil", "Star", 30, False, False),
        ("2025-06-05", "Brazil", "Peru", "Brazil", "Mid", 50, False, False),
        ("2025-06-10", "Chile", "Brazil", "Brazil", "OwnGuy", 70, True, False),  # own goal -> excluded
    ]
    cols = ["date","home_team","away_team","team","scorer","minute","own_goal","penalty"]
    df = pd.DataFrame(rows, columns=cols)
    df["date"] = pd.to_datetime(df["date"]); df["own_goal"] = df["own_goal"].astype(bool)
    return df


def test_shares_sum_to_one_and_exclude_own_goals():
    s = pv.goal_shares(_df(), "Brazil", ref_date="2025-06-10", config=DEFAULT_CONFIG)
    assert "OwnGuy" not in s.shares
    assert abs(sum(s.shares.values()) - 1.0) < 1e-9
    assert s.shares["Star"] > s.shares["Mid"]  # 3 goals vs 1


def test_attack_multiplier_reduces_when_star_out():
    s = pv.goal_shares(_df(), "Brazil", ref_date="2025-06-10", config=DEFAULT_CONFIG)
    mult = pv.attack_multiplier(s, ["Star"], DEFAULT_CONFIG)
    assert mult < 1.0
    # nadie ausente -> 1.0
    assert pv.attack_multiplier(s, [], DEFAULT_CONFIG) == 1.0
    # respeta el piso
    assert mult >= DEFAULT_CONFIG.min_attack_mult


def test_unknown_team_no_crash():
    s = pv.goal_shares(_df(), "Atlantis", ref_date="2025-06-10", config=DEFAULT_CONFIG)
    assert s.shares == {} and pv.attack_multiplier(s, ["X"], DEFAULT_CONFIG) == 1.0

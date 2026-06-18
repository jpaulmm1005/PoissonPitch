import math
import pandas as pd
from predictor.config import DEFAULT_CONFIG
from predictor.ratings.strength import fit_strength


def _separable_results():
    """Dataset donde 'Powerhouse' golea y 'Minnow' es goleado, con rivales medios.

    Sirve de test de regresión: si la regularización aplasta las fuerzas a ~0
    (bug de fit_regularized con la verosimilitud normalizada por nº de obs), la
    diferencia de ataque entre Powerhouse y Minnow desaparece y este test falla.
    """
    rows = []
    mids = ["MidA", "MidB", "MidC"]
    for i in range(12):
        m = mids[i % 3]
        # Powerhouse golea a equipos medios
        rows.append(("2025-01-01", "Powerhouse", m, 4, 0, "Friendly", "C", "X", True))
        # Minnow recibe goleadas de equipos medios
        rows.append(("2025-01-02", m, "Minnow", 4, 0, "Friendly", "C", "X", True))
        # partidos entre medios, parejos
        rows.append(("2025-01-03", mids[i % 3], mids[(i + 1) % 3], 1, 1, "Friendly", "C", "X", True))
    cols = ["date", "home_team", "away_team", "home_score", "away_score",
            "tournament", "city", "country", "neutral"]
    df = pd.DataFrame(rows, columns=cols)
    df["date"] = pd.to_datetime(df["date"])
    return df


def test_strengths_are_not_flattened_by_regularization():
    df = _separable_results()
    model = fit_strength(df, ref_date=df["date"].max(), config=DEFAULT_CONFIG)
    # el ataque del que golea debe superar CLARAMENTE al del goleado
    assert model.attack["Powerhouse"] - model.attack["Minnow"] > 1.0
    lam_strong, lam_weak = model.expected_goals("Powerhouse", "Minnow", host=None)
    assert lam_strong > 3 * lam_weak


def test_strong_team_has_higher_lambda(sample_results):
    model = fit_strength(sample_results, ref_date=sample_results["date"].max(), config=DEFAULT_CONFIG)
    lam_brazil, lam_chile = model.expected_goals("Brazil", "Chile", host=None)
    assert lam_brazil > lam_chile
    assert lam_brazil > 0 and lam_chile > 0


def test_host_increases_lambda(sample_results):
    model = fit_strength(sample_results, ref_date=sample_results["date"].max(), config=DEFAULT_CONFIG)
    lam_home, _ = model.expected_goals("Brazil", "Chile", host="Brazil")
    lam_neutral, _ = model.expected_goals("Brazil", "Chile", host=None)
    assert lam_home > lam_neutral


def test_unknown_team_falls_back_to_elo(sample_results):
    model = fit_strength(sample_results, ref_date=sample_results["date"].max(), config=DEFAULT_CONFIG)
    lam_a, lam_b = model.expected_goals("Brazil", "Atlantis", host=None)
    assert lam_a > 0 and lam_b > 0

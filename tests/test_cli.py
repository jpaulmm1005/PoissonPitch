from predictor.config import DEFAULT_CONFIG
from predictor.ratings.strength import fit_strength
from predictor.cli import main


def test_format_report_contains_key_lines(sample_results):
    model = fit_strength(sample_results, ref_date=sample_results["date"].max(), config=DEFAULT_CONFIG)
    from predictor import predict
    rep = predict.predict_match(model, "Brazil", "Chile", host=None,
                                ou_lines=[2.5], config=DEFAULT_CONFIG)
    text = main.format_report(rep)
    assert "Brazil" in text and "Chile" in text
    assert "1X2" in text
    assert "Over/Under" in text
    assert "%" in text

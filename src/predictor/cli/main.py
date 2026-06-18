"""CLI: predice un partido entre dos selecciones."""
import argparse
from predictor.config import DEFAULT_CONFIG
from predictor.data import results_loader
from predictor.ratings.strength import fit_strength
from predictor import predict


def _pct(x: float) -> str:
    return f"{x * 100:5.1f}%"


def format_report(rep: dict) -> str:
    a, b = rep["team_a"], rep["team_b"]
    lines = []
    lines.append(f"=== {a} vs {b} ===")
    lines.append(f"Goles esperados: {a} {rep['lambdas']['home']:.2f} - "
                 f"{rep['lambdas']['away']:.2f} {b}")
    lines.append("")
    lines.append("1X2:")
    o = rep["odds_1x2"]
    for key, label in (("home", a), ("draw", "Empate"), ("away", b)):
        lines.append(f"  {label:<18} {_pct(rep['1x2'][key])}  "
                     f"justa {o['fair'][key]:.2f}  comercial {o['commercial'][key]:.2f}")
    lines.append("")
    lines.append("Doble oportunidad:")
    for k, v in rep["double_chance"].items():
        lines.append(f"  {k:<4} {_pct(v)}")
    lines.append("")
    lines.append("Over/Under:")
    for line_key, ou in rep["over_under"].items():
        lines.append(f"  Línea {line_key}: Over {_pct(ou['over'])}  Under {_pct(ou['under'])}")
    lines.append("")
    lines.append(f"BTTS: Sí {_pct(rep['btts']['yes'])}  No {_pct(rep['btts']['no'])}")
    lines.append("")
    lines.append("Marcadores más probables:")
    for score, p in rep["correct_scores"]:
        lines.append(f"  {score}  {_pct(p)}")
    return "\n".join(lines)


def main(argv=None):
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(description="Predictor Mundial 2026")
    parser.add_argument("team_a")
    parser.add_argument("team_b")
    parser.add_argument("--host", default=None,
                        help="Selección local (anfitrión). Por defecto: cancha neutral.")
    parser.add_argument("--lines", default="0.5,1.5,2.5,3.5",
                        help="Líneas de over/under separadas por coma.")
    args = parser.parse_args(argv)

    df = results_loader.load()
    model = fit_strength(df, ref_date=df["date"].max(), config=DEFAULT_CONFIG)
    ou_lines = [float(x) for x in args.lines.split(",")]
    rep = predict.predict_match(model, args.team_a, args.team_b,
                                host=args.host, ou_lines=ou_lines, config=DEFAULT_CONFIG)
    print(format_report(rep))


if __name__ == "__main__":
    main()

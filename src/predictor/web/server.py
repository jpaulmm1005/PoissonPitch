"""Servidor Flask con API JSON para el predictor de partidos."""
import os
import threading
from typing import List, Optional, Tuple

import pandas as pd
from flask import Flask, jsonify, request

from predictor.config import DEFAULT_CONFIG
from predictor.data import results_loader
from predictor.data import goalscorers_loader
from predictor.ratings.strength import fit_strength, StrengthModel
from predictor.ratings import player_value as pv
from predictor.ratings.squad_value import lineup_strength_delta
from predictor.model import dixon_coles
from predictor.predict import predict_match
from predictor.data.tm_teams import get_team_id
from predictor.data.transfermarkt import fetch_squad
from predictor.markets import blend as blend_mod
from predictor.markets import markets
import predictor.markets.value as value_mod
from predictor.odds import odds

_STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

# Singleton perezoso: el modelo se ajusta una sola vez en la primera petición.
_MODEL: Optional[StrengthModel] = None
_TEAMS: Optional[List[str]] = None
_GOALSCORERS: Optional[pd.DataFrame] = None
# Fecha de referencia (máximo del dataset de resultados) usada para ponderar por recencia.
_REF_DATE: Optional[pd.Timestamp] = None
# Número de partidos en el dataset con el que se ajustó el modelo.
_N_MATCHES: Optional[int] = None
# Caché en memoria del plantel scrapeado por selección.
_SQUAD_CACHE: dict = {}

# Candados: el ajuste del modelo es caro (~varios GB de RAM). Sin candado, varias
# peticiones simultáneas en frío dispararían ajustes en paralelo y saturarían la
# memoria. Estos locks garantizan que cada recurso costoso se calcule una sola vez.
_MODEL_LOCK = threading.Lock()
_GOALSCORERS_LOCK = threading.Lock()
_SQUAD_LOCK = threading.Lock()


def get_model() -> Tuple[StrengthModel, List[str]]:
    """Carga el dataset y ajusta el modelo una sola vez (cacheado, thread-safe)."""
    global _MODEL, _TEAMS, _REF_DATE, _N_MATCHES
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:  # doble verificación dentro del candado
                df = results_loader.load()
                ref_date = df["date"].max()
                model = fit_strength(df, ref_date=ref_date, config=DEFAULT_CONFIG)
                _TEAMS = sorted(set(df["home_team"]) | set(df["away_team"]))
                _REF_DATE = ref_date
                _N_MATCHES = len(df)
                _MODEL = model  # se asigna al final: hasta aquí _MODEL sigue None
    return _MODEL, _TEAMS


def get_goalscorers() -> pd.DataFrame:
    """Carga y cachea el dataset de goleadores una sola vez (thread-safe)."""
    global _GOALSCORERS
    if _GOALSCORERS is None:
        with _GOALSCORERS_LOCK:
            if _GOALSCORERS is None:
                _GOALSCORERS = goalscorers_loader.load()
    return _GOALSCORERS


def get_squad(team: str):
    """Devuelve el plantel (lista de dicts) de una selección, o None.

    Cachea por selección. Un fallo de scraping devuelve None (no rompe la app).
    El candado evita scrapear la misma selección dos veces en paralelo.
    """
    tid = get_team_id(team)
    if tid is None:
        return None
    if team in _SQUAD_CACHE:
        return _SQUAD_CACHE[team]
    with _SQUAD_LOCK:
        if team in _SQUAD_CACHE:  # otra petición pudo cargarlo mientras esperábamos
            return _SQUAD_CACHE[team]
        try:
            players = fetch_squad(tid)
        except Exception:
            return None
        squad = [
            {"name": p.name, "position": p.position, "group": p.group,
             "value_eur": p.value_eur}
            for p in players
        ]
        _SQUAD_CACHE[team] = squad
        return squad


def _lineup_delta(team: str, lineup) -> dict:
    """Calcula el delta de fuerza por once en cancha. Sin once/plantel -> neutro."""
    if not lineup:
        return {"ratio": 1.0, "delta": 0.0}
    squad = get_squad(team)
    if not squad:
        return {"ratio": 1.0, "delta": 0.0}
    on_set = set(lineup)
    squad_values = [p["value_eur"] for p in squad]
    on_pitch_values = [p["value_eur"] for p in squad if p["name"] in on_set]
    return lineup_strength_delta(squad_values, on_pitch_values, DEFAULT_CONFIG)


def _ref_date(gs_df: pd.DataFrame) -> pd.Timestamp:
    """Fecha de referencia para recencia: la del modelo si existe, si no la del dataset de goles."""
    if _REF_DATE is not None:
        return _REF_DATE
    return gs_df["date"].max()


def _info_payload() -> dict:
    """Construye el payload de frescura de datos leyendo los globals actuales."""
    _, team_list = get_model()
    latest = _REF_DATE.date().isoformat() if _REF_DATE is not None else None
    return {
        "latest_match": latest,
        "n_matches": _N_MATCHES,
        "n_teams": len(team_list),
    }


def _coerce_host(value) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        v = value.strip()
        if v == "" or v.lower() == "none":
            return None
        return v
    return None


def create_app() -> Flask:
    app = Flask(__name__, static_folder=_STATIC_DIR, static_url_path="")

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/info")
    def info():
        return jsonify(_info_payload())

    @app.post("/api/refresh")
    def refresh():
        global _MODEL, _TEAMS, _GOALSCORERS, _SQUAD_CACHE
        try:
            with _MODEL_LOCK:
                results_loader.download(force=True)
                goalscorers_loader.download(force=True)
                # Resetear el modelo y caché de goleadores/planteles para forzar refit.
                # _REF_DATE y _N_MATCHES NO se resetean aquí: get_model() los sobreescribe
                # con los nuevos valores al reajustar; en tests, el monkeypatch los conserva.
                _MODEL = None
                _TEAMS = None
                _GOALSCORERS = None
                _SQUAD_CACHE = {}
            # Fuera del lock para evitar deadlock (get_model adquiere _MODEL_LOCK internamente).
            payload = _info_payload()
        except Exception as exc:
            return jsonify({"error": f"no se pudo actualizar: {exc}"}), 502
        payload["refreshed"] = True
        return jsonify(payload)

    @app.get("/api/teams")
    def teams():
        _, team_list = get_model()
        return jsonify({"teams": sorted(team_list)})

    @app.get("/api/scorers")
    def scorers():
        team = request.args.get("team")
        if not isinstance(team, str) or not team.strip():
            return jsonify({"error": "team es requerido"}), 400
        gs_df = get_goalscorers()
        s = pv.goal_shares(gs_df, team, ref_date=_ref_date(gs_df), config=DEFAULT_CONFIG)
        return jsonify({"team": team, "scorers": pv.top_scorers(s, 12)})

    @app.get("/api/squad")
    def squad():
        team = request.args.get("team")
        if not isinstance(team, str) or not team.strip():
            return jsonify({"error": "team es requerido"}), 400
        players = get_squad(team)
        if players is None:
            return jsonify({"team": team, "source": None, "players": [],
                            "best_xi_value": 0})
        ordered = sorted(players, key=lambda p: p["value_eur"], reverse=True)
        best11 = float(sum(p["value_eur"] for p in ordered[:11]))
        return jsonify({"team": team, "source": "transfermarkt",
                        "players": ordered, "best_xi_value": best11})

    @app.post("/api/predict")
    def predict():
        body = request.get_json(silent=True) or {}
        team_a = body.get("team_a")
        team_b = body.get("team_b")
        if not isinstance(team_a, str) or not team_a.strip():
            return jsonify({"error": "team_a es requerido"}), 400
        if not isinstance(team_b, str) or not team_b.strip():
            return jsonify({"error": "team_b es requerido"}), 400

        host = _coerce_host(body.get("host"))
        adj_a = float(body.get("adj_a") or 0.0)
        adj_b = float(body.get("adj_b") or 0.0)
        lines = body.get("lines") or [0.5, 1.5, 2.5, 3.5]

        # Ajuste por once en cancha (valor de mercado), combinado con el slider manual.
        ls_a = _lineup_delta(team_a, body.get("lineup_a") or [])
        ls_b = _lineup_delta(team_b, body.get("lineup_b") or [])
        adj_a += ls_a["delta"]
        adj_b += ls_b["delta"]

        out_a = body.get("out_a") or []
        out_b = body.get("out_b") or []
        gs_df = get_goalscorers()
        ref = _ref_date(gs_df)
        mult_a = pv.attack_multiplier(
            pv.goal_shares(gs_df, team_a, ref_date=ref, config=DEFAULT_CONFIG),
            out_a, DEFAULT_CONFIG)
        mult_b = pv.attack_multiplier(
            pv.goal_shares(gs_df, team_b, ref_date=ref, config=DEFAULT_CONFIG),
            out_b, DEFAULT_CONFIG)

        model, _ = get_model()
        report = predict_match(model, team_a, team_b, host=host,
                               ou_lines=lines, config=DEFAULT_CONFIG,
                               adj_a=adj_a, adj_b=adj_b,
                               attack_mult_a=mult_a, attack_mult_b=mult_b)

        lam_a, lam_b = model.expected_goals(team_a, team_b, host,
                                            adj_a=adj_a, adj_b=adj_b,
                                            attack_mult_a=mult_a, attack_mult_b=mult_b)
        m = dixon_coles.score_matrix(lam_a, lam_b, DEFAULT_CONFIG)
        report["matrix"] = m.tolist()
        report["max_goals"] = DEFAULT_CONFIG.max_goals
        report["attack_mult"] = {"a": mult_a, "b": mult_b}
        report["lineup_strength"] = {
            "a": {"ratio": ls_a["ratio"], "delta": ls_a["delta"]},
            "b": {"ratio": ls_b["ratio"], "delta": ls_b["delta"]},
        }

        # Optional: blend with bookmaker's market odds.
        market_1x2 = body.get("market_1x2")
        if market_1x2 is not None:
            # Validate that all three keys are numeric.
            try:
                mkt = {k: float(market_1x2[k]) for k in ("home", "draw", "away")}
            except (TypeError, KeyError, ValueError):
                return jsonify({"error": "market_1x2 debe tener claves home/draw/away con valores numéricos"}), 400

            # Only apply the market block when all odds are > 1.0 (valid decimal odds).
            if all(v > 1.0 for v in mkt.values()):
                alpha = float(body.get("blend_alpha", 0.5))
                alpha = max(0.0, min(1.0, alpha))
                imp = blend_mod.implied_probs(mkt)
                model_1x2 = report["1x2"]
                blended = blend_mod.blend(model_1x2, imp["probs"], alpha)
                edges = blend_mod.value_edges(model_1x2, imp["probs"])
                report["market"] = {
                    "alpha": alpha,
                    "implied": imp["probs"],
                    "overround": imp["overround"],
                    "blended": blended,
                    "edges": edges,
                    "odds": {
                        "fair": {k: odds.fair_odds(v) for k, v in blended.items()},
                        "commercial": odds.commercial_odds(blended, DEFAULT_CONFIG.margin),
                    },
                }

        # Optional: value bets (EV, edge, Kelly) for bettor.
        market_ou = body.get("market_ou")
        market_btts = body.get("market_btts")

        value_out = {}

        # 1X2 value (reuse already-validated market_1x2 if present)
        if market_1x2 is not None:
            try:
                mkt_1x2 = {k: float(market_1x2[k]) for k in ("home", "draw", "away")}
            except (TypeError, KeyError, ValueError):
                # already caught above; duplicate guard just in case
                return jsonify({"error": "market_1x2 debe tener claves home/draw/away con valores numéricos"}), 400
            r1x2 = report["1x2"]
            value_out["1x2"] = {k: value_mod.value_bet(r1x2[k], mkt_1x2[k]) for k in ("home", "draw", "away")}

        # Over/Under value
        if market_ou is not None:
            try:
                line = float(market_ou["line"])
                ou_over = float(market_ou["over"])
                ou_under = float(market_ou["under"])
            except (TypeError, KeyError, ValueError):
                return jsonify({"error": "market_ou debe tener claves line/over/under con valores numéricos"}), 400
            ou_probs = markets.over_under(m, line)
            value_out["ou"] = {
                "line": line,
                "over": value_mod.value_bet(ou_probs["over"], ou_over),
                "under": value_mod.value_bet(ou_probs["under"], ou_under),
            }

        # BTTS value
        if market_btts is not None:
            try:
                btts_yes = float(market_btts["yes"])
                btts_no = float(market_btts["no"])
            except (TypeError, KeyError, ValueError):
                return jsonify({"error": "market_btts debe tener claves yes/no con valores numéricos"}), 400
            bt = report["btts"]
            value_out["btts"] = {
                "yes": value_mod.value_bet(bt["yes"], btts_yes),
                "no": value_mod.value_bet(bt["no"], btts_no),
            }

        if value_out:
            report["value"] = value_out

        return jsonify(report)

    return app


def main():
    app = create_app()
    app.run(host="127.0.0.1", port=5000, debug=False)


if __name__ == "__main__":
    main()

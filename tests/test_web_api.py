import pandas as pd
import pytest
from predictor.config import DEFAULT_CONFIG
from predictor.ratings.strength import fit_strength
from predictor.web import server


@pytest.fixture
def gs_df():
    rows = [
        ("2025-06-01","Brazil","Chile","Brazil","Star",10,False,False),
        ("2025-06-01","Brazil","Chile","Brazil","Star",20,False,False),
        ("2025-06-05","Brazil","Peru","Brazil","Mid",50,False,False),
    ]
    cols = ["date","home_team","away_team","team","scorer","minute","own_goal","penalty"]
    df = pd.DataFrame(rows, columns=cols); df["date"]=pd.to_datetime(df["date"]); df["own_goal"]=df["own_goal"].astype(bool)
    return df


def _fake_squad():
    return [
        {"name":"Star","position":"Centre-Forward","group":"FWD","value_eur":100_000_000.0},
        {"name":"Keeper","position":"Goalkeeper","group":"GK","value_eur":40_000_000.0},
        {"name":"Backliner","position":"Centre-Back","group":"DEF","value_eur":30_000_000.0},
        {"name":"Mid","position":"Central Midfield","group":"MID","value_eur":20_000_000.0},
        {"name":"Sub","position":"Centre-Forward","group":"FWD","value_eur":2_000_000.0},
    ]


@pytest.fixture
def client(sample_results, gs_df, monkeypatch):
    model = fit_strength(sample_results, ref_date=sample_results["date"].max(), config=DEFAULT_CONFIG)
    teams = sorted(set(sample_results["home_team"]) | set(sample_results["away_team"]))
    monkeypatch.setattr(server, "get_model", lambda: (model, teams))
    monkeypatch.setattr(server, "get_goalscorers", lambda: gs_df)
    monkeypatch.setattr(server, "get_squad", lambda team: _fake_squad() if team in ("Brazil","Chile") else None)
    monkeypatch.setattr(server, "_REF_DATE", pd.Timestamp("2025-06-05"))
    app = server.create_app()
    app.config.update(TESTING=True)
    return app.test_client()


def test_teams_endpoint(client):
    r = client.get("/api/teams")
    assert r.status_code == 200
    data = r.get_json()
    assert "Brazil" in data["teams"] and data["teams"] == sorted(data["teams"])


def test_predict_endpoint_returns_markets_and_matrix(client):
    r = client.post("/api/predict", json={"team_a": "Brazil", "team_b": "Chile", "host": "none"})
    assert r.status_code == 200
    d = r.get_json()
    assert abs(sum(d["1x2"].values()) - 1.0) < 1e-9
    assert "matrix" in d and len(d["matrix"]) == DEFAULT_CONFIG.max_goals + 1
    assert "over_under" in d and "btts" in d and "correct_scores" in d
    # matrix sums to ~1
    s = sum(sum(row) for row in d["matrix"])
    assert abs(s - 1.0) < 1e-6


def test_predict_missing_team_is_400(client):
    r = client.post("/api/predict", json={"team_a": "Brazil"})
    assert r.status_code == 400


def test_adjustment_changes_probabilities(client):
    base = client.post("/api/predict", json={"team_a": "Brazil", "team_b": "Chile", "host": "none"}).get_json()
    adj = client.post("/api/predict", json={"team_a": "Brazil", "team_b": "Chile", "host": "none", "adj_a": 0.4}).get_json()
    assert adj["1x2"]["home"] > base["1x2"]["home"]


def test_scorers_endpoint(client):
    r = client.get("/api/scorers?team=Brazil")
    assert r.status_code == 200
    d = r.get_json()
    names = [s[0] for s in d["scorers"]]
    assert "Star" in names


def test_predict_with_out_player_lowers_home(client):
    base = client.post("/api/predict", json={"team_a":"Brazil","team_b":"Chile","host":"none"}).get_json()
    out = client.post("/api/predict", json={"team_a":"Brazil","team_b":"Chile","host":"none","out_a":["Star"]}).get_json()
    assert out["attack_mult"]["a"] < 1.0
    assert out["1x2"]["home"] < base["1x2"]["home"]


def test_squad_endpoint(client):
    r = client.get("/api/squad?team=Brazil")
    assert r.status_code == 200
    d = r.get_json()
    assert d["source"] == "transfermarkt"
    assert d["players"][0]["value_eur"] >= d["players"][-1]["value_eur"]  # sorted desc
    assert d["best_xi_value"] > 0


def test_squad_endpoint_unmapped_team(client):
    r = client.get("/api/squad?team=Atlantis")
    assert r.status_code == 200
    assert r.get_json()["source"] is None


def test_predict_weaker_lineup_lowers_team(client):
    base = client.post("/api/predict", json={"team_a":"Brazil","team_b":"Chile","host":"none"}).get_json()
    # Brazil fields a weak XI (drop the Star, keep cheap subs)
    weak = client.post("/api/predict", json={"team_a":"Brazil","team_b":"Chile","host":"none",
            "lineup_a":["Sub","Keeper","Backliner","Mid"]}).get_json()
    assert weak["lineup_strength"]["a"]["delta"] < 0
    assert weak["1x2"]["home"] < base["1x2"]["home"]


def test_predict_with_market_odds_blends(client):
    r = client.post("/api/predict", json={"team_a":"Brazil","team_b":"Chile","host":"none",
        "market_1x2": {"home": 1.90, "draw": 3.40, "away": 4.00}, "blend_alpha": 0.5})
    assert r.status_code == 200
    d = r.get_json()
    assert "market" in d
    m = d["market"]
    assert abs(sum(m["implied"].values()) - 1.0) < 1e-9
    assert abs(sum(m["blended"].values()) - 1.0) < 1e-9
    assert set(m["edges"].keys()) == {"home","draw","away"}
    assert "fair" in m["odds"] and "commercial" in m["odds"]

def test_predict_without_market_has_no_block(client):
    r = client.post("/api/predict", json={"team_a":"Brazil","team_b":"Chile","host":"none"})
    assert r.status_code == 200
    assert "market" not in r.get_json()

def test_predict_bad_market_odds_400(client):
    r = client.post("/api/predict", json={"team_a":"Brazil","team_b":"Chile","host":"none",
        "market_1x2": {"home": "abc", "draw": 3.4, "away": 4.0}})
    assert r.status_code == 400


def test_predict_value_1x2(client):
    r = client.post("/api/predict", json={"team_a":"Brazil","team_b":"Chile","host":"none",
        "market_1x2": {"home": 1.50, "draw": 4.0, "away": 7.0}})
    assert r.status_code == 200
    v = r.get_json()["value"]["1x2"]
    assert set(v.keys()) == {"home","draw","away"}
    assert "ev" in v["home"] and "is_value" in v["home"] and "kelly" in v["home"]

def test_predict_value_ou_and_btts(client):
    r = client.post("/api/predict", json={"team_a":"Brazil","team_b":"Chile","host":"none",
        "market_ou": {"line": 2.5, "over": 1.90, "under": 1.90},
        "market_btts": {"yes": 2.00, "no": 1.80}})
    assert r.status_code == 200
    d = r.get_json()["value"]
    assert d["ou"]["line"] == 2.5 and "over" in d["ou"] and "is_value" in d["ou"]["over"]
    assert "yes" in d["btts"] and "ev" in d["btts"]["yes"]

def test_predict_value_bad_odds_400(client):
    r = client.post("/api/predict", json={"team_a":"Brazil","team_b":"Chile","host":"none",
        "market_btts": {"yes": "abc", "no": 1.8}})
    assert r.status_code == 400

def test_predict_no_market_no_value(client):
    r = client.post("/api/predict", json={"team_a":"Brazil","team_b":"Chile","host":"none"})
    assert "value" not in r.get_json()


def test_info_endpoint(client, monkeypatch):
    import pandas as pd
    monkeypatch.setattr(server, "_REF_DATE", pd.Timestamp("2026-06-02"))
    monkeypatch.setattr(server, "_N_MATCHES", 49296)
    r = client.get("/api/info")
    assert r.status_code == 200
    d = r.get_json()
    assert d["latest_match"] == "2026-06-02"
    assert d["n_matches"] == 49296
    assert d["n_teams"] >= 1


def test_refresh_endpoint(client, monkeypatch):
    import pandas as pd
    calls = {"results": 0, "goalscorers": 0}
    monkeypatch.setattr(server.results_loader, "download", lambda force=False: calls.__setitem__("results", calls["results"]+1))
    monkeypatch.setattr(server.goalscorers_loader, "download", lambda force=False: calls.__setitem__("goalscorers", calls["goalscorers"]+1))
    monkeypatch.setattr(server, "_REF_DATE", pd.Timestamp("2026-06-05"))
    monkeypatch.setattr(server, "_N_MATCHES", 49300)
    r = client.post("/api/refresh")
    assert r.status_code == 200
    d = r.get_json()
    assert d["refreshed"] is True
    assert d["latest_match"] == "2026-06-05"
    assert calls["results"] == 1 and calls["goalscorers"] == 1

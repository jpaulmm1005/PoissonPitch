"""Descarga, cachea y carga el dataset de resultados internacionales."""
import os
import pandas as pd
import requests

RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
DEFAULT_CACHE = os.path.join("data_cache", "results.csv")

REQUIRED_COLS = ["date", "home_team", "away_team", "home_score",
                 "away_score", "tournament", "city", "country", "neutral"]


def load_from_path(path: str) -> pd.DataFrame:
    """Carga y normaliza un CSV de resultados ya en disco."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV de resultados sin columnas requeridas: {missing}")
    df = df[REQUIRED_COLS].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "home_score", "away_score"])
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["neutral"] = df["neutral"].astype(bool)
    return df.sort_values("date").reset_index(drop=True)


def download(cache_path: str = DEFAULT_CACHE, force: bool = False) -> str:
    """Descarga el CSV a la caché si no existe (o si force=True)."""
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    if force or not os.path.exists(cache_path):
        resp = requests.get(RESULTS_URL, timeout=60)
        resp.raise_for_status()
        with open(cache_path, "wb") as f:
            f.write(resp.content)
    return cache_path


def load(cache_path: str = DEFAULT_CACHE) -> pd.DataFrame:
    """Descarga si hace falta y devuelve el DataFrame normalizado."""
    download(cache_path)
    return load_from_path(cache_path)

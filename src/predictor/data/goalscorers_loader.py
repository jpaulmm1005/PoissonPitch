"""Descarga, cachea y carga el dataset de goleadores internacionales."""
import os
import pandas as pd
import requests

GOALSCORERS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/goalscorers.csv"
DEFAULT_CACHE = os.path.join("data_cache", "goalscorers.csv")

REQUIRED_COLS = ["date", "home_team", "away_team", "team",
                 "scorer", "minute", "own_goal", "penalty"]


def _to_bool(series: pd.Series) -> pd.Series:
    """Coacciona a bool tolerando strings ('True'/'False') del round-trip de CSV."""
    if series.dtype == bool:
        return series
    return series.map(lambda v: str(v).strip().lower() in ("true", "1", "1.0")).astype(bool)


def load_from_path(path: str) -> pd.DataFrame:
    """Carga y normaliza un CSV de goleadores ya en disco."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV de goleadores sin columnas requeridas: {missing}")
    df = df[REQUIRED_COLS].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["own_goal"] = _to_bool(df["own_goal"])
    df["penalty"] = _to_bool(df["penalty"])
    df = df.dropna(subset=["date", "scorer"])
    return df.sort_values("date").reset_index(drop=True)


def download(cache_path: str = DEFAULT_CACHE, force: bool = False) -> str:
    """Descarga el CSV a la caché si no existe (o si force=True)."""
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    if force or not os.path.exists(cache_path):
        resp = requests.get(GOALSCORERS_URL, timeout=60)
        resp.raise_for_status()
        with open(cache_path, "wb") as f:
            f.write(resp.content)
    return cache_path


def load(cache_path: str = DEFAULT_CACHE) -> pd.DataFrame:
    """Descarga si hace falta y devuelve el DataFrame normalizado."""
    download(cache_path)
    return load_from_path(cache_path)

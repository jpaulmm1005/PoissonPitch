"""Scraper del plantel de una selección en Transfermarkt (con caché en disco).

Obtiene los jugadores convocados y su valor de mercado para poder estimar
cuánto talento hay realmente en cancha cuando el usuario arma el once.
"""
import json
import os
import re
import time
from dataclasses import dataclass, asdict
from typing import List

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.transfermarkt.us/x/startseite/verein/{id}"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}
CACHE_DIR = os.path.join("data_cache", "squads")


@dataclass
class Player:
    name: str
    position: str
    group: str  # "GK" | "DEF" | "MID" | "FWD"
    value_eur: float = 0.0


def parse_market_value(text: str) -> float:
    """Convierte '€105.00m'->105_000_000, '€700k'->700_000, '-'/''/'€0'->0.0.

    Es tolerante con el símbolo de moneda (que puede venir mal codificado),
    separadores de miles y sufijos m/k en cualquier mayúscula/minúscula.
    """
    if text is None:
        return 0.0
    t = text.strip()
    if not t or t in ("-", "?"):
        return 0.0
    low = t.lower()
    mult = 1.0
    if low.endswith("m"):
        mult = 1_000_000.0
        low = low[:-1]
    elif low.endswith("k") or low.endswith("th."):
        mult = 1_000.0
        low = low[:-3] if low.endswith("th.") else low[:-1]
    elif low.endswith("bn"):
        mult = 1_000_000_000.0
        low = low[:-2]
    # Dejar solo dígitos, punto y coma; quitar moneda y cualquier ruido.
    num = re.sub(r"[^0-9.,]", "", low)
    if not num:
        return 0.0
    # Cuando hay sufijo (m/k) el punto es separador decimal y la coma de miles.
    if mult != 1.0:
        num = num.replace(",", "")
    else:
        # Sin sufijo: la coma suele ser separador de miles ('1,234,567').
        if "," in num and "." in num:
            num = num.replace(",", "")
        elif "," in num:
            # '1,234' -> miles; '12,5' improbable aquí, asumimos miles.
            num = num.replace(",", "")
    try:
        val = float(num) * mult
    except ValueError:
        return 0.0
    return val


def position_group(position: str) -> str:
    """Mapea la posición de Transfermarkt a GK/DEF/MID/FWD."""
    if not position:
        return "MID"
    p = position.strip().lower()
    if "goalkeeper" in p:
        return "GK"
    if "midfield" in p:
        return "MID"
    if "back" in p or "defender" in p:
        return "DEF"
    if any(k in p for k in ("winger", "striker", "forward", "attack")):
        return "FWD"
    return "MID"


def parse_squad(html: str) -> List[Player]:
    """Parsea la tabla de plantel (table.items) y devuelve los jugadores."""
    soup = BeautifulSoup(html, "lxml")
    table = soup.select_one("table.items")
    if table is None:
        return []
    players: List[Player] = []
    rows = table.select("tbody > tr")
    for tr in rows:
        # Nombre: enlace del jugador en la celda principal.
        name_a = tr.select_one("td.hauptlink a")
        if name_a is None:
            # Respaldo: cualquier enlace a perfil de jugador con título.
            name_a = tr.select_one('a[href*="/profil/spieler/"]')
        if name_a is None:
            continue  # No es una fila de jugador.
        name = name_a.get_text(strip=True) or name_a.get("title", "").strip()
        if not name:
            continue

        # Posición: segunda fila de la inline-table, o el title del dorsal.
        position = ""
        inline = tr.select_one("table.inline-table")
        if inline is not None:
            inner_rows = inline.select("tr")
            if len(inner_rows) >= 2:
                pos_td = inner_rows[-1].select_one("td")
                if pos_td is not None:
                    position = pos_td.get_text(strip=True)
        if not position:
            dorsal = tr.select_one("td[title]")
            if dorsal is not None:
                position = dorsal.get("title", "").strip()

        # Valor de mercado: última celda derecha enlazada.
        value = 0.0
        mv_cells = tr.select("td.rechts.hauptlink a")
        if not mv_cells:
            mv_cells = tr.select("td.rechts a")
        if mv_cells:
            value = parse_market_value(mv_cells[-1].get_text(strip=True))

        players.append(Player(
            name=name,
            position=position,
            group=position_group(position),
            value_eur=value,
        ))
    return players


def _cache_path(verein_id: str, cache_dir: str) -> str:
    return os.path.join(cache_dir, f"{verein_id}.json")


def _is_fresh(path: str, ttl_days: int) -> bool:
    if not os.path.exists(path):
        return False
    age_seconds = time.time() - os.path.getmtime(path)
    return age_seconds <= ttl_days * 86400


def _read_cache(path: str) -> list | None:
    """Lee un archivo de caché JSON y devuelve su contenido como lista.

    Devuelve ``None`` si el archivo no existe, está vacío o está corrupto
    (``ValueError``/``OSError``), en cuyo caso el llamador debe ignorar la
    caché y re-descargar.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (ValueError, OSError):
        return None


def fetch_squad(verein_id: str, cache_dir: str = CACHE_DIR,
                force: bool = False, ttl_days: int = 7) -> List[Player]:
    """Devuelve el plantel; usa caché fresca si existe, si no descarga y parsea.

    Lanza una excepción clara si la descarga falla o el parseo queda vacío.
    """
    verein_id = str(verein_id)
    path = _cache_path(verein_id, cache_dir)
    if not force and _is_fresh(path, ttl_days):
        data = _read_cache(path)
        if data is not None:
            return [Player(**d) for d in data]
        # cache corrupted / unreadable -> fall through to re-fetch

    url = BASE_URL.format(id=verein_id)
    try:
        resp = requests.get(url, headers=HEADERS, timeout=60)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"No se pudo descargar el plantel de Transfermarkt (id={verein_id}): {exc}"
        ) from exc

    players = parse_squad(resp.text)
    if not players:
        raise RuntimeError(
            f"El plantel de Transfermarkt vino vacío o ilegible (id={verein_id})."
        )

    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([asdict(p) for p in players], f, ensure_ascii=False, indent=2)
    return players

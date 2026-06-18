# Predictor Mundial 2026 (v1)

Probabilidades y cuotas para partidos de selecciones, con datos gratuitos.

## Instalación
El paquete vive en `src/`, así que instálalo en modo editable (esto deja
`predictor` importable desde cualquier carpeta y crea el comando `predictor`):
```bash
pip install -e .
```

## Uso
```bash
predictor "Brazil" "Argentina"
predictor "Mexico" "Germany" --host Mexico --lines 1.5,2.5,3.5
# equivalente:
python -m predictor.cli.main "Brazil" "Argentina"
```

La primera ejecución descarga y cachea el dataset de resultados en `data_cache/`.

## Mercados
1X2, doble oportunidad, over/under, BTTS, marcadores exactos, goles esperados,
con cuota justa (1/prob) y cuota comercial (con margen configurable en `config.py`).

## Validación
```python
from predictor.data import results_loader
from predictor.validation import backtest
df = results_loader.load()
print(backtest.run_backtest(df, cutoff_date="2022-11-20", from_date="2022-11-20"))
```

## Limitaciones
- Solo mercados de equipo/partido (no props de jugador ni corners/tarjetas en v1).
- Calidad depende de la cantidad de partidos recientes de cada selección.

"""Funciones estadísticas compartidas por los notebooks del Experimento B (Issue 111).

Copiadas sin cambios, con sus firmas, valores por defecto y docstrings, en respaldo-antes-de-limpieza:
- ``top_ranked`` y ``format_p_value``: src/desercion/experimento_a/metricas.py (respaldo-antes-de-limpieza);
- ``percentile_interval`` y ``bootstrap_p_value``: src/desercion/experimento_a/remuestreo.py (respaldo-antes-de-limpieza);
- ``RANDOM_STATE``: src/desercion/experimento_a/constantes.py (respaldo-antes-de-limpieza).
Las secciones y decisiones que citan se refieren a docs/plan_accion_experimento_a.md en respaldo-antes-de-limpieza.
"""

from typing import Final

import numpy as np
import pandas as pd

# Semilla fija de los desempates de ``top_ranked``. El notebook 3.1 B la llama sin indicarla.
RANDOM_STATE: Final = 42

P_VALUE_FLOOR = 0.001  # por debajo se muestra "< 0.001" (sección 5.8, Issue 62)


def top_ranked(score: np.ndarray, fraction: float, random_state: int = RANDOM_STATE) -> np.ndarray:
    """Posiciones de los estudiantes llamados: la fracción con mayor puntaje.

    Sección 5.2, decisión 5: se llama a k = round(n · fracción) estudiantes. Los empates se
    ordenan al azar con una semilla fija; el generador se crea en cada llamada, así que el
    mismo puntaje da siempre la misma lista.

    ``round`` de Python lleva los ,5 al par más cercano (73,5 da 74 y 2,5 da 2). No afecta los
    tamaños usados: al 10 %, 734 da 73, y 293 y 294 dan 29 (Issue 84).
    """
    k = round(len(score) * fraction)
    tie_breaker = np.random.default_rng(random_state).random(len(score))
    return np.lexsort((tie_breaker, -score))[:k]


def format_p_value(p_value: float) -> str:
    """Valor p con 3 decimales, o "< 0.001" si es menor (sección 5.8, Issue 62)."""
    return f"< {P_VALUE_FLOOR}" if p_value < P_VALUE_FLOOR else f"{p_value:.3f}"


def percentile_interval(samples: pd.Series, confidence: float) -> tuple[float, float]:
    """Intervalo por percentiles de las pruebas alternativas (sección 5.3, decisión 2)."""
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(samples, [tail, 100 - tail])
    return float(low), float(high)


def bootstrap_p_value(differences: np.ndarray | pd.Series) -> float:
    """Valor p bilateral de una diferencia con las pruebas alternativas (Davison y Hinkley, 1997).

    p = mín(1; 2 · mín(#{d* ≤ 0} + 1; #{d* ≥ 0} + 1) / (B + 1)), con B pruebas alternativas.
    Las diferencias iguales a cero cuentan en las dos colas (sección 5.8, Issue 62).
    """
    values = np.asarray(differences)
    at_or_below = int((values <= 0).sum()) + 1
    at_or_above = int((values >= 0).sum()) + 1
    return min(1.0, 2 * min(at_or_below, at_or_above) / (len(values) + 1))

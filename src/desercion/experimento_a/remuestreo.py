"""Remuestreo de estudiantes e intervalos del Experimento A.

Las secciones y decisiones citadas se refieren a ``docs/plan_accion_experimento_a.md``.
"""

import numpy as np
import pandas as pd


def resample_students(records: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Una prueba alternativa: estudiantes sorteados con reemplazo, con todos sus registros.

    Sección 5.3, decisión 2, y sección 5.6, decisión 5: se sortea al estudiante y no al
    registro, para que sus dos semestres queden juntos. El generador avanza en cada llamada, así
    que con la misma semilla las 2.000 pruebas alternativas salen siempre iguales.
    """
    students = records["student_id"].unique()
    drawn = pd.Series(rng.choice(students, size=len(students), replace=True), name="student_id")
    return drawn.to_frame().merge(records, on="student_id", how="left")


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


def read_interval(low: float, high: float, labels: tuple[str, str, str]) -> str:
    """Lectura de un intervalo de diferencia (sección 5.3, decisión 3).

    `labels` son, en orden, las lecturas cuando el intervalo queda completo por encima de cero,
    completo por debajo de cero y cuando incluye el cero.
    """
    if low > 0:
        return labels[0]
    if high < 0:
        return labels[1]
    return labels[2]

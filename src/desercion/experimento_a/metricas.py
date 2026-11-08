"""Métricas del Experimento A: llamadas al porcentaje de mayor riesgo y calibración.

Las secciones y decisiones citadas se refieren a ``docs/plan_accion_experimento_a.md``.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support

from desercion.experimento_a.constantes import CLASS_FRACTION, CLASSES, LOGIT_CLIP, RANDOM_STATE


def top_ranked(score: np.ndarray, fraction: float, random_state: int = RANDOM_STATE) -> np.ndarray:
    """Posiciones de los estudiantes llamados: la fracción con mayor puntaje.

    Sección 5.2, decisión 5: se llama a k = round(n · fracción) estudiantes. Los empates se
    ordenan al azar con una semilla fija; el generador se crea en cada llamada, así que el
    mismo puntaje da siempre la misma lista.
    """
    k = round(len(score) * fraction)
    tie_breaker = np.random.default_rng(random_state).random(len(score))
    return np.lexsort((tie_breaker, -score))[:k]


def top_k_metrics(
    target: np.ndarray,
    score: np.ndarray,
    fraction: float,
    include_f1: bool = True,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    """Desertores encontrados, Precision, Recall y F1-score al llamar a una fracción.

    Sección 5.2, decisión 5 (notebook 5.1, sin F1-score) y sección 5.5, decisión 8
    (notebook 5.3, con F1-score). Las claves conservan los nombres guardados.
    """
    called = top_ranked(score, fraction, random_state)
    hits = float(target[called].sum())
    precision, recall = hits / len(called), hits / target.sum()
    label = f"{fraction:.0%}"
    metrics = {
        f"casos_{label}": hits,
        f"precision_{label}": precision,
        f"exhaustividad_{label}": recall,
    }
    if include_f1:
        metrics[f"f1_{label}"] = 2 * precision * recall / (precision + recall) if hits else 0.0
    return metrics


def class_metrics(
    target: np.ndarray,
    score: np.ndarray,
    fraction: float = CLASS_FRACTION,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    """Precision, Recall y F1-score de cada clase al llamar al 10 % de mayor riesgo.

    Sección 5.7, decisión 3: un estudiante llamado cuenta como predicción de deserción y uno
    no llamado, como no deserción.
    """
    called = np.zeros(len(target), dtype=int)
    called[top_ranked(score, fraction, random_state)] = 1
    precision, recall, f1, _ = precision_recall_fscore_support(
        target, called, labels=list(CLASSES), zero_division=0
    )
    metrics: dict[str, float] = {}
    for position, name in enumerate(CLASSES.values()):
        metrics[f"{name}__precision"] = float(precision[position])
        metrics[f"{name}__exhaustividad"] = float(recall[position])
        metrics[f"{name}__f1"] = float(f1[position])
    return metrics


def calibration_slope(target: np.ndarray, probability: np.ndarray) -> float:
    """Pendiente de calibración: 1 es ideal; menor que 1, probabilidades demasiado extremas.

    Regresión logística sin penalización de la deserción sobre el logit de la probabilidad
    (sección 5.2, decisión 3; sección 5.3, decisión 4; sección 5.5, decisión 8).
    """
    clipped = np.clip(probability, LOGIT_CLIP, 1 - LOGIT_CLIP)
    logit = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    return float(LogisticRegression(C=np.inf).fit(logit, target).coef_[0][0])


def corrected_variance(values: np.ndarray | pd.Series, n_folds: int) -> float:
    """Varianza del promedio corregida para validación cruzada repetida (Nadeau y Bengio, 2003).

    Vale (1/n + 1/(k - 1)) · varianza muestral, con n mediciones y k grupos. El segundo término
    agrega la incertidumbre que la varianza ingenua (solo 1/n) pasa por alto: las mediciones no
    son independientes porque las partes de entrenamiento se solapan entre grupos (sección 5.2,
    decisión 2; sección 5.5, decisión 9). Usa la varianza del propio objeto (numpy en 5.1,
    pandas en 5.3) para no cambiar ningún decimal de los resultados guardados.
    """
    return float((1 / len(values) + 1 / (n_folds - 1)) * values.var(ddof=1))

"""Métricas del Experimento A: llamadas al porcentaje de mayor riesgo y calibración.

Las secciones y decisiones citadas se refieren a ``docs/plan_accion_experimento_a.md``.
"""

import math

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support

from desercion.experimento_a.constantes import CLASS_FRACTION, CLASSES, LOGIT_CLIP, RANDOM_STATE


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


def tied_hits_distribution(target: np.ndarray, score: np.ndarray, fraction: float) -> pd.Series:
    """Distribución exacta de los casos encontrados al llamar a k = round(n · fracción).

    Issue 86. Los estudiantes estrictamente por encima del corte (el puntaje del lugar k) se llaman
    siempre. Entre los empatados en el corte, los cupos que quedan se reparten al azar, como hace
    ``top_ranked`` con cualquier semilla, así que los casos que entran siguen una hipergeométrica
    (N empatados, K casos entre ellos, m cupos). Devuelve la probabilidad de cada número total de
    casos encontrados (el índice), sin semillas. El valor esperado es la suma del índice por su
    probabilidad, y el mínimo y el máximo son los extremos del índice.
    """
    target, score = np.asarray(target), np.asarray(score, dtype=float)
    if np.isnan(score).any():
        raise ValueError("Hay puntajes vacíos")
    k = round(len(score) * fraction)
    if k == 0:
        return pd.Series([1.0], index=[0], name="probabilidad")
    cut = np.sort(score)[::-1][k - 1]
    above, tied = score > cut, score == cut
    hits_above = int(target[above].sum())
    n_tied, cases_tied, slots = int(tied.sum()), int(target[tied].sum()), k - int(above.sum())
    support = np.arange(max(0, slots - (n_tied - cases_tied)), min(cases_tied, slots) + 1)
    probability = hypergeom(M=n_tied, n=cases_tied, N=slots).pmf(support)
    return pd.Series(probability, index=hits_above + support, name="probabilidad")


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


def corrected_p_value(differences: np.ndarray | pd.Series, n_folds: int) -> float:
    """Valor p bilateral de la prueba t corregida de Nadeau y Bengio (2003).

    t = promedio / √(varianza corregida) y p = 2 · (1 - F(|t|)), con F la t de Student de n - 1
    grados de libertad: la misma del intervalo corregido de 5.1 y 5.3, así que p < 0,05 si y
    solo si ese intervalo del 95 % excluye el cero. Si todas las diferencias son cero, p = 1
    (sección 5.8, Issue 62).
    """
    mean = float(differences.mean())
    variance = corrected_variance(differences, n_folds)
    if variance == 0:
        return 1.0 if mean == 0 else 0.0
    t_statistic = mean / math.sqrt(variance)
    return float(2 * student_t.sf(abs(t_statistic), len(differences) - 1))


P_VALUE_FLOOR = 0.001  # por debajo se muestra "< 0.001" (sección 5.8, Issue 62)


def format_p_value(p_value: float) -> str:
    """Valor p con 3 decimales, o "< 0.001" si es menor (sección 5.8, Issue 62)."""
    return f"< {P_VALUE_FLOOR}" if p_value < P_VALUE_FLOOR else f"{p_value:.3f}"


def riley_max_parameters(
    n_records: int, n_events: int, r2_fraction: float, shrinkage: float = 0.9
) -> float:
    """Cuántos parámetros puede estimar un modelo con estos datos sin sobreajustarse.

    Criterio 1 de Riley y colaboradores (2020), "Calculating the sample size required for
    developing a clinical prediction model", BMJ 368, m441. Con pocos casos, un modelo con
    muchos parámetros aprende ruido y sus efectos salen exagerados. El criterio da el máximo de
    parámetros para que el encogimiento esperado de los coeficientes sea al menos `shrinkage`
    (0,9: los efectos estimados se exageran como mucho un 10 %). `r2_fraction` es la parte del
    R² de Cox-Snell máximo que se espera que explique el modelo. Sección 4, decisión 4.
    """
    prevalence = n_events / n_records
    log_likelihood_null = n_events * math.log(prevalence) + (n_records - n_events) * math.log(
        1 - prevalence
    )
    max_r2 = 1 - math.exp(2 * log_likelihood_null / n_records)
    expected_r2 = r2_fraction * max_r2
    return n_records * (shrinkage - 1) * math.log(1 - expected_r2 / shrinkage)

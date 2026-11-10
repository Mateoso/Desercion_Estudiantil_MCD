"""Stacking del Experimento A: seis modelos base sin balanceo y un modelo jefe.

Es el análisis complementario de la sección 5.6 de ``docs/plan_accion_experimento_a.md``; las
decisiones citadas se refieren a esa sección.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from desercion.experimento_a.constantes import ALGORITHMS, LOGIT_CLIP, N_INNER_FOLDS, RANDOM_STATE
from desercion.experimento_a.datos import FeatureSets
from desercion.experimento_a.modelos import build_model

# Decisión 1: los seis algoritmos sin balanceo, todos, sin filtrar por su resultado en 5.3.
BASE_CANDIDATES = [f"sin_balanceo__{algorithm}" for algorithm in ALGORITHMS]


def fit_base(candidate: str, features: FeatureSets, training: pd.DataFrame) -> Any:
    """Un modelo base con su búsqueda de perillas de la sección 5.5 (decisión 1)."""
    model = build_model(candidate.removeprefix("sin_balanceo__"), features)
    model.fit(training, training["desercion"], groups=training["student_id"])
    return model


def to_logit(scores: pd.DataFrame) -> np.ndarray:
    """Probabilidades de los modelos base en escala logit, la entrada del jefe (decisión 1)."""
    clipped = np.clip(scores.to_numpy(dtype=float), LOGIT_CLIP, 1 - LOGIT_CLIP)
    return np.asarray(np.log(clipped / (1 - clipped)))


def out_of_fold_scores(training: pd.DataFrame, features: FeatureSets) -> pd.DataFrame:
    """Predicción de cada modelo base sobre estudiantes que no vio (decisión 2).

    La parte de entrenamiento se divide en 3 grupos por estudiante; cada grupo se predice con
    modelos entrenados con los otros dos.
    """
    splitter = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = pd.DataFrame(index=training.index, columns=BASE_CANDIDATES, dtype=float)
    splits = splitter.split(training, training["desercion"], groups=training["student_id"])
    for fit_index, predict_index in splits:
        part, held_out = training.iloc[fit_index], training.iloc[predict_index]
        for base in BASE_CANDIDATES:
            model = fit_base(base, features, part)
            scores.loc[held_out.index, base] = model.predict_proba(held_out)[:, 1]
    return scores


class StackedModel:
    """Modelos base entrenados con toda la parte de entrenamiento y el modelo jefe.

    ``best_params_`` guarda el peso del jefe para cada modelo base, que se reporta
    (decisión 3).
    """

    def __init__(self, bases: dict[str, Any], leader: LogisticRegression) -> None:
        self.bases = bases
        self.leader = leader
        self.best_params_ = {
            f"peso__{base}": float(weight)
            for base, weight in zip(BASE_CANDIDATES, leader.coef_[0], strict=True)
        }

    def predict_proba(self, data: pd.DataFrame) -> np.ndarray:
        """Probabilidad del jefe a partir de las probabilidades de los modelos base."""
        scores = pd.DataFrame(
            {base: model.predict_proba(data)[:, 1] for base, model in self.bases.items()},
            index=data.index,
        )
        return np.asarray(self.leader.predict_proba(to_logit(scores)))


def fit_stacking(training: pd.DataFrame, features: FeatureSets) -> StackedModel:
    """El jefe aprende con predicciones fuera de muestra y después los modelos base se
    reentrenan con toda la parte de entrenamiento (decisión 2)."""
    leader = LogisticRegression(max_iter=1000)
    leader.fit(to_logit(out_of_fold_scores(training, features)), training["desercion"])
    bases = {base: fit_base(base, features, training) for base in BASE_CANDIDATES}
    return StackedModel(bases, leader)

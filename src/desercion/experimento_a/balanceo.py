"""Balanceo por momento y corrección de probabilidades del Experimento A.

Las secciones y decisiones citadas se refieren a ``docs/plan_accion_experimento_a.md``.
"""

from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.base import BaseEstimator

from desercion.experimento_a.constantes import (
    BALANCE_RATIO,
    LOGIT_CLIP,
    PERIOD_1,
    PERIOD_2,
    PERIOD_FLAG,
    RANDOM_STATE,
    SMOTE_NEIGHBORS,
)
from desercion.experimento_a.datos import FeatureSets


class PeriodSMOTENC(BaseEstimator):  # type: ignore[misc]
    """SMOTENC por separado en cada momento (sección 5.5, decisión 3).

    Se balancea cada momento por separado porque balancear los dos juntos mezclaría registros
    con y sin notas del primer semestre. Las variables numéricas se llevan a la misma escala
    para buscar vecinos y luego vuelven a su escala original. Las categóricas y las de sí o no
    se tratan como categorías. En el periodo 1, las variables del primer semestre no
    participan y quedan vacías en los registros creados, como en los reales. Los grupos de
    variables son un parámetro para que ``clone`` de scikit-learn los copie.

    Con ``normalize=False`` (orden de la directora, sección 5.14, Issue 95) las numéricas ya
    llegan escaladas por ``NumericScaler``: se buscan los vecinos con esa escala y los registros
    creados se quedan en ella.
    """

    def __init__(
        self,
        features: FeatureSets,
        sampling_strategy: float = BALANCE_RATIO,
        k_neighbors: int = SMOTE_NEIGHBORS,
        random_state: int = RANDOM_STATE,
        normalize: bool = True,
    ) -> None:
        self.features = features
        self.sampling_strategy = sampling_strategy
        self.k_neighbors = k_neighbors
        self.random_state = random_state
        self.normalize = normalize

    def _resample_period(
        self, data: pd.DataFrame, target: np.ndarray, period: int
    ) -> tuple[pd.DataFrame, np.ndarray]:
        sets = self.features
        numeric = sets.numeric_entry + (sets.numeric_first_semester if period == PERIOD_2 else [])
        boolean = [c for c in sets.boolean if c != PERIOD_FLAG]
        if period == PERIOD_1:
            boolean = [c for c in boolean if c not in sets.boolean_first_semester]
        categories = sets.categorical + boolean
        mean = data[numeric].mean()
        std = data[numeric].std().replace(0, 1)
        if not self.normalize:  # ya escaladas: (x - 0) / 1 y x · 1 + 0 las dejan iguales
            mean = pd.Series(0.0, index=numeric)
            std = pd.Series(1.0, index=numeric)
        work = pd.concat([(data[numeric] - mean) / std, data[categories].astype(str)], axis=1)
        sampler = SMOTENC(
            categorical_features=list(range(len(numeric), len(numeric) + len(categories))),
            sampling_strategy=self.sampling_strategy,
            k_neighbors=self.k_neighbors,
            random_state=self.random_state,
        )
        resampled, resampled_target = sampler.fit_resample(work, target)
        created = resampled.iloc[len(work) :]
        new_rows = pd.DataFrame(index=range(len(created)), columns=data.columns, dtype=float)
        new_rows[numeric] = created[numeric].to_numpy() * std.to_numpy() + mean.to_numpy()
        for column in boolean:
            new_rows[column] = created[column].astype(float).to_numpy()
        new_rows[PERIOD_FLAG] = float(period == PERIOD_2)
        new_rows["periodo"] = period
        new_rows["student_id"] = -1  # registro creado: no pertenece a ningún estudiante real
        new_rows["desercion"] = 1
        new_rows = new_rows.astype({"periodo": int, "student_id": int, "desercion": int})
        for column in sets.categorical:
            new_rows[column] = created[column].to_numpy()
            new_rows[column] = new_rows[column].astype(data[column].dtype)
        combined = pd.concat([data, new_rows], ignore_index=True)
        return combined, np.asarray(resampled_target)

    def fit_resample(self, data: pd.DataFrame, target: Any) -> tuple[pd.DataFrame, np.ndarray]:
        """Devuelve los registros reales más los desertores creados en cada momento."""
        target = np.asarray(target)
        pieces = [
            self._resample_period(
                data.loc[(data["periodo"] == period).to_numpy()].reset_index(drop=True),
                target[(data["periodo"] == period).to_numpy()],
                period,
            )
            for period in (PERIOD_1, PERIOD_2)
        ]
        return (
            pd.concat([p[0] for p in pieces], ignore_index=True),
            np.concatenate([p[1] for p in pieces]),
        )


def real_odds(data: pd.DataFrame) -> dict[int, float]:
    """Chances reales de deserción por momento en una parte de entrenamiento (sección 5.5,
    decisión 4)."""
    rates = data.groupby("periodo")["desercion"].mean()
    return {int(period): float(rate / (1 - rate)) for period, rate in rates.items()}


def correct_probability(
    probability: np.ndarray,
    period: np.ndarray,
    odds: dict[int, float],
    balance_ratio: float = BALANCE_RATIO,
) -> np.ndarray:
    """Corrige por momento la probabilidad de un modelo balanceado (sección 5.5, decisión 4).

    Fórmula de cambio de proporción (Saerens y colaboradores, 2002): las chances del modelo se
    multiplican por las chances reales y se dividen entre las chances tras balancear
    (``balance_ratio``: 0,25, o 0,50 en el notebook 5.7, sección 5.13).
    """
    clipped = np.clip(probability, LOGIT_CLIP, 1 - LOGIT_CLIP)
    factor = np.array([odds[int(p)] for p in period]) / balance_ratio
    corrected_odds = clipped / (1 - clipped) * factor
    return np.asarray(corrected_odds / (1 + corrected_odds))

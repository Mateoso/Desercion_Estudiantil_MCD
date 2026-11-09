"""Grupos de la validación cruzada repetida del Experimento A.

Las secciones y decisiones citadas se refieren a ``docs/plan_accion_experimento_a.md``.
"""

import pandas as pd
from sklearn.model_selection import StratifiedKFold


def student_strata(data: pd.DataFrame) -> pd.DataFrame:
    """Un registro por estudiante: 1 si deserta en el periodo 1, 2 si en el periodo 2, 0 si no.

    Es el estrato de la validación cruzada estratificada y agrupada por estudiante
    (sección 5.2, decisión 1).
    """
    event_period = data["periodo"].where(data["desercion"] == 1, 0)
    strata = event_period.groupby(data["student_id"]).max().rename("estrato")
    return strata.reset_index()


def build_folds(
    students: pd.DataFrame, n_folds: int, n_repeats: int, random_state: int
) -> pd.DataFrame:
    """Asigna cada estudiante a un grupo de medición en cada repetición.

    Sección 5.2, decisión 1: 5 grupos y 10 repeticiones (notebook 5.1). Sección 5.7,
    decisión 1: 10 grupos y 3 repeticiones (notebook 5.3). La repetición r usa la semilla
    random_state + r, y cada estudiante queda en un solo grupo por repetición.
    """
    rows: list[pd.DataFrame] = []
    for repetition in range(n_repeats):
        splitter = StratifiedKFold(
            n_splits=n_folds, shuffle=True, random_state=random_state + repetition
        )
        splits = splitter.split(students, students["estrato"])
        for fold, (_, valid_index) in enumerate(splits):
            rows.append(
                pd.DataFrame(
                    {
                        "repeticion": repetition,
                        "grupo": fold,
                        "student_id": students["student_id"].iloc[valid_index].to_numpy(),
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)

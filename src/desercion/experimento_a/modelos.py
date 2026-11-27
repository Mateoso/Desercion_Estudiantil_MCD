"""Procedimiento de modelos del Experimento A: preprocesador, algoritmos y búsqueda de perillas.

Las secciones y decisiones citadas se refieren a ``docs/plan_accion_experimento_a.md``.
"""

from typing import Any

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from desercion.experimento_a.balanceo import PeriodSMOTENC
from desercion.experimento_a.constantes import (
    BALANCE_RATIO,
    MIN_CATEGORY_N,
    N_INNER_FOLDS,
    PERIOD_2,
    RANDOM_STATE,
)
from desercion.experimento_a.datos import FeatureSets

# Sección 5.5, decisión 5: cuadrículas de perillas. Las de la regresión logística y el
# Gradient Boosting son las mismas del notebook 5.1 (sección 5.2, decisión 4).
PARAMETER_GRIDS: dict[str, dict[str, list[Any]]] = {
    "arbol_decision": {"modelo__max_depth": [3, 5, 8], "modelo__min_samples_leaf": [20, 50]},
    "regresion_logistica": {"modelo__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]},
    "bosque_aleatorio": {
        "modelo__max_depth": [5, 10, None],
        "modelo__min_samples_leaf": [5, 20],
    },
    "aumento_gradiente": {"modelo__max_depth": [2, 3], "modelo__learning_rate": [0.05, 0.1]},
    "xgboost": {"modelo__max_depth": [2, 3, 6], "modelo__learning_rate": [0.05, 0.1]},
    "red_neuronal": {
        "modelo__hidden_layer_sizes": [(32,), (64, 32)],
        "modelo__alpha": [0.001, 0.1],
    },
}

# Sección 4, decisión 3, y sección 5.5, decisión 6: estos algoritmos no aceptan vacíos, así
# que reciben cero en las variables del primer semestre del periodo 1.
IMPUTED_ALGORITHMS = ("regresion_logistica", "red_neuronal")


def build_preprocessor(features: FeatureSets, impute: bool) -> ColumnTransformer:
    """Escala las numéricas y codifica las categóricas (sección 5.5, decisión 6).

    Con ``impute``, los vacíos del primer semestre se llenan con cero (sección 4, decisión 3).
    Los programas con menos de 30 registros se agrupan (sección 5.2, decisión 6).
    """
    first_semester: Any = StandardScaler()
    boolean_step: Any = "passthrough"
    if impute:
        first_semester = Pipeline(
            [
                ("escalar", StandardScaler()),
                ("vacio_a_cero", SimpleImputer(strategy="constant", fill_value=0)),
            ]
        )
        boolean_step = SimpleImputer(strategy="constant", fill_value=0)
    encoder = OneHotEncoder(
        handle_unknown="infrequent_if_exist", min_frequency=MIN_CATEGORY_N, sparse_output=False
    )
    return ColumnTransformer(
        [
            ("ingreso", StandardScaler(), features.numeric_entry),
            ("primer_semestre", first_semester, features.numeric_first_semester),
            ("booleanas", boolean_step, features.boolean),
            ("categoricas", encoder, features.categorical),
        ]
    )


def build_classifier(algorithm: str) -> Any:
    """Algoritmo con sus perillas fijas (sección 5.5, decisiones 2 y 5)."""
    classifiers: dict[str, Any] = {
        "arbol_decision": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "regresion_logistica": LogisticRegression(
            solver="saga", l1_ratio=0.5, max_iter=5000, random_state=RANDOM_STATE
        ),
        "bosque_aleatorio": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=1
        ),
        "aumento_gradiente": HistGradientBoostingClassifier(
            max_iter=200, random_state=RANDOM_STATE
        ),
        "xgboost": XGBClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=1, eval_metric="logloss"
        ),
        "red_neuronal": MLPClassifier(early_stopping=True, max_iter=500, random_state=RANDOM_STATE),
    }
    return classifiers[algorithm]


def period_2_average_precision(estimator: Any, data: pd.DataFrame, target: Any) -> float:
    """Average Precision solo en los registros del periodo 2: la métrica con la que se eligen
    las perillas ("Métricas acordadas"; sección 5.5, decisión 5)."""
    is_period_2 = (data["periodo"] == PERIOD_2).to_numpy()
    scores = estimator.predict_proba(data.loc[is_period_2])[:, 1]
    return float(average_precision_score(np.asarray(target)[is_period_2], scores))


def build_model(
    algorithm: str,
    features: FeatureSets,
    balance: bool = False,
    balance_ratio: float = BALANCE_RATIO,
) -> GridSearchCV:
    """Búsqueda de perillas con validación interna de 3 grupos por estudiante.

    Validación anidada: las perillas se eligen solo con la parte de entrenamiento (sección
    5.2, decisión 4). Con ``balance``, SMOTENC va primero y solo toca el entrenamiento
    (sección 5.5, decisión 3), con ``balance_ratio`` desertores por no desertor (0,25, o 0,50
    en el notebook 5.7, sección 5.13). Sin balanceo se usa el ``Pipeline`` de scikit-learn,
    como en los modelos guardados de 5.2.
    """
    steps: list[tuple[str, Any]] = [
        ("preprocesador", build_preprocessor(features, algorithm in IMPUTED_ALGORITHMS)),
        ("modelo", build_classifier(algorithm)),
    ]
    pipeline: Any
    if balance:
        sampler = PeriodSMOTENC(features, sampling_strategy=balance_ratio)
        pipeline = ImbalancedPipeline([("balanceo", sampler), *steps])
    else:
        pipeline = Pipeline(steps)
    inner_cv = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    return GridSearchCV(
        pipeline,
        PARAMETER_GRIDS[algorithm],
        scoring=period_2_average_precision,
        cv=inner_cv,
        n_jobs=-1,
    )

"""Despliegue del Experimento C: orden de riesgo, cupos de atención y factores SHAP (Issue 105).

Funciones del notebook ``notebooks/7-deploy/experimento_c_uci/c_2_despliegue.ipynb`` para la
aplicación del C. El notebook conserva su código en línea; ``tests/test_experimento_c.py``
comprueba que estas funciones dan sus mismos resultados.

- No escribe nada: el modelo y los archivos de ``data/`` solo se leen.
- No balancea ni reentrena: al predecir, el pipeline no aplica SMOTENC.
- El puntaje (``predict_proba``) solo sirve para ordenar y compararlo con los umbrales: con
  SMOTENC está inflado y no se muestra.

Las tablas de estudiantes llevan su identificador como índice (``fila_original`` en el
despliegue, ``student_id`` en la aplicación) y las 30 columnas originales de la UCI.
"""

import pickle
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Copiadas de desercion/experimento_a/datos.py (líneas 14 y 15) en respaldo-antes-de-limpieza.
PROJECT_DIR: Final = Path(__file__).resolve().parents[3]
DATA_DIR: Final = PROJECT_DIR / "data"

MODEL_FILE: Final = DATA_DIR / "06_models/experimento_c/modelo-cla.pkl"  # notebook c_1
INPUTS_FILE: Final = DATA_DIR / "05_model_input/experimento_c/test_entradas.csv"  # notebook c_1
LABELS_FILE: Final = DATA_DIR / "05_model_input/experimento_c/test_salidas.csv"  # notebook c_1
DEPLOYMENT_ID: Final = "fila_original"  # posición del estudiante en el CSV de la UCI

QUOTAS: Final = (0.10, 0.20, 0.30)  # c_2, sección 7: 10 % principal; 20 % y 30 %, sensibilidad
FACTORS: Final = 3  # c_2, sección 4: variables que más elevan el riesgo de cada estudiante
SHAP_TOLERANCE: Final = 1e-4  # c_2, sección 4: XGBoost calcula en 32 bits


def load_model() -> Any:
    """Modelo del Experimento C guardado por el notebook c_1; solo se lee."""
    with MODEL_FILE.open("rb") as file:
        return pickle.load(file)  # noqa: S301 (archivo propio, generado por el notebook c_1)


def load_deployment_students() -> pd.DataFrame:
    """Los 842 estudiantes del 20 % reservado, sin la etiqueta, con ``fila_original`` de índice."""
    return pd.read_csv(INPUTS_FILE, index_col=DEPLOYMENT_ID)


def load_deployment_labels() -> pd.Series:
    """Resultado real de los 842 (Dropout = 1). Solo para el recuadro «Posibilidad de error»."""
    labels: pd.Series = pd.read_csv(LABELS_FILE, index_col=DEPLOYMENT_ID)["Target"]
    return labels


def model_categories(model: Any) -> dict[str, np.ndarray]:
    """Categorías que aprendió el one-hot del modelo, por columna (c_2, sección 2)."""
    encoder = model.named_steps["dummies"].named_transformers_["categoricas"]
    return dict(zip(encoder.feature_names_in_, encoder.categories_, strict=True))


def restore_types(model: Any, students: pd.DataFrame) -> pd.DataFrame:
    """Tipos de las 18 categóricas tomados de las categorías del modelo (c_2, sección 2).

    Un valor con otro tipo (por ejemplo, el programa 9500 como número y no como texto) iría en
    silencio a «poco frecuentes». Por eso los tipos no se escriben a mano: texto, entero o
    0,0 y 1,0, según lo que aprendió el one-hot.
    """
    restored = students.copy()
    for column, categories in model_categories(model).items():
        restored[column] = restored[column].astype(type(categories[0]))
    return restored


def unseen_values(model: Any, students: pd.DataFrame) -> pd.Series:
    """Por columna, cuántos valores no vio el modelo al entrenar (van a «poco frecuentes»).

    Recibe la tabla con los tipos ya restituidos (``restore_types``).
    """
    return pd.Series(
        {
            column: int((~students[column].isin(categories)).sum())
            for column, categories in model_categories(model).items()
        }
    )


def scores(model: Any, students: pd.DataFrame) -> pd.Series:
    """Puntaje del modelo (``predict_proba``) de cada estudiante."""
    return pd.Series(model.predict_proba(students)[:, 1], index=students.index, name="puntaje")


def rank(score: pd.Series) -> pd.DataFrame:
    """Puesto de cada estudiante, de mayor a menor puntaje (c_2, sección 3).

    Los empates se resuelven por identificador, de menor a mayor, para que el orden sea siempre
    el mismo. Devuelve ``puntaje`` y ``puesto`` (1 = mayor riesgo), en el orden del puesto y con
    el identificador como índice.
    """
    name = score.index.name
    ordered = (
        score.rename("puntaje")
        .rename_axis("id")
        .reset_index()
        .sort_values(["puntaje", "id"], ascending=[False, True])
        .reset_index(drop=True)
    )
    ordered["puesto"] = ordered.index + 1
    return ordered.set_index("id").rename_axis(name)


def deployment_ranking(model: Any) -> pd.DataFrame:
    """Orden de los 842 estudiantes del despliegue, como en el c_2 (sin las etiquetas)."""
    students = restore_types(model, load_deployment_students())
    return rank(scores(model, students))


def quota_thresholds(
    ranked: pd.DataFrame, quotas: tuple[float, ...] = QUOTAS
) -> dict[float, float]:
    """Umbral de riesgo alto de cada cupo: el puntaje del último del cupo (c_2, sección 7).

    El cupo tiene ``round(cupo · n)`` estudiantes. Con los 842 del despliegue
    (``deployment_ranking``), estos umbrales se aplican a cualquier grupo subido. Se detiene si
    hay un empate justo en el límite: el umbral marcaría a más estudiantes que el cupo.
    """
    thresholds = {}
    for quota in quotas:
        contacted = round(quota * len(ranked))
        threshold = float(ranked.loc[ranked["puesto"] == contacted, "puntaje"].iloc[0])
        assert (ranked["puntaje"] >= threshold).sum() == contacted, (
            f"Empate en el límite del cupo de {quota:.0%}"
        )
        thresholds[quota] = threshold
    return thresholds


def high_risk(ranked: pd.DataFrame, threshold: float) -> pd.Series:
    """Riesgo alto: el puntaje alcanza el umbral del cupo elegido (``quota_thresholds``)."""
    return ranked["puntaje"] >= threshold


def shap_pieces(model: Any, students: pd.DataFrame) -> pd.DataFrame:
    """Piezas SHAP de cada estudiante, sumadas en sus 30 variables originales (c_2, sección 4).

    Se calculan sobre XGBoost con el preprocesamiento sin SMOTENC (normalización y one-hot), que
    da las mismas predicciones que el pipeline completo. Las columnas del one-hot, también las
    de «poco frecuentes», se suman en su variable. Una pieza positiva sube el puntaje frente al
    punto de partida del modelo; una negativa lo baja. Recibe los tipos ya restituidos.
    """
    normalization = model.named_steps["normalizacion"]
    booster = model.named_steps["modelo"]
    encoded = model.named_steps["dummies"].transform(normalization.transform(students))
    assert np.array_equal(
        booster.predict_proba(encoded)[:, 1], model.predict_proba(students)[:, 1]
    ), "El preprocesamiento sin SMOTENC no da las predicciones del pipeline"

    explainer = shap.TreeExplainer(booster)
    pieces = pd.DataFrame(
        explainer.shap_values(encoded), columns=encoded.columns, index=students.index
    )
    base = float(np.ravel(explainer.expected_value)[0])
    margin = booster.predict(encoded, output_margin=True)
    additivity = np.abs(base + pieces.sum(axis=1).to_numpy() - margin).max()
    assert additivity < SHAP_TOLERANCE, f"Las piezas no suman el puntaje ({additivity:.1e})"

    # Cada columna del one-hot ("Course_9500", "Course_infrequent_sklearn"...) vuelve a su variable
    numeric = list(normalization.named_transformers_["numericas"].feature_names_in_)
    categorical = list(model_categories(model))
    variable_of_column = {
        column: column
        if column in numeric
        else max((c for c in categorical if column.startswith(f"{c}_")), key=len)
        for column in encoded.columns
    }
    by_variable = pieces.T.groupby(variable_of_column).sum().T
    assert set(by_variable.columns) == set(students.columns), "No están las 30 variables"
    return by_variable


def top_factors(pieces: pd.DataFrame, factors: int = FACTORS) -> pd.DataFrame:
    """Las variables con la pieza positiva más grande de cada estudiante, en orden (c_2, sección 4).

    Columnas ``factor_1`` a ``factor_3`` con el nombre original de la variable; quedan vacías
    ("") si el estudiante tiene menos variables que eleven su riesgo.
    """
    rows = []
    for _, row in pieces.iterrows():
        names = list(row[row > 0].nlargest(factors).index)
        rows.append(names + [""] * (factors - len(names)))
    columns = [f"factor_{i}" for i in range(1, factors + 1)]
    return pd.DataFrame(rows, index=pieces.index, columns=columns)


def model_decision_metrics(model: Any, students: pd.DataFrame, labels: pd.Series) -> dict[str, Any]:
    """Decisión del modelo (``predict``, umbral de 0,5) frente al resultado real (c_2, sección 7).

    Precision, Recall y F1 de deserción, área ROC con el puntaje y la matriz de confusión
    (filas: real no deserta, real deserta; columnas: modelo no deserta, modelo deserta).
    """
    real = labels.loc[students.index]
    decision = model.predict(students)
    return {
        "precision": float(precision_score(real, decision)),
        "recall": float(recall_score(real, decision)),
        "f1": float(f1_score(real, decision)),
        "area_roc": float(roc_auc_score(real, model.predict_proba(students)[:, 1])),
        "matriz_confusion": confusion_matrix(real, decision).tolist(),
    }


def quota_results(
    ranked: pd.DataFrame, labels: pd.Series, quotas: tuple[float, ...] = QUOTAS
) -> pd.DataFrame:
    """Por cupo, frente al resultado real (c_2, sección 7).

    Una fila por cupo: ``contactados``, cuántos de ellos ``desertaron``, ``desertores`` en total,
    ``alcanzados`` (proporción de todos los desertores que quedaron entre los contactados; por
    ejemplo, 83 de 268) y ``maximo_posible`` (la proporción que se lograría si todos los
    contactados fueran desertores).
    """
    real = labels.loc[ranked.index]
    dropouts = int(real.sum())
    rows = []
    for quota in quotas:
        contacted = round(quota * len(ranked))
        dropped = int(real[ranked["puesto"] <= contacted].sum())
        rows.append(
            {
                "cupo": quota,
                "contactados": contacted,
                "desertaron": dropped,
                "desertores": dropouts,
                "alcanzados": dropped / dropouts,
                "maximo_posible": min(contacted, dropouts) / dropouts,
            }
        )
    return pd.DataFrame(rows).set_index("cupo")

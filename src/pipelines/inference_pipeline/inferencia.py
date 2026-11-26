"""Riesgo y piezas SHAP de estudiantes nuevos con el modelo A (Issue 64, fase 2).

Simula el paso final de la oficina de bienestar: con la tabla de la plantilla de Excel, valida,
prepara (``pipelines.feature_pipeline.preparacion``), calcula el riesgo del segundo semestre con
el modelo A guardado por el notebook 5.2 y lo explica con SHAP como el notebook 6.1. Devuelve la
tabla de la demostración (``build_demo_table``) y la de rechazados. No balancea, no reentrena y
no escribe nada: el modelo solo se lee.
"""

import json
from typing import Any, Final

import joblib
import numpy as np
import pandas as pd
import shap

from desercion.experimento_a.constantes import ALGORITHMS, CANDIDATES, PERIOD_FLAG
from desercion.experimento_a.datos import DATA_DIR, load_feature_sets
from desercion.experimento_a.demostracion import (
    MODEL_SCORE,
    PIECE_PREFIX,
    VALUE_PREFIX,
    build_demo_table,
)
from pipelines.feature_pipeline.preparacion import ID, prepare_period_2, validate

MODEL_FILE: Final = DATA_DIR / "06_models/uci_modelo_escenario_A.joblib"  # notebook 5.2

# Copiadas del notebook 6.1 (6_1_interpretacion.ipynb), celda 6.
ADDITIVITY_TOLERANCE = 1e-6  # diferencia máxima entre la suma de piezas y el puntaje
CATEGORICAL: list[str] = load_feature_sets().categorical


def load_model_a() -> Any:
    """Modelo A (sin variables financieras) guardado por el notebook 5.2; solo se lee."""
    return joblib.load(MODEL_FILE)


FINALISTS_FILE: Final = DATA_DIR / "07_model_output/uci_finalistas_prueba.json"  # notebook 5.3


def describe_model_a(model: Any | None = None) -> dict[str, Any]:
    """Algoritmo, perillas y variables del modelo A guardado, y cómo se eligió (Issue 83).

    Sin Streamlit. Lee el modelo (``load_model_a`` si no se da otro) y la lista de finalistas del
    notebook 5.3. Las variables de entrada salen del preprocesador: todas, las del estudiante
    (sin ``es_periodo_2``, que indica el momento de la predicción) y las columnas que quedan
    después de codificar las categóricas.
    """
    model = load_model_a() if model is None else model
    preprocessor = model.named_steps["preprocesador"]
    classifier = model.named_steps["modelo"]
    inputs = [
        column
        for name, _, columns in preprocessor.transformers_
        if name != "remainder"
        for column in columns
    ]
    finalists = json.loads(FINALISTS_FILE.read_text(encoding="utf-8"))
    return {
        "algoritmo": type(classifier).__name__,
        "profundidad": classifier.max_depth,
        "velocidad": classifier.learning_rate,
        "iteraciones": classifier.max_iter,
        "variables": len(inputs),
        "variables_del_estudiante": len([column for column in inputs if column != PERIOD_FLAG]),
        "columnas_codificadas": len(preprocessor.get_feature_names_out()),
        "candidatos": len(CANDIDATES),
        "algoritmos": len(ALGORITHMS),
        "finalistas": len(finalists["finalistas"]),
        "ganador": finalists["ganador"],
    }


def score_new_students(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tabla de la demostración de los estudiantes aceptados y tabla de rechazados.

    ``table`` tiene ``student_id`` y las 23 columnas originales de la UCI (por ejemplo, la que
    devuelve ``plantilla.read_template``). La tabla de la demostración no tiene ``desercion``:
    con estudiantes nuevos no se sabe quién desertará. Si no se acepta ninguna fila, el modelo
    no se carga y la tabla de la demostración sale vacía, con sus columnas.
    """
    accepted, rejected = validate(table)
    if accepted.empty:
        return empty_demo_table(), rejected
    features = prepare_period_2(accepted)
    model = load_model_a()
    predictions = features[[ID, "periodo"]].assign(
        **{MODEL_SCORE: model.predict_proba(features)[:, 1]}
    )
    # explain (copiada del 6.1) copia la columna desercion; con estudiantes nuevos va vacía y
    # se quita enseguida.
    pieces = explain(model, features.assign(desercion=np.nan)).drop(columns="desercion")
    return build_demo_table(predictions, features, pieces), rejected


def empty_demo_table() -> pd.DataFrame:
    """Tabla de la demostración sin filas: las columnas de ``build_demo_table``, sin desercion."""
    sets = load_feature_sets()
    variables = sets.numeric_entry + sets.numeric_first_semester + sets.boolean + sets.categorical
    kept = [variable for variable in variables if variable != PERIOD_FLAG]
    columns = [
        ID,
        "periodo",
        "riesgo",
        "puntaje_base",
        "puntaje",
        *[VALUE_PREFIX + variable for variable in kept],
        *[PIECE_PREFIX + variable for variable in kept],
    ]
    return pd.DataFrame(columns=columns)


# Copiadas tal cual del notebook 6.1 (6_1_interpretacion.ipynb), celda 8.


def original_variable(output_name: str) -> str:
    """Variable original de una columna del preprocesador (reagrupa las de cada categoría)."""
    block, column = output_name.split("__", 1)
    if block != "categoricas":
        return column
    matches = [v for v in CATEGORICAL if column.startswith(f"{v}_")]
    assert len(matches) >= 1, f"No se encontró la variable de {output_name}"
    return max(matches, key=len)


def explain(model: Any, data: pd.DataFrame) -> pd.DataFrame:
    """Piezas SHAP por estudiante y variable original, en la escala de puntaje del modelo."""
    preprocessor = model.named_steps["preprocesador"]
    booster = model.named_steps["modelo"]
    transformed = preprocessor.transform(data)
    explainer = shap.TreeExplainer(booster)
    values = np.asarray(explainer.shap_values(transformed))
    base_value = float(np.ravel(explainer.expected_value)[0])
    score = booster.decision_function(transformed)
    additivity = np.abs(base_value + values.sum(axis=1) - score).max()
    assert additivity < ADDITIVITY_TOLERANCE, (
        f"Las piezas no suman el puntaje del modelo ({additivity:.1e})"
    )
    names = [original_variable(n) for n in preprocessor.get_feature_names_out()]
    pieces = pd.DataFrame(values, columns=names, index=data.index)
    pieces = pieces.T.groupby(level=0, sort=False).sum().T
    pieces.insert(0, "puntaje_base", base_value)
    pieces["puntaje"] = score
    pieces["probabilidad"] = model.predict_proba(data)[:, 1]
    print(f"Suma de piezas igual al puntaje (diferencia máxima {additivity:.1e})")
    return pd.concat([data[["student_id", "periodo", "desercion"]], pieces], axis=1)

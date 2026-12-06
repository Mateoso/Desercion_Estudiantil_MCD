"""Lógica de la aplicación del Experimento C, sin Streamlit (Issue 105).

Las páginas de ``notebooks/7-deploy/experimento_c_uci/`` solo dibujan: las tablas y las cifras
salen de aquí. No escribe nada en disco. El puntaje del modelo no se muestra ni se exporta (con
SMOTENC está inflado): solo ordena y se compara con el umbral del cupo elegido.
"""

import io
from collections.abc import Mapping
from typing import Any, Final

import numpy as np
import pandas as pd

from pipelines.feature_pipeline.plantilla import (
    APPROVED_1ST,
    COLUMNS,
    ENROLLED_1ST,
    GRADE_1ST,
    ID,
    VARIABLE_LABELS,
    format_number,
    format_value,
    model_input,
    validate,
)
from pipelines.inference_pipeline.despliegue import (
    deployment_ranking,
    load_deployment_labels,
    quota_results,
    quota_thresholds,
    rank,
    restore_types,
    scores,
    shap_pieces,
    top_factors,
    unseen_values,
)

# Notebook c_1, secciones 5 y 7: validación cruzada estratificada de 10 pliegues con el 80 % de
# entrenamiento. Son las únicas métricas del modelo escritas a mano (decisión de la Issue 105).
CROSS_VALIDATION: Final = {"F1": 0.792, "Recall": 0.763, "Precision": 0.823, "Área ROC": 0.910}
TRAIN_STUDENTS: Final = 3367  # notebook c_1, celda 4
CANDIDATES: Final = 12  # notebook c_1: 6 algoritmos, sin y con SMOTENC

FACTOR_COLUMNS: Final = ("factor_1", "factor_2", "factor_3")
TOP_PIECES: Final = 5  # piezas de la ficha, como TOP_PIECES del A (respaldo-antes-de-limpieza)
REST_ROW: Final = "resto"  # identificador de la fila que suma las demás piezas
NO_VALUE: Final = "—"
WEIGHT_BAR_WIDTH: Final = 20  # bloques de la pieza más grande en la columna "Peso"
WEIGHT_BLOCK: Final = "█"
COMPARISON_VARIABLES: Final = (APPROVED_1ST, GRADE_1ST, "Age at enrollment")
RESULTS_SHEET: Final = "resultados"


def score_group(model: Any, table: pd.DataFrame) -> dict[str, Any]:
    """Valida y califica la tabla de la plantilla; se detiene con ``ValueError`` como ``validate``.

    Devuelve ``grupo`` (un estudiante por fila, en el orden del puesto, con ``student_id`` de
    índice, ``puntaje``, ``puesto``, los 3 factores y las 30 variables), ``piezas`` (SHAP por
    variable original), ``rechazados`` y ``no_vistos`` (por variable, en el orden del modelo,
    cuántos valores válidos no vio el modelo al entrenar; solo las variables que tienen alguno).
    El riesgo alto no se guarda: depende del cupo elegido (``despliegue.high_risk``).
    """
    accepted, rejected = validate(table)
    if accepted.empty:
        columns = ["puntaje", "puesto", *FACTOR_COLUMNS, *COLUMNS]
        empty = pd.DataFrame(columns=columns).astype({"puntaje": float, "puesto": int})
        return {
            "grupo": empty.rename_axis(ID),
            "piezas": pd.DataFrame(columns=COLUMNS),
            "rechazados": rejected,
            "no_vistos": {},
        }
    students = restore_types(model, model_input(accepted))
    pieces = shap_pieces(model, students)
    group = rank(scores(model, students)).join(top_factors(pieces)).join(students)
    unseen = unseen_values(model, students)
    return {
        "grupo": group,
        "piezas": pieces.loc[group.index],
        "rechazados": rejected,
        "no_vistos": {str(variable): int(count) for variable, count in unseen.items() if count},
    }


def deployment_figures(model: Any) -> dict[str, Any]:
    """Cifras de los 842 del despliegue (notebook c_2, sección 7).

    Los umbrales de cada cupo se calculan sin las etiquetas. Con el resultado real, solo la fila
    de cada cupo, para el recuadro «Posibilidad de error».
    """
    ranked = deployment_ranking(model)
    return {
        "estudiantes": len(ranked),
        "umbrales": quota_thresholds(ranked),
        "cupos": quota_results(ranked, load_deployment_labels()),
    }


def model_description(model: Any) -> dict[str, Any]:
    """Algoritmo, balanceo, perillas y variables del modelo guardado (se leen del modelo)."""
    booster = model.named_steps["modelo"]
    normalization = model.named_steps["normalizacion"]
    inputs = len(normalization.feature_names_in_)
    numeric = len(
        next(columns for name, _, columns in normalization.transformers_ if name == "numericas")
    )
    return {
        "algoritmo": type(booster).__name__,
        "balanceo": type(model.named_steps["balanceo"]).__name__,
        "arboles": booster.n_estimators,
        "profundidad": booster.max_depth,
        "velocidad": booster.learning_rate,
        "peso_minimo": booster.min_child_weight,
        "variables": inputs,
        "numericas": numeric,
        "categoricas": inputs - numeric,
        "columnas_codificadas": len(model.named_steps["dummies"].get_feature_names_out()),
    }


# Copiadas de desercion/experimento_a/demostracion.py en respaldo-antes-de-limpieza
# (líneas 203 y 208).
def format_percent(value: float, decimals: int = 1) -> str:
    """Proporción de 0 a 1 como porcentaje con coma decimal (0,31 da "31,0 %")."""
    return f"{format_number(value * 100, decimals)} %"


def format_integer(value: int) -> str:
    """Número entero con punto de miles (3367 da "3.367")."""
    return f"{value:,}".replace(",", ".")


def approved_text(row: pd.Series) -> str:
    """Materias aprobadas del primer semestre frente a las inscritas: "5 de 6 inscritas"."""
    return f"{int(row[APPROVED_1ST])} de {int(row[ENROLLED_1ST])} inscritas"


def factor_text(row: pd.Series, variable: str) -> str:
    """Un factor en español: "Nombre de la variable: valor del estudiante" ("" si no hay)."""
    if not variable:
        return ""
    return f"{VARIABLE_LABELS[variable]}: {format_value(variable, row[variable])}"


def high_risk_line(marked: pd.Series, quota: float) -> str:
    """Cuántos estudiantes de la lista tienen riesgo alto con el cupo elegido, o que ninguno."""
    count, total = int(marked.sum()), len(marked)
    share = format_percent(quota, decimals=0)
    if count == 0:
        return f"Ninguno de los {total} estudiantes tiene riesgo alto (cupo de {share})."
    return f"{count} de {total} estudiantes con riesgo alto (cupo de {share})."


def unseen_line(unseen: Mapping[str, int]) -> str:
    """Cuántos valores válidos del archivo no vio el modelo al entrenar, y en qué variables.

    ``unseen`` es ``no_vistos`` de ``score_group``. El modelo trata esos valores como «poco
    frecuentes»; no son un error del archivo.
    """
    count = sum(unseen.values())
    if count == 0:
        return "El modelo vio al entrenar todos los valores de este archivo."
    names = ", ".join(VARIABLE_LABELS[variable] for variable in unseen)
    if count == 1:
        return (
            f"1 valor válido de este archivo no apareció al entrenar el modelo (en: {names}): lo "
            "trata como «poco frecuente». No es un error del archivo."
        )
    return (
        f"{count} valores válidos de este archivo no aparecieron al entrenar el modelo (en: "
        f"{names}): los trata como «poco frecuentes». No es un error del archivo."
    )


# Ficha del estudiante. direction, weight_bars y student_pieces siguen a las del A, sin el valor
# en bruto: desercion/experimento_a/demostracion.py en respaldo-antes-de-limpieza
# (líneas 631, 268 y 640).
def direction(piece: float) -> str:
    """Si una pieza sube o baja el riesgo del estudiante frente al punto de partida del modelo."""
    if piece > 0:
        return "sube el riesgo"
    if piece < 0:
        return "baja el riesgo"
    return "no cambia el riesgo"


def weight_bars(pieces: pd.Series, width: int = WEIGHT_BAR_WIDTH) -> list[str]:
    """Barras de texto proporcionales al tamaño de cada pieza, sin números (columna "Peso")."""
    sizes = [abs(float(piece)) for piece in pieces]
    largest = max(sizes, default=0.0)
    if largest == 0:
        return ["" for _ in sizes]
    return [WEIGHT_BLOCK * (max(1, round(s / largest * width)) if s > 0 else 0) for s in sizes]


def student_pieces(row: pd.Series, pieces: pd.Series, top: int = TOP_PIECES) -> pd.DataFrame:
    """Las piezas más grandes en tamaño de un estudiante y el resto sumado.

    Una fila por variable, con su nombre en español, el valor del estudiante en texto, la pieza
    y su sentido, más la fila del resto: "suma de las otras N variables", que mezcla piezas que
    suben y que bajan. ``row`` es la fila del estudiante en ``grupo``; ``pieces``, su fila en
    ``piezas``.
    """
    largest = list(pieces.abs().sort_values(ascending=False, kind="stable").index[:top])
    rest = pieces.drop(largest)
    rows = [
        {
            "variable": variable,
            "nombre": VARIABLE_LABELS[variable],
            "valor_mostrado": format_value(variable, row[variable]),
            "pieza": float(pieces[variable]),
        }
        for variable in largest
    ]
    rows.append(
        {
            "variable": REST_ROW,
            "nombre": f"suma de las otras {len(rest)} variables",
            "valor_mostrado": NO_VALUE,
            "pieza": float(rest.sum()),
        }
    )
    result = pd.DataFrame(rows)
    result["direccion"] = [direction(piece) for piece in result["pieza"]]
    return result


def results_table(group: pd.DataFrame, marked: pd.Series, quota: float) -> pd.DataFrame:
    """Tabla del Excel de resultados: ``student_id``, puesto, riesgo alto y los 3 factores.

    Sin puntajes ni porcentajes de riesgo. El riesgo alto es el del cupo elegido.
    """
    high = marked.to_numpy(dtype=bool)
    table = pd.DataFrame(
        {
            ID: group.index.to_numpy(),
            "Puesto": group["puesto"].to_numpy(),
            f"Riesgo alto (cupo de {format_percent(quota, decimals=0)})": np.where(
                high, "Sí", "No"
            ),
        }
    )
    for number, column in enumerate(FACTOR_COLUMNS, start=1):
        table[f"Factor {number}"] = [factor_text(row, row[column]) for _, row in group.iterrows()]
    return table


def results_excel(group: pd.DataFrame, marked: pd.Series, quota: float) -> bytes:
    """Excel de resultados (``results_table``), escrito en memoria."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        results_table(group, marked, quota).to_excel(writer, sheet_name=RESULTS_SHEET, index=False)
    return buffer.getvalue()


# Página «Resumen del grupo»: describe al grupo cargado, sin el resultado real.
def main_factor_counts(group: pd.DataFrame, marked: pd.Series) -> pd.DataFrame:
    """Variable del primer factor entre los de riesgo alto y cuántos estudiantes la tienen.

    Es la lectura de conjunto del notebook c_2 (sección 4). Ordenada de más a menos
    estudiantes; los empates, por el nombre original de la variable.
    """
    first = group.loc[marked.to_numpy(dtype=bool), "factor_1"]
    counts = first[first != ""].value_counts().sort_index()
    counts = counts.sort_values(ascending=False, kind="stable")
    return pd.DataFrame(
        {
            "Variable que más elevó su riesgo": [
                VARIABLE_LABELS[variable] for variable in counts.index
            ],
            "Número de estudiantes": counts.to_numpy(),
        }
    )


def group_medians(
    group: pd.DataFrame, marked: pd.Series, variables: tuple[str, ...] = COMPARISON_VARIABLES
) -> pd.DataFrame:
    """Medianas de algunas variables en los de riesgo alto y en el resto del grupo cargado.

    Una fila por variable, con su nombre en español. Si un grupo no tiene estudiantes, su
    mediana queda vacía (``NaN``). Sigue a ``group_comparison`` de demostracion.py del A, en
    respaldo-antes-de-limpieza.
    """
    high = marked.to_numpy(dtype=bool)
    rows = []
    for variable in variables:
        values = group[variable].astype(float).to_numpy()
        rows.append(
            {
                "variable": variable,
                "nombre": VARIABLE_LABELS[variable],
                "riesgo_alto": np.median(values[high]) if high.any() else np.nan,
                "resto": np.median(values[~high]) if (~high).any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def format_median(variable: str, value: float) -> str:
    """Texto de una mediana: la nota con 1 decimal; lo demás, entero o con 1 decimal; "—" si no
    hay. Sigue a ``format_median`` de demostracion.py del A, en respaldo-antes-de-limpieza."""
    if pd.isna(value):
        return NO_VALUE
    number = float(value)
    decimals = 1 if variable == GRADE_1ST or not number.is_integer() else 0
    text: str = format_number(number, decimals)
    return text

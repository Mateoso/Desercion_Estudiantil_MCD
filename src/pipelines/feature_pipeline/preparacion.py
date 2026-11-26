"""Preparación de estudiantes nuevos para el modelo A (Issue 64, fase 2).

Simula cómo una oficina de bienestar cargaría estudiantes nuevos al cerrar el primer semestre:
recibe las columnas originales de la UCI de cada estudiante, hace un chequeo mínimo y arma su
registro del periodo 2 con las mismas reglas del notebook 4.2. No es un sistema de producción:
no balancea, no reentrena y no escribe nada.

Las secciones citadas se refieren a ``docs/plan_accion_experimento_a.md``.
"""

import json
from typing import Any, Final

import pandas as pd

from desercion.experimento_a.constantes import PERIOD_2
from desercion.experimento_a.datos import PROJECT_DIR, load_feature_sets, read_features_config

# Códigos oficiales de la UCI (conjunto 697) con su significado en español y el texto original.
CODES_FILE: Final = PROJECT_DIR / "conf/data_preparation/codigos_uci.json"

# Columnas originales de la UCI que usa la preparación, en el orden del CSV original.
UCI_COLUMNS: Final = [
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Previous qualification",
    "Previous qualification (grade)",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Admission grade",
    "Displaced",
    "Gender",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]
ID: Final = "student_id"
REQUIRED_COLUMNS: Final = [ID, *UCI_COLUMNS]

# Columnas que la preparación lee como códigos de texto (como las deja el notebook 2).
TEXT_CODED_COLUMNS: Final = [
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Gender",
]
NUMERIC_COLUMNS: Final = [c for c in UCI_COLUMNS if c not in TEXT_CODED_COLUMNS]

GRADE_1ST: Final = "Curricular units 1st sem (grade)"
ENROLLED_1ST: Final = "Curricular units 1st sem (enrolled)"
EVALUATIONS_1ST: Final = "Curricular units 1st sem (evaluations)"
APPROVED_1ST: Final = "Curricular units 1st sem (approved)"

# Notebook 2, sección C5 (reglas de consistencia del dominio): rangos de las notas.
GRADE_RANGES: Final = {
    GRADE_1ST: (0, 20),
    "Admission grade": (0, 200),
    "Previous qualification (grade)": (0, 200),
}

# Notebook 4.1, celda 8: todos los estudiantes del experimento inscribieron materias en el
# primer semestre (sin ellas, la tasa de aprobación no existe).
NO_ENROLLMENT_REASON: Final = "0 materias inscritas en el primer semestre"

# Notebook 4.1, celda 12: solo tienen registro del periodo 2 quienes tienen nota del primer
# semestre mayor que 0.
ZERO_GRADE_REASON: Final = (
    "nota 0 en el primer semestre: fuera del alcance del modelo "
    "(el diseño la trata como abandono académico temprano del periodo 1)"
)

# Copiadas del notebook 4.2 (4_2_ingenieria_variables.ipynb), celda 6.
SUSPECTED_FILL_VALUE = 133.1  # nota previa repetida, probable relleno por mediana (notebook 2)
UNKNOWN_QUALIFICATION_CODE = "34"  # "Desconocido"; el notebook 2 lo guardó como valor faltante
S1 = "Curricular units 1st sem"


def read_official_codes() -> dict[str, list[dict[str, str]]]:
    """Por columna, sus códigos oficiales con ``codigo``, ``significado`` y ``original``."""
    codes: dict[str, list[dict[str, str]]] = json.loads(CODES_FILE.read_text(encoding="utf-8"))[
        "columnas"
    ]
    return codes


def code_lists() -> dict[str, list[str]]:
    """Códigos válidos de cada columna codificada: las listas oficiales de ``CODES_FILE``.

    Comprueba contra ``conf/data_preparation/experimento_a_features.json`` que cada código
    oficial tenga grupo; en la vía de ingreso, que tiene grupo "por_defecto", que los códigos
    con grupo propio estén en la lista oficial.
    """
    lists = {
        column: [e["codigo"] for e in entries] for column, entries in read_official_codes().items()
    }
    config = read_features_config()
    for variable in config["categoricas"]:
        if "agrupacion" not in variable:
            continue
        grouping = config["agrupaciones"][variable["agrupacion"]]
        grouped = {code for codes in grouping["grupos"].values() for code in codes}
        official = set(lists[variable["fuente"][0]])
        outside = grouped - official if "por_defecto" in grouping else official - grouped
        if outside:
            raise ValueError(f"{variable['fuente'][0]}: códigos sin correspondencia {outside}")
    return lists


def as_code(values: pd.Series) -> pd.Series:
    """Código de texto de un número entero (1, 1.0 o "1" dan "1"); lo demás queda vacío."""
    numbers = pd.to_numeric(values, errors="coerce")
    whole = numbers.where(numbers == numbers.round())
    return whole.astype("Int64").astype("string")


def validate(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chequeo mínimo: separa las filas aceptadas de las rechazadas, con un motivo por fila.

    Se detiene con ``ValueError`` si falta una columna o si hay ``student_id`` repetidos. Una
    fila se rechaza con el primer motivo que encuentre, en este orden: celda vacía, valor no
    numérico en una columna numérica, código fuera de su lista, una regla de consistencia del
    notebook 2, sección C5 (aprobadas no mayor que inscritas ni que evaluaciones; notas en su
    rango, ``GRADE_RANGES``) y nota 0 en el primer semestre.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"Faltan columnas: {missing}")
    data = raw[REQUIRED_COLUMNS].reset_index(drop=True)
    ids = data[ID].dropna()
    repeated = ids[ids.duplicated()].unique().tolist()
    if repeated:
        raise ValueError(f"student_id repetidos: {repeated}")
    reasons = pd.Series("", index=data.index)

    def reject(problem: pd.Series, reason: str) -> None:
        reasons[problem & (reasons == "")] = reason

    for column in REQUIRED_COLUMNS:
        empty = data[column].isna() | (data[column].astype(str).str.strip() == "")
        reject(empty, f"celda vacía en {column}")
    number = data[NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce")
    for column in NUMERIC_COLUMNS:
        reject(number[column].isna(), f"valor no numérico en {column}")
    for column, codes in code_lists().items():
        outside = ~as_code(data[column]).isin(codes).fillna(False)
        reject(outside, f"código fuera de la lista en {column}")
    approved = number[APPROVED_1ST]
    reject(approved > number[ENROLLED_1ST], f"{APPROVED_1ST} mayor que {ENROLLED_1ST}")
    reject(approved > number[EVALUATIONS_1ST], f"{APPROVED_1ST} mayor que {EVALUATIONS_1ST}")
    for column, (low, high) in GRADE_RANGES.items():
        reject(~number[column].between(low, high), f"{column} fuera del rango de {low} a {high}")
    reject(number[ENROLLED_1ST] <= 0, NO_ENROLLMENT_REASON)
    reject(number[GRADE_1ST] == 0, ZERO_GRADE_REASON)

    accepted = data.loc[reasons == ""].reset_index(drop=True)
    rejected = pd.DataFrame({ID: data[ID], "motivo": reasons}).loc[reasons != ""]
    return accepted, rejected.reset_index(drop=True)


def prepare_period_2(accepted: pd.DataFrame) -> pd.DataFrame:
    """Registro del periodo 2 de cada estudiante aceptado, con las variables del modelo.

    Reproduce el notebook 4.1 (celda 12: sin columnas del segundo semestre, ``periodo = 2``) y
    el 4.2 (``build_features``). Cada fila se prepara sin mirar las demás.
    """
    base = accepted.copy()
    base[NUMERIC_COLUMNS] = base[NUMERIC_COLUMNS].apply(pd.to_numeric)
    for column in TEXT_CODED_COLUMNS:
        base[column] = as_code(base[column])
    base["periodo"] = PERIOD_2
    features = build_features(base, read_features_config())
    sets = load_feature_sets()
    model_features = sets.numeric_entry + sets.numeric_first_semester + sets.boolean
    return features[[ID, "periodo", *model_features, *sets.categorical]].reset_index(drop=True)


# Copiadas del notebook 4.2 (4_2_ingenieria_variables.ipynb), celda 10. add_grouped_features es la
# versión defensiva de la del notebook (Issue 84), con resultados idénticos en los datos del
# experimento.


def add_flag_and_rate_features(base: pd.DataFrame) -> pd.DataFrame:
    """Agrega las variables booleanas derivadas y la tasa de aprobación del 1er semestre.

    Las variables del 1er semestre quedan vacías en el periodo 1, porque al momento de
    predecir todavía no existen (decisión 5).
    """
    features = base.copy()
    is_period_2 = features["periodo"] != 1
    features["es_periodo_2"] = is_period_2
    features["es_hombre"] = features["Gender"] == "1"
    features["nota_previa_posible_relleno"] = (
        features["Previous qualification (grade)"] == SUSPECTED_FILL_VALUE
    )
    features["tasa_aprobacion_1er_sem"] = (
        features[f"{S1} (approved)"] / features[f"{S1} (enrolled)"]
    )
    features["sin_evaluaciones_1er_sem"] = (
        (features[f"{S1} (without evaluations)"] > 0).astype(float).where(is_period_2)
    )
    features["tiene_materias_homologadas_1er_sem"] = (
        (features[f"{S1} (credited)"] > 0).astype(float).where(is_period_2)
    )
    return features


def map_codes_to_groups(
    codes: pd.Series, groups: dict[str, list[str]], default: str | None = None
) -> pd.Series:
    """Asigna cada código a su grupo; los códigos sin grupo reciben `default`."""
    code_to_group = {code: group for group, group_codes in groups.items() for code in group_codes}
    mapped = codes.map(code_to_group)
    return mapped if default is None else mapped.fillna(default)


def add_grouped_features(features: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Agrega las categóricas agrupadas por significado y aplica las fusiones por tamaño.

    Versión defensiva de la del notebook 4.2 (Issue 84). El código "34" (Desconocido) solo llena
    los vacíos de las columnas cuya lista oficial (``CODES_FILE``) lo incluye: el nivel educativo
    de la madre y el del padre, que el notebook 2 guardó como faltantes. Un vacío en cualquier
    otra categórica agrupada detiene la función con ``ValueError``.
    """
    official = read_official_codes()
    grouped = features.copy()
    for variable in config["categoricas"]:
        if "agrupacion" not in variable:
            continue
        grouping = config["agrupaciones"][variable["agrupacion"]]
        source = variable["fuente"][0]
        codes = grouped[source].astype("string")
        if any(entry["codigo"] == UNKNOWN_QUALIFICATION_CODE for entry in official[source]):
            codes = codes.fillna(UNKNOWN_QUALIFICATION_CODE)
        elif codes.isna().any():
            raise ValueError(
                f"{variable['nombre']}: {int(codes.isna().sum())} vacíos en {source}; solo "
                "admiten vacíos las columnas cuya lista oficial incluye el código "
                f"{UNKNOWN_QUALIFICATION_CODE}"
            )
        mapped = map_codes_to_groups(codes, grouping["grupos"], grouping.get("por_defecto"))
        merges = config["fusiones_por_tamano"].get(variable["nombre"], {})
        grouped[variable["nombre"]] = mapped.replace(merges)
    return grouped


def build_features(base: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Construye las variables del modelo con las mismas reglas para entrenamiento y prueba."""
    features = add_grouped_features(add_flag_and_rate_features(base), config)
    boolean_columns = [variable["nombre"] for variable in config["booleanas"]]
    features[boolean_columns] = features[boolean_columns].astype(float)
    return features

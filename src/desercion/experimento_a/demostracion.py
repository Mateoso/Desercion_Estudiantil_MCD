"""Tabla de la demostración del Experimento A (paso 8 del plan de acción).

La aplicación ``notebooks/7-deploy/experimento_a_uci/app.py`` muestra la lista de riesgo y la
ficha de cada estudiante. Este módulo separa el origen de los datos de su presentación:

- **Origen:** ``load_test_demo_table`` lee los archivos ya guardados del conjunto de prueba y
  ``build_demo_table`` los une en la tabla de la demostración. No entrena ni predice.
- **Presentación:** ``risk_list``, ``list_summary`` y ``student_pieces`` solo reciben esa tabla,
  sin saber de dónde viene.

**Formato de la tabla de la demostración.** Una fila por estudiante, solo el periodo 2 (la
predicción al cerrar el primer semestre), con estas columnas:

- ``student_id`` y ``periodo``.
- ``riesgo``: probabilidad estimada de desertar en el segundo semestre, de 0 a 1.
- ``puntaje_base`` y ``puntaje``: escala interna del modelo (log-odds), donde
  ``riesgo = 1 / (1 + exp(-puntaje))``.
- ``valor__<variable>``: valor del estudiante en cada variable del modelo, tal como sale de la
  preparación del notebook 4.2.
- ``pieza__<variable>``: pieza SHAP de cada variable, en la escala del puntaje. Para cada
  estudiante, ``puntaje_base`` más la suma de sus piezas es igual a ``puntaje``. No incluye
  ``es_periodo_2``, cuya pieza vale cero en el periodo 2 (sección 5.4 del plan, precisión a la
  decisión 2).
- ``desercion`` (opcional): resultado real, 1 si desertó. Solo existe con datos de prueba.

Otra fuente de estudiantes (por ejemplo, calificar estudiantes nuevos) debe producir esta misma
tabla para que la aplicación la muestre sin cambios.
"""

import io
from typing import Final

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from desercion.experimento_a.constantes import (
    CLASS_FRACTION,
    PERIOD_2,
    PERIOD_FLAG,
    REPRODUCTION_TOLERANCE,
)
from desercion.experimento_a.datos import DATA_DIR, load_features
from desercion.experimento_a.metricas import top_ranked

# Archivos del conjunto de prueba que lee la demostración (notebooks 4.2, 5.2 y 6.1).
PREDICTIONS_FILE: Final = DATA_DIR / "07_model_output/uci_prueba_predicciones.parquet"
SHAP_FILE: Final = DATA_DIR / "07_model_output/uci_shap_prueba_sin_financieras.parquet"
FEATURES_FILE: Final = DATA_DIR / "04_feature/uci_features_test.parquet"
MODEL_SCORE: Final = "modelo_A"  # escenario A: sin variables financieras (notebook 5.2)

KEYS: Final = ["student_id", "periodo"]
VALUE_PREFIX: Final = "valor__"
PIECE_PREFIX: Final = "pieza__"
SHAP_FIXED: Final = (
    "student_id",
    "periodo",
    "desercion",
    "puntaje_base",
    "puntaje",
    "probabilidad",
)

TOP_PIECES: Final = 5  # piezas que se muestran en la ficha, como en el notebook 6.1
REST_ROW: Final = "resto"  # identificador de la fila que suma las demás piezas
NO_VALUE: Final = "—"

# Nombres legibles de las 24 variables del modelo sin variables financieras (sin es_periodo_2).
# Variables originales: docs/codebook_uci_dropout.md. Variables derivadas en el notebook 4.2: campo
# "motivo" de conf/data_preparation/experimento_a_features.json.
VARIABLE_LABELS: Final[dict[str, str]] = {
    "Age at enrollment": "Edad al ingresar",
    "Admission grade": "Nota de admisión (escala de 0 a 200)",
    "Previous qualification (grade)": "Nota de la formación previa (escala de 0 a 200)",
    "Application order": "Orden de preferencia del programa al postular",
    # Indicadores anuales de Portugal (notebook 2, C8); el año de cada cohorte no está
    # documentado (codebook, línea 65).
    "Unemployment rate": "Tasa de desempleo del país en el año de su cohorte (%)",
    "Inflation rate": "Tasa de inflación del país en el año de su cohorte (%)",
    "GDP": "Variación del PIB del país en el año de su cohorte",
    "Curricular units 1st sem (enrolled)": "Materias inscritas en el primer semestre",
    "Curricular units 1st sem (evaluations)": "Evaluaciones presentadas en el primer semestre",
    "Curricular units 1st sem (grade)": "Nota promedio del primer semestre (escala de 0 a 20)",
    "tasa_aprobacion_1er_sem": "Materias aprobadas en el primer semestre (% de las inscritas)",
    "Displaced": "Estudia lejos de su hogar familiar*",  # ver DISPLACED_NOTE
    "es_hombre": "Sexo",
    "nota_previa_posible_relleno": (
        "La nota previa podría haberse completado con un valor estimado"
    ),
    "sin_evaluaciones_1er_sem": "Tiene al menos una materia sin evaluación en el primer semestre",
    "tiene_materias_homologadas_1er_sem": "Tiene materias homologadas en el primer semestre",
    "Course": "Programa académico",
    "via_ingreso": "Vía de ingreso",
    "estado_civil": "Estado civil",
    "formacion_previa_nivel": "Nivel de la formación previa",
    "nivel_educativo_madre": "Nivel educativo de la madre",
    "nivel_educativo_padre": "Nivel educativo del padre",
    "ocupacion_madre": "Ocupación de la madre",
    "ocupacion_padre": "Ocupación del padre",
}


# Nota de la ficha cuando aparece Displaced (el asterisco de su nombre legible).
DISPLACED_NOTE: Final = (
    "*Traducción de «displaced». El estudio original no lo define. En Portugal, «estudante "
    "deslocado» es el término habitual para quien vive fuera de su residencia familiar para "
    "estudiar."
)

# [C] Programas: nombres de docs/codebook_uci_dropout.md (línea 29), sin el 171, excluido del
# experimento (plan de acción, sección 1). Se muestran como "Nombre (código)".
COURSE_LABELS: Final[dict[str, str]] = {
    "33": "Tecnologías de Producción de Biocombustibles",
    "8014": "Servicio Social (nocturno)",
    "9003": "Agronomía",
    "9070": "Diseño de Comunicación",
    "9085": "Enfermería Veterinaria",
    "9119": "Ingeniería Informática",
    "9130": "Equinicultura",
    "9147": "Gestión",
    "9238": "Servicio Social",
    "9254": "Turismo",
    "9500": "Enfermería",
    "9556": "Higiene Oral",
    "9670": "Publicidad y Marketing",
    "9773": "Periodismo y Comunicación",
    "9853": "Educación Básica",
    "9991": "Gestión (nocturno)",
}

# [A] Categorías agrupadas en el notebook 4.2: "agrupaciones" y "fusiones_por_tamano" de
# conf/data_preparation/experimento_a_features.json; los códigos de cada grupo, según el codebook.
# Van por variable porque las fusiones cambian el significado de una misma categoría.
EDUCATION_LABELS: Final = {
    "primaria_o_menos": "Primaria o menos",
    "secundaria_incompleta": "Secundaria incompleta",
    "secundaria_completa": "Secundaria completa",
    "tecnica_postsecundaria": "Técnica postsecundaria",
    "superior": "Educación superior",
    "no_registrado": "No registrado",
}
PARENT_EDUCATION_LABELS: Final = {  # técnica postsecundaria fusionada con secundaria completa
    **{k: v for k, v in EDUCATION_LABELS.items() if k != "tecnica_postsecundaria"},
    "secundaria_completa": "Secundaria completa o técnica postsecundaria",
}
OCCUPATION_LABELS: Final = {
    "estudiante": "Estudiante",
    "alta": "Directivos, profesionales o técnicos",
    "media_no_manual": "Administrativos, servicios o ventas",
    "media_manual": "Agricultura, industria, construcción u operación de máquinas",
    "baja": "Trabajo no calificado",
    "fuerzas_armadas": "Fuerzas Armadas",
    "otra_situacion_o_sin_dato": "Otra situación o sin dato",
}
CATEGORY_LABELS: Final[dict[str, dict[str, str]]] = {
    "via_ingreso": {
        "general": "Concurso general de acceso (1.ª, 2.ª o 3.ª fase)",
        "mayor_23": "Mayores de 23 años",
        "titulado_o_transferencia": "Ya titulado, transferencia o cambio de programa",
        "otras": "Otras vías (contingentes especiales, decretos, estudiante internacional)",
    },
    "estado_civil": {
        "soltero": "Soltero/a",
        "casado_o_union": "Casado/a o en unión de hecho",
        "otro": "Viudo/a, divorciado/a o separado/a",
    },
    "formacion_previa_nivel": EDUCATION_LABELS,
    "nivel_educativo_madre": PARENT_EDUCATION_LABELS,
    "nivel_educativo_padre": PARENT_EDUCATION_LABELS,
    "ocupacion_madre": {  # fuerzas armadas fusionada con otra situación
        **{k: v for k, v in OCCUPATION_LABELS.items() if k != "fuerzas_armadas"},
        "otra_situacion_o_sin_dato": "Otra situación, Fuerzas Armadas o sin dato",
    },
    "ocupacion_padre": OCCUPATION_LABELS,
}

# Formato de los valores en la ficha.
YES_NO_VARIABLES: Final = (
    "Displaced",
    "nota_previa_posible_relleno",
    "sin_evaluaciones_1er_sem",
    "tiene_materias_homologadas_1er_sem",
)
WHOLE_NUMBER_VARIABLES: Final = (
    "Age at enrollment",
    "Application order",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
)
TWO_DECIMAL_VARIABLES: Final = ("GDP",)  # como vienen en los datos
SEX_VARIABLE: Final = "es_hombre"
APPROVAL_RATE: Final = "tasa_aprobacion_1er_sem"
FIRST_SEMESTER_GRADE: Final = "Curricular units 1st sem (grade)"
PREVIOUS_GRADE: Final = "Previous qualification (grade)"
FILLED_PREVIOUS_GRADE: Final = "nota_previa_posible_relleno"


def format_number(value: float, decimals: int) -> str:
    """Número con coma decimal, como en los notebooks."""
    return f"{value:.{decimals}f}".replace(".", ",")


def format_percent(value: float, decimals: int = 1) -> str:
    """Proporción de 0 a 1 como porcentaje con coma decimal (0,758 da "75,8 %")."""
    return f"{format_number(value * 100, decimals)} %"


def format_integer(value: int) -> str:
    """Número entero con punto de miles, como en los notebooks (3367 da "3.367")."""
    return f"{value:,}".replace(",", ".")


def format_coded(variable: str, value: object) -> str | None:
    """Texto de las variables de sí o no, del sexo, del programa y de las categorías agrupadas.

    Devuelve ``None`` si la variable es numérica.
    """
    if variable == SEX_VARIABLE:
        return "hombre" if value == 1 else "mujer"
    if variable in YES_NO_VARIABLES:
        return "sí" if value == 1 else "no"
    if variable == "Course":
        code = str(value)
        return f"{COURSE_LABELS[code]} ({code})" if code in COURSE_LABELS else code
    if variable in CATEGORY_LABELS:
        return CATEGORY_LABELS[variable].get(str(value), str(value))
    return None


def format_numeric(variable: str, value: float) -> str:
    """Texto de una variable numérica: porcentaje, nota cero o número con 0, 1 o 2 decimales."""
    if variable == APPROVAL_RATE:
        return format_percent(value, decimals=0)
    if variable == FIRST_SEMESTER_GRADE and value == 0:
        # Codebook, línea 54: el 0 no es una calificación, coincide con no aprobar ninguna materia.
        return "sin nota (no aprobó ninguna materia)"
    decimals = 1
    if variable in WHOLE_NUMBER_VARIABLES:
        decimals = 0
    elif variable in TWO_DECIMAL_VARIABLES:
        decimals = 2
    return format_number(value, decimals)


def format_value(row: pd.Series, variable: str) -> str:
    """Valor de una variable de un estudiante en texto legible, para la ficha."""
    value = row[VALUE_PREFIX + variable]
    if pd.isna(value):
        return NO_VALUE
    coded = format_coded(variable, value)
    if coded is not None:
        return coded
    text = format_numeric(variable, float(value))
    if variable == PREVIOUS_GRADE and row.get(VALUE_PREFIX + FILLED_PREVIOUS_GRADE) == 1:
        text += " (posible valor estimado)"
    return text


WEIGHT_BAR_WIDTH: Final = 20  # bloques de la pieza más grande en la columna "Peso"
WEIGHT_BLOCK: Final = "█"


def score_to_risk(score: float) -> float:
    """Convierte un puntaje del modelo (log-odds) en riesgo: 1 / (1 + exp(-puntaje))."""
    return float(1 / (1 + np.exp(-score)))


def weight_bars(pieces: pd.Series, width: int = WEIGHT_BAR_WIDTH) -> list[str]:
    """Barras de texto proporcionales al tamaño de cada pieza, sin números (columna "Peso").

    La pieza más grande en tamaño ocupa ``width`` bloques y las demás, en proporción; una pieza
    distinta de cero tiene al menos un bloque. Compara las piezas dentro de un estudiante.
    """
    sizes = [abs(float(piece)) for piece in pieces]
    largest = max(sizes, default=0.0)
    if largest == 0:
        return ["" for _ in sizes]
    return [WEIGHT_BLOCK * (max(1, round(s / largest * width)) if s > 0 else 0) for s in sizes]


def effects_lines(pieces: pd.DataFrame) -> list[str]:
    """Lo que más subió y lo que más bajó el riesgo, una línea por viñeta, sin la fila del resto.

    Recibe la tabla de ``student_pieces``. Omite la línea que no tenga piezas en ese sentido.
    """
    shown = pieces.loc[pieces["variable"] != REST_ROW]
    lines = []
    up = shown.loc[shown["pieza"] > 0]
    if len(up):
        top = up.loc[up["pieza"].idxmax()]
        lines.append(f"Lo que más lo subió: {top['nombre']}: {top['valor_mostrado']}.")
    down = shown.loc[shown["pieza"] < 0]
    if len(down):
        bottom = down.loc[down["pieza"].idxmin()]
        lines.append(f"Lo que más lo bajó: {bottom['nombre']}: {bottom['valor_mostrado']}.")
    return lines


def check_gap(gap: float, message: str) -> None:
    """Se detiene si la diferencia supera la tolerancia (o no se puede calcular)."""
    if not gap <= REPRODUCTION_TOLERANCE:
        raise ValueError(f"{message} (diferencia máxima {gap:.1e})")


def build_demo_table(
    predictions: pd.DataFrame, features: pd.DataFrame, shap: pd.DataFrame
) -> pd.DataFrame:
    """Une predicciones, variables y piezas SHAP del periodo 2 en la tabla de la demostración.

    Une por ``student_id`` y ``periodo``, nunca por posición, y se detiene con ``ValueError`` si
    un estudiante está repetido o falta en alguna tabla, si la probabilidad de SHAP no es la de
    ``modelo_A``, si el riesgo no corresponde al puntaje, si el puntaje base más las piezas no da
    el puntaje de algún estudiante o si la pieza de ``es_periodo_2`` no vale cero. El formato de
    la tabla está en el docstring del módulo.
    """
    variables = [column for column in shap.columns if column not in SHAP_FIXED]
    missing = [variable for variable in variables if variable not in features.columns]
    if missing:
        raise ValueError(f"Faltan variables en la tabla de variables: {missing}")

    def period_2(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        return frame.loc[frame["periodo"] == PERIOD_2, [*KEYS, *columns]]

    outcome = ["desercion"] if "desercion" in predictions.columns else []  # solo en prueba
    scores = period_2(predictions, [*outcome, MODEL_SCORE])
    values = period_2(features, variables).rename(columns=lambda c: rename(c, VALUE_PREFIX))
    pieces = period_2(shap, ["puntaje_base", *variables, "puntaje", "probabilidad"]).rename(
        columns=lambda c: rename(c, PIECE_PREFIX, keep=("puntaje_base", "puntaje", "probabilidad"))
    )
    merged = scores.merge(values, on=KEYS, how="inner", validate="one_to_one").merge(
        pieces, on=KEYS, how="inner", validate="one_to_one"
    )
    if not len(merged) == len(scores) == len(values) == len(pieces):
        raise ValueError(
            "Los estudiantes del periodo 2 no coinciden entre predicciones, variables y SHAP: "
            f"{len(scores)}, {len(values)} y {len(pieces)} registros; {len(merged)} en común"
        )

    risk = merged[MODEL_SCORE]
    piece_columns = [PIECE_PREFIX + variable for variable in variables]
    check_gap(
        float((merged["probabilidad"] - risk).abs().max()),
        f"La probabilidad de SHAP no coincide con {MODEL_SCORE}",
    )
    check_gap(
        float((merged["puntaje"].map(score_to_risk) - risk).abs().max()),
        "El riesgo no corresponde al puntaje",
    )
    check_gap(
        float(
            (merged["puntaje_base"] + merged[piece_columns].sum(axis=1) - merged["puntaje"])
            .abs()
            .max()
        ),
        "El puntaje base más las piezas no da el puntaje de algún estudiante",
    )
    if PERIOD_FLAG in variables:
        check_gap(
            float(merged[PIECE_PREFIX + PERIOD_FLAG].abs().max()),
            f"La pieza de {PERIOD_FLAG} no vale cero en el periodo 2",
        )

    kept = [variable for variable in variables if variable != PERIOD_FLAG]
    columns = [
        "student_id",
        "periodo",
        "riesgo",
        "puntaje_base",
        "puntaje",
        *[VALUE_PREFIX + variable for variable in kept],
        *[PIECE_PREFIX + variable for variable in kept],
        *outcome,
    ]
    return merged.rename(columns={MODEL_SCORE: "riesgo"})[columns].reset_index(drop=True)


def rename(column: str, prefix: str, keep: tuple[str, ...] = ()) -> str:
    """Agrega el prefijo a las columnas de variables; las llaves y las de ``keep`` no cambian."""
    if column in KEYS or column in keep:
        return column
    return prefix + column


def load_test_demo_table() -> pd.DataFrame:
    """Tabla de la demostración con los estudiantes de prueba, desde los archivos guardados.

    Lee las predicciones del notebook 5.2, las variables del notebook 4.2 y las piezas SHAP del
    notebook 6.1. No carga el modelo ni escribe nada.
    """
    return build_demo_table(
        pd.read_parquet(PREDICTIONS_FILE), load_features("test"), pd.read_parquet(SHAP_FILE)
    )


def test_figures(table: pd.DataFrame | None = None) -> dict[str, float]:
    """Cifras de la página Inicio que salen del conjunto de prueba (Issue 83). Sin Streamlit.

    Con la tabla de la demostración de prueba (``load_test_demo_table`` si no se da otra): los
    conteos del aviso de error (``list_summary`` con el umbral de riesgo alto), el umbral, el
    riesgo de partida (el puntaje base de SHAP, igual para todos), Average Precision y ROC AUC en
    el segundo semestre, y los estudiantes de entrenamiento y de prueba. Nada se escribe a mano.
    """
    table = load_test_demo_table() if table is None else table
    threshold = high_risk_threshold(table)
    summary = list_summary(risk_list(table, threshold=threshold))
    if summary is None:
        raise ValueError("La tabla de prueba no tiene el resultado real")
    base = table["puntaje_base"].unique()
    if len(base) != 1:
        raise ValueError(f"El puntaje base no es único: {base}")
    return {
        **summary,
        "fraccion_contactada": CLASS_FRACTION,
        "umbral_riesgo_alto": threshold,
        "riesgo_de_partida": score_to_risk(float(base[0])),
        "average_precision": float(average_precision_score(table["desercion"], table["riesgo"])),
        "area_roc": float(roc_auc_score(table["desercion"], table["riesgo"])),
        "estudiantes_entrenamiento": int(load_features("train")["student_id"].nunique()),
        "estudiantes_prueba": int(load_features("test")["student_id"].nunique()),
    }


def demo_variables(columns: pd.Index) -> list[str]:
    """Variables de la tabla de la demostración, en su orden (las que tienen pieza)."""
    return [str(c).removeprefix(PIECE_PREFIX) for c in columns if str(c).startswith(PIECE_PREFIX)]


def risk_list(
    table: pd.DataFrame, fraction: float = CLASS_FRACTION, threshold: float | None = None
) -> pd.DataFrame:
    """Estudiantes ordenados de mayor a menor riesgo, con su puesto y si tienen riesgo alto.

    Usa el mismo orden y desempate de ``top_ranked`` (sección 5.2, decisión 5). Sin
    ``threshold``, la columna ``llamado`` marca a los primeros ``round(n · fracción)``: los
    llamados del notebook 5.2. Con ``threshold`` (``high_risk_threshold`` de la prueba), marca a
    todo estudiante con riesgo igual o mayor, también a los nuevos.
    """
    order = top_ranked(table["riesgo"].to_numpy(), 1.0)
    ranked = table.iloc[order].reset_index(drop=True)
    ranked.insert(0, "puesto", np.arange(1, len(ranked) + 1))
    if threshold is None:
        marked = ranked["puesto"] <= round(len(ranked) * fraction)
    else:
        marked = ranked["riesgo"] >= threshold
    ranked.insert(1, "llamado", marked)
    return ranked


def high_risk_threshold(table: pd.DataFrame, fraction: float = CLASS_FRACTION) -> float:
    """Umbral de "Riesgo alto": el riesgo del último llamado de ``risk_list``.

    Se calcula con la tabla de prueba (allí, el estudiante 73) y se aplica también a los nuevos.
    """
    ranked = risk_list(table, fraction)
    return float(ranked.loc[ranked["llamado"], "riesgo"].iloc[-1])


# Página «Resumen del grupo» (Issue 89): describe al grupo cargado, sin el resultado real.
COMPARISON_VARIABLES: Final = (
    APPROVAL_RATE,
    FIRST_SEMESTER_GRADE,
    "Age at enrollment",
)
HISTOGRAM_STEP_POINTS: Final = 1  # tramos de 1 punto porcentual
HISTOGRAM_CAP_POINTS: Final = 20  # el último tramo junta a los de 20 % o más


def group_summary(total: int, ranked: pd.DataFrame, rejected: int) -> dict[str, float | None]:
    """Cifras del grupo cargado: filas del archivo, aceptados, rechazados y riesgo alto.

    Recibe el total de filas del archivo, la tabla de ``risk_list`` de los aceptados y el
    número de rechazados. La proporción de riesgo alto es sobre los aceptados (``None`` si no hay).
    """
    accepted = len(ranked)
    high = int(ranked["llamado"].sum()) if accepted else 0
    return {
        "estudiantes": total,
        "aceptados": accepted,
        "rechazados": rejected,
        "riesgo_alto": high,
        "proporcion_riesgo_alto": high / accepted if accepted else None,
    }


def risk_histogram(
    ranked: pd.DataFrame,
    step_points: int = HISTOGRAM_STEP_POINTS,
    cap_points: int = HISTOGRAM_CAP_POINTS,
) -> pd.DataFrame:
    """Estudiantes por tramo de riesgo, en puntos porcentuales, con todos los tramos.

    Tramos de ``step_points`` desde 0 hasta ``cap_points``; el último junta a los de
    ``cap_points`` o más, para que unos pocos riesgos altos no aplasten al resto del gráfico.
    Columnas: ``desde`` y ``hasta`` (puntos; el último tramo se dibuja con el mismo ancho),
    ``estudiantes``, ``tramo`` (texto) y ``abierto`` (``True`` solo en el último, el de
    ``cap_points`` o más). Con 0 aceptados, todos los tramos valen cero.
    """
    n_bins = cap_points // step_points
    points = np.round(ranked["riesgo"].to_numpy(dtype=float) * 100, 9)  # sin errores de redondeo
    index = np.minimum(np.floor(points / step_points), n_bins).astype(int)
    counts = np.bincount(index, minlength=n_bins + 1)
    starts = np.arange(n_bins + 1) * step_points
    labels = [f"{start} % a {start + step_points} %" for start in starts[:-1]]
    return pd.DataFrame(
        {
            "desde": starts,
            "hasta": starts + step_points,
            "estudiantes": counts,
            "tramo": [*labels, f"{cap_points} % o más"],
            "abierto": np.arange(n_bins + 1) == n_bins,
        }
    )


def group_comparison(
    ranked: pd.DataFrame, variables: tuple[str, ...] = COMPARISON_VARIABLES
) -> pd.DataFrame:
    """Medianas de algunas variables en los de riesgo alto y en el resto del grupo cargado.

    Una fila por variable, con su nombre legible. Si un grupo no tiene estudiantes, su mediana
    queda vacía (``NaN``). Describe al grupo: no usa el resultado real.
    """
    high = ranked["llamado"].to_numpy(dtype=bool) if len(ranked) else np.array([], dtype=bool)
    rows = []
    for variable in variables:
        values = ranked[VALUE_PREFIX + variable].astype(float)
        rows.append(
            {
                "variable": variable,
                "nombre": VARIABLE_LABELS[variable],
                "riesgo_alto": values[high].median() if high.any() else np.nan,
                "resto": values[~high].median() if (~high).any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def format_median(variable: str, value: float) -> str:
    """Texto de una mediana del resumen: porcentaje, nota con 1 decimal o edad; "—" si no hay."""
    if pd.isna(value):
        return NO_VALUE
    if variable == APPROVAL_RATE:
        return format_percent(value, decimals=0)
    if variable == FIRST_SEMESTER_GRADE:
        return format_number(value, 1)
    return format_number(value, 0 if float(value).is_integer() else 1)


RESULTS_SHEET: Final = "resultados"


def results_excel(ranked: pd.DataFrame) -> bytes:
    """Excel de resultados de la lista de riesgo, escrito en memoria (Issue 83).

    Una fila por estudiante aceptado, en el orden de la lista: ``student_id``, el riesgo en
    porcentaje con 1 decimal, si tiene riesgo alto ("Sí" o "No") y su puesto (1 = mayor riesgo).
    Recibe la tabla de ``risk_list``.
    """
    table = pd.DataFrame(
        {
            "student_id": ranked["student_id"].to_numpy(),
            "Riesgo (%)": (ranked["riesgo"].to_numpy() * 100).round(1),
            "Riesgo alto": ["Sí" if flag else "No" for flag in ranked["llamado"]],
            "Puesto": ranked["puesto"].to_numpy(),
        }
    )
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        table.to_excel(writer, sheet_name=RESULTS_SHEET, index=False)
    return buffer.getvalue()


def high_risk_line(ranked: pd.DataFrame, threshold: float) -> str:
    """Cuántos estudiantes de la lista tienen riesgo alto ("N de M"), o que ninguno lo tiene."""
    marked, total = int(ranked["llamado"].sum()), len(ranked)
    level = format_percent(threshold)
    detail = f"(riesgo de {level} o más)"
    if marked == 0:
        return f"Ninguno de los {total} estudiantes tiene riesgo alto {detail}."
    return f"{marked} de {total} estudiantes con riesgo alto {detail}."


def list_summary(ranked: pd.DataFrame) -> dict[str, int] | None:
    """Conteos del aviso de error de la lista; ``None`` si no hay resultado real."""
    if "desercion" not in ranked.columns:
        return None
    called = ranked["llamado"].to_numpy(dtype=bool)
    dropped = ranked["desercion"].to_numpy() == 1
    return {
        "estudiantes": len(ranked),
        "llamadas": int(called.sum()),
        "desertores_llamados": int((called & dropped).sum()),
        "desertores": int(dropped.sum()),
        "desertores_fuera": int((~called & dropped).sum()),
    }


def error_notice(summary: dict[str, int]) -> dict[str, str]:
    """Textos del aviso "Posibilidad de error", con los conteos de ``list_summary`` en la prueba.

    "detectados" es el Recall y "aciertos", la Precision de los marcados como riesgo alto. Un
    porcentaje que no se puede calcular (sin casos o sin marcados) sale como "—". Los textos usan
    los términos del informe: casos y contacto (Issue 83).
    """
    hits, called = summary["desertores_llamados"], summary["llamadas"]
    dropped, missed = summary["desertores"], summary["desertores_fuera"]

    def share(part: int, whole: int) -> str:
        return format_percent(part / whole, decimals=0) if whole else NO_VALUE

    not_detected = "En los datos de prueba no hubo casos de abandono académico temprano."
    if dropped:
        not_detected = (
            f"Es decir, el {share(missed, dropped)} de los casos ({missed} de {dropped}) no "
            "estaba entre los estudiantes marcados como de riesgo alto: el modelo no pudo "
            "detectarlos."
        )
    return {
        "contactados": (
            f"En los datos de prueba se propone contactar a los {called} estudiantes de mayor "
            f"riesgo, el {share(called, summary['estudiantes'])} de la muestra."
        ),
        "detectados": share(hits, dropped),
        "detectados_conteo": f"{hits} de {dropped}",
        "aciertos": share(hits, called),
        "aciertos_conteo": f"{hits} de {called}",
        "no_detectados": not_detected,
    }


def direction(piece: float) -> str:
    """Si una pieza sube o baja el riesgo del estudiante frente al puntaje base."""
    if piece > 0:
        return "sube el riesgo"
    if piece < 0:
        return "baja el riesgo"
    return "no cambia el riesgo"


def student_pieces(row: pd.Series, top: int = TOP_PIECES) -> pd.DataFrame:
    """Las piezas más grandes en tamaño de un estudiante y el resto sumado, en la escala del puntaje.

    Una fila por variable, con su nombre legible, el valor del estudiante (en bruto y en texto),
    la pieza y su dirección, más la fila del resto: "suma de las otras N variables", que mezcla
    piezas que suben y que bajan. El puntaje base más todas las piezas de la tabla es igual al
    puntaje del estudiante.
    """
    variables = demo_variables(row.index)
    pieces = pd.Series({v: float(row[PIECE_PREFIX + v]) for v in variables}, dtype=float)
    largest = list(pieces.abs().sort_values(ascending=False, kind="stable").index[:top])
    rest = pieces.drop(largest)
    rows = [
        {
            "variable": variable,
            "nombre": VARIABLE_LABELS.get(variable, variable),
            "valor": row[VALUE_PREFIX + variable],
            "valor_mostrado": format_value(row, variable),
            "pieza": pieces[variable],
        }
        for variable in largest
    ]
    rows.append(
        {
            "variable": REST_ROW,
            "nombre": f"suma de las otras {len(rest)} variables",
            "valor": None,
            "valor_mostrado": NO_VALUE,
            "pieza": float(rest.sum()),
        }
    )
    result = pd.DataFrame(rows)
    result["direccion"] = [direction(piece) for piece in result["pieza"]]
    return result

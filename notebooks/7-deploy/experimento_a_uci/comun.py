"""Piezas comunes de las páginas de la demostración (Issue 83).

Las páginas (``paginas/inicio.py`` y ``paginas/predecir.py``) importan este módulo: Streamlit pone
la carpeta de ``app.py`` en la ruta de búsqueda. Ninguna cifra se escribe a mano: todas salen de
``test_figures`` (archivos guardados del conjunto de prueba) y de ``describe_model_a`` (modelo
guardado y finalistas del notebook 5.3).

Estado de la sesión: ``LOADED`` guarda el resultado (o el error) del último archivo subido, y
``SELECTED`` el estudiante cuya ficha se muestra; la selección de la tabla lo actualiza. Los dos
sobreviven al cambiar de página.
"""

import io
from typing import Any, BinaryIO

import altair as alt
import pandas as pd
import streamlit as st

from desercion.experimento_a.constantes import CLASS_FRACTION
from desercion.experimento_a.demostracion import (
    DISPLACED_NOTE,
    effects_lines,
    error_notice,
    format_number,
    format_percent,
    load_test_demo_table,
    risk_list,
    score_to_risk,
    student_pieces,
    weight_bars,
)
from desercion.experimento_a.demostracion import test_figures as compute_test_figures
from pipelines.feature_pipeline.plantilla import read_template, write_template
from pipelines.feature_pipeline.preparacion import validate
from pipelines.inference_pipeline.inferencia import describe_model_a, score_new_students

HOME_PAGE = "paginas/inicio.py"
PREDICT_PAGE = "paginas/predecir.py"
PREDICT_TITLE = "Predecir mis estudiantes"
SUMMARY_PAGE = "paginas/resumen.py"
SUMMARY_TITLE = "Resumen del grupo"
HISTOGRAM_NOTE = (
    "Cada barra cuenta a los estudiantes con un riesgo en ese tramo de 1 punto; la última reúne "
    "a los de 20 % o más. La línea marca el umbral de «Riesgo alto», el mismo de la lista."
)
COMPARISON_NOTE = (
    "Mediana de cada grupo. Describe al grupo cargado: que los de riesgo alto tengan otros "
    "valores no significa que esas variables provoquen el abandono académico temprano. Con "
    "pocos estudiantes de riesgo alto, estas cifras cambian mucho de un grupo a otro."
)
BAR_COLOR = "#4c78a8"  # azul por defecto de Vega-Lite
OPEN_BAR_COLOR = "#9ecae9"  # el mismo azul, más claro: el tramo abierto (20 % o más)
HIGH_RISK = "Riesgo alto"
TECHNICAL_DETAIL = "Detalle técnico (para el equipo de análisis)"
CLASS_SHARE = format_percent(CLASS_FRACTION, decimals=0)  # "10 %"
# Conteos de list_summary que usa error_notice
ERROR_COUNTS = ("estudiantes", "llamadas", "desertores_llamados", "desertores", "desertores_fuera")
TEMPLATE_NAME = "plantilla_estudiantes_nuevos.xlsx"
RESULTS_NAME = "resultados_riesgo.xlsx"
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
CALLED_STYLE = "background-color: rgba(230, 150, 30, 0.22)"  # se lee en tema claro y oscuro
MINUS = chr(0x2212)  # signo menos tipográfico

# Claves de st.session_state
LOADED = "estudiantes_cargados"  # resultado (o error) del último archivo subido
SELECTED = "estudiante_elegido"  # student_id de la ficha abierta
RISK_TABLE = "tabla_de_riesgo"  # selección de la tabla de la lista de riesgo

# Nombres legibles de los candidatos del notebook 5.3 (constantes.CANDIDATES)
ALGORITHM_NAMES = {
    "arbol_decision": "árbol de decisión",
    "regresion_logistica": "regresión logística",
    "bosque_aleatorio": "Random Forest",
    "aumento_gradiente": "Gradient Boosting",
    "xgboost": "XGBoost",
    "red_neuronal": "red neuronal",
}
BALANCE_NAMES = {"sin_balanceo": "sin balanceo", "con_balanceo": "con balanceo"}

ERROR_INTRO = (
    "Todo modelo predictivo puede equivocarse, y este riesgo debe considerarse al usar los "
    "resultados actuales. En los datos de prueba el modelo se comportó así:"
)
RECALL_HELP = (
    f"Recall al {CLASS_SHARE}: de los casos de abandono académico temprano, qué proporción "
    "estaba entre los de riesgo alto"
)
PRECISION_HELP = (
    f"Precision al {CLASS_SHARE}: de los estudiantes marcados como riesgo alto, qué proporción "
    "resultó ser un caso de abandono académico temprano"
)
READ_ERROR = (
    "No se pudo leer el archivo como la plantilla. Pista: suba la plantilla de Excel (.xlsx) "
    "descargada aquí, con la hoja «estudiantes» y sus encabezados sin cambios."
)
INTERNAL_ERROR = (
    "Error interno del programa, no del archivo: el cálculo del riesgo no pasó sus "
    "comprobaciones. Avise al equipo de análisis."
)
RISK_NOTE = (
    "El riesgo es la probabilidad estimada de abandono académico temprano en el segundo "
    "semestre. Por ejemplo, de cada 100 estudiantes con riesgo de 20 %, se espera que unos 20 "
    "sean casos. Es una guía para priorizar el contacto, no un diagnóstico."
)
SHAP_NOTE = (
    "Esta explicación usa valores SHAP (notebook 6.1): reparten el riesgo del estudiante entre "
    "las variables según lo que miró el modelo. No son las causas del abandono académico "
    "temprano."
)
WEIGHT_NOTE = (
    "La barra compara cuánto pesó cada variable en este estudiante; no es un porcentaje de "
    "riesgo. Muestra lo que miró el modelo, no las causas del abandono académico temprano."
)
PIECES_NOTE = (
    "Las piezas están en la escala del puntaje, no son porcentajes, y no se suman directamente "
    "al riesgo. Una pieza positiva sube el riesgo del estudiante frente al puntaje base; una "
    "negativa lo baja. Muestran lo que miró el modelo para calcular el riesgo (valores SHAP, "
    "notebook 6.1), no las causas del abandono académico temprano."
)


@st.cache_data
def test_figures() -> dict[str, float]:
    """Cifras del conjunto de prueba (error, umbral, riesgo de partida y estudiantes)."""
    figures: dict[str, float] = compute_test_figures(load_test_demo_table())
    return figures


@st.cache_data
def model_description() -> dict[str, Any]:
    """Algoritmo, perillas, variables y selección del modelo A guardado."""
    description: dict[str, Any] = describe_model_a()
    return description


@st.cache_data
def template_bytes() -> bytes:
    """Plantilla de Excel con las filas de ejemplo, escrita en memoria."""
    buffer = io.BytesIO()
    write_template(buffer)
    return buffer.getvalue()


def winner_name(candidate: str) -> str:
    """Nombre legible de un candidato del 5.3 (por ejemplo, "Gradient Boosting sin balanceo")."""
    balance, algorithm = candidate.split("__")
    return f"{ALGORITHM_NAMES[algorithm]} {BALANCE_NAMES[balance]}"


def high_risk_threshold() -> float:
    """Umbral de "Riesgo alto": el riesgo del último contactado en la prueba."""
    return float(test_figures()["umbral_riesgo_alto"])


def error_box() -> None:
    """Recuadro "Posibilidad de error", siempre con los resultados de la prueba.

    El cálculo es el de la versión 2 (``list_summary`` y ``error_notice``); solo cambian los
    términos: casos y contacto (Issue 83).
    """
    figures = test_figures()
    notice = error_notice({key: int(figures[key]) for key in ERROR_COUNTS})
    with st.container(border=True):
        st.write(ERROR_INTRO)
        detected, hits = st.columns(2)
        detected.metric("Casos detectados", notice["detectados"], help=RECALL_HELP)
        detected.caption(notice["detectados_conteo"])
        hits.metric("Aciertos entre los de riesgo alto", notice["aciertos"], help=PRECISION_HELP)
        hits.caption(notice["aciertos_conteo"])
        st.write(notice["no_detectados"])
        st.caption(notice["contactados"])


def risk_chart(histogram: pd.DataFrame, threshold: float) -> alt.LayerChart:
    """Histograma del riesgo del grupo (``risk_histogram``) con la línea del umbral rotulada.

    Barras rellenas desde 0; el tramo abierto (``abierto``, el de 20 % o más) va en un tono más
    claro del mismo azul y con su rótulo encima. El eje vertical empieza en 0, con marcas enteras.
    """
    last = int(histogram["hasta"].max())
    ticks = list(range(0, last, 5))
    base = alt.Chart(histogram)
    bars = base.mark_bar().encode(
        x=alt.X(
            "desde:Q",
            title="Riesgo estimado",
            scale=alt.Scale(domain=[0, last]),
            axis=alt.Axis(values=ticks, format="d", labelExpr="datum.label + ' %'"),
        ),
        x2="hasta:Q",
        y=alt.Y(
            "estudiantes:Q",
            title="Estudiantes",
            scale=alt.Scale(domainMin=0),
            axis=alt.Axis(format="d", tickMinStep=1),
        ),
        y2=alt.datum(0),
        color=alt.condition("datum.abierto", alt.value(OPEN_BAR_COLOR), alt.value(BAR_COLOR)),
        tooltip=[
            alt.Tooltip("tramo:N", title="Tramo"),
            alt.Tooltip("estudiantes:Q", title="Estudiantes"),
        ],
    )
    open_label = (
        base.transform_filter("datum.abierto")
        .mark_text(align="right", baseline="bottom", dy=-3)
        .encode(x="hasta:Q", y="estudiantes:Q", text="tramo:N")
    )
    line = pd.DataFrame(
        {"umbral": [threshold * 100], "rotulo": [f"{HIGH_RISK}: {format_percent(threshold)}"]}
    )
    rule = alt.Chart(line).mark_rule(strokeDash=[4, 4]).encode(x="umbral:Q")
    label = (
        alt.Chart(line)
        .mark_text(align="left", baseline="top", dx=4, dy=4)
        .encode(x="umbral:Q", y=alt.value(0), text="rotulo:N")
    )
    return alt.layer(bars, open_label, rule, label)


def score_upload(file: BinaryIO) -> dict[str, Any]:
    """Califica la plantilla subida: la lista de riesgo y los rechazados, o el mensaje de error.

    Separa tres tipos de error: el archivo no se puede leer como la plantilla, ``validate`` lo
    detiene (columnas faltantes o ``student_id`` repetidos, en español tal cual) o falla una
    comprobación interna del cálculo (``check_gap``), que no es culpa del archivo.
    """
    try:
        raw = read_template(file)
    except Exception:  # dañado, no es .xlsx o no tiene la hoja «estudiantes»
        return {"error": READ_ERROR}
    try:
        validate(raw)
    except ValueError as error:
        return {"error": f"No se pudo calificar el archivo. {error}"}
    try:
        table, rejected = score_new_students(raw)
    except Exception as error:
        return {"error": f"{INTERNAL_ERROR} ({error})"}
    ranked = risk_list(table, threshold=high_risk_threshold())
    return {"tabla": ranked, "rechazados": rejected, "total": len(raw)}


def yes_no(flag: bool) -> str:
    """Sí o no, en texto."""
    return "sí" if flag else "no"


def signed(value: float) -> str:
    """Puntaje o pieza con signo y 2 decimales, con coma decimal."""
    sign = "+" if value >= 0 else MINUS
    return f"{sign}{format_number(abs(value), 2)}"


def risk_table(ranked: pd.DataFrame) -> Any:
    """Tabla de la lista de riesgo, con los de riesgo alto resaltados (un ``Styler``)."""
    table = pd.DataFrame(
        {
            "Puesto": ranked["puesto"],
            "Estudiante": ranked["student_id"],
            "Riesgo": ranked["riesgo"].map(format_percent),
            "Prioridad": ranked["llamado"].map(lambda flag: HIGH_RISK if flag else ""),
            "Aprobación del primer semestre": ranked["valor__tasa_aprobacion_1er_sem"].map(
                lambda rate: format_percent(rate, decimals=0)
            ),
        }
    )
    called = ranked["llamado"]  # table y ranked comparten el índice
    return table.style.apply(
        lambda row: [CALLED_STYLE if called.at[row.name] else ""] * len(row), axis=1
    )


def student_card(ranked: pd.DataFrame, student_id: Any) -> None:
    """Ficha de un estudiante de la lista: riesgo, lo que más lo sube y lo baja, y SHAP.

    Es la ficha de la versión 2 (Issue 66), con los términos del informe (Issue 83).
    """
    row = ranked.loc[ranked["student_id"] == student_id].iloc[0]
    st.header(f"Ficha del estudiante {student_id}")
    columns = st.columns(3)
    columns[0].metric("Riesgo", format_percent(row["riesgo"]))
    columns[1].metric("Puesto", f"{row['puesto']} de {len(ranked)}")
    columns[2].metric(HIGH_RISK, yes_no(bool(row["llamado"])))

    pieces = student_pieces(row)
    risk = format_percent(row["riesgo"])
    st.subheader("Qué pesó en el riesgo de este estudiante")
    st.info(SHAP_NOTE)
    st.write(
        "Todos los estudiantes parten de un riesgo de "
        f"{format_percent(score_to_risk(row['puntaje_base']))}. Sus datos lo suben o lo bajan; "
        f"en este caso lo llevan a {risk}."
    )
    # El asterisco de Displaced se escapa para que no se lea como cursiva.
    lines = [line.replace("*", r"\*") for line in effects_lines(pieces)]
    if lines:
        st.markdown("\n".join(f"- {line}" for line in lines))
    st.dataframe(
        pd.DataFrame(
            {
                "Variable": pieces["nombre"],
                "Valor del estudiante": pieces["valor_mostrado"],
                "Sentido": pieces["direccion"],
                "Peso": weight_bars(pieces["pieza"]),
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(WEIGHT_NOTE)
    if "Displaced" in pieces["variable"].to_numpy():
        st.caption(DISPLACED_NOTE)

    with st.expander(TECHNICAL_DETAIL, expanded=False):
        st.write(
            f"Valores SHAP en escala de log-odds: puntaje base ({signed(row['puntaje_base'])}) "
            f"+ suma de las piezas ({signed(pieces['pieza'].sum())}) = puntaje del estudiante "
            f"({signed(row['puntaje'])}). Riesgo = 1 / (1 + e^{MINUS}puntaje) = {risk}. Por eso "
            "las piezas no se suman en porcentajes."
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Variable": pieces["nombre"],
                    "Valor del estudiante": pieces["valor_mostrado"],
                    "Pieza (puntaje)": pieces["pieza"].map(signed),
                    "Sentido": pieces["direccion"],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(PIECES_NOTE)

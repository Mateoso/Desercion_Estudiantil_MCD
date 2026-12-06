"""Piezas comunes de las páginas de la aplicación del Experimento C (Issue 105).

Imita a ``notebooks/7-deploy/experimento_a_uci/comun.py`` (respaldo-antes-de-limpieza) con código
propio. Se llamó ``comun_c`` y no ``comun`` para que Python no lo confundiera con el del A cuando
las pruebas de las dos aplicaciones corrían juntas. Las páginas lo importan: Streamlit pone la
carpeta de ``app_c.py``
en la ruta de búsqueda. Las cifras salen del modelo guardado y de los 842 del despliegue
(``aplicacion``); solo las de validación cruzada del notebook c_1 están escritas a mano.

Estado de la sesión: ``LOADED`` guarda el resultado (o el error) del último archivo subido,
``SELECTED`` el estudiante cuya ficha se muestra y ``QUOTA`` el cupo elegido en la barra
lateral. Los tres sobreviven al cambiar de página.
"""

import io
from typing import Any, BinaryIO

import altair as alt
import pandas as pd
import streamlit as st

from desercion.experimento_c.aplicacion import (
    FACTOR_COLUMNS,
    approved_text,
    deployment_figures,
    factor_text,
    format_number,
    format_percent,
    model_description,
    score_group,
    student_pieces,
    weight_bars,
)
from pipelines.feature_pipeline.plantilla import DISPLACED_NOTE, read_template, write_template
from pipelines.inference_pipeline.despliegue import QUOTAS, high_risk, load_model

HOME_PAGE = "paginas/inicio_c.py"
PREDICT_PAGE = "paginas/predecir_c.py"
PREDICT_TITLE = "Predecir mis estudiantes"
PREDICT_URL = "predecir"  # dirección de la página, sin el sufijo _c del archivo
SUMMARY_PAGE = "paginas/resumen_c.py"
SUMMARY_TITLE = "Resumen del grupo"
SUMMARY_URL = "resumen"
HIGH_RISK = "Riesgo alto"
TECHNICAL_DETAIL = "Detalle técnico (para el equipo de análisis)"
QUOTA_LABEL = "Cupo de atención"
TEMPLATE_NAME = "plantilla_estudiantes_nuevos_experimento_c.xlsx"
RESULTS_NAME = "resultados_riesgo_experimento_c.xlsx"
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
CALLED_STYLE = "background-color: rgba(230, 150, 30, 0.22)"  # se lee en tema claro y oscuro
BAR_COLOR = "#4c78a8"  # azul por defecto de Vega-Lite (una sola serie)
MINUS = chr(0x2212)  # signo menos tipográfico

# Claves de st.session_state
LOADED = "estudiantes_cargados"  # resultado (o error) del último archivo subido
SELECTED = "estudiante_elegido"  # student_id de la ficha abierta
RISK_TABLE = "tabla_de_riesgo"  # selección de la tabla de la lista de riesgo
QUOTA = "cupo_de_atencion"  # cupo elegido en la barra lateral

DEFINITION = (
    "Deserción: el estudiante había abandonado el programa al terminar su duración normal (no "
    "estaba matriculado ni se había graduado)."
)
QUOTA_HELP = (
    "Proporción de estudiantes que el equipo de bienestar puede atender. Define desde dónde un "
    "estudiante tiene «Riesgo alto»."
)
ERROR_INTRO = (
    "Todo modelo predictivo puede equivocarse. Con los estudiantes reservados, que el modelo no "
    "vio al aprender, el cupo elegido se comportó así:"
)
CONTACTED_HELP = "De los estudiantes contactados con este cupo, qué proporción desertó."
REACHED_HELP = "De todos los desertores, qué proporción quedó entre los contactados."
READ_ERROR = (
    "No se pudo leer el archivo como la plantilla. Pista: suba la plantilla de Excel (.xlsx) "
    "descargada aquí, con la hoja «estudiantes» y sus encabezados sin cambios."
)
INTERNAL_ERROR = (
    "Error interno del programa, no del archivo: el cálculo no pasó sus comprobaciones. Avise "
    "al equipo de análisis."
)
SHAP_NOTE = (
    "Esta explicación usa valores SHAP (notebook c_2): reparten el puntaje del estudiante entre "
    "las variables según lo que miró el modelo. No son las causas de la deserción."
)
WEIGHT_NOTE = (
    "La barra compara cuánto pesó cada variable en este estudiante; no es un porcentaje de "
    "riesgo. Muestra lo que miró el modelo, no las causas de la deserción."
)
PIECES_NOTE = (
    "Las piezas están en la escala interna del modelo (log-odds); no son porcentajes. Una pieza "
    "positiva sube el riesgo del estudiante frente al punto de partida del modelo; una negativa "
    "lo baja. Como el modelo aprendió con SMOTENC, ese punto de partida está inflado: las piezas "
    "sirven para comparar variables, no para leer un riesgo."
)
FACTORS_NOTE = (
    "Variable que más elevó el riesgo de cada estudiante con riesgo alto (su primer factor, "
    "según SHAP). Muestra lo que miró el modelo, no las causas de la deserción."
)
MEDIAN_NOTE = (
    "Cada cifra es la mediana: la mitad del grupo está por encima y la otra mitad por debajo."
)
COMPARISON_NOTE = (
    "Describe al grupo cargado: que los de riesgo alto tengan otros valores no significa que esas "
    "variables provoquen la deserción. Con pocos estudiantes de riesgo alto, estas cifras "
    "cambian mucho de un grupo a otro."
)


@st.cache_resource
def model() -> Any:
    """Modelo del Experimento C, cargado una sola vez."""
    return load_model()


@st.cache_data
def figures() -> dict[str, Any]:
    """Umbrales de cada cupo y cifras de «Posibilidad de error», con los 842 del despliegue."""
    result: dict[str, Any] = deployment_figures(model())
    return result


@st.cache_data
def description() -> dict[str, Any]:
    """Algoritmo, perillas y variables del modelo guardado."""
    result: dict[str, Any] = model_description(model())
    return result


@st.cache_data
def template_bytes() -> bytes:
    """Plantilla de Excel con las filas de ejemplo, escrita en memoria."""
    buffer = io.BytesIO()
    write_template(buffer)
    return buffer.getvalue()


def quota_selector() -> None:
    """Selector del cupo de atención en la barra lateral (10 % por defecto)."""
    st.sidebar.radio(
        QUOTA_LABEL,
        QUOTAS,
        format_func=lambda quota: format_percent(quota, decimals=0),
        key=QUOTA,
        help=QUOTA_HELP,
    )


def chosen_quota() -> float:
    """Cupo elegido en la barra lateral."""
    return float(st.session_state.get(QUOTA, QUOTAS[0]))


def marked_students(group: pd.DataFrame) -> pd.Series:
    """Riesgo alto de cada estudiante del grupo con el umbral del cupo elegido."""
    return high_risk(group, figures()["umbrales"][chosen_quota()])


def score_upload(file: BinaryIO) -> dict[str, Any]:
    """Califica la plantilla subida, o devuelve el mensaje de error.

    Separa tres tipos de error: el archivo no se puede leer como la plantilla, la validación lo
    detiene (columnas faltantes o ``student_id`` vacío, no entero o repetido) o falla una
    comprobación interna del cálculo, que no es culpa del archivo.
    """
    try:
        raw = read_template(file)
    except Exception:  # dañado, no es .xlsx o no tiene la hoja «estudiantes»
        return {"error": READ_ERROR}
    try:
        result = score_group(model(), raw)
    except ValueError as error:
        return {"error": f"No se pudo calificar el archivo. {error}"}
    except Exception as error:
        return {"error": f"{INTERNAL_ERROR} ({error})"}
    return {**result, "total": len(raw)}


def yes_no(flag: bool) -> str:
    """Sí o no, en texto."""
    return "sí" if flag else "no"


def signed(value: float) -> str:
    """Pieza con signo y 2 decimales, con coma decimal."""
    sign = "+" if value >= 0 else MINUS
    return f"{sign}{format_number(abs(value), 2)}"


def escape(text: str) -> str:
    """Escapa el asterisco de Displaced para que Markdown no lo lea como cursiva."""
    return text.replace("*", r"\*")


def error_box() -> None:
    """Recuadro «Posibilidad de error» con la fila del cupo elegido (notebook c_2, sección 7)."""
    quota = chosen_quota()
    row = figures()["cupos"].loc[quota]
    contacted, dropped = int(row["contactados"]), int(row["desertaron"])
    dropouts = int(row["desertores"])
    share = format_percent(quota, decimals=0)
    with st.container(border=True):
        st.write(ERROR_INTRO)
        hits, reached = st.columns(2)
        hits.metric(
            "Desertores entre los contactados",
            format_percent(dropped / contacted),
            help=CONTACTED_HELP,
        )
        hits.caption(f"{dropped} de {contacted} contactados")
        reached.metric(
            "Desertores alcanzados", format_percent(float(row["alcanzados"])), help=REACHED_HELP
        )
        reached.caption(
            f"{dropped} de {dropouts} desertores; máximo posible con este cupo: "
            f"{format_percent(float(row['maximo_posible']))}"
        )
        st.write(
            f"Es decir, {dropouts - dropped} de los {dropouts} desertores quedaron fuera del cupo "
            f"de {share}: el equipo no los contactaría."
        )


def factor_chart(counts: pd.DataFrame) -> alt.LayerChart:
    """Barras horizontales de ``aplicacion.main_factor_counts``.

    Una barra por variable, con su nombre en español en el eje vertical y en el orden de la
    tabla: de más a menos estudiantes, la más frecuente arriba. Un solo color (una sola serie,
    sin leyenda). El número va al final de cada barra y también al pasar el cursor.
    """
    variable, students = counts.columns  # nombres en español de las dos columnas
    data = counts.set_axis(["variable", "estudiantes"], axis=1)
    base = alt.Chart(data).encode(
        y=alt.Y("variable:N", title=None, sort=None, axis=alt.Axis(labelLimit=0)),
        x=alt.X(
            "estudiantes:Q",
            title=students,
            scale=alt.Scale(domainMin=0),
            axis=alt.Axis(format="d", tickMinStep=1),
        ),
        tooltip=[
            alt.Tooltip("variable:N", title=variable),
            alt.Tooltip("estudiantes:Q", title=students),
        ],
    )
    bars = base.mark_bar(color=BAR_COLOR, cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
    labels = base.mark_text(align="left", baseline="middle", dx=4).encode(text="estudiantes:Q")
    return alt.layer(bars, labels)


def risk_table(group: pd.DataFrame, marked: pd.Series) -> Any:
    """Tabla de la lista de riesgo, con los de riesgo alto resaltados (un ``Styler``).

    Sin columna de riesgo: puesto, estudiante, prioridad y materias aprobadas.
    """
    table = pd.DataFrame(
        {
            "Puesto": group["puesto"],
            "Estudiante": group.index,
            "Prioridad": [HIGH_RISK if flag else "" for flag in marked],
            "Materias aprobadas en el primer semestre": [
                approved_text(row) for _, row in group.iterrows()
            ],
        },
        index=group.index,
    )
    return table.style.apply(
        lambda row: [CALLED_STYLE if marked.at[row.name] else ""] * len(row), axis=1
    )


def student_card(group: pd.DataFrame, pieces: pd.DataFrame, student_id: Any) -> None:
    """Ficha de un estudiante: puesto, riesgo alto, sus 3 factores y la tabla de sus piezas SHAP."""
    row = group.loc[student_id]
    marked = marked_students(group)
    st.header(f"Ficha del estudiante {student_id}")
    columns = st.columns(2)
    columns[0].metric("Puesto", f"{row['puesto']} de {len(group)}")
    columns[1].metric(HIGH_RISK, yes_no(bool(marked.at[student_id])))

    st.subheader("Lo que más eleva su riesgo")
    factors = [factor_text(row, row[column]) for column in FACTOR_COLUMNS if row[column]]
    if factors:
        st.markdown("\n".join(f"{n}. {escape(text)}" for n, text in enumerate(factors, start=1)))
    else:
        st.write("Ninguna variable eleva su riesgo frente al punto de partida del modelo.")

    table = student_pieces(row, pieces.loc[student_id])
    st.subheader("Qué pesó en el riesgo de este estudiante")
    st.info(SHAP_NOTE)
    st.dataframe(
        pd.DataFrame(
            {
                "Variable": table["nombre"],
                "Valor del estudiante": table["valor_mostrado"],
                "Sentido": table["direccion"],
                "Peso": weight_bars(table["pieza"]),
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(WEIGHT_NOTE)
    shown = [*table["variable"], *(row[column] for column in FACTOR_COLUMNS)]
    if "Displaced" in shown:
        st.caption(DISPLACED_NOTE)

    with st.expander(TECHNICAL_DETAIL, expanded=False):
        st.dataframe(
            pd.DataFrame(
                {
                    "Variable": table["nombre"],
                    "Valor del estudiante": table["valor_mostrado"],
                    "Pieza (escala del modelo)": table["pieza"].map(signed),
                    "Sentido": table["direccion"],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(PIECES_NOTE)

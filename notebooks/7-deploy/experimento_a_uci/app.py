"""Demostración del Experimento A: lista de riesgo, ficha del estudiante y carga de nuevos.

Se ejecuta con:

    uv run streamlit run notebooks/7-deploy/experimento_a_uci/app.py

Dos fuentes de estudiantes, elegidas en la barra lateral:

- **Estudiantes de prueba:** archivos ya guardados, con
  ``desercion.experimento_a.demostracion.load_test_demo_table``.
- **Estudiantes cargados:** la plantilla de Excel subida en la pantalla de carga, calificada con
  ``pipelines.inference_pipeline.inferencia.score_new_students`` (lee el modelo guardado).

No entrena y no escribe nada en disco ni en ``data/``: la plantilla se descarga desde memoria y
el archivo subido se lee en memoria. Las pantallas solo reciben la tabla de la demostración,
cuyo formato está documentado en ``demostracion``.
"""

import io
from typing import Any, BinaryIO

import pandas as pd
import streamlit as st

from desercion.experimento_a.constantes import CLASS_FRACTION
from desercion.experimento_a.demostracion import (
    DISPLACED_NOTE,
    effects_lines,
    error_notice,
    format_number,
    format_percent,
    high_risk_line,
    high_risk_threshold,
    list_summary,
    load_test_demo_table,
    risk_list,
    score_to_risk,
    student_pieces,
    weight_bars,
)
from pipelines.feature_pipeline.plantilla import read_template, write_template
from pipelines.feature_pipeline.preparacion import validate
from pipelines.inference_pipeline.inferencia import score_new_students

DATA_NOTE = (
    "Datos públicos de una universidad de Portugal (conjunto de datos de la UCI; Realinho y "
    "colaboradores, 2022). Deserción: no aprobar ninguna materia en el semestre siguiente."
)
LOADED_DATA_NOTE = (
    "Estudiantes cargados con la plantilla. El modelo aprendió de datos públicos de una "
    "universidad de Portugal (conjunto de datos de la UCI; Realinho y colaboradores, 2022). "
    "Deserción: no aprobar ninguna materia en el semestre siguiente."
)
RISK_NOTE = (
    "El riesgo es la probabilidad estimada de que el estudiante deserte en el segundo semestre. "
    "Por ejemplo, de cada 100 estudiantes con riesgo de 20 %, se espera que unos 20 deserten. "
    "Es una guía para priorizar intervenciones, no un diagnóstico."
)
REAL_RESULT_NOTE = (
    "Solo es posible porque son datos de prueba: ya se sabe quién desertó. Con estudiantes "
    "nuevos no existe este dato."
)
ERROR_INTRO = (
    "Todo modelo predictivo puede equivocarse, y este riesgo debe considerarse al usar los "
    "resultados actuales. En los datos de prueba el modelo se comportó así:"
)
CLASS_SHARE = format_percent(CLASS_FRACTION, decimals=0)  # "10 %"
RECALL_HELP = (
    f"Recall al {CLASS_SHARE}: de los estudiantes que desertaron, qué proporción estaba entre "
    "los de riesgo alto"
)
PRECISION_HELP = (
    f"Precision al {CLASS_SHARE}: de los estudiantes marcados como riesgo alto, qué proporción "
    "desertó"
)
PIECES_NOTE = (
    "Las piezas están en la escala del puntaje, no son porcentajes, y no se suman directamente "
    "al riesgo. Una pieza positiva sube el riesgo del estudiante frente al puntaje base; una "
    "negativa lo baja. Muestran lo que miró el modelo para calcular el riesgo (valores SHAP, "
    "notebook 6.1), no las causas de la deserción."
)
WEIGHT_NOTE = (
    "La barra compara cuánto pesó cada variable en este estudiante; no es un porcentaje de "
    "riesgo. Muestra lo que miró el modelo, no las causas de la deserción."
)
SHAP_NOTE = (
    "Esta explicación usa valores SHAP (notebook 6.1): reparten el riesgo del estudiante entre "
    "las variables según lo que miró el modelo. No son las causas de la deserción."
)
UPLOAD_INTRO = (
    "Descargue la plantilla, escriba un estudiante por fila en la hoja «estudiantes» (las "
    "instrucciones están en la primera hoja) y súbala. El archivo se lee en memoria: no se "
    "guarda."
)
READ_ERROR = (
    "No se pudo leer el archivo como la plantilla. Pista: suba la plantilla de Excel (.xlsx) "
    "descargada aquí, con la hoja «estudiantes» y sus encabezados sin cambios."
)
INTERNAL_ERROR = (
    "Error interno del programa, no del archivo: el cálculo del riesgo no pasó sus "
    "comprobaciones. Avise al equipo de análisis."
)
NO_LOADED = (
    "Aún no hay estudiantes cargados y aceptados. Súbalos en la pantalla «Cargar estudiantes "
    "nuevos»."
)
HIGH_RISK = "Riesgo alto"
MINUS = chr(0x2212)  # signo menos tipográfico
TECHNICAL_DETAIL = "Detalle técnico (para el equipo de análisis)"
TEMPLATE_NAME = "plantilla_estudiantes_nuevos.xlsx"
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
CALLED_STYLE = "background-color: rgba(230, 150, 30, 0.22)"  # se lee en tema claro y oscuro

# Claves de st.session_state.
SHOW_REAL = "mostrar_resultado_real"  # casilla del resultado real (solo con la prueba)
SOURCE = "fuente"  # selector de la barra lateral
LOADED = "estudiantes_cargados"  # resultado (o error) del último archivo subido
TEST_SOURCE = "Estudiantes de prueba"
LOADED_SOURCE = "Estudiantes cargados"


@st.cache_data
def test_table() -> pd.DataFrame:
    """Tabla de la demostración de los estudiantes de prueba; los archivos se leen una sola vez."""
    return load_test_demo_table()


def test_threshold() -> float:
    """Umbral de riesgo alto: el riesgo del último llamado en la prueba, calculado de los datos."""
    return float(high_risk_threshold(test_table()))


@st.cache_data
def ranked_students() -> pd.DataFrame:
    """Lista de riesgo de los estudiantes de prueba, marcada con el umbral de riesgo alto."""
    return risk_list(test_table(), threshold=test_threshold())


@st.cache_data
def template_bytes() -> bytes:
    """Plantilla de Excel con las filas de ejemplo, escrita en memoria."""
    buffer = io.BytesIO()
    write_template(buffer)
    return buffer.getvalue()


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
    ranked = risk_list(table, threshold=test_threshold())
    return {"tabla": ranked, "rechazados": rejected, "total": len(raw)}


def using_test() -> bool:
    """Si la fuente elegida en la barra lateral es la de los estudiantes de prueba."""
    return bool(st.session_state.get(SOURCE, TEST_SOURCE) == TEST_SOURCE)


def active_students() -> pd.DataFrame | None:
    """Lista de riesgo de la fuente elegida; ``None`` si no hay estudiantes cargados aceptados."""
    if using_test():
        return ranked_students()
    ranked = (st.session_state.get(LOADED) or {}).get("tabla")
    return ranked if ranked is not None and len(ranked) else None


def data_note() -> str:
    """Nota de los datos de la fuente elegida."""
    return DATA_NOTE if using_test() else LOADED_DATA_NOTE


def yes_no(flag: bool) -> str:
    """Sí o no, en texto."""
    return "sí" if flag else "no"


def signed(value: float) -> str:
    """Puntaje o pieza con signo y 2 decimales, con coma decimal."""
    sign = "+" if value >= 0 else MINUS
    return f"{sign}{format_number(abs(value), 2)}"


def show_real_result() -> bool:
    """Si la casilla del resultado real está marcada (solo existe con la fuente de prueba)."""
    return using_test() and bool(st.session_state.get(SHOW_REAL, False))


def error_box() -> None:
    """Aviso "Posibilidad de error", siempre con los resultados de la prueba."""
    summary = list_summary(ranked_students())  # solo en la prueba se sabe quién desertó
    if summary is None:
        return
    notice = error_notice(summary)
    with st.container(border=True):
        st.markdown("**Posibilidad de error**")
        st.write(ERROR_INTRO)
        detected, hits = st.columns(2)
        detected.metric("Desertores detectados", notice["detectados"], help=RECALL_HELP)
        detected.caption(notice["detectados_conteo"])
        hits.metric("Aciertos entre los de riesgo alto", notice["aciertos"], help=PRECISION_HELP)
        hits.caption(notice["aciertos_conteo"])
        st.write(notice["no_detectados"])
        st.caption(notice["contactados"])


def risk_list_page() -> None:
    """Pantalla 1: estudiantes ordenados por riesgo, con los de riesgo alto resaltados."""
    ranked = active_students()
    st.title("Lista de riesgo")
    st.info(data_note())
    if ranked is None:
        st.warning(NO_LOADED)
        return
    level = (
        f"{HIGH_RISK} (resaltado): riesgo de {format_percent(test_threshold())} o más, el "
        f"{CLASS_SHARE} de mayor riesgo en los datos de prueba."
    )
    if using_test():
        st.write(
            "Estudiantes del conjunto de prueba al cerrar el primer semestre, ordenados de mayor "
            f"a menor riesgo. {level}"
        )
    else:
        st.write(f"Estudiantes cargados, ordenados de mayor a menor riesgo. {level}")
        st.markdown(f"**{high_risk_line(ranked, test_threshold())}**")
    st.write(RISK_NOTE)
    error_box()

    shown = ranked  # los cargados son pocos: se ven todos desde el principio
    if using_test() and not st.toggle("Ver la lista completa", value=False):
        shown = ranked.loc[ranked["llamado"]]
    table = pd.DataFrame(
        {
            "Puesto": shown["puesto"],
            "Estudiante": shown["student_id"],
            "Riesgo": shown["riesgo"].map(format_percent),
            "Prioridad": shown["llamado"].map(lambda flag: HIGH_RISK if flag else ""),
            "Aprobación del primer semestre": shown["valor__tasa_aprobacion_1er_sem"].map(
                lambda rate: format_percent(rate, decimals=0)
            ),
        }
    )
    if show_real_result() and "desercion" in shown.columns:
        table["Desertó"] = (shown["desercion"] == 1).map(yes_no)
    called = shown["llamado"]  # por etiqueta: table y shown comparten el índice de ranked
    styled = table.style.apply(
        lambda row: [CALLED_STYLE if called.at[row.name] else ""] * len(row), axis=1
    )
    st.dataframe(styled, hide_index=True, width="stretch")


def student_page() -> None:
    """Pantalla 2: riesgo de un estudiante y las variables que más lo explican."""
    ranked = active_students()
    st.title("Ficha del estudiante")
    st.info(data_note())
    if ranked is None:
        st.warning(NO_LOADED)
        return

    labels = {
        student: f"Puesto {place} · estudiante {student} · riesgo {format_percent(risk)}"
        for student, place, risk in zip(
            ranked["student_id"], ranked["puesto"], ranked["riesgo"], strict=True
        )
    }
    student = st.selectbox(
        "Estudiante (ordenados de mayor a menor riesgo)",
        options=list(labels),
        format_func=labels.__getitem__,
    )
    row = ranked.loc[ranked["student_id"] == student].iloc[0]
    show_real = show_real_result() and "desercion" in ranked.columns
    columns = st.columns(4 if show_real else 3)
    columns[0].metric("Riesgo", format_percent(row["riesgo"]))
    columns[1].metric("Puesto", f"{row['puesto']} de {len(ranked)}")
    columns[2].metric(HIGH_RISK, yes_no(bool(row["llamado"])))
    if show_real:
        columns[3].metric("Desertó", yes_no(row["desercion"] == 1))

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
                "Efecto": pieces["direccion"],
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
                    "Efecto": pieces["direccion"],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(PIECES_NOTE)


def upload_page() -> None:
    """Pantalla 3: descargar la plantilla, subirla llena y ver aceptados y rechazados."""
    st.title("Cargar estudiantes nuevos")
    st.write(UPLOAD_INTRO)
    st.download_button(
        "Descargar la plantilla de Excel",
        data=template_bytes(),
        file_name=TEMPLATE_NAME,
        mime=XLSX_MIME,
    )
    uploaded = st.file_uploader("Subir la plantilla llena (.xlsx)", type="xlsx")
    previous = st.session_state.get(LOADED) or {}
    if uploaded is not None and uploaded.file_id != previous.get("id"):
        # Se califica una sola vez por archivo, no en cada vuelta de la pantalla.
        st.session_state[LOADED] = {
            "archivo": uploaded.name,
            "id": uploaded.file_id,
            **score_upload(uploaded),
        }
    loaded = st.session_state.get(LOADED)
    if loaded is None:
        return
    if "error" in loaded:
        st.error(loaded["error"])
        return

    ranked, rejected = loaded["tabla"], loaded["rechazados"]
    st.write(
        f"Archivo «{loaded['archivo']}»: {len(ranked)} de {loaded['total']} estudiantes "
        f"aceptados y {len(rejected)} rechazados."
    )
    if len(ranked):
        st.markdown(f"**{high_risk_line(ranked, test_threshold())}**")
        st.success(
            f"Para verlos, elija «{LOADED_SOURCE}» en la barra lateral y abra la Lista de riesgo "
            "o la Ficha del estudiante."
        )
    if len(rejected):
        st.markdown(
            "**Filas rechazadas** (no se calificaron: corríjalas y vuelva a subir el archivo)"
        )
        st.dataframe(
            rejected.rename(columns={"student_id": "Estudiante", "motivo": "Motivo"}),
            hide_index=True,
            width="stretch",
        )


def main() -> None:
    """Configura la página, la barra lateral y la navegación entre las tres pantallas."""
    st.set_page_config(page_title="Demostración del Experimento A", layout="wide")
    with st.sidebar:
        st.radio("Estudiantes", [TEST_SOURCE, LOADED_SOURCE], key=SOURCE)
        if using_test():  # con los cargados no hay resultado real
            st.checkbox("Mostrar el resultado real", value=False, key=SHOW_REAL)
            st.caption(REAL_RESULT_NOTE)
    page = st.navigation(
        [
            st.Page(risk_list_page, title="Lista de riesgo", url_path="lista", default=True),
            st.Page(student_page, title="Ficha del estudiante", url_path="ficha"),
            st.Page(upload_page, title="Cargar estudiantes nuevos", url_path="cargar"),
        ]
    )
    page.run()


if __name__ == "__main__":  # Streamlit ejecuta el archivo con este nombre
    main()

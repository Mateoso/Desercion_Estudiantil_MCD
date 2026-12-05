"""Página «Predecir mis estudiantes» de la aplicación del Experimento C (Issue 105).

Como la del A: paso 1, descargar la plantilla; paso 2, subirla llena (aceptados y rechazados);
paso 3, la lista de riesgo seleccionable, con el cupo de la barra lateral, y el Excel de
resultados; debajo, la ficha del estudiante elegido. Los resultados y el estudiante elegido
quedan en la sesión (``comun_c.LOADED`` y ``comun_c.SELECTED``). Nada se escribe en disco.
"""

import streamlit as st
from comun_c import (
    HIGH_RISK,
    LOADED,
    PREDICT_TITLE,
    RESULTS_NAME,
    RISK_TABLE,
    SELECTED,
    SUMMARY_PAGE,
    TEMPLATE_NAME,
    XLSX_MIME,
    chosen_quota,
    marked_students,
    risk_table,
    score_upload,
    student_card,
    template_bytes,
)

from desercion.experimento_c.aplicacion import high_risk_line, results_excel, unseen_line

st.title(PREDICT_TITLE)

st.header("Paso 1. Descargar la plantilla")
st.write(
    "Escriba un estudiante por fila en la hoja «estudiantes» (las instrucciones están en la "
    "primera hoja), con los datos que hay al cerrar el primer semestre, o use las filas de "
    "ejemplo tal como vienen."
)
st.download_button(
    "Descargar la plantilla de Excel",
    data=template_bytes(),
    file_name=TEMPLATE_NAME,
    mime=XLSX_MIME,
)

st.header("Paso 2. Subir el archivo")
st.write(
    "El archivo se lee en memoria: no se guarda. Si sube otro archivo, sus resultados "
    "reemplazan a los anteriores."
)
uploaded = st.file_uploader("Subir la plantilla llena (.xlsx)", type="xlsx")
previous = st.session_state.get(LOADED) or {}
if uploaded is not None and uploaded.file_id != previous.get("id"):
    # Se califica una sola vez por archivo, no en cada vuelta de la página ni al cambiar el cupo.
    st.session_state[LOADED] = {
        "archivo": uploaded.name,
        "id": uploaded.file_id,
        **score_upload(uploaded),
    }
    st.session_state.pop(SELECTED, None)  # un archivo nuevo empieza sin ficha abierta

loaded = st.session_state.get(LOADED)
if loaded is None:
    st.info("Suba el archivo para ver la lista de riesgo.")
    st.stop()
st.caption(f"Archivo cargado: {loaded['archivo']}")
if "error" in loaded:
    st.error(loaded["error"])
    st.stop()

group, pieces, rejected = loaded["grupo"], loaded["piezas"], loaded["rechazados"]
st.write(f"{len(group)} de {loaded['total']} aceptados y {len(rejected)} rechazados.")
if len(rejected):
    with st.expander(f"Ver los {len(rejected)} rechazados y su motivo"):
        st.caption("No se calcularon: corríjalos y vuelva a subir el archivo.")
        st.dataframe(
            rejected.rename(columns={"student_id": "Estudiante", "motivo": "Motivo"}),
            hide_index=True,
            width="stretch",
        )
if not len(group):
    st.warning("Ninguna fila se aceptó: revise los motivos, corrija el archivo y vuelva a subirlo.")
    st.stop()

st.header("Paso 3. Lista de riesgo")
quota = chosen_quota()
marked = marked_students(group)
st.markdown(f"**{high_risk_line(marked, quota)}**")
st.write(
    f"Ordenados de mayor a menor riesgo. {HIGH_RISK} (resaltado): los que alcanzan el nivel del "
    "último estudiante del cupo entre los estudiantes reservados. El cupo se cambia en la barra "
    "lateral. Es una guía para priorizar el contacto, no un diagnóstico."
)
st.caption(unseen_line(loaded["no_vistos"]))
event = st.dataframe(
    risk_table(group, marked),
    hide_index=True,
    width="stretch",
    on_select="rerun",
    selection_mode="single-row",
    key=RISK_TABLE,
)
if event.selection.rows:  # la selección actualiza la ficha; sin selección, la ficha se mantiene
    st.session_state[SELECTED] = group.index[event.selection.rows[0]]
st.caption("Seleccione una fila (casilla de la izquierda) para ver la ficha del estudiante debajo.")
st.download_button(
    "Descargar los resultados (Excel)",
    data=results_excel(group, marked, quota),
    file_name=RESULTS_NAME,
    mime=XLSX_MIME,
)
st.page_link(SUMMARY_PAGE, label="Ver el resumen del grupo")

selected = st.session_state.get(SELECTED)
if selected is not None and selected in set(group.index):
    st.divider()
    student_card(group, pieces, selected)

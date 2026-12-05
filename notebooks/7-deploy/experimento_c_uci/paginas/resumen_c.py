"""Página «Resumen del grupo» de la aplicación del Experimento C (Issue 105).

Como la del A, sin el histograma del riesgo en porcentajes: los conteos, un gráfico de la variable
que más pesó en los de riesgo alto y las medianas de riesgo alto frente al resto. Usa la carga guardada en la sesión (``comun_c.LOADED``) y el cupo de
la barra lateral. Nunca usa el resultado real.
"""

import pandas as pd
import streamlit as st
from comun_c import (
    COMPARISON_NOTE,
    FACTORS_NOTE,
    HIGH_RISK,
    LOADED,
    MEDIAN_NOTE,
    PREDICT_PAGE,
    PREDICT_TITLE,
    chosen_quota,
    factor_chart,
    marked_students,
)

from desercion.experimento_c.aplicacion import (
    format_integer,
    format_median,
    format_percent,
    group_medians,
    main_factor_counts,
)

st.title("Resumen del grupo cargado")

loaded = st.session_state.get(LOADED)
if loaded is None or "error" in loaded:
    st.info(f"Aún no hay un grupo cargado. Suba la plantilla en «{PREDICT_TITLE}».")
    st.page_link(PREDICT_PAGE, label=f"Ir a «{PREDICT_TITLE}»")
    st.stop()

group = loaded["grupo"]
quota = chosen_quota()
marked = marked_students(group)
accepted, high = len(group), int(marked.sum())
st.caption(
    f"Archivo cargado: {loaded['archivo']} · cupo de atención: {format_percent(quota, decimals=0)}"
)
total_box, accepted_box, rejected_box, high_box = st.columns(4)
total_box.metric("Estudiantes en el archivo", format_integer(int(loaded["total"])))
accepted_box.metric("Aceptados", format_integer(accepted))
rejected_box.metric("Rechazados", format_integer(len(loaded["rechazados"])))
high_box.metric(HIGH_RISK, format_integer(high))
if accepted:
    high_box.caption(f"{format_percent(high / accepted, decimals=0)} de los aceptados")

if not accepted:
    st.warning(
        "Ningún estudiante del archivo se aceptó, así que no hay riesgo que resumir. Revise los "
        f"motivos en «{PREDICT_TITLE}»."
    )
    st.page_link(PREDICT_PAGE, label=f"Ir a «{PREDICT_TITLE}»")
    st.stop()

st.header("¿Qué variable pesó más en cada estudiante de riesgo alto?")
if high:
    st.altair_chart(factor_chart(main_factor_counts(group, marked)), width="stretch")
    st.caption(FACTORS_NOTE)
else:
    st.caption("Ningún estudiante del grupo tiene riesgo alto con este cupo.")

st.header("¿En qué se diferencian los de riesgo alto del resto?")
comparison = group_medians(group, marked)
st.dataframe(
    pd.DataFrame(
        {
            "Variable": comparison["nombre"],
            f"{HIGH_RISK} ({high} estudiantes)": [
                format_median(variable, value)
                for variable, value in zip(
                    comparison["variable"], comparison["riesgo_alto"], strict=True
                )
            ],
            f"Resto ({accepted - high} estudiantes)": [
                format_median(variable, value)
                for variable, value in zip(comparison["variable"], comparison["resto"], strict=True)
            ],
        }
    ),
    hide_index=True,
    width="stretch",
)
st.caption(MEDIAN_NOTE)
st.caption(COMPARISON_NOTE)
if not high:
    st.caption("Ningún estudiante del grupo tiene riesgo alto: esa columna queda vacía.")

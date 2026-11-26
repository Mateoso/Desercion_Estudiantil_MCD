"""Página "Resumen del grupo" de la demostración (Issue 89): describe al grupo cargado.

Usa los resultados de la carga guardados en la sesión (``comun.LOADED``). Solo dibuja: las cifras
salen de las funciones de ``desercion.experimento_a.demostracion``. Nunca usa el resultado real.
"""

import pandas as pd
import streamlit as st
from comun import (
    COMPARISON_NOTE,
    HIGH_RISK,
    HISTOGRAM_NOTE,
    LOADED,
    PREDICT_PAGE,
    PREDICT_TITLE,
    high_risk_threshold,
    risk_chart,
)

from desercion.experimento_a.demostracion import (
    format_integer,
    format_median,
    format_percent,
    group_comparison,
    group_summary,
    risk_histogram,
)

st.title("Resumen del grupo cargado")

loaded = st.session_state.get(LOADED)
if loaded is None or "error" in loaded:
    st.info(f"Aún no hay un grupo cargado. Suba la plantilla en «{PREDICT_TITLE}».")
    st.page_link(PREDICT_PAGE, label=f"Ir a «{PREDICT_TITLE}»")
    st.stop()

ranked = loaded["tabla"]
summary = group_summary(int(loaded["total"]), ranked, len(loaded["rechazados"]))
accepted, high = int(summary["aceptados"] or 0), int(summary["riesgo_alto"] or 0)
st.caption(f"Archivo cargado: {loaded['archivo']}")
total_box, accepted_box, rejected_box, high_box = st.columns(4)
total_box.metric("Estudiantes en el archivo", format_integer(int(summary["estudiantes"] or 0)))
accepted_box.metric("Aceptados", format_integer(accepted))
rejected_box.metric("Rechazados", format_integer(int(summary["rechazados"] or 0)))
high_box.metric(HIGH_RISK, format_integer(high))
share = summary["proporcion_riesgo_alto"]
if share is not None:
    high_box.caption(f"{format_percent(share, decimals=0)} de los aceptados")

if not accepted:
    st.warning(
        "Ningún estudiante del archivo se aceptó, así que no hay riesgo que resumir. Revise los "
        f"motivos en «{PREDICT_TITLE}»."
    )
    st.page_link(PREDICT_PAGE, label=f"Ir a «{PREDICT_TITLE}»")
    st.stop()

st.header("Distribución del riesgo")
st.altair_chart(risk_chart(risk_histogram(ranked), high_risk_threshold()), width="stretch")
st.caption(HISTOGRAM_NOTE)

st.header("Riesgo alto frente al resto del grupo")
comparison = group_comparison(ranked)
st.dataframe(
    pd.DataFrame(
        {
            "Variable": comparison["nombre"],
            f"{HIGH_RISK} ({high})": [
                format_median(variable, value)
                for variable, value in zip(
                    comparison["variable"], comparison["riesgo_alto"], strict=True
                )
            ],
            f"Resto ({accepted - high})": [
                format_median(variable, value)
                for variable, value in zip(comparison["variable"], comparison["resto"], strict=True)
            ],
        }
    ),
    hide_index=True,
    width="stretch",
)
st.caption(COMPARISON_NOTE)
if not high:
    st.caption("Ningún estudiante del grupo tiene riesgo alto: esa columna queda vacía.")

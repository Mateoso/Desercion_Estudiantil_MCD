"""Demostración del Experimento A: lista de riesgo y ficha del estudiante (paso 8 del plan).

Se ejecuta con:

    uv run streamlit run notebooks/7-deploy/experimento_a_uci/app.py

Solo lee archivos ya guardados, con ``desercion.experimento_a.demostracion.load_test_demo_table``:
no carga el modelo, no entrena y no escribe en ``data/``. Las pantallas solo reciben la tabla de
la demostración, cuyo formato está documentado en ese módulo.
"""

import pandas as pd
import streamlit as st

from desercion.experimento_a.demostracion import (
    DISPLACED_NOTE,
    dropout_rate,
    effects_sentence,
    format_number,
    format_percent,
    list_summary,
    load_test_demo_table,
    risk_list,
    score_to_risk,
    student_pieces,
    weight_bars,
)

DATA_NOTE = (
    "Datos públicos de una universidad de Portugal (conjunto de datos de la UCI; Realinho y "
    "colaboradores, 2022), no de la UPB. Deserción: no aprobar ninguna materia en el semestre."
)
RISK_NOTE = (
    "El riesgo es la probabilidad estimada de que el estudiante deserte en el segundo semestre: "
    "de cada 100 estudiantes con riesgo de 20 %, se espera que unos 20 deserten. Es una guía "
    "para priorizar llamadas, no un diagnóstico."
)
REAL_RESULT_NOTE = (
    "Solo es posible porque son datos de prueba: ya se sabe quién desertó. Con estudiantes "
    "nuevos no existe este dato."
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
TECHNICAL_DETAIL = "Detalle técnico (para el equipo de análisis)"
SHOW_REAL = "mostrar_resultado_real"  # clave de la casilla, compartida por las dos pantallas
CALLED_STYLE = "background-color: rgba(230, 150, 30, 0.22)"  # se lee en tema claro y oscuro


@st.cache_data
def ranked_students() -> pd.DataFrame:
    """Lista de riesgo de los estudiantes de prueba; los archivos se leen una sola vez."""
    return risk_list(load_test_demo_table())


def yes_no(flag: bool) -> str:
    """Sí o no, en texto."""
    return "sí" if flag else "no"


def signed(value: float) -> str:
    """Puntaje o pieza con signo y 2 decimales, con coma decimal."""
    sign = "+" if value >= 0 else "-"
    return f"{sign}{format_number(abs(value), 2)}"


def show_real_result() -> bool:
    """Si la casilla del resultado real está marcada."""
    return bool(st.session_state.get(SHOW_REAL, False))


def risk_list_page() -> None:
    """Pantalla 1: estudiantes ordenados por riesgo, con el 10 % de mayor riesgo resaltado."""
    ranked = ranked_students()
    st.title("Lista de riesgo")
    st.info(DATA_NOTE)
    st.write(
        "Estudiantes del conjunto de prueba al cerrar el primer semestre, ordenados de mayor a "
        "menor riesgo. Resaltado: el 10 % de mayor riesgo, las llamadas que haría la oficina de "
        "bienestar."
    )
    st.write(RISK_NOTE)

    summary = list_summary(ranked)
    if summary is not None and summary["desertores_llamados"] > 0:
        one_in = round(summary["llamadas"] / summary["desertores_llamados"])
        with st.container(border=True):
            st.markdown("**Qué esperar de esta lista**")
            st.write(
                f"En los datos de prueba, de las {summary['llamadas']} personas llamadas, "
                f"{summary['desertores_llamados']} desertaron (más o menos 1 de cada {one_in}). "
                f"De los {summary['desertores']} estudiantes que desertaron, "
                f"{summary['desertores_fuera']} no estaban en la lista. Las personas llamadas que "
                "no desertaron también pueden necesitar apoyo."
            )

    table = pd.DataFrame(
        {
            "Puesto": ranked["puesto"],
            "Estudiante": ranked["student_id"],
            "Riesgo": ranked["riesgo"].map(format_percent),
            "Llamado": ranked["llamado"].map(yes_no),
            "Aprobación del primer semestre": ranked["valor__tasa_aprobacion_1er_sem"].map(
                lambda rate: format_percent(rate, decimals=0)
            ),
        }
    )
    if show_real_result() and "desercion" in ranked.columns:
        table["Desertó"] = (ranked["desercion"] == 1).map(yes_no)
    called = ranked["llamado"]  # por etiqueta: table y ranked comparten el índice 0..n-1
    styled = table.style.apply(
        lambda row: [CALLED_STYLE if called.at[row.name] else ""] * len(row), axis=1
    )
    st.dataframe(styled, hide_index=True, width="stretch")


def student_page() -> None:
    """Pantalla 2: riesgo de un estudiante y las variables que más lo explican."""
    ranked = ranked_students()
    st.title("Ficha del estudiante")
    st.info(DATA_NOTE)

    position = st.selectbox(
        "Estudiante (ordenados de mayor a menor riesgo)",
        options=ranked.index.tolist(),
        format_func=lambda i: (
            f"Puesto {ranked.at[i, 'puesto']} · estudiante {ranked.at[i, 'student_id']} · "
            f"riesgo {format_percent(ranked.at[i, 'riesgo'])}"
        ),
    )
    row = ranked.loc[position]
    show_real = show_real_result() and "desercion" in ranked.columns
    columns = st.columns(4 if show_real else 3)
    columns[0].metric("Riesgo", format_percent(row["riesgo"]))
    columns[1].metric("Puesto", f"{row['puesto']} de {len(ranked)}")
    columns[2].metric("Llamado (10 % de mayor riesgo)", yes_no(bool(row["llamado"])))
    if show_real:
        columns[3].metric("Desertó", yes_no(row["desercion"] == 1))

    pieces = student_pieces(row)
    reference = format_percent(score_to_risk(row["puntaje_base"]))
    rate = dropout_rate(ranked)
    near_rate = (
        ""
        if rate is None
        else f" y cercano al {format_percent(rate)} de estudiantes que desertaron en estos datos"
    )
    st.subheader("Qué pesó en el riesgo de este estudiante")
    st.write(
        f"El modelo parte de un riesgo de referencia de {reference}, igual para todos los "
        f"estudiantes{near_rate}. Cada variable lo sube o lo baja según los datos del "
        f"estudiante. En este caso, todo sumado lo lleva a {format_percent(row['riesgo'])}."
    )
    sentence = effects_sentence(pieces)
    if sentence:
        st.write(sentence)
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
            "El modelo calcula un puntaje. Se parte del puntaje base, el mismo para todos "
            f"({signed(row['puntaje_base'])}); se suman las piezas de cada variable "
            f"({signed(pieces['pieza'].sum())} en total) y se llega al puntaje del estudiante "
            f"({signed(row['puntaje'])}), que se convierte en su riesgo de "
            f"{format_percent(row['riesgo'])}."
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
        if rate is not None:
            st.caption(
                f"El riesgo de referencia ({reference}) no es igual a la tasa de deserción "
                f"({format_percent(rate)}) porque el modelo promedia en la escala del puntaje, "
                "no en porcentajes."
            )


def main() -> None:
    """Configura la página, la casilla compartida y la navegación entre las dos pantallas."""
    st.set_page_config(page_title="Demostración del Experimento A", layout="wide")
    with st.sidebar:
        st.checkbox("Mostrar el resultado real", value=False, key=SHOW_REAL)
        st.caption(REAL_RESULT_NOTE)
    page = st.navigation(
        [
            st.Page(risk_list_page, title="Lista de riesgo", url_path="lista", default=True),
            st.Page(student_page, title="Ficha del estudiante", url_path="ficha"),
        ]
    )
    page.run()


if __name__ == "__main__":  # Streamlit ejecuta el archivo con este nombre
    main()

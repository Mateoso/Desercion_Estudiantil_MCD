"""Página "Inicio" de la demostración (Issue 83): qué es, manual de uso, el modelo, la
configuración, la posibilidad de error y cómo leer las explicaciones.

Ninguna cifra se escribe a mano: salen de ``comun.test_figures`` y ``comun.model_description``.
"""

import streamlit as st
from comun import (
    CLASS_SHARE,
    HIGH_RISK,
    PREDICT_PAGE,
    PREDICT_TITLE,
    SUMMARY_PAGE,
    SUMMARY_TITLE,
    TECHNICAL_DETAIL,
    error_box,
    model_description,
    test_figures,
    winner_name,
)

from desercion.experimento_a.demostracion import format_integer, format_number, format_percent
from pipelines.feature_pipeline.plantilla import (
    ERROR_EXAMPLE_ROWS,
    EXAMPLE_PROFILE_ROWS,
    EXAMPLE_ROWS,
)

figures = test_figures()
model = model_description()
n_examples = len(EXAMPLE_ROWS)
n_profiles = len(EXAMPLE_PROFILE_ROWS)  # perfiles reales de prueba (Issue 89)
n_error_rows = len(ERROR_EXAMPLE_ROWS)  # filas inventadas con errores a propósito
n_variables = int(model["variables"])
n_student_variables = int(model["variables_del_estudiante"])
n_moment_variables = n_variables - n_student_variables
moment_text = "una que indica" if n_moment_variables == 1 else f"{n_moment_variables} que indican"
tested = int(figures["estudiantes"])  # prueba, al cerrar el primer semestre
contacted = int(figures["llamadas"])

st.title("Estimación del riesgo de abandono académico temprano")

st.header("1. Qué es")
st.markdown(
    "- Estima, para cada estudiante, el riesgo de abandono académico temprano en el segundo "
    "semestre, con la información disponible al cerrar el primero. Abandono académico temprano: "
    "obtener nota promedio de cero en el semestre (ninguna materia aprobada).\n"
    "- Es una simulación con datos públicos de una universidad de Portugal (conjunto de datos "
    "de la UCI; Realinho y colaboradores, 2022).\n"
    "- No es un sistema en producción: el riesgo es una guía para priorizar el contacto, no un "
    "diagnóstico."
)

st.header("2. Manual de uso")
st.markdown(
    f"1. **Descargue la plantilla.** En «{PREDICT_TITLE}», use el botón «Descargar la "
    "plantilla de Excel». Recibirá un archivo con instrucciones, una hoja para los estudiantes "
    f"y una hoja con el significado de cada código; trae {n_examples} filas de ejemplo: "
    f"{n_profiles} perfiles reales del conjunto público de la UCI (Realinho y colaboradores, "
    f"2022), con identificadores inventados, y {n_error_rows} con errores a propósito.\n"
    "2. **Llénela o use el ejemplo.** Escriba un estudiante por fila en la hoja «estudiantes», "
    "con los datos que hay al cerrar el primer semestre. Para probar la aplicación, puede "
    "subirla tal como viene.\n"
    "3. **Súbala.** En la misma página, use «Subir la plantilla llena». Verá cuántos "
    "estudiantes se aceptaron y, en un desplegable, por qué se rechazó cada fila con problemas. "
    "El archivo se lee en memoria: no se guarda.\n"
    "4. **Revise la lista y las fichas.** Verá a sus estudiantes ordenados de mayor a menor "
    f"riesgo, con la etiqueta «{HIGH_RISK}» en los que conviene contactar primero. Al "
    "seleccionar un estudiante, su ficha aparece debajo, y los resultados se pueden descargar "
    f"en Excel. Para ver el grupo completo, abra «{SUMMARY_TITLE}»."
)
st.page_link(PREDICT_PAGE, label=f"Ir a «{PREDICT_TITLE}»")
st.page_link(SUMMARY_PAGE, label=f"Ir a «{SUMMARY_TITLE}»")

st.header("3. El modelo")
st.markdown(
    f"- **Algoritmo:** {winner_name(model['ganador'])} y sin variables financieras.\n"
    f"- **Variables:** {n_variables} variables: {n_student_variables} del estudiante y "
    f"{moment_text} el momento de la predicción.\n"
    "- **Datos:** aprendió de "
    f"{format_integer(int(figures['estudiantes_entrenamiento']))} estudiantes de entrenamiento "
    f"y se evaluó con {format_integer(int(figures['estudiantes_prueba']))} estudiantes de "
    f"prueba ({format_integer(tested)} al cerrar el primer semestre), que no usó para "
    "aprender.\n"
    f"- **Cómo se eligió:** se compararon {model['candidatos']} candidatos "
    f"({model['algoritmos']} algoritmos, sin y con balanceo) y un stacking, con validación "
    "cruzada. La regla del error estándar eligió el más simple de los "
    f"{model['finalistas']} finalistas, y entre ellos no hubo diferencia significativa "
    "(notebook 5.5)."
)
st.caption(
    f"Configuración del algoritmo: profundidad máxima {model['profundidad']}, velocidad de "
    f"aprendizaje {format_number(float(model['velocidad']), 2)} y {model['iteraciones']} "
    "iteraciones."
)

st.header("4. Configuración")
st.markdown(
    f"- **{HIGH_RISK}:** desde {format_percent(float(figures['umbral_riesgo_alto']))}. "
    f"Equivale a contactar al {CLASS_SHARE} de mayor riesgo en los datos de prueba: "
    f"{format_integer(contacted)} de {format_integer(tested)} estudiantes.\n"
    f"- **Riesgo de partida:** {format_percent(float(figures['riesgo_de_partida']))}. Es el "
    "riesgo con el que parte cada estudiante en su ficha; sus datos lo suben o lo bajan."
)

st.header("5. Posibilidad de error")
error_box()
with st.expander(TECHNICAL_DETAIL, expanded=False):
    st.write(
        f"En los datos de prueba ({format_integer(tested)} estudiantes al cerrar el primer "
        f"semestre y {int(figures['desertores'])} casos): Average Precision de "
        f"{format_number(float(figures['average_precision']), 3)} y ROC AUC de "
        f"{format_number(float(figures['area_roc']), 3)}. Average Precision mide qué tan bien "
        "ordena el modelo toda la lista de riesgo, y premia los aciertos en los primeros "
        "lugares. ROC AUC es la probabilidad de que, al tomar un caso y un estudiante que no lo "
        "es, el caso tenga más riesgo."
    )

st.header("6. Cómo leer las explicaciones")
st.write(
    "La ficha de cada estudiante muestra qué datos subieron o bajaron su riesgo, con valores "
    "SHAP (notebook 6.1). SHAP muestra lo que miró el modelo para calcular el riesgo, no las "
    "causas del abandono académico temprano: que una variable suba el riesgo no significa que "
    "lo provoque."
)

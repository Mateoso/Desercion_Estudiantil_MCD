"""Página «Inicio» de la aplicación del Experimento C (Issue 105): qué es, manual de uso, el
modelo, la configuración, la posibilidad de error y cómo leer las explicaciones.

Las cifras salen del modelo guardado y de los 842 del despliegue (``comun_c.figures`` y
``comun_c.description``); solo las de validación cruzada del notebook c_1 están escritas a mano
(``aplicacion.CROSS_VALIDATION``).
"""

import streamlit as st
from comun_c import (
    DEFINITION,
    HIGH_RISK,
    PREDICT_PAGE,
    PREDICT_TITLE,
    QUOTA_LABEL,
    SUMMARY_PAGE,
    SUMMARY_TITLE,
    chosen_quota,
    description,
    error_box,
    figures,
)

from desercion.experimento_c.aplicacion import (
    CANDIDATES,
    CROSS_VALIDATION,
    TRAIN_STUDENTS,
    format_integer,
    format_number,
    format_percent,
)

numbers = figures()
model = description()
quota = chosen_quota()
share = format_percent(quota, decimals=0)
reserved = int(numbers["estudiantes"])
contacted = int(numbers["cupos"].loc[quota, "contactados"])
cross_validation = ", ".join(
    f"{name} {format_number(value, 3)}" for name, value in CROSS_VALIDATION.items()
)

st.title("Estimación del riesgo de deserción")

st.header("1. Qué es")
st.markdown(
    "- Ordena a los estudiantes de mayor a menor riesgo de deserción, con la información "
    f"disponible al cerrar el primer semestre. {DEFINITION}\n"
    "- Es una simulación con datos públicos de una universidad de Portugal (conjunto de datos "
    "de la UCI; Realinho y colaboradores, 2022).\n"
    "- No es un sistema en producción: la lista es una guía para priorizar el contacto, no un "
    "diagnóstico."
)

st.header("2. Manual de uso")
st.markdown(
    f"1. **Elija el cupo de atención.** En la barra lateral, «{QUOTA_LABEL}»: la proporción de "
    "estudiantes que su equipo puede atender (10 %, 20 % o 30 %).\n"
    f"2. **Descargue la plantilla.** En «{PREDICT_TITLE}», use el botón «Descargar la "
    "plantilla de Excel». Recibirá un archivo con instrucciones, una hoja para los estudiantes "
    "y una hoja con el significado de cada código. Trae como ejemplo a los "
    f"{format_integer(reserved)} estudiantes reservados para evaluar el modelo, que el modelo no "
    "vio al entrenar; su student_id es su número de fila en el archivo de la UCI, contando "
    "desde 0.\n"
    "3. **Llénela o use el ejemplo.** Escriba un estudiante por fila en la hoja «estudiantes», "
    "con los datos que hay al cerrar el primer semestre. Para probar la aplicación, puede "
    "subirla tal como viene; para ver cómo se rechaza una fila, cambie un valor (por ejemplo, "
    "deje una celda vacía).\n"
    "4. **Súbala.** En la misma página, use «Subir la plantilla llena». Verá cuántos "
    "estudiantes se aceptaron y, en un desplegable, por qué se rechazó cada fila con problemas. "
    "El archivo se lee en memoria: no se guarda.\n"
    "5. **Revise la lista y las fichas.** Verá a sus estudiantes ordenados de mayor a menor "
    f"riesgo, con la etiqueta «{HIGH_RISK}» en los que conviene contactar primero. Al "
    "seleccionar un estudiante, su ficha aparece debajo, y los resultados se pueden descargar "
    f"en Excel. Para ver el grupo completo, abra «{SUMMARY_TITLE}»."
)
st.page_link(PREDICT_PAGE, label=f"Ir a «{PREDICT_TITLE}»")
st.page_link(SUMMARY_PAGE, label=f"Ir a «{SUMMARY_TITLE}»")

st.header("3. El modelo")
st.markdown(
    "- **Algoritmo:** XGBoost, que aprendió con datos balanceados con SMOTENC.\n"
    f"- **Variables:** {model['variables']} variables originales de la UCI "
    f"({model['numericas']} numéricas y {model['categoricas']} categóricas).\n"
    f"- **Datos:** aprendió de {format_integer(TRAIN_STUDENTS)} estudiantes (80 %). Otros "
    f"{format_integer(reserved)} (20 %) se reservaron para evaluar el modelo y fijar el nivel "
    "de cada cupo: el modelo no los vio al aprender.\n"
    f"- **Cómo se eligió:** se compararon {CANDIDATES} candidatos (6 algoritmos, sin y con "
    "SMOTENC) con validación cruzada de 10 pliegues. La regla eligió por F1, luego por Recall y "
    "luego por el menor tiempo de entrenamiento, con pruebas de Friedman y Nemenyi (notebook "
    "c_1).\n"
    f"- **Validación cruzada (notebook c_1):** {cross_validation}."
)
st.caption(
    f"Configuración del algoritmo: {model['arboles']} árboles, profundidad máxima "
    f"{model['profundidad']}, velocidad de aprendizaje "
    f"{format_number(float(model['velocidad']), 2)} y peso mínimo por hoja "
    f"{model['peso_minimo']}."
)

st.header("4. Configuración")
st.markdown(
    f"- **Cupo de atención elegido:** {share}. Se cambia en la barra lateral.\n"
    f"- **{HIGH_RISK}:** los estudiantes que alcanzan el nivel del último estudiante del cupo "
    f"entre los {format_integer(reserved)} reservados ({contacted} de "
    f"{format_integer(reserved)} con el cupo de {share}). Cada grupo que suba se compara con ese "
    "nivel, así que el número de estudiantes con riesgo alto cambia de un grupo a otro."
)

st.header("5. Posibilidad de error")
error_box()

st.header("6. Cómo leer las explicaciones")
st.write(
    "La ficha de cada estudiante muestra las variables que más elevan su riesgo y qué datos lo "
    "subieron o bajaron, con valores SHAP (notebook c_2). SHAP muestra lo que miró el modelo "
    "para ordenar, no las causas de la deserción: que una variable suba el riesgo no significa "
    "que lo provoque."
)

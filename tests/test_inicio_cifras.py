"""Cifras de la página Inicio de la demostración (Issue 83), frente a los notebooks.

Control de regresión: cada cifra esperada se copió de la salida del notebook que se indica. Solo
lee archivos guardados; se salta si faltan (la integración continua no tiene ``data/``).
"""

import pytest

from desercion.experimento_a.demostracion import FEATURES_FILE, PREDICTIONS_FILE, SHAP_FILE
from desercion.experimento_a.demostracion import test_figures as inicio_figures  # no es prueba
from pipelines.inference_pipeline.inferencia import FINALISTS_FILE, MODEL_FILE, describe_model_a

missing_files = [
    str(path)
    for path in (PREDICTIONS_FILE, SHAP_FILE, FEATURES_FILE, MODEL_FILE, FINALISTS_FILE)
    if not path.is_file()
]
if missing_files:
    pytest.skip(
        f"No están los archivos de la página Inicio: {', '.join(missing_files)}",
        allow_module_level=True,
    )

# Aviso de error, en la prueba al llamar al 10 % (notebook 5.2, secciones 5.1 y 5.4; notebook 5.4,
# sección 18: 25 de los 39 casos con 73 llamadas, 14 no detectados)
EXPECTED_ERROR_COUNTS = {
    "estudiantes": 734,
    "llamadas": 73,
    "desertores_llamados": 25,
    "desertores": 39,
    "desertores_fuera": 14,
}
EXPECTED_THRESHOLD = 0.110  # umbral de riesgo alto: 11,0 % (plan de acción, sección 5.10)
EXPECTED_BASE_RISK = 0.049  # riesgo de partida: 4,9 % (notebook 5.2, sección 5.3; SHAP del 6.1)
EXPECTED_AVERAGE_PRECISION = 0.484  # notebook 5.2, sección 5.1, y notebook 5.4, sección 18
EXPECTED_AREA_ROC = 0.908  # notebook 5.2, sección 5.1
EXPECTED_STUDENTS = (3367, 842)  # entrenamiento y prueba (notebook 4.1, partición)
EXPECTED_MODEL = {
    "algoritmo": "HistGradientBoostingClassifier",  # Gradient Boosting (notebook 5.2)
    "profundidad": 2,  # notebook 5.2, sección 1: escenario A
    "velocidad": 0.05,  # notebook 5.2, sección 1: escenario A
    "iteraciones": 200,  # perilla fija de build_classifier (modelos.py)
    "variables": 25,  # notebook 4.2: 25 predictoras
    "variables_del_estudiante": 24,  # las 25 sin es_periodo_2
    "columnas_codificadas": 67,  # notebook 4.2: 67 columnas tras la codificación
    "candidatos": 12,  # notebook 5.3: 12 candidatos, más el stacking
    "algoritmos": 6,  # notebook 5.3: seis algoritmos, sin y con balanceo
    "finalistas": 5,  # notebook 5.3, sección 19: cinco finalistas
    "ganador": "sin_balanceo__aumento_gradiente",  # notebooks 5.3 y 5.4
}


def test_las_cifras_de_la_prueba_son_las_de_los_notebooks_5_2_y_5_4() -> None:
    figures = inicio_figures()
    assert {key: figures[key] for key in EXPECTED_ERROR_COUNTS} == EXPECTED_ERROR_COUNTS
    assert round(figures["umbral_riesgo_alto"], 3) == EXPECTED_THRESHOLD
    assert round(figures["riesgo_de_partida"], 3) == EXPECTED_BASE_RISK
    assert round(figures["average_precision"], 3) == EXPECTED_AVERAGE_PRECISION
    assert round(figures["area_roc"], 3) == EXPECTED_AREA_ROC
    students = (figures["estudiantes_entrenamiento"], figures["estudiantes_prueba"])
    assert students == EXPECTED_STUDENTS


def test_el_modelo_guardado_es_el_de_los_notebooks_4_2_a_5_4() -> None:
    assert describe_model_a() == EXPECTED_MODEL

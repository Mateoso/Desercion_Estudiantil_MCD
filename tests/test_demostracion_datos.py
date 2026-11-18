"""Comprueba la tabla de la demostración (paso 8) con los archivos guardados del conjunto de prueba.

Solo lee archivos que ya existen: no entrena modelos ni ejecuta notebooks. La integración
continua no tiene ``data/``, así que la prueba se salta si falta alguno de los archivos que usa
la aplicación.
"""

import pytest

from desercion.experimento_a.datos import load_features
from desercion.experimento_a.demostracion import (
    CATEGORY_LABELS,
    COURSE_LABELS,
    FEATURES_FILE,
    PREDICTIONS_FILE,
    SHAP_FILE,
    VARIABLE_LABELS,
    demo_variables,
    high_risk_threshold,
    list_summary,
    load_test_demo_table,
    risk_list,
)

PERIOD_2_TEST_STUDENTS = 734  # estudiantes de prueba en el segundo semestre (notebook 5.2)
CALLED_TEST_STUDENTS = 73  # llamados al 10 % en la prueba (notebook 5.2)

missing_files = [
    str(path) for path in (PREDICTIONS_FILE, SHAP_FILE, FEATURES_FILE) if not path.is_file()
]
if missing_files:
    pytest.skip(
        f"No están los archivos de la demostración: {', '.join(missing_files)}",
        allow_module_level=True,
    )


def test_la_demostracion_reproduce_las_llamadas_del_notebook_5_2() -> None:
    """734 estudiantes del segundo semestre; al llamar a 73, 25 de los 39 desertores (5.2)."""
    table = load_test_demo_table()
    assert len(table) == PERIOD_2_TEST_STUDENTS
    assert set(demo_variables(table.columns)) == set(VARIABLE_LABELS)  # las 24 variables

    summary = list_summary(risk_list(table))
    assert summary == {
        "estudiantes": PERIOD_2_TEST_STUDENTS,
        "llamadas": 73,
        "desertores_llamados": 25,
        "desertores": 39,
        "desertores_fuera": 14,
    }


def test_el_umbral_de_riesgo_alto_marca_a_los_73_llamados() -> None:
    """Con el umbral (riesgo del llamado 73), se marca exactamente a los 73 llamados del 5.2."""
    table = load_test_demo_table()
    by_threshold = risk_list(table, threshold=high_risk_threshold(table))
    by_fraction = risk_list(table)
    assert by_threshold["llamado"].sum() == CALLED_TEST_STUDENTS
    assert by_threshold["llamado"].tolist() == by_fraction["llamado"].tolist()


def test_los_textos_cubren_los_programas_y_categorias_de_la_prueba() -> None:
    """Cada programa y cada categoría agrupada de la prueba (ambos periodos) tiene su texto."""
    test = load_features("test")
    assert set(test["Course"].astype(str)) <= set(COURSE_LABELS)
    for variable, labels in CATEGORY_LABELS.items():
        assert set(test[variable].dropna().astype(str)) <= set(labels), variable

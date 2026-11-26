"""Equivalencia del flujo de estudiantes nuevos con los resultados guardados (Issue 64, fase 2).

Los 842 estudiantes de prueba, tomados del CSV original sin el segundo semestre ni ``Target``,
pasan por la plantilla del flujo (validar, preparar, predecir y explicar) y deben reproducir
exactamente las variables del notebook 4.2, el riesgo del 5.2 y las piezas SHAP del 6.1. Solo
lee archivos: la integración continua no tiene ``data/``, así que la prueba se salta si falta
alguno.
"""

import io

import numpy as np
import pandas as pd
import pytest

from desercion.experimento_a.constantes import PERIOD_2
from desercion.experimento_a.datos import DATA_DIR
from desercion.experimento_a.demostracion import (
    FEATURES_FILE,
    MODEL_SCORE,
    PIECE_PREFIX,
    PREDICTIONS_FILE,
    SHAP_FILE,
    VALUE_PREFIX,
    load_test_demo_table,
)
from pipelines.feature_pipeline.perfiles_ejemplo import (
    EXAMPLE_PROFILES_FILE,
    build_example_profiles,
)
from pipelines.feature_pipeline.plantilla import EXAMPLE_ROWS, read_template, write_template
from pipelines.feature_pipeline.preparacion import ID, ZERO_GRADE_REASON, prepare_period_2, validate
from pipelines.inference_pipeline.inferencia import (
    MODEL_FILE,
    empty_demo_table,
    score_new_students,
)

RAW_FILE = DATA_DIR / "01_raw/uci_dropout_academic_success.csv"
missing_files = [
    str(path)
    for path in (RAW_FILE, FEATURES_FILE, PREDICTIONS_FILE, SHAP_FILE, MODEL_FILE)
    if not path.is_file()
]
if missing_files:
    pytest.skip(
        f"No están los archivos de la prueba: {', '.join(missing_files)}", allow_module_level=True
    )

TEST_STUDENTS = 842  # estudiantes de prueba (notebook 4.1)
ACCEPTED = 734  # con registro del periodo 2
REJECTED = 108  # nota 0 en el primer semestre: desertaron en el periodo 1
EXAMPLE_REJECTED = 6  # filas de ejemplo inválidas de la plantilla


@pytest.fixture(scope="module")
def raw_test_students() -> pd.DataFrame:
    """Los estudiantes de prueba desde el CSV original, sin segundo semestre ni ``Target``.

    ``student_id`` es la posición de la fila en el CSV, como en el notebook 4.1 (celda 8): allí
    se asigna después de quitar el programa 171, pero con el índice original del archivo.
    """
    raw = pd.read_csv(RAW_FILE, sep=";", encoding="utf-8-sig")
    raw.columns = [column.strip() for column in raw.columns]
    raw.insert(0, ID, raw.index)
    test_ids = pd.read_parquet(FEATURES_FILE)[ID].unique()
    second_semester = [column for column in raw.columns if "2nd sem" in column]
    students = raw.loc[raw[ID].isin(test_ids)].drop(columns=[*second_semester, "Target"])
    return students.reset_index(drop=True)


@pytest.fixture(scope="module")
def scored(raw_test_students: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tabla de la demostración y rechazados del flujo, calculados una sola vez."""
    result: tuple[pd.DataFrame, pd.DataFrame] = score_new_students(raw_test_students)
    return result


def saved_period_2(path: object) -> pd.DataFrame:
    """Registros del periodo 2 de un archivo guardado, ordenados por estudiante."""
    frame = pd.read_parquet(path)
    period_2 = frame.loc[frame["periodo"] == PERIOD_2]
    return period_2.sort_values(ID).reset_index(drop=True)


def course_as_text(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """El programa como texto: en los archivos guardados es categórico."""
    return frame.assign(**{column: frame[column].astype(str)})


def test_842_estudiantes_734_aceptados_y_108_rechazados_por_nota_0(
    raw_test_students: pd.DataFrame, scored: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    table, rejected = scored
    assert len(raw_test_students) == TEST_STUDENTS
    assert len(table) == ACCEPTED
    assert len(rejected) == REJECTED
    assert (rejected["motivo"] == ZERO_GRADE_REASON).all()


def test_las_variables_son_las_del_notebook_4_2(raw_test_students: pd.DataFrame) -> None:
    features = prepare_period_2(validate(raw_test_students)[0])
    saved = saved_period_2(FEATURES_FILE)[features.columns]
    pd.testing.assert_frame_equal(
        course_as_text(features, "Course"),
        course_as_text(saved, "Course"),
        check_dtype=False,
        check_exact=True,
    )


def test_el_riesgo_es_el_de_modelo_A(scored: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    table = scored[0].sort_values(ID).reset_index(drop=True)
    saved = saved_period_2(PREDICTIONS_FILE)
    np.testing.assert_array_equal(table[ID], saved[ID])
    np.testing.assert_array_equal(table["riesgo"], saved[MODEL_SCORE])


def test_las_piezas_shap_son_las_del_notebook_6_1(
    scored: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    table = scored[0].sort_values(ID).reset_index(drop=True)
    saved = saved_period_2(SHAP_FILE)
    np.testing.assert_array_equal(table[ID], saved[ID])
    pieces = [column for column in table.columns if column.startswith(PIECE_PREFIX)]
    for column in ["puntaje_base", "puntaje", *pieces]:
        np.testing.assert_array_equal(
            table[column], saved[column.removeprefix(PIECE_PREFIX)], err_msg=column
        )


def test_la_tabla_es_la_de_la_demostracion_sin_desercion(
    scored: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    table = scored[0].sort_values(ID).reset_index(drop=True)
    saved = load_test_demo_table().drop(columns="desercion").sort_values(ID).reset_index(drop=True)
    course = VALUE_PREFIX + "Course"
    pd.testing.assert_frame_equal(
        course_as_text(table, course),
        course_as_text(saved, course),
        check_dtype=False,
        check_exact=True,
    )


def test_los_perfiles_de_ejemplo_se_reproducen_desde_data() -> None:
    """Issue 89: build_example_profiles, con data/, da exactamente el archivo versionado."""
    pd.testing.assert_frame_equal(
        build_example_profiles(),
        pd.read_csv(EXAMPLE_PROFILES_FILE),
        check_dtype=False,
        check_exact=True,
    )


def test_la_plantilla_de_ejemplo_pasa_por_el_flujo_completo() -> None:
    buffer = io.BytesIO()
    write_template(buffer)
    buffer.seek(0)
    table, rejected = score_new_students(read_template(buffer))
    assert len(table) + len(rejected) == len(EXAMPLE_ROWS)
    assert len(rejected) == EXAMPLE_REJECTED
    assert "desercion" not in table.columns
    assert table["riesgo"].between(0, 1).all()
    assert list(empty_demo_table().columns) == list(table.columns)  # archivo sin filas válidas

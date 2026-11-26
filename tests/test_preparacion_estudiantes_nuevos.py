"""Pruebas de la preparación de estudiantes nuevos y de su plantilla de Excel (Issue 64).

Usan las filas de ejemplo inventadas de la plantilla y las listas oficiales de códigos: corren
en la integración continua. Solo la prueba contra el CSV original se salta si falta ``data/``.
"""

import io

import pandas as pd
import pytest

from desercion.experimento_a.datos import DATA_DIR, read_features_config
from desercion.experimento_a.demostracion import COURSE_LABELS, VARIABLE_LABELS, demo_variables
from pipelines.feature_pipeline.perfiles_ejemplo import EXAMPLE_PROFILES_FILE
from pipelines.feature_pipeline.plantilla import EXAMPLE_ROWS, read_template, write_template
from pipelines.feature_pipeline.preparacion import (
    ID,
    NO_ENROLLMENT_REASON,
    REQUIRED_COLUMNS,
    UNKNOWN_QUALIFICATION_CODE,
    ZERO_GRADE_REASON,
    add_grouped_features,
    code_lists,
    prepare_period_2,
    read_official_codes,
    validate,
)
from pipelines.inference_pipeline.inferencia import score_new_students

RAW_FILE = DATA_DIR / "01_raw/uci_dropout_academic_success.csv"
EXCLUDED_COURSE = "171"  # excluido del experimento en el notebook 4.1 (decisión 3)
N_CODED_COLUMNS = 10  # 8 columnas con códigos más Gender y Displaced

N_MODEL_FEATURES = 25  # variables del modelo A, con es_periodo_2
EXPECTED_REJECTIONS = {
    900009: "celda vacía en Admission grade",
    900010: "valor no numérico en Age at enrollment",
    900011: "código fuera de la lista en Course",
    900012: "Curricular units 1st sem (approved) mayor que Curricular units 1st sem (enrolled)",
    900013: ZERO_GRADE_REASON,
    900014: NO_ENROLLMENT_REASON,
}


@pytest.fixture
def examples() -> pd.DataFrame:
    """Filas de ejemplo de la plantilla como tabla."""
    return pd.DataFrame(EXAMPLE_ROWS)


def test_cada_fila_invalida_se_rechaza_con_su_motivo(examples: pd.DataFrame) -> None:
    accepted, rejected = validate(examples)
    assert dict(zip(rejected[ID], rejected["motivo"], strict=True)) == EXPECTED_REJECTIONS
    assert set(accepted[ID]) == set(examples[ID]) - set(EXPECTED_REJECTIONS)


def test_un_student_id_repetido_detiene_la_validacion(examples: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match=str(examples[ID].iloc[0])):
        validate(pd.concat([examples, examples.head(1)]))


def test_las_filas_validas_salen_con_las_25_variables_sin_vacios(examples: pd.DataFrame) -> None:
    features = prepare_period_2(validate(examples)[0])
    assert list(features.columns[:2]) == [ID, "periodo"]
    assert features.shape[1] - 2 == N_MODEL_FEATURES
    assert not features.isna().any().any()


def test_preparar_cada_estudiante_solo_da_lo_mismo_que_en_el_lote(examples: pd.DataFrame) -> None:
    accepted = validate(examples)[0]
    one_by_one = pd.concat(
        [prepare_period_2(accepted.iloc[[i]]) for i in range(len(accepted))], ignore_index=True
    )
    pd.testing.assert_frame_equal(one_by_one, prepare_period_2(accepted), check_exact=True)


def test_escribir_y_leer_el_excel_devuelve_las_mismas_filas(examples: pd.DataFrame) -> None:
    buffer = io.BytesIO()
    write_template(buffer)
    buffer.seek(0)
    pd.testing.assert_frame_equal(read_template(buffer), examples, check_dtype=False)


def test_un_archivo_sin_filas_validas_da_la_tabla_vacia_sin_usar_el_modelo(
    examples: pd.DataFrame,
) -> None:
    invalid = examples.loc[examples[ID].isin(EXPECTED_REJECTIONS)]
    table, rejected = score_new_students(invalid)  # sin data/: no debe cargar el modelo
    assert table.empty
    assert len(rejected) == len(EXPECTED_REJECTIONS)
    assert set(demo_variables(table.columns)) == set(VARIABLE_LABELS)


def test_la_plantilla_no_se_escribe_dentro_de_data() -> None:
    with pytest.raises(ValueError, match="data/"):
        write_template(DATA_DIR / "plantilla.xlsx")


def test_cada_codigo_de_las_listas_tiene_significado() -> None:
    official = read_official_codes()
    assert len(code_lists()) == N_CODED_COLUMNS  # code_lists también revisa los grupos
    for column, entries in official.items():
        for entry in entries:
            assert entry["significado"].strip(), f"{column} {entry['codigo']}: sin significado"
            assert entry["original"].strip(), f"{column} {entry['codigo']}: sin texto original"
    courses = {entry["codigo"]: entry["significado"] for entry in official["Course"]}
    assert courses == COURSE_LABELS  # mismos 16 programas y nombres que la demostración


N_PROFILES, FIRST_PROFILE_ID = 100, 100001  # Issue 89: perfiles de ejemplo 100001 a 100100


def test_los_perfiles_de_ejemplo_son_100_con_sus_ids_y_validate_los_acepta() -> None:
    """Issue 89: el archivo versionado de perfiles se lee sin data/ y validate acepta los 100."""
    profiles = pd.read_csv(EXAMPLE_PROFILES_FILE)
    assert list(profiles.columns) == REQUIRED_COLUMNS
    assert profiles[ID].tolist() == list(range(FIRST_PROFILE_ID, FIRST_PROFILE_ID + N_PROFILES))
    accepted, rejected = validate(profiles)
    assert len(accepted) == N_PROFILES
    assert rejected.empty


def test_el_codigo_34_solo_llena_vacios_donde_es_un_codigo_oficial() -> None:
    """Issue 84: un vacío pasa al grupo del código 34 solo si ese código está en la lista oficial
    de la columna; en cualquier otra categórica agrupada, la preparación se detiene."""
    config = read_features_config()
    official = read_official_codes()
    grouped = [v for v in config["categoricas"] if "agrupacion" in v]
    valid_row = {  # un código válido por columna: el primero de su primer grupo
        v["fuente"][0]: next(iter(config["agrupaciones"][v["agrupacion"]]["grupos"].values()))[0]
        for v in grouped
    }
    admits_empty = {
        v["nombre"]
        for v in grouped
        if UNKNOWN_QUALIFICATION_CODE in {entry["codigo"] for entry in official[v["fuente"][0]]}
    }
    assert admits_empty and len(admits_empty) < len(grouped)
    for variable in grouped:
        row = pd.DataFrame([{**valid_row, variable["fuente"][0]: None}]).astype("string")
        if variable["nombre"] in admits_empty:
            groups = config["agrupaciones"][variable["agrupacion"]]["grupos"]
            unknown_group = next(
                group for group, codes in groups.items() if UNKNOWN_QUALIFICATION_CODE in codes
            )
            assert add_grouped_features(row, config).loc[0, variable["nombre"]] == unknown_group
        else:
            with pytest.raises(ValueError, match=variable["nombre"]):
                add_grouped_features(row, config)


@pytest.mark.skipif(not RAW_FILE.is_file(), reason="No está el CSV original de la UCI")
def test_cada_codigo_del_csv_original_esta_en_su_lista_oficial() -> None:
    raw = pd.read_csv(RAW_FILE, sep=";", encoding="utf-8-sig")
    raw.columns = [column.strip() for column in raw.columns]
    raw = raw.loc[raw["Course"].astype(str) != EXCLUDED_COURSE]
    for column, codes in code_lists().items():
        outside = set(raw[column].astype(str)) - set(codes)
        assert not outside, f"{column}: códigos del CSV fuera de la lista oficial {outside}"

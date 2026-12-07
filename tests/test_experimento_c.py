"""Pruebas del Experimento C (Issue 105).

Equivalencia con el notebook c_2 (secciones 2 a 5 y 7): con los 842 estudiantes del despliegue,
``pipelines.inference_pipeline.despliegue`` debe dar los mismos valores no vistos, el mismo orden,
los mismos resaltados, los mismos factores, en el mismo orden, y las mismas cifras con el resultado
real. Esas pruebas solo leen archivos y se saltan si falta alguno (la integración continua no
tiene ``data/``). Las de ``rank``, ``quota_thresholds`` y ``top_factors`` con tablas pequeñas
corren siempre. Las de la validación y las etiquetas (parada B2) corren sin ``data/``, salvo las
que usan el CSV original de la UCI o los 842. Las de la plantilla (parada B3) corren sin
``data/``, salvo las de punta a punta y la que reproduce los perfiles. Las de ``aplicacion``
(parada B4) corren sin ``data/``, salvo las que usan el modelo.
"""

import io
from typing import Any

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from desercion.experimento_c.aplicacion import (
    approved_text,
    deployment_figures,
    factor_text,
    format_median,
    group_medians,
    high_risk_line,
    main_factor_counts,
    model_description,
    results_excel,
    results_table,
    student_pieces,
    unseen_line,
)
from desercion.experimento_c.perfiles_ejemplo import build_example_profiles
from pipelines.feature_pipeline.plantilla import (
    APPLICATION_ORDER,
    APPROVED_1ST,
    BASE_EXAMPLE,
    CODED_COLUMNS,
    CODES_SHEET,
    COLUMNS,
    DATA_SHEET,
    ENROLLED_1ST,
    ERROR_EXAMPLE_ROWS,
    EVALUATIONS_1ST,
    EVENING_REASON,
    EXAMPLE_PROFILES_FILE,
    GRADE_1ST,
    GRADE_RANGES,
    ID,
    INSTRUCTIONS_SHEET,
    NO_ENROLLMENT_REASON,
    NUMERIC_COLUMNS,
    REQUIRED_COLUMNS,
    VARIABLE_LABELS,
    WHOLE_NUMBER_COLUMNS,
    ZERO_APPROVED_REASON,
    ZERO_GRADE_REASON,
    example_rows,
    format_value,
    model_input,
    read_codes,
    read_template,
    validate,
    write_template,
)
from pipelines.inference_pipeline.despliegue import (
    DATA_DIR,
    INPUTS_FILE,
    LABELS_FILE,
    MODEL_FILE,
    QUOTAS,
    deployment_ranking,
    high_risk,
    load_deployment_labels,
    load_deployment_students,
    load_model,
    model_categories,
    model_decision_metrics,
    quota_results,
    quota_thresholds,
    rank,
    restore_types,
    scores,
    shap_pieces,
    top_factors,
    unseen_values,
)

C2_RESULTS_FILE = DATA_DIR / "07_model_output/experimento_c/resultados_despliegue.xlsx"
missing_files = [
    str(path)
    for path in (MODEL_FILE, INPUTS_FILE, LABELS_FILE, C2_RESULTS_FILE)
    if not path.is_file()
]
needs_data = pytest.mark.skipif(
    bool(missing_files), reason=f"No están los archivos del despliegue: {missing_files}"
)
# Aviso esperado (c_2, celda 1): los valores que el modelo no vio van a «poco frecuentes».
pytestmark = pytest.mark.filterwarnings("ignore:Found unknown categories:UserWarning")

# Cifras del notebook c_2, secciones 2 y 7
STUDENTS = 842
DROPOUTS = 268  # desertores en el 20 % reservado (notebook c_1)
CATEGORICAL_COLUMNS = 18  # categóricas del modelo (notebook c_1)
UNSEEN_TOTAL = 11  # valores que el modelo no vio, en total (notebook c_2, sección 2)
EXPECTED_UNSEEN = {  # valores que el modelo no vio; 0 en las demás columnas
    "Application mode": 1,
    "Nacionality": 2,
    "Mother's occupation": 3,
    "Father's occupation": 5,
}
EXPECTED_THRESHOLDS = {0.10: 0.958482, 0.20: 0.778407, 0.30: 0.497575}  # 6 decimales
EXPECTED_METRICS = {"precision": 0.794, "recall": 0.746, "f1": 0.769, "area_roc": 0.904}
EXPECTED_CONFUSION = [[522, 52], [68, 200]]  # filas: real no deserta, real deserta
# cupo: (contactados, desertaron, % de los desertores alcanzados, % máximo posible)
EXPECTED_QUOTAS = {
    0.10: (84, 83, 31.0, 31.3),
    0.20: (168, 148, 55.2, 62.7),
    0.30: (253, 200, 74.6, 94.4),
}


def test_el_desempate_es_por_identificador_de_menor_a_mayor() -> None:
    """c_2, sección 3: a igual puntaje, va primero el identificador menor."""
    score = pd.Series([0.5, 0.9, 0.5, 0.1], index=pd.Index([30, 40, 20, 10], name="student_id"))
    ranked = rank(score)
    assert ranked.index.tolist() == [40, 20, 30, 10]
    assert ranked["puesto"].tolist() == [1, 2, 3, 4]
    assert ranked.index.name == "student_id"


def test_un_empate_en_el_limite_del_cupo_detiene_el_calculo() -> None:
    """Con 10 estudiantes, el cupo del 20 % son 2; si el 2.º y el 3.º empatan, no hay umbral."""
    score = pd.Series([0.9, 0.8, 0.8, *[0.1] * 7], index=range(10))
    with pytest.raises(AssertionError, match="Empate"):
        quota_thresholds(rank(score), quotas=(0.20,))


def test_los_factores_van_en_orden_y_solo_con_piezas_positivas() -> None:
    """La pieza positiva más grande primero; sin tres positivas, quedan casillas vacías."""
    pieces = pd.DataFrame(
        {"a": [0.1, -0.2], "b": [0.3, 0.4], "c": [0.2, -0.1], "d": [-0.5, -0.3]}, index=[1, 2]
    )
    factors = top_factors(pieces)
    assert factors.loc[1].tolist() == ["b", "c", "a"]
    assert factors.loc[2].tolist() == ["b", "", ""]


@pytest.fixture(scope="module")
def model() -> Any:
    return load_model()


@pytest.fixture(scope="module")
def ranked(model: Any) -> pd.DataFrame:
    return deployment_ranking(model)


@needs_data
def test_los_valores_no_vistos_son_los_de_la_seccion_2(model: Any) -> None:
    """c_2, sección 2: 11 valores que el modelo no vio al entrenar, en 4 columnas."""
    unseen = unseen_values(model, restore_types(model, load_deployment_students()))
    assert len(unseen) == CATEGORICAL_COLUMNS
    assert unseen[unseen > 0].to_dict() == EXPECTED_UNSEEN
    assert int(unseen.sum()) == UNSEEN_TOTAL


@needs_data
def test_el_orden_los_resaltados_y_los_factores_son_los_del_excel_del_c_2(
    model: Any, ranked: pd.DataFrame
) -> None:
    """c_2, secciones 3 a 5: mismo puesto, los mismos 84 y los mismos 3 factores, en orden.

    El Excel del c_2 guarda cada factor como "variable = valor"; se compara la variable. Se
    compara el contenido, no los bytes (openpyxl guarda la fecha de creación).
    """
    saved = pd.read_excel(C2_RESULTS_FILE, index_col="fila_original")
    students = restore_types(model, load_deployment_students())
    factors = top_factors(shap_pieces(model, students))
    threshold = quota_thresholds(ranked)[0.10]

    assert len(saved) == STUDENTS
    assert ranked.index.tolist() == saved.index.tolist()
    assert ranked["puesto"].tolist() == saved["puesto"].tolist()
    marked = high_risk(ranked, threshold).map({True: "Sí", False: "No"})
    assert marked.tolist() == saved["riesgo_alto"].tolist()
    for column in factors.columns:
        saved_variable = saved[column].fillna("").str.split(" = ").str[0]
        assert factors.loc[saved.index, column].tolist() == saved_variable.tolist(), column


@needs_data
def test_los_umbrales_de_los_cupos_son_los_de_la_seccion_7(ranked: pd.DataFrame) -> None:
    """c_2, sección 7: 84, 168 y 253 estudiantes, con sus umbrales; cada uno marca a su cupo."""
    thresholds = quota_thresholds(ranked)
    assert {q: round(t, 6) for q, t in thresholds.items()} == EXPECTED_THRESHOLDS
    for quota in QUOTAS:
        assert int(high_risk(ranked, thresholds[quota]).sum()) == EXPECTED_QUOTAS[quota][0]


@needs_data
def test_la_decision_del_modelo_en_el_20_es_la_de_la_seccion_7(model: Any) -> None:
    """c_2, sección 7: Precision, Recall, F1, área ROC y matriz de confusión."""
    students = restore_types(model, load_deployment_students())
    metrics = model_decision_metrics(model, students, load_deployment_labels())
    assert {key: round(metrics[key], 3) for key in EXPECTED_METRICS} == EXPECTED_METRICS
    assert metrics["matriz_confusion"] == EXPECTED_CONFUSION


@needs_data
def test_los_cupos_en_el_20_son_los_de_la_seccion_7(ranked: pd.DataFrame) -> None:
    """c_2, sección 7: contactados, desertaron, desertores alcanzados y máximo posible."""
    results = quota_results(ranked, load_deployment_labels())
    assert (results["desertores"] == DROPOUTS).all()
    observed = {
        quota: (
            int(row["contactados"]),
            int(row["desertaron"]),
            round(row["alcanzados"] * 100, 1),
            round(row["maximo_posible"] * 100, 1),
        )
        for quota, row in results.iterrows()
    }
    assert observed == EXPECTED_QUOTAS


# --- Parada B2: códigos, etiquetas y validación ---------------------------------------------

RAW_FILE = DATA_DIR / "01_raw/uci_dropout_academic_success.csv"  # CSV original de la UCI
EXCLUDED_COURSE = 171  # notebook c_1: excluido por error de registro
UCI_STUDENTS = 4209  # sin el programa 171 (notebook c_1)
needs_raw = pytest.mark.skipif(not RAW_FILE.is_file(), reason="No está el CSV original de la UCI")

EXPECTED_REJECTIONS = {
    900001: "celda vacía en Admission grade",
    900002: "valor no numérico en Age at enrollment",
    900003: "código fuera de la lista en Course",
    900004: f"{APPROVED_1ST} mayor que {ENROLLED_1ST}",
    900005: NO_ENROLLMENT_REASON,
    900006: EVENING_REASON,
    900007: ZERO_GRADE_REASON,
    900008: ZERO_APPROVED_REASON,
}
ORDER_REASON = f"{APPLICATION_ORDER} debe ser un número entero de 0 a 9"


def one_student(changes: dict[str, Any]) -> pd.DataFrame:
    """El estudiante de base, con ``student_id`` 1 y los cambios indicados."""
    return pd.DataFrame([{ID: 1, **BASE_EXAMPLE, **changes}])


def test_cada_fila_con_errores_se_rechaza_con_su_motivo() -> None:
    accepted, rejected = validate(pd.DataFrame([{ID: 1, **BASE_EXAMPLE}, *ERROR_EXAMPLE_ROWS]))
    assert dict(zip(rejected[ID], rejected["motivo"], strict=True)) == EXPECTED_REJECTIONS
    assert accepted[ID].tolist() == [1]


def test_la_nota_0_con_0_aprobadas_se_acepta() -> None:
    """En el C, la nota 0 en el primer semestre es parte de la población."""
    accepted, rejected = validate(one_student({APPROVED_1ST: 0, GRADE_1ST: 0.0}))
    assert len(accepted) == 1
    assert rejected.empty


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({APPLICATION_ORDER: 10}, ORDER_REASON),
        ({APPLICATION_ORDER: 1.5}, ORDER_REASON),
        ({"Age at enrollment": -1}, "Age at enrollment debe ser un número entero de 0 o más"),
        ({ENROLLED_1ST: 6.5}, f"{ENROLLED_1ST} debe ser un número entero de 0 o más"),
        ({APPROVED_1ST: 6, EVALUATIONS_1ST: 5}, f"{APPROVED_1ST} mayor que {EVALUATIONS_1ST}"),
        ({GRADE_1ST: 21}, f"{GRADE_1ST} fuera del rango de 0 a 20"),
        ({"Nacionality": 999}, "código fuera de la lista en Nacionality"),
        ({GRADE_1ST: 0.0, APPROVED_1ST: 1}, ZERO_GRADE_REASON),
        ({APPROVED_1ST: 0, GRADE_1ST: 10.0}, ZERO_APPROVED_REASON),
    ],
)
def test_cada_regla_rechaza_con_su_motivo(changes: dict[str, Any], reason: str) -> None:
    assert validate(one_student(changes))[1]["motivo"].tolist() == [reason]


@pytest.mark.parametrize("course", [8014, 9991])
def test_la_jornada_nocturna_se_acepta_en_los_programas_nocturnos(course: int) -> None:
    accepted = validate(one_student({"Daytime/evening attendance": 0, "Course": course}))[0]
    assert len(accepted) == 1


@pytest.mark.parametrize("bad_id", [None, "abc", 1.5])
def test_un_student_id_vacio_o_no_entero_detiene_la_validacion(bad_id: Any) -> None:
    with pytest.raises(ValueError, match="student_id vacío o que no es un número entero"):
        validate(pd.DataFrame([{ID: bad_id, **BASE_EXAMPLE}]))


def test_un_student_id_repetido_detiene_la_validacion() -> None:
    with pytest.raises(ValueError, match=r"student_id repetidos: \[7\]"):
        validate(pd.DataFrame([{ID: 7, **BASE_EXAMPLE}, {ID: 7, **BASE_EXAMPLE}]))


def test_los_codigos_pasan_a_enteros_aunque_excel_los_lea_como_decimales() -> None:
    """Una celda vacía en otra fila hace decimal toda la columna; el código sigue siendo 9500."""
    data = pd.DataFrame([{ID: 1, **BASE_EXAMPLE}, {ID: 2, **BASE_EXAMPLE, "Course": None}])
    assert data["Course"].dtype == "float64"
    table = model_input(validate(data)[0])
    assert table.index.tolist() == [1]
    assert list(table.columns) == COLUMNS
    assert table["Course"].dtype == "int64"
    assert table.loc[1, "Course"] == BASE_EXAMPLE["Course"]


def test_las_17_columnas_codificadas_tienen_codigos_con_significado() -> None:
    codes = read_codes()
    assert set(codes) == set(CODED_COLUMNS)
    for column, meanings in codes.items():
        assert meanings, column
        for code, meaning in meanings.items():
            assert meaning.strip(), f"{column} {code}: sin significado"
            assert format_value(column, code).strip(), f"{column} {code}: sin texto"


def test_el_programa_171_no_es_un_codigo_valido() -> None:
    """El 171 está excluido del C (notebook c_1); codigos_uci.json no lo incluye."""
    assert str(EXCLUDED_COURSE) not in read_codes()["Course"]


def test_las_30_variables_tienen_nombre_en_espanol() -> None:
    assert list(VARIABLE_LABELS) == COLUMNS
    assert all(label.strip() for label in VARIABLE_LABELS.values())


def test_los_valores_se_muestran_en_espanol() -> None:
    assert format_value("Course", "9500") == "Enfermería (9500)"
    assert format_value("Debtor", 1.0) == "Sí"
    assert format_value("Displaced", 0.0) == "No"
    assert format_value("Daytime/evening attendance", 0.0) == "Nocturna"
    assert format_value("Gender", "1") == "Hombre"
    assert format_value(GRADE_1ST, 0.0) == "sin nota (no aprobó ninguna materia)"
    assert format_value(GRADE_1ST, 12.34) == "12,3"
    assert format_value("Age at enrollment", 19) == "19"
    assert format_value(APPLICATION_ORDER, np.int8(3)) == "3"
    assert format_value("GDP", -1.7) == "-1,70"


@needs_raw
def test_los_4209_estudiantes_de_la_uci_pasan_la_validacion() -> None:
    """Todos los códigos y reglas del C se cumplen en el CSV original, sin el programa 171.

    Incluye a los 538 estudiantes con nota 0 (y 0 aprobadas), que se aceptan.
    """
    raw = pd.read_csv(RAW_FILE, sep=";", encoding="utf-8-sig")
    raw.columns = [column.strip() for column in raw.columns]
    raw = raw.loc[raw["Course"] != EXCLUDED_COURSE]
    raw.insert(0, ID, raw.index)  # posición de la fila, como fila_original
    accepted, rejected = validate(raw)
    assert len(accepted) == UCI_STUDENTS
    assert rejected.empty, rejected.head().to_dict()


@needs_data
def test_las_columnas_son_las_del_modelo(model: Any) -> None:
    normalization = model.named_steps["normalizacion"]
    assert list(normalization.feature_names_in_) == COLUMNS
    assert list(normalization.named_transformers_["numericas"].feature_names_in_) == NUMERIC_COLUMNS
    assert list(model_categories(model)) == [c for c in COLUMNS if c not in NUMERIC_COLUMNS]


@needs_data
def test_los_842_pasan_la_validacion_y_dan_los_mismos_puntajes(model: Any) -> None:
    """Con 0 y 1 en lugar de True y False, como en la plantilla, la validación acepta a los 842
    y ``model_input`` da al modelo exactamente lo mismo que el CSV del despliegue."""
    students = load_deployment_students()
    booleans = students.select_dtypes(bool).columns
    table = students.astype(dict.fromkeys(booleans, int)).rename_axis(ID).reset_index()
    accepted, rejected = validate(table)
    assert rejected.empty
    prepared = restore_types(model, model_input(accepted))
    expected = restore_types(model, students)
    assert prepared.index.tolist() == students.index.tolist()
    np.testing.assert_array_equal(scores(model, prepared), scores(model, expected))


# --- Parada B3: plantilla de Excel y perfiles de ejemplo -------------------------------------

N_PROFILES = 100
PROFILES_ZERO_GRADE = 15  # perfiles con nota 0 en el primer semestre (se aceptan)
# Perfiles de la plantilla en cada cupo: su puesto entre los 842 del c_2 (sección 7)
EXPECTED_PROFILE_HIGH_RISK = {0.10: 10, 0.20: 26, 0.30: 38}
# Los 842 de la plantilla de ejemplo en cada cupo: round(cupo · 842) (notebook c_2, sección 7)
EXPECTED_DEPLOYMENT_HIGH_RISK = {0.10: 84, 0.20: 168, 0.30: 253}
# Reglas de Excel: un menú por columna codificada, los conteos y la edad, Application order y
# las notas
EXCEL_RULES = len(CODED_COLUMNS) + len(WHOLE_NUMBER_COLUMNS) + 1 + len(GRADE_RANGES)


def template_bytes(rows: list[dict[str, Any]] | None = None) -> io.BytesIO:
    """Plantilla escrita en memoria, lista para leer (sin ``rows``, los 842: necesita data/)."""
    buffer = io.BytesIO()
    write_template(buffer, rows)
    buffer.seek(0)
    return buffer


def profile_rows() -> list[dict[str, Any]]:
    """Los 100 perfiles de la parada B3, leídos del CSV versionado (sin data/)."""
    profiles = pd.read_csv(EXAMPLE_PROFILES_FILE)
    return [
        {str(column): value for column, value in row.items()} for row in profiles.to_dict("records")
    ]


CHECK_ROWS = [*profile_rows(), *ERROR_EXAMPLE_ROWS]  # 100 perfiles y 8 filas con errores


def c2_results() -> pd.DataFrame:
    """Excel del c_2 con cada factor reducido a su variable (guarda "variable = valor")."""
    saved = pd.read_excel(C2_RESULTS_FILE, index_col="fila_original")
    for column in ("factor_1", "factor_2", "factor_3"):
        saved[column] = saved[column].fillna("").str.split(" = ").str[0]
    return saved


def test_la_plantilla_tiene_sus_hojas_encabezados_codigos_y_reglas() -> None:
    book = load_workbook(template_bytes(ERROR_EXAMPLE_ROWS))
    assert book.sheetnames == [INSTRUCTIONS_SHEET, DATA_SHEET, CODES_SHEET]
    sheet = book[DATA_SHEET]
    assert [cell.value for cell in sheet[1]] == REQUIRED_COLUMNS
    assert len(sheet.data_validations.dataValidation) == EXCEL_RULES
    n_codes = sum(len(meanings) for meanings in read_codes().values())
    assert book[CODES_SHEET].max_row == 1 + n_codes


def test_escribir_y_leer_la_plantilla_devuelve_las_mismas_filas() -> None:
    pd.testing.assert_frame_equal(
        read_template(template_bytes(CHECK_ROWS)), pd.DataFrame(CHECK_ROWS), check_dtype=False
    )


def test_la_plantilla_no_se_escribe_dentro_de_data() -> None:
    with pytest.raises(ValueError, match="data/"):
        write_template(DATA_DIR / "plantilla.xlsx")


def test_los_perfiles_de_ejemplo_son_100_y_la_validacion_los_acepta() -> None:
    """El archivo versionado se lee sin data/; incluye 15 perfiles con nota 0."""
    profiles = pd.read_csv(EXAMPLE_PROFILES_FILE)
    assert list(profiles.columns) == REQUIRED_COLUMNS
    assert len(profiles) == N_PROFILES
    assert profiles[ID].is_unique
    assert profiles[ID].is_monotonic_increasing
    accepted, rejected = validate(profiles)
    assert len(accepted) == N_PROFILES
    assert rejected.empty
    assert int((accepted[GRADE_1ST] == 0).sum()) == PROFILES_ZERO_GRADE


def test_los_perfiles_y_las_filas_con_errores_dan_100_aceptados_y_8_rechazados() -> None:
    accepted, rejected = validate(read_template(template_bytes(CHECK_ROWS)))
    assert len(accepted) == N_PROFILES
    assert dict(zip(rejected[ID], rejected["motivo"], strict=True)) == EXPECTED_REJECTIONS


@needs_data
def test_los_perfiles_se_reproducen_desde_data() -> None:
    """``build_example_profiles``, con data/, da exactamente el archivo versionado."""
    pd.testing.assert_frame_equal(
        build_example_profiles(),
        pd.read_csv(EXAMPLE_PROFILES_FILE),
        check_dtype=False,
        check_exact=True,
    )


@needs_data
def test_las_filas_de_ejemplo_son_los_842_reservados() -> None:
    """Los 842 de test_entradas.csv, en su orden, con 0 y 1 en lugar de True y False, y ninguna
    de las filas con errores."""
    rows = pd.DataFrame(example_rows())
    students = load_deployment_students()
    assert list(rows.columns) == REQUIRED_COLUMNS
    assert rows[ID].tolist() == students.index.tolist()
    assert not set(rows[ID]) & {row[ID] for row in ERROR_EXAMPLE_ROWS}
    assert not any(rows[column].dtype == bool for column in COLUMNS)
    expected = students.astype(dict.fromkeys(students.select_dtypes(bool).columns, int))
    np.testing.assert_array_equal(rows[COLUMNS].to_numpy(), expected[COLUMNS].to_numpy())


@needs_data
def test_de_punta_a_punta_la_plantilla_de_ejemplo_da_el_resultado_del_c_2(
    model: Any, ranked: pd.DataFrame
) -> None:
    """La plantilla de ejemplo (los 842), leída, validada y calificada: mismo orden, mismos
    resaltados al 10 % y mismos factores, en orden, que el Excel del c_2; y 84, 168 y 253
    resaltados con los cupos de 10, 20 y 30 %."""
    accepted, rejected = validate(read_template(template_bytes()))
    assert rejected.empty
    prepared = restore_types(model, model_input(accepted))
    group = rank(scores(model, prepared))
    factors = top_factors(shap_pieces(model, prepared))
    saved = c2_results()
    thresholds = quota_thresholds(ranked)

    assert group.index.tolist() == saved.index.tolist()
    assert group["puesto"].tolist() == saved["puesto"].tolist()
    marked = high_risk(group, thresholds[0.10]).map({True: "Sí", False: "No"})
    assert marked.tolist() == saved["riesgo_alto"].tolist()
    for quota, expected in EXPECTED_DEPLOYMENT_HIGH_RISK.items():
        assert int(high_risk(group, thresholds[quota]).sum()) == expected, quota
    for column in factors.columns:
        assert factors.loc[saved.index, column].tolist() == saved[column].tolist(), column


@needs_data
def test_los_100_perfiles_por_la_plantilla_resaltan_a_los_de_cada_cupo(
    model: Any, ranked: pd.DataFrame
) -> None:
    """Con los umbrales de los 842, los 100 perfiles resaltan a 10, 26 y 38: los que en el Excel
    del c_2 tienen puesto de round(cupo · 842) o menos. Al 10 %, son los 10 sorteados entre los
    84 resaltados del c_2. Los factores son los del c_2."""
    accepted = validate(read_template(template_bytes(profile_rows())))[0]
    prepared = restore_types(model, model_input(accepted))
    group = rank(scores(model, prepared))
    thresholds = quota_thresholds(ranked)
    saved = c2_results().loc[group.index]

    for quota, expected in EXPECTED_PROFILE_HIGH_RISK.items():
        marked = high_risk(group, thresholds[quota])
        in_quota = saved["puesto"] <= round(quota * STUDENTS)
        assert int(marked.sum()) == expected, quota
        assert sorted(group.index[marked]) == sorted(saved.index[in_quota]), quota
    marked = high_risk(group, thresholds[0.10])
    assert sorted(group.index[marked]) == sorted(saved.index[saved["riesgo_alto"] == "Sí"])
    factors = top_factors(shap_pieces(model, prepared))
    for column in factors.columns:
        assert factors.loc[group.index, column].tolist() == saved[column].tolist(), column


# --- Parada B4: lógica de la aplicación -------------------------------------------------------

EXPECTED_MODEL = {  # notebook c_1, sección 7: el modelo elegido
    "algoritmo": "XGBClassifier",
    "balanceo": "SMOTENC",
    "arboles": 800,
    "profundidad": 2,
    "velocidad": 0.05,
    "peso_minimo": 1,
    "variables": 30,
    "numericas": 12,
    "categoricas": 18,
    "columnas_codificadas": 111,  # notebook c_1, sección 3: 111 columnas con balanceo
}
EXPECTED_CONTACTED = [84, 168, 253]  # round(cupo · 842) con los cupos de 10, 20 y 30 %
FATHER = "Father's occupation"


def small_group() -> tuple[pd.DataFrame, pd.Series]:
    """Tres estudiantes inventados con sus factores y un riesgo alto (el primero)."""
    first = {
        **BASE_EXAMPLE,
        "puesto": 1,
        "factor_1": "Debtor",
        "factor_2": "Course",
        "factor_3": "",
        "Debtor": 1.0,
        "Course": "9500",
        APPROVED_1ST: 0,
        GRADE_1ST: 0.0,
    }
    second = {**BASE_EXAMPLE, "puesto": 2, "factor_1": "Debtor", "factor_2": "", "factor_3": ""}
    third = {**BASE_EXAMPLE, "puesto": 3, "factor_1": "", "factor_2": "", "factor_3": ""}
    group = pd.DataFrame([first, second, third], index=pd.Index([30, 10, 20], name=ID))
    return group, pd.Series([True, False, False], index=group.index)


def test_la_ficha_lleva_las_5_piezas_mas_grandes_y_el_resto() -> None:
    row = pd.Series({**BASE_EXAMPLE, "Course": "9500", "Debtor": 1.0})
    pieces = pd.Series(0.0, index=COLUMNS)
    pieces[["Debtor", "Course", GRADE_1ST, "GDP", "Gender", "Age at enrollment"]] = [
        0.9,
        -0.8,
        0.5,
        0.1,
        -0.05,
        0.02,
    ]
    table = student_pieces(row, pieces)
    assert table["variable"].tolist() == ["Debtor", "Course", GRADE_1ST, "GDP", "Gender", "resto"]
    assert table["nombre"].iloc[-1] == "suma de las otras 25 variables"
    assert table.loc[0, "valor_mostrado"] == "Sí"
    assert table.loc[1, "valor_mostrado"] == "Enfermería (9500)"
    assert table.loc[1, "direccion"] == "baja el riesgo"
    assert table["pieza"].sum() == pytest.approx(pieces.sum())


def test_los_textos_de_la_lista_y_los_factores() -> None:
    assert approved_text(pd.Series({APPROVED_1ST: 5, ENROLLED_1ST: 6})) == "5 de 6 inscritas"
    row = pd.Series({"Debtor": 1.0})
    assert factor_text(row, "Debtor") == "Deudor: Sí"
    assert factor_text(row, "") == ""
    marked = pd.Series([True, False, False])
    assert high_risk_line(marked, 0.10) == "1 de 3 estudiantes con riesgo alto (cupo de 10 %)."
    nobody = pd.Series([False, False, False])
    assert (
        high_risk_line(nobody, 0.20)
        == "Ninguno de los 3 estudiantes tiene riesgo alto (cupo de 20 %)."
    )


def test_la_linea_de_valores_no_vistos_nombra_las_variables() -> None:
    assert unseen_line({}) == "El modelo vio al entrenar todos los valores de este archivo."
    assert unseen_line({FATHER: 1}) == (
        "1 valor válido de este archivo no apareció al entrenar el modelo (en: Ocupación del "
        "padre): lo trata como «poco frecuente». No es un error del archivo."
    )
    assert unseen_line({FATHER: 2, "Course": 1}) == (
        "3 valores válidos de este archivo no aparecieron al entrenar el modelo (en: Ocupación "
        "del padre, Programa académico): los trata como «poco frecuentes». No es un error del "
        "archivo."
    )


def test_el_excel_de_resultados_no_lleva_puntajes() -> None:
    group, marked = small_group()
    table = results_table(group, marked, 0.20)
    assert list(table.columns) == [
        ID,
        "Puesto",
        "Riesgo alto (cupo de 20 %)",
        "Factor 1",
        "Factor 2",
        "Factor 3",
    ]
    assert table["Riesgo alto (cupo de 20 %)"].tolist() == ["Sí", "No", "No"]
    assert table.loc[0, "Factor 1"] == "Deudor: Sí"
    assert table.loc[0, "Factor 2"] == "Programa académico: Enfermería (9500)"
    saved = pd.read_excel(io.BytesIO(results_excel(group, marked, 0.20)))
    assert list(saved.columns) == list(table.columns)
    assert not any("puntaje" in str(column).lower() for column in saved.columns)


def test_el_resumen_cuenta_el_primer_factor_y_calcula_medianas() -> None:
    group, marked = small_group()
    counts = main_factor_counts(group, marked)
    assert list(counts.columns) == ["Variable que más elevó su riesgo", "Número de estudiantes"]
    assert counts.to_numpy().tolist() == [["Deudor", 1]]
    medians = group_medians(group, marked)
    assert medians["nombre"].tolist() == [
        "Materias aprobadas en el primer semestre",
        "Nota promedio del primer semestre (escala de 0 a 20)",
        "Edad al ingresar",
    ]
    assert medians["riesgo_alto"].tolist()[:2] == [0.0, 0.0]
    nobody = group_medians(group, pd.Series([False, False, False], index=group.index))
    assert nobody["riesgo_alto"].isna().all()
    assert format_median(GRADE_1ST, 12.475) == "12,5"
    assert format_median("Age at enrollment", 20.5) == "20,5"
    assert format_median(APPROVED_1ST, 5.0) == "5"
    assert format_median(APPROVED_1ST, float("nan")) == "—"


@needs_data
def test_la_descripcion_del_modelo_es_la_del_c_1(model: Any) -> None:
    assert model_description(model) == EXPECTED_MODEL


@needs_data
def test_las_cifras_del_despliegue_son_las_de_la_seccion_7(model: Any) -> None:
    figures = deployment_figures(model)
    assert set(figures) == {"estudiantes", "umbrales", "cupos"}
    assert figures["estudiantes"] == STUDENTS
    assert {q: round(t, 6) for q, t in figures["umbrales"].items()} == EXPECTED_THRESHOLDS
    assert figures["cupos"]["contactados"].tolist() == EXPECTED_CONTACTED

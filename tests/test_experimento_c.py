"""Pruebas del Experimento C (Issue 105).

Equivalencia con el notebook c_2 (secciones 2 a 5 y 7): con los 842 estudiantes del despliegue,
``desercion.experimento_c.despliegue`` debe dar los mismos valores no vistos, el mismo orden, los
mismos resaltados, los mismos factores, en el mismo orden, y las mismas cifras con el resultado
real. Esas pruebas solo leen archivos y se saltan si falta alguno (la integración continua no
tiene ``data/``). Las de ``rank``, ``quota_thresholds`` y ``top_factors`` con tablas pequeñas
corren siempre.
"""

from typing import Any

import pandas as pd
import pytest

from desercion.experimento_c.despliegue import (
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
    model_decision_metrics,
    quota_results,
    quota_thresholds,
    rank,
    restore_types,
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

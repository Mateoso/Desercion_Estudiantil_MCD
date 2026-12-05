"""Prueba de humo de la aplicación del Experimento C con ``streamlit.testing`` (Issue 105).

Como la del A (``test_app_demostracion.py``): la app abre en Inicio; en «Predecir mis
estudiantes» se sube la plantilla de ejemplo y se ven aceptados, rechazados y la lista; la ficha
se abre desde la clave de sesión (AppTest no puede simular la selección de la tabla); el cupo se
cambia en la barra lateral. Todo pasa en memoria: no escribe en disco ni en ``data/``. Se salta
si faltan los archivos de ``data/`` (la integración continua no los tiene).
"""

import importlib.util
import io
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from desercion.experimento_c.aplicacion import main_factor_counts
from desercion.experimento_c.despliegue import INPUTS_FILE, LABELS_FILE, MODEL_FILE
from desercion.experimento_c.plantilla import BASE_EXAMPLE, ID, write_template

APP_DIR = Path(__file__).parents[1] / "notebooks/7-deploy/experimento_c_uci"
APP_FILE = APP_DIR / "app_c.py"
TIMEOUT = 120  # segundos: calificar carga el modelo y calcula SHAP

missing_files = [str(path) for path in (MODEL_FILE, INPUTS_FILE, LABELS_FILE) if not path.is_file()]
if missing_files:
    pytest.skip(
        f"No están los archivos del despliegue: {', '.join(missing_files)}",
        allow_module_level=True,
    )

# 11 valores no vistos entre los 842 de la plantilla de ejemplo: es lo esperado (parada B1)
pytestmark = pytest.mark.filterwarnings("ignore:Found unknown categories:UserWarning")

# Archivo de cada página y su dirección (Inicio, la página por defecto, va en la raíz)
PAGE_URLS = {"inicio_c.py": "", "predecir_c.py": "predecir", "resumen_c.py": "resumen"}
HOME_HEADERS = [
    "1. Qué es",
    "2. Manual de uso",
    "3. El modelo",
    "4. Configuración",
    "5. Posibilidad de error",
    "6. Cómo leer las explicaciones",
]
EXAMPLE_ROWS, EXAMPLE_ACCEPTED, EXAMPLE_REJECTED = 842, 842, 0  # los 842 reservados
EXPECTED_HIGH_RISK = {0.10: 84, 0.20: 168, 0.30: 253}  # round(cupo · 842) (notebook c_2)
# Recuadro «Posibilidad de error» (notebook c_2, sección 7): desertores entre los contactados y
# desertores alcanzados
EXPECTED_ERROR_BOX = {
    0.10: ("98,8 %", "31,0 %"),
    0.20: ("88,1 %", "55,2 %"),
    0.30: ("79,1 %", "74,6 %"),
}
LIST_COLUMNS = ["Puesto", "Estudiante", "Prioridad", "Materias aprobadas en el primer semestre"]
CARD_COLUMNS = ["Variable", "Valor del estudiante", "Sentido", "Peso"]
CARD_ROWS = 6  # las 5 variables más grandes y la suma de las otras
DOWNLOADS = ["Descargar la plantilla de Excel", "Descargar los resultados (Excel)"]
# Resumen con la plantilla de ejemplo y el cupo de 10 % (medido para los ajustes de la B4)
SUMMARY_HEADERS = [
    "¿Qué variable pesó más en cada estudiante de riesgo alto?",
    "¿En qué se diferencian los de riesgo alto del resto?",
]
FACTOR_COLUMNS = ["Variable que más elevó su riesgo", "Número de estudiantes"]
EXPECTED_FACTORS = [
    ["Materias aprobadas en el primer semestre", 38],
    ["Pago de la matrícula al día", 26],
    ["Evaluaciones presentadas en el primer semestre", 20],
]
EXPECTED_MEDIANS = [
    ["Materias aprobadas en el primer semestre", "0", "6"],
    ["Nota promedio del primer semestre (escala de 0 a 20)", "0,0", "12,6"],
    ["Edad al ingresar", "28", "20"],
]
FIRST_STUDENT = 2299  # primer puesto de los 842 (Excel del c_2)
UNSEEN_EXAMPLE = (
    "11 valores válidos de este archivo no aparecieron al entrenar el modelo (en: Vía de "
    "ingreso, Nacionalidad, Ocupación de la madre, Ocupación del padre): los trata como «poco "
    "frecuentes». No es un error del archivo."
)
FORBIDDEN = (
    "abandono académico temprano",
    "76 de cada 100",
    "Sin porcentajes de riesgo",
    "La decisión del modelo",
    "La lista no muestra porcentajes",
)
NO_GROUP = "Aún no hay un grupo cargado. Suba la plantilla en «Predecir mis estudiantes»."
DEFAULT_QUOTA = 0.10
ERROR_BOX_METRICS = 2  # Inicio solo tiene las dos cifras del recuadro «Posibilidad de error»
# Tablas de la página Predecir, en orden: lista de riesgo y, con la ficha abierta, la tabla SHAP
# (la de rechazados no aparece: los 842 se aceptan)
LIST_TABLE, CARD_TABLE = 0, 1


def load_module(path: Path, name: str) -> ModuleType:
    """Importa un archivo de la app por su ruta (la carpeta de la app no es un paquete)."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


comun = load_module(APP_DIR / "comun_c.py", "comun_experimento_c")  # claves y textos de la app


def open_app() -> AppTest:
    """La app completa, abierta en su página por defecto."""
    return AppTest.from_file(str(APP_FILE), default_timeout=TIMEOUT).run()


def choose_quota(test: AppTest, quota: float) -> AppTest:
    """Elige el cupo en la barra lateral."""
    test.sidebar.radio[0].set_value(quota).run()
    return test


def upload(content: bytes) -> AppTest:
    """Sube un archivo en la página Predecir."""
    test = open_app()
    test.switch_page(comun.PREDICT_PAGE).run()
    test.file_uploader[0].set_value(("plantilla.xlsx", content, comun.XLSX_MIME)).run()
    return test


def template(rows: list[dict[str, Any]] | None = None) -> bytes:
    """Plantilla de Excel escrita en memoria (sin ``rows``, la de ejemplo)."""
    buffer = io.BytesIO()
    write_template(buffer, rows)
    return buffer.getvalue()


def texts(test: AppTest, *kinds: str) -> list[str]:
    """Textos de los elementos de unos tipos (markdown, caption, header...)."""
    return [str(element.value) for kind in kinds for element in getattr(test, kind)]


def page_texts(test: AppTest) -> str:
    """Todo el texto de la página, para buscar frases prohibidas."""
    return " ".join(texts(test, "title", "header", "subheader", "markdown", "caption", "info"))


def error_box(test: AppTest) -> tuple[str, str]:
    """Las dos cifras del recuadro «Posibilidad de error»."""
    metrics = {metric.label: metric.value for metric in test.metric}
    return metrics["Desertores entre los contactados"], metrics["Desertores alcanzados"]


def test_la_app_abre_en_inicio_con_el_cupo_de_10() -> None:
    test = open_app()
    assert not test.exception
    assert not test.error
    assert texts(test, "header") == HOME_HEADERS
    assert test.sidebar.radio[0].options == ["10 %", "20 %", "30 %"]
    assert test.sidebar.radio[0].value == DEFAULT_QUOTA
    assert error_box(test) == EXPECTED_ERROR_BOX[DEFAULT_QUOTA]
    assert len(test.metric) == ERROR_BOX_METRICS
    assert not test.subheader  # sin el cuadro de la decisión del modelo
    assert not any(phrase in page_texts(test) for phrase in FORBIDDEN)


def test_las_direcciones_de_las_paginas_no_llevan_el_sufijo_c() -> None:
    # Los archivos llevan _c por mypy; las direcciones no. AppTest no tiene una forma pública de
    # leer las páginas: ``_registered_pages`` es interna (Streamlit 1.67).
    pages = open_app()._registered_pages.values()
    assert {Path(page["script_path"]).name: page["url_pathname"] for page in pages} == PAGE_URLS


@pytest.mark.parametrize("quota", [0.20, 0.30])
def test_el_recuadro_de_error_sigue_al_cupo(quota: float) -> None:
    test = choose_quota(open_app(), quota)
    assert not test.exception
    assert error_box(test) == EXPECTED_ERROR_BOX[quota]


def test_la_plantilla_de_ejemplo_se_ve_en_la_pagina_de_prediccion() -> None:
    test = upload(template())
    assert not test.exception
    assert not test.error
    loaded = test.session_state[comun.LOADED]
    assert len(loaded["grupo"]) == EXAMPLE_ACCEPTED
    assert len(loaded["rechazados"]) == EXAMPLE_REJECTED
    assert loaded["no_vistos"] == {
        "Application mode": 1,
        "Nacionality": 2,
        "Mother's occupation": 3,
        "Father's occupation": 5,
    }
    summary = f"{EXAMPLE_ACCEPTED} de {EXAMPLE_ROWS} aceptados y {EXAMPLE_REJECTED} rechazados."
    assert summary in texts(test, "markdown")
    assert "**84 de 842 estudiantes con riesgo alto (cupo de 10 %).**" in texts(test, "markdown")
    assert UNSEEN_EXAMPLE in texts(test, "caption")
    assert not test.expander  # sin rechazados, no hay desplegable de rechazados
    table = test.dataframe[LIST_TABLE].value
    assert list(table.columns) == LIST_COLUMNS
    assert not table.astype(str).apply(lambda column: column.str.contains("%")).any().any()
    assert [button.label for button in test.download_button] == DOWNLOADS


@pytest.mark.parametrize("quota", [0.10, 0.20, 0.30])
def test_el_cupo_cambia_los_resaltados_sin_volver_a_calificar(quota: float) -> None:
    test = upload(template())
    loaded = test.session_state[comun.LOADED]
    choose_quota(test, quota)
    assert not test.exception
    assert test.session_state[comun.LOADED] is loaded
    expected = EXPECTED_HIGH_RISK[quota]
    line = f"**{expected} de 842 estudiantes con riesgo alto (cupo de {round(quota * 100)} %).**"
    assert line in texts(test, "markdown")
    priority = test.dataframe[LIST_TABLE].value["Prioridad"]
    assert int((priority == comun.HIGH_RISK).sum()) == expected


def test_los_errores_del_archivo_se_muestran_como_mensajes() -> None:
    unreadable = upload(b"esto no es un archivo de Excel")
    assert not unreadable.exception
    assert unreadable.error[0].value == comun.READ_ERROR

    repeated = upload(template([{ID: 7, **BASE_EXAMPLE}, {ID: 7, **BASE_EXAMPLE}]))
    assert not repeated.exception
    assert "student_id repetidos" in repeated.error[0].value

    not_whole = upload(template([{ID: "abc", **BASE_EXAMPLE}]))
    assert not not_whole.exception
    assert "student_id vacío o que no es un número entero" in not_whole.error[0].value


def test_los_resultados_siguen_al_ir_a_inicio_y_volver() -> None:
    test = upload(template())
    loaded = test.session_state[comun.LOADED]
    test.switch_page(comun.HOME_PAGE).run()
    assert texts(test, "header") == HOME_HEADERS
    test.switch_page(comun.PREDICT_PAGE).run()
    assert not test.exception
    assert test.session_state[comun.LOADED] is loaded
    assert "Archivo cargado: plantilla.xlsx" in texts(test, "caption")


def test_la_ficha_se_abre_desde_la_clave_de_sesion() -> None:
    test = upload(template())
    test.session_state[comun.SELECTED] = FIRST_STUDENT
    test.run()
    assert not test.exception
    assert not test.error
    assert f"Ficha del estudiante {FIRST_STUDENT}" in texts(test, "header")
    metrics = {metric.label: metric.value for metric in test.metric}
    assert metrics == {"Puesto": "1 de 842", comun.HIGH_RISK: "sí"}
    pieces = test.dataframe[CARD_TABLE].value
    assert list(pieces.columns) == CARD_COLUMNS
    assert len(pieces) == CARD_ROWS
    assert not any(phrase in page_texts(test) for phrase in FORBIDDEN)


def test_el_resumen_sin_archivo_lleva_a_predecir() -> None:
    test = open_app()
    test.switch_page(comun.SUMMARY_PAGE).run()
    assert not test.exception
    assert [info.value for info in test.info] == [NO_GROUP]
    assert not test.metric


def test_el_resumen_de_la_plantilla_de_ejemplo() -> None:
    test = upload(template())
    test.switch_page(comun.SUMMARY_PAGE).run()
    assert not test.exception
    assert not test.error
    metrics = {metric.label: metric.value for metric in test.metric}
    assert metrics == {
        "Estudiantes en el archivo": str(EXAMPLE_ROWS),
        "Aceptados": str(EXAMPLE_ACCEPTED),
        "Rechazados": str(EXAMPLE_REJECTED),
        comun.HIGH_RISK: str(EXPECTED_HIGH_RISK[DEFAULT_QUOTA]),
    }
    assert texts(test, "header") == SUMMARY_HEADERS
    assert len(test.get("vega_lite_chart")) == 1  # el gráfico de la variable que más pesó
    group = test.session_state[comun.LOADED]["grupo"]
    factors = main_factor_counts(group, group["puesto"] <= EXPECTED_HIGH_RISK[DEFAULT_QUOTA])
    assert list(factors.columns) == FACTOR_COLUMNS
    assert factors.to_numpy().tolist() == EXPECTED_FACTORS
    assert len(test.dataframe) == 1  # solo la tabla de medianas
    medians = test.dataframe[0].value
    assert list(medians.columns) == [
        "Variable",
        "Riesgo alto (84 estudiantes)",
        "Resto (758 estudiantes)",
    ]
    assert medians.to_numpy().tolist() == EXPECTED_MEDIANS
    assert comun.MEDIAN_NOTE in texts(test, "caption")
    assert not any(phrase in page_texts(test) for phrase in FORBIDDEN)


@pytest.mark.parametrize("quota", [0.20, 0.30])
def test_el_resumen_sigue_al_cupo(quota: float) -> None:
    test = upload(template())
    choose_quota(test, quota)
    test.switch_page(comun.SUMMARY_PAGE).run()
    assert not test.exception
    expected = EXPECTED_HIGH_RISK[quota]
    metrics = {metric.label: metric.value for metric in test.metric}
    assert metrics[comun.HIGH_RISK] == str(expected)
    medians = test.dataframe[0].value
    assert f"Riesgo alto ({expected} estudiantes)" in medians.columns
    assert f"Resto ({EXAMPLE_ACCEPTED - expected} estudiantes)" in medians.columns


def test_el_grafico_de_factores() -> None:
    """Especificación del gráfico de la variable que más pesó: un color, el orden de la tabla
    (la más frecuente arriba), el número al final de cada barra y los títulos en español."""
    counts = pd.DataFrame(
        {
            FACTOR_COLUMNS[0]: ["Deudor", "Edad al ingresar", "Programa académico"],
            FACTOR_COLUMNS[1]: [5, 3, 1],
        }
    )
    spec = comun.factor_chart(counts).to_dict()
    bars, labels = spec["layer"]
    encoding = spec.get("encoding") or bars["encoding"]
    assert bars["mark"]["color"] == comun.BAR_COLOR
    assert "color" not in encoding  # una sola serie, sin leyenda
    assert encoding["y"]["sort"] is None
    assert encoding["y"]["title"] is None
    assert encoding["x"]["title"] == FACTOR_COLUMNS[1]
    assert [tip["title"] for tip in encoding["tooltip"]] == FACTOR_COLUMNS
    assert labels["mark"]["type"] == "text"
    assert labels["encoding"]["text"]["field"] == "estudiantes"
    (values,) = spec["datasets"].values()
    assert [row["variable"] for row in values] == counts[FACTOR_COLUMNS[0]].tolist()
    assert [row["estudiantes"] for row in values] == counts[FACTOR_COLUMNS[1]].tolist()

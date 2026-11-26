"""Prueba de humo de la aplicación de la demostración con ``streamlit.testing`` (Issue 83).

La app abre en la página Inicio, sin selector de fuente. En «Predecir mis estudiantes» se sube la
plantilla, se ven aceptados, rechazados y la lista de riesgo, y la ficha se abre desde la clave de
sesión que actualiza la selección de la tabla (AppTest no puede simular esa selección). Las
páginas son archivos, así que ``AppTest.switch_page`` cambia entre ellas. Todo pasa en memoria:
no escribe en disco ni en ``data/``. Se salta si faltan los archivos de ``data/`` (la integración
continua no los tiene).
"""

import importlib.util
import io
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from desercion.experimento_a.demostracion import (
    FEATURES_FILE,
    PREDICTIONS_FILE,
    SHAP_FILE,
    error_notice,
    format_percent,
)
from desercion.experimento_a.demostracion import test_figures as inicio_figures  # no es prueba
from pipelines.feature_pipeline.plantilla import EXAMPLE_ROWS, write_template
from pipelines.inference_pipeline.inferencia import FINALISTS_FILE, MODEL_FILE

APP_DIR = Path(__file__).parents[1] / "notebooks/7-deploy/experimento_a_uci"
APP_FILE = APP_DIR / "app.py"
TIMEOUT = 120  # segundos: calificar la plantilla carga el modelo y calcula SHAP
# Plantilla de ejemplo (Issue 89; filas de plantilla.EXAMPLE_ROWS): 100 perfiles de prueba
# aceptados, 6 filas con errores rechazadas y 10 de riesgo alto (control de la parada A)
EXAMPLE_ACCEPTED, EXAMPLE_REJECTED, EXAMPLE_HIGH_RISK = 100, 6, 10
HOME_HEADERS = [
    "1. Qué es",
    "2. Manual de uso",
    "3. El modelo",
    "4. Configuración",
    "5. Posibilidad de error",
    "6. Cómo leer las explicaciones",
]
DOWNLOADS = ["Descargar la plantilla de Excel", "Descargar los resultados (Excel)"]
# Resumen del grupo con la plantilla de ejemplo (Issue 89; medianas del control de la parada B1)
EXPECTED_MEDIANS = [
    ["Materias aprobadas en el primer semestre (% de las inscritas)", "40 %", "94 %"],
    ["Nota promedio del primer semestre (escala de 0 a 20)", "10,6", "12,8"],
    ["Edad al ingresar", "22", "20"],
]
NO_GROUP = "Aún no hay un grupo cargado. Suba la plantilla en «Predecir mis estudiantes»."

missing_files = [
    str(path)
    for path in (PREDICTIONS_FILE, SHAP_FILE, FEATURES_FILE, MODEL_FILE, FINALISTS_FILE)
    if not path.is_file()
]
if missing_files:
    pytest.skip(
        f"No están los archivos de la demostración: {', '.join(missing_files)}",
        allow_module_level=True,
    )


def load_module(path: Path, name: str) -> ModuleType:
    """Importa un archivo de la app por su ruta (la carpeta de la app no es un paquete)."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


comun = load_module(APP_DIR / "comun.py", "comun_demostracion")  # claves y textos de la app


def open_app() -> AppTest:
    """La app completa, abierta en su página por defecto."""
    return AppTest.from_file(str(APP_FILE), default_timeout=TIMEOUT).run()


def open_predict() -> AppTest:
    """La app, abierta en «Predecir mis estudiantes»."""
    test = open_app()
    test.switch_page(comun.PREDICT_PAGE).run()
    return test


def upload(content: bytes) -> AppTest:
    """Sube un archivo en la página Predecir."""
    test = open_predict()
    test.file_uploader[0].set_value(("plantilla.xlsx", content, comun.XLSX_MIME)).run()
    return test


def template(rows: list[dict[str, Any]]) -> bytes:
    """Plantilla de Excel escrita en memoria."""
    buffer = io.BytesIO()
    write_template(buffer, rows)
    return buffer.getvalue()


def page_links(test: AppTest) -> list[str]:
    """Rótulos de los enlaces a otras páginas (st.page_link)."""
    return [getattr(link, "label", None) or link.proto.label for link in test.get("page_link")]


def texts(test: AppTest, kind: str) -> list[str]:
    """Textos de los elementos de un tipo (markdown, caption, header...)."""
    return [element.value for element in getattr(test, kind)]


def test_la_app_abre_en_inicio_sin_selector_de_fuente() -> None:
    """Inicio es la página por defecto, con sus seis secciones y el recuadro de error."""
    test = open_app()
    assert not test.exception
    assert not test.error
    assert len(test.sidebar.radio) == 0  # ya no hay selector de fuente
    assert texts(test, "header") == HOME_HEADERS
    assert page_links(test) == [
        f"Ir a «{comun.PREDICT_TITLE}»",
        f"Ir a «{comun.SUMMARY_TITLE}»",
    ]
    figures = inicio_figures()
    notice = error_notice({key: int(figures[key]) for key in comun.ERROR_COUNTS})
    metrics = {metric.label: metric.value for metric in test.metric}
    assert metrics == {
        "Casos detectados": notice["detectados"],
        "Aciertos entre los de riesgo alto": notice["aciertos"],
    }


def test_el_enlace_de_inicio_lleva_a_predecir() -> None:
    """Desde Inicio se cambia a «Predecir mis estudiantes», que pide subir un archivo."""
    test = open_predict()
    assert not test.exception
    assert test.title[0].value == comun.PREDICT_TITLE
    assert [info.value for info in test.info] == ["Suba el archivo para ver la lista de riesgo."]


def test_la_plantilla_de_ejemplo_se_ve_completa_en_la_misma_pagina() -> None:
    """100 aceptados, 6 rechazados con su motivo y 10 de riesgo alto, en la página de la carga."""
    test = upload(template(list(EXAMPLE_ROWS)))
    assert not test.exception
    assert not test.error
    loaded = test.session_state[comun.LOADED]
    assert len(loaded["tabla"]) == EXAMPLE_ACCEPTED
    assert len(loaded["rechazados"]) == EXAMPLE_REJECTED
    assert loaded["rechazados"]["motivo"].str.len().gt(0).all()
    assert int(loaded["tabla"]["llamado"].sum()) == EXAMPLE_HIGH_RISK
    assert "desercion" not in loaded["tabla"].columns
    assert "Archivo cargado: plantilla.xlsx" in texts(test, "caption")
    summary = (
        f"{EXAMPLE_ACCEPTED} de {len(EXAMPLE_ROWS)} aceptados y {EXAMPLE_REJECTED} rechazados."
    )
    assert summary in texts(test, "markdown")
    assert [expander.label for expander in test.expander] == [
        f"Ver los {EXAMPLE_REJECTED} rechazados y su motivo"
    ]
    assert [button.label for button in test.download_button] == DOWNLOADS
    assert page_links(test) == ["Ver el resumen del grupo"]


def test_los_errores_del_archivo_se_muestran_como_mensajes() -> None:
    """Un archivo que no es Excel y uno con student_id repetidos dan su mensaje, sin excepción."""
    unreadable = upload(b"esto no es un archivo de Excel")
    assert not unreadable.exception
    assert unreadable.error[0].value == comun.READ_ERROR

    repeated = upload(template([EXAMPLE_ROWS[0], EXAMPLE_ROWS[0]]))
    assert not repeated.exception
    assert "student_id repetidos" in repeated.error[0].value


def test_los_resultados_siguen_al_ir_a_inicio_y_volver() -> None:
    """La carga queda en la sesión: al volver de Inicio no hay que subir el archivo otra vez."""
    test = upload(template(list(EXAMPLE_ROWS)))
    loaded = test.session_state[comun.LOADED]
    test.switch_page(comun.HOME_PAGE).run()
    assert texts(test, "header") == HOME_HEADERS
    test.switch_page(comun.PREDICT_PAGE).run()
    assert not test.exception
    assert test.session_state[comun.LOADED] is loaded
    assert "Archivo cargado: plantilla.xlsx" in texts(test, "caption")
    assert not test.info  # no es el aviso de "suba el archivo"


def summary_metrics(test: AppTest) -> dict[str, str]:
    """Cifras de arriba de la página «Resumen del grupo»."""
    return {metric.label: metric.value for metric in test.metric}


def test_el_resumen_sin_archivo_lleva_a_predecir() -> None:
    """Issue 89: sin archivo cargado, el mensaje y el enlace a Predecir, y nada más."""
    test = open_app()
    test.switch_page(comun.SUMMARY_PAGE).run()
    assert not test.exception
    assert [info.value for info in test.info] == [NO_GROUP]
    assert len(test.get("page_link")) == 1
    assert not test.metric


def test_el_resumen_con_un_archivo_que_dio_error_lleva_a_predecir() -> None:
    """Issue 89: si el último archivo no se pudo leer, el resumen se detiene igual."""
    test = upload(b"esto no es un archivo de Excel")
    test.switch_page(comun.SUMMARY_PAGE).run()
    assert not test.exception
    assert [info.value for info in test.info] == [NO_GROUP]


def test_el_resumen_de_la_plantilla_de_ejemplo() -> None:
    """Issue 89: 106 filas, 100 aceptados, 6 rechazados y 10 de riesgo alto; gráfico y medianas."""
    test = upload(template(list(EXAMPLE_ROWS)))
    test.switch_page(comun.SUMMARY_PAGE).run()
    assert not test.exception
    assert not test.error
    assert summary_metrics(test) == {
        "Estudiantes en el archivo": str(len(EXAMPLE_ROWS)),
        "Aceptados": str(EXAMPLE_ACCEPTED),
        "Rechazados": str(EXAMPLE_REJECTED),
        comun.HIGH_RISK: str(EXAMPLE_HIGH_RISK),
    }
    assert "10 % de los aceptados" in texts(test, "caption")
    assert len(test.get("vega_lite_chart")) == 1  # el histograma del riesgo
    table = test.dataframe[0].value
    assert list(table.columns) == [
        "Variable",
        f"{comun.HIGH_RISK} ({EXAMPLE_HIGH_RISK})",
        f"Resto ({EXAMPLE_ACCEPTED - EXAMPLE_HIGH_RISK})",
    ]
    assert table.to_numpy().tolist() == EXPECTED_MEDIANS


def test_el_resumen_sigue_al_volver_desde_predecir() -> None:
    """Issue 89: el resumen usa la carga guardada en la sesión, también al ir y volver."""
    test = upload(template(list(EXAMPLE_ROWS)))
    test.switch_page(comun.SUMMARY_PAGE).run()
    first = summary_metrics(test)
    test.switch_page(comun.PREDICT_PAGE).run()
    test.switch_page(comun.SUMMARY_PAGE).run()
    assert not test.exception
    assert summary_metrics(test) == first
    assert "Archivo cargado: plantilla.xlsx" in texts(test, "caption")


@pytest.mark.parametrize("case", ["cero_aceptados", "sin_riesgo_alto", "uno_de_riesgo_alto"])
def test_el_resumen_no_se_rompe_en_los_casos_limite(case: str) -> None:
    """Issue 89: 0 aceptados, ninguno de riesgo alto y uno solo, armados desde la carga."""
    test = upload(template(list(EXAMPLE_ROWS)))
    loaded = test.session_state[comun.LOADED]
    ranked, high = loaded["tabla"], loaded["tabla"]["llamado"]
    groups = {
        "cero_aceptados": ranked.iloc[0:0],
        "sin_riesgo_alto": ranked.loc[~high].head(5),
        "uno_de_riesgo_alto": pd.concat([ranked.loc[high].head(1), ranked.loc[~high].head(4)]),
    }
    group = groups[case]
    test.session_state[comun.LOADED] = {**loaded, "tabla": group, "total": len(group) + 6}
    test.switch_page(comun.SUMMARY_PAGE).run()
    assert not test.exception
    assert not test.error
    if case == "cero_aceptados":
        assert len(test.warning) == 1
        assert not test.get("vega_lite_chart")
        return
    n_high = int(group["llamado"].sum())
    table = test.dataframe[0].value
    assert table.columns[1] == f"{comun.HIGH_RISK} ({n_high})"
    if case == "sin_riesgo_alto":
        assert (table.iloc[:, 1] == "—").all()
        assert "Ningún estudiante del grupo tiene riesgo alto: esa columna queda vacía." in texts(
            test, "caption"
        )


def test_la_ficha_se_abre_desde_la_clave_de_sesion() -> None:
    """Con un estudiante en la clave de la ficha, la ficha aparece debajo de la lista."""
    test = upload(template(list(EXAMPLE_ROWS)))
    first = test.session_state[comun.LOADED]["tabla"].iloc[0]
    test.session_state[comun.SELECTED] = first["student_id"]
    test.run()
    assert not test.exception
    assert not test.error
    assert f"Ficha del estudiante {first['student_id']}" in texts(test, "header")
    metrics = {metric.label: metric.value for metric in test.metric}
    assert metrics["Riesgo"] == format_percent(first["riesgo"])
    assert metrics[comun.HIGH_RISK] == comun.yes_no(bool(first["llamado"]))

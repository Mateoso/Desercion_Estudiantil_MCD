"""Prueba de humo de la aplicación de la demostración (Issue 66) con ``streamlit.testing``.

Abre las pantallas con la fuente de prueba y con la plantilla de ejemplo cargada, y comprueba
que no hay excepciones. Todo pasa en memoria: no escribe en disco ni en ``data/``. Se salta si
faltan los archivos de ``data/`` (la integración continua no los tiene).
"""

import importlib.util
import io
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from desercion.experimento_a.demostracion import FEATURES_FILE, PREDICTIONS_FILE, SHAP_FILE
from pipelines.feature_pipeline.plantilla import EXAMPLE_ROWS, write_template
from pipelines.inference_pipeline.inferencia import MODEL_FILE

APP_FILE = Path(__file__).parents[1] / "notebooks/7-deploy/experimento_a_uci/app.py"
TIMEOUT = 120  # segundos: calificar la plantilla carga el modelo y calcula SHAP
EXAMPLE_ACCEPTED, EXAMPLE_REJECTED = 8, 6  # filas válidas e inválidas de EXAMPLE_ROWS
PAGES = ("risk_list_page", "student_page")

missing_files = [
    str(path)
    for path in (PREDICTIONS_FILE, SHAP_FILE, FEATURES_FILE, MODEL_FILE)
    if not path.is_file()
]
if missing_files:
    pytest.skip(
        f"No están los archivos de la demostración: {', '.join(missing_files)}",
        allow_module_level=True,
    )


def load_app(app_file: str) -> ModuleType:
    """Importa app.py sin ejecutar main() (está protegido por ``if __name__ == "__main__"``)."""
    spec = importlib.util.spec_from_file_location("app_demostracion", app_file)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_page(app_file: str, page: str) -> None:
    """Ejecuta una sola pantalla: AppTest no cambia entre pantallas de st.navigation hechas con
    funciones. AppTest copia esta función sola, así que no puede usar nada de este módulo."""
    import importlib.util  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location("app_demostracion", app_file)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    getattr(module, page)()


app = load_app(str(APP_FILE))


def page_test(page: str, state: dict[str, Any] | None = None) -> AppTest:
    """Una pantalla lista para correr, con el estado de sesión dado."""
    test = AppTest.from_function(run_page, args=(str(APP_FILE), page), default_timeout=TIMEOUT)
    for key, value in (state or {}).items():
        test.session_state[key] = value
    return test


def upload(content: bytes) -> AppTest:
    """Sube un archivo en la pantalla de carga."""
    test = page_test("upload_page").run()
    test.file_uploader[0].set_value(("plantilla.xlsx", content, app.XLSX_MIME)).run()
    return test


def template(rows: list[dict[str, Any]]) -> bytes:
    """Plantilla de Excel escrita en memoria."""
    buffer = io.BytesIO()
    write_template(buffer, rows)
    return buffer.getvalue()


def test_la_app_abre_con_la_fuente_de_prueba() -> None:
    """La app completa (lista por defecto) y cada pantalla con los estudiantes de prueba."""
    whole = AppTest.from_file(str(APP_FILE), default_timeout=TIMEOUT).run()
    assert not whole.exception
    for page in PAGES:
        test = page_test(page).run()
        assert not test.exception, page
        assert not test.error, page


def test_la_plantilla_de_ejemplo_se_carga_y_se_ve_en_la_lista_y_la_ficha() -> None:
    """8 aceptados y 6 rechazados; la lista y la ficha muestran a los cargados sin errores."""
    uploaded = upload(template(list(EXAMPLE_ROWS)))
    assert not uploaded.exception
    assert not uploaded.error
    loaded = uploaded.session_state[app.LOADED]
    assert len(loaded["tabla"]) == EXAMPLE_ACCEPTED
    assert len(loaded["rechazados"]) == EXAMPLE_REJECTED
    assert "desercion" not in loaded["tabla"].columns

    state = {app.SOURCE: app.LOADED_SOURCE, app.LOADED: loaded}
    for page in PAGES:
        test = page_test(page, state).run()
        assert not test.exception, page
        assert not test.error, page
        assert not test.warning, page  # no es el aviso de "aún no hay estudiantes cargados"


def test_los_errores_del_archivo_se_muestran_como_mensajes() -> None:
    """Un archivo que no es Excel y uno con student_id repetidos dan su mensaje, sin excepción."""
    unreadable = upload(b"esto no es un archivo de Excel")
    assert not unreadable.exception
    assert unreadable.error[0].value == app.READ_ERROR

    repeated = upload(template([EXAMPLE_ROWS[0], EXAMPLE_ROWS[0]]))
    assert not repeated.exception
    assert "student_id repetidos" in repeated.error[0].value

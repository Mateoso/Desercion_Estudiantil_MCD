"""Aplicación del Experimento C (Issue 105): lista de riesgo de deserción y factores SHAP.

Se ejecuta con:

    uv run streamlit run notebooks/7-deploy/experimento_c_uci/app_c.py --browser.gatherUsageStats false

Tres páginas, cada una en su archivo de ``paginas/``: Inicio (la página por defecto), Predecir
mis estudiantes y Resumen del grupo. En la barra lateral se elige el cupo de atención (10, 20 o
30 %), que vale para las tres. No entrena y no escribe nada en disco ni en ``data/``. Las piezas
comunes están en ``comun_c.py``.

Los archivos llevan el sufijo ``_c`` porque convivieron con los de la aplicación del A
(respaldo-antes-de-limpieza): en carpetas sin ``__init__.py``, mypy llama a cada módulo solo por el
nombre de su archivo. ``url_path`` deja las direcciones sin el sufijo: ``/predecir`` y
``/resumen``; Inicio va en la raíz.
"""

from pathlib import Path

import streamlit as st
from comun_c import (
    HOME_PAGE,
    PREDICT_PAGE,
    PREDICT_TITLE,
    PREDICT_URL,
    SUMMARY_PAGE,
    SUMMARY_TITLE,
    SUMMARY_URL,
    quota_selector,
)

APP_DIR = Path(__file__).parent
PAGE_TITLE = "Riesgo de deserción (Experimento C)"


def main() -> None:
    """Configura la página, el selector de cupo y la navegación entre las tres páginas."""
    st.set_page_config(page_title=PAGE_TITLE, layout="wide")
    quota_selector()
    page = st.navigation(
        [
            st.Page(APP_DIR / HOME_PAGE, title="Inicio", default=True),
            st.Page(APP_DIR / PREDICT_PAGE, title=PREDICT_TITLE, url_path=PREDICT_URL),
            st.Page(APP_DIR / SUMMARY_PAGE, title=SUMMARY_TITLE, url_path=SUMMARY_URL),
        ]
    )
    page.run()


if __name__ == "__main__":  # Streamlit ejecuta el archivo con este nombre
    main()

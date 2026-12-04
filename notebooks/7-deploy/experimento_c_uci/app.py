"""Aplicación del Experimento C (Issue 105): lista de riesgo de deserción y factores SHAP.

Se ejecuta con:

    uv run streamlit run notebooks/7-deploy/experimento_c_uci/app.py --browser.gatherUsageStats false

Tres páginas, como la aplicación del A, cada una en su archivo de ``paginas/``: Inicio (la
página por defecto), Predecir mis estudiantes y Resumen del grupo. En la barra lateral se elige
el cupo de atención (10, 20 o 30 %), que vale para las tres. No entrena y no escribe nada en
disco ni en ``data/``. Las piezas comunes están en ``comun_c.py``.
"""

from pathlib import Path

import streamlit as st
from comun_c import PREDICT_TITLE, SUMMARY_TITLE, quota_selector

APP_DIR = Path(__file__).parent
PAGE_TITLE = "Riesgo de deserción (Experimento C)"


def main() -> None:
    """Configura la página, el selector de cupo y la navegación entre las tres páginas."""
    st.set_page_config(page_title=PAGE_TITLE, layout="wide")
    quota_selector()
    page = st.navigation(
        [
            st.Page(APP_DIR / "paginas/inicio.py", title="Inicio", default=True),
            st.Page(APP_DIR / "paginas/predecir.py", title=PREDICT_TITLE),
            st.Page(APP_DIR / "paginas/resumen.py", title=SUMMARY_TITLE),
        ]
    )
    page.run()


if __name__ == "__main__":  # Streamlit ejecuta el archivo con este nombre
    main()

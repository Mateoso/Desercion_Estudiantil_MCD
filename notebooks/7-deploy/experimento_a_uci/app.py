"""Demostración del Experimento A (versión 3, Issue 83): riesgo de abandono académico temprano.

Se ejecuta con:

    uv run streamlit run notebooks/7-deploy/experimento_a_uci/app.py --browser.gatherUsageStats false

Tres páginas, cada una en su archivo de ``paginas/``:

- **Inicio** (``paginas/inicio.py``, la página por defecto): qué es, manual de uso, el modelo,
  la configuración, la posibilidad de error y cómo leer las explicaciones.
- **Predecir mis estudiantes** (``paginas/predecir.py``): todo el flujo de carga en una página.
- **Resumen del grupo** (``paginas/resumen.py``, Issue 89): describe al grupo cargado.

No entrena y no escribe nada en disco ni en ``data/``. Las piezas comunes están en ``comun.py``.
"""

from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).parent
PAGE_TITLE = "Riesgo de abandono académico temprano"


def main() -> None:
    """Configura la página y la navegación entre Inicio y Predecir mis estudiantes."""
    st.set_page_config(page_title=PAGE_TITLE, layout="wide")
    page = st.navigation(
        [
            st.Page(APP_DIR / "paginas/inicio.py", title="Inicio", default=True),
            st.Page(APP_DIR / "paginas/predecir.py", title="Predecir mis estudiantes"),
            st.Page(APP_DIR / "paginas/resumen.py", title="Resumen del grupo"),
        ]
    )
    page.run()


if __name__ == "__main__":  # Streamlit ejecuta el archivo con este nombre
    main()

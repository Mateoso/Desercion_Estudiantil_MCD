"""Rutas del proyecto, compartidas por los notebooks (Issue 111).

Copiadas de src/desercion/experimento_a/datos.py (líneas 14 y 15) en respaldo-antes-de-limpieza.
Este archivo está un nivel más arriba que aquel, así que la raíz se toma con ``parents[2]`` y no
con ``parents[3]``: las dos resuelven a la misma carpeta.
"""

from pathlib import Path
from typing import Final

PROJECT_DIR: Final = Path(__file__).resolve().parents[2]
DATA_DIR: Final = PROJECT_DIR / "data"

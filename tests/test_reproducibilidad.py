"""Compara los resultados guardados con la copia de referencia de la revisión del código.

La copia de referencia está en ``data/referencia_revision/`` y se hizo antes de la limpieza
del código (Issue A de ``docs/revision_codigo_experimento_a.md``). Esta prueba no entrena
modelos ni ejecuta notebooks: solo lee los archivos que ya existen.

La integración continua no tiene ``data/``, así que en ese caso la prueba se salta.
La variable de entorno ``DESERCION_DATA_DIR`` permite usar otra carpeta de datos.
"""

import filecmp
import json
import os
from pathlib import Path

import pandas as pd
import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("DESERCION_DATA_DIR", PROJECT_DIR / "data"))
REFERENCE_DIR = DATA_DIR / "referencia_revision"
FOLDERS = ("06_models", "07_model_output")
ABSOLUTE_TOLERANCE = 1e-9

missing_folders = [
    str(folder)
    for name in FOLDERS
    for folder in (DATA_DIR / name, REFERENCE_DIR / name)
    if not folder.is_dir()
]
if missing_folders:
    pytest.skip(
        f"No hay datos para comparar; faltan: {', '.join(missing_folders)}",
        allow_module_level=True,
    )


def reference_files() -> list[Path]:
    """Devuelve las rutas relativas a la referencia de todos sus archivos, sin los .gitkeep."""
    files = [
        path.relative_to(REFERENCE_DIR)
        for name in FOLDERS
        for path in (REFERENCE_DIR / name).rglob("*")
        if path.is_file() and path.name != ".gitkeep"
    ]
    return sorted(files)


@pytest.mark.parametrize("relative_path", reference_files(), ids=str)
def test_file_matches_reference(relative_path: Path) -> None:
    """Cada archivo de la referencia debe seguir existiendo y tener el mismo contenido."""
    reference_path = REFERENCE_DIR / relative_path
    current_path = DATA_DIR / relative_path
    assert current_path.is_file(), f"Falta el archivo actual: {current_path}"

    if relative_path.suffix == ".parquet":
        pd.testing.assert_frame_equal(
            pd.read_parquet(current_path),
            pd.read_parquet(reference_path),
            check_exact=False,
            rtol=0,
            atol=ABSOLUTE_TOLERANCE,
        )
    elif relative_path.suffix == ".json":
        current = json.loads(current_path.read_text(encoding="utf-8"))
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        assert current == reference
    elif relative_path.suffix == ".joblib":
        # Byte a byte: el entrenamiento y el guardado de 5.2 son deterministas (Issue C).
        assert filecmp.cmp(current_path, reference_path, shallow=False), (
            f"El modelo guardado no es idéntico byte a byte a la referencia: {relative_path}"
        )
    else:
        pytest.fail(f"No hay una regla de comparación para este tipo de archivo: {relative_path}")

"""Perfiles de ejemplo de la plantilla del Experimento C (Issue 105): 100 de los 842 del despliegue.

Se generan una sola vez con ``main``, que lee ``data/`` sin escribir en ella y guarda
``plantilla.EXAMPLE_PROFILES_FILE``, un archivo versionado en ``conf/``. La plantilla lee los
perfiles de ese archivo, así que se arma sin ``data/`` (por ejemplo, en la integración continua):

    uv run --frozen python -m desercion.experimento_c.perfiles_ejemplo

Son perfiles reales del conjunto público de la UCI (Realinho y colaboradores, 2022); su
``student_id`` es ``fila_original``, su número de fila en ese archivo, contando desde 0.
"""

from typing import Final

import numpy as np
import pandas as pd

from pipelines.feature_pipeline.plantilla import EXAMPLE_PROFILES_FILE, ID, REQUIRED_COLUMNS
from pipelines.inference_pipeline.despliegue import (
    DATA_DIR,
    DEPLOYMENT_ID,
    load_deployment_students,
)

C2_RESULTS_FILE: Final = DATA_DIR / "07_model_output/experimento_c/resultados_despliegue.xlsx"
N_HIGH_RISK: Final = 10  # de los 84 resaltados al 10 % en el notebook c_2
N_REST: Final = 90  # de los otros 758
RANDOM_STATE: Final = 42  # semilla del proyecto (notebook c_1)


def build_example_profiles() -> pd.DataFrame:
    """Los 100 perfiles de ejemplo, ordenados por ``student_id`` (igual a ``fila_original``).

    Criterio (como los perfiles del A, Issue 89, en respaldo-antes-de-limpieza): se estratifica
    por el resaltado del 10 % del notebook c_2 (columna ``riesgo_alto`` de su Excel), no por el
    resultado real. Con un solo
    ``np.random.default_rng(42)`` se sortean, sin reemplazo, primero 10 de los 84 resaltados y
    luego 90 de los otros 758, cada grupo con sus identificadores ordenados. Los valores son los
    de ``test_entradas.csv``, con 0 y 1 en lugar de True y False, como en la plantilla. Lee
    ``data/`` y no escribe en ella.
    """
    saved = pd.read_excel(C2_RESULTS_FILE, index_col=DEPLOYMENT_ID)
    marked = (saved["riesgo_alto"] == "Sí").to_numpy()
    high_pool = np.sort(saved.index[marked].to_numpy())
    rest_pool = np.sort(saved.index[~marked].to_numpy())

    rng = np.random.default_rng(RANDOM_STATE)
    drawn = np.sort(
        np.concatenate(
            [
                rng.choice(high_pool, size=N_HIGH_RISK, replace=False),
                rng.choice(rest_pool, size=N_REST, replace=False),
            ]
        )
    )
    students = load_deployment_students().loc[drawn]
    booleans = students.select_dtypes(bool).columns
    profiles = students.astype(dict.fromkeys(booleans, int)).rename_axis(ID).reset_index()
    return profiles[REQUIRED_COLUMNS]


def main() -> None:
    """Escribe los perfiles en ``EXAMPLE_PROFILES_FILE``; nunca dentro de ``data/``."""
    target = EXAMPLE_PROFILES_FILE
    if target.resolve().is_relative_to(DATA_DIR.resolve()):
        raise ValueError(f"Los perfiles no se escriben dentro de data/: {target}")
    profiles = build_example_profiles()
    profiles.to_csv(target, index=False)
    print(f"Escrito: {target} ({len(profiles)} perfiles, {len(profiles.columns)} columnas)")


if __name__ == "__main__":
    main()

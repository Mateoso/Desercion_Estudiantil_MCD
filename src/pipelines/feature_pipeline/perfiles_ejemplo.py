"""Perfiles de ejemplo de la plantilla de Excel (Issue 89): 100 estudiantes reales de prueba.

Se generan una sola vez con ``main``, que lee ``data/`` sin escribir en ella y guarda
``EXAMPLE_PROFILES_FILE``, un archivo versionado en ``conf/``. La plantilla lee los perfiles de
ese archivo, así que se arma sin ``data/`` (por ejemplo, en la integración continua):

    uv run --frozen python -m pipelines.feature_pipeline.perfiles_ejemplo

Son perfiles reales del conjunto público de la UCI (Realinho y colaboradores, 2022), con
identificadores inventados.
"""

from typing import Final

import numpy as np
import pandas as pd

from desercion.experimento_a.constantes import CLASS_FRACTION, PERIOD_2, RANDOM_STATE
from desercion.experimento_a.datos import DATA_DIR, PROJECT_DIR
from desercion.experimento_a.demostracion import MODEL_SCORE, PREDICTIONS_FILE
from desercion.experimento_a.metricas import top_ranked
from pipelines.feature_pipeline.preparacion import ID, REQUIRED_COLUMNS

EXAMPLE_PROFILES_FILE: Final = PROJECT_DIR / "conf/data_preparation/perfiles_ejemplo_uci.csv"
RAW_FILE: Final = DATA_DIR / "01_raw/uci_dropout_academic_success.csv"  # CSV original de la UCI
N_HIGH_RISK: Final = 10  # del grupo de riesgo alto guardado del 5.2
N_REST: Final = 90  # del resto
FIRST_ID: Final = 100001  # identificadores inventados: 100001 a 100100


def build_example_profiles() -> pd.DataFrame:
    """Los 100 perfiles de ejemplo, con ``student_id`` inventados del 100001 al 100100.

    Criterio (Issue 89): se toman los estudiantes de prueba al cerrar el primer semestre (734,
    con registro del periodo 2 en las predicciones del notebook 5.2) y se estratifican por el
    grupo de riesgo guardado del 5.2, no por el resultado real. El grupo de riesgo alto son los
    primeros según ``modelo_A`` al llamar al 10 % con ``top_ranked`` (73), y el resto, los demás
    (661). Con un solo ``np.random.default_rng(42)`` se sortean, sin reemplazo, primero 10 del
    grupo de riesgo alto y luego 90 del resto, cada grupo con sus ``student_id`` ordenados. Así
    la muestra conserva el 10 % de riesgo alto de la prueba.

    Los valores son los del CSV original de la UCI, con las columnas de la plantilla
    (``REQUIRED_COLUMNS``). El ``student_id`` original es la posición de la fila en ese CSV, como
    en el notebook 4.1; los inventados siguen su orden. Lee ``data/`` y no escribe en ella.
    """
    predictions = pd.read_parquet(PREDICTIONS_FILE)
    period_2 = predictions.loc[predictions["periodo"] == PERIOD_2].reset_index(drop=True)
    called = np.zeros(len(period_2), dtype=bool)
    called[top_ranked(period_2[MODEL_SCORE].to_numpy(), CLASS_FRACTION)] = True
    high_pool = np.sort(period_2.loc[called, ID].to_numpy())
    rest_pool = np.sort(period_2.loc[~called, ID].to_numpy())

    rng = np.random.default_rng(RANDOM_STATE)
    drawn = np.sort(
        np.concatenate(
            [
                rng.choice(high_pool, size=N_HIGH_RISK, replace=False),
                rng.choice(rest_pool, size=N_REST, replace=False),
            ]
        )
    )

    raw = pd.read_csv(RAW_FILE, sep=";", encoding="utf-8-sig")
    raw.columns = [column.strip() for column in raw.columns]
    raw.insert(0, ID, raw.index)  # posición de la fila, como en el notebook 4.1
    profiles = raw.set_index(ID).loc[drawn, REQUIRED_COLUMNS[1:]].reset_index(drop=True)
    profiles.insert(0, ID, np.arange(FIRST_ID, FIRST_ID + len(profiles)))
    return profiles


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

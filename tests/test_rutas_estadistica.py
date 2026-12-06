"""Pruebas de los módulos compartidos ``rutas`` y ``estadistica`` (Issue 111).

Valores esperados fijos: no dependen de ``data/`` (corren en la integración continua).
Las secciones citadas son las de docs/plan_accion_experimento_a.md en respaldo-antes-de-limpieza.
"""

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from desercion.estadistica import (
    P_VALUE_FLOOR,
    RANDOM_STATE,
    bootstrap_p_value,
    format_p_value,
    percentile_interval,
    top_ranked,
)
from desercion.rutas import DATA_DIR, PROJECT_DIR

# Diez puntajes repetidos tres veces: tres de 0,9, doce empates de 0,5 y quince de 0,1
TIED_SCORE = np.array([0.9, *[0.5] * 4, *[0.1] * 5] * 3)
SEED_USED_BY_3_1_B = 42  # el 3.1 B llama a top_ranked sin semilla
FLOOR_SHOWN = 0.001  # format_p_value muestra "< 0.001" por debajo


def test_project_dir_es_la_raiz_del_repositorio() -> None:
    """La raíz es la carpeta de ``pyproject.toml``, sin depender de dónde se ejecute."""
    assert Path(__file__).resolve().parents[1] == PROJECT_DIR
    assert (PROJECT_DIR / "pyproject.toml").is_file()
    assert DATA_DIR == PROJECT_DIR / "data"


def test_top_ranked_llama_al_10_por_ciento_con_desempate_fijo() -> None:
    """Llama a round(n · 0,10) estudiantes, primero los de mayor puntaje, y desempata igual."""
    high, tied_score, low = 0.9, 0.5, 0.1
    score = np.array([high, *[tied_score] * 4, *[low] * 5] * 3)
    called = top_ranked(score, 0.10)
    assert len(called) == round(len(score) * 0.10)  # 3 de 30
    assert set(called) == {0, 10, 20}  # los tres puntajes de 0,9
    tied = top_ranked(score, 0.20)  # 6 llamados: los tres de 0,9 y tres de los doce de 0,5
    assert set(tied[:3]) == {0, 10, 20}
    assert all(score[position] == tied_score for position in tied[3:])
    assert np.array_equal(tied, top_ranked(score, 0.20))  # misma semilla, misma lista


def test_top_ranked_sin_semilla_usa_la_semilla_42() -> None:
    """El 3.1 B llama a top_ranked sin semilla: el desempate debe seguir siendo el de 42."""
    assert RANDOM_STATE == SEED_USED_BY_3_1_B
    assert inspect.signature(top_ranked).parameters["random_state"].default == SEED_USED_BY_3_1_B
    without_seed = top_ranked(TIED_SCORE, 0.20)
    assert without_seed.tolist() == [10, 20, 0, 4, 21, 1]
    assert np.array_equal(without_seed, top_ranked(TIED_SCORE, 0.20, random_state=42))
    # Otra semilla desempata distinto, así que la prueba sí detectaría un cambio de semilla
    assert top_ranked(TIED_SCORE, 0.20, random_state=7).tolist() == [20, 10, 0, 24, 23, 21]


def test_top_ranked_redondea_los_medios_al_par() -> None:
    """round(10 · 0,25) = round(2,5) = 2: se llama a 2 estudiantes, no a 3."""
    assert top_ranked(np.zeros(10), 0.25).tolist() == [4, 8]


def test_bootstrap_p_value_cuenta_las_dos_colas_con_los_ceros() -> None:
    """Fórmula de la sección 5.8 a mano; los empates en cero cuentan a los dos lados."""
    differences = np.array([-1, 0, 0, 1, 2, 3, 4, 5, 6])  # ≤ 0: 3 + 1; ≥ 0: 8 + 1; B = 9
    assert bootstrap_p_value(differences) == pytest.approx(2 * 4 / 10)
    assert bootstrap_p_value(-differences) == bootstrap_p_value(differences)  # simétrica
    assert bootstrap_p_value(np.zeros(9)) == 1.0  # todo empate: sin evidencia
    assert bootstrap_p_value(np.arange(1, 2000)) == pytest.approx(2 * 1 / 2000)  # el mínimo
    assert format_p_value(bootstrap_p_value(np.arange(1, 2001))) == "< 0.001"  # 2/2.001
    assert format_p_value(0.001) == "0.001"
    assert format_p_value(0.09504) == "0.095"


def test_format_p_value_con_valores_fijos() -> None:
    """Por debajo de 0,001 muestra "< 0.001"; si no, tres decimales."""
    assert P_VALUE_FLOOR == FLOOR_SHOWN
    assert format_p_value(0.0009999) == "< 0.001"
    assert format_p_value(0.9996) == "1.000"
    assert format_p_value(1.0) == "1.000"


def test_percentile_interval_con_valores_fijos() -> None:
    """Percentiles 2,5 y 97,5 (95 %) y 5 y 95 (90 %) de los números del 0 al 100."""
    samples = pd.Series(np.arange(101.0))
    low, high = percentile_interval(samples, 0.95)
    assert (low, high) == pytest.approx((2.5, 97.5))
    assert isinstance(low, float) and isinstance(high, float)
    assert percentile_interval(samples, 0.90) == pytest.approx((5.0, 95.0))

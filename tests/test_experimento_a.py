"""Pruebas clave del paquete del Experimento A (sin datos: corren en la integración continua)."""

import numpy as np

from desercion.experimento_a.datos import BOOLEAN_FIRST_SEMESTER, names_in
from desercion.experimento_a.metricas import top_ranked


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


def test_booleanas_del_primer_semestre_en_la_configuracion() -> None:
    """BOOLEAN_FIRST_SEMESTER está en 'booleanas' de la configuración y en su mismo orden."""
    booleans = names_in("booleanas")
    assert [name for name in booleans if name in BOOLEAN_FIRST_SEMESTER] == BOOLEAN_FIRST_SEMESTER

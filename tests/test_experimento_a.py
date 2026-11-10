"""Pruebas clave del paquete del Experimento A (sin datos: corren en la integración continua)."""

from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from desercion.experimento_a import stacking
from desercion.experimento_a.balanceo import PeriodSMOTENC, correct_probability
from desercion.experimento_a.constantes import BALANCE_RATIO, PERIOD_1, PERIOD_2, PERIOD_FLAG
from desercion.experimento_a.datos import BOOLEAN_FIRST_SEMESTER, FeatureSets, names_in
from desercion.experimento_a.metricas import corrected_variance, top_ranked
from desercion.experimento_a.modelos import PARAMETER_GRIDS, build_model, build_preprocessor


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


def test_corrected_variance_coincide_con_la_formula_escrita_a_mano() -> None:
    """(1/n + 1/(k - 1)) · varianza muestral, igual con numpy y con pandas."""
    values = [0.50, 0.52, 0.47, 0.55, 0.49, 0.51]
    n, n_folds = len(values), 10
    mean = sum(values) / n
    sample_variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    expected = (1 / n + 1 / (n_folds - 1)) * sample_variance
    assert corrected_variance(np.array(values), n_folds) == pytest.approx(expected, rel=1e-12)
    assert corrected_variance(pd.Series(values), n_folds) == pytest.approx(expected, rel=1e-12)


def test_booleanas_del_primer_semestre_en_la_configuracion() -> None:
    """BOOLEAN_FIRST_SEMESTER está en 'booleanas' de la configuración y en su mismo orden."""
    booleans = names_in("booleanas")
    assert [name for name in booleans if name in BOOLEAN_FIRST_SEMESTER] == BOOLEAN_FIRST_SEMESTER


def synthetic_records() -> tuple[FeatureSets, pd.DataFrame]:
    """46 estudiantes sintéticos con sus dos registros; el primer semestre vacío en el periodo 1."""
    features = FeatureSets(
        numeric_entry=["edad"],
        numeric_first_semester=["nota_1er_sem"],
        boolean=[PERIOD_FLAG, "becado", "sin_evaluaciones_1er_sem"],
        boolean_first_semester=["sin_evaluaciones_1er_sem"],
        categorical=["programa"],
        financial=[],
    )
    rng = np.random.default_rng(0)
    n_students, n_dropouts = 46, 6  # 40 no desertores por momento: 10 desertores con 0,25
    periods = []
    for period in (PERIOD_1, PERIOD_2):
        is_period_2 = period == PERIOD_2
        periods.append(
            pd.DataFrame(
                {
                    "student_id": np.arange(n_students),
                    "periodo": period,
                    "desercion": [1] * n_dropouts + [0] * (n_students - n_dropouts),
                    "edad": rng.normal(20, 2, n_students),
                    "nota_1er_sem": rng.normal(12, 2, n_students) if is_period_2 else np.nan,
                    PERIOD_FLAG: float(is_period_2),
                    "becado": rng.integers(0, 2, n_students).astype(float),
                    "sin_evaluaciones_1er_sem": (
                        rng.integers(0, 2, n_students).astype(float) if is_period_2 else np.nan
                    ),
                    "programa": rng.choice(["A", "B", "C"], n_students),
                }
            )
        )
    return features, pd.concat(periods, ignore_index=True)


def test_period_smotenc_crea_desertores_por_momento() -> None:
    """Balanceo por momento (sección 5.5, decisiones 3 y 4) con 46 estudiantes sintéticos."""
    features, data = synthetic_records()
    sampler = PeriodSMOTENC(features)
    balanced, target = sampler.fit_resample(data, data["desercion"])

    is_created = (balanced["student_id"] == -1).to_numpy()
    pd.testing.assert_frame_equal(balanced.loc[~is_created].reset_index(drop=True), data)
    created = balanced.loc[is_created]
    assert (created["desercion"] == 1).all() and target[is_created].all()
    created_period_1 = created.loc[created["periodo"] == PERIOD_1, features.first_semester]
    assert created_period_1.isna().all().all()
    for period in (PERIOD_1, PERIOD_2):
        counts = balanced.loc[balanced["periodo"] == period, "desercion"].value_counts()
        assert counts[1] / counts[0] == BALANCE_RATIO

    assert clone(sampler).get_params() == sampler.get_params()
    probability = np.array([0.1, 0.5, 0.9])
    same_odds = {PERIOD_1: BALANCE_RATIO, PERIOD_2: BALANCE_RATIO}
    unchanged = correct_probability(probability, np.array([1, 2, 2]), same_odds)
    assert np.allclose(unchanged, probability, rtol=0, atol=1e-12)


def test_build_model_arma_el_procedimiento_de_cada_algoritmo() -> None:
    """Preprocesador, cuadrícula y tipo de pipeline (secciones 5.2 y 5.5), sin entrenar modelos."""
    features, data = synthetic_records()

    preprocessor = build_preprocessor(features, impute=False).fit(data)
    blocks = [name.split("__")[0] for name in preprocessor.get_feature_names_out()]
    order = ["ingreso", "primer_semestre", "booleanas", "categoricas"]
    assert list(dict.fromkeys(blocks)) == order  # bloques en este orden, sin mezclarse
    assert np.isnan(preprocessor.transform(data)).any()  # los vacíos se conservan
    imputed = build_preprocessor(features, impute=True).fit(data)
    assert not np.isnan(imputed.transform(data)).any()  # cero en los vacíos del periodo 1

    for algorithm, grid in PARAMETER_GRIDS.items():
        plain = build_model(algorithm, features)
        assert plain.param_grid == grid
        assert type(plain.estimator) is Pipeline  # el de scikit-learn, como los modelos de 5.2
        balanced = build_model(algorithm, features, balance=True)
        assert isinstance(balanced.estimator, ImbalancedPipeline)
        assert isinstance(balanced.estimator.steps[0][1], PeriodSMOTENC)


class FakeBase:
    """Modelo base de prueba: recuerda a sus estudiantes y anota a quiénes predice."""

    calls: ClassVar[list[tuple[set[int], set[int]]]] = []

    def __init__(self, training: pd.DataFrame) -> None:
        self.students = set(training["student_id"])

    def predict_proba(self, data: pd.DataFrame) -> np.ndarray:
        """Riesgo que sube con la edad, para que el jefe tenga algo que aprender."""
        FakeBase.calls.append((self.students, set(data["student_id"])))
        risk = 1 / (1 + np.exp(-(data["edad"].to_numpy() - 20)))
        return np.column_stack([1 - risk, risk])


def test_stacking_aprende_con_estudiantes_que_los_modelos_base_no_vieron(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sección 5.6, decisiones 1 a 3, con modelos base de prueba que no se entrenan."""
    features, data = synthetic_records()
    monkeypatch.setattr(stacking, "fit_base", lambda _base, _features, part: FakeBase(part))
    FakeBase.calls = []

    scores = stacking.out_of_fold_scores(data, features)
    assert list(scores.columns) == stacking.BASE_CANDIDATES
    assert not scores.isna().any().any()  # cada registro se predice una vez por modelo base
    assert all(not (seen & predicted) for seen, predicted in FakeBase.calls)  # sin fugas

    logit = stacking.to_logit(pd.DataFrame([[0.0, 0.5, 1.0]]))
    assert np.isfinite(logit).all()  # el recorte evita infinitos en 0 y en 1
    assert logit[0, 1] == 0
    assert logit[0, 0] == pytest.approx(-logit[0, 2])  # 1 - (1 - 1e-6) no es exacto

    model = stacking.fit_stacking(data, features)
    assert list(model.best_params_) == [f"peso__{base}" for base in stacking.BASE_CANDIDATES]
    probability = model.predict_proba(data)
    assert probability.shape == (len(data), 2)
    assert np.allclose(probability.sum(axis=1), 1)

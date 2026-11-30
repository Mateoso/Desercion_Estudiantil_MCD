"""Pruebas clave del paquete del Experimento A (sin datos: corren en la integración continua)."""

import io
import math
from typing import ClassVar

import numpy as np
import openpyxl
import pandas as pd
import pytest
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from scipy.stats import t as student_t
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from desercion.experimento_a import stacking
from desercion.experimento_a.balanceo import PeriodSMOTENC, correct_probability
from desercion.experimento_a.constantes import (
    BALANCE_RATIO,
    CONFIDENCE,
    PERIOD_1,
    PERIOD_2,
    PERIOD_FLAG,
)
from desercion.experimento_a.datos import (
    BOOLEAN_FIRST_SEMESTER,
    FeatureSets,
    load_feature_sets,
    names_in,
    read_features_config,
)
from desercion.experimento_a.demostracion import (
    CATEGORY_LABELS,
    REST_ROW,
    VARIABLE_LABELS,
    WEIGHT_BAR_WIDTH,
    WEIGHT_BLOCK,
    build_demo_table,
    effects_lines,
    error_notice,
    format_integer,
    format_median,
    format_value,
    group_comparison,
    group_summary,
    high_risk_line,
    high_risk_threshold,
    list_summary,
    results_excel,
    risk_histogram,
    risk_list,
    score_to_risk,
    student_pieces,
    weight_bars,
)
from desercion.experimento_a.metricas import (
    corrected_p_value,
    corrected_variance,
    format_p_value,
    tied_hits_distribution,
    top_ranked,
)
from desercion.experimento_a.modelos import (
    PARAMETER_GRIDS,
    NumericScaler,
    build_model,
    build_preprocessor,
)
from desercion.experimento_a.remuestreo import bootstrap_p_value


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


def test_tied_hits_distribution_coincide_con_la_simulacion_de_top_ranked() -> None:
    """Issue 86: la hipergeométrica exacta coincide con 4.000 desempates al azar de top_ranked."""
    draws, value_tolerance, mean_tolerance, case_share = 4000, 0.03, 0.05, 0.3
    rng = np.random.default_rng(0)
    score = rng.integers(0, 6, 120).astype(float)  # puntajes enteros: muchos empates
    target = rng.random(120) < case_share
    exact = tied_hits_distribution(target, score, 0.20)
    assert exact.sum() == pytest.approx(1.0)
    simulated = pd.Series(
        [target[top_ranked(score, 0.20, random_state=seed)].sum() for seed in range(draws)]
    ).value_counts(normalize=True)
    assert set(simulated.index) <= set(exact.index)  # nunca sale un valor imposible
    simulated = simulated.reindex(exact.index, fill_value=0.0)
    assert (simulated - exact).abs().max() < value_tolerance
    expected = (exact.index * exact).sum()
    assert abs((simulated.index * simulated).sum() - expected) < mean_tolerance
    no_ties = rng.random(50)  # sin empates: un solo valor, el de top_ranked
    single = tied_hits_distribution(target[:50], no_ties, 0.10)
    assert list(single.index) == [int(target[:50][top_ranked(no_ties, 0.10)].sum())]
    assert single.iloc[0] == pytest.approx(1.0)


def test_corrected_variance_coincide_con_la_formula_escrita_a_mano() -> None:
    """(1/n + 1/(k - 1)) · varianza muestral, igual con numpy y con pandas."""
    values = [0.50, 0.52, 0.47, 0.55, 0.49, 0.51]
    n, n_folds = len(values), 10
    mean = sum(values) / n
    sample_variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    expected = (1 / n + 1 / (n_folds - 1)) * sample_variance
    assert corrected_variance(np.array(values), n_folds) == pytest.approx(expected, rel=1e-12)
    assert corrected_variance(pd.Series(values), n_folds) == pytest.approx(expected, rel=1e-12)


def test_corrected_p_value_coincide_con_el_intervalo_corregido() -> None:
    """Misma t y grados de libertad que el intervalo: p < 0,05 si y solo si excluye el cero."""
    n_folds = 10
    noise = np.random.default_rng(0).normal(0, 0.05, 30)
    noise -= noise.mean()
    critical = student_t.ppf((1 + CONFIDENCE) / 2, len(noise) - 1)
    margin = critical * math.sqrt(corrected_variance(noise, n_folds))  # no cambia al desplazar
    on_the_limit = corrected_p_value(noise + margin, n_folds)  # límite inferior justo en cero
    assert on_the_limit == pytest.approx(1 - CONFIDENCE, rel=1e-9)
    for shift in np.linspace(-2 * margin, 2 * margin, 40):  # 40 puntos: ninguno en ±margin
        differences = noise + shift
        excludes_zero = abs(differences.mean()) > margin
        assert (corrected_p_value(differences, n_folds) < 1 - CONFIDENCE) == excludes_zero
    assert corrected_p_value(pd.Series(noise + margin), n_folds) == pytest.approx(on_the_limit)
    assert corrected_p_value(np.zeros(30), n_folds) == 1.0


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


def test_booleanas_del_primer_semestre_en_la_configuracion() -> None:
    """BOOLEAN_FIRST_SEMESTER está en 'booleanas' de la configuración y en su mismo orden."""
    booleans = names_in("booleanas")
    assert [name for name in booleans if name in BOOLEAN_FIRST_SEMESTER] == BOOLEAN_FIRST_SEMESTER


HALF_RATIO = 0.5  # sampling_strategy del notebook 5.7 (sección 5.13, Issue 91)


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

    # Sección 5.13 (Issue 91): con 0,50, 20 desertores por cada 40 no desertores en cada momento,
    # y la corrección divide entre 0,50.
    half = PeriodSMOTENC(features, sampling_strategy=HALF_RATIO)
    balanced_half, _ = half.fit_resample(data, data["desercion"])
    for period in (PERIOD_1, PERIOD_2):
        counts = balanced_half.loc[balanced_half["periodo"] == period, "desercion"].value_counts()
        assert counts[1] / counts[0] == HALF_RATIO
    half_odds = {PERIOD_1: HALF_RATIO, PERIOD_2: HALF_RATIO}
    kept = correct_probability(
        probability, np.array([1, 2, 2]), half_odds, balance_ratio=HALF_RATIO
    )
    assert np.allclose(kept, probability, rtol=0, atol=1e-12)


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
        assert balanced.estimator.steps[0][1].sampling_strategy == BALANCE_RATIO
        half = build_model(algorithm, features, balance=True, balance_ratio=HALF_RATIO)
        assert half.estimator.steps[0][1].sampling_strategy == HALF_RATIO


# Issue 95 (sección 5.14): orden de la directora, escalar → SMOTENC por momento → dummies → modelo.
CURRENT_STEPS = ["balanceo", "preprocesador", "modelo"]
SCALE_FIRST_STEPS = ["escalar", "balanceo", "preprocesador", "modelo"]


def numeric_columns(features: FeatureSets) -> list[str]:
    """Las 11 numéricas que escala NumericScaler (aquí, 2: edad y nota)."""
    columns: list[str] = features.numeric_entry + features.numeric_first_semester
    return columns


def test_build_model_por_defecto_conserva_el_orden_actual() -> None:
    """Sin scale_first: balanceo con normalización interna y escalado en el preprocesador."""
    features, _ = synthetic_records()
    for algorithm in PARAMETER_GRIDS:
        pipeline = build_model(algorithm, features, balance=True).estimator
        assert [name for name, _ in pipeline.steps] == CURRENT_STEPS
        assert pipeline.named_steps["balanceo"].normalize is True
        blocks = dict((n, t) for n, t, _ in pipeline.named_steps["preprocesador"].transformers)
        assert isinstance(blocks["ingreso"], StandardScaler)
        first_semester = blocks["primer_semestre"]
        if isinstance(first_semester, Pipeline):  # regresión logística y red neuronal
            first_semester = first_semester.named_steps["escalar"]
        assert isinstance(first_semester, StandardScaler)


def test_build_model_escalar_primero_cambia_solo_el_orden() -> None:
    """scale_first cambia el orden; perillas, proporción, vecinos, semilla y modelo, iguales."""
    features, _ = synthetic_records()
    for algorithm, grid in PARAMETER_GRIDS.items():
        current = build_model(algorithm, features, balance=True)
        variant = build_model(algorithm, features, balance=True, scale_first=True)
        assert [name for name, _ in variant.estimator.steps] == SCALE_FIRST_STEPS
        assert isinstance(variant.estimator.named_steps["escalar"], NumericScaler)
        sampler = variant.estimator.named_steps["balanceo"]
        assert sampler.normalize is False
        same = current.estimator.named_steps["balanceo"].get_params()
        assert {**same, "normalize": False} == sampler.get_params()
        assert variant.param_grid == grid
        assert variant.scoring is current.scoring
        assert repr(variant.cv) == repr(current.cv)
        model = variant.estimator.named_steps["modelo"]
        assert repr(model) == repr(current.estimator.named_steps["modelo"])

        blocks = {
            n: (t, c) for n, t, c in variant.estimator.named_steps["preprocesador"].transformers
        }
        before = {
            n: (t, c) for n, t, c in current.estimator.named_steps["preprocesador"].transformers
        }
        assert list(blocks) == list(before)  # mismos bloques, mismas columnas, mismo orden
        assert all(blocks[name][1] == before[name][1] for name in blocks)
        assert repr(blocks["categoricas"][0]) == repr(before["categoricas"][0])  # min_frequency
        assert repr(blocks["booleanas"][0]) == repr(before["booleanas"][0])
        assert blocks["ingreso"][0] == "passthrough"  # ya llegan escaladas
        first_semester = blocks["primer_semestre"][0]
        if algorithm in ("regresion_logistica", "red_neuronal"):  # el relleno con cero sigue
            assert isinstance(first_semester, SimpleImputer)
            assert first_semester.fill_value == 0
        else:
            assert first_semester == "passthrough"
    with pytest.raises(ValueError, match="balance=True"):
        build_model("arbol_decision", features, scale_first=True)


def test_numeric_scaler_escala_solo_las_numericas() -> None:
    """Media 0 y desviación 1 sin contar vacíos; vacíos, demás columnas y tipos, iguales."""
    features, data = synthetic_records()
    data = data.astype({"programa": "category"})  # como en la base real
    scaled = NumericScaler(features).fit(data).transform(data)
    numeric = numeric_columns(features)
    assert np.allclose(scaled[numeric].mean(), 0, atol=1e-12)
    assert np.allclose(scaled[numeric].std(ddof=0), 1)
    pd.testing.assert_frame_equal(scaled[numeric].isna(), data[numeric].isna())
    assert list(scaled.columns) == list(data.columns)
    others = [column for column in data.columns if column not in numeric]
    pd.testing.assert_frame_equal(scaled[others], data[others])


def test_escalar_primero_ajusta_el_escalador_solo_con_reales() -> None:
    """Dentro del pipeline, el escalador ve los reales; los desertores creados no cuentan."""
    features, data = synthetic_records()
    pipeline = clone(
        build_model("arbol_decision", features, balance=True, scale_first=True).estimator
    )
    pipeline.fit(data, data["desercion"])
    scaler = pipeline.named_steps["escalar"].scaler_
    numeric = numeric_columns(features)
    assert np.allclose(scaler.mean_, data[numeric].mean())
    assert np.allclose(scaler.var_, data[numeric].var(ddof=0))
    assert pipeline.predict_proba(data).shape == (len(data), 2)  # sin balanceo al predecir


def test_period_smotenc_sin_normalizar_crea_desertores_por_momento() -> None:
    """normalize=False con datos ya escalados: lo mismo que la prueba del balanceo actual."""
    features, data = synthetic_records()
    scaled = NumericScaler(features).fit(data).transform(data)
    balanced, target = PeriodSMOTENC(features, normalize=False).fit_resample(
        scaled, scaled["desercion"]
    )
    is_created = (balanced["student_id"] == -1).to_numpy()
    pd.testing.assert_frame_equal(balanced.loc[~is_created].reset_index(drop=True), scaled)
    created = balanced.loc[is_created]
    assert (created["desercion"] == 1).all() and target[is_created].all()
    created_period_1 = created.loc[created["periodo"] == PERIOD_1, features.first_semester]
    assert created_period_1.isna().all().all()
    for period in (PERIOD_1, PERIOD_2):
        counts = balanced.loc[balanced["periodo"] == period, "desercion"].value_counts()
        assert counts[1] / counts[0] == BALANCE_RATIO


def test_normalizar_dentro_o_antes_crea_los_mismos_registros() -> None:
    """Si llegan normalizadas como en balanceo.py, normalize=False crea los mismos registros.

    Muestra que la única diferencia entre las dos versiones es la escala de los vecinos.
    """
    features, data = synthetic_records()
    standardized = data.copy()
    scales = {}
    for period in (PERIOD_1, PERIOD_2):
        rows = data["periodo"] == period
        numeric = features.numeric_entry + (
            features.numeric_first_semester if period == PERIOD_2 else []
        )
        block = data.loc[rows, numeric]
        mean, std = block.mean(), block.std().replace(0, 1)  # la fórmula de balanceo.py
        standardized.loc[rows, numeric] = (block - mean) / std
        scales[period] = (numeric, mean, std)
    current, _ = PeriodSMOTENC(features).fit_resample(data, data["desercion"])
    variant, _ = PeriodSMOTENC(features, normalize=False).fit_resample(
        standardized, standardized["desercion"]
    )
    current = current.loc[current["student_id"] == -1].reset_index(drop=True)
    variant = variant.loc[variant["student_id"] == -1].reset_index(drop=True)
    assert len(current) == len(variant)
    for period, (numeric, mean, std) in scales.items():
        rows = current["periodo"] == period
        back = (current.loc[rows, numeric] - mean) / std
        assert np.allclose(back, variant.loc[rows, numeric], rtol=0, atol=1e-9, equal_nan=True)
    others = [column for column in data.columns if column not in numeric_columns(features)]
    pd.testing.assert_frame_equal(current[others], variant[others])


@pytest.mark.parametrize("scale_first", [False, True])
def test_registros_creados_dentro_de_lo_observado(scale_first: bool) -> None:
    """Numéricas en el rango de los desertores reales del momento y categorías existentes."""
    features, data = synthetic_records()
    if scale_first:
        data = NumericScaler(features).fit(data).transform(data)
    sampler = PeriodSMOTENC(features, normalize=not scale_first)
    balanced, _ = sampler.fit_resample(data, data["desercion"])
    created = balanced.loc[balanced["student_id"] == -1]
    tolerance = 1e-9  # ida y vuelta de la escala en la versión actual
    for period in (PERIOD_1, PERIOD_2):
        real = data.loc[(data["periodo"] == period) & (data["desercion"] == 1)]
        new = created.loc[created["periodo"] == period]
        numeric = features.numeric_entry + (
            features.numeric_first_semester if period == PERIOD_2 else []
        )
        assert (new[numeric] >= real[numeric].min() - tolerance).all().all()
        assert (new[numeric] <= real[numeric].max() + tolerance).all().all()
        categories = features.categorical + [c for c in features.boolean if c != PERIOD_FLAG]
        if period == PERIOD_1:
            categories = [c for c in categories if c not in features.boolean_first_semester]
        for column in categories:
            assert set(new[column]) <= set(real[column]), f"{column}: categoría inexistente"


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


def synthetic_demo_inputs(
    period_flag_piece: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Predicciones, variables y piezas SHAP de 20 estudiantes sintéticos, en distinto orden."""
    rng = np.random.default_rng(1)
    n_students = 20
    features = pd.concat(
        [
            pd.DataFrame(
                {
                    "student_id": np.arange(n_students),
                    "periodo": period,
                    "desercion": rng.integers(0, 2, n_students),
                    "edad": rng.normal(20, 2, n_students),
                    "programa": rng.choice(["A", "B"], n_students),
                    PERIOD_FLAG: float(period == PERIOD_2),
                }
            )
            for period in (PERIOD_1, PERIOD_2)
        ],
        ignore_index=True,
    )
    shap = features[["student_id", "periodo", "desercion"]].copy()
    shap["puntaje_base"] = -2.0
    shap["edad"] = rng.normal(0, 1, len(shap))
    shap["programa"] = rng.normal(0, 1, len(shap))
    shap[PERIOD_FLAG] = np.where(features["periodo"] == PERIOD_2, period_flag_piece, 0.3)
    shap["puntaje"] = shap["puntaje_base"] + shap[["edad", "programa", PERIOD_FLAG]].sum(axis=1)
    shap["probabilidad"] = 1 / (1 + np.exp(-shap["puntaje"]))
    predictions = shap[["student_id", "periodo", "desercion"]].assign(modelo_A=shap["probabilidad"])
    return predictions, features.sample(frac=1, random_state=2), shap.sample(frac=1, random_state=3)


def test_build_demo_table_une_por_estudiante_y_periodo() -> None:
    """Une por student_id y periodo aunque las tablas lleguen en distinto orden (paso 8)."""
    predictions, features, shap = synthetic_demo_inputs()
    table = build_demo_table(predictions, features, shap)

    assert list(table.columns) == [
        "student_id",
        "periodo",
        "riesgo",
        "puntaje_base",
        "puntaje",
        "valor__edad",
        "valor__programa",
        "pieza__edad",
        "pieza__programa",
        "desercion",
    ]  # sin es_periodo_2
    assert len(table) == (features["periodo"] == PERIOD_2).sum()
    assert (table["periodo"] == PERIOD_2).all()
    by_student = table.set_index("student_id")
    for source, prefix in ((features, "valor__"), (shap, "pieza__")):
        expected = source.loc[source["periodo"] == PERIOD_2].set_index("student_id")
        for variable in ("edad", "programa"):
            assert by_student[prefix + variable].equals(
                expected.loc[by_student.index, variable].rename(prefix + variable)
            )


def test_build_demo_table_se_detiene_si_algo_no_cuadra() -> None:
    """ValueError ante estudiantes repetidos o faltantes y ante sumas que no cuadran."""

    def first_period_2(frame: pd.DataFrame) -> int:
        return int(frame.index[frame["periodo"] == PERIOD_2][0])

    predictions, features, shap = synthetic_demo_inputs()
    cases: list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]] = []

    other = shap.copy()
    other.loc[first_period_2(other), "probabilidad"] += 1e-6
    cases.append((predictions, features, other, "probabilidad de SHAP"))

    other = shap.copy()
    other.loc[first_period_2(other), "puntaje"] += 1e-3
    cases.append((predictions, features, other, "no corresponde al puntaje"))

    other = shap.copy()
    other.loc[first_period_2(other), "edad"] += 1e-3
    cases.append((predictions, features, other, "puntaje base más las piezas"))

    repeated = pd.concat([shap, shap.loc[[first_period_2(shap)]]])
    cases.append((predictions, features, repeated, "one-to-one"))

    missing = features.drop(index=first_period_2(features))
    cases.append((predictions, missing, shap, "no coinciden"))

    flagged = synthetic_demo_inputs(period_flag_piece=0.01)
    cases.append((*flagged, "es_periodo_2 no vale cero"))

    for case_predictions, case_features, case_shap, message in cases:
        with pytest.raises(ValueError, match=message):
            build_demo_table(case_predictions, case_features, case_shap)


def test_risk_list_ordena_y_marca_el_10_por_ciento() -> None:
    """Puesto de mayor a menor riesgo; los llamados son los mismos de top_ranked (5.2)."""
    table = build_demo_table(*synthetic_demo_inputs())
    ranked = risk_list(table)

    assert ranked.index.equals(pd.RangeIndex(len(ranked)))  # la app resalta por etiqueta
    assert ranked["puesto"].is_monotonic_increasing
    assert ranked["puesto"].tolist() == list(range(1, len(table) + 1))
    assert ranked["riesgo"].is_monotonic_decreasing
    assert ranked["llamado"].sum() == round(len(table) * 0.10)  # 2 de 20
    expected = set(table["student_id"].iloc[top_ranked(table["riesgo"].to_numpy(), 0.10)])
    assert set(ranked.loc[ranked["llamado"], "student_id"]) == expected


def test_el_umbral_es_el_riesgo_del_ultimo_llamado_y_marca_los_empates() -> None:
    """Sin empates marca a los mismos llamados; con empate en el umbral, también al empatado."""
    table = build_demo_table(*synthetic_demo_inputs())
    by_fraction = risk_list(table)
    by_threshold = risk_list(table, threshold=high_risk_threshold(table))
    assert by_threshold["llamado"].tolist() == by_fraction["llamado"].tolist()

    tie = 0.7
    risks = [0.1, tie, 0.05, 0.9, 0.2, tie, 0.1, 0.01, 0.05, 0.3]
    tied = pd.DataFrame({"student_id": range(10), "riesgo": risks})
    threshold = high_risk_threshold(tied, fraction=0.2)  # llama a 2: 0,9 y uno de los 0,7
    assert threshold == tie
    marked = risk_list(tied, threshold=threshold)["llamado"].sum()
    assert marked == risks.count(0.9) + risks.count(tie)  # 3: también el otro 0,7


def test_high_risk_line_cuenta_los_de_riesgo_alto_o_dice_que_ninguno() -> None:
    """La línea da "N de M" con el umbral en porcentaje; si nadie lo supera, lo dice."""
    ranked = pd.DataFrame({"llamado": [True, True, False, False, False]})
    assert high_risk_line(ranked, 0.1096) == (
        "2 de 5 estudiantes con riesgo alto (riesgo de 11,0 % o más)."
    )
    assert high_risk_line(ranked.assign(llamado=False), 0.1096) == (
        "Ninguno de los 5 estudiantes tiene riesgo alto (riesgo de 11,0 % o más)."
    )


def test_list_summary_cuenta_aciertos_y_desertores_fuera_de_la_lista() -> None:
    """Conteos del aviso "Posibilidad de error"; None sin resultado real."""
    ranked = pd.DataFrame(
        {
            "llamado": [True] * 3 + [False] * 7,
            "desercion": [1, 0, 1, 0, 1, 0, 0, 0, 0, 0],
        }
    )
    assert list_summary(ranked) == {
        "estudiantes": 10,
        "llamadas": 3,
        "desertores_llamados": 2,
        "desertores": 3,
        "desertores_fuera": 1,
    }
    assert list_summary(ranked.drop(columns="desercion")) is None


def test_error_notice_calcula_detectados_aciertos_y_no_detectados() -> None:
    """Recall, Precision y no detectados desde los conteos; sin casos, "—" y otra frase."""
    ranked = pd.DataFrame(
        {
            "llamado": [True] * 73 + [False] * 661,
            "desercion": [1] * 25 + [0] * 48 + [1] * 14 + [0] * 647,
        }
    )
    notice = error_notice(list_summary(ranked))
    assert notice == {
        "contactados": (
            "En los datos de prueba se propone contactar a los 73 estudiantes de mayor riesgo, "
            "el 10 % de la muestra."
        ),
        "detectados": "64 %",
        "detectados_conteo": "25 de 39",
        "aciertos": "34 %",
        "aciertos_conteo": "25 de 73",
        "no_detectados": (
            "Es decir, el 36 % de los casos (14 de 39) no estaba entre los estudiantes "
            "marcados como de riesgo alto: el modelo no pudo detectarlos."
        ),
    }
    no_dropouts = error_notice(list_summary(ranked.assign(desercion=0)))
    assert no_dropouts["detectados"] == "—"
    assert no_dropouts["detectados_conteo"] == "0 de 0"
    assert no_dropouts["aciertos"] == "0 %"
    assert no_dropouts["no_detectados"] == (
        "En los datos de prueba no hubo casos de abandono académico temprano."
    )


def test_student_pieces_suman_el_puntaje() -> None:
    """Las más grandes en tamaño, el resto sumado y la suma igual al puntaje."""
    pieces = {"a": 0.5, "b": -0.8, "c": 0.1, "d": -0.05}
    row = pd.Series(
        {
            "puntaje_base": -2.0,
            "puntaje": -2.0 + sum(pieces.values()),
            **{f"valor__{name}": index for index, name in enumerate(pieces)},
            **{f"pieza__{name}": piece for name, piece in pieces.items()},
        }
    )
    result = student_pieces(row, top=2)

    assert result["variable"].tolist() == ["b", "a", REST_ROW]
    assert result["nombre"].iloc[2] == "suma de las otras 2 variables"
    assert result["pieza"].iloc[2] == pytest.approx(0.1 - 0.05)
    assert row["puntaje_base"] + result["pieza"].sum() == pytest.approx(row["puntaje"])
    assert result["direccion"].tolist() == ["baja el riesgo", "sube el riesgo", "sube el riesgo"]
    assert result["valor"].tolist()[:2] == [1, 0]


MODEL_VARIABLES_WITHOUT_FLAG = 24  # 25 variables del modelo sin financieras, menos es_periodo_2


def test_todas_las_variables_del_modelo_tienen_nombre_legible() -> None:
    """Las 24 variables del modelo sin financieras (sin es_periodo_2) tienen nombre legible."""
    features = load_feature_sets()
    model_variables = (
        features.numeric_entry
        + features.numeric_first_semester
        + features.boolean
        + features.categorical
    )
    expected = {variable for variable in model_variables if variable != PERIOD_FLAG}
    assert len(expected) == MODEL_VARIABLES_WITHOUT_FLAG
    assert set(VARIABLE_LABELS) == expected


def test_format_value_muestra_valores_legibles() -> None:
    """Formato de la ficha: sí/no, sexo, porcentaje, nota cero, nota estimada, códigos y vacíos."""
    row = pd.Series(
        {
            "valor__es_hombre": 0.0,
            "valor__Displaced": 1.0,
            "valor__tasa_aprobacion_1er_sem": 0.538,
            "valor__Curricular units 1st sem (grade)": 0.0,
            "valor__Previous qualification (grade)": 133.1,
            "valor__nota_previa_posible_relleno": 1.0,
            "valor__Course": "9500",
            "valor__via_ingreso": "mayor_23",
            "valor__Age at enrollment": 28.0,
            "valor__GDP": -0.92,
            "valor__Admission grade": np.nan,
        }
    )
    expected = {
        "es_hombre": "mujer",
        "Displaced": "sí",
        "tasa_aprobacion_1er_sem": "54 %",
        "Curricular units 1st sem (grade)": "sin nota (no aprobó ninguna materia)",
        "Previous qualification (grade)": "133,1 (posible valor estimado)",
        "Course": "Enfermería (9500)",
        "via_ingreso": "Mayores de 23 años",
        "Age at enrollment": "28",
        "GDP": "-0,92",
        "Admission grade": "—",
    }
    for variable, text in expected.items():
        assert format_value(row, variable) == text, variable


def test_results_excel_tiene_una_fila_por_estudiante_en_el_orden_de_la_lista() -> None:
    """Issue 83: el Excel se lee de vuelta con openpyxl, con las columnas y el orden aprobados."""
    table = pd.DataFrame({"student_id": [11, 12, 13], "riesgo": [0.05, 0.2345, 0.12]})
    ranked = risk_list(table, threshold=0.11)
    workbook = openpyxl.load_workbook(io.BytesIO(results_excel(ranked)))
    assert workbook.sheetnames == ["resultados"]
    rows = list(workbook["resultados"].iter_rows(values_only=True))
    assert rows == [
        ("student_id", "Riesgo (%)", "Riesgo alto", "Puesto"),
        (12, 23.4, "Sí", 1),
        (13, 12.0, "Sí", 2),
        (11, 5.0, "No", 3),
    ]


def synthetic_group(risks: list[float], high: list[bool]) -> pd.DataFrame:
    """Grupo cargado inventado, con las columnas que usa la página «Resumen del grupo»."""
    n = len(risks)
    return pd.DataFrame(
        {
            "riesgo": risks,
            "llamado": high,
            "valor__tasa_aprobacion_1er_sem": [0.4, 0.5, 0.9, 1.0][:n],
            "valor__Curricular units 1st sem (grade)": [10.0, 11.25, 12.5, 14.0][:n],
            "valor__Age at enrollment": [22, 25, 19, 20][:n],
        }
    )


def test_group_summary_cuenta_el_grupo_y_su_riesgo_alto() -> None:
    """Issue 89: filas, aceptados, rechazados y riesgo alto; sin aceptados, sin proporción."""
    group = synthetic_group([0.3, 0.12, 0.02, 0.01], [True, True, False, False])
    assert group_summary(10, group, 6) == {
        "estudiantes": 10,
        "aceptados": 4,
        "rechazados": 6,
        "riesgo_alto": 2,
        "proporcion_riesgo_alto": 0.5,
    }
    empty = synthetic_group([], [])
    assert group_summary(6, empty, 6)["proporcion_riesgo_alto"] is None
    assert group_summary(6, empty, 6)["riesgo_alto"] == 0


N_HISTOGRAM_BARS = 21  # 20 tramos de 1 punto y el de 20 % o más


def test_risk_histogram_tiene_todos_los_tramos_y_junta_los_de_20_o_mas() -> None:
    """Issue 89: 21 tramos de 1 punto, el último con los de 20 % o más; sin aceptados, ceros."""
    risks = [0.004, 0.0099, 0.03, 0.199, 0.20, 0.29, 0.71]
    histogram = risk_histogram(pd.DataFrame({"riesgo": risks}))
    assert len(histogram) == N_HISTOGRAM_BARS
    assert histogram["estudiantes"].sum() == len(risks)
    counts = dict(zip(histogram["desde"], histogram["estudiantes"], strict=True))
    assert (counts[0], counts[3], counts[19], counts[20]) == (2, 1, 1, 3)
    assert histogram["tramo"].iloc[0] == "0 % a 1 %"
    assert histogram["tramo"].iloc[-1] == "20 % o más"
    assert histogram["abierto"].tolist() == [False] * (N_HISTOGRAM_BARS - 1) + [True]
    empty = risk_histogram(pd.DataFrame({"riesgo": []}))
    assert len(empty) == N_HISTOGRAM_BARS
    assert empty["estudiantes"].sum() == 0


def test_group_comparison_y_format_median_con_los_casos_limite() -> None:
    """Issue 89: medianas por grupo; sin riesgo alto, "—"; con uno solo, su valor; sin nadie, "—"."""
    normal = group_comparison(synthetic_group([0.3, 0.12, 0.02, 0.01], [True, True, False, False]))
    assert normal["nombre"].tolist() == [VARIABLE_LABELS[v] for v in normal["variable"]]
    texts = [
        (format_median(v, high), format_median(v, rest))
        for v, high, rest in normal[["variable", "riesgo_alto", "resto"]].itertuples(index=False)
    ]
    assert texts == [("45 %", "95 %"), ("10,6", "13,2"), ("23,5", "19,5")]  # 13,25 da 13,2

    none_high = group_comparison(synthetic_group([0.05, 0.02], [False, False]))
    assert none_high["riesgo_alto"].isna().all()
    assert format_median("Age at enrollment", none_high["riesgo_alto"].iloc[2]) == "—"

    one_high = group_comparison(synthetic_group([0.4, 0.02, 0.01], [True, False, False]))
    assert one_high["riesgo_alto"].tolist() == [0.4, 10.0, 22.0]
    assert format_median("Age at enrollment", 22.0) == "22"

    nobody = group_comparison(synthetic_group([], []))
    assert nobody[["riesgo_alto", "resto"]].isna().all().all()


def test_format_integer_usa_punto_de_miles() -> None:
    """Enteros con punto de miles, como en los notebooks (Issue 83)."""
    assert format_integer(3367) == "3.367"
    assert format_integer(734) == "734"
    assert format_integer(1_000_000) == "1.000.000"


def test_score_to_risk_convierte_el_puntaje_en_riesgo() -> None:
    """Puntaje 0 es riesgo de 0,5, y un puntaje de log(1/3) es riesgo de 0,25."""
    assert score_to_risk(0.0) == pytest.approx(0.5)
    assert score_to_risk(np.log(1 / 3)) == pytest.approx(0.25)


def test_weight_bars_son_proporcionales_y_sin_numeros() -> None:
    """La pieza más grande llena la barra; las demás en proporción; solo bloques, sin números."""
    bars = weight_bars(pd.Series([-2.0, 1.0, 0.01, 0.0]))
    assert bars[0] == WEIGHT_BLOCK * WEIGHT_BAR_WIDTH  # el tamaño cuenta, no el signo
    assert bars[1] == WEIGHT_BLOCK * (WEIGHT_BAR_WIDTH // 2)
    assert bars[2] == WEIGHT_BLOCK  # pequeña pero distinta de cero: al menos un bloque
    assert bars[3] == ""
    assert all(set(bar) <= {WEIGHT_BLOCK} for bar in bars)
    assert weight_bars(pd.Series([0.0, 0.0])) == ["", ""]


def test_effects_lines_usa_las_piezas_mostradas_sin_el_resto() -> None:
    """Nombra la mayor pieza positiva y la mayor negativa; omite la mitad que no existe."""
    pieces = pd.DataFrame(
        {
            "variable": ["a", "b", "c", REST_ROW],
            "nombre": ["Edad", "Programa", "Nota", "resto"],
            "valor_mostrado": ["35", "Enfermería (9500)", "12,0", "—"],
            "pieza": [0.4, -0.2, 0.9, 5.0],  # el resto es el más grande, pero no cuenta
        }
    )
    assert effects_lines(pieces) == [
        "Lo que más lo subió: Nota: 12,0.",
        "Lo que más lo bajó: Programa: Enfermería (9500).",
    ]
    only_up = pieces.loc[pieces["pieza"] > 0]
    assert effects_lines(only_up) == ["Lo que más lo subió: Nota: 12,0."]
    only_down = pieces.loc[pieces["pieza"] < 0]
    assert effects_lines(only_down) == ["Lo que más lo bajó: Programa: Enfermería (9500)."]


def test_category_labels_tienen_los_grupos_de_la_configuracion() -> None:
    """Un texto por grupo de cada variable agrupada en el 4.2, sin los fusionados por tamaño."""
    config = read_features_config()
    grouped = [variable for variable in config["categoricas"] if "agrupacion" in variable]
    assert set(CATEGORY_LABELS) == {variable["nombre"] for variable in grouped}
    for variable in grouped:
        grouping = config["agrupaciones"][variable["agrupacion"]]
        groups = set(grouping["grupos"])
        if "por_defecto" in grouping:
            groups.add(grouping["por_defecto"])
        merged = set(config["fusiones_por_tamano"].get(variable["nombre"], {}))
        assert set(CATEGORY_LABELS[variable["nombre"]]) == groups - merged, variable["nombre"]

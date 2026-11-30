# Revisión del código del Experimento A

**Fecha:** 7 de noviembre de 2026.
**Alcance:** notebooks de `notebooks/1-data` a `notebooks/6-interpretation` (Experimento A), `src/`, `conf/`, `tests/` y `pyproject.toml`.
**Cómo se hizo:** solo lectura. No se ejecutaron notebooks y de `data/` solo se listaron los nombres de los archivos. Pasan sin errores `ruff check` sin `--fix`, `ruff format --check` y `mypy`. Hoy mypy solo revisa archivos `.py`, no el código de los notebooks.
**Qué no cubre:** no se proponen cambios metodológicos. El modelo, las variables, la partición y las reglas de selección ya están aprobados; aquí solo se revisa la forma del código.

**Cómo leer las ubicaciones:** "5.3 c13" es la celda 13 del notebook 5.3, contando todas las celdas (de texto y de código) desde 1.

## Resumen

1. `src/` está vacío (solo `tmp_mock.py`, histórico: archivo de la plantilla ya borrado en `40cffba`): todo el código vive en los notebooks, y hay 25 funciones o clases copiadas, muchas idénticas línea por línea entre los notebooks 5.3 y 5.4.
2. Las constantes de diseño (`RANDOM_STATE`, `PERIOD_2`, `LOGIT_CLIP`, `MIN_CATEGORY_N`, `TOP_FRACTIONS`) y la lectura de la configuración se repiten en 3 a 7 notebooks.
3. Los documentos tienen incoherencias: cuántas veces se usó el conjunto de prueba, el estado del plan, "25 mediciones", tres nombres para el mismo algoritmo y archivos de 5 grupos sin documentar.
4. La propuesta es un paquete pequeño en `src/`, que se llena en seis Issues ordenadas por riesgo. Cada una se verifica contra una copia de referencia de los resultados guardados.
5. No conviene tocar los nombres de archivos de salida ni de configuraciones, la lógica de caché, la selección aleatoria de 6.1, los notebooks 1 a 3.4 ni los modelos guardados.

## Tabla de hallazgos

Riesgo para la reproducibilidad: **nulo** si no se toca código que calcula; **bajo** si el cálculo es determinista y se compara contra los archivos guardados; **medio** si interviene el entrenamiento de modelos. Esfuerzo: **S** (menos de medio día), **M** (uno o dos días) o **L** (más de dos días).

| # | Prioridad | Tipo | Ubicación | Descripción | Propuesta | Riesgo | Esfuerzo |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Alta | Código repetido | `build_preprocessor`: 5.1 c11, 5.2 c9, 5.3 c13 y 5.4 c11. `build_model`: las mismas celdas. `period_2_average_precision`: 5.1 c11, 5.2 c9, 5.3 c13 y 5.4 c11. `build_classifier`: 5.3 c13 y 5.4 c11 (5.1 c11 lo arma dentro de `build_model`). Cuadrículas de búsqueda: 5.1 c7, 5.2 c7 (`PARAMETER_GRID`), 5.3 c7 y 5.4 c7 | El mismo procedimiento en cuatro variantes. 5.2 no tiene el parámetro `impute` (equivale a `impute=False`). 5.1 recibe las listas de variables como argumentos; 5.3 y 5.4 usan variables globales | Módulo `src/desercion/experimento_a/modelos.py` con `build_preprocessor(features: FeatureSets, impute: bool, numeric_entry: list[str] \| None = None, boolean: list[str] \| None = None) -> ColumnTransformer`, `build_classifier(algorithm: str) -> ClassifierMixin`, `period_2_average_precision(estimator, features, target) -> float`, `build_model(algorithm: str, features: FeatureSets, balance: bool = False, numeric_entry: list[str] \| None = None, boolean: list[str] \| None = None) -> GridSearchCV` y la constante `PARAMETER_GRIDS`. Sin balanceo se usa el `Pipeline` de scikit-learn, como en el modelo guardado de 5.2; con balanceo, el de imbalanced-learn | Medio | M |
| 2 | Alta | Código repetido | `PeriodSMOTENC`: 5.3 c11 y 5.4 c9. `real_odds` y `correct_probability`: 5.3 c15 y 5.4 c11 | Copias idénticas que dependen de listas globales (`NUMERIC_ENTRY`, `NUMERIC_FIRST_SEMESTER`, `BOOLEAN`, `BOOLEAN_FIRST_SEMESTER` y `CATEGORICAL`) | `balanceo.py` con `PeriodSMOTENC(features: FeatureSets, sampling_strategy: float = 0.25, k_neighbors: int = 5, random_state: int = 42)`, `real_odds(data) -> dict[int, float]` y `correct_probability(probability, period, odds) -> np.ndarray`. Las listas de variables pasan a ser parámetros de `__init__` para que `clone` de scikit-learn las copie | Medio | M |
| 3 | Alta | Código repetido | `STACKING`, `fit_candidate`, `BASE_CANDIDATES`, `to_logit`, `out_of_fold_scores`, `StackedModel` y `fit_stacking`: 5.3 c13 y c34, y 5.4 c11 | Copias idénticas | `stacking.py` con las mismas funciones, que reciben `FeatureSets` | Medio | S |
| 4 | Alta | Código repetido | `calibration_slope`: 5.1 c19, 5.2 c15, 5.3 c15, 5.4 c11 y 6.1 c23. La llamada al porcentaje de mayor riesgo con desempate aleatorio aparece en seis variantes: `top_k_metrics` (5.1 c13 y 5.3 c15, esta con F1-score), `top_k_hits` (5.2 c15 y 5.4 c15), `class_metrics` (5.3 c15 y 5.4 c27) y la matriz de confusión (5.4 c33) | La misma regla de desempate (`np.random.default_rng(RANDOM_STATE)` creado en cada llamada y `np.lexsort`) está copiada seis veces | `metricas.py` con `top_ranked(score: np.ndarray, fraction: float, random_state: int) -> np.ndarray` (las posiciones llamadas), `top_k_metrics(target, score, fraction, include_f1: bool = True) -> dict[str, float]`, `class_metrics(target, score, fraction) -> dict[str, float]` y `calibration_slope(target, probability) -> float`. 5.1 sigue usando solo sus columnas guardadas | Bajo | S |
| 5 | Alta | Código repetido | `PROJECT_DIR`, `DATA_DIR`, `FEATURES_FILE`, lectura del JSON, `names_in` y la conversión de las financieras con `astype(float)`: 3.4 c5, 4.2 c5, 5.1 c5, 5.2 c5, 5.3 c5, 5.4 c5 y 6.1 c5. Las variables del primer semestre que quedan vacías en el periodo 1 se deducen de los datos en 5.3 c7, 5.4 c7 y 6.1 c7, mientras que 4.2 c13 las escribe a mano (`FIRST_SEMESTER_ONLY`) | Siete copias de la carga y dos formas distintas de obtener la misma lista | `datos.py` con la clase de datos `FeatureSets` (numéricas de ingreso, numéricas del primer semestre, booleanas, booleanas del primer semestre, categóricas y financieras), `load_feature_sets() -> FeatureSets` y `load_features(split: Literal["train", "test"]) -> pd.DataFrame`, que ya convierte las financieras a `float` | Bajo | S |
| 6 | Alta | Código repetido | `student_strata` y `build_folds`: 5.1 c9 y 5.3 c9 | Idénticas salvo `N_FOLDS` y `N_REPEATS`, que se toman de variables globales | `validacion.py` con `student_strata(data) -> pd.DataFrame` y `build_folds(data: pd.DataFrame, n_folds: int, n_repeats: int, random_state: int) -> pd.DataFrame` | Bajo | S |
| 7 | Media | Código repetido | `resample_students`: 5.2 c17 y 5.4 c17 son idénticas; 6.1 c25 es una variante que renumera a los estudiantes. `interval`: 5.2 c19 y 5.4 c19 son idénticas; 6.1 c27 repite el cálculo dentro de otra función. La lectura del intervalo aparece en tres versiones: 5.2 c19 (`reading`), 5.4 c21 (`np.select`) y 6.1 c27 | Tres copias de la misma lógica con textos distintos | `remuestreo.py` con `resample_students(records, rng) -> pd.DataFrame`, `percentile_interval(samples: pd.Series, confidence: float) -> tuple[float, float]` y `read_interval(low, high, labels: tuple[str, str, str]) -> str`. La variante de 6.1 se queda en su notebook (ver lo que no conviene tocar) | Bajo | S |
| 8 | Media | Código repetido | Corrección de Nadeau y Bengio: `corrected_interval` en 5.1 c19 y `corrected_standard_error` en 5.3 c25 | La misma fórmula, `(1/n + 1/(k-1)) · varianza` | `metricas.corrected_variance(values: np.ndarray, n_folds: int) -> float`; las dos funciones actuales la usan | Bajo | S |
| 9 | Media | Constantes repetidas | `RANDOM_STATE` (4.1 c7, 5.1 c7, 5.2 c7, 5.3 c7, 5.4 c7 y 6.1 c21, a mitad del notebook). `PERIOD_1` y `PERIOD_2` (3.4, 5.1, 5.2, 5.3, 5.4 y 6.1). `LOGIT_CLIP` (5 copias), `MIN_CATEGORY_N` (5), `CONFIDENCE` (4), `TOP_FRACTIONS` (4), `N_INNER_FOLDS` (4), `N_BOOTSTRAP` (3), `APPROVAL_THRESHOLD` (3), `PERIOD_FLAG` (3), `MACRO` (5.1 c7 y 6.1 c17), `REPRODUCTION_TOLERANCE` (5.4 c7 y 6.1 c7), `MAIN_METRIC` (3), y `ALGORITHMS`, `BALANCING`, `CANDIDATES`, `CLASSES`, `CLASS_FRACTION`, `BALANCE_RATIO` y `SMOTE_NEIGHBORS` (5.3 c7 y 5.4 c7). En 6.1 c21, `CLASS_FRACTION` se llama `TOP_FRACTION` | Si un valor cambia en un notebook y no en otro, los resultados dejan de ser comparables sin aviso | `constantes.py` con esos valores. `N_FOLDS` y `N_REPEATS` se quedan en cada notebook porque responden a decisiones distintas (5×10 en 5.1 y 10×3 en 5.3) | Bajo | S |
| 10 | Media | Nombres | Todo el texto de notebooks y documentos (ver el glosario en la Issue D) | El mismo algoritmo aparece como "aumento de gradiente", "potenciación de gradiente" y "Gradient Boosting", y el bosque aleatorio también como "random forest". Las métricas aparecen con nombres en español que no coinciden con los de scikit-learn | Aplicar el glosario de la Issue D solo en el texto. Los identificadores del código, como `aumento_gradiente` o `exhaustividad_10%`, no se renombran | Nulo | M |
| 11 | Media | Nombres | 5.1 (`ambos_semestres__aumento_gradiente`), 5.3 (`sin_balanceo__aumento_gradiente`), 5.4 c7 (`CURRENT_MODEL` escrito a mano) y 6.1 c21 (`WINNER` armado desde el JSON de 5.1) | El mismo modelo tiene dos identificadores y no hay nada en el código que diga que son el mismo | Una constante de equivalencia en `constantes.py` y un comentario. No se renombra ningún identificador | Nulo | S |
| 12 | Media | Documentos | `docs/decisiones_diseno_experimento_a.md`, líneas 396 y 486 | Dicen "el conjunto de prueba se usa dos veces", pero 5.4 (celda 1) habla de un "tercer uso", y 6.1 también usa la prueba (SHAP y equidad) | Corregir la cuenta y decir qué uso es descriptivo | Nulo | S |
| 13 | Media | Documentos | `docs/plan_accion_experimento_a.md`: línea 4, la fila del paso 5 (ampliación) en la tabla de pasos y la decisión 4 de la sección 5.4 | La línea 4 dice "Siguiente: paso 7", que ya está hecho. La tabla dice "25 mediciones por candidato" y ahora son 30 (sección 5.7). La decisión 4 menciona la sensibilidad sin la variable sexo, que no se hizo (la decisión 9 de la sección 5.7 la dejó como opcional) y no tiene nota | Agregar notas de actualización, sin borrar el registro histórico | Nulo | S |
| 14 | Media | Sin uso | `data/07_model_output/` | Tres archivos de la corrida de 5 grupos que ningún notebook cita: `uci_cv_ampliada_metricas.parquet`, `uci_cv_ampliada_predicciones.parquet` y `uci_prueba_finalistas_predicciones.parquet`. La carpeta `respaldo_5_grupos/` no aparece en los documentos (la decisión 2 de la sección 5.7 solo nombra `comparacion_ampliada/`). `uci_configuracion_ampliada_ganadora.json` se escribe en 5.3 c31 y nadie lo lee | Mover los tres archivos a `respaldo_5_grupos/` y documentar la carpeta. El JSON se conserva como registro. `data/` está fuera de git, así que el cambio es solo local | Nulo | S |
| 15 | Media | Pruebas | `tests/` | Solo existe `tests/test_mock.py` (histórico: archivo de la plantilla ya borrado en `40cffba`). La integración continua corre pytest sin acceso a `data/` | Ver "Pruebas que faltan", más abajo | Nulo | M |
| 16 | Media | Estructura | `pyproject.toml` (`[tool.uv] package = false`) | Los notebooks no pueden importar código de `src/` | Cambiar a `package = true` y agregar `[tool.hatch.build.targets.wheel] packages = ["src/desercion"]`, para importar con `from desercion.experimento_a import ...` en la primera celda. **Advertencia:** cambiar `pyproject.toml` puede modificar `uv.lock`, y `uv.lock` solo cambia con el acuerdo explícito del autor. La Issue A incluye ese control | Bajo | S |
| 17 | Baja | Sin uso | 5.4 c7, 5.4 c11 y 3.1 c8 | En 5.4 c7, `N_FOLDS` y `N_REPEATS` se definen y no se usan. En 5.4 c11 quedó un `print("Candidatos listos")` a mitad de la celda, copiado de 5.3. 3.1 c8 es una celda vacía | Borrarlos | Nulo | S |
| 18 | Baja | Coherencia | 5.4 (celdas 34 y 36), 6.1 c17, 5.2 c5 y c7, y 6.1 c23 | 5.4 tiene dos secciones con el número 17. 6.1 c17 cita "la celda 15", una referencia que se rompe si cambian las celdas. 5.2 lee las listas con comprensiones en lugar de `names_in`. La explicación de `calibration_slope` en 6.1 es distinta a la de las demás copias | Numerar bien las secciones, citar secciones en lugar de celdas y unificar el texto (queda resuelto con las Issues B y C) | Nulo | S |
| 19 | Baja | Código repetido | `riley_max_parameters`: 3.4 c26 y 4.2 c19 | Copias idénticas | `metricas.riley_max_parameters(...)` (opcional) | Nulo | S |
| 20 | Baja | Restos de la plantilla | `pyproject.toml`, `.code_quality/ruff.toml`, `notebooks/README.md`, `src/README.md`, `src/` y `conf/` (subpaquetes vacíos), `conf/config.yml` (vacío), `models/` (vacío), `src/tmp_mock.py` y `tests/test_mock.py` (históricos: archivos de la plantilla ya borrados en `40cffba`) | `pyproject.toml` conserva el nombre, la descripción, el autor y las direcciones de la plantilla. En `ruff.toml`, `target-version = "py310"`, pero el proyecto pide Python 3.12 o superior. `notebooks/README.md` describe una convención de nombres que no se usa. Los modelos se guardan en `data/06_models`, no en `models/` | Limpiar al final. Cambiar `target-version` puede activar reglas nuevas de ruff | Bajo | S |

## Propuesta de Issues de limpieza

Se aplican en este orden, cada una en su propia rama y su propio Pull Request.

**Verificación común.** Antes de la Issue B se copian `data/06_models` y `data/07_model_output` a `data/referencia_revision/`. Después de cada Issue se comparan los archivos recalculados con esa copia: las tablas con `pd.testing.assert_frame_equal(..., check_exact=False, rtol=0, atol=1e-9)` y los JSON exactamente. Los notebooks guardan resultados en caché (si el archivo existe, lo leen en lugar de calcularlo), así que, para comprobar el código nuevo, se recalcula en archivos temporales y no sobre la caché. En todas las Issues deben pasar `pre-commit run --all-files`, `uv run mypy` y `uv run pytest`, y todas las librerías de cada notebook deben quedar en su primera celda de código.

### Issue A. Preparación (hallazgo 16)

- Crear el paquete `src/desercion/experimento_a/` con `__init__.py` y hacerlo instalable desde `pyproject.toml`.
- **Control de `uv.lock`:** después de `uv sync`, correr `git diff --stat uv.lock`. Si `uv.lock` cambió, mostrar la diferencia y **pedir la aprobación explícita del autor antes de guardarlo**. Si no la da, revertirlo con `git checkout uv.lock` y buscar otra forma (por ejemplo, `pythonpath` en la configuración de Jupyter).
- Crear la copia de referencia `data/referencia_revision/` y la prueba `tests/test_reproducibilidad.py`. Esa prueba compara los archivos recalculados contra la referencia y se salta si no existe `data/`, porque la integración continua no tiene los datos.
- **Cómo se verifica:** `uv run python -c "import desercion"`; pytest pasa (la prueba de reproducibilidad se salta en la integración continua); la referencia es idéntica a `data/07_model_output` (`diff -r`). No se toca ningún notebook.

### Issue B. Funciones simples (hallazgos 4 a 9 y 19)

- Crear `constantes.py`, `datos.py`, `metricas.py`, `remuestreo.py` y `validacion.py` con sus pruebas unitarias, y reemplazar las copias en 3.4, 4.2, 5.1, 5.2, 5.3, 5.4 y 6.1.
- **Cómo se verifica:**
    - `FeatureSets` coincide con las listas que 4.2 c13 escribe a mano.
    - Se recalculan en archivos temporales y deben salir idénticos a la referencia: las estimaciones puntuales y los 2.000 remuestreos de 5.2 (`uci_prueba_remuestreo.parquet`), 5.4 (`uci_prueba_finalistas_remuestreo.parquet`) y 6.1 (`uci_equidad_cv_remuestreo.parquet` y `uci_equidad_prueba_remuestreo.parquet`), además de `uci_tabla_resumen_por_clase.parquet` y `uci_regla_aprobacion_10_grupos.parquet`.
    - `build_folds(n_folds=10, n_repeats=3)` reproduce exactamente las columnas `repeticion`, `grupo` y `student_id` de `uci_cv_ampliada_10_grupos_predicciones.parquet`.
    - Las pendientes de calibración y las tablas resumen de 5.1 y 5.3, calculadas desde las predicciones guardadas, son idénticas.

**Resultado (Issue B, cerrada el 8 de noviembre de 2026).** Cada función se verificó contra la copia que reemplaza, y los resultados guardados en `data/06_models` y `data/07_model_output` siguen idénticos a `data/referencia_revision/`. Las decisiones se refieren a `docs/plan_accion_experimento_a.md`.

| Módulo | Función o constante | Qué hace | Decisión que implementa | Notebooks que la usan |
| --- | --- | --- | --- | --- |
| `constantes.py` | `RANDOM_STATE`, `PERIOD_1`, `PERIOD_2`, `MAIN_METRIC`, `TOP_FRACTIONS`, `CLASS_FRACTION`, `N_BOOTSTRAP`, `CONFIDENCE` y las demás | Guarda en un solo lugar los valores fijos del diseño: semilla, momentos, fracciones de llamadas, remuestreos y candidatos | La que cita cada constante en su comentario (por ejemplo, sección 5.2, decisión 5) | 3.4, 4.2, 5.1, 5.2, 5.3, 5.4 y 6.1 |
| `datos.py` | `PROJECT_DIR`, `DATA_DIR` y `FEATURES_FILE` | Ubica la carpeta del proyecto, los datos y la configuración de variables | — | Las 7 |
| `datos.py` | `read_features_config` y `names_in` | Lee la configuración de variables y devuelve los nombres de una sección, en su orden | Sección 4 (configuración de variables en `conf/data_preparation/experimento_a_features.json`) | 4.2 |
| `datos.py` | `FeatureSets`, `load_feature_sets` y `BOOLEAN_FIRST_SEMESTER` | Arma los grupos de variables del modelo (ingreso, primer semestre, sí o no, categóricas y financieras) y comprueba la lista de booleanas del primer semestre | Sección 4, decisiones 1 a 3 | 3.4, 4.2, 5.1, 5.2, 5.3, 5.4 y 6.1 |
| `datos.py` | `load_features` | Lee la base de entrenamiento o de prueba y pasa las financieras de sí o no a 0 y 1 | Sección 4, decisión 1 | 5.1, 5.2, 5.3, 5.4 y 6.1 |
| `validacion.py` | `student_strata` | Resume cada estudiante en un estrato: si deserta en el periodo 1, en el periodo 2 o no deserta | Sección 5.2, decisión 1 | 5.1 y 5.3 |
| `validacion.py` | `build_folds` | Reparte a los estudiantes en grupos de medición, con una semilla distinta por repetición | Sección 5.2, decisión 1 (5 grupos y 10 repeticiones) y sección 5.7, decisión 1 (10 grupos y 3 repeticiones) | 5.1 y 5.3 |
| `metricas.py` | `top_ranked` | Elige a quién llamar: la fracción con mayor riesgo, con empates ordenados al azar con semilla fija | Sección 5.2, decisión 5 | 5.2 y 5.4 (y 5.1 y 5.3 a través de las dos siguientes) |
| `metricas.py` | `top_k_metrics` | Cuenta los desertores encontrados y calcula Precision, Recall y F1-score al llamar a esa fracción | Sección 5.2, decisión 5, y sección 5.5, decisión 8 | 5.1 y 5.3 |
| `metricas.py` | `class_metrics` | Precision, Recall y F1-score de desertores y no desertores al llamar al 10 % | Sección 5.7, decisión 3 | 5.3 y 5.4 |
| `metricas.py` | `calibration_slope` | Mide si los porcentajes de riesgo son demasiado extremos (1 es ideal) | Sección 5.2, decisión 3; sección 5.3, decisión 4; sección 5.5, decisión 8 | 5.1, 5.2, 5.3, 5.4 y 6.1 |
| `metricas.py` | `corrected_variance` | Varianza del promedio de la validación cruzada, corregida porque las partes de entrenamiento se solapan (Nadeau y Bengio, 2003) | Sección 5.2, decisión 2, y sección 5.5, decisión 9 | 5.1 y 5.3 |
| `metricas.py` | `riley_max_parameters` | Cuántos parámetros puede estimar el modelo sin sobreajustarse (Riley y colaboradores, 2020) | Sección 4, decisión 4 | 3.4 y 4.2 |
| `remuestreo.py` | `resample_students` | Arma una prueba alternativa (remuestreo bootstrap) sorteando estudiantes con reemplazo, con sus dos semestres juntos | Sección 5.3, decisión 2, y sección 5.6, decisión 5 | 5.2 y 5.4 |
| `remuestreo.py` | `percentile_interval` | Intervalo del 95 % con los percentiles de las 2.000 pruebas alternativas | Sección 5.3, decisión 2 | 5.2, 5.4 y 6.1 |
| `remuestreo.py` | `read_interval` | Traduce un intervalo de diferencia a una lectura: por encima de cero, por debajo o incluye el cero | Sección 5.3, decisión 3 | 5.2, 5.4 y 6.1 |

**Pruebas.** `tests/test_experimento_a.py` tiene tres pruebas clave que corren sin datos: el desempate al 10 % (`top_ranked`), la varianza corregida (`corrected_variance`) y que `BOOLEAN_FIRST_SEMESTER` esté en las booleanas de la configuración.

**Lo que se queda en los notebooks, a propósito:** `flag_top` y `resample_students` de 6.1, `most_common_parameters` de 5.1 y 5.3, el preprocesador de 4.2 y el código de las Issues C (modelos, balanceo y stacking) y D (textos).

**Hallazgo 18 (lo que quedó resuelto en esta Issue).**

- 5.2 ya no arma las listas de variables con comprensiones; usa `load_feature_sets`, como los demás (hallazgo 5).
- La explicación de `calibration_slope` es una sola, en `metricas.py`, en lugar de las dos redacciones de antes (hallazgo 4).
- La lectura de los intervalos, antes escrita de tres formas (5.2, 5.4 y 6.1), es ahora una sola función, `read_interval` (hallazgo 7).
- Quedan para la Issue D la doble sección 17 de 5.4 y la referencia a "la celda 15" en 6.1 c17.

### Issue C. Procedimiento de modelos (hallazgos 1 a 3)

- Crear `modelos.py`, `balanceo.py` y `stacking.py` con sus pruebas, y reemplazar las copias en 5.1, 5.2, 5.3 y 5.4.
- **Cómo se verifica:**
    - Se reentrenan los escenarios A y B de 5.2 en una carpeta temporal, sin sobrescribir `data/06_models`. Las predicciones deben ser iguales a `uci_prueba_predicciones.parquet` (diferencia máxima menor que 1e-9) y las perillas elegidas, las mismas.
    - Se recalcula la repetición 0, grupo 0, de los 12 candidatos y del stacking, y se compara con los archivos de `comparacion_ampliada_10_grupos/`.
    - Se recalcula la etapa 1 de 5.1 en un grupo y se compara con `uci_cv_etapa1_metricas.parquet`.
    - Siguen pasando los controles que ya existen: 5.4 c13 (el modelo guardado reproduce las predicciones de 5.2) y 6.1 c7 (los dos modelos reproducen 5.2).
    - Para la columna de cada candidato reentrenado en `uci_prueba_modelos_predicciones.parquet`, se recalculan al menos los candidatos rápidos y se comparan.

**Resultado (Issue C, cerrada el 9 de noviembre de 2026).** El procedimiento de modelos, el balanceo y el stacking están ahora en el paquete, en una sola versión. Cada pieza se verificó contra la copia que reemplaza, y los resultados guardados en `data/06_models` y `data/07_model_output` siguen idénticos a `data/referencia_revision/`. Las secciones y decisiones citadas se refieren a `docs/plan_accion_experimento_a.md`; las celdas se cuentan desde 1.

| Módulo | Función o constante | Qué hace | Decisión que implementa | De dónde salió | Notebooks que la usan |
| --- | --- | --- | --- | --- | --- |
| `balanceo.py` | `PeriodSMOTENC` | Crea desertores sintéticos con SMOTENC por separado en cada momento, solo en la parte de entrenamiento; en el periodo 1 las variables del primer semestre quedan vacías | Sección 5.5, decisión 3 | 5.3 c11 y 5.4 c9 | 5.3 c11 (comprobación del balanceo) y, a través de `build_model`, los candidatos con balanceo |
| `balanceo.py` | `real_odds` y `correct_probability` | Corrigen por momento las probabilidades de los candidatos balanceados con la proporción real de desertores del entrenamiento (Saerens y colaboradores, 2002) | Sección 5.5, decisión 4 | 5.3 c15 y 5.4 c11 | 5.3 c17 (`run_fold`) y 5.4 c13 |
| `modelos.py` | `PARAMETER_GRIDS` | Cuadrícula de perillas de cada algoritmo | Sección 5.5, decisión 5 (las de la regresión logística y Gradient Boosting son las de la sección 5.2, decisión 4) | 5.1 c7, 5.2 c7, 5.3 c7 y 5.4 c7 | 5.1, 5.2, 5.3 y 5.4, a través de `build_model` |
| `modelos.py` | `IMPUTED_ALGORITHMS` | Algoritmos que no aceptan vacíos: la regresión logística y la red neuronal | Sección 4, decisión 3, y sección 5.5, decisión 6 | 5.1 c11, 5.3 c13 y 5.4 c11 (la línea `impute = ...`) | 5.1, 5.3 y 5.4, a través de `build_model` |
| `modelos.py` | `build_preprocessor` | Escala las numéricas, codifica las categóricas, agrupa los programas pequeños y, si se pide, llena con cero los vacíos del primer semestre | Sección 5.5, decisión 6; sección 4, decisión 3; sección 5.2, decisión 6 | 5.1 c11, 5.2 c9, 5.3 c13 y 5.4 c11 | 5.1, 5.2, 5.3 y 5.4, a través de `build_model` |
| `modelos.py` | `build_classifier` | Cada algoritmo con sus perillas fijas | Sección 5.5, decisiones 2 y 5 | 5.3 c13 y 5.4 c11 (5.1 c11 lo elegía dentro de `build_model`) | 5.1, 5.2, 5.3 y 5.4, a través de `build_model` |
| `modelos.py` | `period_2_average_precision` | Average Precision solo en los registros del periodo 2, la métrica con la que se eligen las perillas | "Métricas acordadas" y sección 5.5, decisión 5 | 5.1 c11, 5.2 c9, 5.3 c13 y 5.4 c11 | 5.1, 5.2, 5.3 y 5.4, a través de `build_model` |
| `modelos.py` | `build_model` | Búsqueda de perillas con validación interna de 3 grupos por estudiante; con balanceo, SMOTENC va primero | Sección 5.2, decisión 4, y sección 5.5, decisiones 3 y 5 | 5.1 c11, 5.2 c9, 5.3 c13 y 5.4 c11 | 5.1 c13 y c27, 5.2 c11, 5.3 c13 y 5.4 c11; también `fit_base` |
| `stacking.py` | `BASE_CANDIDATES` | Los seis algoritmos, todos sin balanceo | Sección 5.6, decisión 1 | 5.3 c34 y 5.4 c11 | 5.3 c34 (lista impresa) y las funciones del stacking |
| `stacking.py` | `fit_base` | Entrena un modelo base con su búsqueda de perillas | Sección 5.6, decisión 1 | `fit_candidate` de 5.3 c13 y 5.4 c11, para los candidatos sin balanceo | 5.3 y 5.4, a través de `fit_stacking` |
| `stacking.py` | `to_logit` | Pasa las probabilidades de los modelos base a escala logit, con un recorte para evitar infinitos | Sección 5.6, decisión 1 | 5.3 c34 y 5.4 c11 | 5.3 y 5.4, a través de `fit_stacking` |
| `stacking.py` | `out_of_fold_scores` | Predice cada registro con modelos base que no vieron a su estudiante: 3 grupos por estudiante | Sección 5.6, decisión 2 | 5.3 c34 y 5.4 c11 | 5.3 y 5.4, a través de `fit_stacking` |
| `stacking.py` | `StackedModel` | Modelos base entrenados con toda la parte de entrenamiento más el modelo jefe; guarda un peso del jefe por modelo base | Sección 5.6, decisiones 2 y 3 | 5.3 c34 y 5.4 c11 | 5.3 y 5.4, a través de `fit_stacking` |
| `stacking.py` | `fit_stacking` | Entrena al jefe con las predicciones fuera de muestra y después reentrena los modelos base con toda la parte de entrenamiento | Sección 5.6, decisiones 1 y 2 | 5.3 c34 y 5.4 c11 | 5.3 c13 y 5.4 c11 (a través de `fit_candidate`) |

**Pruebas.** `tests/test_experimento_a.py` suma tres pruebas que corren sin datos, con 46 estudiantes sintéticos: el balanceo por momento (registros reales intactos, periodo 1 sin variables del primer semestre, proporción 0,25, `clone` y corrección neutra), `build_model` (orden de los bloques del preprocesador, vacíos conservados o llenados con cero, cuadrícula y tipo de pipeline) y el stacking (sin fugas de estudiantes en las predicciones fuera de muestra, logit recortado y un peso del jefe por modelo base, con modelos base de prueba que no se entrenan).

**Lo que se queda en los notebooks, a propósito:**

- `run_configuration` (5.1 c13): es la validación cruzada de 5 grupos y 10 repeticiones de la selección de modelos, con el formato de resultados propio de 5.1.
- `run_fold` y `run_repetition` (5.3 c17): son la medición de la comparación ampliada y su guardado por repetición en `comparacion_ampliada_10_grupos/`, que solo usa 5.3.
- `most_common_parameters` (5.1 c29 y 5.3 c31): resume las tablas de resultados de cada notebook, que tienen columnas distintas.
- `fit_candidate` (5.3 c13 y 5.4 c11): solo traduce el nombre de un candidato a `build_model` o `fit_stacking`, en cuatro líneas.

**Verificación.** Un commit por hallazgo. Cada hallazgo se comparó con la línea base tomada antes de la Issue C: la ejecución de 3.4, 4.2, 5.1, 5.2, 5.3, 5.4 y 6.1 y el sha256 de los 237 archivos de `data/06_models` y `data/07_model_output`.

- **Hallazgo 2, `balanceo.py` (34e216e):** `fit_resample` idéntico al anterior (844 y 758 registros creados); corrección de probabilidades idéntica en 5.004 valores; `run_fold` sin caché en 5.3 y el candidato reentrenado en 5.4, con diferencia 0,0.
- **Hallazgo 1, `modelos.py` (9fc8dff y 0d739cf):** los 30 modelos sin entrenar coinciden con los del código anterior en pasos, parámetros, cuadrícula, validación interna y métrica. Los escenarios A y B de 5.2, reentrenados en una carpeta temporal, son idénticos byte a byte a los `.joblib` de la referencia, con las mismas perillas. Sin caché, en la repetición 0, grupo 0, las 6 configuraciones de las etapas 1 y 2 de 5.1 y los 12 candidatos de 5.3 dan diferencia 0,0 en métricas, perillas y predicciones; los 8 candidatos rápidos de 5.4, reentrenados con todo el entrenamiento, también.
- **Hallazgo 3, `stacking.py` (c4389e9):** la comparación directa en la parte de entrenamiento de la repetición 0, grupo 0, da diferencia 0,0 en las predicciones fuera de muestra, el logit, los pesos y el intercepto del jefe y las probabilidades del grupo de medición; `run_fold("stacking")` sin caché coincide con lo guardado en las 24 métricas, las 294 predicciones y los seis pesos del jefe, con diferencia 0,0.
- **Cada notebook editado se volvió a ejecutar con la versión de su commit, y 6.1 al cierre:** las salidas de 5.1, 5.2, 5.3, 5.4 y 6.1 son idénticas a la línea base, salvo las líneas de tiempo impresas; 5.4 c13 y 6.1 c7 siguen confirmando que los modelos guardados reproducen 5.2 (diferencia 0,0); el manifiesto de los 237 archivos es idéntico; pytest pasa con 244 pruebas y `pre-commit` (ruff, mypy y nbstripout) pasa en todos los archivos.

### Issue D. Textos y documentos (glosario, hallazgos 11 a 14, 17 y 18)

**Glosario.** Reemplaza al hallazgo 10 y vale para todo el texto del proyecto: celdas de texto, textos impresos por el código y `docs/`. Los identificadores del código y las columnas guardadas no se renombran.

| Uso | Nombre que se usa | Primera mención en cada documento o notebook |
| --- | --- | --- |
| Algoritmo (`aumento_gradiente`) | Gradient Boosting | — |
| Algoritmo (`xgboost`) | XGBoost | — |
| Algoritmo (`bosque_aleatorio`) | Random Forest | — |
| Algoritmo (`regresion_logistica`) | regresión logística | — |
| Algoritmo (`arbol_decision`) | árbol de decisión | — |
| Algoritmo (`red_neuronal`) | red neuronal | — |
| Métrica (`exhaustividad_*`) | Recall | Recall (de los desertores, qué proporción se encuentra) |
| Métrica (`precision_*`) | Precision | Precision (de los estudiantes llamados, qué proporción deserta) |
| Métrica (`f1_*`) | F1-score | F1-score (media armónica de Precision y Recall) |
| Métrica (`area_roc`) | ROC AUC | ROC AUC (área bajo la curva ROC) |
| Métrica (`area_precision_exhaustividad`) | Average Precision | Average Precision (área bajo la curva de Precision y Recall; `average_precision_score` en scikit-learn) |

Donde el texto dice "métrica principal" refiriéndose a Average Precision, se escribe "Average Precision", para que la Issue F pueda usar "métrica principal" sin ambigüedad. Donde "precisión" se usa con su sentido general, y no como la métrica, se deja igual: hay que revisarlo a mano en 3.3, 4.2 y `decisiones_paso_3_3_analisis_multivariable.md`.

**Dónde aparecen hoy los nombres que se reemplazan.** Conteo de apariciones en celdas de texto y documentos; el sufijo "c" indica apariciones en textos impresos o comentarios del código.

| Archivo | aumento de gradiente | potenciación de gradiente | Gradient Boosting | bosque aleatorio / random forest | exhaustividad | precisión | área bajo la curva de precisión y exhaustividad | métrica principal | área ROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `1_entendimiento_problema.ipynb` | | | | | 1 | 1 | | 1 | |
| `3_1_analisis_univariable.ipynb` | | | | | 1 | 1 | | 1 | |
| `3_3_analisis_multivariable.ipynb` | | | | | | 3 + 1c | | | |
| `3_4_exploracion_objetivo_semestral.ipynb` | | | | | 5 + 2c | 5 + 2c | 3 | 1 | 1 + 1c |
| `4_2_ingenieria_variables.ipynb` | | | | | | 1 | | | |
| `5_1_seleccion_modelos.ipynb` | 17 + 2c | | | | 3 + 7c | 5 + 1c | 2 | 8 + 4c | 3 |
| `5_2_evaluacion_final.ipynb` | 1 + 1c | | | | | | | 8 + 1c | 2 + 3c |
| `5_3_comparacion_ampliada.ipynb` | 4 | | 14 | 8 / 1 | 7 + 6c | 6 + 2c | 2 | 6 + 1c | 3 |
| `5_4_evaluacion_finalistas.ipynb` | 2 | | 5 | | 8 + 7c | 5 + 5c | | 11 + 1c | 10 + 1c |
| `6_1_interpretacion.ipynb` | 1 | | | | 1 + 3c | | | 1 | 1 |
| `docs/decisiones_diseno_experimento_a.md` | 16 | 1 | 3 | 7 | 5 | 5 | 1 | 10 | 4 |
| `docs/plan_accion_experimento_a.md` | 13 | 2 | | 5 | 7 | 8 | 1 | 13 | 6 |
| `docs/plan_alineacion_exploracion_experimento_a.md` | | | | | 2 | 2 | 2 | 1 | 1 |
| `docs/decisiones_paso_3_3_analisis_multivariable.md` | | | | | | 1 | | | |

Sin apariciones: `2_exploracion_inicial.ipynb`, `3_2_analisis_bivariable.ipynb`, `4_1_base_persona_periodo.ipynb`, `docs/codebook_uci_dropout.md` y `README.md`.

**Además:**

- Equivalencia de identificadores del mismo modelo (hallazgo 11).
- Cuenta de usos del conjunto de prueba (hallazgo 12).
- Notas de actualización en el plan (hallazgo 13).
- Archivos de 5 grupos y carpeta de respaldo (hallazgo 14).
- Variables sin uso y celda vacía (hallazgo 17).
- Numeración de secciones y referencias a celdas (hallazgo 18).

**Cómo se verifica:** el código que calcula no cambia. Se comprueba con `git diff`: solo cambian celdas de texto, cadenas impresas, comentarios y `docs/`, más las tres líneas del hallazgo 17. Se vuelven a ejecutar los notebooks tocados con la caché, y los archivos de `data/07_model_output` deben ser idénticos a la referencia.

**Resultado (Issue D, cerrada el 10 de noviembre de 2026).** El texto de los notebooks de modelos e interpretación usa el glosario, y los documentos de decisiones registran los usos del conjunto de prueba, el estado del plan y los archivos de 5 grupos. Ningún cálculo cambió: los resultados guardados en `data/06_models` y `data/07_model_output` siguen idénticos a `data/referencia_revision/`.

| Commit | Qué cambia |
| --- | --- |
| `84d2747` | Hallazgos 17 y 18: se borran la celda vacía 3.1 c8, `N_FOLDS` y `N_REPEATS` de 5.4 c7 y el `print` sobrante de 5.4 c11; la segunda sección 17 de 5.4 pasa a ser la 18 y pierde una marca de código suelta; 6.1 c17 cita "la sección 7" en lugar de "la celda 15" |
| `681c8bc`, `c9f8dd1`, `7e6b36a`, `b8693c6` y `7a023bb` | Glosario en 5.1, 5.2, 5.3, 5.4 y 6.1: celdas de texto, cadenas impresas, comentarios y un docstring (5.1 c27). La primera mención de cada métrica lleva su explicación corta. Donde se nombra su papel, Average Precision aparece como "métrica de selección" (5.1 c1 y c12), para distinguirla de la métrica de presentación de la Issue F |
| `d1c9ea8` | Hallazgo 18: 5.4 c8 y c10 dicen dónde está el código en el paquete (`balanceo.py`, `modelos.py` y `stacking.py`); se quitan marcas de bloque de código sueltas en 5.3 (c32, c39 y c40) y en 5.4 c37, que hacía que las referencias se mostraran como código |
| `5e350f2` | Hallazgo 11: comentario de equivalencia de identificadores junto a `CURRENT_MODEL` (5.4 c7) y `WINNER` (6.1 c21) |
| `ce6b6a5` | Nota de equivalencias del glosario en `decisiones_diseno_experimento_a.md` y `plan_accion_experimento_a.md`; hallazgos 12 (usos del conjunto de prueba: una evaluación confirmatoria, dos descriptivas y la interpretación), 13 (notas de actualización en el plan y en la pregunta 3 de la agenda) y 14 (nota sobre los archivos de 5 grupos y `respaldo_5_grupos/`) |

**Alcance simplificado.**

- El glosario se aplicó solo a 5.1, 5.2, 5.3, 5.4 y 6.1, los notebooks que presentan resultados. Los notebooks 1 a 4.2 (exploración e ingeniería de variables) y los demás documentos de `docs/` conservan los nombres originales; los dos documentos de decisiones llevan al inicio una nota de equivalencias. No se hizo la revisión a mano de "precisión" en 3.3 y 4.2.
- Hallazgo 11: un comentario, sin constante nueva en `constantes.py`.
- Hallazgo 14: una nota en la sección 5.7 del plan; no se movió ningún archivo de `data/`.

**Lo protegido.** No se renombró ningún identificador ni columna guardada: `aumento_gradiente`, `sin_balanceo__aumento_gradiente`, `ambos_semestres__aumento_gradiente`, `area_precision_exhaustividad`, `area_roc`, `exhaustividad_10%`, `metrica_principal`, `desertores__exhaustividad` y las columnas `exhaustividad_*` y `area_roc_*` de los archivos de equidad. Tampoco se cambiaron los textos guardados en archivos, como las razones de `uci_configuracion_ganadora.json` (5.1 c21, con un comentario que lo explica). Solo se cambiaron textos que se muestran y no se guardan, como las etiquetas de fila de 5.2 c19 y el título impreso de 5.4 c31.

**Verificación.** Un commit por notebook o por hallazgo, cada uno con una propuesta revisada antes de editar. No cambió ningún archivo `.py`.

- Antes de editar: inventario de los términos en celdas de texto, comentarios y cadenas, con el papel de cada cadena en el código (clave, subíndice, comparación o impresión).
- Después de editar:
    - Verificador de solo texto contra el commit anterior: compara el código sin las cadenas, y ninguna celda de código cambió de estructura. En 6.1, que no tiene ids de celda, las celdas se emparejaron por posición. El borrado de 3.1 c8 se verificó antes del commit, porque nbstripout renumera los ids de las celdas siguientes.
    - Inventario de nuevo y pre-commit.
    - Ejecución del notebook hacia una carpeta temporal, comparada con una línea base: la del 9 de noviembre (sobre `d308e3a`) para el bloque 1 y 5.1, y la del 10 de noviembre (sobre `681c8bc`) para los demás. En las dos, el manifiesto era idéntico a `data/referencia_revision/`.
- Salidas: solo las diferencias esperadas: dos líneas impresas de 5.1 c21, el `print` quitado de 5.4 c11, las etiquetas de 5.2 c19, el título de 5.4 c31 y líneas de tiempo. 5.4 c13 y 6.1 c7 siguen confirmando que los modelos guardados reproducen 5.2.
- Manifiesto: el sha256 de los 237 archivos de `data/06_models` y `data/07_model_output` es idéntico en cada paso.
- Commits sin ejecución: los de `docs/` se revisaron con `git diff` y pre-commit; el de comentarios (`5e350f2`), con el verificador ("solo comentarios", sin cadenas cambiadas) y pre-commit.
- Los scripts de verificación se usaron fuera del repositorio y no forman parte de él.

### Issue E. Restos de la plantilla (hallazgo 20)

- Metadatos de `pyproject.toml`, `target-version` de ruff, `notebooks/README.md`, `src/README.md`, subpaquetes y carpetas vacíos, `conf/config.yml` y, cuando ya existan pruebas reales, `src/tmp_mock.py` y `tests/test_mock.py` (históricos: archivos de la plantilla ya borrados en `40cffba`).
- **markdownlint:** decidir si se adopta markdownlint en pre-commit para todo `docs/`, con una configuración común. Hoy solo lo aplica la extensión de VS Code, y los documentos existentes pueden tener advertencias parecidas a las que se corrigieron en este informe.
- **Cómo se verifica:** pre-commit, mypy y pytest pasan. Si cambia `target-version`, `ruff check` sin `--fix` debe dar cero hallazgos; si da alguno, se revisa antes de corregirlo. Si `pyproject.toml` cambia, se aplica el mismo control de `uv.lock` de la Issue A. No se ejecuta ningún notebook porque no cambia ningún cálculo.

**Resultado (Issue E, cerrada el 11 de noviembre de 2026).** El repositorio ya no muestra los restos visibles de la plantilla.

| Commit | Qué cambia |
| --- | --- |
| `40cffba` | `pyproject.toml`: descripción, autor y dirección del repositorio propios, sin la dirección de documentación de la plantilla ni las líneas `#` sueltas. Se quitan `src/tmp_mock.py` y `tests/test_mock.py`. `README.md`, `notebooks/README.md` y `src/README.md` describen el proyecto y su estructura real |

**Alcance simplificado.**

- El nombre del proyecto en `pyproject.toml` (`template-data-science-container`) queda pendiente. Cambiarlo modifica la entrada del proyecto en `uv.lock` y requiere su propia verificación.
- Quedan fuera `target-version` de ruff, markdownlint en pre-commit, las carpetas y subpaquetes vacíos de la plantilla y `.cruft.json`, que se conserva como registro de origen.
- No se agrega licencia.

**Verificación.** `uv lock --check` pasa y `uv.lock` es idéntico byte a byte al anterior; `import desercion` funciona; pytest pasa con 243 pruebas (una menos, la de `test_mock.py`), y pre-commit pasa en todos los archivos. Ningún notebook ni archivo de `data/` cambió.

### Issue F. Recall al 10 % como métrica principal de presentación

**Contexto.** En la asesoría del 7 de noviembre de 2026, la directora pidió presentar como métrica principal el Recall de los desertores al llamar al 10 % de mayor riesgo, y dejar Average Precision como propuesta metodológica del estudio. **La selección del modelo no cambia:** se hizo con Average Precision, según la regla fijada antes de correr, y así se declara.

- Se reordenan tablas y textos de 5.1 a 6.1 para mostrar primero el Recall al 10 %. Se hace después de la limpieza del código.
- Ya existen en el código: `exhaustividad_10%` (5.1 y 5.3), `validacion__desertores__exhaustividad` y `entrenamiento__desertores__exhaustividad` (5.3 y 5.4), `desertores__exhaustividad` en la prueba (5.4) y la exhaustividad por sexo (6.1).
- Donde falta el intervalo del Recall, se agregan columnas nuevas sin cambiar las existentes. En 5.2 y 5.4, el remuestreo guarda los desertores encontrados, no el Recall, y el Recall no se puede deducir de forma exacta porque el número de desertores cambia en cada remuestreo. El generador aleatorio solo se usa al sortear estudiantes, así que agregar una columna no cambia la secuencia aleatoria.
- Se registra la asesoría en `docs/plan_accion_experimento_a.md` y en `docs/decisiones_diseno_experimento_a.md`.
- **Cómo se verifica:**
    - `uci_configuracion_ganadora.json`, `uci_configuracion_ampliada_ganadora.json` y `uci_finalistas_prueba.json` quedan idénticos: el ganador y los finalistas no cambian.
    - Todas las columnas que ya existían en los archivos de `data/07_model_output` son idénticas a la referencia; solo aparecen columnas nuevas.
    - Las columnas nuevas de Recall coinciden con los desertores encontrados divididos por el total de desertores en la estimación puntual.

**Resultado (Issue F, cerrada el 11 de noviembre de 2026).** Los notebooks 5.1 a 5.4 presentan primero el Recall al 10 % de los desertores, con su intervalo o su error estándar, y Average Precision sigue siendo la métrica de selección. El ganador y los finalistas no cambiaron. Las únicas columnas nuevas en `data/07_model_output` son las del Recall en los dos remuestreos de la prueba, y `data/referencia_revision/` se actualizó con ellas.

| Commit | Qué cambia |
| --- | --- |
| `b7a806e` | 5.2 c15: `all_statistics` agrega al final `exhaustividad_10%_modelo_A` y `exhaustividad_10%_tasa_aprobacion` (casos al 10 % entre los desertores del periodo 2), guardadas en `uci_prueba_remuestreo.parquet` |
| `bc84d2e` | 5.4 c15: `statistics` agrega al final `exhaustividad_10%__{finalista}` para los cinco finalistas, guardadas en `uci_prueba_finalistas_remuestreo.parquet` |
| `7cf3e6a` | Presentación en 5.2: c19 muestra primero el Recall del escenario A y de la tasa de aprobación, y su diferencia con intervalo; c1, c14, c18, c20 y c37 empiezan por el Recall; c8 acorta la explicación de Average Precision |
| `4b16144` | Presentación en 5.4: c19 muestra primero el Recall de los finalistas y su diferencia frente al ganador; la tabla de desertores (c29) pone el Recall primero; c1, c14, c18, c28, c36 y c37 |
| `ab3ad00` | Presentación en 5.1: Recall con error estándar corregido en c15, c17 y c25, con la regla de aprobación y una comparación en pares descriptiva; c1, c16, c18, c24, c26 y c30 |
| `75cb6ad` | Presentación en 5.3: `summarize` pone primero el Recall y su error estándar; c25 mide la regla de aprobación en los mismos 30 grupos y la compara con el modelo de 5.1 y 5.2; c1, c3, c24, c32, c39 y c40 |
| `29d8324` | Sección 5.8 del plan de acción y notas en "Métricas acordadas" y en el estado; nota en la pregunta 2 de la agenda y fechas de revisión en el documento de decisiones |

**Decisiones.**

- El Recall al 10 % se mide en el periodo 2, como Average Precision, y solo al 10 %.
- Hay columnas nuevas solo en los remuestreos de 5.2 y 5.4, al final, para no mover las existentes. Las diferencias del Recall y su error estándar en la validación cruzada se calculan al presentar, con las columnas ya guardadas, y no se guardan.
- Las celdas de decisión siguen con Average Precision: las comparaciones en pares de 5.1 y 5.2, la regla del error estándar, el ganador y los finalistas. `metrica_principal` se aclara como Average Precision, sin renombrarla.
- Las comparaciones del Recall son descriptivas. En 5.3 se comparan con el modelo vigente de 5.1 y 5.2, porque la tabla resumen (c25) va antes de la regla (c27).
- 6.1 no cambia: ya presenta el Recall por sexo con intervalo.

**Resultados.** Con el Recall al 10 %, el modelo y la regla de aprobación no muestran una diferencia clara: 0,670 frente a 0,635 en la validación cruzada de 5 grupos, 0,663 frente a 0,637 con 10 grupos y 25 de 39 desertores cada uno en la prueba. La ventaja del modelo está en Average Precision (+0,09 en la validación cruzada, ganando en el 92 % de los grupos; en la prueba, +0,093, no alcanzó a confirmarse) y en sus porcentajes de riesgo calibrados. El detalle está en la sección 5.8 de `docs/plan_accion_experimento_a.md`.

**Verificación.** Hubo un commit por notebook, cada uno con una propuesta revisada antes de editar.

- Un comparador de columnas para parquet y JSON, fuera del repositorio, que se probó antes de usarlo: da idéntico contra la referencia, pasa con un caso con una columna nueva y la lista, y falla con un caso con un valor y una clave cambiados y los señala. Después de cada paso solo aparecieron las columnas nuevas, y las existentes quedaron idénticas en valores, tipo y orden de filas.
- Los JSON del ganador y de los finalistas y los `.joblib` siguieron idénticos byte a byte.
- La secuencia aleatoria es la misma: todos los intervalos que ya existían en 5.2 y 5.4 salieron idénticos, y el remuestreo de 5.4 coincide con el de 5.2 en `tasa_real` y en el Recall del ganador.
- El Recall se recalculó de forma independiente desde las predicciones guardadas: en la prueba son los casos al 10 % entre 39 desertores (25 de 39 y, para el stacking, 27 de 39). En 5.3, la regla de aprobación da el mismo 0,637 que guardó 5.4.
- Cada notebook pasó por el verificador de texto y pre-commit, y se ejecutó hacia una carpeta temporal para compararlo con una línea base nueva sobre `4198270`. El manifiesto de `data/` quedó igual antes y después de cada ejecución de presentación.
- Referencia: se hizo un respaldo completo en `data/referencia_revision_antes_issue_f/`, idéntico a la referencia anterior (237 archivos), y se copiaron solo los dos remuestreos. El manifiesto y el comparador dan 237 de 237, y `uv run pytest` pasa con 244 pruebas.

**Pendiente.** Cómo se reporta la ventaja frente a la regla de aprobación se define con la directora (pregunta 2 de la agenda de `docs/decisiones_diseno_experimento_a.md`).

### Issue 62. Sensibilidad del Recall al 20 % y 30 % y valores p

**Contexto.** En la asesoría del 13 de noviembre de 2026, la directora pidió ver el Recall de los desertores al llamar al 20 % y al 30 % de mayor riesgo, e incluir pruebas de significancia para comparar modelos. Las reglas se fijaron el 14 de noviembre, antes de calcular, en la sección 5.8 de `docs/plan_accion_experimento_a.md`. Las métricas no cambian: Average Precision sigue como métrica de selección y el Recall al 10 % como métrica de presentación.

**Resultado (Issue 62, cerrada el 14 de noviembre de 2026).** El notebook 5.2 reporta el Recall al 20 % y al 30 % como análisis de sensibilidad y la coincidencia de las listas al 10 %. Los notebooks 5.1, 5.2 y 5.3 muestran el valor p junto a cada intervalo, y el 5.3 agrega una prueba de Friedman descriptiva. No se reentrenó ningún modelo y el ganador no cambió. La única novedad en `data/07_model_output` son cuatro columnas al final de `uci_prueba_remuestreo.parquet`, y `data/referencia_revision/` se actualizó con ellas.

| Archivo | Qué cambia |
| --- | --- |
| `src/desercion/experimento_a/constantes.py` | `SENSITIVITY_FRACTIONS = (0.20, 0.30)`, aparte de `TOP_FRACTIONS` para no mover columnas guardadas |
| `src/desercion/experimento_a/metricas.py` | `corrected_p_value` (prueba t corregida de Nadeau y Bengio, con la misma t y los mismos grados de libertad que el intervalo) y `format_p_value` (3 decimales, o "< 0.001") |
| `src/desercion/experimento_a/remuestreo.py` | `bootstrap_p_value` (remuestreo en pares, bilateral, con + 1; los empates en cero cuentan en las dos colas) |
| `tests/test_experimento_a.py` | Una prueba que compara el valor p corregido con el intervalo corregido y otra del valor p por remuestreo y su formato |
| Notebook 5.2 | `all_statistics` agrega al final `exhaustividad_{20%,30%}_{modelo_A,tasa_aprobacion}`; `print_recall` y `summary_table` muestran el valor p; celdas nuevas de sensibilidad, de control y de coincidencia de listas; lecturas |
| Notebook 5.1 | `corrected_interval` agrega el valor p y lo anota para una celda de control; `describe` y la tabla de comparaciones lo muestran; lecturas |
| Notebook 5.3 | Valor p y control en la comparación del Recall frente a la regla; celdas nuevas de la prueba de Friedman y su lectura; lecturas |
| `docs/plan_accion_experimento_a.md` | Ampliación y resultado de la Issue 62 en la sección 5.8; corrección de la frase sobre la nota promedio |
| `docs/decisiones_diseno_experimento_a.md` | Corrección de la frase sobre la nota promedio: es compatible con que solo considere materias aprobadas, pero el diccionario de datos no lo confirma |

**Decisiones.**

- El Recall al 20 % y al 30 % es un análisis de sensibilidad, solo en la prueba, del escenario A frente a la regla de aprobación, y se reporta salga lo que salga. El 10 % sigue como corte de presentación.
- Los valores p se definieron antes de calcularlos y se calculan al presentar, sin guardarse. No cambian ninguna decisión.
- Friedman se reporta como descriptiva, en Average Precision y en Recall al 10 %, con la advertencia de que los grupos no son independientes. No hay pruebas posteriores.
- El notebook 5.3 se ejecutó cargando sus resultados guardados, sin reentrenar. El 5.4 queda fuera.

**Resultados.** En ningún corte hay diferencia clara en el Recall entre el escenario A y la regla de aprobación: 25 frente a 25 desertores al 10 % (valor p de 1,000), 32 frente a 30 al 20 % (0,660) y 34 frente a 35 al 30 % (0,595). Las listas al 10 % comparten 54 de 73 estudiantes y 24 de los 25 desertores encontrados. Friedman da valor p < 0,001 en las dos métricas, con los candidatos ordenados por familias, y el ganador queda segundo en las dos. El detalle y el porqué del ganador están en la sección 5.8 de `docs/plan_accion_experimento_a.md`.

**Verificación.**

- Línea base nueva sobre main (`f261931`) de 5.1, 5.2 y 5.3, con huellas de `data/` idénticas antes y después de esa ejecución, y respaldo completo fuera del repositorio.
- El comparador de columnas dio, después de cada notebook, solo las cuatro columnas nuevas; las 25 existentes del remuestreo y los otros 236 archivos quedaron idénticos, incluidos los JSON del ganador y de los finalistas y los `.joblib`.
- En cada notebook, las salidas solo cambiaron en las celdas editadas.
- Controles del valor p frente al intervalo: 9 de 9 en el 5.1, 6 de 6 en el 5.2 y 1 de 1 en el 5.3.
- Referencia: respaldo completo en `data/referencia_revision_antes_issue_62/` (237 archivos idénticos) y copia solo del remuestreo de la prueba. `uv run pytest` pasa con 258 pruebas y pre-commit pasa.

**Pendiente.** Cómo se reporta la ventaja frente a la regla de aprobación se define con la directora (pregunta 2 de la agenda de `docs/decisiones_diseno_experimento_a.md`).

### Issue 64. Estudiantes nuevos: preparación e inferencia (fase 2)

**Contexto.** Se simula cómo una oficina de bienestar cargaría estudiantes nuevos y obtendría su riesgo del segundo semestre, para mostrar que el modelo resiste un flujo de datos. No es un sistema de producción: se usa el modelo A guardado, sin balancear los datos nuevos ni reentrenar. El detalle está en la sección 5.9 de `docs/plan_accion_experimento_a.md`.

**Resultado (Issue 64, 16 de noviembre de 2026).** Una tabla con las columnas originales de la UCI, tomada de una plantilla de Excel, pasa por validación, preparación, riesgo y SHAP, y sale en el formato de la tabla de la demostración, junto con la tabla de rechazados. Por primera vez se usan carpetas de la plantilla: `src/pipelines/feature_pipeline` y `src/pipelines/inference_pipeline`.

| Archivo | Qué cambia |
| --- | --- |
| `src/pipelines/feature_pipeline/preparacion.py` | `validate` (columnas, `student_id` repetido, celdas vacías, valores no numéricos, códigos, reglas C5 del notebook 2, materias inscritas mayores que 0 y nota 0) y `prepare_period_2`. Las funciones del notebook 4.2 (celdas 6 y 10) están copiadas sin cambios |
| `src/pipelines/feature_pipeline/plantilla.py` | `write_template` (a una ruta o a un buffer en memoria, nunca dentro de `data/`) y `read_template`. Hojas de instrucciones, estudiantes y códigos (protegida); 14 filas de ejemplo inventadas |
| `src/pipelines/inference_pipeline/inferencia.py` | `score_new_students`: valida, prepara, predice y explica. `explain` y `original_variable` del notebook 6.1 (celda 8) están copiadas sin cambios. Si no se acepta ninguna fila, el modelo no se carga y la tabla sale vacía |
| `conf/data_preparation/codigos_uci.json` | Códigos de 10 columnas, con su significado en español y el texto original de la UCI (conjunto 697, `fetch_ucirepo(id=697).variables`, 16 de noviembre de 2026). Las traducciones se hicieron para esta tesis |
| `src/desercion/experimento_a/demostracion.py` | En `build_demo_table`, `desercion` pasa a ser opcional |
| `tests/test_preparacion_estudiantes_nuevos.py` | Prueba que cada fila inválida de ejemplo se rechaza con su motivo, que las válidas salen con 25 variables sin vacíos y que preparar a un estudiante solo da lo mismo que en el lote. También la ida y vuelta del Excel, las listas de códigos y un archivo sin filas válidas. Corre en la integración continua; solo la prueba contra el CSV se salta sin `data/` |
| `tests/test_equivalencia_estudiantes_nuevos.py` | Los estudiantes de prueba por el flujo completo, contra los archivos guardados de 4.2, 5.2 y 6.1; se salta si faltan |
| `src/README.md`, `docs/plan_accion_experimento_a.md` | Estructura de `src/` y sección 5.9 |

**Decisiones.**

- Las funciones del 4.2 y del 6.1 se copian sin cambios y los notebooks no se tocan. Si los notebooks las importaran, habría que volver a ejecutar el 4.2, que escribe en `data/`. La prueba de equivalencia demuestra que las copias dan lo mismo.
- `explain` copia la columna `desercion`: con estudiantes nuevos se le pasa vacía y se quita enseguida.
- La nota 0 en el primer semestre se rechaza porque el diseño la trata como deserción del periodo 1. Las 0 materias inscritas se rechazan porque sin ellas no existe la tasa de aprobación.
- `training_pipeline/`, `src/data`, `src/inference` y `src/model` quedan vacías: no se reentrena, y el entrenamiento está en los notebooks 5.x.

**Verificación.**

- Los 842 estudiantes de prueba, tomados del CSV original sin el segundo semestre ni `Target`, dan 734 aceptados y 108 rechazados por nota 0. Las variables, el riesgo y las piezas SHAP coinciden con los guardados sin ninguna diferencia, y la tabla coincide con la de la demostración, sin `desercion`.
- `tests/test_demostracion_datos.py` pasa sin cambios.
- `uv run pytest` pasa con 273 pruebas y pre-commit pasa.
- Las huellas sha256 de los 969 archivos de `data/` son idénticas antes y después. No se ejecutó ningún notebook.

### Issue 66. Demostración, versión 2

**Contexto.** La demostración del paso 8 se ajusta para un equipo de bienestar y suma la carga de estudiantes nuevos de la Issue 64. Es una simulación, no un sistema de producción. El detalle está en la sección 5.10 de `docs/plan_accion_experimento_a.md`.

**Resultado (Issue 66, 17 de noviembre de 2026).** La aplicación tiene tres pantallas (lista, ficha y carga) y dos fuentes de estudiantes (prueba y cargados). Muestra el aviso "Posibilidad de error", la nota SHAP visible y la marca "Riesgo alto" con un umbral fijo. La lógica nueva vive en `src/` con pruebas que no necesitan Streamlit ni `data/`, y la aplicación solo presenta.

| Archivo | Qué cambia |
| --- | --- |
| `notebooks/7-deploy/experimento_a_uci/app.py` | Textos revisados; recuadro "Posibilidad de error"; lista de prueba que empieza por los 73 de riesgo alto, con interruptor para verla completa; ficha por `student_id`, con efectos en viñetas, nota SHAP visible y el puntaje en el detalle técnico; pantalla de carga (`score_upload`); selector de fuente en la barra lateral |
| `src/desercion/experimento_a/demostracion.py` | `list_summary` cuenta también el total de estudiantes; nuevas `error_notice` (textos del aviso), `high_risk_threshold` y `high_risk_line`; `risk_list` acepta un umbral; `effects_lines` reemplaza a `effects_sentence` |
| `tests/test_experimento_a.py` | Pruebas del aviso (también sin desertores), del umbral (también con empates), de la línea "N de M" y de las viñetas |
| `tests/test_demostracion_datos.py` | Con los datos de prueba, el umbral marca exactamente a los mismos 73 llamados; se salta sin `data/` |
| `tests/test_app_demostracion.py` | Prueba de humo con `streamlit.testing` (`AppTest`); se salta sin `data/` ni el modelo |
| `docs/plan_accion_experimento_a.md` | Sección 5.10 y notas de actualización en el encabezado y en el paso 8 |

**Decisiones.**

- "Riesgo alto" es un umbral fijo: el riesgo del último de los 73 llamados en la prueba, calculado desde los datos, nunca escrito a mano. Se aplica igual a los estudiantes cargados porque es más grave dejar sin marcar a un estudiante de riesgo alto que marcar una falsa alarma. Si hay empates en el umbral, se marca a todos los empatados.
- El aviso de error se calcula siempre con la prueba, aun cuando se ven los estudiantes cargados, que no tienen resultado real.
- Los errores del archivo se separan en tres: no se puede leer como la plantilla (mensaje con una pista), `validate` lo detiene (columnas faltantes o `student_id` repetido, en español tal cual) o falla una comprobación interna como `check_gap` (error interno, no del archivo). Para separarlos, `validate` se llama antes de `score_new_students`.
- Cada archivo se califica una sola vez y su resultado, o su error, queda en el estado de sesión. Un archivo con error reemplaza al anterior.
- `score_new_students` no cambia: `model=None`, para cargar el modelo una sola vez por sesión, queda como mejora opcional.

**Verificación.**

- `uv run pytest` pasa con 280 pruebas y pre-commit pasa.
- Con los datos de prueba, el umbral es 11,0 % y marca exactamente a los mismos 73 llamados, sin empates. El aviso da 64 % (25 de 39), 34 % (25 de 73) y 36 % de no detectados (14 de 39).
- Prueba de humo: la aplicación abre con la fuente de prueba; la plantilla de ejemplo subida da 8 aceptados y 6 rechazados, y la lista y la ficha de los cargados abren sin errores; un archivo que no es Excel y uno con `student_id` repetido dan su mensaje. Límite: `AppTest` no cambia entre pantallas de `st.navigation` hechas con funciones, así que cada pantalla se abre por separado (`AppTest.from_function`) con el estado de sesión puesto a mano. No prueba el menú de navegación ni el error interno.
- Las huellas sha256 de los 969 archivos de `data/` son idénticas antes y después. No se ejecutó ningún notebook.

### Issue 78. Análisis de varianza y valores p entre los cinco finalistas

**Contexto.** En la asesoría del 13 de noviembre de 2026, la directora pidió un análisis de varianza o una prueba de significancia para responder si hay diferencia real entre los mejores modelos, o si se puede elegir el más sencillo. El notebook 5.3 tenía una prueba de Friedman con los 12 candidatos, sin el stacking, y el 5.4, intervalos de cada finalista frente al elegido en la prueba, sin valor p. Las reglas se fijaron en la Issue 78 antes de calcular.

**Resultado (Issue 78, 21 de noviembre de 2026).** Un notebook nuevo, el 5.5, que solo lee archivos guardados de los notebooks 5.3 y 5.4: no reentrena ni escribe en `data/`. Entre los cinco finalistas no hay diferencia significativa, ni en la prueba de Friedman (valores p de 0,701 en Average Precision y 0,809 en Recall al 10 %) ni en las 16 comparaciones de a dos frente al elegido (validación cruzada y prueba, en las dos métricas). El modelo final no cambia. El detalle está en la sección 5.8 de `docs/plan_accion_experimento_a.md`.

| Archivo | Qué cambia |
| --- | --- |
| `notebooks/5-models/experimento_a_uci/5_5_significancia_finalistas.ipynb` | Nuevo. Datos con aserciones; mediciones por grupo; prueba de Friedman con los 5 finalistas (Tabla 1); comparaciones de a dos en la validación cruzada, con prueba t corregida y Holm (Tabla 2); comparaciones en la prueba, con remuestreo en pares, Holm y control de coherencia con el 5.4 (Tabla 3); relevancia práctica (Tabla 4); advertencias y resumen |
| `docs/plan_accion_experimento_a.md` | Resultado de la Issue 78 en la sección 5.8, con una nota sobre los valores p aproximados que registró la Issue |

**Decisiones.**

- La corrección de Holm usa `statsmodels.stats.multitest.multipletests(method="holm")`, que ya estaba instalado y declarado en `pyproject.toml`. No se escribieron funciones nuevas en `src/` ni cambió `uv.lock`: el notebook usa `corrected_p_value`, `corrected_variance`, `bootstrap_p_value`, `percentile_interval`, `format_p_value` y `top_ranked` del paquete.
- El valor puntual de la prueba se calcula como en el notebook 5.4, con `uci_finalistas_prueba.json` y `uci_prueba_modelos_predicciones.parquet`, porque el archivo de remuestreo no lo guarda. Una aserción verifica que las 8 diferencias e intervalos reproducen los del 5.4 a 3 decimales.
- En la validación cruzada, que el valor p sea menor que 0,05 exactamente cuando el intervalo excluye el cero se exige con una aserción, porque coinciden por construcción. En la prueba (intervalo por percentiles y valor p con empates en las dos colas) no está garantizado: se reporta en la columna `coinciden` y no detiene el notebook. Coincidieron las 8.
- Los números fijos de las aserciones tienen nombre (`TEST_STUDENTS = 734`, `TEST_DROPOUTS = 39`, `CLASS_FRACTION` y `N_FOLDS * N_REPEATS`), porque ruff marca los números sueltos en comparaciones con la regla PLR2004.

**Verificación.**

- Las huellas sha256 de los 969 archivos de `data/` son idénticas antes y después.
- El notebook corre de principio a fin sobre una copia fuera del repositorio, con todas las aserciones en verde, y se guarda sin salidas.
- `uv run pytest` pasa con 285 pruebas y pre-commit pasa, con `--all-files` y con `--files` sobre el notebook nuevo.

### Issue 84. Correcciones de texto y código tras la revisión de auditoría

**Contexto.** El 25 de noviembre de 2026 se hicieron tres revisiones de solo lectura del repositorio: SMOTENC, auditoría y revisión como jurado. No encontraron fuga de información ni errores en las funciones de cálculo, pero sí una lectura equivocada de la pendiente de calibración, una función que no garantizaba lo que decía su comentario, notas desactualizadas y referencias a archivos que ya no existen. Las decisiones se fijaron en la Issue 84 antes de programar.

**Resultado (Issue 84, 25 de noviembre de 2026).** Ningún resultado guardado cambia. Cambian textos, comentarios y docstrings, más dos piezas de código: la versión defensiva de `add_grouped_features` y una celda de control en el notebook 3.1 del Experimento B.

| Archivo | Qué cambia |
| --- | --- |
| `src/pipelines/feature_pipeline/preparacion.py` | `add_grouped_features` llena con el código "34" solo los vacíos de las columnas cuya lista oficial (`conf/data_preparation/codigos_uci.json`) lo incluye: el nivel educativo de la madre y el del padre. Un vacío en cualquier otra categórica agrupada, incluida `formacion_previa_nivel`, la detiene con `ValueError`. El comentario que decía "Copiadas tal cual del notebook 4.2" ahora nombra la versión defensiva |
| `tests/test_preparacion_estudiantes_nuevos.py` | Prueba nueva, `test_el_codigo_34_solo_llena_vacios_donde_es_un_codigo_oficial`, con el mismo criterio de códigos oficiales; corre sin `data/` |
| `src/desercion/experimento_a/metricas.py` | Docstring de `top_ranked`: `round` lleva los ,5 al par más cercano, sin consecuencia en los tamaños usados (734 da 73; 293 y 294 dan 29) |
| `src/README.md` | Ya no dice que las funciones del notebook 4.2 están "copiadas sin cambios": `add_grouped_features` es la versión defensiva, con resultados idénticos |
| `notebooks/5-models/experimento_a_uci/5_2_evaluacion_final.ipynb` | Celda 30: la viñeta de la pendiente de calibración (1,144) ya no la lee como "levemente prudente"; un valor mayor que 1 indica porcentajes algo más moderados de lo debido, y el intervalo incluye el 1 |
| `notebooks/6-interpretation/experimento_a_uci/6_1_interpretacion.ipynb` | Celda 7: los valores SHAP están en log-odds, y `TreeExplainer` usa su modo por defecto, sin datos de fondo |
| `notebooks/3-analysis/experimento_b_pucp/3_1_notas_y_psicosociales.ipynb` | Celda 9: la nota da la fórmula verificada de `value` (5 ítems, con 11a, 11c y 11e invertidos) y de `expectance` (8 ítems, con 10c y 10e invertidos). Celda nueva de control después de la nota. Comentarios de origen en las cifras esperadas y en `DOCUMENTED_SHARES` |
| Notebooks 4.1, 5.5, 3.2 del Experimento B y 8.1 | Comentarios de origen en las constantes `EXPECTED_*`, `GRADE_AUC_3_1`, `GRADE_AUC_TOLERANCE` y `DOCUMENTED_DIFFERENCE` |
| `docs/plan_accion_experimento_a.md` | Fila 10 del plan: experimento secundario no ejecutado; el número 5.5 se usó para la significancia entre finalistas |
| Este documento | `src/tmp_mock.py` y `tests/test_mock.py` quedan marcados como históricos (archivos de la plantilla, borrados en `40cffba`) y se agrega esta entrada |

**Decisiones.**

- Las columnas que admiten vacíos se deducen de `codigos_uci.json`, sin nombres escritos a mano: son aquellas donde "34" (Desconocido) es un código oficial. `formacion_previa_nivel` comparte la agrupación del nivel educativo, pero "34" no es oficial en `Previous qualification`, así que un vacío ahí detiene la función. La prueba nueva usa el mismo criterio.
- La copia de `add_grouped_features` del notebook 4.2 no se toca ni se vuelve a ejecutar. El paquete tiene la versión defensiva, con resultados idénticos en los datos del experimento: en ellos solo el nivel educativo de la madre y del padre tiene vacíos.
- Los notebooks 5.2, 6.1, 4.1, 5.5, 3.2 del Experimento B y 8.1 no se vuelven a ejecutar: solo cambian celdas de texto o comentarios, y se guardan sin salidas. En el 5.2 solo cambia la viñeta de la pendiente; el título de la celda 30 y "Porcentajes creíbles" de `docs/decisiones_diseno_experimento_a.md` no cambian.
- Cada comentario de una cifra esperada dice de dónde sale. Las cifras de la Tabla 1 del artículo (3.1 del Experimento B) se describen como un control con una fuente externa; las copiadas de salidas anteriores, como controles de regresión. `EXPECTED_MEETING` y `EXPECTED_NOT_MEETING` son un control de regresión fijado después de obtener el resultado 3 (Issue 70), que detiene el notebook si un cambio de datos o de código lo alterara.
- Los notebooks se editaron con un script que parte de la versión de `main`, ubica cada celda por posición y texto exacto (las celdas del 4.1 y del 6.1 no tienen id) y conserva el formato de cada celda. Los comentarios de código usan "-" y no "−", que ruff rechaza (RUF003).

**Verificación.**

- `add_grouped_features`, en memoria: la versión defensiva da lo mismo que la del notebook 4.2 en las bases del 4.1 (6.304 y 1.576 registros), y las 7 categóricas agrupadas coinciden con las guardadas por el 4.2.
- Comparación celda por celda contra `main`: en cada notebook cambian solo las celdas indicadas, el 3.1 del Experimento B tiene una celda nueva (la de control) y los metadatos no cambian.
- El 3.1 del Experimento B corre de principio a fin sobre una copia fuera del repositorio, sin `FIGURAS_INFORME`: 18 celdas de código, sin errores. La celda de control da una diferencia máxima de 0 en `value` y en `expectance`, en los 597 estudiantes con todos los ítems.
- `uv run pytest` pasa con 286 pruebas (una más que en la Issue 78: la nueva), y las pruebas de equivalencia de la fase 2 siguen pasando.
- pre-commit pasa con `--all-files`, dos veces, y con `--files` sobre cada notebook modificado.
- Las huellas sha256 de los 969 archivos de `data/` son idénticas antes y después.

### Issue 86. Sensibilidad a los empates de la regla

**Contexto.** La revisión como jurado del 25 de noviembre de 2026 encontró que, en la prueba, la regla de aprobación tiene 20 estudiantes empatados en el corte del 10 % y solo caben 13. Según cómo se desempaten, encuentra entre 23 y 26 de los 39 casos; con la semilla 42 encuentra 25, igual que el modelo, así que la comparación del Recall al 10 % dependía de esa semilla. Las reglas se fijaron en la Issue 86 antes de calcular. El modelo sin la variable sexo, que la revisión también planteó, quedó fuera de la Issue como limitación y trabajo futuro.

**Resultado (Issue 86, 25 de noviembre de 2026).** La comparación entre el modelo y la regla en el Recall al 10 % no depende de la semilla: sin diferencia clara en la prueba y en la validación cruzada. El detalle está en la sección 5.8 de `docs/plan_accion_experimento_a.md`. Ningún resultado guardado cambia.

| Archivo | Qué cambia |
| --- | --- |
| `src/desercion/experimento_a/metricas.py` | Función nueva `tied_hits_distribution`: distribución exacta de los casos encontrados al llamar a k = round(n · fracción), sobre todos los desempates posibles en el corte. Los estudiantes por encima del corte se llaman siempre, y los casos que entran entre los empatados siguen una hipergeométrica (`scipy.stats.hypergeom`). Sin semillas |
| `tests/test_experimento_a.py` | Prueba nueva, `test_tied_hits_distribution_coincide_con_la_simulacion_de_top_ranked`: la distribución suma 1, coincide con 4.000 desempates al azar de `top_ranked` (diferencia menor que 0,03 en cada valor y que 0,05 en la media) y, sin empates, da un solo valor, el de `top_ranked`. Corre sin `data/` |
| `notebooks/5-models/experimento_a_uci/5_6_sensibilidad.ipynb` | Nuevo, de solo lectura. Datos y grupos con aserciones; cómo se cuentan los empates, con la coherencia de la semilla 42; la regla en la prueba al 10 %, 20 % y 30 % (tablas 1a, 1b y 2); la regla en los 30 grupos de la validación cruzada (tablas 3 y 4); resumen (tabla 5) y lecturas |
| `docs/plan_accion_experimento_a.md` | Resultado de la Issue 86 en la sección 5.8, con la nota de trabajo futuro sobre el modelo sin la variable sexo |

**Decisiones.**

- La función devuelve la distribución; el valor esperado, el mínimo y el máximo salen de ella. Se usa la misma función para la regla y para el modelo, con las predicciones ya guardadas de los notebooks 5.2 y 5.3: solo se cuentan otra vez, y la prueba no elige nada.
- El modelo no tiene empates en ningún corte (prueba al 10 %, 20 % y 30 %, y los 30 grupos), y el notebook lo comprueba con una aserción. Aun así, la probabilidad de que la regla encuentre más, igual o menos casos combina las dos distribuciones, sin suponerlo.
- En la validación cruzada, la regla se reconstruye en cada grupo como `approval_rule_recall` del 5.3: los registros del segundo semestre del grupo, en el orden del entrenamiento, con menos la tasa de aprobación como puntaje. Una aserción comprueba que los grupos coinciden con los de las predicciones guardadas del 5.3.
- Las cifras de coherencia (25 casos del 5.2; 0,637 y +0,026 de −0,036 a +0,087 del 5.3) son controles de regresión copiados de esas salidas.
- El notebook se armó con un script que copia los metadatos del kernel del notebook 5.5 y guarda las celdas como lista de líneas, igual que los demás.

**Verificación.**

- Coherencia con la semilla 42: la regla reproduce los 25 casos del 5.2 y el Recall promedio de 0,637 del 5.3, y la comparación del modelo frente a la regla reproduce la del 5.3.
- El notebook corre de principio a fin sobre una copia fuera del repositorio, sin errores, y se guarda sin salidas.
- `uv run pytest` pasa con 287 pruebas (una más que en la Issue 84: la nueva).
- pre-commit pasa con `--all-files`, dos veces, y con `--files` sobre el notebook nuevo.
- Las huellas sha256 de los 969 archivos de `data/` son idénticas antes y después.

### Issue 83. Demostración, versión 3: página de inicio y predicción en una sola página

**Contexto.** En la revisión del 24 de noviembre de 2026, la directora encontró poco intuitiva la navegación de la demostración (versión 2, Issue 66): el usuario cargaba sus estudiantes en una pantalla, buscaba los resultados en otra y cambiaba a mano la fuente en la barra lateral. Las decisiones se fijaron en la Issue 83 antes de programar.

**Resultado (Issue 83, 26 de noviembre de 2026).** La app tiene dos páginas: «Inicio» y «Predecir mis estudiantes». El modelo, la validación del archivo, la preparación, la inferencia, el umbral y la plantilla no cambian. El detalle está en la sección 5.11 de `docs/plan_accion_experimento_a.md`.

| Archivo | Qué cambia |
| --- | --- |
| `notebooks/7-deploy/experimento_a_uci/app.py` | Solo la navegación: `st.navigation` con las dos páginas en archivo; sin barra lateral |
| `notebooks/7-deploy/experimento_a_uci/comun.py` | Nuevo: cargas en caché (cifras, modelo y plantilla), claves de sesión, textos, `score_upload` (de la versión 2), el recuadro de error, la tabla de riesgo resaltada y la ficha como función `student_card` |
| `notebooks/7-deploy/experimento_a_uci/paginas/inicio.py` | Nuevo: la página Inicio |
| `notebooks/7-deploy/experimento_a_uci/paginas/predecir.py` | Nuevo: la página Predecir, con la carga, la lista seleccionable, el Excel de resultados y la ficha |
| `src/desercion/experimento_a/demostracion.py` | Nuevas y sin Streamlit: `test_figures` (cifras de Inicio desde la prueba), `results_excel` (Excel en memoria) y `format_integer`. `error_notice` y `student_pieces` usan los términos del informe. Se quita `dropout_rate` |
| `src/pipelines/inference_pipeline/inferencia.py` | Nueva y sin Streamlit: `describe_model_a` (algoritmo, perillas y variables del modelo guardado, y candidatos, finalistas y ganador del 5.3), con `FINALISTS_FILE` |
| `src/pipelines/feature_pipeline/preparacion.py` | Texto de `ZERO_GRADE_REASON`: "abandono académico temprano del periodo 1". La regla no cambia |
| `tests/test_inicio_cifras.py` | Nuevo: las cifras de Inicio frente a los notebooks 4.1, 4.2, 5.2, 5.3 y 5.4, como control de regresión con el origen de cada cifra en un comentario; se salta sin `data/` |
| `tests/test_app_demostracion.py` | Prueba de humo de las dos páginas: Inicio sin selector de fuente; el enlace a Predecir; la plantilla de ejemplo (8 aceptados, 6 rechazados con su motivo y 3 de riesgo alto); los errores del archivo; los resultados al volver de Inicio, y la ficha abierta desde la clave de sesión; se salta sin `data/` |
| `tests/test_experimento_a.py` | `results_excel` (leído de vuelta con openpyxl), `format_integer` y los textos nuevos de `error_notice` y `student_pieces`. La prueba de `score_to_risk` queda como `test_score_to_risk_convierte_el_puntaje_en_riesgo`, sin la parte de `dropout_rate` |
| `README.md` y `notebooks/README.md` | La frase que describía la demostración de la versión 2 |
| `docs/plan_accion_experimento_a.md` | Sección 5.11 |

**Decisiones.**

- Las páginas son archivos y no funciones, para que `AppTest.switch_page` cambie entre ellas: con las pantallas hechas con funciones de la versión 2, cada una se probaba por separado con el estado de sesión puesto a mano.
- Streamlit 1.67.0, la versión del proyecto, permite seleccionar una fila de `st.dataframe`, así que la ficha se abre al seleccionar el estudiante. `AppTest` no puede simular esa selección; por eso la ficha se dibuja desde una clave de sesión propia, que la prueba pone a mano, y la selección real se revisó en el navegador. No se actualizó ninguna librería ni cambió `uv.lock`.
- Las pruebas importan `test_figures` con otro nombre, porque pytest toma por prueba cualquier función que empiece por `test_`.
- El riesgo de partida es el puntaje base de SHAP convertido a riesgo (4,9 %), el mismo de la ficha; coincide con el riesgo promedio predicho en la prueba.
- Las variables de entrada se cuentan en el preprocesador del modelo guardado: 25, de las que 24 son del estudiante y una (`es_periodo_2`) indica el momento de la predicción.
- El recuadro de error conserva el cálculo de la versión 2 y adapta solo los términos: "Casos detectados", "casos" y "contactar a los 73 estudiantes de mayor riesgo".
- En la página Inicio, la frase sobre SHAP dice "no las causas del abandono académico temprano", porque niega la causalidad, como pidió la directora.
- Se quitó `dropout_rate` de `demostracion.py` porque solo la usaba su prueba (ninguna página ni notebook), y la prueba quedó como `test_score_to_risk_convierte_el_puntaje_en_riesgo`.

**Verificación.**

- Las cifras de Inicio coinciden con las de los notebooks (`tests/test_inicio_cifras.py`), y la prueba de humo cubre las dos páginas sin ninguna prueba saltada.
- `uv run pytest` pasa con 294 pruebas; solo se saltan, en la integración continua, las que necesitan `data/`.
- pre-commit pasa con `--all-files`, dos veces, y con `--files` sobre los archivos nuevos.
- La revisión visual del autor quedó aprobada.
- Las huellas sha256 de los 969 archivos de `data/` son idénticas antes y después.

### Issue 89. Demostración: resumen del grupo y plantilla con 100 perfiles de ejemplo

**Contexto.** En la revisión de la demostración, la directora pidió una página con un resumen descriptivo del grupo que el usuario carga y una plantilla con más perfiles de ejemplo, para mostrar un grupo realista. Las decisiones se fijaron en la Issue 89 antes de programar.

**Resultado (Issue 89, 26 de noviembre de 2026).** La plantilla trae 106 filas: 100 perfiles reales del conjunto de prueba, con identificadores inventados, y las 6 filas con errores de siempre. La app tiene una tercera página, «Resumen del grupo». El modelo, la validación del archivo, la preparación, la inferencia y el umbral no cambian. El detalle está en la sección 5.12 de `docs/plan_accion_experimento_a.md`.

| Archivo | Qué cambia |
| --- | --- |
| `conf/data_preparation/perfiles_ejemplo_uci.csv` | Nuevo: los 100 perfiles (ids 100001 a 100100) con las 24 columnas de la plantilla, tal como vienen en el CSV de la UCI |
| `src/pipelines/feature_pipeline/perfiles_ejemplo.py` | Nuevo: `build_example_profiles`, el generador de una sola vez (muestra estratificada por el grupo de riesgo del 5.2, semilla 42), que lee `data/` sin escribir en ella |
| `src/pipelines/feature_pipeline/plantilla.py` | Las filas de ejemplo salen del CSV (`read_example_profiles`, `EXAMPLE_PROFILE_ROWS`) más las 6 con errores (`ERROR_EXAMPLE_ROWS`); se quitan las 8 válidas inventadas. La hoja «instrucciones» usa los términos del informe y su nota de las filas de ejemplo cita la fuente |
| `src/desercion/experimento_a/demostracion.py` | Nuevas y sin Streamlit: `group_summary`, `risk_histogram` (con la columna `abierto` del último tramo), `group_comparison`, `format_median` y `COMPARISON_VARIABLES` |
| `notebooks/7-deploy/experimento_a_uci/paginas/resumen.py` | Nuevo: la página «Resumen del grupo», que solo dibuja |
| `notebooks/7-deploy/experimento_a_uci/comun.py` | `SUMMARY_PAGE`, `SUMMARY_TITLE`, las notas del histograma y de la comparación, los dos tonos de azul y `risk_chart` (altair) |
| `notebooks/7-deploy/experimento_a_uci/app.py` | La tercera página en `st.navigation` |
| `notebooks/7-deploy/experimento_a_uci/paginas/inicio.py` | El paso 1 del manual describe las 106 filas; el paso 4 menciona «Resumen del grupo», con su enlace |
| `notebooks/7-deploy/experimento_a_uci/paginas/predecir.py` | En el paso 3, el enlace "Ver el resumen del grupo" |
| `tests/test_experimento_a.py` | Las cuatro funciones nuevas, con 0 aceptados, ninguno de riesgo alto y uno solo |
| `tests/test_app_demostracion.py` | La plantilla de ejemplo da 100 aceptados, 6 rechazados y 10 de riesgo alto. El resumen sin archivo, con un archivo que dio error, con la plantilla de ejemplo (cifras y medianas) y al volver desde Predecir; los tres casos límite; los enlaces de Inicio y de Predecir; se salta sin `data/` |
| `tests/test_preparacion_estudiantes_nuevos.py` | Los 100 perfiles tienen sus ids y `validate` los acepta; la prueba del id repetido toma el primer id de ejemplo |
| `tests/test_equivalencia_estudiantes_nuevos.py` | El CSV versionado se reproduce desde `data/`; se salta sin `data/` |
| `README.md` y `notebooks/README.md` | Las frases que describían la demostración con dos páginas; el árbol de `7-deploy/` con `comun.py` y `paginas/` |
| `docs/plan_accion_experimento_a.md` | Sección 5.12 |

**Decisiones.**

- La muestra se estratifica por el grupo de riesgo guardado del 5.2 (10 de los 73 de riesgo alto y 90 de los otros 661), no por el resultado real: con un sorteo simple de 100 salían solo 5 de riesgo alto.
- Los perfiles se guardan en un CSV versionado para que la plantilla se arme sin `data/` en la integración continua. El conjunto de la UCI tiene licencia CC BY 4.0, y la plantilla y la página Inicio citan la fuente.
- Los cálculos del resumen están en `demostracion.py`, sin Streamlit, para probarlos con datos sintéticos; la página solo dibuja.
- El histograma usa tramos de 1 punto hasta el 20 % y uno de "20 % o más": con tramos de 2,5 puntos, la primera barra tenía 63 de los 100 estudiantes. Se dibuja con altair, que ya viene con Streamlit, así que `uv.lock` no cambia.
- Corrección del histograma tras la revisión visual: las barras se dibujaban como rayas a la altura del conteo y el eje vertical llegaba a −5. Ahora las barras se rellenan desde 0 (`y2 = 0`), el eje vertical empieza en 0 con marcas enteras, el horizontal marca "0 %", "5 %", "10 %", "15 %" y "20 %", y el tramo abierto va en un tono más claro del mismo azul, con su rótulo "20 % o más" encima, lejos de la línea del umbral.
- La comparación usa tres variables: materias aprobadas y nota promedio del primer semestre, y edad al ingresar. Se descartaron la vía de ingreso, la nota de admisión (casi no difiere entre los grupos) y el sexo (variable sensible).

**Verificación.**

- Con la plantilla de ejemplo: 106 filas, 100 aceptados, 6 rechazados y 10 de riesgo alto, los mismos 10 del grupo de riesgo alto del 5.2, con el riesgo guardado del 5.2 (diferencia máxima de 0). `build_example_profiles` reproduce exactamente el CSV versionado.
- La prueba de humo cubre las tres páginas y los enlaces entre ellas, sin ninguna prueba saltada.
- `uv run pytest` pasa con 306 pruebas (12 más que en la Issue 83); solo se saltan, en la integración continua, las que necesitan `data/`.
- pre-commit pasa con `--all-files`, dos veces, y con `--files` sobre los archivos nuevos.
- La revisión visual del autor quedó aprobada, después de la corrección del histograma.
- Las huellas sha256 de los 969 archivos de `data/` son idénticas antes y después.

### Issue 91. Sensibilidad del balanceo: SMOTENC con 0,50 frente a 0,25

**Contexto.** La directora pidió comprobar cómo rinden los modelos con balanceo con una proporción mayor de SMOTENC (`sampling_strategy` = 0,50, frente a 0,25 en el notebook 5.3), donde los modelos sin balanceo rindieron igual o mejor. Las decisiones se fijaron en la Issue 91 antes de ejecutar, con un alcance mínimo: brecha, métricas por clase, remuestreo y comparaciones en la prueba quedaron fuera.

**Resultado (Issue 91, 26 de noviembre de 2026).** Con 0,50 se mantiene la conclusión del 5.3: ninguna diferencia significativa frente a 0,25 en la validación cruzada ni en la prueba, el modelo elegido no cambia y el balanceo empeora el riesgo promedio en la prueba. El detalle está en la sección 5.13 de `docs/plan_accion_experimento_a.md`. Ningún archivo existente de `data/` cambia.

| Archivo | Qué cambia |
| --- | --- |
| `src/desercion/experimento_a/balanceo.py` | `correct_probability` recibe `balance_ratio` (0,25 si no se indica otro valor) y divide entre él. Antes dividía siempre entre `BALANCE_RATIO`, así que con 0,50 la calibración y el riesgo promedio corregido habrían salido mal sin aviso; el orden de la lista no dependía de eso |
| `src/desercion/experimento_a/modelos.py` | `build_model` recibe `balance_ratio` (0,25 si no se indica otro valor) y lo pasa a `PeriodSMOTENC` como `sampling_strategy` |
| `tests/test_experimento_a.py` | En `test_period_smotenc_crea_desertores_por_momento`: con 0,50, 20 desertores por cada 40 no desertores en cada momento, y `correct_probability(..., balance_ratio=0.5)` deja igual la probabilidad cuando las chances reales son 0,50. En `test_build_model_arma_el_procedimiento_de_cada_algoritmo`: `build_model` pasa 0,25 si no se indica otro valor y 0,50 cuando se le pide. Constante local `HALF_RATIO` |
| `notebooks/5-models/experimento_a_uci/5_7_sensibilidad_balanceo.ipynb` | Nuevo. Decisiones; pliegues del 5.3 con aserción; SMOTENC con 0,50; validación cruzada de los 6 algoritmos con 0,50, guardada por repetición; Tabla 1 (Average Precision y Recall al 10 % de las 3 versiones), Tabla 2 (0,50 frente a 0,25 con `corrected_p_value` y Holm), Tabla 3 (frente a sin balanceo, descriptiva) Tabla 4 (las 18 versiones en la prueba) y Tabla 5 (comparaciones en la prueba con remuestreo pareado, agregada después de ver las Tablas 1 a 4); lectura y conclusión |
| `docs/plan_accion_experimento_a.md` | Sección 5.13, con su resultado |

**Archivos nuevos en `data/07_model_output/`.** `sensibilidad_balanceo_050/` (36 archivos: métricas y predicciones de cada candidato con 0,50 y repetición, con las mismas columnas del 5.3, incluidas las de entrenamiento), `uci_cv_balanceo_050_metricas.parquet`, `uci_cv_balanceo_050_predicciones.parquet` y `uci_prueba_balanceo_050_predicciones.parquet`.

**Decisiones.**

- Los candidatos nuevos se llaman `con_balanceo_050__<algoritmo>`. Como `"con_balanceo_050".startswith("con_balanceo")` es verdadero, el 5.7 no usa `startswith`: lee la versión completa antes de `__`, y `fit_candidate` falla si no es `con_balanceo_050`.
- Las versiones sin balanceo y con 0,25 no se entrenan: se leen de lo guardado por el 5.3 (validación cruzada) y el 5.4 (prueba), con aserciones de que los pliegues y los registros de la prueba son los mismos.
- Nada se sobrescribe: si los archivos existen se cargan, y si existe solo uno de un par, el notebook se detiene.
- Se guardan las mismas columnas de métricas del 5.3, incluidas las de la parte de entrenamiento, para poder agregar la brecha o las métricas por clase después sin volver a entrenar.
- Con los valores de siempre (0,25), lo existente no cambia: corregir las columnas sin corregir del 5.4 reproduce exactamente las corregidas (diferencia 0), y `build_model` reproduce las probabilidades de un pliegue del 5.3 (diferencia 0). En la validación cruzada del 5.3, XGBoost da 1,4e-08 si la corrección se hace en precisión doble, porque XGBoost entrega probabilidades en `float32`; con `float32`, la diferencia es 0.
- La Tabla 5 se agregó después de ver las Tablas 1 a 4, a pedido del autor, y así se dice en el notebook y en la sección 5.13. Usa el remuestreo pareado del notebook 5.5 (2.000 pruebas alternativas, semilla 42, `resample_students` y `bootstrap_p_value`) sobre las predicciones guardadas, sin archivo nuevo. Como los sorteos son los del 5.4, el Gradient Boosting con 0,25 menos sin balanceo reproduce su diferencia e intervalo, y una aserción lo comprueba. Ninguna de las 16 comparaciones cumple el criterio del 5.5; la más cercana es el Gradient Boosting con 0,50 frente a sin balanceo en Average Precision (−0,075, de −0,147 a −0,003; valor p de 0,043 y de 0,086 con Holm).

**Verificación.**

- Los controles del notebook pasan: pliegues del 5.3, proporción tras balancear (0,4998 y 0,5), 30 mediciones por candidato y cada estudiante una vez por repetición, y el Gradient Boosting sin balanceo con 0,641 y 0,484 en la prueba, como en el 5.4. En la Tabla 5, el Gradient Boosting con 0,25 menos sin balanceo reproduce el 5.4: −0,049 (de −0,118 a +0,021) en Average Precision y 0,000 (de −0,104 a +0,125) en Recall al 10 %.
- El notebook corre de principio a fin sobre una copia fuera del repositorio, sin errores (validación cruzada de 13,5 minutos), y se guarda sin salidas. Una segunda corrida carga los archivos guardados sin entrenar ni escribir en `data/`.
- `uv run pytest` pasa con 306 pruebas, las mismas de la Issue 89; dos de ellas tienen comprobaciones nuevas.
- pre-commit pasa con `--all-files`, dos veces, y con `--files` sobre el notebook nuevo.
- Las huellas sha256 de los 969 archivos existentes de `data/` son idénticas antes y después, y los 39 nuevos no cambian después de la primera corrida.

### Issue 95. Verificación del pipeline balanceado con el orden de la directora

**Contexto.** La directora propone este orden para los modelos con balanceo: escalar las numéricas, SMOTENC con las categóricas declaradas, dummies y modelo. Hasta ahora, `PeriodSMOTENC` escalaba las numéricas por dentro solo para buscar vecinos, devolvía los registros creados a la escala original, y el preprocesador escalaba después. La Issue agrega ese orden como variante opcional, sin cambiar el pipeline actual, y lo compara en el notebook nuevo 5.8. Las decisiones se fijaron antes de ejecutar (sección 5.14 de `docs/plan_accion_experimento_a.md`).

**Resultado (Issue 95, 29 de noviembre de 2026).** El orden de la directora da resultados equivalentes al actual: ninguna de las 12 comparaciones de la validación cruzada ni de las 12 de la prueba muestra una diferencia, y todas quedan por debajo de los umbrales de relevancia práctica. Las conclusiones de los notebooks 5.3 y 5.7 y el modelo final (sin balanceo) no cambian. El detalle está en la sección 5.14 del plan. Ningún archivo existente de `data/` cambia.

| Archivo | Qué cambia |
| --- | --- |
| `src/desercion/experimento_a/balanceo.py` | `PeriodSMOTENC` recibe `normalize` (verdadero si no se indica otro valor). Con `normalize=False` usa media 0 y desviación 1, así que busca vecinos con la escala que llega y deja los creados en ella |
| `src/desercion/experimento_a/modelos.py` | Clase nueva `NumericScaler`: `StandardScaler` en las 11 numéricas; devuelve el mismo `DataFrame` con esas columnas escaladas y las demás iguales. `build_preprocessor` recibe `scale` (verdadero si no se indica otro valor); con `scale=False` las numéricas pasan sin escalar y se mantiene el relleno con 0. `build_model` recibe `scale_first` (falso si no se indica otro valor); con `scale_first=True` arma `escalar → balanceo(normalize=False) → preprocesador(scale=False) → modelo`, y falla si no hay balanceo |
| `tests/test_experimento_a.py` | 7 pruebas nuevas (8 casos), sin tocar las existentes: el orden de siempre no cambia; `scale_first` cambia solo el orden (mismas perillas, proporción, vecinos, semilla, validación interna, modelo, codificador y relleno); `NumericScaler` escala solo las numéricas y conserva vacíos, columnas y tipos; dentro del pipeline el escalador se ajusta solo con reales; `normalize=False` cumple lo mismo que el balanceo actual; normalizar dentro o antes con la misma fórmula crea los mismos registros; y, con los dos órdenes, los creados quedan en el rango de los desertores reales del momento y con categorías que existen en ellos |
| `notebooks/5-models/experimento_a_uci/5_8_verificacion_orden_directora.ipynb` | Nuevo. Decisiones (los 4 pasos frente a la variante, lo que queda igual, las dos consecuencias del orden, `drop='if_binary'` y el criterio de diferencia); pliegues del 5.3 con aserción; controles del balanceo en las 30 partes; control de regresión de la versión actual; validación cruzada de los 6 algoritmos con la variante, guardada por repetición; Tablas 1 a 3 (validación cruzada), 4a, 4b y 5 (prueba); en la Tabla 1, además, las métricas con el corte de 0,5 por pliegue, agregadas después de ver las Tablas 1 a 5; lectura y conclusión |
| `docs/plan_accion_experimento_a.md` | Sección 5.14, con su resultado |
| `notebooks/README.md` | El 5.8 en la tabla de notebooks, en el orden de ejecución, en los que escriben solo la primera vez y en el árbol |
| `docs/resultados/5_8_verificacion_orden_directora.md` y `docs/resultados/README.md` | Exportación sin código del 5.8, con la cabecera de la Issue 93, y su fila en el índice |

**Archivos nuevos en `data/07_model_output/`.** `verificacion_escalar_primero/` (36 archivos: métricas y predicciones de cada candidato con la variante y repetición, con las mismas columnas del 5.3), `uci_cv_escalar_primero_metricas.parquet`, `uci_cv_escalar_primero_predicciones.parquet` y `uci_prueba_escalar_primero_predicciones.parquet` (prueba de los 6 modelos con la variante, con la probabilidad corregida y sin corregir).

**Decisiones.**

- La variante cambia solo el orden. Los parámetros nuevos valen, si no se indica otro valor, lo que reproduce el pipeline actual, y un script de revisión comprobó con los datos reales que `PeriodSMOTENC`, `build_preprocessor` y `build_model` dan exactamente lo mismo que antes de la Issue.
- `NumericScaler` es una clase propia y no un `ColumnTransformer` con `remainder="passthrough"`, para que `PeriodSMOTENC` reciba el `DataFrame` con todas sus columnas, nombres y tipos.
- Al unir reales y creados (`balanceo.py`, al final de `_resample_period`), las columnas que el balanceo no llena pueden cambiar de tipo (`target_original`, de auditoría) y, en la versión actual, `Age at enrollment` y `Application order` pasan de entero a decimal con los mismos valores. No afecta a ninguna variable del modelo; el control del 5.8 compara los valores de las variables del modelo.
- `drop='if_binary'` no se agrega: ninguna categórica tiene dos niveles, así que da lo mismo que `drop=None`.
- Las métricas con el corte de 0,5 en la validación cruzada (marcados, detectados, Recall, Precision y F1-score por pliegue) se agregaron después de ver las Tablas 1 a 5, a pedido del autor, y así se dice en el notebook y en la sección 5.14. Se calculan con la columna `probabilidad` (sin corregir) de las predicciones guardadas del 5.3 y del 5.8, sin reentrenar ni escribir archivos, y son descriptivas. La constante `CUT` se define en esa celda y la usa también la Tabla 4b.
- Nada se sobrescribe: cada archivo se escribe solo si no existe; si existen los 39 se cargan, y si existe solo una parte el notebook se detiene.

**Verificación.**

- Los controles del notebook pasan: pliegues del 5.3; los 6 algoritmos actuales reproducen el 5.3 en el pliegue 0 (Gradient Boosting con balanceo: 0,6886); balanceo de la variante en las 30 partes y los 2 momentos; 30 mediciones por candidato y cada estudiante una vez por repetición; el Gradient Boosting sin balanceo con 0,641 y 0,484 en la prueba, y su diferencia con la versión actual con balanceo igual a la del 5.4.
- El notebook corre de principio a fin sin errores (validación cruzada de 12,9 minutos) y se guarda sin salidas. Una segunda corrida carga los archivos guardados sin entrenar ni escribir en `data/` y da las mismas tablas.
- `uv run pytest` pasa con 314 pruebas (8 más que en la Issue 91).
- pre-commit pasa con `--all-files`, dos veces, y con `--files` sobre el notebook nuevo y los 3 archivos de código.
- Las huellas sha256 de los 1008 archivos existentes de `data/` son idénticas antes y después, y los 39 nuevos no cambian después de la primera corrida.

### Pruebas que faltan (con datos sintéticos, para que corran en la integración continua)

| Módulo | Prueba |
| --- | --- |
| `datos.py` | `FeatureSets` cubre todas las secciones de variables de la configuración y no repite nombres; `load_features` convierte las financieras a `float` |
| `validacion.py` | Cada estudiante aparece una sola vez en cada repetición y nunca en dos grupos; la proporción de cada estrato se mantiene en cada grupo; la misma semilla da los mismos grupos |
| `metricas.py` | El desempate es determinista con la misma semilla; se llama a `k = round(n · fracción)` estudiantes; las métricas por clase coinciden con la matriz de confusión; la pendiente de calibración es cercana a 1 con probabilidades bien calibradas; `corrected_variance` coincide con la fórmula escrita a mano |
| `remuestreo.py` | Cada estudiante sorteado conserva todos sus registros; el intervalo por percentiles coincide con `np.percentile`; la lectura del intervalo da las tres respuestas posibles |
| `balanceo.py` | No cambia los registros reales; los registros creados tienen `student_id = -1` y son todos desertores; en el periodo 1 tienen vacías las variables del primer semestre; la proporción de 0,25 se cumple en cada periodo; `clone` de scikit-learn conserva los parámetros |
| `balanceo.py` | `correct_probability` deja la probabilidad igual cuando la chance real es igual a 0,25 |
| `modelos.py` | El orden de las columnas del preprocesador es el de siempre (ingreso, primer semestre, booleanas, categóricas); con `impute=True` no quedan vacíos; `build_model` usa la cuadrícula del algoritmo pedido; sin balanceo devuelve un `Pipeline` de scikit-learn |
| `stacking.py` | Las predicciones fuera de muestra no usan al mismo estudiante en los dos lados; `predict_proba` devuelve dos columnas que suman 1 |
| Reproducibilidad (se salta sin `data/`) | Las comparaciones contra `data/referencia_revision/` descritas en cada Issue |

## Lo que no conviene tocar

- **Nombres de archivos de salida, identificadores de configuración y columnas guardadas** (por ejemplo `sin_balanceo__aumento_gradiente` o `exhaustividad_10%`). La caché de 5.1 y 5.3 se busca por esos nombres y los documentos los citan; renombrarlos obliga a horas de cálculo y rompe referencias.
- **La lógica de caché** ("si el archivo existe, se lee"). Evita repetir corridas de varias horas. Por eso la verificación se hace en archivos temporales y no sobre la caché.
- **`flag_top` y `resample_students` de 6.1.** `flag_top` usa un solo generador aleatorio para todas las repeticiones, mientras que las otras copias crean uno en cada llamada. `resample_students` renumera a los estudiantes. Unificarlas puede cambiar la secuencia aleatoria y los resultados de equidad.
- **`most_common_parameters` de 5.1 y de 5.3.** No son iguales (5.3 convierte los valores a texto); unificarlas cambiaría los JSON guardados.
- **El preprocesador de 4.2 c21.** Usa otro codificador a propósito (`handle_unknown="ignore"` sin `min_frequency`) y de él sale el conteo de parámetros para el criterio de Riley.
- **`group_rare_categories` de 3.2 y 3.3.** Son funciones distintas, no copias.
- **Los notebooks 1 a 3.4.** Son la exploración histórica, con notas de alineación según `docs/plan_alineacion_exploracion_experimento_a.md`. Que 3.4 lea `04_feature` está documentado.
- **El código de partición de 4.1.** Se usa una sola vez y es la base de todo el experimento.
- **Los modelos `.joblib` de `data/06_models`.** Solo contienen clases de scikit-learn, así que mover funciones a `src/` no los afecta. No se regeneran.
- **Decisiones metodológicas:** `N_FOLDS` y `N_REPEATS` de cada notebook, que la equidad de 6.1 use las predicciones de 5.1, la regla del error estándar y el texto de las corridas de 5 grupos, que queda como registro.

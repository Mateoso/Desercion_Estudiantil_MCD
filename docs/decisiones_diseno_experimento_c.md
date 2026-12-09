# Decisiones de diseño del Experimento C (UCI)

**Estado:** completo (Issues 99, 101, 105, 107 y 119). Notebooks:
`notebooks/5-models/experimento_c_uci/c_1_clasificacion_target_original.ipynb` (c_1, entrenamiento
y selección del modelo), `notebooks/7-deploy/experimento_c_uci/c_2_despliegue.ipynb` (c_2,
despliegue con el 20 % reservado) y
`notebooks/8-reports/experimento_c_uci/c_3_figuras_informe.ipynb` (c_3, figuras del informe;
Issue 107, PR 108) y `notebooks/5-models/experimento_c_uci/c_4_regla_referencia.ipynb` (c_4,
comparación con una regla simple; Issue 119). Aplicación: `notebooks/7-deploy/experimento_c_uci/` (ver su `README.md`).

Algunas decisiones y cifras vienen del Experimento A, que salió de `main` en la Issue 111. Se citan
con un enlace a la etiqueta
[`respaldo-antes-de-limpieza`][etiqueta],
que conserva el repositorio tal como estaba, y con la población sobre la que se calcularon: los
notebooks 3.x del A usan los **4.424** estudiantes (con el programa 171) y el 4.1 A, los **4.209**.

## Datos

- **Fuente:** Realinho, V., Machado, J., Baptista, L. y Martins, M. V. (2022). Predicting Student
  Dropout and Academic Success. *Data, 7*(11), 146. <https://doi.org/10.3390/data7110146>
- **Conjunto de datos:** UCI Machine Learning Repository, conjunto 697 (Predict Students' Dropout
  and Academic Success), <https://doi.org/10.24432/C5MC89>, licencia CC BY 4.0. Entrada del c_1:
  `data/02_intermediate/uci_dropout_typed.parquet`, el archivo limpio del notebook 2 (4.424 filas y
  39 columnas; c_1, celda 7).
- **Contenido:** 4.424 estudiantes de 17 programas de pregrado del Instituto Politécnico de
  Portalegre (Portugal), con datos de ingreso, sociodemográficos, macroeconómicos y de desempeño
  en el primer y el segundo semestre.
- **Variable de resultado:** `Target`, la situación del estudiante al terminar la duración normal
  del programa: Dropout, Enrolled o Graduate. El conjunto no registra cuándo ocurrió la deserción.

## Pregunta

Con lo que una universidad sabe al cerrar el primer semestre (ingreso, datos sociodemográficos y
notas del primer semestre), ¿qué modelo clasifica mejor a los estudiantes que van a desertar, y
cuántos encuentra un equipo de bienestar que solo puede atender a una parte de ellos?

## Decisiones

| Decisión | Valor | Fecha y fuente |
| --- | --- | --- |
| Población | Los 4.209 estudiantes de 16 programas: se excluye el programa 171 completo | Decisión 3 del A, 21 de octubre de 2026 (Issue 22); adoptada en el C el 3 de diciembre de 2026 (Issue 99; c_1, celdas 1 y 8) |
| Variable objetivo | Binaria: Dropout = 1; Enrolled y Graduate = 0 | 3 de diciembre de 2026 (Issue 99; c_1, celdas 1 y 19) |
| Momento de predicción | Cierre del primer semestre: se quitan las 6 variables del segundo semestre | 3 de diciembre de 2026 (Issue 99; c_1, celdas 1 y 12) |
| Nivel educativo de los padres | Se restituye el código 34 («Unknown») y se quitan las 2 banderas de la limpieza | 3 de diciembre de 2026 (Issue 99; c_1, celdas 10 a 12) |
| Variables financieras | Se mantienen `Debtor`, `Tuition fees up to date` y `Scholarship holder`, sin análisis de sensibilidad sin ellas | 3 de diciembre de 2026 (Issue 99; c_1, celda 1) |
| Categorías poco frecuentes | One-hot con `min_frequency=30` y `handle_unknown="infrequent_if_exist"` | 3 de diciembre de 2026 (Issue 99; c_1, celdas 1 y 26) |
| Partición | 80/20 estratificada por la variable objetivo, semilla 42. El 20 % no participa en la selección y se usa en el despliegue | 3 de diciembre de 2026 (Issue 99; c_1, celdas 1 y 22) |
| Candidatos | 6 algoritmos (Decision Tree, Random Forest, Neural Network, SVM, Gradient Boosting y XGBoost), cada uno sin y con SMOTENC: 12 candidatos | 3 de diciembre de 2026 (Issue 99; c_1, celda 32) |
| Validación | Validación cruzada estratificada de 10 pliegues, con barajado y semilla 42, sobre el 80 % de entrenamiento; búsqueda en rejilla elegida por el F1 de deserción | 3 de diciembre de 2026 (Issue 99; c_1, celdas 25 y 37) |
| Regla de selección | Tres etapas, α = 0,05: Friedman y Nemenyi con el F1, luego con el Recall, y luego el menor tiempo medio de ajuste. La regla original tenía dos (F1 y complejidad); la etapa del Recall se agregó después de ver el resultado de la primera etapa | 3 de diciembre de 2026 (Issue 99; c_1, celdas 49 y 57) |
| Despliegue | Orden de riesgo de los 842 reservados; cupos del 10 % (principal), 20 % y 30 %, con umbrales fijos calculados sin las etiquetas; sin porcentajes de riesgo | 3 de diciembre de 2026 para el cupo del 10 % (Issue 101); 4 de diciembre de 2026 para los cupos del 20 y el 30 % y la evaluación (Issue 101, PR 104) y para la aplicación (Issue 105) |
| Regla de referencia | Dos reglas sin entrenamiento (0 materias aprobadas; orden por tasa de aprobación del primer semestre), comparadas con el modelo elegido; no participan en la selección | 8 de diciembre de 2026, después de elegir y evaluar el modelo (Issue 119; c_4, celda 3) |

### Población: exclusión del programa 171

En el programa 171 (Animación y Diseño Multimedia, 215 estudiantes), 180 aparecen con cero
materias inscritas en los dos semestres y 75 de ellos figuran como graduados, lo que no es posible
sin materias inscritas. Los 180 sin materias inscritas de todo el conjunto pertenecen al 171. Es un
error de registro, no deserción, y se excluye el programa completo: 4.424 → **4.209** estudiantes
(c_1, celda 9). Excluir solo a los 180 dejaría a los 35 restantes como un grupo pequeño y atípico.

- **Evidencia (4.424 estudiantes):** notebook 2, celda 28 (sección C4), que sigue en `main`.
- **Decisión original:** decisión 3 del documento de decisiones del A, en la etiqueta
  [`respaldo-antes-de-limpieza`][decisiones-a].

### Variable objetivo

Dropout = 1; Enrolled y Graduate = 0. En los 4.209, **1.339** son Dropout (**31,8 %**; c_1, celda
19). La variable describe la situación al terminar la duración normal del programa (Realinho et
al., 2022), no el semestre en que se deserta.

### Momento de predicción: cierre del primer semestre

Se quitan las 6 variables `Curricular units 2nd sem (...)` (credited, enrolled, evaluations,
approved, grade y without evaluations): al cerrar el primer semestre todavía no existen. Quedan 30
predictoras, 12 numéricas y 18 categóricas (c_1, celdas 12 y 17).

- **Criterio:** disponibilidad temporal, fijado antes de ejecutar el análisis multivariable del A:
  «Las variables de 2do semestre no estarían disponibles al momento de predecir» (3.3 A, celda 3,
  4.424 estudiantes;
  [notebook en la etiqueta][nb-3-3-a]).
- **Evidencia de que filtrarían el resultado (4.424 estudiantes):** de los 194 estudiantes que
  aprobaron algo en el primer semestre y nada en el segundo, 181 son Dropout (93,3 %), 13 Enrolled
  y ninguno Graduate (notebook 2, celda 22, sección C11-b, en `main`). El cero del segundo semestre
  es en la práctica la salida misma, no una señal anticipada.

### Código 34 del nivel educativo de los padres

La limpieza del notebook 2 convirtió el código 34 («Unknown») de `Mother's qualification` y
`Father's qualification` en vacío y guardó esa señal en dos banderas. El c_1 restituye el código
(129 en la madre y 111 en el padre; c_1, celda 11) y quita las banderas (celda 12): el 34 vuelve a
ser una categoría más, como en los códigos originales de la UCI.

### Variables financieras

Se mantienen `Debtor`, `Tuition fees up to date` y `Scholarship holder`. No hay confirmación de los
autores sobre el momento en que se registraron, ni argumentos suficientes para excluirlas, y no se
hace el análisis sin ellas (c_1, celda 1). Pesan en el modelo: `Tuition fees up to date` es el
factor principal de 26 de los 84 estudiantes de mayor riesgo (c_2, celda 16).

**Limitación, con su evidencia (4.209 estudiantes; 4.1 A, celdas 16 y 25,
[notebook en la etiqueta][nb-4-1-a]):**

| Grupo | Estudiantes | Deudor | Matrícula no al día | Becado |
| --- | --- | --- | --- | --- |
| Nota cero en el primer semestre | 538 | 19,5 % | 34,6 % | 5,6 % |
| Aprobó algo en el primero y nada en el segundo | 194 | 22,2 % | 29,9 % | 11,3 % |
| Aprobó algo en los dos y es Dropout | 665 | 24,1 % | 29,3 % | 11,4 % |
| Aprobó algo en los dos y es Enrolled | 701 | 10,0 % | 5,3 % | 16,8 % |
| Aprobó algo en los dos y es Graduate | 2.111 | 4,5 % | 1,1 % | 37,9 % |

Si la matrícula no al día se registrara al ingreso, debería concentrarse en quienes salen primero.
En cambio, es casi igual sin importar cuándo se deja de aprobar (34,6 %, 29,9 % y 29,3 %) y casi
nula en los graduados (1,1 %): sigue al resultado final. Es posible que se haya registrado al
cierre del historial del estudiante; si fue así, el desempeño en la práctica sería menor. Se
consultó a los autores en octubre de 2026, sin respuesta (decisión 6 del documento de decisiones
del A, en la etiqueta [`respaldo-antes-de-limpieza`][decisiones-a]).

### Categorías poco frecuentes: one-hot con `min_frequency=30`

Con `min_frequency=30`, los códigos con menos de 30 estudiantes en el entrenamiento se agrupan en
una sola columna de «poco frecuentes» por variable. Con `handle_unknown="infrequent_if_exist"`, un
código que el modelo no vio al entrenar va a esa misma columna en lugar de producir un error: en los
842 reservados hay 11 valores así (c_2, celda 8).

- **Por qué:** con los códigos originales llegaban 237 columnas al modelo (c_1, celda 1); quedan
  **108** sin balanceo y **111** con balanceo (c_1, celda 31).
- **Por qué 30:** es el mismo mínimo que el análisis multivariable del A fijó antes de ejecutarse
  para no interpretar una celda: «hay observaciones suficientes por celda (`n >= 30`)» (3.3 A,
  celdas 3 y 12, 4.424 estudiantes;
  [notebook en la etiqueta][nb-3-3-a]).
  Allí se declaró como una convención de trabajo, no como un estándar (secciones 3 y 10 de
  [`decisiones_paso_3_3_analisis_multivariable.md`][paso-3-3]).
- **Por qué 108 y 111:** el one-hot se ajusta después de SMOTENC, así que con balanceo cuenta
  también las 1.225 filas sintéticas de Dropout. Tres códigos llegan a 30 estudiantes solo con esas
  filas y ganan su propia columna: `Application mode` 53, `Previous qualification` 42 y
  `Father's qualification` 12 (26, 26 y 25 estudiantes en el entrenamiento; 30, 31 y 31 con las
  filas sintéticas). Comprobado con los datos de entrenamiento el 6 de diciembre de 2026; ninguna
  salida del c_1 lo imprime.

### Partición y uso del 20 %

80/20 estratificada por la variable objetivo, con semilla 42: **3.367** estudiantes de
entrenamiento (1.071 Dropout, 31,8 %) y **842** reservados (268 Dropout, 31,8 %), sin estudiantes en
ambos (c_1, celda 22). El 20 % **no participa en la selección**: todas las métricas del c_1 son de
validación cruzada con el 80 %. Se guarda para el despliegue (c_1, celda 23) y se usa en el c_2, una
sola vez y con el modelo ya congelado.

### Candidatos y validación cruzada

- **12 candidatos:** Decision Tree, Random Forest, Neural Network (perceptrón multicapa), SVM,
  Gradient Boosting y XGBoost, cada uno sin y con SMOTENC (c_1, celda 32).
- **Rejillas:** 353 combinaciones de hiperparámetros por preprocesamiento, es decir, **706
  configuraciones** y 7.060 ajustes con los 10 pliegues (c_1, celdas 34 y 36). Se partió de 185
  combinaciones y, con una regla fijada antes de correr, cada rejilla con el mejor valor en su borde
  se amplió una sola vez (3 de diciembre de 2026; c_1, celda 42). La búsqueda tardó 59,3 minutos
  (c_1, celda 37), así que el notebook completo tarda aproximadamente 1 hora: el resto de las
  celdas no se cronometra y tarda segundos.
- **Validación:** 10 pliegues estratificados (`StratifiedKFold`, con barajado y semilla 42), los
  mismos para los 12 candidatos. El balanceo, el escalado y el one-hot se ajustan dentro de cada
  pliegue.
- **Sin validación cruzada anidada:** los mismos 10 pliegues eligen los hiperparámetros y comparan
  a los candidatos. Ver limitación 1.

### Regla de selección

1. **F1:** Friedman sobre el F1 de deserción de los 12 candidatos en los 10 pliegues. Si es
   significativa, Nemenyi contra el de mayor F1 medio; los que no se distinguen de él (p ≥ 0,05)
   pasan a la etapa 2.
2. **Recall:** entre ellos, lo mismo con el Recall de deserción.
3. **Complejidad computacional:** entre los que quedan, el de menor tiempo medio de ajuste.

La regla original tenía dos etapas (F1 y luego complejidad). La etapa del Recall se agregó el 3 de
diciembre de 2026, después de ver el resultado de la primera etapa, para priorizar la detección de
desertores en el uso previsto: el acompañamiento de bienestar universitario (c_1, celda 49). Con la
regla original, el elegido habría sido XGBoost sin SMOTENC (F1 de 0,790, Recall de 0,732, Precision
de 0,860; c_1, celda 57). Los dos tienen prácticamente la misma área ROC (0,909 y 0,910): difieren
en el punto de corte, no en la capacidad de ordenar. El c_1 conserva los dos resultados.

**Resultado (c_1, celdas 50 a 58).**

1. Friedman con el F1 es significativa (χ²(11) = 51,94; p = 2,8 × 10⁻⁷). Nemenyi solo separa a los
   dos Decision Tree del mejor (Gradient Boosting con SMOTENC, F1 de 0,793): pasan 10.
2. Friedman con el Recall entre esos 10 es significativa (χ²(9) = 66,65; p = 6,9 × 10⁻¹¹). Quedan
   empatados con el de mayor Recall (SVM con SMOTENC, 0,783) los cinco candidatos con SMOTENC
   (p ≥ 0,96); los cinco sin SMOTENC quedan por debajo (p ≤ 0,048).
3. Entre esos cinco, el de menor tiempo medio de ajuste es **XGBoost con SMOTENC**: 2,39 segundos,
   frente a 3,69 (Gradient Boosting), 3,81 (SVM), 7,77 (Random Forest) y 33,22 (Neural Network).
   Los tiempos se midieron con los 12 núcleos ocupados en paralelo: sirven para comparar a los
   candidatos, no como tiempo absoluto.

**Modelo elegido:** XGBoost con SMOTENC, con 800 árboles (`n_estimators`), profundidad 2
(`max_depth`), tasa de aprendizaje 0,05 (`learning_rate`) y peso mínimo por hoja de 1
(`min_child_weight`); fijos, `subsample` = 0,8 y `colsample_bytree` = 0,8 (c_1, celda 32, en el
código del notebook; en la exportación, en la nota de la celda 60, tomada del diagrama del
`Pipeline`).
Pipeline: escalado → SMOTENC → one-hot → XGBoost. Se reentrena con los 3.367 estudiantes de
entrenamiento y se guarda en `data/06_models/experimento_c/modelo-cla.pkl` (c_1, celda 61).

### SMOTENC

Con `sampling_strategy="auto"`, SMOTENC crea casos sintéticos de Dropout hasta igualar a la clase
mayoritaria. En el entrenamiento completo, las 3.367 filas pasan a **4.592**: agrega 1.225
sintéticas y quedan **2.296 por clase** (c_1, celda 31). Solo actúa al entrenar: al predecir, el
pipeline no crea casos.

### Despliegue

- **Datos:** los 842 reservados (`data/05_model_input/experimento_c/test_entradas.csv`). Las
  etiquetas (`test_salidas.csv`) solo se leen después de fijar el orden y los umbrales (c_2, celda
  1).
- **Orden y cupos:** los estudiantes se ordenan de mayor a menor puntaje, con desempate fijo por
  `fila_original`. El umbral de cada cupo es el puntaje del último estudiante que entra, calculado
  sobre los 842 y sin las etiquetas: **84** estudiantes con el 10 %, **168** con el 20 % y **253**
  con el 30 % (umbrales de 0,958, 0,778 y 0,498; c_2, celda 20). El cupo principal es el 10 %; el
  20 y el 30 % son sensibilidad, porque la capacidad real del equipo de bienestar no se conoce.
- **Factores:** para cada estudiante, las 3 variables que más elevan su riesgo según SHAP, con las
  columnas del one-hot sumadas en su variable original (c_2, celdas 14 a 16).
- **Sin porcentajes de riesgo:** con SMOTENC, el modelo aprendió con un 50 % de desertores en lugar
  del 31,8 % real, y sus puntajes están inflados. El puntaje solo ordena; ni el c_2 ni la aplicación
  lo muestran.
- **Aplicación:** aplica los mismos umbrales fijos a cualquier grupo que se suba y trae los 842 como
  datos de ejemplo de la plantilla (`notebooks/7-deploy/experimento_c_uci/README.md`). No escribe en
  `data/`.

## Resultados

**Validación cruzada (c_1, celdas 47 y 62; 3.367 estudiantes, 10 pliegues).** XGBoost con SMOTENC:
F1 de deserción de **0,792** ± 0,029, Recall de **0,763** ± 0,026, Precision de **0,823** ± 0,042
y área ROC de **0,910** ± 0,015. El F1 baja de 0,841 en entrenamiento a 0,792 en validación: una
brecha de 0,050, la menor de los cinco finalistas.

**Con los 842 reservados (c_2, celdas 22 y 23).** Con la decisión del modelo (umbral de 0,5):

| Métrica | Validación cruzada (c_1) | 842 reservados (c_2) | Diferencia |
| --- | --- | --- | --- |
| Precision | 0,823 | 0,794 | −0,029 |
| Recall | 0,763 | 0,746 | −0,017 |
| F1 | 0,792 | 0,769 | −0,023 |
| Área ROC | 0,910 | 0,904 | −0,006 |

De los 268 desertores, el modelo detecta 200 y no ve a 68; de sus 252 alertas, 52 son falsas.

| Cupo | Contactados | Desertaron | Desertores alcanzados | Máximo posible |
| --- | --- | --- | --- | --- |
| 10 % (principal) | 84 | 83 (98,8 %) | 31,0 % | 31,3 % |
| 20 % | 168 | 148 (88,1 %) | 55,2 % | 62,7 % |
| 30 % | 253 | 200 (79,1 %) | 74,6 % | 94,4 % |

Con el 10 %, lo que limita es el tamaño del cupo, no el orden del modelo. El umbral del 30 % (0,498)
coincide en la práctica con la decisión del modelo (0,5).

## Comparación con una regla simple

¿Cuánto mejor que una regla sin entrenamiento es el modelo elegido? El notebook c_4 (Issue 119) lo
compara con dos reglas que usan solo el desempeño del primer semestre y **no se entrenan**:

1. **Regla de decisión:** marca como desertor a quien tiene 0 materias aprobadas en el primer
   semestre.
2. **Regla de orden:** ordena de menor a mayor tasa de aprobación del primer semestre (aprobadas /
   inscritas), con desempate por la nota promedio del primer semestre (de menor a mayor) y luego
   por `fila_original`. Se usa para los cupos y el área ROC.

Las reglas se definieron el 8 de diciembre de 2026, **después de elegir el modelo y de evaluarlo
con los 842 reservados** (c_4, celda 3). Por eso son una referencia para leer el resultado, no
parte de la selección: no cambian el modelo ni la regla de selección. El c_4 comprueba que la
partición reconstruida coincide con la del c_1 (celda 8) y que el modelo cargado, sin reentrenar,
reproduce las cifras del c_2 (celda 10). Ninguno de los 4.209 estudiantes tiene 0 materias
inscritas, así que la tasa siempre está definida.

**Con los 842 reservados (c_4, celda 12).** La regla 1 y el modelo, con su decisión (umbral de
0,5); la regla 2 y el modelo, con su orden:

| Métrica | Regla 1 (0 aprobadas) | Regla 2 (orden por tasa) | Modelo |
| --- | --- | --- | --- |
| Precision | 0,916 | — | 0,794 |
| Recall | 0,366 | — | 0,746 |
| F1 | 0,523 | — | 0,769 |
| Área ROC | — | 0,856 | 0,904 |
| Marcados | 107 | — | 252 |

**Cupos de atención (c_4, celda 14).** Desertores entre los contactados y, entre paréntesis, qué
parte de los 268 desertores se alcanza:

| Cupo | Contactados | Regla 2 | Modelo | Diferencia |
| --- | --- | --- | --- | --- |
| 10 % | 84 | 77 (28,7 %) | 83 (31,0 %) | 6 |
| 20 % | 168 | 141 (52,6 %) | 148 (55,2 %) | 7 |
| 30 % | 253 | 185 (69,0 %) | 200 (74,6 %) | 15 |

**Los 10 pliegues del c_1 (c_4, celdas 16 y 17; 3.367 estudiantes).** Las reglas se aplican a la
parte de validación de cada pliegue; las cifras del modelo son las de la validación cruzada del
c_1 (media ± desviación):

| Métrica | Regla 1 (0 aprobadas) | Regla 2 (orden por tasa) | Modelo (c_1) |
| --- | --- | --- | --- |
| Precision | 0,916 ± 0,047 | — | 0,823 ± 0,042 |
| Recall | 0,369 ± 0,054 | — | 0,763 ± 0,026 |
| F1 | 0,524 ± 0,059 | — | 0,792 ± 0,029 |
| Área ROC | — | 0,861 ± 0,021 | 0,910 ± 0,015 |

**Lectura.** El modelo duplica el Recall de la regla 1 (0,746 frente a 0,366 con los 842; 0,763
frente a 0,369 en los pliegues) y supera a las reglas en F1 y área ROC. La regla 1 tiene más
Precision (0,916 frente a 0,794) porque solo marca al grupo de 0 materias aprobadas: 107
estudiantes, frente a 252 del modelo. Con los cupos, la ventaja del modelo crece con el tamaño del
cupo: 6, 7 y 15 desertores más con el 10, el 20 y el 30 %.

## Limitaciones

1. **Sin validación cruzada anidada.** Los mismos 10 pliegues eligen los hiperparámetros de cada
   candidato y comparan a los candidatos, así que las métricas del c_1 son algo optimistas. Los 842
   reservados, usados una sola vez con el modelo congelado, dan la medida sin ese sesgo: F1 de
   0,769, 0,023 menos.
2. **Pliegues que no son independientes.** Los 10 pliegues comparten datos de entrenamiento, así
   que Friedman y Nemenyi tienden a encontrar diferencias con más facilidad de la real: se usan como
   criterio de decisión, no como prueba concluyente (c_1, celda 49). La elección es sensible a α:
   XGBoost sin SMOTENC quedó fuera de la etapa del Recall con p = 0,048.
3. **Variables financieras con momento de registro desconocido.** Si se registraron al cierre del
   historial, el desempeño en la práctica sería menor. No se hizo el análisis sin ellas, así que no
   se sabe cuánto del desempeño depende de ellas (ver la sección correspondiente).
4. **Puntajes inflados por SMOTENC.** Sirven para ordenar a los estudiantes, no como probabilidad
   de desertar.
5. **El modelo detecta más de lo que anticipa.** Los de mayor riesgo son, en su mayoría,
   estudiantes sin evaluaciones ni materias aprobadas en el primer semestre (c_2, celdas 16 y 24):
   muchos probablemente ya se desconectaron. Y de los 1.339 desertores, 665 aprobaron algo en los
   dos semestres del primer año (4.1 A, celdas 18 y 19, 4.209 estudiantes; en la etiqueta): casi la
   mitad no muestra señal académica de abandono al cierre del primer semestre.
6. **Una sola institución.** Los datos son de un instituto politécnico portugués; los resultados
   no se trasladan sin más a otra universidad.
7. **Regla ajustada después de ver la primera etapa.** La etapa del Recall se agregó con el
   resultado de la etapa del F1 a la vista. Con la regla original (F1 y luego complejidad) se habría
   elegido XGBoost sin SMOTENC, con más Precision (0,860) y menos Recall (0,732) que el elegido. Se
   informan los dos resultados porque la elección final depende de esa decisión posterior, y los
   dos modelos ordenan igual de bien (área ROC de 0,909 y 0,910).
8. **Hiperparámetro en el borde de la rejilla.** El modelo elegido usa 800 árboles, el máximo de la
   rejilla aun después de su ampliación única (c_1, celda 41); un número mayor podría cambiar
   levemente su desempeño.

## Trabajo futuro

- Validación cruzada anidada, para separar la elección de hiperparámetros de la comparación entre
  candidatos.
- Repetir el modelo sin las variables financieras si los autores confirman que se registraron al
  cierre del historial.

## Configuración

Las constantes del c_1 (rutas, programa excluido, código 34 y cifras esperadas) están en su celda 5,
y las del c_2 (cupo principal y número de factores), en su celda 4. La aplicación valida los códigos
con `conf/data_preparation/codigos_uci.json` (10 columnas) y
`conf/data_preparation/codigos_uci_experimento_c.json` (7 columnas); su origen está en
`docs/codebook_uci_dropout.md`. `conf/data_preparation/perfiles_ejemplo_uci_experimento_c.csv`
guarda los 100 perfiles de ejemplo que generó una sola vez
`src/desercion/experimento_c/perfiles_ejemplo.py`.

La preparación de los datos nuevos está en `src/pipelines/feature_pipeline/plantilla.py` y la
inferencia, en `src/pipelines/inference_pipeline/despliegue.py`; el entrenamiento sigue en el c_1 y
`src/pipelines/training_pipeline/` queda como esqueleto (Issue 113).

## Referencias

- Realinho, V., Machado, J., Baptista, L. y Martins, M. V. (2022). Predicting Student Dropout and
  Academic Success. *Data, 7*(11), 146. <https://doi.org/10.3390/data7110146>
- Issues 99, 101, 105, 107 y 119 del repositorio, y PR 100, 102, 104, 106 y 108: decisiones originales.
- Etiqueta
  [`respaldo-antes-de-limpieza`][etiqueta]:
  documentos y notebooks del Experimento A citados arriba.

[etiqueta]: https://github.com/Mateoso/Desercion_Estudiantil_MCD/tree/respaldo-antes-de-limpieza
[decisiones-a]: https://github.com/Mateoso/Desercion_Estudiantil_MCD/blob/respaldo-antes-de-limpieza/docs/decisiones_diseno_experimento_a.md
[paso-3-3]: https://github.com/Mateoso/Desercion_Estudiantil_MCD/blob/respaldo-antes-de-limpieza/docs/decisiones_paso_3_3_analisis_multivariable.md
[nb-3-3-a]: https://github.com/Mateoso/Desercion_Estudiantil_MCD/blob/respaldo-antes-de-limpieza/notebooks/3-analysis/experimento_a_uci/3_3_analisis_multivariable.ipynb
[nb-4-1-a]: https://github.com/Mateoso/Desercion_Estudiantil_MCD/blob/respaldo-antes-de-limpieza/notebooks/4-feat_eng/experimento_a_uci/4_1_base_persona_periodo.ipynb

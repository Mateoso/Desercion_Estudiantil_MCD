# Plan de acción — Experimento A (conjunto de datos UCI, Portugal)

**Fecha:** 21 de octubre de 2026
**Estado:** decisiones de diseño aprobadas con la directora; pasos 0 a 6 completos. Por sugerencia de la directora (asesoría del 30 de octubre de 2026), comparación ampliada de algoritmos y balanceo, stacking y evaluación descriptiva de finalistas ejecutados (secciones 5.5 y 5.6, notebooks 5.3 y 5.4). El modelo final sigue siendo el aumento de gradiente sin balanceo de los notebooks 5.1 y 5.2 (resultados en la decisión 10). Siguiente: paso 7, interpretación (decisiones en la sección 5.4). *Actualización (10 de noviembre de 2026): el paso 7 ya está hecho (notebook 6.1), y la comparación ampliada se repitió con 10 grupos (sección 5.7) sin cambiar el modelo final.* *Actualización (11 de noviembre de 2026): desde la asesoría del 7 de noviembre, el Recall al 10 % es la métrica de presentación y Average Precision sigue siendo la de selección (sección 5.8).*

**Nota sobre los nombres (10 de noviembre de 2026).** Los notebooks usan desde la Issue D el glosario de `docs/revision_codigo_experimento_a.md`: Gradient Boosting (aquí "aumento de gradiente" o "potenciación de gradiente"), Random Forest ("bosque aleatorio"), Average Precision ("métrica principal" o "área bajo la curva de precisión y exhaustividad"), ROC AUC ("área ROC" o "área bajo la curva ROC"), Precision ("precisión"), Recall ("exhaustividad") y F1-score ("F1"). Este documento conserva los nombres originales como registro histórico. Los identificadores del código, como `aumento_gradiente` o `exhaustividad_10%`, no cambian.

---

## 1. Decisiones de diseño ya tomadas

| Decisión | Detalle | Evidencia |
| --- | --- | --- |
| Excluir el programa 171 (Animación y Diseño Multimedia) | 180 de sus 215 estudiantes tienen cero materias inscritas en ambos semestres y 75 de ellos figuran como graduados: es un error de registro, no deserción | Notebook 2, celda "Registros sin unidades curriculares inscritas" |
| Definir deserción como "nota promedio igual a cero" | La nota promedio solo considera materias aprobadas: incluye a quien no se presentó y a quien reprobó todo | Notebook 2, celda "Ceros en las variables del 2do semestre" (nota = 0 equivale a aprobadas = 0 en los 4.424 registros) |
| No usar la variable objetivo original del conjunto de datos en el experimento principal | No registra cuándo ocurrió la deserción | Realinho y colaboradores (2022) |
| No usar variables del segundo semestre como predictoras | Solo aportan la etiqueta del periodo 2 | Notebook 3.3, decisión de excluir el bloque del 2do semestre |
| Diseño de un registro por estudiante y semestre | Predice el riesgo de dejar de aprobar en el semestre siguiente | Este plan, sección 2 |
| Un solo modelo con la variable "periodo" | Aprovecha los 732 casos de deserción juntos | Este plan, sección 2 |
| Variables financieras como dos escenarios con el mismo peso | Siguen al resultado final (posible fuga de información), pero tienen alto poder predictivo y la fuga no está confirmada. Escenario A sin ellas, escenario B con ellas (ajuste tras la asesoría del 23 de octubre) | Documento de decisiones, decisión 6 |
| Resultado central: deserción en el segundo semestre | Aprobado por la directora el 23 de octubre; el periodo 1 es referencia y contexto | Documento de decisiones, decisiones 1 y 4 |
| Modelado en dos etapas | Etapa 1: entrenar solo con el periodo 2 frente a ambos periodos; etapa 2: la ganadora con las financieras | Documento de decisiones, decisión 9 |
| Predecir al cierre de cada semestre para el semestre siguiente | Una variable de un semestre solo se usa cuando ese semestre terminó | Este plan, sección 4, punto 2 |
| Experimento secundario, si hay tiempo | Variable objetivo original (deserción en algún momento), con información del primer semestre | Este plan, sección 6 |

## 2. La base de datos del experimento principal

| Periodo | Quiénes están en riesgo | Registros | Casos de deserción |
| --- | --- | --- | --- |
| Periodo 1: del ingreso al primer semestre | Todos los estudiantes (sin el programa 171) | 4.209 | 538 (12,8 %) |
| Periodo 2: del primer al segundo semestre | Quienes aprobaron algo en el primer semestre | 3.671 | 194 (5,3 %) |
| **Total** | 4.209 estudiantes | **7.880** | **732 (9,3 %)** |

**Partición:** 80/20 por estudiante (los registros de una persona nunca se separan), estratificada en tres grupos: deserta en el periodo 1, deserta en el periodo 2, no deserta.

| | Estudiantes | Registros | Deserción periodo 1 | Deserción periodo 2 |
| --- | --- | --- | --- | --- |
| Entrenamiento | 3.367 | 6.304 | 430 | 155 |
| Prueba | 842 | 1.576 | 108 | 39 |

*Cifras verificadas en el notebook 4.1 (semilla 42).*

## 3. Rama de ingeniería de variables anterior (Paso 4, versión 1)

**Decisión (22 de octubre de 2026): el notebook 4.2 se construye desde cero.** La rama anterior quedó archivada en la etiqueta `archivo/14-paso4-feature-engineering` y no se traslada código de ella.

**Por qué.** Al revisarla celda por celda, la mayor parte deja de ser válida con el nuevo diseño:

- Dos variables derivadas ya no existen o serían fuga de información: `nunca_se_matriculo_1er_sem` (eran los estudiantes del programa 171) y `matriculado_reprobo_todo_1er_sem` (es exactamente el evento del periodo 1).
- `applied_as_mature_student` duplica el grupo "mayor de 23" de la vía de ingreso.
- La partición, la imputación por mediana y el preprocesador ajustado sobre todo el conjunto de entrenamiento no son compatibles con el diseño por semestre ni con la validación cruzada agrupada.
- La exclusión de `Curricular units 1st sem (credited)` se decidió contra la variable objetivo anterior.

Lo poco que sigue siendo válido (agrupación de la vía de ingreso por significado, conservación de los códigos de ocupación 0, 90 y 99, categoría "No_registrado" para nivel educativo desconocido) ya está documentado en el notebook 3.3, que está en la rama principal. Se reutiliza como **conocimiento**, no como código copiado.

**Revalidación con la nueva variable objetivo (solo en el conjunto de entrenamiento):** toda conclusión del notebook 3.3 basada en la tasa de deserción original (género, edad, materias homologadas, estado civil) se vuelve a revisar antes de decidir si una variable entra.

## 4. Decisiones abiertas que se resuelven en el Paso 4

1. **Variables financieras (`Debtor`, `Tuition fees up to date`, `Scholarship holder`) — RESUELTA, sin depender de los autores.** La proporción de matrícula no al día es casi igual en quienes desertan en el periodo 1 (34,6 %), en el periodo 2 (29,9 %) y después del primer año (29,3 %), frente a 1,1 % en los graduados. Si la variable se hubiera registrado al ingreso, el riesgo debería concentrarse en quienes desertan antes; en cambio, sigue al resultado final y no al momento de la salida. Esto es coherente con un registro al cierre del historial (y graduarse suele exigir estar a paz y salvo). **Decisión (ajustada el 23 de octubre):** dos escenarios con el mismo peso, A sin ellas y B con ellas; la diferencia se reporta como el aporte de la información financiera si se registrara en el momento correcto. Si los autores confirman el momento de registro, se sabrá cuál escenario es válido. Recomendación para la universidad: registrar la situación financiera con fecha en cada matrícula.
2. **Momento de la predicción — RESUELTA.** Regla: **la predicción se hace al cierre de cada semestre para el semestre siguiente, y una variable de un semestre solo se usa cuando ese semestre terminó.** Periodo 1: predicción al ingreso, solo con variables de ingreso, sociodemográficas y de cohorte (no se usan las materias inscritas ni homologadas del primer semestre). Periodo 2: predicción al cierre del primer semestre, con lo anterior más todo el desempeño del primer semestre. Es simétrica con la regla de no usar variables del segundo semestre y da el mayor margen para intervenir.
3. **Variables del primer semestre en los registros del periodo 1.** Por la regla anterior no existen en ese momento: quedan como faltantes por diseño. Se usan modelos que los manejan de forma nativa (por ejemplo, potenciación de gradiente) o, en la regresión logística, se imputa cero junto con la variable "periodo".
4. **Número máximo de variables.** Con 585 casos de deserción en entrenamiento, el margen es mucho mayor que con 194; recalcularlo con el criterio de Riley y colaboradores (2020) en el notebook 4.2.

## 5. Plan paso a paso

Cada paso sigue el flujo de trabajo acordado: Issue → rama → notebook → Pull Request. Desde el 30 de octubre de 2026, los avances se revisan con la directora en la asesoría semanal, con un resumen de una página; los cambios que pida se registran como correcciones.

| Orden | Paso | Notebook / documento | Entregable | Depende de |
| --- | --- | --- | --- | --- |
| 0 | Cerrar pendientes | — | Pull Request #18 (evidencia del Paso 2) cerrado o fusionado; rama del Paso 4 actual archivada como etiqueta | — |
| 1 | Documentar las decisiones de diseño | `docs/decisiones_diseno_experimento_a.md` (+ versión Word para Ana) | Las decisiones de la sección 1, con su evidencia | 0 |
| 2 | Construir la base de un registro por estudiante y semestre | `4-feat_eng/experimento_a_uci/4_1_base_persona_periodo.ipynb` | Base de 7.880 registros con identificador de estudiante, periodo y variable objetivo; aserciones que verifiquen 4.209 / 7.880 / 538 / 194; partición 80/20 por estudiante guardada en archivos separados | 1 |
| 3 | Ingeniería de variables | `4-feat_eng/experimento_a_uci/4_2_ingenieria_variables.ipynb` | Construcción desde cero (sección 3); revalidación en entrenamiento; resolución de la sección 4; preprocesador definido aquí y ajustado dentro de cada pliegue en el Paso 5 | 2 |
| 4 | Alinear la exploración con el diseño actual | Notas de actualización en los notebooks 2, 3.1, 3.2 y 3.3; notebook nuevo `3-analysis/experimento_a_uci/3_4_exploracion_objetivo_semestral.ipynb` | Etiqueta de archivo antes de modificar; notas junto a cada afirmación superada, sin borrar texto; exploración con la variable objetivo definitiva solo con entrenamiento; reglas heurísticas redefinidas; síntesis de qué se mantiene y qué cambia. Detalle en `docs/plan_alineacion_exploracion_experimento_a.md` | 3 |
| 5 | Líneas base y modelos, en dos etapas | `5-models/experimento_a_uci/5_1_seleccion_modelos.ipynb` | **Métrica principal: desempeño en el segundo semestre.** Etapa 1 (escenario A): entrenar solo con el periodo 2 frente a ambos periodos. Etapa 2: la forma ganadora en el escenario B. En cada una: regla heurística, regresión logística regularizada con selección (red elástica) y potenciación de gradiente; validación cruzada repetida agrupada por estudiante, con ajuste anidado de los modelos; curva de aprendizaje; pendiente de calibración (objetivo ≥ 0,9). Decisiones de ejecución en la sección 5.2 | 4 |
| 6 | Evaluación final | `5-models/experimento_a_uci/5_2_evaluacion_final.ipynb` | Una sola evaluación en el conjunto de prueba de los escenarios A y B; métricas del segundo semestre (principal) y del primero (referencia) con intervalos de confianza; calibración. Decisiones de ejecución en la sección 5.3 | 5 |
| 5 (ampliación) | Comparación ampliada de algoritmos y balanceo | `5-models/experimento_a_uci/5_3_comparacion_ampliada.ipynb` | 12 candidatos (6 algoritmos, sin balanceo y con balanceo), 25 mediciones por candidato (30 desde la sección 5.7: 10 grupos × 3 repeticiones); ganador por la regla del error estándar. Decisiones de ejecución en la sección 5.5 | 6 |
| 6 (segunda evaluación) | Evaluación descriptiva de los finalistas en el conjunto de prueba | `5-models/experimento_a_uci/5_4_evaluacion_finalistas.ipynb` | Los candidatos empatados por la regla del error estándar, evaluados con estudiantes que nadie usó; el conjunto de prueba no elige al ganador. Decisiones de ejecución en las secciones 5.5 y 5.6 | 5 (ampliación) |
| 7 | Interpretación | `6-interpretation/experimento_a_uci/6_1_interpretacion.ipynb` | Importancia de variables por periodo (SHAP); desempeño del modelo por separado para hombres y mujeres y discusión de equidad; 5 a 10 casos de prueba explicados. Decisiones de ejecución en la sección 5.4 | 6 (segunda evaluación) |
| 8 | Demostración | `7-deploy/` | Aplicación de Streamlit con casos del conjunto de prueba | 7 |
| 9 | Informe | `8-reports/` y PLANTILLA_INFORME_FINAL | Sección del Experimento A en el informe final | 6–7 |
| 10 | Experimento secundario (si hay tiempo) | `5-models/experimento_a_uci/5_5_objetivo_original.ipynb` | Ver sección 6 | 5 |

### 5.1 Por qué se alinea la exploración (paso 4)

**Contexto.** Los notebooks 2, 3.1, 3.2 y 3.3 se construyeron con la variable objetivo original (deserción en algún momento de la carrera). Al cambiar a la deserción en el semestre siguiente, varias conclusiones quedaron superadas: por ejemplo, las materias homologadas se excluyeron por "no tener relación" con la deserción original, y con la nueva variable objetivo resultan protectoras (notebook 4.2).

**Decisión (22 de octubre de 2026).** Antes de modelar, la exploración se alinea con el diseño actual, para que toda la tesis responda a **un solo objetivo**. No basta con una nota de vigencia.

**Cómo se hace.** Complementando, no borrando: el análisis original es la evidencia que llevó al rediseño. Los notebooks 2, 3.1, 3.2 y 3.3 reciben notas de actualización junto a cada afirmación superada, y un notebook nuevo (3.4) repite con la variable objetivo definitiva, solo con el conjunto de entrenamiento, toda la exploración que dependía de la variable objetivo. El detalle, nota por nota, está en `docs/plan_alineacion_exploracion_experimento_a.md`.

### 5.2 Decisiones del paso 5 (fijadas el 24 de octubre de 2026, antes de ejecutar)

Se fijan antes de ver resultados, para que la elección de la configuración ganadora no dependa de lo que salga.

| Decisión | Qué se hace | Por qué |
| --- | --- | --- |
| 1. Medición | Validación cruzada repetida, estratificada y agrupada por estudiante: 5 grupos y 10 repeticiones (50 mediciones por configuración) | El conjunto de prueba no se toca hasta el paso 6. Con 5 grupos, cada grupo de medición conserva unos 31 casos del segundo semestre |
| 2. Comparación | Sobre los mismos estudiantes, grupo por grupo: diferencia promedio con intervalo de confianza corregido para validación cruzada repetida (Nadeau y Bengio, 2003) y porcentaje de grupos ganados. Las dos formas de entrenar se miden en los mismos grupos de estudiantes del segundo semestre | El desempeño cambia mucho entre grupos, y esa variación afecta a todos los modelos por igual. Comparar grupo por grupo la cancela |
| 3. Empate en la primera etapa | Se toma la combinación de forma de entrenar y algoritmo con la mejor métrica principal promedio, y su forma de entrenar se compara en pares con la otra forma, con el mismo algoritmo. Si el intervalo de la diferencia incluye el cero, gana la forma con la pendiente de calibración más cercana a 1. La pendiente se calcula una vez por repetición (10 valores, cada uno con todos los registros del segundo semestre) y la distancia a 1 se compara en pares; si ese intervalo también incluye el cero, gana la de los dos semestres juntos | Evita escoger después de ver los números. El desempate final se apoya en el notebook 3.4: las variables de ingreso actúan igual en ambos semestres |
| 4. Ajustes internos de los modelos | Validación cruzada anidada: las perillas (por ejemplo, la fuerza de la penalización) se escogen solo dentro de los grupos de entrenamiento de cada ronda | Si se escogen mirando el grupo de medición, el desempeño reportado sale optimista (Varma y Simon, 2006) |
| 5. Resultado práctico | Precisión, exhaustividad y número de desertores encontrados al señalar al 5 % y al 10 % de estudiantes con mayor riesgo | La oficina de bienestar solo puede atender a los primeros de la lista. Fija el "umbral elegido" de las métricas |
| 6. Programas pequeños | Los programas con menos de 30 registros se agrupan en el codificador (`min_frequency=30`) | El programa 33 tiene 9 registros y 1 caso en el segundo semestre; un efecto propio sería ruido (notebook 3.4) |
| 7. Elección del algoritmo | Con la forma de entrenar ganadora, la regresión logística y el aumento de gradiente se comparan en pares. Si el intervalo de la diferencia incluye el cero, gana la regresión logística | Si el modelo complejo no supera con claridad al simple, se prefiere el simple: es más fácil de interpretar y de explicar |

**Referencias de comparación** (notebook 3.4, sección 6): sin variables financieras, la tasa de aprobación del primer semestre usada como puntaje; con variables financieras, la regla "aprobó menos de la mitad de sus materias o es deudor".

**Fuera de alcance del paso 5:** MLflow y un modelo adicional se evalúan cuando el paso 5 esté completo.

### 5.3 Decisiones del paso 6 (fijadas el 25 de octubre de 2026, antes de usar el conjunto de prueba)

El conjunto de prueba (842 estudiantes; 734 llegan al segundo semestre y 39 desertan en él) se usa una sola vez. Estas reglas se fijan antes de mirarlo.

| Decisión | Qué se hace | Por qué |
| --- | --- | --- |
| 1. Modelo final | Se repite el procedimiento validado en el notebook 5.1 sobre los 3.367 estudiantes de entrenamiento: búsqueda en cuadrícula de las perillas con validación interna por estudiante y ajuste con las perillas ganadoras. Un modelo para el escenario A y otro para el B (dos semestres, aumento de gradiente) | El paso 5 validó el procedimiento completo, búsqueda incluida, no unas perillas fijas. La búsqueda solo usa el entrenamiento |
| 2. Incertidumbre | Remuestreo de estudiantes con reemplazo (*bootstrap*): 2.000 pruebas alternativas, intervalo del 95 % por percentiles y semilla fija | Con 39 casos, un solo número puede variar mucho por azar. En un ensayo con datos de entrenamiento del mismo tamaño, el intervalo de la métrica principal fue de cerca de ±0,15 |
| 3. Comparaciones | En pares, sobre los mismos estudiantes de cada prueba alternativa: escenario A frente a la tasa de aprobación sola (principal), escenario B frente a A (secundaria) y escenario B frente a la regla H1 (referencia) | Es la misma lógica de la comparación en pares del paso 5 |
| 4. Qué más se reporta | Pendiente de calibración y riesgo promedio predicho frente a la tasa real; desertores encontrados al llamar al 5 % (37 estudiantes) y al 10 % (73) frente a la tasa de aprobación sola; métrica principal del primer semestre (842 registros, 108 casos) frente a la regla "24 años o más", como referencia. Los modelos se guardan en `data/06_models/` y las predicciones en `data/07_model_output/` | Completa las métricas acordadas. La comparación entre hombres y mujeres queda para el paso 7 |
| 5. Una sola evaluación | Los resultados se reportan tal cual. Después de ver la prueba no se cambia el algoritmo, las perillas, las variables, las fracciones de llamadas ni el escenario principal, y no se repite la partición. Única excepción: un error de programación, que se corrige en un Issue aparte y se reporta junto con el resultado original | Si se ajusta algo mirando la prueba, deja de ser una medición independiente |

**Cómo se leen las comparaciones** (decisión 3). Si el intervalo de la diferencia queda completo por encima de cero, la prueba **confirma** el resultado del paso 5. Si incluye el cero, la prueba **no alcanza a confirmarlo** por los pocos casos, y el resultado se reporta como compatible con el paso 5, no como evidencia de que no hay diferencia. Si queda completo por debajo de cero, la prueba **contradice** al paso 5, y se reporta y se discute. En un ensayo con 40 pruebas de mentira del tamaño real, tomadas del entrenamiento, el intervalo de "modelo menos tasa" quedó por encima de cero en 19 (48 %): la prueba tiene una probabilidad cercana a la mitad de confirmar una ventaja que sí existe.

**Actualización (31 de octubre de 2026).** Por sugerencia de la directora, el conjunto de prueba se usa una segunda vez en el notebook 5.4, con reglas fijadas en la sección 5.5. El resultado de esta primera evaluación se conserva tal cual.

### 5.4 Decisiones del paso 7 (fijadas el 27 de octubre de 2026, antes de interpretar)

El paso 7 es descriptivo: explica el modelo evaluado en el paso 6 y revisa su equidad. No cambia el modelo.

**Actualización (31 de octubre de 2026).** Con la comparación ampliada (sección 5.5), el paso 7 se aplica al modelo final que resulte de la segunda evaluación (notebook 5.4), en lugar del modelo del notebook 5.2. Las decisiones de esta sección se mantienen. Si el modelo final es una red neuronal, SHAP da una aproximación en lugar de un reparto exacto, y se declara.

**Actualización (2 de noviembre de 2026).** El modelo final resultó ser el mismo del notebook 5.2 (decisión 10), así que el paso 7 se aplica a ese modelo, tal como se diseñó.

**Precisión a la decisión 2 (2 de noviembre de 2026, antes de interpretar).** Al probar el código con datos simulados apareció que, en los registros del periodo 1, las variables del primer semestre reciben piezas SHAP grandes aunque están vacías: el modelo aprendió a usar su ausencia, que solo indica que las notas todavía no existen. Para no leer esas piezas como importancia del desempeño académico, en el periodo 1 se suman con la pieza de la columna del momento (`es_periodo_2`) en una sola **pieza de diseño**, que se informa aparte y queda fuera del ranking; en el periodo 2, la pieza de diseño es solo la de esa columna. Las demás reglas de la decisión 2 no cambian.

**Nota a la decisión 4 (10 de noviembre de 2026).** La sensibilidad sin la variable sexo no se hizo: la decisión 9 de la sección 5.7 dejó como opcional la equidad, incluido el modelo sin sexo. El notebook 6.1 compara el desempeño por sexo (secciones 10 a 13), pero no entrena el modelo sin sexo.

| Decisión | Qué se hace | Por qué |
| --- | --- | --- |
| 1. Herramienta | SHAP, con la librería `shap` agregada al entorno del proyecto en la rama del paso 7 | Reparte el riesgo de cada estudiante entre las variables; la importancia por permutación solo da un resultado general y no explica casos |
| 2. Qué se explica | El modelo sin variables financieras, completo. El modelo con variables financieras, solo para comparar la importancia de las variables. Estudiantes de prueba (1.576 registros), separados por semestre. Las columnas de cada categoría se reagrupan en su variable original. Las piezas se expresan en la escala de puntaje del modelo, donde suman exactamente; se reporta ranking, dirección y, en los casos, la probabilidad final | La prueba es la misma población de la evaluación y de los casos. Mezclar semestres diluiría las variables que solo existen en el segundo. En escala de probabilidad, las piezas no suman exacto con este modelo |
| 3. Lógica del modelo | Importancia, dirección y coherencia con las expectativas escritas abajo, por semestre | Comprobar que el modelo aprendió lo que mostró la exploración. SHAP explica al modelo, no las causas de la deserción |
| 4. Equidad entre hombres y mujeres | Datos: predicciones del paso 5 (2.937 estudiantes, 155 desertores) como análisis principal y prueba como complemento. Métricas por sexo: área ROC, calibración, y proporción de desertores detectados y de falsas alarmas al llamar al 10 % de mayor riesgo. Diferencias con intervalo del 95 %. Sensibilidad: el mismo procedimiento sin la variable sexo, solo con validación cruzada en el entrenamiento | La métrica principal depende de la tasa de deserción de cada grupo y no se compara entre sexos. El modelo sin sexo responde una pregunta de admisibilidad (si es aceptable usar un atributo protegido), no de validez; se limita al sexo |
| 5. Casos individuales | 8 casos de la prueba, segundo semestre: los 2 desertores con mayor riesgo, los 2 desertores con menor riesgo, los 2 no desertores con mayor riesgo y los 2 no desertores con el riesgo más cercano a la mediana. Empates por número de estudiante | Una regla fija evita escoger los casos que "quedan bonitos". Los desertores no detectados muestran los límites del modelo |
| 6. Hallazgos incómodos | Se reportan y se discuten; el modelo evaluado en el paso 6 no se cambia. Un modelo distinto queda como trabajo futuro | Cambiar el modelo después de ver la prueba invalidaría la evaluación |

**Expectativas escritas antes de mirar** (notebook 3.4, salvo que se indique):

| # | Expectativa |
| --- | --- |
| 1 | En el segundo semestre, la tasa de aprobación es la variable más importante; a menor aprobación, mayor riesgo |
| 2 | Más edad, más riesgo, en ambos semestres |
| 3 | Ingresar por la vía de mayores de 23 años sube el riesgo |
| 4 | Ser hombre sube el riesgo |
| 5 | Tener materias homologadas baja el riesgo en el segundo semestre |
| 6 | Ser desplazado baja levemente el riesgo |
| 7 | Una nota previa posiblemente rellenada sube el riesgo |
| 8 | Las variables de contexto económico pesan poco (notebook 5.1) |
| 9 | El nivel educativo de los padres pesa poco como escalera; su señal está en "no registrado", que sube el riesgo. Junto con la ocupación de los padres forma un bloque de contexto familiar de peso moderado, mayor al ingresar que al cerrar el primer semestre (notebooks 3.2, 3.3 y 3.4) |
| — | Evaluaciones del primer semestre: sin expectativa; pregunta abierta |

### 5.5 Decisiones de la comparación ampliada (fijadas el 31 de octubre de 2026, antes de ejecutar)

**Contexto.** En la asesoría del 30 de octubre de 2026, la directora sugirió ampliar la comparación de modelos: más algoritmos (árbol de decisión, bosque aleatorio, red neuronal y XGBoost), balanceo de clases dentro de cada pliegue de la validación cruzada y vigilancia del sobreajuste y del subajuste. Se mantienen la variable objetivo, el diseño de un registro por estudiante y semestre, la partición y el escenario sin variables financieras como modelo principal. Estas reglas se fijan antes de correr el notebook 5.3.

| Decisión | Qué se hace | Por qué |
| --- | --- | --- |
| 1. Qué no cambia | Variable objetivo, base de un registro por estudiante y semestre, las 25 variables del escenario sin variables financieras, entrenamiento con los dos momentos, partición 80/20 por estudiante y métrica principal en el segundo semestre | Acordado con la directora el 30 de octubre; los pasos 0 a 4 siguen vigentes |
| 2. Candidatos | 6 algoritmos × 2 formas de balanceo = 12 candidatos. Algoritmos: árbol de decisión, regresión logística, bosque aleatorio, aumento de gradiente, XGBoost y red neuronal | La regresión logística y el aumento de gradiente se conservan para relacionar los resultados con el notebook 5.1 |
| 3. Balanceo | Sin balanceo frente a SMOTENC con una proporción fija de 0,25 (un desertor por cada cuatro no desertores). Se aplica por separado en cada momento y solo en la parte de entrenamiento de cada ronda, también dentro de la búsqueda de perillas; los grupos de validación y el conjunto de prueba conservan solo registros reales. Las variables categóricas y de sí o no se tratan como categorías; las numéricas se llevan a la misma escala para buscar vecinos; en los registros creados del primer momento, las variables del primer semestre quedan vacías, como en los reales. El notebook 5.3 reporta cuántos registros se crean en cada ronda | SMOTENC (Chawla y colaboradores, 2002) no inventa valores intermedios en las categorías. Separar por momento evita mezclar registros con y sin notas del primer semestre. La proporción de 0,25 es la menos expuesta al sobreajuste entre las consideradas, porque es la que menos desertores crea por cada desertor real |
| 4. Corrección de porcentajes | En los candidatos balanceados, la probabilidad que entrega `predict_proba` se corrige por momento con la fórmula de cambio de proporción (Saerens, Latinne y Decaestecker, 2002): las chances del modelo (probabilidad dividida entre su complemento) se multiplican por las chances reales de deserción de ese momento en la parte de entrenamiento y se dividen entre las chances después de balancear (0,25). La corrección se usa para la calibración y para los porcentajes que se reportan | El modelo balanceado aprende con una deserción mayor que la real y sus porcentajes salen inflados (van den Goorbergh y colaboradores, 2022). La corrección no cambia el orden de la lista, así que la métrica principal y los desertores encontrados por número de llamadas no cambian |
| 5. Perillas | Se eligen dentro de cada ronda, solo con su parte de entrenamiento: validación interna de 3 grupos por estudiante y métrica principal del segundo semestre, como en el notebook 5.1. Cuadrículas en la tabla siguiente | Si se eligen mirando el grupo de medición, el resultado sale optimista (Varma y Simon, 2006) |
| 6. Preparación de las variables | Árbol de decisión, bosque aleatorio, aumento de gradiente y XGBoost reciben los vacíos del primer momento tal cual, porque los manejan de forma nativa. La regresión logística y la red neuronal reciben las variables numéricas en la misma escala y cero en esos vacíos, como la regresión logística del notebook 5.1. Las categorías usan el mismo codificador (`min_frequency=30`) | Igual que en el notebook 5.1; la red neuronal no acepta vacíos |
| 7. Medición | Validación cruzada repetida, estratificada y agrupada por estudiante: 5 grupos × 5 repeticiones (25 mediciones por candidato), con los mismos grupos para los 12 candidatos | La mitad del costo de cómputo del notebook 5.1, con un margen de error todavía útil |
| 8. Qué se reporta por candidato | Métrica principal del segundo semestre (promedio y error estándar corregido); área bajo la curva ROC; desertores encontrados, precisión, exhaustividad y F1 al llamar al 5 % y al 10 % de mayor riesgo; pendiente de calibración, con la corrección de la decisión 4; y la brecha entre la métrica principal en la parte de entrenamiento (solo registros reales) y en la de validación | La brecha amplia y una pendiente de calibración menor que 1 son señales de sobreajuste; una métrica baja en las dos partes es señal de subajuste. El F1, la precisión y la exhaustividad se calculan a una capacidad de llamadas, no a un umbral de 50 % |
| 9. Selección: regla del error estándar | Gana el candidato más simple cuyo promedio de la métrica principal quede a menos de un error estándar del mejor promedio (Breiman y colaboradores, 1984; Hastie, Tibshirani y Friedman, 2009). El error estándar es el del mejor candidato, corregido para validación cruzada repetida (Nadeau y Bengio, 2003). Orden de simplicidad: primero los seis sin balanceo y luego los seis con balanceo; dentro de cada grupo, árbol de decisión, regresión logística, bosque aleatorio, aumento de gradiente, XGBoost y red neuronal | Una sola regla, conocida, que protege contra un ganador por suerte entre 12 candidatos. La misma regla responde si balancear ayuda: el balanceo solo se elige si mejora por más de un error estándar |
| 10. Modelo final | El ganador se reentrena con todo el conjunto de entrenamiento con el mismo procedimiento: búsqueda de perillas con validación interna y, si corresponde, balanceo y corrección de porcentajes | Igual que la decisión 1 del paso 6 |
| 11. Segunda evaluación (notebook 5.4) | Misma partición. El ganador se compara en pares frente al modelo del notebook 5.2 y frente a la regla de aprobación, con 2.000 remuestreos de estudiantes y las mismas lecturas del paso 6 (confirma, no alcanza a confirmar, contradice). Se reportan las mismas métricas del paso 6, incluidos los desertores encontrados por número de llamadas. Si el ganador es el aumento de gradiente sin balanceo, su modelo final es el mismo del notebook 5.2 y no hay segundo uso del conjunto de prueba | Una partición nueva quedaría contaminada por la exploración, que se hizo con el conjunto de entrenamiento actual, e impediría comparar sobre los mismos estudiantes. El conjunto de prueba confirma; no elige |
| 12. Declaración y hallazgos | El segundo uso del conjunto de prueba se declara en el informe como una sugerencia de la directora, no como una reacción a los resultados. Los resultados se reportan tal cual, confirmen o no; después de ver la prueba no se cambia nada | Mantiene para esta segunda evaluación la regla de la decisión 5 del paso 6 |
| 13. Tiempo de cómputo | Antes de la corrida completa, una prueba de tiempo con una repetición, sin mirar el desempeño. Si la corrida no cabe en el tiempo disponible, se ajusta la logística (por ejemplo, correr de noche) o se reduce la cuadrícula antes de ver resultados de desempeño, y se documenta | El ajuste no puede depender de cómo le va a cada candidato |

**Cuadrículas de perillas** (decisión 5):

| Algoritmo | Perillas fijas | Perillas buscadas | Combinaciones |
| --- | --- | --- | --- |
| Árbol de decisión | `random_state=42` | Profundidad máxima: 3, 5, 8. Mínimo de registros por hoja: 20, 50 | 6 |
| Regresión logística | Red elástica con `l1_ratio=0.5`, `solver="saga"`, `random_state=42` | Fuerza de la penalización `C`: 0,01, 0,03, 0,1, 0,3, 1, 3 | 6 (igual al notebook 5.1) |
| Bosque aleatorio | 300 árboles, `random_state=42` | Profundidad máxima: 5, 10, sin límite. Mínimo de registros por hoja: 5, 20 | 6 |
| Aumento de gradiente | 200 árboles, `random_state=42` | Profundidad máxima: 2, 3. Velocidad de aprendizaje: 0,05, 0,1 | 4 (igual al notebook 5.1) |
| XGBoost | 200 árboles, `random_state=42` | Profundidad máxima: 2, 3, 6. Velocidad de aprendizaje: 0,05, 0,1 | 6 |
| Red neuronal | Parada temprana, hasta 500 iteraciones, `random_state=42` | Capas ocultas: una de 32 neuronas, o dos de 64 y 32. Penalización `alpha`: 0,001, 0,1 | 4 |

### 5.6 Análisis complementarios: stacking y evaluación descriptiva de finalistas (fijados el 1 de noviembre de 2026)

**Contexto.** La comparación ampliada (notebook 5.3) dejó cuatro candidatos empatados dentro del umbral de la regla del error estándar: aumento de gradiente y XGBoost, sin y con balanceo. Ganó el aumento de gradiente sin balanceo, el mismo modelo de los notebooks 5.1 y 5.2. La directora sugirió además probar un modelo de stacking, y el autor propuso evaluar a los finalistas en el conjunto de prueba para tener el panorama completo. Ambos análisis se fijan **después de ver los resultados del notebook 5.3** y antes de ejecutarlos, y se declaran así en el informe.

| Decisión | Qué se hace | Por qué |
| --- | --- | --- |
| 1. Stacking: modelos base | Los seis algoritmos sin balanceo, todos, sin filtrar por su resultado en el notebook 5.3, cada uno con su búsqueda de perillas de la sección 5.5. El modelo jefe es una regresión logística con sus valores por defecto (penalización de tipo L2 con `C=1`), que recibe las probabilidades de los seis en escala logit | Escoger los modelos base mirando la tabla del notebook 5.3 sería ajustar el diseño a los resultados. Sin balanceo, porque el balanceo no mostró una mejora clara y altera el nivel de los porcentajes |
| 2. Stacking: cómo aprende el jefe | En cada ronda, la parte de entrenamiento se divide en 3 grupos por estudiante. Cada modelo base predice cada grupo después de entrenar con los otros dos, y el jefe aprende con esas predicciones. Después, los modelos base se reentrenan con toda la parte de entrenamiento | Si el jefe aprendiera con predicciones sobre registros ya vistos, confiaría en el modelo que más memoriza. La división por estudiante evita que el mismo estudiante quede a ambos lados |
| 3. Stacking: medición | Los mismos 25 grupos de medición y las mismas métricas del notebook 5.3; se reportan además los pesos del jefe | Comparable con los 12 candidatos |
| 4. Regla con el stacking | La regla del error estándar se recalcula con los 13 candidatos; el stacking va de último en el orden de simplicidad, por ser el más complejo | Mismo criterio de la sección 5.5: un modelo más complejo solo gana si supera al mejor por más de un error estándar |
| 5. Evaluación descriptiva de finalistas (notebook 5.4) | Los candidatos dentro del umbral de la regla recalculada se evalúan en el conjunto de prueba. Cada uno se reentrena con todo el entrenamiento con su mismo procedimiento; el aumento de gradiente sin balanceo usa el modelo guardado del notebook 5.2. Mismas métricas, 2.000 remuestreos de estudiantes y diferencias en pares frente al ganador, como en el paso 6 | Muestra cómo se comportan los finalistas con estudiantes que nadie usó, incluida la calibración de los modelos balanceados |
| 6. El conjunto de prueba no elige | El ganador es el que da la regla con la validación cruzada. El resultado de los finalistas en la prueba se reporta tal cual y no cambia el modelo final, aunque un finalista salga mejor | Con 39 desertores, el margen de la prueba (cerca de ±0,15) es mucho mayor que las diferencias entre finalistas. Esta decisión reemplaza lo que dice la decisión 11 de la sección 5.5 sobre no usar el conjunto de prueba cuando gana el aumento de gradiente sin balanceo |
| 7. Declaración | Los dos análisis se reportan como complementarios y posteriores a los resultados del notebook 5.3 | Transparencia sobre el orden en que se tomaron las decisiones |

### 5.7 Ajustes de la asesoría del 3 de noviembre de 2026 (fijados antes de ejecutar)

**Contexto.** En la asesoría del 3 de noviembre de 2026, la directora pidió una tabla resumen con las métricas de entrenamiento y de prueba de cada modelo, separadas para quienes desertan y quienes no, y recomendó usar 10 grupos en la validación cruzada. Estas reglas se fijan **después de ver los resultados de los notebooks 5.3 y 5.4 con 5 grupos** y antes de volver a correrlos; se declara así en el informe.

| Decisión | Qué se hace | Por qué |
| --- | --- | --- |
| 1. Medición | Validación cruzada repetida, estratificada y agrupada por estudiante: **10 grupos × 3 repeticiones** (30 mediciones por candidato), con los mismos grupos para los 13 candidatos. Cada grupo tiene cerca de 294 estudiantes del segundo semestre y 15 o 16 desertores | Diez grupos es el valor habitual (Kohavi, 1995; Hastie, Tibshirani y Friedman, 2009). Con la corrección de Nadeau y Bengio (2003), el término fijo de 1/9 domina el error estándar, así que más de 3 repeticiones lo achican poco; el tiempo de cómputo queda cerca de 1,4 veces el de la corrida anterior |
| 2. Qué se vuelve a correr | El notebook 5.3 completo (12 candidatos y stacking), con las mismas cuadrículas, el mismo balanceo y la misma regla del error estándar. Los resultados de 5 grupos se conservan en `data/07_model_output/comparacion_ampliada/` y en la decisión 10 | Solo cambia la medición; todo lo demás queda igual para que las dos corridas sean comparables |
| 3. Métricas por clase | Precisión, exhaustividad y F1 para los desertores (clase 1) y para los no desertores (clase 0), **llamando al 10 % de mayor riesgo** de cada conjunto: un estudiante llamado cuenta como predicción de deserción y uno no llamado como no deserción | La directora pidió ver cómo predice el modelo para cada grupo. El corte coincide con la capacidad de llamadas usada desde el paso 5 (decisión 5 de la sección 5.2) y compara en igualdad a los modelos con y sin balanceo; un corte de probabilidad de 0,5 premiaría al balanceo por cómo desplaza los porcentajes, no por ordenar mejor |
| 4. Métricas de una sola cifra | La métrica principal se reporta como la métrica de los desertores. El área ROC se reporta una vez por modelo | El área ROC da el mismo valor mirada desde cualquiera de las dos clases |
| 5. Tres conjuntos | **Entrenamiento:** registros reales del segundo semestre que el modelo vio en cada ronda, promedio de las 30 rondas. **Validación:** el grupo que quedó afuera en cada ronda, promedio y desviación de las 30 mediciones. **Prueba:** los 734 estudiantes del segundo semestre de la prueba. Se reporta la brecha entre entrenamiento y validación | Es la tabla que pidió la directora; la brecha permite vigilar el sobreajuste |
| 6. Los 13 candidatos en la prueba | Cada candidato se reentrena con todo el entrenamiento con su mismo procedimiento y se mide en la prueba. Los finalistas conservan los 2.000 remuestreos y las diferencias frente al ganador de la sección 5.6 | Pedido de la directora. Es un uso descriptivo: la decisión 6 de la sección 5.6 se mantiene y **la prueba no elige** |
| 7. Matriz de confusión | Para el ganador en la prueba, llamando al 10 % de mayor riesgo | Muestra en una tabla los aciertos, los desertores no detectados y las falsas alarmas |
| 8. Qué pasa si cambia el ganador | Si la regla elige otro modelo con 10 grupos, ese es el modelo final y el paso 7 se repite con él | Las reglas se aplican tal como se fijaron |
| 9. Análisis opcionales | La equidad entre hombres y mujeres (incluido el modelo sin la variable sexo) y la revisión de la variable objetivo original quedan como opcionales, solo si el tiempo lo permite | Acordado con la directora |
| 10. Lo que no se adopta del código de referencia | Partición y grupos por fila, corte de 0,5, selección de perillas y ganador por F1 y balanceo de todos los registros juntos | Cada estudiante tiene dos registros: partir por fila pone al mismo estudiante en entrenamiento y validación. El F1 con un corte fijo es inestable con 15 desertores por grupo. Balancear los dos momentos juntos mezcla registros con y sin notas del primer semestre |

**Nota sobre los archivos de 5 grupos (10 de noviembre de 2026).** Además de `comparacion_ampliada/`, la corrida de 5 grupos dejó en `data/07_model_output/` tres archivos que ya ningún notebook lee: `uci_cv_ampliada_metricas.parquet` y `uci_cv_ampliada_predicciones.parquet` (notebook 5.3) y `uci_prueba_finalistas_predicciones.parquet` (notebook 5.4). La carpeta `respaldo_5_grupos/` guarda la versión de 5 grupos de los tres archivos que la corrida de 10 grupos volvió a escribir: `uci_configuracion_ampliada_ganadora.json`, `uci_finalistas_prueba.json` y `uci_prueba_finalistas_remuestreo.parquet`. Todo se conserva como registro, sin mover nada; `data/` no está en git.

### 5.8 Asesoría del 7 de noviembre de 2026: Recall al 10 % como métrica de presentación (Issue F)

**Contexto.** En la asesoría del 7 de noviembre de 2026, la directora pidió presentar como métrica principal el Recall de los desertores al llamar al 10 % de mayor riesgo, y dejar Average Precision como propuesta metodológica del estudio. Se decide después de ver todos los resultados, así que **solo cambia la presentación**: la selección se hizo con Average Precision, según las reglas fijadas antes de correr (secciones 5.2, 5.5 y 5.6), y así se declara. El ganador y los finalistas no cambian.

| Tema | Qué se hace |
| --- | --- |
| Métrica de presentación | **Recall al 10 %:** de los desertores del segundo semestre, qué proporción queda entre el 10 % de estudiantes con mayor riesgo. Son las mismas llamadas de la decisión 5 de la sección 5.2 y de la decisión 3 de la sección 5.7. Se mide en el periodo 2, como Average Precision, y se muestra primero en las tablas y lecturas de los notebooks 5.1 a 5.4 |
| Métrica de selección | **Average Precision**, sin cambios. Las comparaciones en pares de 5.1 y 5.2, la regla del error estándar, el ganador y los finalistas se siguen leyendo con ella. En los archivos aparece como `metrica_principal`, un nombre que se conserva |
| Prueba (notebooks 5.2 y 5.4) | Columnas nuevas solo en los remuestreos: `exhaustividad_10%_modelo_A` y `exhaustividad_10%_tasa_aprobacion` en `uci_prueba_remuestreo.parquet`, y `exhaustividad_10%__{finalista}` en `uci_prueba_finalistas_remuestreo.parquet`. Intervalo del 95 % por percentiles. Las diferencias se calculan al presentar y no se guardan. El generador aleatorio solo se usa al sortear estudiantes, así que los 2.000 remuestreos son los mismos |
| Validación cruzada (notebooks 5.1 y 5.3) | Promedio y error estándar corregido (Nadeau y Bengio, 2003), calculados al presentar con la columna ya guardada `exhaustividad_10%`. Comparación en pares descriptiva frente a la regla de aprobación; en 5.3, la regla se mide en los mismos 30 grupos, igual que en la sección 17 del notebook 5.4 |
| Verificación | Ninguna columna existente cambió: los archivos de `data/07_model_output` coinciden con `data/referencia_revision/` salvo por las columnas nuevas, y los JSON del ganador y de los finalistas y los modelos `.joblib` son idénticos byte a byte |

**Resultados.** Recall al 10 % del modelo (escenario A, Gradient Boosting sin balanceo) frente a la regla de aprobación:

| Medición | Modelo | Regla de aprobación | Diferencia (intervalo del 95 %) | Lectura |
| --- | --- | --- | --- | --- |
| Validación cruzada, 5 grupos × 10 repeticiones (notebook 5.1) | 0,670 (error estándar 0,031) | 0,635 (0,038) | +0,034 (de −0,033 a +0,101); gana en el 68 % de los grupos, empata en el 16 % y pierde en el 16 % | Sin diferencia clara |
| Validación cruzada, 10 grupos × 3 repeticiones (notebook 5.3) | 0,663 (0,037) | 0,637 (0,036) | +0,026 (de −0,036 a +0,087); gana en el 50 %, empata en el 17 % y pierde en el 33 % | Sin diferencia clara |
| Prueba, 73 llamadas de 734 (notebook 5.2) | 0,641 (de 0,489 a 0,781): 25 de 39 desertores | 0,641 (de 0,500 a 0,780): 25 de 39 | 0,000 (de −0,111 a +0,100) | Sin diferencia clara |

En la prueba, los finalistas (notebook 5.4) encuentran 25 de los 39 desertores, salvo el stacking, que encuentra 27: 0,692 (de 0,562 a 0,838). Su diferencia con el ganador es +0,051, con intervalo de 0,000 a +0,156. El límite inferior es exactamente cero, así que se lee como sin diferencia clara; es descriptivo, y la prueba no elige.

En Average Precision, en cambio, la ventaja sobre la regla de aprobación es clara en la validación cruzada: +0,091 (de +0,031 a +0,151), ganando en el 92 % de los grupos (notebook 5.1). En la prueba, +0,093 (de −0,016 a +0,185), no alcanzó a confirmarse (notebook 5.2).

**Lectura.** La ventaja del modelo está en ordenar bien toda la lista de riesgo (Average Precision) y en dar porcentajes de riesgo calibrados, que la regla de aprobación no ofrece. No está en cuántos desertores encuentra al llamar al 10 % de mayor riesgo: ahí la tasa de aprobación del primer semestre ya concentra casi toda la señal.

**Pendiente.** Cómo se reporta la ventaja frente a la regla de aprobación se define con la directora (pregunta 2 de la agenda del documento de decisiones de diseño).

### Métricas acordadas

- Área bajo la curva de precisión y exhaustividad (métrica principal, por el desbalance), comparada contra la tasa base.
- Área bajo la curva ROC.
- Exhaustividad (recall) y precisión al señalar al 5 % y al 10 % de estudiantes con mayor riesgo (sección 5.2, decisión 5).
- Todas con intervalos de confianza y reportadas en total y por periodo. El periodo 2 es la cifra más cercana a la alerta temprana real.
- Desde la asesoría del 3 de noviembre de 2026: precisión, exhaustividad y F1 por clase (desertores y no desertores), llamando al 10 % de mayor riesgo, en entrenamiento, validación y prueba (sección 5.7).
- *Actualización (11 de noviembre de 2026):* desde la asesoría del 7 de noviembre, el Recall al 10 % de los desertores es la métrica de presentación y la primera que se muestra. El área bajo la curva de precisión y exhaustividad (Average Precision) sigue siendo la métrica de selección (sección 5.8).

## 6. Experimento secundario (si hay tiempo)

- **Pregunta:** con la información del primer semestre, ¿desertará el estudiante en algún momento de la carrera?
- **Datos:** 3.671 estudiantes; se excluye a **todos** los que tienen nota cero en el primer semestre (filtrar solo a los que además desertaron crea fuga de información: los 45 restantes con nota cero nunca desertan).
- **Variable objetivo:** la original; "sigue matriculado" cuenta como "no desertó" (análisis de sensibilidad excluyéndolos).
- **Casos de deserción:** 846 (23 %).
- **Referencia de viabilidad (modelo básico, validación cruzada repetida):** área bajo la curva ROC de 0,87 con variables de ingreso y primer semestre.

## 7. Limitaciones que se declaran desde ya

- El horizonte es el primer año: cerca de la mitad de los desertores oficiales abandona después y queda fuera del experimento principal.
- "Nota promedio igual a cero" mezcla abandono con reprobación total.
- Hay algo de ruido en la etiqueta: 58 de los 732 casos no son desertores según la variable original (56 matriculados y 2 graduados).
- El conjunto de prueba tiene solo 39 casos del periodo 2: esa cifra se reporta con su intervalo de confianza.

## Referencias

- Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2022). Predicting student dropout and academic success. *Data, 7*(11), 146.
- Singer, J. D., & Willett, J. B. (1993). It's about time: Using discrete-time survival analysis to study duration and the timing of events. *Journal of Educational Statistics, 18*(2), 155–195.
- Riley, R. D., et al. (2020). Calculating the sample size required for developing a clinical prediction model. *BMJ, 368*, m441.
- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4).
- Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy estimation and model selection. *Proceedings of the 14th International Joint Conference on Artificial Intelligence*, 1137–1143.
- Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems, 30*.
- Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics, 7*, 91.
- Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). *Classification and regression trees*. Wadsworth.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The elements of statistical learning* (2.ª ed.). Springer.
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research, 16*, 321–357.
- Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation, 14*(1), 21–41.
- van den Goorbergh, R., van Smeden, M., Timmerman, D., & Van Calster, B. (2022). The harm of class imbalance corrections for risk prediction models: Illustration and simulation using logistic regression. *Journal of the American Medical Informatics Association, 29*(9), 1525–1534.
- Wolpert, D. H. (1992). Stacked generalization. *Neural Networks, 5*(2), 241–259.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.

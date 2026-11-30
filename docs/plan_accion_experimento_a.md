# Plan de acción — Experimento A (conjunto de datos UCI, Portugal)

**Fecha:** 21 de octubre de 2026
**Estado:** decisiones de diseño aprobadas con la directora; pasos 0 a 6 completos. Por sugerencia de la directora (asesoría del 30 de octubre de 2026), comparación ampliada de algoritmos y balanceo, stacking y evaluación descriptiva de finalistas ejecutados (secciones 5.5 y 5.6, notebooks 5.3 y 5.4). El modelo final sigue siendo el aumento de gradiente sin balanceo de los notebooks 5.1 y 5.2 (resultados en la decisión 10). Siguiente: paso 7, interpretación (decisiones en la sección 5.4). *Actualización (10 de noviembre de 2026): el paso 7 ya está hecho (notebook 6.1), y la comparación ampliada se repitió con 10 grupos (sección 5.7) sin cambiar el modelo final.* *Actualización (11 de noviembre de 2026): desde la asesoría del 7 de noviembre, el Recall al 10 % es la métrica de presentación y Average Precision sigue siendo la de selección (sección 5.8).* *Actualización (17 de noviembre de 2026): versión 2 de la demostración, con aviso de error, nota SHAP visible, "Riesgo alto" con umbral fijo y carga de estudiantes nuevos (sección 5.10, Issue 66).*

**Nota sobre los nombres (10 de noviembre de 2026).** Los notebooks usan desde la Issue D el glosario de `docs/revision_codigo_experimento_a.md`: Gradient Boosting (aquí "aumento de gradiente" o "potenciación de gradiente"), Random Forest ("bosque aleatorio"), Average Precision ("métrica principal" o "área bajo la curva de precisión y exhaustividad"), ROC AUC ("área ROC" o "área bajo la curva ROC"), Precision ("precisión"), Recall ("exhaustividad") y F1-score ("F1"). Este documento conserva los nombres originales como registro histórico. Los identificadores del código, como `aumento_gradiente` o `exhaustividad_10%`, no cambian.

---

## 1. Decisiones de diseño ya tomadas

| Decisión | Detalle | Evidencia |
| --- | --- | --- |
| Excluir el programa 171 (Animación y Diseño Multimedia) | 180 de sus 215 estudiantes tienen cero materias inscritas en ambos semestres y 75 de ellos figuran como graduados: es un error de registro, no deserción | Notebook 2, celda "Registros sin unidades curriculares inscritas" |
| Definir deserción como "nota promedio igual a cero" | En los 4.424 registros, la nota es cero exactamente cuando no hay materias aprobadas (notebook 2). Esto es compatible con que la nota promedio solo considere materias aprobadas, pero el diccionario de datos no lo confirma. La nota cero incluye a quien no se presentó y a quien reprobó todo | Notebook 2, celda "Ceros en las variables del 2do semestre" (nota = 0 equivale a aprobadas = 0 en los 4.424 registros) |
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
| 8 | Demostración | `7-deploy/` | Aplicación de Streamlit con casos del conjunto de prueba. *Actualización (17 de noviembre de 2026): versión 2, con carga de estudiantes nuevos (sección 5.10, Issue 66)* | 7 |
| 9 | Informe | `8-reports/` y PLANTILLA_INFORME_FINAL | Sección del Experimento A en el informe final | 6–7 |
| 10 | Experimento secundario (si hay tiempo) | Experimento secundario no ejecutado; el número 5.5 se usó para la significancia entre finalistas | Ver sección 6 | 5 |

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

**Ampliación de la asesoría del 13 de noviembre de 2026 (Issue 62; fijada el 14 de noviembre, antes de calcular).** La directora pidió ver el Recall de los desertores al llamar al 20 % y al 30 % de mayor riesgo, para saber si con más capacidad el modelo supera a la regla de aprobación, e incluir pruebas de significancia para comparar modelos. La significancia ya estaba en los intervalos: un intervalo del 95 % que excluye el cero equivale a una diferencia significativa al 5 %. Los valores p la hacen explícita, con el método fijado aquí antes de calcularlos. Se muestran con 3 decimales, y como "< 0,001" cuando son menores.

| Tema | Qué se hace |
| --- | --- |
| Métricas | Sin cambios. Average Precision sigue como métrica de selección y el Recall al 10 % como métrica de presentación (asesoría del 7 de noviembre, Issue F). El corte del 10 % se fijó antes de ver resultados (sección 5.2, decisión 5). El 20 % y el 30 % son solo un análisis de sensibilidad. El ganador, los finalistas y el modelo final no cambian, y no se reentrena ningún modelo |
| Sensibilidad al 20 % y al 30 % | Solo en la prueba (notebook 5.2): modelo del escenario A frente a la regla de aprobación, llamando a 147 y a 220 de los 734 estudiantes del segundo semestre, con la misma regla de llamadas y el mismo desempate al azar con semilla fija de la decisión 5 de la sección 5.2. Columnas nuevas al final de `uci_prueba_remuestreo.parquet`: `exhaustividad_20%_modelo_A`, `exhaustividad_20%_tasa_aprobacion`, `exhaustividad_30%_modelo_A` y `exhaustividad_30%_tasa_aprobacion`. Intervalo del 95 % por percentiles; la diferencia se calcula al presentar y no se guarda. **Se reportan siempre, salga lo que salga:** el corte lo decide la capacidad de la oficina de bienestar, no cuál favorece al modelo |
| Valor p en la validación cruzada (notebooks 5.1 y 5.3) | **Prueba t corregida de Nadeau y Bengio (2003)**, la misma de los intervalos. Con las n diferencias por grupo d (n = 50 y k = 5 en 5.1 (n = 10 en la calibración, una pendiente por repetición); n = 30 y k = 10 en 5.3): t = promedio(d) / √[(1/n + 1/(k − 1)) · varianza muestral(d)] y p = 2 · (1 − F(\|t\|)), donde F es la distribución t de Student con n − 1 grados de libertad. Usa la misma distribución y los mismos grados de libertad que el intervalo, así que p < 0,05 si y solo si el intervalo excluye el cero; se verifica en cada comparación. Si todas las diferencias son iguales a cero, p = 1. Se agrega a todas las comparaciones en pares existentes: en 5.1, las de la forma de entrenar, el algoritmo y, cuando se calcula (solo si hay empate en Average Precision), la calibración, las cinco de la tabla de escenarios y referencias, y la del Recall al 10 % frente a la regla de aprobación; en 5.3, la del Recall al 10 % frente a la regla de aprobación |
| Valor p en la prueba (notebook 5.2) | **Remuestreo en pares**, sobre las mismas 2.000 pruebas alternativas de los intervalos. Con las diferencias remuestreadas d\*: p = mín(1; 2 · mín(#{d\* ≤ 0} + 1; #{d\* ≥ 0} + 1) / (2.000 + 1)), bilateral (Davison y Hinkley, 1997). Las diferencias exactamente iguales a cero cuentan en las dos colas, lo que hace la prueba conservadora con un Recall que solo toma valores discretos. Se aplica a la diferencia en Recall al 10 %, al 20 % y al 30 % y a las tres comparaciones de la decisión 3 de la sección 5.3. Por el + 1 y la interpolación de los percentiles, p < 0,05 y "el intervalo excluye el cero" pueden no coincidir en casos límite; si ocurre, se reporta |
| Prueba de Friedman (notebook 5.3) | **Descriptiva.** Los 12 candidatos en los 30 grupos de medición (10 grupos × 3 repeticiones), con `scipy.stats.friedmanchisquare`, en Average Precision y en Recall al 10 %, con las columnas ya guardadas en `uci_cv_ampliada_10_grupos_metricas.parquet` (Friedman, 1937). Pregunta si los candidatos difieren en algo; no dice cuál. **Advertencia:** la prueba supone grupos independientes, y no lo son: comparten estudiantes en el entrenamiento y entre repeticiones, así que su valor p sale más pequeño de lo que debería. No hay una corrección equivalente a la de Nadeau y Bengio. Sin pruebas posteriores. No cambia la regla del error estándar ni el ganador |
| Coincidencia de las listas al 10 % | En la prueba (notebook 5.2), descriptiva y sin guardar: cuántos de los 73 estudiantes llamados coinciden entre el modelo y la regla de aprobación, cuántos desertores encuentran los dos y cuántos solo uno. La regla tiene empates en el corte, que se desempatan al azar con semilla fija; se informa cuántos estudiantes empatados hay en el corte |
| Qué no se hace | No se reentrena ningún modelo. El notebook 5.3 se ejecuta cargando sus resultados guardados. El notebook 5.4 queda fuera. Los valores p se calculan al presentar y no se guardan |
| Verificación | Ninguna columna existente cambia: `comparar_columnas.py` contra una línea base de 5.1, 5.2 y 5.3 ejecutada sobre main (huellas de `data/` idénticas antes y después de esa ejecución). Respaldo de `data/06_models` y `data/07_model_output` fuera del repositorio |

#### Resultado (Issue 62)

Notebooks 5.1, 5.2 y 5.3, el 14 de noviembre de 2026. No se reentrenó ningún modelo y el ganador no cambió.

**Recall del escenario A frente a la regla de aprobación, en la prueba** (notebook 5.2; 734 estudiantes del segundo semestre y 39 desertores):

| Corte | Llamadas | Modelo | Regla de aprobación | Diferencia (intervalo del 95 %) | Valor p |
| --- | --- | --- | --- | --- | --- |
| 10 % (presentación) | 73 | 0,641 (25 de 39) | 0,641 (25 de 39) | 0,000 (de −0,111 a +0,100) | 1,000 |
| 20 % (sensibilidad) | 147 | 0,821 (32 de 39) | 0,769 (30 de 39) | +0,051 (de −0,062 a +0,139) | 0,660 |
| 30 % (sensibilidad) | 220 | 0,872 (34 de 39) | 0,897 (35 de 39) | −0,026 (de −0,111 a +0,027) | 0,595 |

En ningún corte hay diferencia clara en el Recall entre el escenario A y la regla de aprobación: con más capacidad de llamadas, el modelo no pasa a encontrar claramente más desertores. El 10 % se mantiene como corte de presentación, porque se fijó antes de ver resultados (sección 5.2, decisión 5).

**Coincidencia de las listas al 10 %** (notebook 5.2). Las dos listas de 73 llamadas comparten 54 estudiantes. De los 25 desertores que encuentra cada una, 24 están en las dos (1 solo en la del modelo y 1 solo en la de la regla), y 13 de los 39 desertores no los encuentra ninguna. En el corte de la regla hay 20 estudiantes empatados con 50 % de aprobación, de los que 13 entran a la lista; se desempatan al azar con semilla fija.

**Valores p y controles.** En cada comparación, "p < 0,05" coincide con "el intervalo excluye el cero". Los valores p no cambian ninguna decisión: las reglas se aplicaron con los intervalos, y los valores p solo hacen explícito lo que ya decían.

- **Notebook 5.1** (prueba t corregida): coinciden 9 de 9. Forma de entrenar, 0,706; calibración, 0,431; Gradient Boosting frente a regresión logística, 0,031; escenario A frente a la tasa de aprobación, 0,004; escenario B frente a la tasa, 0,002; escenario B frente a la regla H1, < 0,001; variables financieras, 0,833; contexto económico, 0,611; Recall al 10 % frente a la tasa, 0,311.
- **Notebook 5.2** (remuestreo en pares): coinciden 6 de 6. Además de los tres cortes de la tabla: escenario A frente a la tasa en Average Precision, 0,095; escenario B frente a A, 0,526; escenario B frente a la regla H1, < 0,001.
- **Notebook 5.3** (prueba t corregida): coincide 1 de 1. Recall al 10 % del ganador frente a la regla de aprobación, 0,399.

**Prueba de Friedman** (notebook 5.3, descriptiva). En Average Precision, estadístico de 132,28 con 11 grados de libertad; en Recall al 10 %, 49,44 con 11 grados de libertad; valor p < 0,001 en las dos. Los rangos promedio (1 = mejor) se ordenan por familias: boosting arriba (de 3,90 a 4,30 en Average Precision y de 4,90 a 5,42 en Recall al 10 %); regresión logística y Random Forest en el medio (de 6,10 a 6,47 y de 5,65 a 7,77); red neuronal y árboles de decisión abajo (de 7,70 a 10,50 y de 7,37 a 8,08). En Recall al 10 % los dos escalones de abajo se superponen. Como los 30 grupos no son independientes, el valor p sale más pequeño de lo que debería: un resultado significativo, como estos, se lee con cautela. No cambia el ganador ni la regla del error estándar, y no hay pruebas posteriores.

**Por qué el Gradient Boosting sin balanceo.** La regla del error estándar, fijada antes de ver resultados, lo eligió. La evidencia muestra además que es el candidato más consistente de la familia de boosting y el más simple de ella (más simple que XGBoost y que las versiones con balanceo):

| Evidencia | Gradient Boosting sin balanceo |
| --- | --- |
| Rango promedio de Friedman (notebook 5.3) | 3,97 en Average Precision (segundo; el primero, 3,90) y 4,97 en Recall al 10 % (segundo; el primero, 4,90): el único segundo en las dos |
| Average Precision frente al mejor de boosting (notebook 5.3) | 0,516 frente a 0,521: 0,005 de diferencia, menos que un error estándar corregido del mejor candidato (0,044), el mismo que usa la regla del error estándar |
| Recall al 10 % | 0,670 (notebook 5.1), 0,663 (notebook 5.3) y 0,641 en la prueba (notebook 5.2) |
| Average Precision | 0,502 (notebook 5.1) y 0,484 en la prueba (notebook 5.2) |
| Pendiente de calibración | 0,982 (notebook 5.1), 0,992 (notebook 5.3) y 1,144 en la prueba (de 0,941 a 1,423; notebook 5.2); el intervalo de la prueba incluye 1, la calibración perfecta |
| Riesgo promedio predicho en la prueba | 4,9 % frente a 5,3 % de deserción real (notebook 5.2) |
| Frente a la regresión logística (notebook 5.1) | +0,054 en Average Precision (de +0,005 a +0,103), valor p de 0,031 |

**Average Precision como medida de estratificación del riesgo.** Average Precision mide qué tan bien ordena el modelo toda la lista de riesgo, y premia los aciertos en los primeros lugares. En la prueba (notebook 5.2), en las primeras 5 llamadas el modelo encuentra 5 desertores y la regla de aprobación 2; en las primeras 10, 8 frente a 6. La regla tiene muchos empates que no sabe ordenar: 351 estudiantes con 100 % de aprobación y 23 con exactamente 40 %. El modelo concentra el riesgo: el 20 % de estudiantes con mayor riesgo reúne 32 de los 39 desertores (82 %). Average Precision castiga un poco a una lista con empates: si los empates de la regla se ordenan al azar, su Average Precision sube de 0,391 a 0,409, y la ventaja del modelo pasa de +0,093 a +0,075. La ventaja en Average Precision es clara en la validación cruzada (+0,09, valor p de 0,004, notebook 5.1) y va en la misma dirección en la prueba (+0,093, o +0,075 descontando los empates), sin alcanzar a confirmarse (valor p de 0,095), en buena parte porque la prueba tiene solo 39 desertores. Por eso la ventaja del modelo se ve en Average Precision y no en el Recall a un corte fijo: está en el orden de los primeros lugares. A eso se suma un aporte que ninguna de las dos métricas mide: porcentajes de riesgo calibrados.

#### Resultado (Issue 78)

**Resultado (Issue 78, 21 de noviembre de 2026).** Pregunta de la directora en la asesoría del 13 de noviembre: ¿hay diferencia real entre los cinco finalistas de la regla del error estándar, o se puede elegir el más sencillo? Notebook `5-models/experimento_a_uci/5_5_significancia_finalistas.ipynb`, que solo lee archivos guardados de los notebooks 5.3 y 5.4: no reentrena ni escribe en `data/`. Reglas fijadas en la Issue 78 antes de calcular.

- Análisis de varianza (prueba de Friedman con los 5 finalistas en los 30 grupos de la validación cruzada): en Average Precision, estadístico de 2,19 con 4 grados de libertad y valor p de 0,701; en Recall al 10 %, 1,60 y valor p de 0,809. Los rangos promedio van de 2,83 a 3,37, cerca del 3 esperado si ningún finalista fuera mejor.
- Comparaciones de a dos en la validación cruzada (cada finalista frente al elegido; prueba t corregida de Nadeau y Bengio con corrección de Holm): ninguna de las 8 es significativa. Valores p sin corregir de 0,495 a 1,000; con Holm, 1,000 en todas.
- Comparaciones en la prueba (remuestreo en pares sobre las 2.000 pruebas alternativas del 5.4, con Holm): ninguna de las 8 es significativa. Average Precision: XGBoost sin balanceo 0,955, Gradient Boosting con balanceo 0,159, XGBoost con balanceo 0,071 y stacking 0,358. Recall al 10 %: 1,000 en los tres de boosting y 0,222 en el stacking. Las diferencias e intervalos reproducen los del notebook 5.4.
- Relevancia práctica (umbral: un error estándar del mejor promedio, 0,044 en Average Precision y 0,037 en Recall al 10 %): no hay diferencias significativas que calificar. En la validación cruzada todas las diferencias quedan por debajo del umbral; en la prueba, tres lo superan sin ser significativas, y dos de ellas favorecen al elegido.
- **Conclusión:** entre los cinco finalistas no hay diferencia significativa. Elegir el más sencillo, Gradient Boosting sin balanceo, no deja una diferencia detectable en estas mediciones. El modelo final no cambia.
- **Nota sobre los valores aproximados de la Issue.** Antes de calcular, la Issue registró valores p aproximados a partir de los intervalos del notebook 5.4 (aproximación normal) y anticipó que los exactos de Average Precision serían iguales o mayores. No se cumplió en 2 de 4 comparaciones: Gradient Boosting con balanceo dio 0,159 (aproximado 0,17) y el stacking 0,358 (aproximado 0,41); XGBoost con balanceo dio 0,071 (0,06) y XGBoost sin balanceo 0,955 (0,96). Ninguna conclusión cambia, porque todos quedan lejos de 0,05. Los valores válidos son los del notebook.

#### Resultado (Issue 86)

**Resultado (Issue 86, 25 de noviembre de 2026).** La revisión como jurado del 25 de noviembre encontró que, en la prueba, la regla de aprobación tiene 20 estudiantes empatados en el corte del 10 % y solo caben 13, así que los casos que encuentra dependen de la semilla con que se desempatan. Notebook `5-models/experimento_a_uci/5_6_sensibilidad.ipynb`, que solo lee archivos guardados de los notebooks 5.2 y 5.3: no entrena ni escribe en `data/`. La función nueva `tied_hits_distribution` (`src/desercion/experimento_a/metricas.py`) da la distribución exacta de los casos encontrados sobre todos los desempates posibles, sin semillas: los cupos que quedan en el corte se reparten al azar entre los empatados, así que los casos que entran siguen una hipergeométrica. Reglas fijadas en la Issue 86 antes de calcular.

- **Prueba, 73 llamadas (10 %).** 60 estudiantes quedan por encima del corte (23 casos) y 20 empatados se reparten 13 cupos (3 casos entre ellos). La regla encuentra entre 23 y 26 de los 39 casos (Recall de 0,590 a 0,667) y 24,95 en promedio (Recall esperado de 0,640); con la semilla 42, 25. El modelo no tiene empates en el corte y encuentra 25. La regla encuentra más casos que el modelo con probabilidad 0,251, los mismos con 0,479 y menos con 0,270; la diferencia esperada es de 0,05 casos.
- **Validación cruzada, los 30 grupos del notebook 5.3.** El Recall de la regla depende del desempate en 16 de los 30 grupos. Su promedio es 0,637 con la semilla 42 y 0,636 sobre todos los desempates. Modelo menos regla: +0,026 (de −0,036 a +0,087; valor p de 0,399) con la semilla 42, y +0,027 (de −0,035 a +0,089; valor p de 0,386) con el Recall esperado de la regla. El modelo queda arriba en 17 grupos, empatan en 2 y la regla queda arriba en 11 (15, 5 y 10 con la semilla). Sin diferencia clara en las dos.
- **Conclusión:** la comparación entre el modelo y la regla en el Recall al 10 % no depende de la semilla del desempate. Las cifras de los notebooks 5.2 y 5.3 se mantienen; este análisis las precisa con el rango y el valor esperado de la regla. Average Precision y ROC AUC no cambian, porque tratan los empates sin semilla.
- **Trabajo futuro: el modelo sin la variable sexo.** La revisión también planteó medir el modelo sin `es_hombre`. El 25 de noviembre de 2026 se decidió dejarlo fuera de la Issue 86 y declararlo en el informe como limitación y trabajo futuro, con la justificación de la decisión D3 del notebook 3.3 y el análisis de equidad del notebook 6.1.

### 5.9 Estudiantes nuevos: preparación e inferencia (Issue 64, fase 2)

**Contexto.** Se simula cómo una oficina de bienestar cargaría estudiantes nuevos al cerrar el primer semestre y obtendría su riesgo de desertar en el segundo, para mostrar que el modelo resiste un flujo de datos. **No es un sistema de producción.** Se usa el modelo del escenario A guardado por el notebook 5.2: los datos nuevos no se balancean y no se reentrena nada.

| Tema | Qué se hace |
| --- | --- |
| Entrada | Plantilla de Excel generada por código: instrucciones; hoja de estudiantes con `student_id` y las 23 columnas originales de la UCI que se conocen al cerrar el primer semestre; hoja de códigos, protegida, con el significado de cada código. Los menús y las reglas numéricas de Excel solo ayudan a llenarla. Trae 14 filas de ejemplo inventadas: 8 válidas y 6 inválidas |
| Validación | Se detiene si falta una columna o si hay un `student_id` repetido. Rechaza la fila, con un solo motivo y en este orden, si tiene una celda vacía, un valor no numérico, un código fuera de su lista, una falla en una regla de consistencia del notebook 2, sección C5 (aprobadas no más que inscritas ni que evaluaciones; nota del primer semestre de 0 a 20; nota de admisión y previa de 0 a 200), 0 materias inscritas o nota 0 en el primer semestre. Esta última queda fuera del alcance porque el diseño la trata como deserción del periodo 1 (sección 2) |
| Preparación | El registro del periodo 2 se arma como en el notebook 4.1 (celda 12), con las funciones del 4.2 (celdas 6 y 10) copiadas sin cambios |
| Inferencia | Riesgo con el modelo A y piezas SHAP con `explain` del notebook 6.1 (celda 8), copiada sin cambios. Usa `TreeExplainer` sin datos de fondo, así que cada estudiante se explica sin depender de los demás. La salida tiene el formato de la tabla de la demostración (paso 8), sin el resultado real, y viene con la tabla de rechazados |
| Códigos | `conf/data_preparation/codigos_uci.json`, con la tabla de variables oficial de la UCI (conjunto 697, `ucimlrepo.fetch_ucirepo(id=697).variables`, descargada el 16 de noviembre de 2026) y traducciones al español hechas para esta tesis. Programas: los 16 del experimento. Cada lista cubre todos los códigos del CSV original, y cada código tiene grupo en la configuración de variables |
| Qué no se hace | No se balancea, no se reentrena, no se escribe en `data/` y no se cambian los notebooks |

#### Resultado (Issue 64)

Prueba de equivalencia, el 16 de noviembre de 2026. Los 842 estudiantes de prueba, tomados del CSV original sin las columnas del segundo semestre ni `Target`, pasan por el flujo. Su `student_id` es la posición de la fila, como en el 4.1. El flujo acepta a 734 y rechaza a 108, todos por nota 0 en el primer semestre. Sin ninguna diferencia:

- las 25 variables coinciden con las del notebook 4.2;
- el riesgo coincide con el del modelo A del notebook 5.2;
- el puntaje base, el puntaje y las piezas SHAP coinciden con los del notebook 6.1;
- la tabla coincide con la de la demostración, sin el resultado real.

Preparar a un estudiante solo da lo mismo que prepararlo en el lote. Las huellas sha256 de los 969 archivos de `data/` son idénticas antes y después.

### 5.10 Demostración, versión 2 (Issue 66)

**Contexto.** La aplicación del paso 8 (`notebooks/7-deploy/experimento_a_uci/app.py`) se ajusta para presentarla a un equipo de bienestar y se le agrega la carga de estudiantes nuevos de la sección 5.9. **Es una simulación, no un sistema de producción**, y se mantiene lo más simple posible.

| Tema | Qué se hace |
| --- | --- |
| Posibilidad de error | Recuadro en la lista con el Recall y la Precision al 10 % y el porcentaje de desertores no detectados. Se calcula siempre con el conjunto de prueba, el único donde se sabe quién desertó, y se ve con las dos fuentes de estudiantes |
| Explicación SHAP | Nota siempre visible en la ficha: los valores SHAP muestran lo que miró el modelo, no las causas de la deserción. El puntaje en log-odds pasa al detalle técnico |
| Riesgo alto | Umbral fijo: el riesgo del último de los 73 llamados en la prueba (sección 5.2, decisión 5), calculado desde los datos. Se marca a todo estudiante con riesgo igual o mayor, también a los cargados, porque es más grave dejar sin marcar a un estudiante de riesgo alto que marcar una falsa alarma. Se descartó marcar el 10 % de cada lote: con lotes pequeños marca a uno o a nadie, y la marca de un estudiante dependería de los demás |
| Carga de estudiantes nuevos | Pantalla nueva: descargar la plantilla, subirla llena y calificarla con `score_new_students` (sección 5.9). Muestra aceptados, "N de M con riesgo alto" y rechazados con su motivo. Distingue tres errores: archivo que no se puede leer, `validate` (en español, tal cual) y error interno del cálculo. Un selector en la barra lateral elige la fuente de la lista y la ficha; el resultado real solo se ofrece con la prueba |
| Qué no se hace | No se escribe en disco ni en `data/`: la plantilla se descarga desde memoria y el archivo subido se lee en memoria. No se reentrena. `score_new_students` no cambia (sin `model=None` por ahora): el modelo se carga una vez por archivo subido |

#### Resultado (Issue 66)

Verificación del 17 de noviembre de 2026, con el conjunto de prueba (734 estudiantes, 39 desertores):

- Posibilidad de error: Recall al 10 % de 64 % (25 de 39), Precision al 10 % de 34 % (25 de 73) y 36 % de desertores no detectados (14 de 39).
- Riesgo alto: el umbral es 11,0 % y marca exactamente a los mismos 73 llamados, sin empates (el puesto 74 tiene 10,4 %).
- La plantilla de ejemplo da 8 aceptados y 6 rechazados, y la lista y la ficha los muestran sin errores.

Las huellas sha256 de los 969 archivos de `data/` son idénticas antes y después.

### 5.11 Demostración, versión 3 (Issue 83)

**Contexto.** En la revisión del 24 de noviembre de 2026, la directora encontró poco intuitiva la navegación de la versión 2: el usuario cargaba sus estudiantes en una pantalla, buscaba los resultados en otra y cambiaba a mano la fuente de datos en la barra lateral. Pidió simplificar el recorrido de quien carga estudiantes para obtener su riesgo, y agregar una página con la descripción del modelo, una introducción corta y las cifras de configuración y de error. **Sigue siendo una simulación, no un sistema de producción.**

| Tema | Qué se hace |
| --- | --- |
| Estructura | Dos páginas, cada una en su archivo de `notebooks/7-deploy/experimento_a_uci/paginas/`: «Inicio», la página por defecto, y «Predecir mis estudiantes». Las piezas comunes están en `comun.py`, y `app.py` solo arma la navegación. Se eliminan el selector de fuente de la barra lateral, la lista y las fichas de los estudiantes de prueba y la opción "Mostrar el resultado real"; los estudiantes de prueba solo se usan para las cifras de error de Inicio |
| Inicio | Qué es (simulación con datos públicos de una universidad de Portugal); manual de uso de 4 pasos, con un enlace a Predecir; el modelo (Gradient Boosting sin balanceo y sin variables financieras; 25 variables: 24 del estudiante y una que indica el momento de la predicción; estudiantes de entrenamiento y de prueba; cómo se eligió, con la regla del error estándar y sin diferencia significativa entre los cinco finalistas según el notebook 5.5); la configuración (umbral de "Riesgo alto" y riesgo de partida); la posibilidad de error, con Average Precision y ROC AUC en un desplegable técnico; y cómo leer SHAP: muestra lo que miró el modelo, no las causas del abandono académico temprano |
| Predecir | Todo el flujo en una página: paso 1, descargar la plantilla; paso 2, subirla, con el resumen "N de M aceptados y R rechazados" y los motivos en un desplegable; paso 3, la lista de riesgo ordenada de mayor a menor, seleccionable, con "Riesgo alto" resaltado y el botón del Excel de resultados. La ficha del estudiante aparece debajo al seleccionar una fila |
| Ficha | La de la versión 2 (riesgo, lo que más lo sube y lo baja, nota SHAP visible y detalle técnico), como una función que recibe la fila del estudiante |
| Sesión | Los resultados de la carga y el estudiante elegido quedan en la sesión: al ir a Inicio y volver siguen ahí, con "Archivo cargado: x.xlsx". Subir otro archivo los reemplaza. La ficha se dibuja desde una clave de sesión propia, que la selección de la tabla actualiza |
| Cifras | Ninguna se escribe a mano. `test_figures` (`demostracion.py`) las calcula desde los archivos guardados del conjunto de prueba, y `describe_model_a` (`inferencia.py`) las lee del modelo guardado y de los finalistas del notebook 5.3. Una prueba las compara con las de los notebooks 4.1, 4.2, 5.2, 5.3 y 5.4 |
| Términos | Los textos nuevos o modificados usan los del informe: abandono académico temprano, casos y contacto. El recuadro de error mantiene su cálculo y adapta solo sus términos ("Casos detectados"). En la ficha, la columna del sentido de cada pieza se llama "Sentido" y la fila del resto, "suma de las otras N variables". El motivo de rechazo de la nota 0 dice "abandono académico temprano del periodo 1" |
| Excel de resultados | Una fila por estudiante aceptado, en el orden de la lista: `student_id`, riesgo en porcentaje, "Riesgo alto" (Sí o No) y puesto. Se arma en memoria con `results_excel` |
| Qué no cambia | El modelo, la validación del archivo, la preparación y la inferencia, el umbral de "Riesgo alto" y la plantilla de Excel. No se escribe en disco ni en `data/`, y no se actualizó ninguna librería. La página de resumen del grupo y la plantilla con más perfiles de ejemplo van en una Issue posterior |

#### Resultado (Issue 83)

Verificación del 26 de noviembre de 2026:

- Inicio: las cifras coinciden con las de los notebooks. En la prueba, 64 % de casos detectados (25 de 39), 34 % de aciertos entre los de riesgo alto (25 de 73) y 36 % de casos que se escapan (14 de 39); Average Precision de 0,484 y ROC AUC de 0,908; umbral de "Riesgo alto" de 11,0 % y riesgo de partida de 4,9 %; 3.367 estudiantes de entrenamiento y 842 de prueba (734 al cerrar el primer semestre).
- Con la plantilla de ejemplo: 8 de 14 aceptados, 6 rechazados con su motivo y 3 con riesgo alto, en la misma página de la carga. La ficha se abre debajo, el Excel de resultados se descarga y, al ir a Inicio y volver, los resultados siguen ahí.
- La revisión visual del autor, con la selección de filas en el navegador, quedó aprobada.

Las huellas sha256 de los 969 archivos de `data/` son idénticas antes y después.

### 5.12 Demostración: resumen del grupo y plantilla con 100 perfiles (Issue 89)

**Contexto.** En la revisión de la demostración, la directora pidió una página con un resumen descriptivo del grupo que el usuario carga (no de los estudiantes de prueba) y una plantilla con más perfiles de ejemplo, para que la demostración muestre un grupo realista. **Sigue siendo una simulación, no un sistema de producción.**

| Tema | Qué se hace |
| --- | --- |
| Plantilla con 100 perfiles | 100 estudiantes reales del conjunto de prueba al cerrar el primer semestre (734), con identificadores inventados del 100001 al 100100, más las 6 filas inventadas con errores de siempre (del 900009 al 900014): 106 filas. Se usan los de prueba porque el modelo no los vio, así que su riesgo es el que daría a un estudiante nuevo. Las 8 filas válidas inventadas de la versión anterior (del 900001 al 900008) desaparecen |
| Muestra estratificada | Por el grupo de riesgo guardado del notebook 5.2, no por el resultado real. El grupo de riesgo alto son los 73 primeros según `modelo_A` al llamar al 10 % con `top_ranked`, y el resto, los otros 661. Con un solo `np.random.default_rng(42)` se sortean, sin reemplazo, primero 10 del grupo de riesgo alto y luego 90 del resto. Así la muestra conserva el 10 % de riesgo alto de la prueba: con un sorteo simple de 100 al azar salían solo 5 de riesgo alto |
| Archivo y generador | Los perfiles se guardan en `conf/data_preparation/perfiles_ejemplo_uci.csv`, versionado, con `student_id` y las 23 columnas de la plantilla, tal como vienen en el CSV original de la UCI. Se generó una sola vez con `src/pipelines/feature_pipeline/perfiles_ejemplo.py` (`build_example_profiles`), que lee `data/` sin escribir en ella. La plantilla lee el CSV, así que se arma sin `data/` en la integración continua |
| Licencia y nota | El conjunto de la UCI tiene licencia CC BY 4.0, que permite redistribuirlo con atribución. La hoja «instrucciones» y el paso 1 del manual de Inicio dicen que son "perfiles reales del conjunto público de la UCI (Realinho y colaboradores, 2022), con identificadores inventados" |
| Página «Resumen del grupo» | Tercera página de la navegación (`paginas/resumen.py`), con enlaces desde el manual de Inicio y desde el paso 3 de Predecir. Usa la carga guardada en la sesión; sin archivo, o si el último dio error, muestra un mensaje con el enlace a Predecir. Arriba: estudiantes en el archivo, aceptados, rechazados y riesgo alto, con su porcentaje de los aceptados. Luego, la distribución del riesgo y la comparación de los de riesgo alto con el resto. Solo describe al grupo cargado y nunca usa el resultado real. Los cálculos están en funciones de `demostracion.py` sin Streamlit (`group_summary`, `risk_histogram`, `group_comparison` y `format_median`), probadas también con 0 aceptados, ninguno de riesgo alto y uno solo |
| Histograma | Tramos de 1 punto porcentual hasta el 20 % y una última barra con "20 % o más", dibujados con altair (ya instalado con Streamlit, así que `uv.lock` no cambia), con la línea del umbral de "Riesgo alto" rotulada. Con tramos de 2,5 puntos de 0 a 100 %, la primera barra tenía 63 de los 100 estudiantes y 25 de las 40 barras quedaban vacías; con tramos de 1 punto, la barra mayor tiene 31 estudiantes y se ve el detalle alrededor del umbral. Corrección tras la revisión visual: las barras se rellenan desde 0 (`y2 = 0`), el eje vertical empieza en 0 con marcas enteras, el horizontal marca "0 %", "5 %", "10 %", "15 %" y "20 %", y el tramo abierto va en un tono más claro del mismo azul, con su rótulo "20 % o más" encima |
| Comparación | Medianas de tres variables en los de riesgo alto y en el resto, con el tamaño de cada grupo en el encabezado: materias aprobadas en el primer semestre (la de mayor peso SHAP en el segundo semestre, notebook 6.1), nota promedio del primer semestre y edad al ingresar (la variable de ingreso de mayor peso SHAP). Se descartaron la vía de ingreso, al revisar la propuesta; la nota de admisión, porque casi no difiere entre los grupos (124,75 frente a 126,20) y su peso SHAP es bajo, y el sexo, por ser una variable sensible (el modelo sin sexo queda como trabajo futuro). Una nota dice que la tabla describe al grupo y que, con pocos estudiantes de riesgo alto, sus cifras cambian mucho |
| Hoja «instrucciones» | Términos del informe: "riesgo de abandono académico temprano", "el diseño lo trata como abandono académico temprano del periodo 1" (como el motivo de rechazo) y "priorizar el contacto" |
| Qué no cambia | El modelo, la validación, la preparación, la inferencia y el umbral de "Riesgo alto". Las páginas Inicio y Predecir solo cambian en las cifras de la plantilla y en los enlaces a la página nueva. No se escribe en `data/` ni cambia `uv.lock` |

#### Resultado (Issue 89)

Verificación del 26 de noviembre de 2026:

- Plantilla de ejemplo: 106 filas, 100 aceptados, 6 rechazados con su motivo y 10 de riesgo alto, que son exactamente los 10 del grupo de riesgo alto del 5.2. El riesgo de los 100 coincide con el guardado del 5.2 (diferencia máxima de 0). Solo como control, porque la app no lo muestra: entre los 100 hay 6 casos reales, 4 de ellos entre los de riesgo alto.
- `build_example_profiles` reproduce exactamente el CSV versionado, y sus filas son las del CSV original de la UCI.
- Resumen del grupo con la plantilla de ejemplo: riesgo mediano de 1,98 % y 7 estudiantes en la barra de "20 % o más". Medianas de los de riesgo alto (10) frente al resto (90): materias aprobadas en el primer semestre, 40 % frente a 94 %; nota promedio del primer semestre, 10,6 frente a 12,8; edad al ingresar, 22 frente a 20.
- La página no se rompe con 0 aceptados, sin ningún estudiante de riesgo alto ni con uno solo.
- La revisión visual del autor quedó aprobada, después de la corrección del histograma.

Las huellas sha256 de los 969 archivos de `data/` son idénticas antes y después.

### 5.13 Sensibilidad del balanceo: SMOTENC con 0,50 frente a 0,25 (Issue 91; fijada el 26 de noviembre de 2026, antes de ejecutar)

**Contexto.** La directora pidió comprobar cómo rinden los modelos con balanceo con una proporción mayor de SMOTENC. En el notebook 5.3, SMOTENC creó un desertor por cada cuatro no desertores (`sampling_strategy` = 0,25; sección 5.5, decisión 3), y los modelos sin balanceo rindieron igual o mejor. El análisis va en el notebook nuevo 5.7 y se limita a lo mínimo que responde la pregunta.

| Tema | Qué se hace |
| --- | --- |
| Candidatos nuevos | Los 6 algoritmos del 5.3 con SMOTENC y `sampling_strategy` = 0,50 (`con_balanceo_050__<algoritmo>`). Todo lo demás igual: `k_neighbors` = 5, semilla 42, las mismas variables, las mismas cuadrículas de perillas y la misma búsqueda interna en cada pliegue. `build_model` y `correct_probability` reciben la proporción en `balance_ratio`, que vale 0,25 si no se indica otro valor, así que lo existente no cambia |
| Corrección de porcentajes | La de la sección 5.5, decisión 4, dividiendo entre 0,50 en lugar de 0,25 |
| Validación cruzada | Los mismos 30 pliegues del 5.3 (10 grupos × 3 repeticiones), comprobado con una aserción. Cada repetición se guarda en su archivo y se carga si ya existe |
| Tabla de la validación cruzada | Average Precision y Recall al 10 %, con su promedio y su error estándar corregido (Nadeau y Bengio, 2003), de las 3 versiones de cada algoritmo: sin balanceo, 0,25 y 0,50. Las dos primeras se leen de lo guardado por el 5.3 |
| Comparación formal | Solo 0,50 frente a 0,25, por algoritmo y emparejada por pliegue: diferencia promedio (0,50 menos 0,25), valor p de la prueba t corregida (`corrected_p_value` con 10 grupos) y corrección de Holm sobre las 6 comparaciones de cada métrica. Hay diferencia si el valor p de Holm es menor que 0,05. Las diferencias frente a sin balanceo solo se muestran, sin prueba |
| Conjunto de prueba | Los 6 modelos con 0,50 se entrenan con todo el entrenamiento. Tabla con Average Precision, ROC AUC, Recall al 10 %, pendiente de calibración y riesgo promedio corregido de las 18 versiones en el segundo semestre; las 12 de 0,25 y sin balanceo se leen de lo guardado por el notebook 5.4. Es el cuarto uso del conjunto de prueba, descriptivo: la prueba no elige |
| Orden | Por algoritmo, en el orden de simplicidad de la sección 5.5, decisión 9; dentro de cada uno, sin balanceo, 0,25 y 0,50 |
| Fuera de esta Issue | Brecha entre entrenamiento y validación, métricas por clase, remuestreo y comparaciones en la prueba. Se pueden agregar después con los archivos guardados |
| Archivos nuevos en `data/07_model_output/` | `sensibilidad_balanceo_050/` con los 36 archivos por repetición (métricas y predicciones de cada candidato y repetición, en el formato del 5.3); `uci_cv_balanceo_050_metricas.parquet` y `uci_cv_balanceo_050_predicciones.parquet` (consolidados), y `uci_prueba_balanceo_050_predicciones.parquet` (prueba de los 6 modelos con 0,50, con la probabilidad corregida y sin corregir). Si un archivo ya existe se carga; nunca se sobrescribe |
| Lectura | Se escribe después de ejecutar, con las cifras. No se fija de antemano si cambia el modelo elegido |
| Qué no cambia | La demostración, los notebooks existentes, los archivos existentes de `data/` y `uv.lock` |
| Agregado después de ver las Tablas 1 a 4 | Tabla 5, pedida por el autor el 26 de noviembre de 2026: 0,50 frente a 0,25 en la prueba para los 6 algoritmos, y 0,50 y 0,25 frente a sin balanceo solo para el Gradient Boosting, en Average Precision y Recall al 10 %, con el remuestreo pareado del notebook 5.5 (2.000 pruebas alternativas, semilla 42), intervalo por percentiles y Holm sobre las 6 comparaciones (o las 2 del Gradient Boosting) de cada métrica. Usa las predicciones guardadas y no escribe archivos |

#### Resultado (Issue 91)

Verificación del 26 de noviembre de 2026: los pliegues son los del 5.3; con 0,50, SMOTENC deja 0,4998 y 0,5 desertores por cada no desertor en cada momento; cada candidato tiene sus 30 mediciones, y el Gradient Boosting sin balanceo reproduce en la prueba las cifras del 5.4 (0,641 en Recall al 10 % y 0,484 en Average Precision).

- **Validación cruzada, 0,50 frente a 0,25:** ninguna diferencia significativa. Los valores p de Holm son de 0,071 o más en Average Precision (el menor, el del Random Forest: −0,036, con 0,012 sin corregir) y de 1,000 en Recall al 10 %. Todas las diferencias son menores que un error estándar del mejor promedio (0,044 en Average Precision y 0,037 en Recall al 10 %). Cuando hay movimiento, es hacia un rendimiento algo menor con 0,50: en 4 de los 6 algoritmos en Average Precision y en los 6 en Recall al 10 %.
- **Frente a sin balanceo (descriptivo):** con 0,50, la regresión logística, el Random Forest, el Gradient Boosting y XGBoost quedan por debajo en las dos métricas (de −0,003 a −0,042 en Average Precision). La red neuronal queda por encima (+0,066) y el árbol de decisión, apenas (+0,009); los dos parten de los promedios más bajos (0,365 y 0,367) y siguen lejos de los mejores (0,431 y 0,375).
- **El modelo elegido no cambia.** El mejor promedio sigue siendo XGBoost con 0,25 (0,521; umbral de 0,477). El Gradient Boosting (0,502) y XGBoost (0,503) con 0,50 quedan dentro del umbral, pero son las versiones menos simples del orden acordado; la regla sigue eligiendo el Gradient Boosting sin balanceo (0,516).
- **Prueba (descriptiva, cuarto uso; 39 desertores, un desertor mueve el Recall al 10 % en 0,026):** el Gradient Boosting encuentra los mismos 25 desertores con las tres versiones, pero su Average Precision baja de 0,484 a 0,435 y 0,409, y su ROC AUC, de 0,908 a 0,862 y 0,849, al aumentar el balanceo. Entre algoritmos, los cambios no siguen un patrón fijo.
- **Riesgo promedio en la prueba (5,3 % real):** sin balanceo, de 4,7 % a 5,4 %. Los ensambles de árboles con balanceo (Random Forest, Gradient Boosting y XGBoost) lo subestiman aun con la corrección: de 2,6 % a 3,5 % con 0,25, y de 2,0 % a 2,2 % con 0,50.
- **Comparaciones en la prueba (Tabla 5, agregada después de ver las Tablas 1 a 4):** remuestreo pareado del 5.5 (2.000 pruebas alternativas, semilla 42) sobre las predicciones guardadas. Ninguna de las 16 comparaciones muestra una diferencia con el criterio del 5.5. En 0,50 frente a 0,25, los valores p de Holm son de 1,000 en Average Precision (diferencias de −0,026 a +0,037) y de 0,990 o más en Recall al 10 % (de −0,103 a +0,128). En el Gradient Boosting frente a sin balanceo, 0,25 queda en −0,049 en Average Precision (de −0,118 a +0,021; valor p de 0,159), como en el 5.4, y 0,50 en −0,075, con un intervalo que excluye el cero (de −0,147 a −0,003) y valor p de 0,043, pero de 0,086 con Holm; en Recall al 10 %, las dos diferencias son 0,000.
- **Conclusión:** con 0,50 se mantiene la conclusión del 5.3; el balanceo no mejora el ordenamiento de la lista y empeora el riesgo promedio.

Las huellas sha256 de los 969 archivos existentes de `data/` son idénticas antes y después, y se agregaron 39 archivos nuevos en `data/07_model_output/` (los de la tabla anterior).

### 5.14 Verificación del pipeline balanceado con el orden de la directora (Issue 95; fijada el 29 de noviembre de 2026, antes de ejecutar)

**Contexto.** La directora propone este orden para los modelos con balanceo: 1) escalar las numéricas; 2) SMOTENC con las categóricas declaradas; 3) dummies de las categóricas; 4) modelo. En los notebooks 5.3, 5.4 y 5.7, `PeriodSMOTENC` escala las numéricas por dentro solo para buscar vecinos, devuelve los registros creados a la escala original, y después el preprocesador escala y crea los dummies. El notebook nuevo 5.8 comprueba con los 6 algoritmos balanceados (0,25) que el pipeline funciona con el orden exacto de la directora y si los resultados cambian.

| Tema | Qué se hace |
| --- | --- |
| Variante | `escalar_primero__<algoritmo>`: `NumericScaler` (`StandardScaler` en las 11 numéricas, ajustado solo con los estudiantes reales de cada parte de entrenamiento) → `PeriodSMOTENC(normalize=False)` por momento, con las mismas categóricas declaradas → preprocesador sin volver a escalar (`scale=False`), con los mismos dummies → modelo. Se arma con `build_model(..., balance=True, scale_first=True)`. `normalize`, `scale` y `scale_first` valen, si no se indica otro valor, lo que reproduce el pipeline actual, así que lo existente no cambia |
| Una sola diferencia | Cambia solo el orden. Quedan igual a propósito: perillas y cuadrículas, proporción 0,25, `k_neighbors` = 5, semillas, los 30 pliegues del 5.3, `min_frequency` = 30, las variables de sí o no (una columna 0/1, declaradas como categorías en SMOTENC), el relleno con 0 de la regresión logística y la red neuronal y la corrección de probabilidades (sección 5.5, decisión 4). Si cambiara algo más, una diferencia no se podría atribuir al orden |
| Consecuencias propias del orden | Los vecinos se buscan con la escala de todo el entrenamiento (los dos momentos juntos) y no con la de cada momento, y el escalado que recibe el modelo se ajusta solo con reales, no con reales y creados. A los árboles solo les llega la primera |
| `drop='if_binary'` | Da lo mismo que `drop=None`: ninguna de las 8 categóricas tiene dos niveles en el entrenamiento (la que menos tiene es `estado_civil`, con 3; su nivel más pequeño, 137 registros) y las 6 de sí o no no pasan por el codificador |
| Validación cruzada | Los 6 algoritmos con la variante en los mismos 30 pliegues del 5.3. Tabla con Average Precision, ROC AUC y, al 10 %, Recall, Precision y F1-score de los desertores (promedio y error estándar corregido) de las 3 versiones; sin balanceo y actual se leen del 5.3 |
| Comparaciones formales | Variante menos actual, en Average Precision y Recall al 10 %: en la validación cruzada, prueba t corregida (Nadeau y Bengio, 2003) con su intervalo; en la prueba, remuestreo pareado del 5.5 (2.000 pruebas alternativas, semilla 42). Holm sobre las 6 comparaciones de cada métrica. Las demás métricas son descriptivas |
| Criterio de diferencia | El de los notebooks 5.5 y 5.7: valor p de Holm menor que 0,05, intervalo del 95 % que excluye el cero y diferencia, en valor absoluto, mayor que 0,044 en Average Precision o 0,037 en Recall al 10 % |
| Conjunto de prueba | Las 18 versiones: Average Precision, ROC AUC, pendiente de calibración, riesgo promedio corregido; al 10 % (73 marcados), Recall, Precision y F1-score; y con el corte de 0,5 sobre la probabilidad sin corregir, marcados, detectados, Recall, Precision y F1-score. Es el quinto uso del conjunto de prueba, descriptivo |
| Controles | Antes de la corrida, los 6 algoritmos actuales deben reproducir el 5.3 en el pliegue 0 de la repetición 0 (Gradient Boosting con balanceo: Average Precision 0,6886). El balanceo con el orden de la directora se revisa en las 30 partes de entrenamiento: proporción, creados sin vacíos y dentro del rango de los desertores reales del momento, primer semestre vacío en el periodo 1 y categorías existentes |
| Archivos nuevos en `data/07_model_output/` | `verificacion_escalar_primero/` (36 archivos por candidato y repetición, en el formato del 5.3), `uci_cv_escalar_primero_metricas.parquet`, `uci_cv_escalar_primero_predicciones.parquet` y `uci_prueba_escalar_primero_predicciones.parquet`. Nunca se sobrescriben: si existen los 39 se cargan, y si existe solo una parte el notebook se detiene |
| Qué no cambia | El modelo final (sin balanceo, sin SMOTENC), los resultados de los notebooks 5.3, 5.4 y 5.7, la demostración, los archivos existentes de `data/` y `uv.lock`. Si alguna diferencia resultara relevante, se revisaría con la directora antes de reemplazar el pipeline |
| Agregado después de ver las Tablas 1 a 5 | Pedido por el autor el 29 de noviembre de 2026: en la Tabla 1, marcados, detectados, Recall, Precision y F1-score de los desertores con el corte de 0,5 sobre la probabilidad sin corregir, con su promedio por pliegue y su error estándar corregido, para las 3 versiones. Se calculan con las predicciones guardadas, sin reentrenar ni escribir archivos, y son descriptivos, sin prueba formal |

#### Resultado (Issue 95)

Verificación del 29 de noviembre de 2026: los pliegues son los del 5.3; los 6 algoritmos actuales reproducen el 5.3 en el pliegue de control (Gradient Boosting: 0,6886); el balanceo con el orden de la directora pasa todos los controles en las 30 partes y los 2 momentos (de 0,2497 a 0,25 desertores por no desertor); cada candidato tiene sus 30 mediciones, y el Gradient Boosting sin balanceo reproduce en la prueba las cifras del 5.4.

- **Validación cruzada, orden de la directora frente al actual:** ninguna de las 12 comparaciones muestra una diferencia. Average Precision de −0,012 a 0,000 y Recall al 10 % de −0,010 a +0,013, todas por debajo de los umbrales (0,044 y 0,037), con intervalos que incluyen el cero y valores p de Holm de 0,760 o más. ROC AUC, Precision y F1-score al 10 % difieren 0,009 o menos. En el Gradient Boosting, −0,007 en Average Precision y −0,002 en Recall al 10 %.
- **Corte de 0,5 en la validación cruzada (descriptivo, agregado después de ver las Tablas 1 a 5):** los dos órdenes marcan y detectan casi lo mismo: por grupo, 0,5 marcados o menos de distancia y 0,2 detectados o menos; Recall, 0,011 o menos. Gradient Boosting: 13,8 y 14,2 marcados, 7,2 detectados, Recall de 0,465 y 0,467. Red neuronal: 20,0 y 19,5 marcados, Recall de 0,508 y 0,500. Sin balanceo marcan a muy pocos (Gradient Boosting, 7,2 por grupo, con Recall de 0,312; Random Forest, 0,1, sin detectados). El mayor Recall con balanceo sale de marcar a más estudiantes: marcando al 10 % (unos 29 por grupo), el Gradient Boosting sin balanceo llega a 0,663.
- **Prueba (descriptiva, quinto uso; 39 desertores):** ninguna de las 12 comparaciones muestra una diferencia (Average Precision de −0,017 a +0,012 y Recall al 10 % de −0,026 a 0,000, con Holm de 1,000). El Gradient Boosting encuentra los mismos 25 de los 39 desertores con los dos órdenes; XGBoost y la red neuronal, uno menos. Con el corte de 0,5, las dos versiones marcan y detectan casi lo mismo (Gradient Boosting: 29 o 30 marcados, 15 detectados); la distancia es mayor en el Random Forest (19 y 22 marcados) y la red neuronal (62 y 54).
- **Frente a sin balanceo:** con los dos órdenes, cada algoritmo con balanceo queda por debajo de su versión sin balanceo en Average Precision en la prueba, e igual o por debajo en Recall al 10 %, y subestima el riesgo promedio (de 2,6 % a 5,1 %, frente a 5,3 % real). Con el corte de 0,5, el Random Forest sin balanceo no marca a nadie, lo que muestra por qué el número de marcados se fija por la capacidad de contacto.
- **Conclusión:** el orden propuesto por la directora da resultados equivalentes al actual. Las conclusiones de los notebooks 5.3 y 5.7 y el modelo final (sin balanceo) no cambian. Como no hay ninguna diferencia, los resultados de los notebooks 5.3, 5.4 y 5.7 se mantienen.

Las huellas sha256 de los 1008 archivos existentes de `data/` son idénticas antes y después, y se agregaron 39 archivos nuevos en `data/07_model_output/` (los de la tabla anterior).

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
- Davison, A. C., & Hinkley, D. V. (1997). *Bootstrap methods and their application*. Cambridge University Press.
- Friedman, M. (1937). The use of ranks to avoid the assumption of normality implicit in the analysis of variance. *Journal of the American Statistical Association, 32*(200), 675–701.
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

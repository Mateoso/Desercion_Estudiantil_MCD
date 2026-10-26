# Plan de acción — Experimento A (conjunto de datos UCI, Portugal)

**Fecha:** 21 de octubre de 2026
**Estado:** decisiones de diseño aprobadas con la directora; pasos 0 a 5 completos; paso 6 en curso (decisiones en la sección 5.3).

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

Cada paso sigue el flujo de trabajo acordado: Issue → rama → notebook → Pull Request revisado por Ana.

| Orden | Paso | Notebook / documento | Entregable | Depende de |
| --- | --- | --- | --- | --- |
| 0 | Cerrar pendientes | — | Pull Request #18 (evidencia del Paso 2) cerrado o fusionado; rama del Paso 4 actual archivada como etiqueta | — |
| 1 | Documentar las decisiones de diseño | `docs/decisiones_diseno_experimento_a.md` (+ versión Word para Ana) | Las decisiones de la sección 1, con su evidencia | 0 |
| 2 | Construir la base de un registro por estudiante y semestre | `4-feat_eng/experimento_a_uci/4_1_base_persona_periodo.ipynb` | Base de 7.880 registros con identificador de estudiante, periodo y variable objetivo; aserciones que verifiquen 4.209 / 7.880 / 538 / 194; partición 80/20 por estudiante guardada en archivos separados | 1 |
| 3 | Ingeniería de variables | `4-feat_eng/experimento_a_uci/4_2_ingenieria_variables.ipynb` | Construcción desde cero (sección 3); revalidación en entrenamiento; resolución de la sección 4; preprocesador definido aquí y ajustado dentro de cada pliegue en el Paso 5 | 2 |
| 4 | Alinear la exploración con el diseño actual | Notas de actualización en los notebooks 2, 3.1, 3.2 y 3.3; notebook nuevo `3-analysis/experimento_a_uci/3_4_exploracion_objetivo_semestral.ipynb` | Etiqueta de archivo antes de modificar; notas junto a cada afirmación superada, sin borrar texto; exploración con la variable objetivo definitiva solo con entrenamiento; reglas heurísticas redefinidas; síntesis de qué se mantiene y qué cambia. Detalle en `docs/plan_alineacion_exploracion_experimento_a.md` | 3 |
| 5 | Líneas base y modelos, en dos etapas | `5-models/experimento_a_uci/5_1_seleccion_modelos.ipynb` | **Métrica principal: desempeño en el segundo semestre.** Etapa 1 (escenario A): entrenar solo con el periodo 2 frente a ambos periodos. Etapa 2: la forma ganadora en el escenario B. En cada una: regla heurística, regresión logística regularizada con selección (red elástica) y potenciación de gradiente; validación cruzada repetida agrupada por estudiante, con ajuste anidado de los modelos; curva de aprendizaje; pendiente de calibración (objetivo ≥ 0,9). Decisiones de ejecución en la sección 5.2 | 4 |
| 6 | Evaluación final | `5-models/experimento_a_uci/5_2_evaluacion_final.ipynb` | Una sola evaluación en el conjunto de prueba de los escenarios A y B; métricas del segundo semestre (principal) y del primero (referencia) con intervalos de confianza; calibración. Decisiones de ejecución en la sección 5.3 | 5 |
| 7 | Interpretación | `6-interpretation/experimento_a_uci/6_1_interpretacion.ipynb` | Importancia de variables por periodo (SHAP); desempeño del modelo por separado para hombres y mujeres y discusión de equidad; 5 a 10 casos de prueba explicados | 6 |
| 8 | Demostración | `7-deploy/` | Aplicación de Streamlit con casos del conjunto de prueba | 7 |
| 9 | Informe | `8-reports/` y PLANTILLA_INFORME_FINAL | Sección del Experimento A en el informe final | 6–7 |
| 10 | Experimento secundario (si hay tiempo) | `5-models/experimento_a_uci/5_3_objetivo_original.ipynb` | Ver sección 6 | 5 |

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

### Métricas acordadas

- Área bajo la curva de precisión y exhaustividad (métrica principal, por el desbalance), comparada contra la tasa base.
- Área bajo la curva ROC.
- Exhaustividad (recall) y precisión al señalar al 5 % y al 10 % de estudiantes con mayor riesgo (sección 5.2, decisión 5).
- Todas con intervalos de confianza y reportadas en total y por periodo. El periodo 2 es la cifra más cercana a la alerta temprana real.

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
- Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281.
- Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics, 7*, 91.

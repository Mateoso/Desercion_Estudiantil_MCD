# Decisiones de diseño — Experimento A (conjunto de datos UCI, Portugal)

**Autor:** Mateo Soto
**Directora:** Ana Isabel Oviedo Carrascal
**Fecha de las decisiones:** 21 de octubre de 2026
**Revisión con la directora:** 23 y 30 de octubre de 2026 (ver "Resultado de la asesoría"); 3 de noviembre de 2026 (ver "Resultado de la asesoría del 3 de noviembre de 2026"); 7 de noviembre de 2026 (ver la sección 5.8 del plan de acción)
**Issue:** #21

**Nota sobre los nombres (10 de noviembre de 2026).** Los notebooks usan desde la Issue D el glosario de `docs/revision_codigo_experimento_a.md`: Gradient Boosting (aquí "aumento de gradiente" o "potenciación de gradiente"), Random Forest ("bosque aleatorio"), Average Precision ("métrica principal" o "área bajo la curva de precisión y exhaustividad"), ROC AUC ("área ROC" o "área bajo la curva ROC"), Precision ("precisión"), Recall ("exhaustividad") y F1-score ("F1"). Este documento conserva los nombres originales como registro histórico. Los identificadores del código, como `aumento_gradiente` o `exhaustividad_10%`, no cambian.

---

## Para qué sirve este documento

Este documento registra las decisiones de diseño del Experimento A **antes de construir el modelo**. Cumple la misma función que un preregistro en investigación: fijar por escrito qué se va a predecir, con qué datos y bajo qué reglas, para que ninguna decisión se ajuste después a los resultados.

Cada decisión sigue la misma estructura:

1. **Contexto:** qué problema apareció.
2. **Decisión:** qué se eligió.
3. **Alternativas consideradas:** qué se descartó y por qué.
4. **Evidencia:** dónde se puede verificar.
5. **Consecuencias:** qué limita o qué obliga a hacer después.

**Convención sobre la evidencia.** Se distingue entre evidencia **verificada** (ya existe en un notebook fusionado en la rama principal) y evidencia **pendiente** (calculada durante el análisis exploratorio del 21 de octubre y que se reproducirá como celda de verificación en el notebook indicado). Ninguna decisión se apoya solo en cálculos fuera del repositorio.

### Breve recordatorio del conjunto de datos

Registros de 4.424 estudiantes de 17 programas de pregrado del Instituto Politécnico de Portalegre (Portugal), matriculados entre 2008/09 y 2018/19 (Realinho y colaboradores, 2022). Para cada estudiante hay datos de ingreso, sociodemográficos y de desempeño académico en el **primer y el segundo semestre** (materias inscritas, evaluaciones presentadas, materias aprobadas y nota promedio). La variable objetivo original clasifica a cada estudiante como desertor, matriculado o graduado al final de la duración normal de la carrera. **El conjunto de datos no registra cuándo ocurrió la deserción.**

---

## Resultado de la asesoría del 23 de octubre de 2026

| Tema | Resultado |
| --- | --- |
| Variable objetivo (decisiones 1 y 2) | **Aprobada** |
| Exclusión del programa 171 (decisión 3) | **Aprobada** |
| Diseño de un registro por estudiante y semestre (decisión 4) | **Ajustado:** el resultado central de la tesis es la predicción de la deserción en el **segundo semestre** (periodo 2). El periodo 1 es referencia y contexto |
| Variables financieras (decisión 6) | **Ajustada:** la directora duda de excluirlas, por su alto poder predictivo y porque la fuga de información no está confirmada. Se presentan como dos escenarios con el mismo peso |
| Estrategia de modelado | **Nueva decisión 9:** dos etapas, con el segundo semestre como métrica principal |

## Resultado de la asesoría del 30 de octubre de 2026

Se presentaron los resultados de los notebooks 5.1 y 5.2.

| Tema | Resultado |
| --- | --- |
| Variable objetivo y diseño de un registro por estudiante y semestre (decisiones 1, 2 y 4) | **Se mantienen** |
| Variables financieras (decisión 6) | **Resuelta:** el modelo principal no las usa; el modelo con ellas queda como análisis de sensibilidad |
| Evaluación por capacidad de llamadas y porcentajes de riesgo | **Valorada** por la directora; se mantiene |
| Estrategia de modelado | **Nueva decisión 10:** comparación ampliada con seis algoritmos, con y sin balanceo, y una segunda evaluación en el conjunto de prueba |
| Revisión de avances | En la asesoría semanal, con un resumen de una página |

## Resultado de la asesoría del 3 de noviembre de 2026

Se presentaron la comparación ampliada (notebook 5.3), la evaluación de finalistas (notebook 5.4) y el avance de la interpretación (notebook 6.1, secciones 1 a 17).

| Tema | Resultado |
| --- | --- |
| Tabla resumen | **Nueva:** precisión, exhaustividad, F1 y área ROC de cada modelo en entrenamiento, validación y prueba, separadas para quienes desertan y quienes no. El objetivo principal es evaluar al modelo frente a los desertores, no frente a todos los estudiantes |
| Validación cruzada | **Cambia a 10 grupos**, el valor habitual en la literatura. Se repite la comparación ampliada con 10 grupos × 3 repeticiones (sección 5.7 del plan de acción) |
| Modelos en la prueba | **Los 13 candidatos** se miden en el conjunto de prueba, de forma descriptiva; la prueba sigue sin elegir al ganador |
| Modelo final, presentación de la comparación y aporte metodológico | **En espera** de que la directora revise la tabla resumen |
| Equidad entre hombres y mujeres (incluido el modelo sin la variable sexo) y revisión de la variable objetivo original | **Opcionales**, solo si el tiempo lo permite |
| Código de referencia | La directora compartió una estructura de código como sugerencia, no como requisito. Se adoptan las métricas por clase, la tabla con entrenamiento, validación y brecha, la matriz de confusión y los 10 grupos. Se mantienen la partición y los grupos por estudiante, el corte por capacidad de llamadas, la selección por la métrica principal con la regla del error estándar y el balanceo por momento, por las razones de la sección 5.7 del plan |

---

## Resumen de decisiones

| Número | Decisión | Estado de la evidencia |
| --- | --- | --- |
| 1 | El modelo predice el riesgo de deserción en el semestre siguiente, no la deserción en algún momento de la carrera | Verificada |
| 2 | Deserción = nota promedio igual a cero por primera vez | Verificada |
| 3 | Se excluye el programa 171 por error de registro | Verificada |
| 4 | Un registro por estudiante y semestre; el resultado central es el segundo semestre | Verificada (notebook 4.1) |
| 5 | La predicción se hace al cierre de cada semestre para el semestre siguiente | Regla de diseño |
| 6 | Variables financieras: dos escenarios con el mismo peso | Verificada (notebooks 2 y 4.1) |
| 7 | Partición por estudiante y evaluación con validación cruzada | Verificada (notebooks 4.1, 5.1 y 5.2) |
| 8 | Experimento secundario con la variable objetivo original, si hay tiempo | Pendiente (notebook 5.5) |
| 9 | Modelado en dos etapas: forma de entrenar y luego aporte de las variables financieras | Verificada (notebooks 3.4 y 5.1) |
| 10 | Comparación ampliada: seis algoritmos, sin y con balanceo, y análisis complementarios (stacking y evaluación descriptiva en la prueba) | Verificada con 5 y con 10 grupos (notebooks 5.3 y 5.4) |

---

## Decisión 1. Qué predice el modelo

**Contexto.** La variable objetivo original indica si el estudiante desertó en algún momento de la carrera, pero no cuándo. Un modelo entrenado con ella responde "¿desertará algún día?", mientras que lo que necesitaría una universidad como la UPB es saber, semestre a semestre, quién está en riesgo de abandonar en el periodo siguiente para poder intervenir a tiempo.

**Decisión.** El modelo predice **el riesgo de que un estudiante deje de aprobar en el semestre siguiente**, usando solo la información disponible hasta ese momento. No se usa la variable objetivo original en el experimento principal.

**Alternativas consideradas.**

- *Usar la variable objetivo original:* descartada para el experimento principal, porque sin fecha de salida no permite responder la pregunta semestral. Se conserva como experimento secundario (decisión 8).

**Evidencia.** Verificada. Notebook 2, descripción del conjunto de datos: "El dataset no registra cuándo ocurrió la deserción" (Realinho y colaboradores, 2022).

**Consecuencias.** La variable objetivo se construye a partir del desempeño académico observado (decisión 2). El horizonte queda limitado a lo que el conjunto de datos observa: el primer año.

**Ajuste tras la asesoría del 23 de octubre.** El resultado central es la predicción de la deserción en el **segundo semestre**: con la información del ingreso y del primer semestre completo, ¿qué estudiantes dejarán de aprobar en el segundo? La predicción del primer semestre (solo con información de ingreso) se reporta como referencia.

---

## Decisión 2. Definición operativa de deserción

**Contexto.** Para construir una variable objetivo semestral hace falta una señal observable en cada semestre. La propuesta inicial fue considerar como desertores a quienes no tienen materias inscritas o no tienen notas.

**Decisión.** Un estudiante deserta en un semestre cuando su **nota promedio es igual a cero por primera vez** en ese semestre.

**Alternativas consideradas.**

| Alternativa | Por qué se descartó |
| --- | --- |
| Sin materias inscritas | Fuera del programa 171, todos los estudiantes activos en el primer semestre aparecen inscritos en el segundo: el criterio no identifica a nadie |
| Sin ninguna evaluación presentada (abandono puro) | Solo deja 16 casos nuevos en el segundo semestre: insuficiente para entrenar un modelo |
| Nota cero en cualquier semestre, sin exigir que sea la primera vez | 496 de los 690 estudiantes con nota cero en el segundo semestre ya la tenían en el primero; el modelo los "predeciría" trivialmente con la nota anterior e inflaría sus métricas |

**Evidencia.** Verificada.

- Notebook 2, sección "Ceros en las variables del 2do semestre": en los 4.424 registros, la nota es cero exactamente cuando no hay materias aprobadas (notebook 2). Esto es compatible con que la nota promedio solo considere materias aprobadas, pero el diccionario de datos no lo confirma.
- Notebook 2, sección "Nota 0: comparación entre el 1er y el 2do semestre": 194 estudiantes aprobaron algo en el primer semestre y nada en el segundo; 181 terminan como desertores, 13 siguen matriculados y ninguno se gradúa.
- Notebook 3.3, sección "El cero del 2do semestre": entre quienes aprobaron algo en el primer semestre, la nota cero en el segundo eleva la deserción oficial de 19,1 % a 93,3 %.

**Consecuencias.**

- La definición **mezcla dos comportamientos**: quien no se presentó a ninguna evaluación (abandono) y quien se presentó y reprobó todo (fracaso académico). Se declara como limitación.
- Hay algo de ruido en la etiqueta: de los 732 casos, 56 figuran como matriculados y 2 como graduados en la variable original (43 y 2 en el periodo 1; 13 y 0 en el periodo 2).
- Es coherente con la etiqueta original: entre el 92 % y el 93 % de los casos con nota cero son desertores oficiales, y ningún graduado pasa a nota cero en el segundo semestre.

---

## Decisión 3. Exclusión del programa 171

**Contexto.** En el programa 171 (Animación y Diseño Multimedia, 215 estudiantes), 180 personas aparecen con cero materias inscritas y nota cero en ambos semestres. De ellas, 75 figuran como graduadas, lo que no es académicamente posible sin materias inscritas.

**Decisión.** Se excluye el programa 171 completo. El universo queda en **4.209 estudiantes**.

**Alternativas consideradas.**

- *Conservar los registros con una bandera:* descartada, porque esos 180 estudiantes entrarían como desertores falsos en el primer semestre, y su variable objetivo no es confiable.
- *Excluir solo los 180 registros sin materias:* descartada, porque los 35 restantes del programa quedarían como un grupo pequeño y atípico, sin información curricular comparable.

**Evidencia.** Verificada. Notebook 2, sección "Registros sin unidades curriculares inscritas": los 180 registros sin materias inscritas pertenecen todos al programa 171, y 75 de ellos son graduados.

**Consecuencias.**

- Los casos con nota cero en el primer semestre bajan de 718 a 538, y los graduados mal clasificados como "sin notas" pasan de 77 a 2.
- **El evento del segundo semestre no cambia:** siguen siendo 194 casos. La exclusión elimina ruido sin reducir la población que más interesa predecir.
- Se pierde el 4,9 % del universo.

---

## Decisión 4. Un registro por estudiante y semestre, con un solo modelo

**Contexto.** Con la definición de la decisión 2, cada estudiante puede desertar en el primer semestre, en el segundo o en ninguno de los dos dentro del periodo observado.

**Decisión.** Se construye una base con **un registro por estudiante y por cada semestre en que está en riesgo de desertar** (en la literatura, diseño "persona-periodo" de análisis de supervivencia en tiempo discreto; Singer y Willett, 1993). Se entrena **un solo modelo** que incluye la variable "periodo".

| Periodo | Quiénes están en riesgo | Registros | Casos de deserción |
| --- | --- | --- | --- |
| Periodo 1: del ingreso al primer semestre | Todos los estudiantes | 4.209 | 538 (12,8 %) |
| Periodo 2: del primer al segundo semestre | Quienes aprobaron algo en el primer semestre | 3.671 | 194 (5,3 %) |
| **Total** | 4.209 estudiantes | **7.880** | **732 (9,3 %)** |

Un estudiante que deserta en el primer semestre aporta un registro y sale de la base, porque su evento ya ocurrió. Quien sigue activo aporta dos registros.

**Alternativas consideradas.**

| Alternativa | Por qué se descartó |
| --- | --- |
| Solo el paso del primer al segundo semestre (3.671 estudiantes, 194 casos) | Pocos casos para entrenar y evaluar con precisión; se conserva como resultado reportado por separado dentro del diseño elegido |
| Dos modelos, uno por periodo | El modelo del periodo 2 volvería a tener solo 194 casos |
| Variable objetivo original | Ver decisión 1 |

**Evidencia.** Verificada. Notebook 4.1, sección "Paso 3 · Base de un registro por estudiante y semestre": las aserciones confirman 4.209 estudiantes, 7.880 registros, 538 casos del periodo 1 y 194 del periodo 2.

**Consecuencias.**

- Los resultados se reportan en total y **por periodo**. El periodo 2 es la cifra más cercana a una alerta temprana real.
- Los 42 estudiantes con nota cero en el primer semestre que se recuperan en el segundo cuentan como evento del periodo 1 y salen de la base.
- Con 732 casos, el tamaño de muestra deja de ser la principal limitación del experimento (ver decisión 7).

**Ajuste tras la asesoría del 23 de octubre.** La base de un registro por estudiante y semestre se mantiene, pero el resultado central es el periodo 2 (194 casos; 155 en entrenamiento y 39 en prueba). Si el modelo se entrena solo con los registros del periodo 2 o con ambos periodos se decide con evidencia en la decisión 9.

---

## Decisión 5. Momento de la predicción

**Contexto.** Hay que definir en qué momento se hace cada predicción, porque eso determina qué variables se pueden usar sin incurrir en fuga de información (usar datos que todavía no existían al momento de predecir).

**Decisión.** **La predicción se hace al cierre de cada semestre para el semestre siguiente, y una variable de un semestre solo se usa cuando ese semestre terminó.**

| Periodo | Cuándo se predice | Información disponible |
| --- | --- | --- |
| Periodo 1 | Al ingreso | Variables de ingreso, sociodemográficas y de cohorte |
| Periodo 2 | Al cierre del primer semestre | Lo anterior + todo el desempeño del primer semestre |

**Alternativas consideradas.**

- *Predecir después de la inscripción del semestre en curso* (usando materias inscritas y homologadas del semestre que empieza): descartada. Rompe la simetría con la regla de no usar variables del segundo semestre y reduce el tiempo disponible para intervenir.

**Evidencia.** Regla de diseño, no requiere evidencia empírica. Se apoya en el criterio de disponibilidad temporal ya aplicado en el notebook 3.3 al excluir el bloque del segundo semestre.

**Consecuencias.**

- Ninguna variable del segundo semestre se usa como predictora: el segundo semestre solo aporta la etiqueta del periodo 2.
- En los registros del periodo 1, las variables del primer semestre todavía no existen: quedan como faltantes por diseño.
- Es esperable que el modelo prediga peor en el periodo 1 que en el periodo 2. Esa diferencia es en sí misma un hallazgo: cuantifica cuánto vale un semestre de información académica para anticipar la deserción.

---

## Decisión 6. Variables financieras: dos escenarios con el mismo peso

**Contexto.** La documentación ubica `Debtor` (deudor), `Tuition fees up to date` (matrícula al día) y `Scholarship holder` (becado) al momento de la matrícula, pero no lo confirma. Si se registraron al cierre del historial del estudiante, la causalidad se invierte: quien deserta deja de pagar y aparece como deudor. El modelo estaría usando una consecuencia de la deserción como si fuera un predictor. Se envió una consulta a los autores en octubre de 2026, sin respuesta a la fecha.

**Decisión inicial (21 de octubre).** Excluirlas del modelo principal y usarlas solo en un modelo de sensibilidad.

**Ajuste tras la asesoría del 23 de octubre.** La directora señaló que tienen un alto poder predictivo y que la fuga de información no está confirmada. Por eso **no hay modelo principal y modelo de sensibilidad, sino dos escenarios con el mismo peso**, entrenados y reportados de la misma forma:

| Escenario | Variables financieras | Qué responde |
| --- | --- | --- |
| A · Conservador | Sin ellas | Cuánto se puede predecir con certeza de que no hay fuga de información |
| B · Con información financiera | Con ellas | Cuánto se podría predecir si la situación financiera se registra en el momento correcto |

La diferencia entre ambos escenarios es en sí un resultado de la tesis. Si los autores confirman el momento de registro, se sabrá cuál de los dos es válido para estos datos.

**Alternativas consideradas.**

- *Incluirlas sin reservas:* descartada mientras no se confirme el momento de registro.
- *Excluirlas sin reservas:* descartada por su alto poder predictivo y porque la evidencia de fuga es indirecta.
- *Esperar la respuesta de los autores:* descartada como condición para avanzar.

**Evidencia.** Verificada.

- Notebook 2, sección "Variables financieras según la permanencia de los desertores": entre los desertores, la proporción de deudores es mayor en quienes siguieron activos hasta el segundo semestre (aproximadamente 24 %) que en quienes abandonaron en el primero (aproximadamente 9 %).
- Notebook 4.1, sección "Paso 4 · Evidencia de las variables financieras": tabla por momento de la deserción, sin el programa 171:

| Grupo | Estudiantes | Deudor | Matrícula no al día | Becado |
| --- | --- | --- | --- | --- |
| Deserta en el periodo 1 | 538 | 19,5 % | 34,6 % | 5,6 % |
| Deserta en el periodo 2 | 194 | 22,2 % | 29,9 % | 11,3 % |
| Sigue activo el primer año, deserta después | 665 | 24,1 % | 29,3 % | 11,4 % |
| Sigue matriculado | 701 | 10,0 % | 5,3 % | 16,8 % |
| Se gradúa | 2.111 | 4,5 % | 1,1 % | 37,9 % |

Poder predictivo en los registros del periodo 2 del conjunto de entrenamiento (notebook 4.2, verificación pendiente en el notebook 3.4):

| Variable | Deserción con la condición | Deserción sin la condición |
| --- | --- | --- |
| Matrícula no al día | 19,5 % | 3,9 % |
| Deudor | 12,7 % | 4,4 % |
| Becado | 2,1 % | 6,5 % |

Cómo se lee la tabla por momento de la deserción: si la matrícula no al día se hubiera registrado al ingreso, el problema financiero debería concentrarse en quienes desertan primero. En cambio, es casi igual sin importar cuándo desertaron (35 %, 30 % y 29 %). La variable sigue al resultado final, no al momento de la salida. Además, solo el 1,1 % de los graduados tiene la matrícula pendiente, coherente con un registro al cierre (graduarse suele exigir estar a paz y salvo).

**Consecuencias.**

- El escenario A pierde información socioeconómica directa; conserva la indirecta (nivel educativo y ocupación de los padres, desplazamiento, edad).
- **Recomendación para la UPB:** registrar la situación financiera con fecha en cada matrícula, para poder usarla sin riesgo de fuga de información.

**Resultado (notebook 5.1, 24 de octubre de 2026).** Con la configuración ganadora, agregar las variables financieras no cambia la predicción del segundo semestre: +0,003 en la métrica principal (intervalo de −0,026 a +0,033). Su información ya está contenida en el desempeño académico del primer semestre. La duda sobre la fuga de información deja de afectar el resultado central; ambos escenarios se siguen reportando en el notebook 5.2.

---

## Decisión 7. Partición de los datos y evaluación

**Contexto.** En el diseño de la decisión 4, un mismo estudiante puede tener dos registros. Si uno queda en entrenamiento y el otro en prueba, el modelo "conoce" a la persona cuando la evalúa y sus métricas se inflan.

**Decisión.**

- **Partición 80/20 por estudiante**, nunca por registro, estratificada en tres grupos: deserta en el periodo 1, deserta en el periodo 2, no deserta.
- **Validación cruzada repetida y agrupada por estudiante** como evaluación principal; el conjunto de prueba se usa una sola vez, al final.
- **Métricas:** área bajo la curva de precisión y exhaustividad (principal, por el desbalance), área bajo la curva ROC, exhaustividad y precisión en el umbral elegido. Todas con intervalos de confianza, en total y por periodo.

| | Estudiantes | Registros | Casos periodo 1 | Casos periodo 2 |
| --- | --- | --- | --- | --- |
| Entrenamiento | 3.367 | 6.304 | 430 | 155 |
| Prueba | 842 | 1.576 | 108 | 39 |

**Alternativas consideradas.**

- *Partición en tres conjuntos (entrenamiento, validación y prueba):* descartada; con pocos casos del periodo 2, validación y prueba quedarían con unos 28 casos cada uno y resultados muy inestables.
- *Reservar un conjunto adicional para la demostración:* descartada; la demostración usa casos del conjunto de prueba.

**Evidencia.** Partición verificada en el notebook 4.1, sección "Paso 5 · Partición 80/20 por estudiante" (semilla 42), con aserciones que confirman que ningún estudiante queda en ambos conjuntos. La señal suficiente que anticipó una simulación exploratoria se confirmó en el notebook 5.1: área bajo la curva ROC de 0,907 en validación cruzada y curva de aprendizaje cercana a su techo.

**Consecuencias.**

- El resultado del periodo 2 en prueba tiene solo 39 casos: se reporta con su intervalo de confianza y no como cifra única.
- Todas las transformaciones (escalado, agrupación de categorías) se ajustan solo con el conjunto de entrenamiento.
- El número máximo de variables se calcula con el criterio de Riley y colaboradores (2020) en el notebook 4.2.

**Resultado de la evaluación final (notebook 5.2, 25 de octubre de 2026).** El conjunto de prueba se usó una sola vez, con las reglas fijadas en la sección 5.3 del plan de acción. Intervalos del 95 % por remuestreo de estudiantes (2.000 pruebas alternativas). Segundo semestre: 734 estudiantes, 39 desertores.

| Medición | Valor | Intervalo | Lectura |
| --- | --- | --- | --- |
| Métrica principal del modelo sin variables financieras | 0,484 | 0,331 a 0,632 | Igual a la validación cruzada (0,502): sin sobreajuste |
| Modelo menos regla de aprobación | +0,093 | −0,016 a +0,185 | **No alcanza a confirmar**; mismo valor que en la validación cruzada (+0,091). Cerca de 0,02 se explica por cómo la métrica trata los empates de la regla |
| Modelo con variables financieras menos modelo sin ellas | −0,014 | −0,060 a +0,030 | No hay diferencia |
| Modelo con variables financieras menos regla de aprobación o deuda | +0,312 | +0,198 a +0,430 | **Confirma** |
| Calibración del modelo sin variables financieras | Pendiente de 1,144; riesgo promedio de 4,9 % frente a 5,3 % real | 0,941 a 1,423 | Porcentajes creíbles; el 20 % de mayor riesgo concentra el 82 % de los desertores |
| Desertores encontrados con 5, 37 y 73 llamadas | Modelo: 5, 16 y 25. Regla de aprobación: 2, 17 y 25 | — | La ventaja del modelo está en los primeros lugares de la lista |

Primer semestre (referencia; 842 estudiantes, 108 desertores): métrica principal de 0,363 sin variables financieras y 0,437 con ellas, frente a 0,212 de la regla "24 años o más".

**Actualización (31 de octubre de 2026).** Por sugerencia de la directora, el conjunto de prueba se usa una segunda vez para confirmar al ganador de la comparación ampliada (decisión 10). Este resultado se conserva tal cual.

---

## Decisión 8. Experimento secundario

**Contexto.** La variable objetivo original tiene más casos y permite compararse con la literatura, aunque no responde la pregunta semestral.

**Decisión.** Si el tiempo lo permite, se entrena un modelo secundario que predice **si el estudiante desertará en algún momento de la carrera**, usando información de ingreso y del primer semestre.

- **Datos:** 3.671 estudiantes. Se excluye a **todos** los que tienen nota cero en el primer semestre, sin mirar su resultado final.
- **Variable objetivo:** la original. Quienes siguen matriculados cuentan como "no desertó"; se hace un análisis de sensibilidad excluyéndolos.
- **Casos de deserción:** 846 (23 %).

**Alternativas consideradas.**

- *Excluir solo a quienes tienen nota cero en el primer semestre y además desertaron:* descartada, porque crea fuga de información. Los 45 estudiantes restantes con nota cero nunca desertan, y el modelo aprendería que la nota cero "protege".

**Evidencia.** Pendiente (notebook 5.5).

**Consecuencias.** Sus resultados son complementarios y no reemplazan al experimento principal.

---

## Decisión 9. Modelado en dos etapas

**Contexto.** Con el resultado central en el segundo semestre, el modelo cuenta con 155 casos de deserción en entrenamiento, no 585. El criterio de Riley y colaboradores (2020) baja de 33 a 68 parámetros a **11 a 23** (escenario central: 17), mientras que el diseño de variables del notebook 4.2 tiene 59.

| Base de entrenamiento | Casos | Parámetros máximos según Riley | Escenario central |
| --- | --- | --- | --- |
| Ambos periodos | 585 | 33 a 68 | 50 |
| Solo periodo 2 | 155 | 11 a 23 | 17 |

**Decisión.** El modelado se hace en dos etapas, siempre con el desempeño en el segundo semestre como métrica principal:

| Etapa | Configuraciones | Pregunta |
| --- | --- | --- |
| 1 | Entrenar solo con el periodo 2 frente a entrenar con ambos periodos; las dos en el escenario A | ¿Usar ambos periodos mejora la predicción del segundo semestre? |
| 2 | La forma ganadora, en el escenario B | ¿Cuánto agrega la información financiera? |
| Opcional | Variable objetivo original (decisión 8) | ¿Cómo se compara con la literatura? |

En cada configuración se prueban los mismos algoritmos: una regla heurística como línea base, regresión logística regularizada y potenciación de gradiente. La selección de variables se hace con **regularización con selección** (red elástica) dentro de la validación cruzada, y no con selección por pasos.

**Alternativas consideradas.**

- *Entrenar solo con el periodo 2, sin comparar:* descartada; perdería la evidencia de si el diseño por semestre ayuda, y con 155 casos el modelo podría no ser viable.
- *Selección de variables hacia adelante (por pasos):* descartada como método principal porque la literatura documenta que es inestable con pocos casos: pequeños cambios en la muestra cambian las variables elegidas (Heinze, Wallisch y Dunkler, 2018; Smith, 2018).

**Evidencia.** Notebook 3.4, sección 5: el presupuesto de parámetros es de 11 a 23 solo con el periodo 2 y de 33 a 68 con ambos periodos, y la prueba de razón de verosimilitudes de las interacciones con el periodo no muestra diferencias en el efecto de las variables de ingreso entre periodos (estadístico de 46,6 con 52 grados de libertad, valor p de 0,68). La comparación de la etapa 1 se hace en el notebook 5.1, con las reglas fijadas en la sección 5.2 del plan de acción.

**Consecuencias.**

- El modelo entrenado solo con el periodo 2 depende más de la penalización: el diseño tiene 59 parámetros y esa base soporta de 11 a 23. Se resuelve con regularización, no recortando variables a mano.
- Entrenar con ambos periodos supone que las variables de ingreso influyen de forma parecida en los dos; el notebook 3.4 lo revisó y no encontró diferencias.

**Resultado (notebook 5.1, 24 de octubre de 2026).** Reglas aplicadas tal como se fijaron en la sección 5.2 del plan de acción:

| Pregunta | Resultado | Decisión |
| --- | --- | --- |
| Forma de entrenar | Con aumento de gradiente, dos semestres menos solo el segundo: +0,008 (intervalo de −0,036 a +0,053). La calibración también empata | **Dos semestres**, por la regla de desempate; no se demostró que sea mejor |
| Algoritmo | Con dos semestres, aumento de gradiente menos regresión logística: +0,054 (intervalo de +0,005 a +0,103; gana en el 86 % de los grupos) | **Aumento de gradiente** |
| Frente a la referencia | Escenario A menos tasa de aprobación sola: +0,091 (intervalo de +0,031 a +0,151; gana en el 92 % de los grupos) | El modelo supera a la referencia |
| Contexto económico | Sin esas variables menos con ellas: +0,005 (intervalo de −0,013 a +0,023) | Se mantienen; no aportan ni perjudican |

La configuración ganadora queda en `data/07_model_output/uci_configuracion_ganadora.json` y se evalúa en el notebook 5.2.

---

## Decisión 10. Comparación ampliada: más algoritmos, balanceo y segunda evaluación

**Contexto.** En la asesoría del 30 de octubre de 2026, la directora sugirió comparar más algoritmos (árbol de decisión, bosque aleatorio, red neuronal y XGBoost), balancear las clases del conjunto de entrenamiento dentro de cada pliegue de la validación cruzada y vigilar el sobreajuste y el subajuste. Hasta ese momento no se había balanceado: los modelos de los notebooks 5.1 y 5.2 aprendieron con la proporción real de desertores, y el conjunto de prueba se había usado una vez.

**Decisión.** Se comparan 12 candidatos (6 algoritmos × sin balanceo y con balanceo) con validación cruzada repetida de 5 grupos × 5 repeticiones, agrupada por estudiante. El balanceo usa SMOTENC con una proporción fija de 0,25, por separado en cada momento y solo en la parte de entrenamiento de cada ronda; los porcentajes de los modelos balanceados se corrigen por momento. El ganador se elige con la regla del error estándar y se confirma en el mismo conjunto de prueba, en un segundo uso declarado. El detalle está en la sección 5.5 del plan de acción.

**Alternativas consideradas.**

| Alternativa | Por qué se descartó |
| --- | --- |
| Balancear sin comparar contra no balancear | La literatura de modelos de riesgo encontró que el balanceo no mejoró la discriminación y empeoró la calibración (van den Goorbergh y colaboradores, 2022). La comparación responde la pregunta con los datos del experimento |
| SMOTE básico | Inventa valores intermedios en las variables categóricas (por ejemplo, "0,4 de un programa y 0,6 de otro") y podría mezclar registros de los dos momentos |
| Balance total (1 a 1) o proporción de 0,5 | Crean más desertores por cada desertor real, con mayor riesgo de que el modelo aprenda de memoria a los pocos desertores reales del segundo momento |
| Reducir no desertores hasta igualar a los desertores | Descarta la gran mayoría de los registros reales de no desertores |
| Dar más peso a los desertores sin crear registros | Descartada para mantener una sola forma de balanceo |
| Partición nueva para evaluar a los modelos nuevos | La exploración y el diseño de variables se hicieron con el conjunto de entrenamiento actual, así que un conjunto de prueba nuevo incluiría estudiantes ya explorados; además, impediría comparar con el modelo del notebook 5.2 sobre los mismos estudiantes |
| Elegir al ganador con el conjunto de prueba | Con 39 desertores, el margen de error de la prueba (0,331 a 0,632 en el notebook 5.2) es mucho mayor que las diferencias esperadas entre candidatos; elegiría casi al azar y no quedaría una medición independiente |
| Comparar en pares a todos los candidatos con reglas adicionales | Reemplazada por una sola regla conocida y más fácil de explicar: la del error estándar |

**Evidencia.** Pendiente (notebooks 5.3 y 5.4).

**Consecuencias.**

- El conjunto de prueba se usa dos veces; se declara en el informe. El resultado del notebook 5.2 se conserva.
- *Actualización (10 de noviembre de 2026): la cuenta final está en "Limitaciones que se declaran desde ya".*
- Si gana el aumento de gradiente sin balanceo, el modelo final es el mismo del notebook 5.2 y no hay segundo uso del conjunto de prueba.
- El paso 7 (interpretación y equidad) se aplica al modelo final que resulte de la segunda evaluación. Si es una red neuronal, SHAP da una aproximación.
- Se agregan al entorno las librerías `imbalanced-learn` y `xgboost`.
- La proporción de 0,25 implica que la mayoría de los desertores que ve un modelo balanceado en el segundo momento son registros creados, porque hay pocos desertores reales. Es un riesgo conocido y aceptado con la directora; el notebook 5.3 reporta los conteos de cada ronda.

**Resultado de la comparación ampliada (notebook 5.3, 31 de octubre de 2026).** Reglas aplicadas tal como se fijaron en la sección 5.5 del plan de acción. La regresión logística y el aumento de gradiente sin balanceo reprodujeron exactamente las cinco primeras repeticiones del notebook 5.1. Promedio de 25 mediciones; deserción real en los grupos de medición: 5,3 %.

| Candidato | Métrica principal (error estándar) | Métrica con lo ya visto | Pendiente de calibración | Riesgo promedio corregido |
| --- | --- | --- | --- | --- |
| Aumento de gradiente con balanceo | 0,517 (0,040) | 0,650 | 1,081 | 3,4 % |
| XGBoost con balanceo | 0,512 (0,043) | 0,651 | 1,044 | 3,4 % |
| **Aumento de gradiente sin balanceo** | **0,495 (0,040)** | 0,700 | 0,973 | 5,4 % |
| XGBoost sin balanceo | 0,490 (0,042) | 0,701 | 0,978 | 5,4 % |
| Regresión logística con balanceo | 0,449 (0,039) | 0,473 | 0,935 | 5,2 % |
| Regresión logística sin balanceo | 0,445 (0,041) | 0,476 | 0,910 | 5,5 % |
| Bosque aleatorio sin balanceo | 0,443 (0,047) | 0,815 | 1,446 | 5,4 % |
| Red neuronal con balanceo | 0,419 (0,039) | 0,651 | 0,659 | 4,4 % |
| Bosque aleatorio con balanceo | 0,417 (0,034) | 0,802 | 1,566 | 3,5 % |
| Red neuronal sin balanceo | 0,360 (0,064) | 0,458 | 1,045 | 6,7 % |
| Árbol de decisión con balanceo | 0,337 (0,030) | 0,450 | 0,483 | 4,7 % |
| Árbol de decisión sin balanceo | 0,334 (0,034) | 0,445 | 0,591 | 5,1 % |

| Pregunta | Resultado |
| --- | --- |
| Ganador | El umbral de la regla fue 0,517 − 0,040 = 0,478. Quedaron dentro cuatro candidatos de la familia de potenciación; gana el más simple: **aumento de gradiente sin balanceo**, el mismo modelo de los notebooks 5.1 y 5.2 (perillas más frecuentes: profundidad 2 y velocidad 0,1) |
| ¿Ayuda balancear? | En el orden de la lista: casi nada en el árbol y la regresión logística (+0,003 y +0,005), empeora el bosque aleatorio (−0,025), mejora levemente el aumento de gradiente y XGBoost (+0,022, mejor en 18 de 25 grupos, una magnitud dentro del error estándar) y mejora la red neuronal (+0,059). En los porcentajes: los modelos balanceados predicen 9,5 % a 13,3 % de riesgo promedio sin corregir y 3,4 % a 5,2 % con la corrección, frente a 5,3 % real; los modelos sin balanceo aciertan el nivel (5,1 % a 5,5 %, salvo la red neuronal, 6,7 %) |
| Sobreajuste y subajuste | El bosque aleatorio sobreajusta (0,815 con lo ya visto frente a 0,443). El árbol de decisión y la red neuronal sin balanceo subajustan (notas bajas en las dos partes). La regresión logística es la más estable (brecha de 0,031) pero con un techo menor. El ganador tiene una brecha moderada (0,205) y una pendiente de calibración de 0,973 |

Por sugerencia de la directora y del autor, después de este resultado se fijaron dos análisis complementarios: un modelo de stacking y una evaluación descriptiva de los finalistas en el conjunto de prueba (sección 5.6 del plan de acción). La decisión 6 de esa sección reemplaza lo dicho arriba sobre no usar el conjunto de prueba cuando gana el aumento de gradiente sin balanceo: el conjunto de prueba se usa, pero no elige.

**Resultado del stacking (notebook 5.3, 1 de noviembre de 2026).** Métrica principal de 0,486 (error estándar de 0,043), frente a 0,495 del ganador; pendiente de calibración de 1,019 y riesgo promedio de 5,3 %, igual a la deserción real. Pesos promedio del modelo jefe: aumento de gradiente 0,287, bosque aleatorio 0,271, XGBoost 0,243, regresión logística 0,238, red neuronal 0,022 y árbol de decisión 0,005. Con los 13 candidatos, la regla no cambia: umbral de 0,478 y gana el aumento de gradiente sin balanceo. Quedan cinco finalistas: aumento de gradiente y XGBoost, sin y con balanceo, y stacking.

**Resultado de la evaluación descriptiva de finalistas (notebook 5.4, 1 de noviembre de 2026).** Segundo semestre de la prueba: 734 estudiantes y 39 desertores (5,3 %). Intervalos del 95 % por remuestreo de estudiantes (2.000 pruebas alternativas). El modelo guardado del notebook 5.2 reprodujo sus predicciones exactamente.

| Finalista | Métrica principal (intervalo) | Diferencia con el ganador (intervalo) | Riesgo promedio | Desertores con 37 y 73 llamadas |
| --- | --- | --- | --- | --- |
| **Aumento de gradiente sin balanceo** | 0,484 (0,331 a 0,632) | — | 4,9 % | 16 y 25 |
| XGBoost sin balanceo | 0,486 (0,326 a 0,633) | +0,001 (−0,036 a +0,036) | 4,8 % | 17 y 25 |
| Aumento de gradiente con balanceo | 0,435 (0,275 a 0,589) | −0,049 (−0,118 a +0,021) | 2,8 % corregido; 8,5 % sin corregir | 17 y 25 |
| XGBoost con balanceo | 0,418 (0,266 a 0,583) | −0,066 (−0,131 a +0,005) | 2,6 % corregido; 7,9 % sin corregir | 17 y 25 |
| Stacking | 0,509 (0,345 a 0,663) | +0,025 (−0,034 a +0,086) | 4,7 % | 18 y 27 |

Ninguna diferencia con el ganador excluye el cero, y el orden entre finalistas cambió respecto a la validación cruzada: los balanceados pasaron de primeros a últimos y el stacking de último a primero. Como estaba fijado, la prueba no elige: **el modelo final sigue siendo el aumento de gradiente sin balanceo.** Los modelos sin balanceo aciertan el nivel de los porcentajes; los balanceados quedan cerca de la mitad con la corrección y cerca del doble sin ella. El balanceo también baja el área bajo la curva ROC de 0,90 a 0,86.

**Conclusión de la decisión 10.** El modelo de los notebooks 5.1 y 5.2 se mantuvo frente a 12 candidatos más. El balanceo no conviene en este problema: no mejora el orden de forma clara y altera el nivel de los porcentajes. El stacking es una alternativa equivalente, no mejor, y no justifica su complejidad; queda como trabajo futuro con datos que aporten señales distintas.

**Actualización (3 de noviembre de 2026).** Por indicación de la directora, la comparación ampliada se repite con 10 grupos × 3 repeticiones y se agrega una tabla resumen por clase con los 13 candidatos en entrenamiento, validación y prueba (sección 5.7 del plan de acción). Los resultados de 5 grupos × 5 repeticiones se conservan arriba como registro. Si la nueva corrida da otro ganador, el modelo final cambia y el paso 7 se repite con él.

**Resultado con 10 grupos (notebooks 5.3 y 5.4, 4 de noviembre de 2026).** Reglas aplicadas tal como se fijaron en la sección 5.7 del plan de acción. Cada candidato tiene 30 mediciones; cada grupo de medición, entre 293 y 294 estudiantes del segundo semestre y entre 15 y 16 desertores.

| Pregunta | Resultado |
| --- | --- |
| Ganador | Mejor promedio: XGBoost con balanceo, 0,521 (error estándar de 0,044); umbral de 0,477. Dentro, los mismos cuatro candidatos de la corrida de 5 grupos. Gana el más simple: **Gradient Boosting sin balanceo (0,516)**, el mismo modelo de los notebooks 5.1 y 5.2. Casi todos los candidatos suben cerca de 0,02 porque cada modelo entrena con el 90 % de los estudiantes; el orden se mantiene |
| ¿Ayuda balancear? | Menos que con 5 grupos: Gradient Boosting +0,002 (mejor en el 47 % de los grupos) y XGBoost +0,003 (40 %), frente a +0,022 con 5 grupos. Solo mejora la red neuronal (+0,061) |
| Sobreajuste | El bosque aleatorio sobreajusta (brecha de 0,348); el árbol y la red neuronal sin balanceo subajustan; el ganador tiene una brecha de 0,170 y una pendiente de calibración de 0,992 |
| Stacking | 0,505 (error estándar de 0,039), dentro del umbral: quinto finalista. La regla con 13 candidatos no cambia |
| Finalistas en la prueba | Idénticos a la evaluación anterior, porque los finalistas son los mismos y sus modelos finales no dependen de los grupos |
| Tabla por clase, ganador (prueba, 73 llamadas) | Desertores: precisión de 0,342, exhaustividad de 0,641 y F1 de 0,446 (25 de 39 encontrados; validación: 0,354, 0,663 y 0,461). No desertores: 0,979, 0,931 y 0,954 |
| Frente a la regla de aprobación | Métrica principal: 0,516 frente a 0,415 en validación y 0,484 frente a 0,391 en la prueba. Al 10 % de llamadas encuentran casi los mismos desertores (exhaustividad en validación de 0,663 frente a 0,637; 25 y 25 en la prueba): la ventaja del modelo está en el orden completo de la lista y en los porcentajes de riesgo (notebook 5.4, sección 17) |
| Los 13 modelos en la prueba | Las métricas de los no desertores quedan entre 0,92 y 0,99 en todos, por construcción. La red neuronal sin balanceo saca 0,528 en la prueba frente a 0,365 en la validación y 0,417 en el entrenamiento, y la regresión logística encuentra 29 desertores frente a 25 del ganador: diferencias de pocos estudiantes, dentro del margen de la prueba. La prueba no elige |

**Conclusión con 10 grupos.** El resultado de la decisión 10 se mantiene: el modelo final sigue siendo el Gradient Boosting sin balanceo, y el paso 7 (notebook 6.1) sigue vigente sin cambios.

---

## Hechos, supuestos y dudas abiertas

**Hechos (verificados en el repositorio).**

- La nota cero equivale exactamente a cero materias aprobadas.
- Los 180 registros sin materias inscritas pertenecen al programa 171, y 75 de ellos son graduados.
- 194 estudiantes pasan a nota cero por primera vez en el segundo semestre.

**Supuestos.**

- La nota cero es una aproximación razonable a la deserción semestral, aunque incluye la reprobación total.
- Las variables financieras probablemente se registraron al cierre del historial (inferido del patrón de los datos, no confirmado por los autores).

**Dudas abiertas.**

- Momento real de registro de las variables financieras (consulta enviada a Realinho y Martins).
- A qué año corresponde cada combinación de variables macroeconómicas (identificador de cohorte).

## Limitaciones que se declaran desde ya

- El horizonte es el primer año, con foco en el segundo semestre: cerca de la mitad de los desertores oficiales abandona después y queda fuera del experimento principal.
- La definición de deserción mezcla abandono con reprobación total.
- Hay algo de ruido en la etiqueta: 58 de los 732 casos no son desertores según la variable original (56 matriculados y 2 graduados).
- El conjunto de prueba tiene solo 39 casos del periodo 2.
- El conjunto de prueba se usó en tres evaluaciones de desempeño y en una interpretación. Solo la primera es confirmatoria; las demás son descriptivas y ninguna cambió el modelo final (sección 5.6, decisión 6, del plan de acción):
    1. Notebook 5.2 (25 de octubre de 2026): evaluación final con las reglas fijadas antes; confirmatoria.
    2. Notebook 5.4 (1 de noviembre): finalistas de la corrida de 5 grupos.
    3. Notebook 5.4 (4 de noviembre): los 13 candidatos de la corrida de 10 grupos (el "tercer uso" de 5.4 c1).
    - Notebook 6.1 (paso 7, 3 de noviembre): SHAP y equidad entre hombres y mujeres sobre los estudiantes de prueba, como complemento de la validación cruzada; no compara modelos.

## Agenda para la directora

Resuelto en la asesoría del 23 de octubre: variable objetivo, exclusión del programa 171 y foco en el segundo semestre.

Resuelto en la asesoría del 30 de octubre: modelo principal sin variables financieras, comparación ampliada (decisión 10) y revisión de avances en la asesoría semanal.

Pendiente:

1. ¿Se presenta la propuesta de evaluación como aporte metodológico de la tesis? Se decide cuando el modelo esté completo.
2. ¿Cómo se reporta la ventaja frente a la regla de aprobación? Se decide con los resultados de los modelos nuevos. *Nota (11 de noviembre de 2026): en la asesoría del 7 de noviembre, la directora pidió presentar primero el Recall al 10 % de los desertores. Con esa métrica, el modelo y la regla de aprobación no muestran una diferencia clara: 0,670 frente a 0,635 en la validación cruzada de 5 grupos (+0,034, de −0,033 a +0,101), 0,663 frente a 0,637 con 10 grupos (+0,026, de −0,036 a +0,087) y 25 de 39 desertores cada uno en la prueba (0,641; diferencia de 0,000, de −0,111 a +0,100). La ventaja clara está en Average Precision: +0,09 en la validación cruzada, ganando en el 92 % de los grupos. Sigue pendiente decidir cómo se reporta; el detalle está en la sección 5.8 del plan de acción.*
3. ¿Aprueba el análisis sin la variable sexo como una pregunta de admisibilidad (paso 7)? *Nota (10 de noviembre de 2026): ese análisis no se hizo; ver la nota a la decisión 4 de la sección 5.4 del plan de acción.*
4. Experimento con la variable objetivo original (decisión 8): opcional, según el tiempo antes de la entrega.
5. ¿Está de acuerdo con declarar como fuera de alcance la deserción posterior al primer año?

---

## Referencias

- Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS.
- Heinze, G., Wallisch, C., & Dunkler, D. (2018). Variable selection: A review and recommendations for the practicing statistician. *Biometrical Journal, 60*(3), 431–449.
- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4).
- Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2022). Predicting student dropout and academic success. *Data, 7*(11), 146.
- Riley, R. D., et al. (2020). Calculating the sample size required for developing a clinical prediction model. *BMJ, 368*, m441.
- Singer, J. D., & Willett, J. B. (1993). It's about time: Using discrete-time survival analysis to study duration and the timing of events. *Journal of Educational Statistics, 18*(2), 155–195.
- Smith, G. (2018). Step away from stepwise. *Journal of Big Data, 5*, 32.
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research, 16*, 321–357.
- van den Goorbergh, R., van Smeden, M., Timmerman, D., & Van Calster, B. (2022). The harm of class imbalance corrections for risk prediction models: Illustration and simulation using logistic regression. *Journal of the American Medical Informatics Association, 29*(9), 1525–1534.
- Plan de trabajo asociado: `docs/plan_accion_experimento_a.md`.

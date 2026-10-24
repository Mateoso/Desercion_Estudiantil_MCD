# Plan de alineación de la exploración — Experimento A

**Fecha:** 22 de octubre de 2026
**Corresponde a:** paso 4 de `docs/plan_accion_experimento_a.md`
**Principio rector:** complementar, no borrar. El análisis hecho con la variable objetivo original es parte de la historia de la tesis: es la evidencia que llevó al rediseño.

---

## 1. La historia que debe contar el conjunto de notebooks

El análisis original no contradice el diseño actual: **lo justifica**. La secuencia es esta:

| Momento | Notebook | Qué se descubrió |
| --- | --- | --- |
| 1. Exploración con la variable objetivo original | 1, 2, 3.1, 3.2, 3.3 | Las variables del segundo semestre describen la deserción en lugar de anticiparla; el conjunto de datos no registra cuándo ocurre la salida; el programa 171 tiene un error de registro; las variables financieras siguen al resultado final |
| 2. Rediseño | `docs/decisiones_diseno_experimento_a.md` | Nueva variable objetivo: deserción en el semestre siguiente, con un registro por estudiante y semestre |
| 3. Construcción | 4.1 y 4.2 | Base por semestre, variables agrupadas por significado y primera revalidación |
| 4. Exploración con la variable objetivo definitiva | **3.4 (nuevo)** | Las relaciones que se mantienen, las que cambian y las nuevas |

Para que un lector siga esa historia sin perderse, se hacen dos cosas:

1. **Notas de actualización** en los notebooks 1, 2, 3.1, 3.2 y 3.3, y en `docs/decisiones_paso_3_3_analisis_multivariable.md`. Ningún texto original se borra: se agregan notas junto a cada afirmación que quedó superada, indicando dónde está la versión vigente.
2. **Un notebook nuevo, 3.4**, que repite con rigor la exploración que depende de la variable objetivo, ahora con la variable objetivo definitiva.

### Por qué un notebook nuevo y no secciones dentro de 3.1, 3.2 y 3.3

| Opción | A favor | En contra |
| --- | --- | --- |
| Agregar una "segunda parte" a cada notebook | Cada tema queda en un solo notebook | Los tres notebooks pasarían a depender de los resultados del 4.1 y el 4.2, y cada uno mezclaría dos variables objetivo |
| **Un notebook 3.4 con toda la exploración nueva** | Los notebooks originales quedan casi intactos; la exploración nueva se lee de corrido; solo un notebook depende del 4.1 y el 4.2 | El número 3.4 se ejecuta después del 4.2 |

Se elige el notebook 3.4. Que se ejecute después del 4.2 no es un error de orden: es una **iteración de CRISP-DM**, donde la preparación de datos vuelve a la comprensión de los datos. El notebook lo declara explícitamente en su descripción.

---

## 2. Orden de trabajo para mañana

| Orden | Tarea | Resultado |
| --- | --- | --- |
| 0 | Crear y fusionar el Pull Request del 4.2 (#25) | `main` actualizado |
| 1 | Crear el Issue y la rama del paso 4 | Rama nueva desde `main` |
| 2 | Crear la etiqueta `archivo/<Issue>-exploracion-objetivo-original` sobre `main` | Versión original preservada y citable |
| 3 | Notas de actualización en los notebooks 1 y 2 (secciones 3.0 y 3.1 de este plan) | — |
| 4 | Notas de actualización en los notebooks 3.1, 3.2 y 3.3, y en el documento de decisiones del 3.3 (secciones 3.2 a 3.5) | — |
| 5 | Notebook 3.4, celda por celda (sección 4) | Exploración con la variable objetivo definitiva |
| 6 | Si el 3.4 cambia alguna decisión, actualizar el JSON y su motivo | Configuración vigente |
| 7 | Pull Request | Paso 4 cerrado; listo para modelar |

El notebook del Paso 1 (`1_entendimiento_problema.ipynb`) ya fue revisado completo: sus notas están en la sección 3.0.

---

## 3. Notas de actualización por notebook

**Formato de las notas.** Una celda Markdown al inicio de cada notebook y notas breves en línea, justo después de la afirmación superada:

```markdown
> **🔄 Actualización (octubre de 2026).** <Qué cambió>. Versión vigente: <dónde>.
```

La celda inicial de cada notebook sigue esta plantilla:

```markdown
> **🔄 Actualización (octubre de 2026).** Este notebook analiza la variable objetivo original
> del conjunto de datos (deserción en algún momento de la carrera). El diseño actual predice la
> deserción en el semestre siguiente (`docs/decisiones_diseno_experimento_a.md`).
>
> - **Sigue vigente:** <lista>.
> - **Superado:** <lista>, con la versión vigente en <notebook o documento>.
>
> El análisis original se conserva porque es la evidencia que llevó al rediseño.
```

### 3.0 Notebook 1 — Entendimiento del problema

**Sigue vigente:** el carácter de prueba de concepto (sección 2), la clasificación binaria supervisada (sección 3), la fuente, periodicidad y referencias (sección 7), la descarga sin exclusión de columnas (Parte B) y la limitación de no tener variables psicosociales.

| Sección | Afirmación original | Nota de actualización |
| --- | --- | --- |
| 1 · Objetivo | "Predecir si un estudiante universitario desertará" | Precisado: predecir si un estudiante dejará de aprobar en el **segundo semestre**, con la información de ingreso y del primer semestre completo (decisiones 1, 2 y 4, y asesoría del 23 de octubre) |
| 1 · Objetivo | El Experimento A es la línea base contra la cual se compara el aporte de lo psicosocial en el Experimento B | Por indicación de la directora, el Experimento B dejó de ser predictivo: analiza el peso de las variables psicológicas sobre la intención de deserción. La comparación directa entre ambos experimentos ya no aplica; su relación se define en el marco teórico de la tesis |
| 3 · Tipo de problema | Variable objetivo: `Dropout` frente a `Enrolled` + `Graduate` | Superado: nota promedio igual a cero por primera vez en el semestre siguiente (decisión 2). La variable original queda para el experimento secundario (decisión 8) |
| 4 · Métricas | F1 y área bajo la curva de precisión y exhaustividad, con desbalance de ~32 % | Se mantiene el área bajo la curva de precisión y exhaustividad como métrica principal; el desbalance vigente es mayor (5,3 % en el segundo semestre). Se agregan intervalos de confianza y la pendiente de calibración (decisiones 7 y 9) |
| 5 · Enfoque heurístico inicial | Riesgo si el estudiante es deudor **o** tiene más materias reprobadas que aprobadas en el 1er semestre | La parte académica sigue siendo válida para el **segundo semestre** (se conoce al cerrar el primero). La parte de deudor corresponde al escenario B (decisión 6). La regla se redefine en el notebook 3.4 |
| 6 · Supuestos | `Target = 'Dropout'` equivale a "abandono definitivo" | Superado por la decisión 2 |
| Parte B · Descripción y Data info | Las variables del 2do semestre son una hipótesis de fuga temporal pendiente | Confirmada en los notebooks 2 y 3.2; es el origen del rediseño. El 2do semestre solo aporta la etiqueta del periodo 2 (decisión 5) |
| Proposals and Ideas | La decisión sobre las variables del 2do semestre se toma en el Paso 3 | Resuelta: no se usan como predictoras (decisiones 1 y 5) |

### 3.1 Notebook 2 — Exploración inicial

**Sigue vigente:** toda la evidencia de calidad de los datos (reglas de consistencia, reproducibilidad frente al artículo, valores repetidos, combinaciones macroeconómicas). No depende de la variable objetivo.

| Sección | Afirmación original | Nota de actualización |
| --- | --- | --- |
| C4 · Registros sin unidades inscritas | La decisión sobre el programa 171 "queda pendiente de validar con la asesora" | Decidido: se excluye el programa completo (decisión 3) |
| C11 · Ceros del 2do semestre | Las variables del 2do semestre podrían describir la deserción (hipótesis de fuga temporal) | Confirmado: es el origen del rediseño; el 2do semestre solo aporta la etiqueta del periodo 2 (decisiones 1, 2 y 5) |
| C11-b · Nota 0 entre semestres | 194 estudiantes aprueban algo en el 1er semestre y nada en el 2do | Son exactamente los casos de deserción del periodo 2 (decisión 4, notebook 4.1) |
| C12 · Variables financieras | Candidatas a fuga de información | Excluidas del modelo principal (decisión 6; evidencia completa en el notebook 4.1) |
| Valor repetido 133,1 | "Cómo representarlo se decide en el Paso 4" | Representado con la marca `nota_previa_posible_relleno` (notebook 4.2) |
| Null values | Banderas `*_qualification_unknown` | Reemplazadas por la categoría `no_registrado` del nivel educativo (notebook 4.2) |
| Proposals and Ideas | Comparar un modelo hasta el 1er semestre con uno hasta el 2do | Reemplazado por el diseño de un registro por estudiante y semestre (decisión 4) |

### 3.2 Notebook 3.1 — Análisis univariable

**Sigue vigente:** distribuciones, ceros, cardinalidad, valores atípicos de edad y la advertencia sobre las variables macroeconómicas como efecto de cohorte.

| Afirmación original | Nota de actualización |
| --- | --- |
| Variable objetivo con desbalance moderado (32,1 % de deserción) | La variable objetivo vigente tiene 12,8 % de deserción en el periodo 1, 5,3 % en el periodo 2 y 9,3 % en total: un desbalance mayor (notebook 3.4) |
| `Curricular units 1st sem (enrolled) = 0` es "la señal de alerta temprana más prometedora" | Superado: los 180 casos son el error de registro del programa 171 (notebook 2, C4; decisión 3) |
| Fuga temporal en el 2do semestre, respaldada por el aumento de ceros | Vigente: es parte de la evidencia que motivó el rediseño |
| `credited` y `without evaluations`, candidatas a binarizar | Implementado en el notebook 4.2 |
| Categóricas de baja varianza requieren decisión | Resuelto en el archivo de configuración: descartadas o agrupadas |
| Banderas de nivel educativo desconocido como variables propias | Reemplazadas por la categoría `no_registrado` (notebook 4.2) |

### 3.3 Notebook 3.2 — Análisis bivariable

**Sigue vigente:** la resolución de la fuga temporal, la matriz de correlaciones de Spearman y los cruces entre variables que no involucran la variable objetivo.

| Afirmación original | Nota de actualización |
| --- | --- |
| Todas las secciones "Target vs …" | Calculadas con la variable objetivo original; la versión vigente está en el notebook 3.4 |
| Las variables financieras dominan en tamaño de efecto | Explicado por la decisión 6: siguen al resultado final; excluidas del modelo principal |
| `credited` sin relación significativa con la deserción (H = 2,4) | Superado: con la variable objetivo vigente es protectora (2,0 % frente a 5,9 % en el periodo 2; notebook 4.2) |
| `Displaced` asociado con menor deserción | Se revisa con la variable objetivo vigente en el notebook 3.4 |
| La edad tiene un umbral que se satura hacia los 24-30 años | Se revisa en el notebook 3.4 |
| "No es solo la edad, es la vía de ingreso" | Ya corregido en el notebook 3.3; se revisa de nuevo en el 3.4 |
| Asimetría entre la ocupación de la madre y la del padre | Se revisa en el 3.4 con la ocupación agrupada por nivel de calificación |
| Género parcialmente confundido con el programa | Se revisa en el notebook 3.4 |

### 3.4 Notebook 3.3 — Análisis multivariable

**Sigue vigente:** la matriz de V de Cramér entre categóricas y la redundancia entre numéricas (sección 6).

| Sección o decisión original | Estado actual |
| --- | --- |
| 1 · Género × programa (decisión 3) | Se revisa en el notebook 3.4 |
| 2 · Perfil no tradicional (decisión 4) | La jornada sigue descartada (función exacta del programa); edad, vía de ingreso y estado civil se revisan en el 3.4 |
| 3 · Perfil financiero (decisiones 5 y 6) | Superado por la decisión 6: solo modelo de sensibilidad |
| 4 · Académico temprano × financiero (decisión 7) | Superado: la regla usaba las variables financieras y "cero aprobadas en el 1er semestre", que hoy es la variable objetivo del periodo 1 |
| 5 · El cero del 2do semestre (decisión 2) | Se convirtió en la definición del evento del periodo 2 (194 casos) |
| Reglas heurísticas H1 y H2 | Superadas: H2 usa la variable objetivo del periodo 1. Se redefinen en el notebook 3.4 |
| Decisión 1 · Binarizar la variable objetivo | Reemplazada por la decisión 2 del diseño actual |
| Decisión 9 · Excluir nacionalidad, internacional y necesidades especiales | Vigente; motivos revalidados con la variable objetivo vigente (notebook 4.2) |
| Decisión 10 · Agrupar por frecuencia | Reemplazada por la agrupación por significado (archivo de configuración) |
| Decisión 11 · Binarizar ceros abundantes | Implementada en el notebook 4.2 |
| Decisión 12 · Variables de cohorte | Se validan con ablación en el Paso 5 |
| Decisión 13 · Banderas de dato desconocido | Reemplazadas por la categoría `no_registrado` |
| Decisión 14 · Mantener `Application order` y `Displaced` | Vigente |

### 3.5 `docs/decisiones_paso_3_3_analisis_multivariable.md`

Una nota al inicio: "Las decisiones de este documento se tomaron con la variable objetivo original. Su estado actual está en la sección 3.4 de `docs/plan_alineacion_exploracion_experimento_a.md` y en `conf/data_preparation/experimento_a_features.json`".

---

## 4. Notebook 3.4 — Exploración con la variable objetivo definitiva

**Archivo:** `notebooks/3-analysis/experimento_a_uci/3_4_exploracion_objetivo_semestral.ipynb`
**Foco (ajuste tras la asesoría del 23 de octubre):** los registros del **periodo 2**, que es el resultado central de la tesis. El periodo 1 se analiza como referencia.
**Datos:** `data/04_feature/uci_features_train.parquet`, **solo entrenamiento**, porque ahora existe un conjunto de prueba que no debe consultarse antes de la evaluación final.
**Configuración:** `conf/data_preparation/experimento_a_features.json`.
**Regla de lectura:** ninguna celda con menos de 30 registros se interpreta; toda tasa se reporta con su número de registros y de casos.

| Sección | Contenido | Retoma |
| --- | --- | --- |
| Descripción | Por qué existe este notebook y por qué se ejecuta después del 4.2 (iteración de CRISP-DM) | — |
| 1 · Variable objetivo | Casos y tasa por periodo; desbalance frente a la variable objetivo original; unidad de análisis (registros frente a estudiantes) | 3.1, sección Target |
| 2 · Numéricas frente a la variable objetivo | Por periodo: distribución según deserción, prueba de Mann-Whitney y área bajo la curva ROC de cada variable sola, como tamaño de efecto fácil de leer | 3.2, "Target vs numéricas" |
| 3 · Categóricas y booleanas frente a la variable objetivo | Por periodo: tasa con intervalo de confianza, chi-cuadrado y V de Cramér | 3.2, "Target vs categóricas" |
| 4 · Cruces multivariables | Género × programa; edad × vía de ingreso; marca de nota previa rellenada × vía "mayor de 23"; materias homologadas × vía "titulado o transferencia"; estado civil × edad | 3.3, secciones 1 y 2, y estudios de ablación pendientes |
| 5 · Validación estadística del diseño de modelado | (a) Presupuesto de variables según Riley para cada base de entrenamiento (solo periodo 2: 11 a 23 parámetros; ambos periodos: 33 a 68). (b) ¿Las variables de ingreso influyen de forma parecida en ambos periodos? Comparación de sus efectos por periodo y prueba de razón de verosimilitudes de las interacciones con el periodo en una regresión logística: si los efectos se parecen, entrenar con ambos periodos está justificado. (c) Inestabilidad de la selección por pasos con remuestreo, frente a la red elástica. (d) Poder predictivo de las variables financieras en el periodo 2 (escenarios A y B) | Decisión 9 |
| 6 · Reglas heurísticas redefinidas | Una regla para el periodo 1 (solo variables de ingreso) y otra para el periodo 2 (agrega el 1er semestre, por ejemplo con la tasa de aprobación). Se evalúan en entrenamiento como referencia mínima; la evaluación formal es del Paso 5 | 3.3, heurísticas H1 y H2 |
| 7 · Síntesis | Tabla de cada hallazgo original: se mantiene, cambia o es nuevo con la variable objetivo definitiva | Puente narrativo para la tesis |
| 8 · Implicaciones | Cambios al archivo de configuración, si los hay, y estudios de ablación para el Paso 5 | — |

**Dos cruces nuevos que vale la pena destacar:**

- **Materias homologadas × vía "titulado o transferencia".** Es probable que quienes tienen materias homologadas sean, sobre todo, quienes ingresan con otro título o por transferencia. Si es así, la variable podría ser redundante con la vía de ingreso, y conviene saberlo antes del Paso 5.
- **Marca de nota previa rellenada × vía "mayor de 23".** 317 de los 491 casos con el valor 133,1 entraron por esa vía. Este cruce dice si la marca aporta algo además de la vía de ingreso.

**La sección 7, la síntesis, es la pieza clave para la tesis.** La sección 5 cumple otra función: justifica con estadística el diseño del Paso 5 antes de modelar. Es la tabla que permite escribir en el informe final: "con la variable objetivo original encontramos X; con la definitiva, X se mantiene, Y cambia y Z es nuevo".

---

## 5. Criterio de cierre del paso 4

- Cada afirmación superada en los notebooks 1, 2, 3.1, 3.2 y 3.3 tiene una nota que remite a su versión vigente.
- Ningún texto original fue borrado (verificable en la diferencia del Pull Request: solo agregados).
- El notebook 3.4 corre de principio a fin y usa solo el conjunto de entrenamiento.
- La síntesis del 3.4 cubre todos los hallazgos de los notebooks 3.1, 3.2 y 3.3 que dependían de la variable objetivo.
- El archivo de configuración refleja cualquier decisión que el 3.4 haya cambiado.

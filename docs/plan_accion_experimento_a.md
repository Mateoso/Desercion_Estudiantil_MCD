# Plan de acción — Experimento A (conjunto de datos UCI, Portugal)

**Fecha:** 21 de octubre de 2026
**Estado:** decisiones de diseño aprobadas con la directora; pendiente de ejecutar desde el Paso 4.

---

## 1. Decisiones de diseño ya tomadas

| Decisión | Detalle | Evidencia |
|---|---|---|
| Excluir el programa 171 (Animación y Diseño Multimedia) | 180 de sus 215 estudiantes tienen cero materias inscritas en ambos semestres y 75 de ellos figuran como graduados: es un error de registro, no deserción | Notebook 2, celda "Registros sin unidades curriculares inscritas" |
| Definir deserción como "nota promedio igual a cero" | La nota promedio solo considera materias aprobadas: incluye a quien no se presentó y a quien reprobó todo | Notebook 2, celda "Ceros en las variables del 2do semestre" (nota = 0 equivale a aprobadas = 0 en los 4.424 registros) |
| No usar la variable objetivo original del conjunto de datos en el experimento principal | No registra cuándo ocurrió la deserción | Realinho y colaboradores (2022) |
| No usar variables del segundo semestre como predictoras | Solo aportan la etiqueta del periodo 2 | Notebook 3.3, decisión de excluir el bloque del 2do semestre |
| Diseño de un registro por estudiante y semestre | Predice el riesgo de dejar de aprobar en el semestre siguiente | Este plan, sección 2 |
| Un solo modelo con la variable "periodo" | Aprovecha los 732 casos de deserción juntos | Este plan, sección 2 |
| Excluir las variables financieras del modelo principal | `Debtor`, `Tuition fees up to date` y `Scholarship holder` siguen al resultado final y no al momento de la salida: posible fuga de información. Se usan solo en un modelo de sensibilidad | Este plan, sección 4, punto 1 |
| Predecir al cierre de cada semestre para el semestre siguiente | Una variable de un semestre solo se usa cuando ese semestre terminó | Este plan, sección 4, punto 2 |
| Experimento secundario, si hay tiempo | Variable objetivo original (deserción en algún momento), con información del primer semestre | Este plan, sección 6 |

## 2. La base de datos del experimento principal

| Periodo | Quiénes están en riesgo | Registros | Casos de deserción |
|---|---|---|---|
| Periodo 1: del ingreso al primer semestre | Todos los estudiantes (sin el programa 171) | 4.209 | 538 (12,8 %) |
| Periodo 2: del primer al segundo semestre | Quienes aprobaron algo en el primer semestre | 3.671 | 194 (5,3 %) |
| **Total** | 4.209 estudiantes | **7.880** | **732 (9,3 %)** |

**Partición:** 80/20 por estudiante (los registros de una persona nunca se separan), estratificada en tres grupos: deserta en el periodo 1, deserta en el periodo 2, no deserta.

| | Estudiantes | Registros | Deserción periodo 1 | Deserción periodo 2 |
|---|---|---|---|---|
| Entrenamiento | 3.367 | 6.304 | 430 | 155 |
| Prueba | 842 | 1.576 | 108 | 39 |

*Cifras calculadas en el chat con semilla 42; deben reproducirse como celda de evidencia en el notebook 4.1.*

## 3. ¿Qué sirve de la rama de ingeniería de variables (Paso 4) actual?

**Recomendación:** no hacer merge de esa rama. Archivarla como etiqueta de git (igual que se hizo con la rama de desarrollo guiado por especificaciones) y abrir una rama nueva desde `main`, **trasladando** las piezas que no dependen de la variable objetivo.

El criterio para decidir qué sirve es simple: **una transformación que no usa la variable objetivo sigue siendo válida; una conclusión basada en la tasa de deserción original debe revalidarse** con la nueva variable objetivo.

### Se trasladan tal cual (no dependen de la variable objetivo)

| Decisión del notebook 3.3 | Por qué sigue siendo válida |
|---|---|
| Excluir `Daytime/evening attendance` si entra `Course` (decisión 4, parte de horario) | La jornada es una función exacta del programa (V de Cramér = 0,998) |
| Excluir `Nacionality`, `International` y `Educational special needs` (decisión 9) | Redundancia entre variables, no relación con la deserción |
| Agrupar categorías de alta cardinalidad por frecuencia y significado, conservando los códigos de ocupación 0, 90 y 99 (decisión 10) | Agrupación definida a priori por el diccionario de variables |
| Un único indicador de "nivel educativo de los padres desconocido" (decisión 13) | Solapamiento entre banderas (V = 0,82) |
| Marcar el valor 133,1 en `Previous qualification (grade)` como posible relleno | Hecho del dato, no del modelo |
| Tratar desempleo, inflación y producto interno bruto como identificador de cohorte | Solo forman 10 combinaciones |
| Conservar las seis variables numéricas de ingreso y primer semestre (decisión 8) | Ninguna correlación ≥ 0,8 |
| Funciones reutilizables (agrupación, tablas de tasas, V de Cramér corregido) | Código genérico |

### Se revalidan con la nueva variable objetivo (solo en el conjunto de entrenamiento)

| Decisión del notebook 3.3 | Por qué hay que revisarla |
|---|---|
| Mantener `Gender` (decisión 3) | La evidencia se calculó contra la deserción original |
| Mantener `Debtor` y `Tuition fees up to date`; no crear interacción beca × mora (decisiones 5 y 6) | Ya no aplican al modelo principal (ver sección 4, punto 1); se revalidan solo para el modelo de sensibilidad |
| Edad como señal principal del perfil no tradicional (decisión 4) | Misma razón |
| Reglas heurísticas de línea base (decisión 7) | La regla refinada usa "cero aprobadas en el 1er semestre", que **es** la variable objetivo del periodo 1: hay que redefinirla |

### Se descartan

| Decisión del notebook 3.3 | Por qué |
|---|---|
| Binarizar la variable objetivo original como deserción vs. resto (decisión 1) | Se reemplaza por la nueva definición |
| Recodificar la nota cero del primer semestre como valor faltante | En los registros del periodo 2 la nota del primer semestre siempre es mayor que cero: quienes tienen cero ya tuvieron su evento en el periodo 1 |
| Manejo de los 180 faltantes en la tasa de aprobación | Desaparecen al excluir el programa 171 |

**Hecho pendiente de confirmar:** este análisis se basa en las decisiones documentadas en el notebook 3.3, no en el código de la rama. Al trasladar, revisar celda por celda que no haya otra transformación que use la variable objetivo original.

## 4. Decisiones abiertas que se resuelven en el Paso 4

1. **Variables financieras (`Debtor`, `Tuition fees up to date`, `Scholarship holder`) — RESUELTA, sin depender de los autores.** La proporción de matrícula no al día es casi igual en quienes desertan en el periodo 1 (34,6 %), en el periodo 2 (29,9 %) y después del primer año (29,3 %), frente a 1,1 % en los graduados. Si la variable se hubiera registrado al ingreso, el riesgo debería concentrarse en quienes desertan antes; en cambio, sigue al resultado final y no al momento de la salida. Esto es coherente con un registro al cierre del historial (y graduarse suele exigir estar a paz y salvo). **Decisión:** el modelo principal las excluye; un modelo de sensibilidad las incluye y la diferencia se reporta como el valor máximo que aportaría la información financiera si se registrara en el momento correcto. Si los autores confirman que se registraron al ingreso, el modelo de sensibilidad pasa a ser el principal. Recomendación para la universidad: registrar la situación financiera con fecha en cada matrícula.
2. **Momento de la predicción — RESUELTA.** Regla: **la predicción se hace al cierre de cada semestre para el semestre siguiente, y una variable de un semestre solo se usa cuando ese semestre terminó.** Periodo 1: predicción al ingreso, solo con variables de ingreso, sociodemográficas y de cohorte (no se usan las materias inscritas ni homologadas del primer semestre). Periodo 2: predicción al cierre del primer semestre, con lo anterior más todo el desempeño del primer semestre. Es simétrica con la regla de no usar variables del segundo semestre y da el mayor margen para intervenir.
3. **Variables del primer semestre en los registros del periodo 1.** Por la regla anterior no existen en ese momento: quedan como faltantes por diseño. Se usan modelos que los manejan de forma nativa (por ejemplo, potenciación de gradiente) o, en la regresión logística, se imputa cero junto con la variable "periodo".
4. **Número máximo de variables.** Con 585 casos de deserción en entrenamiento, el margen es mucho mayor que con 194; recalcularlo con el criterio de Riley y colaboradores (2020) en el notebook 4.2.

## 5. Plan paso a paso

Cada paso sigue el flujo de trabajo acordado: Issue → rama → notebook → Pull Request revisado por Ana.

| Orden | Paso | Notebook / documento | Entregable | Depende de |
|---|---|---|---|---|
| 0 | Cerrar pendientes | — | Pull Request #18 (evidencia del Paso 2) cerrado o fusionado; rama del Paso 4 actual archivada como etiqueta | — |
| 1 | Documentar las decisiones de diseño | `docs/decisiones_diseno_experimento_a.md` (+ versión Word para Ana) | Las decisiones de la sección 1, con su evidencia | 0 |
| 2 | Construir la base de un registro por estudiante y semestre | `4-feat_eng/experimento_a_uci/4_1_base_persona_periodo.ipynb` | Base de 7.880 registros con identificador de estudiante, periodo y variable objetivo; aserciones que verifiquen 4.209 / 7.880 / 538 / 194; partición 80/20 por estudiante guardada en archivos separados | 1 |
| 3 | Ingeniería de variables | `4-feat_eng/experimento_a_uci/4_2_ingenieria_variables.ipynb` | Traslado de las piezas de la sección 3; revalidación en entrenamiento; resolución de la sección 4; transformaciones ajustadas solo con entrenamiento | 2 |
| 4 | Líneas base y modelos | `5-models/experimento_a_uci/5_1_seleccion_modelos.ipynb` | Línea base trivial y regla heurística redefinida; regresión logística regularizada y potenciación de gradiente; validación cruzada repetida agrupada por estudiante; curva de aprendizaje | 3 |
| 5 | Evaluación final | `5-models/experimento_a_uci/5_2_evaluacion_final.ipynb` | Una sola evaluación en el conjunto de prueba; métricas totales y por periodo con intervalos de confianza; calibración | 4 |
| 6 | Interpretación | `6-interpretation/experimento_a_uci/6_1_interpretacion.ipynb` | Importancia de variables por periodo (SHAP); discusión de equidad por género; 5 a 10 casos de prueba explicados | 5 |
| 7 | Demostración | `7-deploy/` | Aplicación de Streamlit con casos del conjunto de prueba | 6 |
| 8 | Informe | `8-reports/` y PLANTILLA_INFORME_FINAL | Sección del Experimento A en el informe final | 5–6 |
| 9 | Experimento secundario (si hay tiempo) | `5-models/experimento_a_uci/5_3_objetivo_original.ipynb` | Ver sección 6 | 4 |

### Métricas acordadas

- Área bajo la curva de precisión y exhaustividad (métrica principal, por el desbalance), comparada contra la tasa base.
- Área bajo la curva ROC.
- Exhaustividad (recall) y precisión en el umbral elegido.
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

# Experimento A (UCI) — Paso 3.3: Registro de decisiones de diseño

> **🔄 Actualización (octubre de 2026).** Las decisiones de este documento se tomaron con la
> variable objetivo original (deserción en algún momento de la carrera). El diseño actual predice
> si un estudiante dejará de aprobar en el segundo semestre (`docs/decisiones_diseno_experimento_a.md`).
> El estado actual de cada decisión está en `docs/plan_alineacion_exploracion_experimento_a.md`
> (sección 3.4) y su implementación en `conf/data_preparation/experimento_a_features.json`.

## Análisis Multivariable (documento previo a la implementación)

**Estado:** diseño acordado y notebook ejecutado. Este documento conserva lo fijado antes de ejecutar; los resultados están en el notebook.
**Referencia del paso:** <https://joserzapata.github.io/post/ciencia-datos-proyecto-python/3-analysis/multivariate-data-analysis/> (guía, no limitante).
**Datos de entrada:** `data/02_intermediate/uci_dropout_typed.parquet` (4424 filas, 39 columnas: 38 predictoras + `Target`).

## 0. Cómo usar este documento

- Las secciones 1 a 6 fijan **antes de ver resultados** qué se analiza, por qué, y con qué criterio se decidirá. Así las decisiones no se ajustan a posteriori a lo que salga.
- Los umbrales marcados como **(propuesto)** deben confirmarse antes de ejecutar el notebook.
- Los resultados de las decisiones D1 a D14 se registran en la tabla "Decisiones Finales para el Paso 4" del notebook, que alimenta el Issue de Feature Engineering. Aquí no se duplican, para no mantener dos copias.

## 1. Rol de este paso

Es el último notebook del EDA. Su objetivo no es explorar más, sino dejar cada decisión de Feature Engineering (Paso 4) respaldada por evidencia, o marcada explícitamente como pendiente de validación con modelo.

Además cumple el compromiso del Paso 1: validar y afinar el heurístico inicial con los datos reales.

## 2. Definiciones fijas

### 2.1 Definición de `Target` binario (opción A, acordada)

```python
is_dropout = df["Target"] == "Dropout"  # Enrolled + Graduate -> False
```

- En este notebook es una Serie ad-hoc. No se escribe en el `df` ni en el parquet.
- En el Paso 4 se formaliza con exactamente la misma expresión, como columna `dropout`.
- Composición: 1421 positivos de 4424 (32.1%). Un clasificador que siempre prediga "no deserta" acierta 67.9% con recall 0, por lo que la accuracy sola no sirve como métrica.
- **Sensibilidad (opción B):** repetir la evaluación del heurístico excluyendo `Enrolled` (3630 filas, 39.1% de Dropout) para medir cuánto pesa esta decisión.
- Limitación conocida: un estudiante `Enrolled` sigue matriculado, pero podría desertar después. Etiquetarlo como 0 agrega algo de ruido. Verificar en el paper original (Realinho et al.) en qué momento se mide el `Target` antes de citarlo.

### 2.2 Momento de predicción (**a confirmar**)

Se define "temprano" como **el final del 1er semestre**: están disponibles las variables de matrícula, socioeconómicas y del 1er semestre. No están disponibles las del 2do semestre. Esta definición estaba implícita en las decisiones anteriores (exclusión del bloque de 2do semestre) y aquí queda explícita.

### 2.3 Variables derivadas (solo para este notebook)

| Variable | Definición |
| --- | --- |
| `zero_approved_1st_sem` | `Curricular units 1st sem (approved) == 0` |
| `zero_approved_2nd_sem` | `Curricular units 2nd sem (approved) == 0` |
| `age_group` | Bins ya usados en 3.2: 17-20, 21-23, 24-30, 31+ |
| `applied_as_mature_student` | `Application mode == "39"` |
| `admission_route` | `Application mode` agrupado por significado del codebook (vía general, mayores de 23, títulos previos o transferencia, otras). No se agrupa por tasa de deserción, para no inflar el efecto que luego se mide |
| `not_single` | `Marital status != "1"` |

## 3. Regla de selección de variables

Una variable entra al análisis multivariable dirigido si cumple **las tres** condiciones:

1. El Paso 4 tiene una decisión abierta sobre ella (mantener, quitar, fusionar, agrupar o crear una interacción).
2. Esa decisión no se resuelve con el univariable/bivariable, porque depende de cómo se comporta junto a otra variable (confusión, redundancia, interacción o mecanismo).
3. Hay observaciones suficientes en las celdas cruzadas. Se reporta `n` en cada celda y no se interpretan las de **n < 30 (propuesto)**.

### Por qué no se analizan todas las variables juntas

- Con 38 predictoras hay 8436 tripletas posibles. La mayoría tendría celdas casi vacías y mucha comparación simultánea.
- La evaluación de todas las variables a la vez la hará el modelo (SHAP y permutation importance en el Paso 7).

### Cobertura de redundancia para las variables que quedan fuera de los cruces

- **Numéricas (19):** la matriz de Spearman del Paso 3.2.
- **Categóricas y booleanas (19):** matriz de Cramér's V con corrección de sesgo (Bergsma, 2013), nueva en este paso, en un solo heatmap. Con categorías de alta cardinalidad y celdas dispersas, el V sin corrección se infla.

### Diferencia entre prioridad bivariable y selección multivariable

- **Bivariable:** pregunta qué tan fuerte es la relación de X con Target. Se prioriza por fuerza (H de Kruskal-Wallis, Cramér's V).
- **Multivariable:** pregunta si esa relación cambia, desaparece o se combina al entrar una tercera variable. Una variable es candidata cuando hay una duda abierta sobre ella, no por ser fuerte.

## 4. Lista 1 — Variables dentro del análisis (17)

### Sección 1: ¿El efecto de género sobrevive al programa? (confusión)

- **Variables:** `Gender`, `Course`.
- **Evidencia previa:** `Gender` V=0.23 (45.1% vs 25.1% de deserción); Gender×Course χ²=333.6; Course χ²=435.6.
- **Por qué el bivariable no alcanza:** no separa el efecto de género del efecto de programa.
- **Cruce:** Dropout% por `Gender` × `Course` (top 10 + Otros), con `n` por celda.
- **Criterio de decisión (propuesto):** el efecto "sobrevive" si, en al menos 2/3 de los programas con n ≥ 30 en ambos géneros, la diferencia mantiene el mismo signo.
- **Decisión que habilita (D3):** cómo tratar `Gender`. Si no sobrevive, se documenta como confusión con `Course`.
- **Nota:** usar género como predictor en un sistema de alerta temprana tiene implicaciones de equidad. Se discute en la tesis, independientemente del resultado estadístico.

### Sección 2: Perfil "no tradicional" (redundancia)

- **Variables:** `Age at enrollment`, `Application mode`, `Daytime/evening attendance`, `Marital status`.
- **Evidencia previa:** edad H=375.1, con umbral que se satura hacia los 24-30 años; código 39 con 55.4% de deserción; `applied_as_mature_student` vs edad H=1543; evening H=782 y marital H=1040 contra edad, pero débiles contra Target (V≈0.08 y 0.09).
- **Hipótesis:** la señal de evening y marital es, en gran parte, edad.
- **Cruces:** Dropout% por `age_group` × `admission_route`; por `age_group` × `Daytime/evening attendance`; por `age_group` × `not_single`.
- **Criterio de decisión (propuesto):** si dentro de cada nivel de la variable de control la tasa de Dropout aún varía con la edad, la edad aporta información adicional. Si evening o marital ya no muestran diferencia dentro de cada grupo de edad, son candidatas a excluir.
- **Decisión que habilita (D4):** con qué representación entra el perfil no tradicional (edad continua, bins o bandera de vía) y si evening y marital se mantienen.

### Sección 3: Perfil financiero (redundancia e interacción)

- **Variables:** `Debtor`, `Tuition fees up to date`, `Scholarship holder`.
- **Evidencia previa:** Tuition V=0.43 (86.6% de deserción si no está al día); Debtor V=0.24; beca 12.2% vs 38.7%. Nunca se cruzaron entre sí.
- **Cruces:** Dropout% por `Debtor` × `Tuition fees up to date`; y por `Tuition fees up to date` × `Scholarship holder`.
- **Criterio de decisión (propuesto):** si dentro de cada nivel de Tuition la diferencia de tasa entre Debtor=True y False es menor a 10 puntos porcentuales, Debtor es redundante. Si el efecto de la beca es similar en ambos niveles de Tuition, los efectos son aditivos y no se crea variable de interacción.
- **Decisiones que habilita:** D5 (fusionar o mantener las variables de mora) y D6 (crear o no una interacción beca × mora).

### Sección 4: Académico temprano × financiero (interacción)

- **Variables:** `Curricular units 1st sem (approved)` (bandera de cero), `Tuition fees up to date`.
- **Evidencia previa:** `approved` 1er sem es el mejor predictor numérico disponible en el momento de predicción (H=1561.7); Tuition es el mejor categórico (V=0.43).
- **Cruce:** Dropout% por `zero_approved_1st_sem` × `Tuition fees up to date`.
- **Criterio de decisión (propuesto):** si la celda "ambos riesgos" tiene una tasa claramente superior a la de cada riesgo por separado, hay efecto superaditivo y conviene una feature de combinación. Si no, una regla con OR captura lo esencial.
- **Decisión que habilita (D7):** forma del heurístico y de las features académico-financieras.

### Sección 5: El cero del 2do semestre (alcance del leakage)

- **Variables:** `2nd sem (approved)` y `2nd sem (grade)`. Ambas tienen 19.7% de ceros; verificar en el código si coinciden fila a fila.
- **Evidencia previa:** `zero_approved_2nd_sem` con V=0.55 (83.6% vs 19.5% de deserción); las seis variables de 2do semestre superan a su par de 1er semestre en H.
- **Cruce:** Dropout% por `zero_approved_1st_sem` × `zero_approved_2nd_sem`. La celda clave es "aprobó algo en 1er sem y cero en 2do", con al menos ~154 casos (19.7% − 16.2% de 4424).
- **Alcance de la evidencia (corrección de framing):** este cruce no puede, por sí solo, distinguir "el cero marca la salida del estudiante" de "el cero es una señal adicional de deterioro". La exclusión del bloque de 2do semestre se sostiene en el criterio de disponibilidad temporal (sección 2.2): esos valores no existen al momento de predecir.
- **Qué aporta el cruce:** cuantifica el costo de la exclusión, es decir, cuánta información sobre Dropout aporta el 2do semestre más allá del 1ro.
- **Decisión que habilita (D2):** la exclusión se mantiene por diseño. El resultado define si vale documentar un modelo complementario "de etapa tardía", como se planteó en el Paso 1.

### Sección 6: Redundancia entre numéricas

- **Variables:** `Admission grade`, `Previous qualification (grade)`, `1st sem (enrolled)`, `(evaluations)`, `(approved)`, `(grade)`.
- **Evidencia previa:** en la matriz de Spearman del 3.2 hay una celda naranja entre las dos notas de ingreso (valor por confirmar) y bloques correlacionados en 1er semestre.
- **Cruces:** pairplot coloreado por Target, más los valores numéricos de Spearman. Verificar si `approved ≤ enrolled` se cumple siempre (se espera, no está confirmado).
- **Criterio de decisión (propuesto):** |ρ| ≥ 0.8 entre dos variables disponibles en el mismo momento indica redundancia. Se conserva la más simple o se deriva una tasa de aprobación (`approved / enrolled`).
- **Decisión que habilita (D8):** qué numéricas de 1er semestre y de ingreso se conservan o se combinan.

## 5. Lista 2 — Variables fuera del análisis (21)

| Grupo | Variables | Decisión de FE | Por qué no entran a un cruce dirigido |
| --- | --- | --- | --- |
| A. Sin señal y casi constantes | `Nacionality`, `International`, `Educational special needs` | Excluir del set inicial | p=0.23, 0.53 y 0.73; concentración 97.5%, 97.5% y 98.8%; Nacionality e International redundantes (χ²=4424). Quedan ~110, ~110 y 51 casos en la categoría minoritaria. Limitación: que no haya asociación marginal no descarta del todo un efecto condicional |
| B. Sin decisión pendiente | `Application order`, `Displaced` | Mantener tal cual | Application order es numérica única (H=47.3). Displaced tiene V=0.11 y ningún paso del FE depende de un cruce; su hallazgo contraintuitivo va a la discusión cualitativa |
| C. Alta cardinalidad | `Mother's qualification`, `Father's qualification`, `Mother's occupation`, `Father's occupation`, `Previous qualification` | Agrupar por frecuencia y significado | Las tablas bivariables ya dan las tasas por categoría (Otros de qualification ≈67%; ocupación de la madre códigos 0 y 90 ≈69-73%). Los cruces de 28×33 niveles dejan celdas vacías. La redundancia madre–padre (χ²=5209.9) la cubre la matriz de Cramér's V |
| D. Ceros abundantes y señal débil | `credited` y `without evaluations` (1er y 2do sem) | Binarizar o excluir | 87-94% de ceros; credited 1er sem no significativo (p=0.30). Con 6-13% de casos no nulos, los cruces no informan |
| E. 2do semestre sin prueba individual | `2nd sem (enrolled)`, `(evaluations)` | Siguen la decisión del bloque (D2) | Comparten el patrón sistemático de H mayor que su par de 1er semestre; se decide como bloque |
| F. Nivel cohorte | `Unemployment rate`, `Inflation rate`, `GDP` | Decidir por validación con modelo, con cautela | 9-10 valores únicos; H=12.9 (desempleo) y 14.4 (GDP); inflación no significativa (p=0.30). No hay variable de año para condicionar y no hay redundancia con otras variables |
| G. Celdas delgadas | `mothers_qualification_unknown`, `fathers_qualification_unknown` | Mantener | 72-74% vs ≈31% de deserción, pero n=130 y 112: los cruces con otras variables dejan celdas de decenas de casos |

## 6. Verificación de cobertura (38 predictoras)

- **Dentro (17):** `Gender`, `Course`, `Age at enrollment`, `Application mode`, `Daytime/evening attendance`, `Marital status`, `Debtor`, `Tuition fees up to date`, `Scholarship holder`, `1st sem (approved)`, `2nd sem (approved)`, `2nd sem (grade)`, `Admission grade`, `Previous qualification (grade)`, `1st sem (enrolled)`, `1st sem (evaluations)`, `1st sem (grade)`.
- **Fuera (21):** grupos A (3) + B (2) + C (5) + D (4) + E (2) + F (3) + G (2).
- **Total:** 17 + 21 = 38.
- Las 19 categóricas/booleanas quedan cubiertas por la matriz de Cramér's V y las 19 numéricas por la matriz de Spearman.

## 7. Registro de decisiones para el Paso 4

| ID | Decisión | Depende de | Estado previo |
| --- | --- | --- | --- |
| D1 | Binarizar `Target` como Dropout vs resto (opción A) | Sección 2.1 + sensibilidad B | Decidido |
| D2 | Excluir el bloque de 2do semestre del modelo de alerta temprana | Sección 5 + momento de predicción (2.2) | Decidido por diseño; el cruce cuantifica el costo |
| D3 | Tratamiento de `Gender` | Sección 1 | Pendiente de evidencia |
| D4 | Representación del perfil no tradicional; destino de evening y marital | Sección 2 | Pendiente de evidencia |
| D5 | Fusionar o mantener `Debtor` y `Tuition fees up to date` | Sección 3 | Pendiente de evidencia |
| D6 | Crear o no una interacción beca × mora | Sección 3 | Pendiente de evidencia |
| D7 | Forma del heurístico y features académico-financieras | Sección 4 | Pendiente de evidencia |
| D8 | Numéricas redundantes de 1er semestre y de ingreso; derivar tasa de aprobación | Sección 6 | Pendiente de evidencia |
| D9 | Excluir `Nacionality`, `International`, `Educational special needs` | Bivariable 3.2 (sin cruce) | Decidido, con la limitación del grupo A |
| D10 | Agrupar alta cardinalidad por frecuencia y significado | Grupo C | Método decidido; estrategia exacta a validar con modelo |
| D11 | Binarizar o excluir variables con ceros abundantes | Grupo D | Validar con modelo (Pasos 5-6) |
| D12 | Incluir o no las variables de cohorte | Grupo F | Validar con modelo (Pasos 5-6) |
| D13 | Mantener las banderas `*_qualification_unknown` | Grupo G | Decidido |
| D14 | Mantener `Application order` y `Displaced` tal cual | Grupo B | Decidido |

## 8. Heurístico y línea base de referencia

### Reglas a evaluar

- **H1 (original, Paso 1):** riesgo si `Debtor == True` **o** `approved < enrolled / 2` en el 1er semestre.
- **H2 (refinada):** riesgo si `Tuition fees up to date == False` **o** `1st sem (approved) == 0`.
- Se evalúan ambas para dejar trazabilidad de por qué se reemplaza la regla original. Cláusula fijada antes de ejecutar: si la sección 3 muestra que `Debtor` aporta sobre `Tuition`, se revisa H2 (resolución abajo).

### Resolución de la cláusula de revisión de H2 (decidido: no se revisa)

- La cláusula ("si `Debtor` aporta sobre `Tuition`, se revisa H2") se fijó antes de ejecutar. En la ejecución de verificación, la sección 3 mostró que `Debtor` sí aporta dentro de quienes tienen `Tuition fees up to date` (a confirmar al ejecutar en el repo).
- **Decisión:** no revisar H2. H1 y H2 son la línea base de referencia y se mantienen tal como se fijaron. No se definen reglas adicionales.
- **Razón:** el heurístico no busca resolver el problema ni complejizarlo; su función es dar un piso a superar, y ese piso ya está definido con H1 y H2. Además, cada ajuste sobre los mismos datos aumenta el optimismo in-sample, el modelo aprende las combinaciones por sí solo y el piso formal se mide con partición de datos en el Paso 5.
- **Pendiente para el Paso 4 (D7 y D8):** al ejecutar, comparar H1 y H2. Si H2 pierde recall frente a H1 por haber reemplazado el criterio académico (`approved < enrolled / 2`) por uno más estricto (`approved == 0`), evaluar la tasa de aprobación (`approved / enrolled`) como feature frente a la bandera de cero.

### Métricas

- Precision, recall y F1 sobre la clase Dropout, y matriz de confusión.
- Comparación contra el clasificador trivial (siempre "no deserta").
- Repetido bajo la opción B (excluyendo `Enrolled`) como chequeo de sensibilidad.

### Limitación que debe quedar explícita

Las reglas se eligieron mirando estos mismos datos, por lo que su desempeño es una estimación **optimista** (in-sample). Sirve como referencia mínima a superar, no como estimación del desempeño real. La línea base formal se evalúa con partición de datos en el Paso 5.

## 9. Qué cierra este EDA y qué deja abierto

**Cierra con evidencia (o con decisión de diseño explícita):**

- D2 (bloque de 2do semestre), D3 (Gender), D4 (perfil no tradicional), D5 y D6 (variables financieras), D7 (heurístico), D8 (redundancia numérica), D9, D13 y D14.

**Queda abierto para validar con modelo (Pasos 5-6, comparando el set con y sin cada cambio):**

- D10 (estrategia de agrupación), D11 (ceros abundantes) y D12 (variables de cohorte). Son decisiones sobre valor predictivo marginal, y eso lo mide un modelo, no un cruce.

## 10. Limitaciones metodológicas reconocidas

- **Análisis descriptivo, no inferencial:** con muchas celdas y comparaciones simultáneas no se persiguen p-valores por celda. Se reportan tasas y `n`, y las decisiones se toman con los criterios de las secciones 4 y 5.
- **Umbrales propuestos:** 2/3 de programas, 10 puntos porcentuales, |ρ| ≥ 0.8 y n < 30 son convenciones de trabajo, no estándares. Se fijan antes de ejecutar para no ajustarlos al resultado.
- **EDA sobre el dataset completo:** las decisiones de FE se toman viendo todos los datos, sin partición previa. Es una fuente pequeña de optimismo en la evaluación posterior. Se mitiga manteniendo las decisiones gruesas (excluir, agrupar, marcar) y validando con partición y validación cruzada en los Pasos 5-6.
- **Datos de una sola institución y período** (heredado del Paso 1).

## Referencias

- Zapata, J. R. (2024). *3.3 Análisis Multivariable*. Ciencia de datos en producción. <https://joserzapata.github.io/post/ciencia-datos-proyecto-python/3-analysis/multivariate-data-analysis/>
- Bergsma, W. (2013). A bias-correction for Cramér's V and Tschuprow's T. *Journal of the Korean Statistical Society*, 42(3).
- Diccionario de variables: `docs/codebook_uci_dropout.md` (este repositorio).
- Registros del Paso 3.1 y 3.2 (hallazgos citados como evidencia previa).

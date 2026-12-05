# Notebooks

Los notebooks se ordenan por etapa del proyecto (una carpeta numerada por etapa) y, dentro de cada
etapa, por experimento:

- `experimento_a_uci/`: Experimento A, con el conjunto de datos de la UCI (Portugal).
- `experimento_b_pucp/`: Experimento B, con el conjunto de datos del PUCP (Perú).
- `experimento_c_uci/`: Experimento C, con el conjunto de datos de la UCI; su aplicación se
  describe en [`7-deploy/experimento_c_uci/README.md`](7-deploy/experimento_c_uci/README.md).

Cada notebook se nombra con su etapa, su orden dentro de ella y una descripción corta:
`<etapa>_<orden>_<descripcion>.ipynb`. Para leer los resultados sin ejecutar nada, ver
[`docs/resultados/`](../docs/resultados/README.md).

## Mapa

Cifras tomadas de las conclusiones de cada notebook. Tiempos medidos el 28 y 29 de noviembre de 2026
en el computador del autor, con los resultados ya guardados en `data/`.

| Notebook | Experimento | Pregunta | Resultado clave | Depende de | Tarda | ¿Escribe en `data/`? |
| --- | --- | --- | --- | --- | --- | --- |
| [1](1-data/experimento_a_uci/1_entendimiento_problema.ipynb) | A (UCI) | ¿Qué problema se resuelve, cómo se mide y con qué datos? | Fija el objetivo, la métrica de partida y las columnas de la UCI que se usan | Archivo de la UCI en `01_raw/` | 3 s | Sí: `01_raw/uci_dropout_selected.csv` |
| [2](2-exploration/experimento_a_uci/2_exploracion_inicial.ipynb) | A (UCI) | ¿Qué problemas de calidad tienen los datos crudos? | Reglas de consistencia, registros del programa 171 por marcar, códigos "sin dato" y un posible valor de relleno (133,1) en la nota previa | 1 | 3 s | Sí: `02_intermediate/` (archivo tipado) |
| [3.1 A](3-analysis/experimento_a_uci/3_1_analisis_univariable.ipynb) | A (UCI) | ¿Cómo se distribuye cada variable? | 4.424 estudiantes; con la variable objetivo original desertó el 32,1 %; con la vigente, el 5,3 % en el segundo semestre | 2 | 14 s | No |
| [3.2 A](3-analysis/experimento_a_uci/3_2_analisis_bivariable.ipynb) | A (UCI) | ¿Qué variables se relacionan con el resultado original? | El desempeño académico es el bloque más fuerte; las variables del segundo semestre tienen fuga de información y quedan fuera de la alerta temprana | 2 | 13 s | No |
| [3.3 A](3-analysis/experimento_a_uci/3_3_analisis_multivariable.ipynb) | A (UCI) | ¿Hay confusión, redundancia o interacciones entre variables? | Decisiones D1 a D14 para el paso 4: la brecha de género se mantiene en los 10 programas elegibles (de 20,0 a 17,3 puntos al ajustar), la edad resume el perfil no tradicional y las variables financieras se suman sin interacción | 2 | 11 s | No |
| [3.4](3-analysis/experimento_a_uci/3_4_exploracion_objetivo_semestral.ipynb) | A (UCI) | ¿Qué cambia con la variable objetivo semestral? | 12,8 % de deserción en el periodo 1 y 5,3 % en el periodo 2; la tasa de aprobación es la variable más fuerte (0,379) | 4.2 | 6 s | No |
| [3.1 B](3-analysis/experimento_b_pucp/3_1_notas_y_psicosociales.ipynb) | B (PUCP) | ¿A cuántos estudiantes con intención alta de desertar no los ven las notas? | 62 de 135 (45,9 %) tienen buen promedio; área ROC del promedio de 0,570; con buen promedio, 9 de 11 subescalas distinguen la intención alta | Archivo del PUCP en `01_raw/` | 69 s | No |
| [3.2 B](3-analysis/experimento_b_pucp/3_2_validez_incremental.ipynb) | B (PUCP) | ¿Cuánta información agregan las variables psicosociales a las notas? | El área ROC sube de 0,551 a 0,670: +0,119 (de 0,057 a 0,182; valor p de 0,002) | Archivo del PUCP en `01_raw/` | 24 s | No |
| [3.3 B](3-analysis/experimento_b_pucp/3_3_seleccion_factores.ipynb) | B (PUCP) | ¿Qué variables se asocian con la intención alta de desertar y aportan las psicosociales algo más allá de las notas? | El promedio queda en el puesto 11 de 16 y no aporta sobre las sociodemográficas (p = 0,105); las 11 subescalas sí (razón de verosimilitudes de 57,73; p < 0,001); con buen promedio, 6 de 11 subescalas distinguen la intención alta (Mann-Whitney con Bonferroni) | Archivo del PUCP en `01_raw/` | 4 s | No |
| [4.1](4-feat_eng/experimento_a_uci/4_1_base_persona_periodo.ipynb) | A (UCI) | ¿Cómo se arma la base de un registro por estudiante y semestre? | 4.209 estudiantes, 7.880 registros y 732 casos; partición por estudiante: 3.367 de entrenamiento y 842 de prueba (39 casos del periodo 2) | 2 | 4 s | Sí: `03_primary/` (la partición) |
| [4.2](4-feat_eng/experimento_a_uci/4_2_ingenieria_variables.ipynb) | A (UCI) | ¿Qué variables entran al modelo? | 25 predictoras y 3 financieras solo para sensibilidad; 67 columnas y 59 parámetros, dentro de la banda de Riley (33 a 68) | 4.1 | 4 s | Sí: `04_feature/` |
| [5.1](5-models/experimento_a_uci/5_1_seleccion_modelos.ipynb) | A (UCI) | ¿Qué configuración gana en la validación cruzada? | Gradient Boosting con los dos semestres; Recall al 10 % de 67 % frente a 63,5 % de la regla de aprobación, sin diferencia clara; las variables financieras no aportan | 4.2 | 40 s | Sí: `07_model_output/` (la configuración ganadora siempre; las mediciones solo si faltan) |
| [5.2](5-models/experimento_a_uci/5_2_evaluacion_final.ipynb) | A (UCI) | ¿Se sostiene el modelo en el conjunto de prueba? | Recall al 10 % de 0,641 (25 de 39 con 73 llamadas), sin diferencia clara con la regla; Average Precision de 0,484; riesgo predicho de 4,9 % frente a 5,3 % real | 4.2, 5.1 | 88 s | Sí: reentrena y reescribe `06_models/` y sus resultados en `07_model_output/` |
| [5.3](5-models/experimento_a_uci/5_3_comparacion_ampliada.ipynb) | A (UCI) | ¿Otro algoritmo, el balanceo o un stacking mejoran al elegido? | Gana el mismo Gradient Boosting sin balanceo (Recall al 10 % de 66,3 %); XGBoost empata y el stacking no mejora; cinco finalistas | 4.2 | 7 s (horas la primera vez) | Sí: `07_model_output/` (los consolidados siempre; las repeticiones solo si faltan) |
| [5.4](5-models/experimento_a_uci/5_4_evaluacion_finalistas.ipynb) | A (UCI) | ¿Cómo rinden los 13 candidatos en el conjunto de prueba? | El modelo final no cambia; Precision de 0,342 y F1-score de 0,446 en los desertores; balancear no conviene | 4.2, 5.2, 5.3 | 111 s | Sí: `07_model_output/` (las predicciones solo si faltan) |
| [5.5](5-models/experimento_a_uci/5_5_significancia_finalistas.ipynb) | A (UCI) | ¿Hay diferencia real entre los cinco finalistas? | No: valores p de Friedman de 0,701 y 0,809, y ninguna de las 16 comparaciones de a dos es significativa | 5.3, 5.4 | 7 s | No |
| [5.6](5-models/experimento_a_uci/5_6_sensibilidad.ipynb) | A (UCI) | ¿Cuánto pesan los empates de la regla de aprobación? | La regla encuentra entre 23 y 26 de los 39 casos según el desempate (24,95 en promedio); el modelo, 25 | 4.2, 5.2, 5.3 | 6 s | No |
| [5.7](5-models/experimento_a_uci/5_7_sensibilidad_balanceo.ipynb) | A (UCI) | ¿Cambia algo si SMOTENC crea más desertores (0,50 frente a 0,25)? | No: el balanceo sigue sin mejorar el orden de la lista y, con 0,50, los ensambles de árboles subestiman el riesgo promedio (de 2,0 % a 2,2 %, frente a 5,3 % real); el modelo elegido no cambia | 4.2, 5.3, 5.4 | 44 s (13,5 min de validación cruzada la primera vez) | Solo la primera vez: archivos nuevos en `07_model_output/` |
| [5.8](5-models/experimento_a_uci/5_8_verificacion_orden_directora.ipynb) | A (UCI) | ¿Cambia algo con el orden de la directora (escalar → SMOTENC → dummies → modelo)? | No: resultados equivalentes al orden actual; ninguna de las 24 comparaciones muestra diferencia (en la validación cruzada, de −0,012 a 0,000 en Average Precision y de −0,010 a +0,013 en Recall al 10 %); el modelo elegido no cambia | 4.2, 5.3, 5.4 | 83 s (12,9 min de validación cruzada la primera vez) | Solo la primera vez: archivos nuevos en `07_model_output/` |
| [6.1](6-interpretation/experimento_a_uci/6_1_interpretacion.ipynb) | A (UCI) | ¿Qué aprendió el modelo (SHAP) y rinde igual con hombres y mujeres? | Al cerrar el primer semestre, la tasa de aprobación concentra el 47,0 % de la importancia SHAP, frente a 7,9 % de la siguiente (evaluaciones del primer semestre); entre hombres y mujeres, sin diferencia clara en área ROC, Recall ni calibración, y más falsas alarmas en hombres (0,119 frente a 0,047 en la validación cruzada) | 2, 4.2, 5.1, 5.2 | 6,5 min | Sí: `07_model_output/` (SHAP y equidad) |
| [8.1](8-reports/experimento_a_uci/8_1_figuras_informe.ipynb) | A (UCI) | ¿Cómo se ven los resultados en las figuras del informe? | Figuras F1 a F9 y F13, comprobadas con lo guardado; se guardan solo si se define `FIGURAS_INFORME` | 2, 4.1, 4.2, 5.1, 5.2, 5.3, 6.1 | 11 s | No |
| [c_1](5-models/experimento_c_uci/c_1_clasificacion_target_original.ipynb) | C (UCI) | ¿Qué modelo clasifica mejor con la variable objetivo original? | XGBoost con SMOTENC; en la validación cruzada estratificada de 10 pliegues, F1 de 0,792, Recall de 0,763, Precision de 0,823 y área ROC de 0,910; elegido entre 12 candidatos por F1, luego Recall y luego el menor tiempo de entrenamiento (Friedman y Nemenyi) | 2 | 55 min | Sí: `05_model_input/experimento_c/` (los 842 reservados) y `06_models/experimento_c/` (el modelo) |
| [c_2](7-deploy/experimento_c_uci/c_2_despliegue.ipynb) | C (UCI) | ¿Cómo rinde el modelo con los 842 reservados y cupos de atención del 10, 20 y 30 %? | Precision de 0,794, Recall de 0,746, F1 de 0,769 y área ROC de 0,904; con el cupo del 10 %, 83 de los 84 contactados desertaron | c_1 | Menos de 5 min | Sí: `07_model_output/experimento_c/resultados_despliegue.xlsx` |
| [c_3](8-reports/experimento_c_uci/c_3_figuras_informe.ipynb) | C (UCI) | ¿Cómo se ven los resultados del Experimento C en las figuras del informe? | Figuras N1 (procedimiento), N3 (cupos de atención), N4 (factor de mayor peso en los 84 de riesgo alto) y N6 (importancia SHAP: las 10 primeras variables suman el 74,1 %), comprobadas con las cifras del c_1 y el c_2; se guardan solo si se define `FIGURAS_INFORME` | 2, c_1 | Menos de 5 min | No |

## Cómo se ejecutan

**Orden.** Experimento A: 1, 2, 3.1 A a 3.3 A, 4.1, 4.2, 3.4, 5.1, 5.2, 5.3, 5.4, 5.5 a 5.8, 6.1 y
8.1. El 3.4 va después del 4.2 porque lee sus variables. Con los resultados ya guardados, todo el
Experimento A tarda unos 14 minutos. Experimento B: 3.1 B, 3.2 B y 3.3 B, independientes del A (unos
1,6 minutos).

**El 4.1 se ejecuta una sola vez.** Hace la partición en entrenamiento y prueba, y todo el
experimento depende de ella.

**Qué escribe en `data/`.**

- Rehacen la cadena de datos: 1, 2, 4.1 y 4.2.
- Reescriben resultados: 5.1, 5.2 (que reentrena el modelo guardado), 5.3, 5.4 y 6.1. Si ya
  existen, 5.1, 5.3 y 5.4 cargan sus mediciones más largas en lugar de volver a calcularlas.
- Solo la primera vez: 5.7 y 5.8.
- Solo leen: 3.1 A a 3.4, 3.1 B a 3.3 B, 5.5, 5.6 y 8.1.

**Reproducibilidad.** Volver a ejecutar en una copia del repositorio, con su `data/`, los notebooks
1, 2, 4.1, 4.2, 5.1 a 5.4 y 6.1 reescribió 24 archivos idénticos byte a byte a los guardados,
incluidos la partición y los dos modelos. Las mediciones largas que esos notebooks cargan si ya
existen (validación cruzada del 5.1 y del 5.3 por repetición y predicciones de la prueba del 5.4)
no se recalcularon.

**Comando.** Para ejecutar un notebook sin modificar su archivo en el repositorio:

```bash
uv run jupyter nbconvert --to notebook --execute --output-dir <carpeta fuera del repositorio> <notebook>
```

El notebook ejecutado queda en esa carpeta. Esto no evita que los notebooks de la lista anterior
escriban en `data/`. nbstripout borra las salidas al hacer commit.

## Demostración

`7-deploy/experimento_a_uci/app.py` es la demostración en Streamlit: tres páginas en `paginas/`
(«Inicio», «Predecir mis estudiantes» y «Resumen del grupo»), con las piezas comunes en `comun.py`.
Lee el modelo del 5.2 y los archivos guardados de la prueba; no escribe en `data/`. El comando está
en la sección Ejecución de `README.md`.

`7-deploy/experimento_c_uci/app_c.py` es la aplicación del Experimento C; ver
[`7-deploy/experimento_c_uci/README.md`](7-deploy/experimento_c_uci/README.md).

## Estructura

```text
notebooks/
├── 1-data/experimento_a_uci/
│   └── 1_entendimiento_problema.ipynb
├── 2-exploration/
│   ├── experimento_a_uci/2_exploracion_inicial.ipynb
│   └── experimento_b_pucp/                  # vacía
├── 3-analysis/
│   ├── experimento_a_uci/
│   │   ├── 3_1_analisis_univariable.ipynb
│   │   ├── 3_2_analisis_bivariable.ipynb
│   │   ├── 3_3_analisis_multivariable.ipynb
│   │   └── 3_4_exploracion_objetivo_semestral.ipynb
│   └── experimento_b_pucp/
│       ├── 3_1_notas_y_psicosociales.ipynb
│       ├── 3_2_validez_incremental.ipynb
│       └── 3_3_seleccion_factores.ipynb
├── 4-feat_eng/experimento_a_uci/
│   ├── 4_1_base_persona_periodo.ipynb       # partición en entrenamiento y prueba
│   └── 4_2_ingenieria_variables.ipynb
├── 5-models/experimento_a_uci/
│   ├── 5_1_seleccion_modelos.ipynb
│   ├── 5_2_evaluacion_final.ipynb
│   ├── 5_3_comparacion_ampliada.ipynb
│   ├── 5_4_evaluacion_finalistas.ipynb
│   ├── 5_5_significancia_finalistas.ipynb
│   ├── 5_6_sensibilidad.ipynb
│   ├── 5_7_sensibilidad_balanceo.ipynb
│   └── 5_8_verificacion_orden_directora.ipynb
├── 5-models/experimento_c_uci/
│   └── c_1_clasificacion_target_original.ipynb  # entrenamiento del modelo del C
├── 6-interpretation/experimento_a_uci/
│   └── 6_1_interpretacion.ipynb
├── 7-deploy/experimento_a_uci/
│   ├── app.py                               # demostración en Streamlit: navegación
│   ├── comun.py                             # piezas comunes de las páginas
│   └── paginas/                             # inicio.py, predecir.py y resumen.py
├── 7-deploy/experimento_c_uci/              # aplicación del C: ver su README.md
│   ├── README.md
│   ├── app_c.py
│   ├── comun_c.py
│   ├── c_2_despliegue.ipynb                 # despliegue con los 842 reservados
│   └── paginas/                             # inicio_c.py, predecir_c.py y resumen_c.py
├── 8-reports/experimento_a_uci/
│   └── 8_1_figuras_informe.ipynb
└── notebook_template.ipynb                  # plantilla para notebooks nuevos
```

Los notebooks 3.4, 4.2, 5.1 a 6.1 y 8.1 usan el paquete `desercion`, y 3.1 B a 3.3 B su estilo de
figuras y funciones auxiliares como `PROJECT_DIR` y `format_p_value` (ver `src/README.md`). Las
decisiones de diseño están en `docs/plan_accion_experimento_a.md`,
`docs/decisiones_diseno_experimento_a.md` y `docs/decisiones_diseno_experimento_b.md`.

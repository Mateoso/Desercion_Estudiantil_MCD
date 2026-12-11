# Notebooks

Los notebooks se ordenan por etapa del proyecto (una carpeta numerada por etapa) y, dentro de cada
etapa, por conjunto de datos o experimento:

- `uci/`: notebooks 1, 2 y 3.1 a 3.3, con los datos de la UCI (Portugal), que usa el Experimento C.
- `experimento_b_pucp/`: Experimento B, con el conjunto de datos del PUCP (Perú).
- `experimento_c_uci/`: Experimento C, con el conjunto de datos de la UCI; su aplicación se
  describe en [`7-deploy/experimento_c_uci/README.md`](7-deploy/experimento_c_uci/README.md).

Los notebooks del Experimento A, archivado, están en la etiqueta
[`respaldo-antes-de-limpieza`](https://github.com/Mateoso/Desercion_Estudiantil_MCD/tree/respaldo-antes-de-limpieza).

Cada notebook se nombra con su etapa, su orden dentro de ella y una descripción corta:
`<etapa>_<orden>_<descripcion>.ipynb`. Para leer los resultados sin ejecutar nada, ver
[`docs/resultados/`](../docs/resultados/README.md).

## Mapa

Cifras tomadas de las conclusiones de cada notebook. Tiempos medidos en el computador del autor, del
28 de noviembre al 10 de diciembre de 2026, con los resultados ya guardados en `data/`; el del c_1, de su celda 37
(la búsqueda de hiperparámetros, 59,3 minutos, en la copia ejecutada el 3 de diciembre de 2026).

| Notebook | Experimento | Pregunta | Resultado clave | Depende de | Tarda | ¿Escribe en `data/`? |
| --- | --- | --- | --- | --- | --- | --- |
| [1](1-data/uci/1_entendimiento_problema.ipynb) | Datos UCI | ¿Qué problema se resuelve, cómo se mide y con qué datos? | Fija el objetivo, la métrica de partida y las columnas de la UCI que se usan | Archivo de la UCI en `01_raw/` | 3 s | Sí: `01_raw/uci_dropout_selected.csv` |
| [2](2-exploration/uci/2_exploracion_inicial.ipynb) | Datos UCI | ¿Qué problemas de calidad tienen los datos crudos? | Reglas de consistencia, registros del programa 171 por marcar, códigos "sin dato" y un posible valor de relleno (133,1) en la nota previa | 1 | 3 s | Sí: `02_intermediate/` (archivo tipado) |
| [3.1](3-analysis/uci/3_1_analisis_univariable.ipynb) | Datos UCI | ¿Cómo se distribuye cada variable? | 4.424 estudiantes y 39 columnas; Graduate 49,9 %, Dropout 32,1 % y Enrolled 17,9 %; edad con mediana de 20 años y máximo de 70 | 2 | 12 s | No |
| [3.2](3-analysis/uci/3_2_analisis_bivariable.ipynb) | Datos UCI | ¿Qué variables se relacionan con la variable objetivo original? | Cero materias aprobadas en el 2.º semestre: V de Cramér de 0,55 (83,6 % frente a 19,5 % de deserción); matrícula al día, 0,43; beca, 0,30 | 2 | 14 s | No |
| [3.3](3-analysis/uci/3_3_analisis_multivariable.ipynb) | Datos UCI | ¿Qué relaciones se mantienen al combinar variables? | El efecto del género sobrevive al control por programa (10 de 10 programas; 17,3 pp frente a 20,0); la jornada es función exacta del programa (V de 0,998); ningún par de numéricas llega a ρ de 0,8 | 2 | 10 s | No |
| [3.1 B](3-analysis/experimento_b_pucp/3_1_notas_y_psicosociales.ipynb) | B (PUCP) | ¿A cuántos estudiantes con intención alta de desertar no los ven las notas? | 62 de 135 (45,9 %) tienen buen promedio; área ROC del promedio de 0,570; con buen promedio, 9 de 11 subescalas distinguen la intención alta | Archivo del PUCP en `01_raw/` | 69 s | No |
| [3.2 B](3-analysis/experimento_b_pucp/3_2_validez_incremental.ipynb) | B (PUCP) | ¿Cuánta información agregan las variables psicosociales a las notas? | El área ROC sube de 0,551 a 0,670: +0,119 (de 0,057 a 0,182; valor p de 0,002) | Archivo del PUCP en `01_raw/` | 24 s | No |
| [3.3 B](3-analysis/experimento_b_pucp/3_3_seleccion_factores.ipynb) | B (PUCP) | ¿Qué variables se asocian con la intención alta de desertar y aportan las psicosociales algo más allá de las notas? | El promedio queda en el puesto 11 de 16 y no aporta sobre las sociodemográficas (p = 0,105); las 11 subescalas sí (razón de verosimilitudes de 57,73; p < 0,001); con buen promedio, 6 de 11 subescalas distinguen la intención alta (Mann-Whitney con Bonferroni) | Archivo del PUCP en `01_raw/` | 4 s | No |
| [c_1](5-models/experimento_c_uci/c_1_clasificacion_target_original.ipynb) | C (UCI) | ¿Qué modelo clasifica mejor con la variable objetivo original? | XGBoost con SMOTENC; en la validación cruzada estratificada de 10 pliegues, F1 de 0,792, Recall de 0,763, Precision de 0,823 y área ROC de 0,910; elegido entre 12 candidatos por F1, luego Recall y luego el menor tiempo de entrenamiento (Friedman y Nemenyi) | 2 | Aproximadamente 1 h | Sí: `05_model_input/experimento_c/` (los 842 reservados) y `06_models/experimento_c/` (el modelo) |
| [c_2](7-deploy/experimento_c_uci/c_2_despliegue.ipynb) | C (UCI) | ¿Cómo rinde el modelo con los 842 reservados y cupos de atención del 10, 20 y 30 %? | Precision de 0,794, Recall de 0,746, F1 de 0,769 y área ROC de 0,904; con el cupo del 10 %, 83 de los 84 contactados desertaron | c_1 | Menos de 5 min | Sí: `07_model_output/experimento_c/resultados_despliegue.xlsx` |
| [c_3](8-reports/experimento_c_uci/c_3_figuras_informe.ipynb) | C (UCI) | ¿Cómo se ven los resultados del Experimento C en las figuras del informe? | Figuras N1 (procedimiento), N3 (cupos de atención), N4 (factor de mayor peso en los 84 de riesgo alto), N6 (importancia SHAP: las 10 primeras variables suman el 74,1 %) y F13 (arquitectura implementada), comprobadas con las cifras del c_1 y el c_2 (la F13, también con las carpetas y el código del repositorio); se guardan solo si se define `FIGURAS_INFORME` | 2, c_1 | Menos de 5 min | No |
| [c_4](5-models/experimento_c_uci/c_4_regla_referencia.ipynb) | C (UCI) | ¿Cuánto mejor que una regla simple, sin entrenamiento, es el modelo elegido? | Con los 842 reservados, Recall de 0,746 frente a 0,366 y F1 de 0,769 frente a 0,523 (regla de 0 materias aprobadas), y área ROC de 0,904 frente a 0,856 (orden por tasa de aprobación); con los cupos del 10, 20 y 30 %, 6, 7 y 15 desertores más | 2, c_1 | 4 s | No |

## Cómo se ejecutan

**Orden.** Experimento B: 3.1 B, 3.2 B y 3.3 B, independientes entre sí (unos 1,6 minutos).
Experimento C: 1, 2, c_1, c_2, c_3 y c_4 (aproximadamente 1 hora, casi toda en la búsqueda del c_1).
Datos UCI: 3.1, 3.2 y 3.3, después del 2, independientes entre sí (unos 36 segundos).

**Qué escribe en `data/`.**

- Rehacen la cadena de datos: 1 y 2.
- Reescriben resultados: c_1 (los 842 reservados y el modelo) y c_2 (el Excel del despliegue).
- Solo leen: 3.1 B a 3.3 B, 3.1 a 3.3 de la UCI, c_3 y c_4.

**Comando.** Para ejecutar un notebook sin modificar su archivo en el repositorio:

```bash
uv run jupyter nbconvert --to notebook --execute --output-dir <carpeta fuera del repositorio> <notebook>
```

El notebook ejecutado queda en esa carpeta. Esto no evita que los notebooks de la lista anterior
escriban en `data/`. nbstripout borra las salidas al hacer commit.

## Aplicación

`7-deploy/experimento_c_uci/app_c.py` es la aplicación en Streamlit del Experimento C: tres páginas
en `paginas/` («Inicio», «Predecir mis estudiantes» y «Resumen del grupo»), con las piezas comunes
en `comun_c.py`. Lee el modelo del c_1 y los 842 reservados; no escribe en `data/`. El comando está
en el paso 4 de «Cómo reproducirlo» de [`README.md`](../README.md), y el detalle, en
[`7-deploy/experimento_c_uci/README.md`](7-deploy/experimento_c_uci/README.md).

## Estructura

```text
notebooks/
├── 1-data/uci/
│   └── 1_entendimiento_problema.ipynb
├── 2-exploration/
│   ├── uci/2_exploracion_inicial.ipynb
│   └── experimento_b_pucp/                  # vacía
├── 3-analysis/experimento_b_pucp/
│   ├── 3_1_notas_y_psicosociales.ipynb
│   ├── 3_2_validez_incremental.ipynb
│   └── 3_3_seleccion_factores.ipynb
├── 5-models/experimento_c_uci/
│   ├── c_1_clasificacion_target_original.ipynb  # entrenamiento del modelo del C
│   └── c_4_regla_referencia.ipynb               # comparación con una regla simple
├── 7-deploy/experimento_c_uci/              # aplicación del C: ver su README.md
│   ├── README.md
│   ├── app_c.py
│   ├── comun_c.py
│   ├── c_2_despliegue.ipynb                 # despliegue con los 842 reservados
│   └── paginas/                             # inicio_c.py, predecir_c.py y resumen_c.py
├── 8-reports/experimento_c_uci/
│   └── c_3_figuras_informe.ipynb
└── notebook_template.ipynb                  # plantilla para notebooks nuevos
```

Los notebooks 3.1 B a 3.3 B usan el estilo de figuras y funciones auxiliares del paquete
`desercion`, como `PROJECT_DIR` y `format_p_value`, y el c_3, `desercion.experimento_c` y las
etapas del C en `pipelines` (ver `src/README.md`). Las decisiones de diseño están en `docs/decisiones_diseno_experimento_b.md` y
`docs/decisiones_diseno_experimento_c.md`.

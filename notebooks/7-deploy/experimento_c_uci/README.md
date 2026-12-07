# Aplicación del Experimento C

Aplicación en Streamlit del Experimento C (Issue 105). Ordena a un grupo de estudiantes por
riesgo, resalta a los que entran en el cupo de atención elegido y explica con SHAP qué pesó en cada
uno. Corre en el computador local y no escribe en `data/`.

Qué es, cómo se usa, cómo se eligió el modelo, la posibilidad de error y cómo leer las
explicaciones están en la página «Inicio». Este archivo cubre lo demás: cómo abrirla, qué hace
cada página, de qué archivos sale y cómo se prueba.

## Cómo abrirla

Desde la raíz del repositorio, con el entorno instalado (`make install_env`) y los tres archivos
de `data/` de la sección «Qué lee de `data/`»:

```bash
uv run streamlit run notebooks/7-deploy/experimento_c_uci/app_c.py --browser.gatherUsageStats false
```

Se abre en el navegador. Sin esos archivos no puede cargar el modelo.

`data/` no está en el repositorio. Los archivos se generan así:

1. Descargar el CSV de la UCI en `data/01_raw/`, como indica [`data/README.md`](../../../data/README.md).
2. Ejecutar el notebook 1, que escribe `01_raw/uci_dropout_selected.csv`, y luego el notebook 2,
   que escribe `02_intermediate/uci_dropout_typed.parquet`.
3. Ejecutar el notebook c_1, que escribe el modelo y los dos CSV de los 842 reservados.

El Excel que leen las pruebas (`07_model_output/experimento_c/resultados_despliegue.xlsx`) lo
escribe el notebook c_2; la aplicación no lo necesita.

## Qué hace cada página

- **Barra lateral.** Cupo de atención: 10 % (por defecto), 20 % o 30 %. Cambiarlo solo cambia a
  quiénes se resalta como de riesgo alto: no vuelve a calificar. Vale para las tres páginas.
- **«Inicio».** La explicación para quien usa la aplicación. No necesita archivo.
- **«Predecir mis estudiantes».**
  1. *Descargar la plantilla.* Un Excel con tres hojas: `instrucciones`, `estudiantes` y
     `códigos`. Como ejemplo trae los 842 estudiantes reservados para evaluación
     (`test_entradas.csv`); su `student_id` es su fila en el CSV de la UCI, contada desde 0. Los
     100 perfiles de `conf/data_preparation/perfiles_ejemplo_uci_experimento_c.csv` ya no van en
     la plantilla: se conservan para las pruebas que corren sin `data/`.
  2. *Subir el archivo.* Las filas que no pasan la validación se rechazan y se listan, cada una
     con su motivo, en un desplegable; las demás se califican. Si hay valores que el modelo no vio
     al entrenar, una línea dice cuántos son y en qué variables.
  3. *Lista de riesgo.* Los aceptados, ordenados de mayor a menor riesgo, con los de riesgo alto
     resaltados según el cupo. Al elegir una fila se abre la ficha del estudiante: lo que más eleva
     su riesgo y qué pesó en él (piezas SHAP), con un detalle técnico plegado. Se puede descargar
     un Excel con la lista (hoja `resultados`), sin puntajes.
- **«Resumen del grupo».** Cuatro conteos (en el archivo, aceptados, rechazados y riesgo alto), un
  gráfico con la variable que más elevó el riesgo de cada estudiante de riesgo alto y una tabla de
  medianas de riesgo alto frente al resto. Sigue al cupo de la barra lateral.

La carga vive en la sesión del navegador: se conserva al cambiar de página y se pierde al recargar
o cerrar la pestaña. No se guarda en el disco.

## De qué archivos sale: atributos, entrenamiento e inferencia

| Etapa | Qué hace en el C | Dónde está |
|---|---|---|
| Atributos | Escribe y lee la plantilla de Excel; valida cada fila (columnas, celdas vacías, códigos, reglas) y arma las 30 columnas de entrada del modelo, en su orden y con sus tipos | `src/pipelines/feature_pipeline/plantilla.py` (`write_template`, `read_template`, `validate`, `model_input`); códigos en `conf/data_preparation/codigos_uci.json` (del A, sin cambios) y `codigos_uci_experimento_c.json` |
| Entrenamiento | Excluye el programa 171 y separa los 842 reservados. Con los 3.367 restantes compara 12 candidatos (6 algoritmos, sin y con SMOTENC) con validación cruzada estratificada de 10 pliegues, y elige por F1, luego Recall y luego el menor tiempo de entrenamiento (pruebas de Friedman y Nemenyi). Guarda el pipeline elegido: normalización → SMOTENC → codificación one-hot → XGBoost | Notebook `notebooks/5-models/experimento_c_uci/c_1_clasificacion_target_original.ipynb` |
| Inferencia | Carga el modelo, da el orden de riesgo (con desempate por identificador), los umbrales fijos de cada cupo y las piezas SHAP; no balancea ni reentrena | `src/pipelines/inference_pipeline/despliegue.py`, con las mismas funciones que el notebook `c_2_despliegue.ipynb` (las pruebas comprueban que dan lo mismo) |
| Inferencia (para la aplicación) | Califica el grupo subido, arma los textos, la ficha, el Excel de resultados y el resumen | `src/desercion/experimento_c/aplicacion.py` |
| Aplicación | Navegación, barra lateral y piezas comunes de las páginas | `notebooks/7-deploy/experimento_c_uci/`: `app_c.py`, `comun_c.py` y `paginas/` (`inicio_c.py`, `predecir_c.py`, `resumen_c.py`). Los archivos llevan `_c` para que mypy no los confunda con los del A; las direcciones de las páginas no lo llevan (`/predecir`, `/resumen`) |

`src/desercion/experimento_c/perfiles_ejemplo.py` generó una sola vez los 100 perfiles de
`conf/`; la aplicación no lo usa. La preparación y la inferencia del C están en su etapa de
`src/pipelines/`; el entrenamiento sigue en el c_1 y `src/pipelines/training_pipeline/` queda como
esqueleto (ver `src/README.md`).

## Qué lee de `data/` (solo lectura)

| Archivo | Lo escribe | La aplicación lo usa para |
|---|---|---|
| `06_models/experimento_c/modelo-cla.pkl` | notebook c_1 | calificar y calcular las piezas SHAP |
| `05_model_input/experimento_c/test_entradas.csv` | notebook c_1 | las filas de la plantilla de ejemplo y los umbrales fijos de cada cupo |
| `05_model_input/experimento_c/test_salidas.csv` | notebook c_1 | solo el recuadro «Posibilidad de error» |

No escribe nada en `data/`: la plantilla y el Excel de resultados se arman en memoria y se
descargan desde el navegador, y `write_template` se niega a escribir dentro de `data/`. Los
umbrales se calculan en memoria al abrir la aplicación.

Fuera de la aplicación: el notebook c_1 lee `02_intermediate/uci_dropout_typed.parquet` (del
notebook 2) y el c_2 escribe `07_model_output/experimento_c/resultados_despliegue.xlsx`, que solo
leen las pruebas y `perfiles_ejemplo.py`.

## Pruebas

```bash
uv run pytest tests/test_experimento_c.py tests/test_app_experimento_c.py
```

`make test` también las corre, junto con las del resto del repositorio. Las de la aplicación
tardan más, porque cargan el modelo y calculan las piezas SHAP.

- `tests/test_experimento_c.py` (49 pruebas): los módulos del C.
  - Sin `data/` (35): desempate y cupos con datos pequeños, validación de la plantilla (cada regla
    con su motivo), códigos y nombres en español, hojas de la plantilla, ida y vuelta del Excel, que
    no se escriba dentro de `data/`, los 100 perfiles de `conf/` (100 aceptados, y 8 rechazados al
    sumarles las filas con errores), la ficha, los textos, el Excel de resultados sin puntajes y el
    resumen.
  - Con `data/` (14): que `despliegue.py` dé los mismos valores no vistos, orden, resaltados,
    factores, umbrales y resultados por cupo que el notebook c_2; que los 842 de la plantilla de
    ejemplo den el resultado del c_2 de punta a punta (84, 168 y 253 de riesgo alto); que los
    perfiles se reproduzcan desde `data/`; la descripción del modelo; y que los 4.209 estudiantes
    de la UCI pasen la validación (esta necesita además el CSV original en `01_raw/`).
- `tests/test_app_experimento_c.py` (16 pruebas, todas con `data/`): abre la aplicación con
  `AppTest` de Streamlit, sin navegador. Revisa «Inicio», el recuadro de error de cada cupo, la
  página de predicción con la plantilla de ejemplo, que el cupo cambie los resaltados sin volver a
  calificar, los errores del archivo, que la carga se conserve al cambiar de página, la ficha, el
  resumen con y sin archivo, que el resumen siga al cupo y la especificación del gráfico.

Si faltan los archivos de `data/`, las pruebas que los necesitan se saltan, como en la integración
continua.

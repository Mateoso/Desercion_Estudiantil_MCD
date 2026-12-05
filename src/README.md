# Código fuente

El código que comparten los notebooks está en el paquete `desercion`, que `uv sync` instala en modo editable (`import desercion`).

```text
src/
├── desercion/
│   ├── figuras.py            # estilo común de las figuras del informe (8.1, 3.1 B y 3.2 B)
│   ├── experimento_c/        # Experimento C (UCI, Issue 105)
│   └── experimento_a/        # Experimento A (datos de la UCI)
│       ├── constantes.py     # semilla, momentos, fracciones de llamadas y candidatos
│       ├── datos.py          # rutas, grupos de variables y carga de datos
│       ├── validacion.py     # grupos de la validación cruzada repetida, por estudiante
│       ├── modelos.py        # preprocesador, algoritmos y búsqueda de perillas
│       ├── balanceo.py       # SMOTENC por momento y corrección de probabilidades
│       ├── stacking.py       # stacking: seis modelos base y un modelo jefe
│       ├── metricas.py       # llamadas al % de mayor riesgo, métricas por clase y calibración
│       ├── remuestreo.py     # remuestreo de estudiantes e intervalos por percentiles
│       └── demostracion.py   # tabla, nombres legibles y textos de la demostración (paso 8)
├── pipelines/                # flujo de estudiantes nuevos (Issue 64): import pipelines
│   ├── feature_pipeline/
│   │   ├── preparacion.py    # chequeo de la tabla de entrada y registro del periodo 2 (4.2)
│   │   ├── plantilla.py      # plantilla de Excel: instrucciones, estudiantes y códigos
│   │   └── perfiles_ejemplo.py  # genera una vez los 100 perfiles de ejemplo (en conf/)
│   ├── inference_pipeline/
│   │   └── inferencia.py     # riesgo del modelo A y piezas SHAP (6.1) en la tabla de la demo
│   └── training_pipeline/    # vacía: el entrenamiento está en los notebooks 5.x
└── data/, model/, inference/ # carpetas de la plantilla, solo con __init__.py; no se usan
```

- Los notebooks 3.4, 4.2 y 5.1 a 6.1 importan estos módulos. La demostración en Streamlit (`notebooks/7-deploy/experimento_a_uci/app.py`) importa `demostracion.py`, que separa el origen de los datos (los archivos guardados del conjunto de prueba) de su presentación; el formato de la tabla que reciben las pantallas está en su docstring.
- `pipelines` simula cómo una oficina de bienestar cargaría estudiantes nuevos al cerrar el primer semestre; no es un sistema de producción. `preparacion.py` revisa la tabla (columnas, celdas vacías, valores no numéricos, códigos de `conf/data_preparation/codigos_uci.json`, reglas de consistencia del notebook 2, materias inscritas y nota 0) y arma las variables con las funciones del notebook 4.2; `add_grouped_features` es la versión defensiva de la del notebook (Issue 84), con resultados idénticos en los datos del experimento. `plantilla.py` escribe y lee la plantilla de Excel, con filas de ejemplo inventadas. `inferencia.py` lee el modelo A guardado, calcula el riesgo y las piezas SHAP con la función del notebook 6.1, copiada sin cambios, y devuelve la tabla de la demostración (`build_demo_table`) y la de rechazados. No balancea, no reentrena y no escribe en `data/`. `training_pipeline/` queda vacía porque no se reentrena: el modelo sale de los notebooks 5.x.
- La mayoría de las funciones cita en su docstring, en el de su clase o en un comentario la decisión de `docs/plan_accion_experimento_a.md` que implementa. La relación de las funciones con su decisión está en las tablas de las Issues B y C de `docs/revision_codigo_experimento_a.md`.
- Pruebas, en `tests/`. Las marcadas con (data) se saltan si faltan los archivos de `data/`, como
  en la integración continua:
    - `test_experimento_a.py`: el paquete del Experimento A, con datos sintéticos.
    - `test_figuras.py`: el estilo común de las figuras.
    - `test_preparacion_estudiantes_nuevos.py`: el flujo de estudiantes nuevos, con las filas de
      ejemplo de la plantilla.
    - `test_reproducibilidad.py` (data): los resultados guardados frente a `data/referencia_revision/`.
    - `test_demostracion_datos.py` (data): la tabla de la demostración con los archivos guardados.
    - `test_equivalencia_estudiantes_nuevos.py` (data): los estudiantes de prueba pasados por el
      flujo de estudiantes nuevos.
    - `test_app_demostracion.py` (data): prueba de humo de las tres páginas de la demostración.
    - `test_inicio_cifras.py` (data): las cifras de la página Inicio frente a los notebooks.
    - `test_experimento_c.py` (en parte, data): los módulos del Experimento C.
    - `test_app_experimento_c.py` (data): las tres páginas de la aplicación del C.
      Detalle de ambas en `notebooks/7-deploy/experimento_c_uci/README.md`.

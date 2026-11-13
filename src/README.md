# Código fuente

El código que comparten los notebooks está en el paquete `desercion`, que `uv sync` instala en modo editable (`import desercion`).

```text
src/
├── desercion/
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
└── data/, model/, inference/, pipelines/   # carpetas de la plantilla, solo con __init__.py; no se usan
```

- Los notebooks 3.4, 4.2 y 5.1 a 6.1 importan estos módulos. La demostración en Streamlit (`notebooks/7-deploy/experimento_a_uci/app.py`) importa `demostracion.py`, que separa el origen de los datos (los archivos guardados del conjunto de prueba) de su presentación; el formato de la tabla que reciben las pantallas está en su docstring.
- La mayoría de las funciones cita en su docstring, en el de su clase o en un comentario la decisión de `docs/plan_accion_experimento_a.md` que implementa. La relación de las funciones con su decisión está en las tablas de las Issues B y C de `docs/revision_codigo_experimento_a.md`.
- Pruebas: `tests/test_experimento_a.py`, con datos sintéticos, que corre en la integración continua, `tests/test_reproducibilidad.py`, que compara los resultados guardados con `data/referencia_revision/` y se salta si no hay `data/`, y `tests/test_demostracion_datos.py`, que comprueba la tabla de la demostración con los archivos guardados y se salta si faltan.

# Código fuente

El código que comparten los notebooks está en el paquete `desercion`, que `uv sync` instala en modo editable (`import desercion`).

```text
src/
├── desercion/
│   ├── rutas.py              # PROJECT_DIR y DATA_DIR (notebooks del B)
│   ├── estadistica.py        # top_ranked, format_p_value y remuestreo (notebooks del B)
│   ├── figuras.py            # estilo común de las figuras del informe (B y C)
│   └── experimento_c/        # Experimento C (UCI, Issue 105)
│       ├── plantilla.py      # columnas, códigos, nombres en español y validación de la plantilla
│       ├── despliegue.py     # orden de riesgo, cupos de atención y factores SHAP (como el c_2)
│       ├── aplicacion.py     # lógica de la aplicación, sin Streamlit
│       └── perfiles_ejemplo.py  # generó una vez los 100 perfiles de ejemplo (en conf/)
├── pipelines/                # esqueleto de la plantilla, solo con __init__.py; no se usa
└── data/, model/, inference/ # carpetas de la plantilla, solo con __init__.py; no se usan
```

- Los notebooks 3.1 B a 3.3 B importan `rutas.py`, `estadistica.py` y `figuras.py`; el c_3 y la
  aplicación del C, los módulos de `experimento_c/` (el c_3, también `figuras.py`). El c_1 y el c_2
  no importan el paquete; `despliegue.py` repite las funciones del c_2 y las pruebas comprueban que
  dan lo mismo. Qué hace cada módulo del C y de qué archivos sale está en
  `notebooks/7-deploy/experimento_c_uci/README.md`.
- El código del Experimento A está archivado en la etiqueta [`respaldo-antes-de-limpieza`][respaldo]
  (`desercion/experimento_a/` en respaldo-antes-de-limpieza), con el flujo de estudiantes nuevos
  de `pipelines/`.
- Pruebas, en `tests/`. Las marcadas con (data) se saltan si faltan los archivos de `data/`, como
  en la integración continua:
    - `test_rutas_estadistica.py` (7 pruebas): `rutas.py` y `estadistica.py`.
    - `test_figuras.py` (5 pruebas): el estilo común de las figuras.
    - `test_experimento_c.py` (49 pruebas, en parte data): los módulos del Experimento C.
    - `test_app_experimento_c.py` (16 pruebas, data): las tres páginas de la aplicación del C.
      Detalle de ambas en `notebooks/7-deploy/experimento_c_uci/README.md`.

[respaldo]: https://github.com/Mateoso/Desercion_Estudiantil_MCD/tree/respaldo-antes-de-limpieza

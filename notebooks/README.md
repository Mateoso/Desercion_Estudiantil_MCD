# Notebooks

Los notebooks se ordenan por etapa del proyecto, una carpeta numerada por etapa, y dentro de cada etapa por experimento:

- `experimento_a_uci/`: Experimento A, con el conjunto de datos de la UCI (Portugal).
- `experimento_b_pucp/`: Experimento B; por ahora solo hay carpetas vacías en 2 y 3.

Cada notebook se nombra con su etapa, su orden dentro de ella y una descripción corta: `<etapa>_<orden>_<descripcion>.ipynb`, por ejemplo `5_2_evaluacion_final.ipynb`.

## Estructura

```text
notebooks/
├── 1-data/experimento_a_uci/
│   └── 1_entendimiento_problema.ipynb
├── 2-exploration/experimento_a_uci/
│   └── 2_exploracion_inicial.ipynb
├── 3-analysis/experimento_a_uci/
│   ├── 3_1_analisis_univariable.ipynb
│   ├── 3_2_analisis_bivariable.ipynb
│   ├── 3_3_analisis_multivariable.ipynb
│   └── 3_4_exploracion_objetivo_semestral.ipynb
├── 4-feat_eng/experimento_a_uci/
│   ├── 4_1_base_persona_periodo.ipynb      # partición en entrenamiento y prueba
│   └── 4_2_ingenieria_variables.ipynb
├── 5-models/experimento_a_uci/
│   ├── 5_1_seleccion_modelos.ipynb
│   ├── 5_2_evaluacion_final.ipynb
│   ├── 5_3_comparacion_ampliada.ipynb
│   └── 5_4_evaluacion_finalistas.ipynb
├── 6-interpretation/experimento_a_uci/
│   └── 6_1_interpretacion.ipynb
├── 7-deploy/experimento_a_uci/
│   ├── app.py                               # demostración en Streamlit (paso 8): navegación
│   ├── comun.py                             # piezas comunes de las páginas
│   └── paginas/                             # inicio.py, predecir.py y resumen.py
├── 8-reports/                               # vacía
└── notebook_template.ipynb                  # plantilla para notebooks nuevos
```

## Cómo se usan

- Los notebooks 1 a 3.3 son la exploración inicial; 3.4 la repite con la variable objetivo definitiva (`docs/plan_alineacion_exploracion_experimento_a.md`).
- 4.1 hace la partición en entrenamiento y prueba. Se ejecuta una sola vez: todo el experimento depende de ella.
- Los notebooks 3.4, 4.2 y 5.1 a 6.1 usan el paquete `desercion.experimento_a` (ver `src/README.md`).
- Los resultados se guardan en `data/06_models` y `data/07_model_output`. Si ya existen, 5.1, 5.3 y 5.4 los cargan en lugar de volver a entrenar.
- `7-deploy/experimento_a_uci/app.py` es la demostración en Streamlit (paso 8, versión 3): tres páginas en `paginas/` (Inicio, «Predecir mis estudiantes» y «Resumen del grupo»), con las piezas comunes en `comun.py`. Lee el modelo del 5.2 y los archivos guardados de la prueba (variables de 4.2, predicciones de 5.2 y SHAP de 6.1, con `desercion.experimento_a.demostracion`); no escribe en `data/`. El comando está en la sección Ejecución de `README.md`.
- Las decisiones de diseño están en `docs/plan_accion_experimento_a.md` y `docs/decisiones_diseno_experimento_a.md`.
- nbstripout borra las salidas al hacer commit. Para ejecutar un notebook sin modificar el repositorio: `uv run jupyter nbconvert --to notebook --execute --output-dir <carpeta> <notebook>`.

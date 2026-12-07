# Abandono académico temprano en la universidad con aprendizaje automático

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3120/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/charliermarsh/ruff/main/assets/badge/v2.json)](https://github.com/charliermarsh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://github.com/pre-commit/pre-commit)
[![Checked with mypy](https://www.mypy-lang.org/static/mypy_badge.svg)](https://mypy-lang.org/)

Tesis de la Maestría en Ciencia de Datos de la Universidad Pontificia Bolivariana (UPB). Autor:
Mateo Andrey Soto Londoño. Directora: Ana Isabel Oviedo Carrascal.

## La pregunta

¿Cuánto anticipan los datos que ya tiene una universidad (ingreso y notas del primer semestre) el
abandono académico temprano, y qué información agregan las variables psicosociales que esas notas
no ven?

## Resultados

| Experimento | Resultado principal | Detalle |
| --- | --- | --- |
| **B (PUCP, Perú):** intención de desertar | Análisis principal (3.3 B): 62 de los 135 estudiantes con intención alta tienen buen promedio, así que una alerta basada en las notas no los vería (celda 15). Las 11 subescalas psicosociales mejoran el modelo por encima de las variables sociodemográficas y del promedio (razón de verosimilitudes de 57,73; p < 0,001), y el promedio no aporta sobre las sociodemográficas (p = 0,105) (celdas 22 y 24). Robustez (3.1 B y 3.2 B): sumar las 11 subescalas al promedio sube el área ROC de 0,551 a 0,670 (+0,119; de 0,057 a 0,182) | [3.3 B](docs/resultados/3_3_seleccion_factores.md); robustez: [3.1 B](docs/resultados/3_1_notas_y_psicosociales.md) y [3.2 B](docs/resultados/3_2_validez_incremental.md) |
| **C (UCI, Portugal):** deserción con la variable objetivo original, al cierre del primer semestre | XGBoost con SMOTENC. Con los 842 estudiantes reservados, que no participaron en la selección: F1 de 0,769, Recall de 0,746 y área ROC de 0,904 (c_2, celda 22). Contactando al 10 % de mayor riesgo, 83 de los 84 contactados desertaron (c_2, celda 23). Decisiones y limitaciones en el [documento de decisiones del C](docs/decisiones_diseno_experimento_c.md) | [c_1](docs/resultados/c_1_clasificacion_target_original.md), [c_2](docs/resultados/c_2_despliegue.md) |

## Dónde leer sin ejecutar

- [`docs/resultados/`](docs/resultados/README.md): los notebooks de resultados con sus salidas, sin el código.
- [`notebooks/README.md`](notebooks/README.md): una fila por notebook, con su pregunta, su resultado clave y cuánto tarda.
- Decisiones: [Experimento B](docs/decisiones_diseno_experimento_b.md) y
  [Experimento C](docs/decisiones_diseno_experimento_c.md).

## Mapa del repositorio

```text
├── data/          # datos, no versionados: ver data/README.md
├── docs/          # decisiones de cada experimento y resultados sin ejecutar (docs/resultados/)
├── notebooks/     # por etapa y experimento: ver notebooks/README.md
├── src/           # paquetes desercion y pipelines (Experimento C por etapas): ver src/README.md
├── conf/          # variables del Experimento B, códigos de la UCI y perfiles de ejemplo del C
├── tests/         # pruebas con datos sintéticos y con los archivos de data/
└── pyproject.toml y uv.lock   # dependencias (Python 3.12 y uv)
```

## Cómo reproducirlo

1. **Instalación.** Con el contenedor de desarrollo (VS Code o GitHub Codespaces) el entorno se
   crea al abrir el proyecto. Sin contenedor, con [uv](https://docs.astral.sh/uv/):
   `make install_env` (ejecuta `uv sync --all-groups` y `pre-commit install`).
2. **Datos.** Descargar los dos conjuntos y guardarlos en `data/01_raw/` como indica
   [`data/README.md`](data/README.md).
3. **Orden y tiempos.** En [`notebooks/README.md`](notebooks/README.md). El Experimento B tarda
   unos 1,6 minutos. El C tarda aproximadamente 1 hora, casi toda en la búsqueda de
   hiperparámetros del c_1 (59,3 minutos; c_1, celda 37).

## Demostración

Aplicación del Experimento C (Issue 105):

```bash
uv run streamlit run notebooks/7-deploy/experimento_c_uci/app_c.py --browser.gatherUsageStats false
```

Tres páginas: «Inicio» (qué es, cómo se usa, cómo se eligió el modelo y posibilidad de error),
«Predecir mis estudiantes» (plantilla de Excel, lista de riesgo con el cupo de atención elegido,
ficha de cada estudiante y Excel de resultados) y «Resumen del grupo». Corre en el computador local,
lee el modelo guardado y no escribe en `data/`. Qué hace cada página, de qué archivos sale y sus
pruebas, en [`notebooks/7-deploy/experimento_c_uci/README.md`](notebooks/7-deploy/experimento_c_uci/README.md).

## Términos

- **"Deserción"** en el Experimento C es la categoría `Dropout` de la variable objetivo original de
  la UCI: la situación del estudiante al terminar la duración normal del programa.
- En el **Experimento B** todo se refiere a la **intención declarada** de desertar en una encuesta,
  no a la salida real de la universidad.
- **Algoritmos**, con su nombre en inglés: Decision Tree, Random Forest, Neural Network, SVM,
  Gradient Boosting, XGBoost y regresión logística.
- **Recall:** de los estudiantes que desertan, qué proporción encuentra el modelo.
- **Precision:** de los estudiantes que el modelo marca, qué proporción deserta.
- **F1:** media armónica de Precision y Recall.
- **Área ROC:** área bajo la curva ROC; qué tan bien ordena el modelo a quienes desertan por
  encima de quienes no (0,5 es el azar y 1, un orden perfecto).

## Experimento A (archivado)

El Experimento A predecía el abandono académico temprano en el segundo semestre (no aprobar ninguna
materia en el semestre) con los datos de la UCI. Salió de `main` en la Issue 111; su código,
notebooks, documentos y resultados están en la etiqueta
[`respaldo-antes-de-limpieza`](https://github.com/Mateoso/Desercion_Estudiantil_MCD/tree/respaldo-antes-de-limpieza),
con sus decisiones en `docs/decisiones_diseno_experimento_a.md` y su plan en
`docs/plan_accion_experimento_a.md`.

- **Resultado principal:** contactando al 10 % de mayor riesgo (73 de 734 estudiantes de prueba),
  el modelo encontraba 25 de los 39 casos: Recall al 10 % de 0,641, igual que la regla de
  aprobación. En la validación cruzada la superaba en Average Precision (0,502 frente a 0,411; valor
  p de 0,004), y sus porcentajes de riesgo eran calibrados (4,9 % predicho frente a 5,3 % real).
- **Reproducibilidad (Issue 93):** volver a ejecutar en una copia del repositorio, con su `data/`,
  los notebooks 1, 2, 4.1, 4.2, 5.1 a 5.4 y 6.1 reescribió 24 archivos idénticos byte a byte a los
  guardados, incluidos la partición y los dos modelos. Las mediciones largas que esos notebooks
  cargan si ya existen (validación cruzada del 5.1 y del 5.3 por repetición y predicciones de la
  prueba del 5.4) no se recalcularon.
- Los notebooks 1 y 2 (datos de la UCI) siguen en `main`, porque el C los usa.

## Pruebas y calidad del código

```bash
make test    # uv run pytest --cov
make check   # uv run pre-commit run -a
```

Las pruebas que necesitan `data/` se saltan si falta, como en la integración continua (detalle en
[`src/README.md`](src/README.md)).

## Créditos y licencia

La estructura parte de la plantilla
[data science project template](https://github.com/JoseRZapata/data-science-project-template) de
Jose R. Zapata. La licencia del código está pendiente de definir con la directora; las de los datos
están en [`data/README.md`](data/README.md).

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
| **A (UCI, Portugal):** abandono en el segundo semestre | Contactando al 10 % de mayor riesgo (73 de 734 estudiantes de prueba), el modelo encuentra 25 de los 39 casos: Recall al 10 % de 0,641, igual que la regla de aprobación. En la validación cruzada la supera en Average Precision (0,502 frente a 0,411; valor p de 0,004), y sus porcentajes de riesgo son calibrados (4,9 % predicho frente a 5,3 % real en la prueba) | [5.1](docs/resultados/5_1_seleccion_modelos.md), [5.2](docs/resultados/5_2_evaluacion_final.md) |
| **B (PUCP, Perú):** intención de desertar | 62 de los 135 estudiantes con intención alta tienen buen promedio: una alerta basada en las notas no los vería. Sumar 11 subescalas psicosociales al promedio sube el área ROC de 0,551 a 0,670 (+0,119; de 0,057 a 0,182) | [3.1 B](docs/resultados/3_1_notas_y_psicosociales.md), [3.2 B](docs/resultados/3_2_validez_incremental.md) |

## Dónde leer sin ejecutar

- [`docs/resultados/`](docs/resultados/README.md): los notebooks de resultados con sus salidas, sin el código.
- [`notebooks/README.md`](notebooks/README.md): una fila por notebook, con su pregunta, su resultado clave y cuánto tarda.
- Decisiones: [Experimento A](docs/decisiones_diseno_experimento_a.md), con su
  [plan de acción](docs/plan_accion_experimento_a.md), y [Experimento B](docs/decisiones_diseno_experimento_b.md).

## Mapa del repositorio

```text
├── data/          # datos, no versionados: ver data/README.md
├── docs/          # decisiones, plan de acción y resultados sin ejecutar (docs/resultados/)
├── notebooks/     # por etapa y experimento: ver notebooks/README.md
├── src/           # paquete desercion y flujo de estudiantes nuevos: ver src/README.md
├── conf/          # variables de cada experimento y códigos de la UCI
├── tests/         # pruebas con datos sintéticos y de reproducibilidad
└── pyproject.toml y uv.lock   # dependencias (Python 3.12 y uv)
```

## Cómo reproducirlo

1. **Instalación.** Con el contenedor de desarrollo (VS Code o GitHub Codespaces) el entorno se
   crea al abrir el proyecto. Sin contenedor, con [uv](https://docs.astral.sh/uv/):
   `make install_env` (ejecuta `uv sync --all-groups` y `pre-commit install`).
2. **Datos.** Descargar los dos conjuntos y guardarlos en `data/01_raw/` como indica
   [`data/README.md`](data/README.md).
3. **Orden y tiempos.** En [`notebooks/README.md`](notebooks/README.md). Con los resultados ya
   guardados, el Experimento A tarda unos 13 minutos y el B, 1,5; sin ellos, la comparación ampliada
   (5.3) tarda horas. El 4.1 hace la partición y se ejecuta una sola vez.

**Reproducibilidad.** Volver a ejecutar en una copia del repositorio, con su `data/`, los notebooks
1, 2, 4.1, 4.2, 5.1 a 5.4 y 6.1 reescribió 24 archivos idénticos byte a byte a los guardados,
incluidos la partición y los dos modelos. Las mediciones largas que esos notebooks cargan si ya
existen (validación cruzada del 5.1 y del 5.3 por repetición y predicciones de la prueba del 5.4)
no se recalcularon.

## Demostración

```bash
uv run streamlit run notebooks/7-deploy/experimento_a_uci/app.py --browser.gatherUsageStats false
```

Tres páginas: «Inicio» (qué es, manual de uso y posibilidad de error), «Predecir mis estudiantes»
(plantilla de Excel, lista de riesgo, ficha de cada estudiante y Excel de resultados) y «Resumen del
grupo». Corre en el computador local, lee el modelo guardado y no escribe en `data/`.

**Experimento C** (Issue 105): mismo comando con
`notebooks/7-deploy/experimento_c_uci/app_c.py`. Qué hace cada página, de qué archivos sale y sus
pruebas, en [`notebooks/7-deploy/experimento_c_uci/README.md`](notebooks/7-deploy/experimento_c_uci/README.md).

## Términos

- **"Deserción"** en el código y los notebooks es el **abandono académico temprano** del informe:
  no aprobar ninguna materia en el semestre, lo que incluye abandono y reprobación total.
- En el **Experimento B** todo se refiere a la **intención declarada** de desertar en una encuesta,
  no a la salida real de la universidad.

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

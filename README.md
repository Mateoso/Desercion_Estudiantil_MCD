# Deserción estudiantil universitaria con aprendizaje automático

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3120/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/charliermarsh/ruff/main/assets/badge/v2.json)](https://github.com/charliermarsh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://github.com/pre-commit/pre-commit)
[![Checked with mypy](https://www.mypy-lang.org/static/mypy_badge.svg)](https://mypy-lang.org/)

Tesis de la Maestría en Ciencia de Datos de la Universidad Pontificia Bolivariana (UPB).

- **Autor:** Mateo Soto
- **Directora:** Ana Isabel Oviedo Carrascal

## Experimento A

Con el conjunto de datos de la UCI (Realinho y colaboradores, 2022; <https://doi.org/10.24432/C5MC89>), el Experimento A predice si un estudiante deserta en cada uno de los dos semestres del primer año (definido como no aprobar ninguna materia en el semestre, lo que incluye abandono y reprobación total), con la información disponible al ingresar y al cerrar el primer semestre. Hay un registro por estudiante y semestre. El objetivo práctico es una lista de riesgo para que la oficina de bienestar llame primero a quienes más lo necesitan.

- **Modelo final:** Gradient Boosting sin balanceo y sin variables financieras (escenario A), elegido con Average Precision por reglas fijadas antes de correr, y comparado con otros 11 candidatos y un stacking.
- **Métrica de presentación:** el Recall al 10 %, es decir, qué proporción de los desertores queda entre el 10 % de estudiantes con mayor riesgo.
- **Evaluación:** validación cruzada repetida y agrupada por estudiante, y un conjunto de prueba separado al inicio.

Las decisiones de diseño y los resultados están en `docs/`:

| Documento | Contenido |
| --- | --- |
| `docs/decisiones_diseno_experimento_a.md` | Decisiones de diseño, resultados de las asesorías y agenda con la directora |
| `docs/plan_accion_experimento_a.md` | Plan paso a paso, reglas fijadas antes de cada ejecución y resultados (sección 5.8: Recall al 10 %) |
| `docs/plan_alineacion_exploracion_experimento_a.md` | Cómo se alineó la exploración inicial con el diseño final |
| `docs/codebook_uci_dropout.md` | Diccionario de variables del conjunto de datos |
| `docs/revision_codigo_experimento_a.md` | Revisión y limpieza del código, con la verificación de reproducibilidad |

El Experimento B está en preparación.

## Estructura

```text
.
├── conf/data_preparation/    # variables de cada experimento (experimento_a_features.json)
├── data/                     # no está en git: 01_raw a 08_reporting y referencia_revision/
├── docs/                     # decisiones, plan de acción y revisión del código
├── notebooks/                # por etapa y experimento (ver notebooks/README.md)
├── src/desercion/            # código compartido por los notebooks (ver src/README.md)
├── tests/                    # pruebas con datos sintéticos y prueba de reproducibilidad
├── .devcontainer/            # contenedor de desarrollo (Python 3.12 y uv)
├── .code_quality/            # configuración de ruff y mypy
├── Makefile                  # atajos: install_env, test, check
└── pyproject.toml y uv.lock  # dependencias
```

## Instalación

Con el contenedor de desarrollo (VS Code o GitHub Codespaces), el entorno se crea al abrir el proyecto. Sin contenedor, con [uv](https://docs.astral.sh/uv/) instalado:

```bash
make install_env              # uv sync --all-groups y pre-commit install
source .venv/bin/activate
```

Para agregar una dependencia: `uv add <paquete>`, o `uv add --group dev <paquete>` si solo se usa en desarrollo.

## Ejecución

1. Descargar el conjunto de datos de la UCI y guardarlo como `data/01_raw/uci_dropout_academic_success.csv`, separado por `;`.
2. Ejecutar los notebooks del Experimento A en este orden: 1, 2, 3.1 a 3.3, 4.1, 4.2, 3.4, 5.1, 5.2, 5.3, 5.4 y 6.1. El 3.4 va después de 4.2 porque lee sus variables.
3. **4.1 se ejecuta una sola vez:** hace la partición en entrenamiento y prueba, y todo el experimento depende de ella.
4. 5.1, 5.3 y 5.4 guardan sus resultados en `data/07_model_output/`. Si ya existen, los cargan en lugar de volver a entrenar; la primera corrida de 5.3 tarda horas.
5. Demostración (paso 8), después de 4.2, 5.2 y 6.1:

   ```bash
   uv run streamlit run notebooks/7-deploy/experimento_a_uci/app.py --browser.gatherUsageStats false
   ```

   Abre en la página Inicio (qué es, manual de uso, el modelo, la configuración y la posibilidad de error). En «Predecir mis estudiantes» se sube la plantilla de Excel y se ven la lista de riesgo, la ficha de cada estudiante y el Excel de resultados. En «Resumen del grupo» se describe al grupo cargado: sus cifras, la distribución del riesgo y una comparación de los de riesgo alto con el resto. Lee el modelo y los archivos guardados; no escribe en `data/`. Corre en el computador local.

## Pruebas y calidad del código

```bash
make test                     # uv run pytest --cov
make check                    # uv run pre-commit run -a
```

`tests/test_experimento_a.py` usa datos sintéticos y corre en la integración continua. `tests/test_reproducibilidad.py` compara los resultados guardados con `data/referencia_revision/` y se salta si no hay `data/`. `tests/test_demostracion_datos.py` comprueba la tabla de la demostración con los archivos guardados y se salta si faltan.

## Créditos

La estructura del proyecto parte de la plantilla [data science project template](https://github.com/JoseRZapata/data-science-project-template) de Jose R. Zapata.

# Más allá del rendimiento académico: predicción de la deserción universitaria con machine learning e inteligencia artificial explicable, y el aporte complementario de las variables psicosociales para el bienestar universitario

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3120/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/charliermarsh/ruff/main/assets/badge/v2.json)](https://github.com/charliermarsh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://github.com/pre-commit/pre-commit)
[![Checked with mypy](https://www.mypy-lang.org/static/mypy_badge.svg)](https://mypy-lang.org/)

Tesis de la Maestría en Ciencia de Datos de la Universidad Pontificia Bolivariana (UPB). Autor:
Mateo Andrey Soto Londoño. Directora: Ana Isabel Oviedo Carrascal.

## La tesis en pocas líneas

¿Cuánto anticipan los datos que ya tiene una universidad (ingreso y notas del primer semestre) la
deserción, y qué información agregan las variables psicosociales que esas notas
no ven? La tesis lo responde con dos experimentos, cada uno con un conjunto de datos público:

- **Experimento B (PUCP, Perú): intención de desertar.** Una encuesta a 768 estudiantes de
  universidades peruanas, con su promedio, variables sociodemográficas y 11 subescalas
  psicosociales (resiliencia y orientación al futuro). Pregunta si una alerta basada en las notas
  vería a quienes declaran intención alta de desertar y si las subescalas aportan información más
  allá del promedio. Usa métodos estadísticos tradicionales (Logistic Regression, razón de
  verosimilitudes, Mann-Whitney y Decision Tree). Mide la **intención declarada**, no la salida
  real de la universidad.
- **Experimento C (UCI, Portugal): deserción real.** 4.424 estudiantes (4.209 tras excluir un programa
  con error de registro) de un instituto politécnico portugués, con la variable objetivo original del conjunto (`Dropout`). Con la información
  disponible al cerrar el primer semestre, compara 12 candidatos (6 algoritmos, sin y con SMOTENC)
  con validación cruzada, elige XGBoost con SMOTENC y lo evalúa una sola vez con 842 estudiantes
  reservados. Termina en una aplicación que ordena a los estudiantes por riesgo, según el cupo de
  atención del equipo de bienestar universitario, y explica cada caso con inteligencia artificial
  explicable (los valores SHAP de cada estudiante).

## Resultados principales

| Experimento | Resultado principal | Detalle |
| --- | --- | --- |
| **B (PUCP, Perú):** intención de desertar | Análisis principal (3.3 B): 62 de los 135 estudiantes con intención alta tienen buen promedio, así que una alerta basada en las notas no los vería (celda 15). Las 11 subescalas psicosociales mejoran el modelo por encima de las variables sociodemográficas y del promedio (razón de verosimilitudes de 57,73; p < 0,001), y el promedio no aporta sobre las sociodemográficas (p = 0,105) (celdas 22 y 24). Robustez (3.1 B y 3.2 B): sumar las 11 subescalas al promedio sube el área ROC de 0,551 a 0,670 (+0,119; intervalo del 95 %: 0,057 a 0,182) | [3.3 B](docs/resultados/3_3_seleccion_factores.md); robustez: [3.1 B](docs/resultados/3_1_notas_y_psicosociales.md) y [3.2 B](docs/resultados/3_2_validez_incremental.md) |
| **C (UCI, Portugal):** deserción con la variable objetivo original, al cierre del primer semestre | XGBoost con SMOTENC. Con los 842 estudiantes reservados, que no participaron en la selección: F1 de 0,769, Recall de 0,746 y área ROC de 0,904 (c_2, celda 22). Contactando al 10 % de mayor riesgo, 83 de los 84 contactados desertaron (c_2, celda 23). Frente a una regla simple sin entrenamiento (0 materias aprobadas en el primer semestre), el modelo tiene Recall de 0,746 frente a 0,366 y F1 de 0,769 frente a 0,523 (c_4, celda 12) | [c_1](docs/resultados/c_1_clasificacion_target_original.md), [c_2](docs/resultados/c_2_despliegue.md), [c_4](docs/resultados/c_4_regla_referencia.md) |

## Leer sin ejecutar

Todo lo necesario para evaluar la tesis se lee en GitHub, sin instalar nada:

1. **Decisiones de diseño**, con los datos, el método, las decisiones y sus límites:
   [Experimento B](docs/decisiones_diseno_experimento_b.md) y
   [Experimento C](docs/decisiones_diseno_experimento_c.md).
2. **Resultados:** [`docs/resultados/`](docs/resultados/README.md) contiene cada notebook de
   resultados exportado a Markdown, con sus tablas y figuras y sin el código. Cada exportación dice
   de qué notebook sale y cuándo se ejecutó.
3. **Notebooks:** [`notebooks/README.md`](notebooks/README.md) tiene una fila por notebook, con su
   pregunta, su resultado clave, de qué depende y cuánto tarda.

## Mapa del repositorio

La figura F13 del informe muestra qué escribe cada notebook en `data/`, cómo usa la aplicación esos
archivos y dónde está el código de cada etapa del Experimento C.

![F13. Arquitectura implementada del Experimento C](docs/figuras/F13_arquitectura_implementada.png)

*F13, generada por el notebook c_3 ([exportación](docs/resultados/c_3_figuras_informe.md)).*

```text
├── data/          # datos, no versionados (ver «Datos»)
├── docs/          # decisiones de cada experimento, resultados sin ejecutar, figuras y capturas
├── notebooks/     # por etapa y experimento: ver notebooks/README.md
├── src/           # paquetes desercion y pipelines (Experimento C por etapas): ver src/README.md
├── conf/          # variables del Experimento B, códigos de la UCI y perfiles de ejemplo del C
├── tests/         # pruebas con datos sintéticos y con los archivos de data/
└── pyproject.toml y uv.lock   # dependencias (Python 3.12 y uv)
```

## La aplicación del Experimento C

Una aplicación en Streamlit que usa el modelo del Experimento C. Se sube una plantilla de Excel con
los datos de los estudiantes al cierre del primer semestre. La aplicación los valida, los ordena de
mayor a menor riesgo, marca como «Riesgo alto» a los que alcanzan el nivel fijado con los 842
reservados para el cupo de atención elegido (10, 20 o 30 %) y muestra qué variables pesaron más en cada caso. Corre en el computador local y no
escribe en `data/`. Las capturas usan el cupo del 10 % y la plantilla de ejemplo (los 842
estudiantes reservados).

Las capturas muestran estudiantes del conjunto público y anónimo de la UCI, identificados por su
número de fila en el archivo original.

**Inicio:** qué es, cómo se usa, cómo se eligió el modelo y su posibilidad de error.

![Página «Inicio» de la aplicación](docs/capturas/app_c_1_inicio.png)

**Predecir mis estudiantes, lista de riesgo:** se descarga la plantilla, se sube llena y aparece la
lista ordenada de mayor a menor riesgo, con los de riesgo alto resaltados.

![Página «Predecir mis estudiantes»: lista de riesgo](docs/capturas/app_c_2_lista_riesgo.png)

**Predecir mis estudiantes, ficha:** al elegir un estudiante, su ficha muestra su puesto, si está en
riesgo alto y qué variables pesaron más en su riesgo, según los valores SHAP.

![Página «Predecir mis estudiantes»: ficha de un estudiante](docs/capturas/app_c_3_ficha_estudiante.png)

**Resumen del grupo:** cuántos estudiantes quedaron en riesgo alto, qué variable pesó más en ellos y
en qué se diferencian del resto.

![Página «Resumen del grupo» de la aplicación](docs/capturas/app_c_4_resumen.png)

Qué hace cada página, de qué archivos sale y sus pruebas:
[`notebooks/7-deploy/experimento_c_uci/README.md`](notebooks/7-deploy/experimento_c_uci/README.md).
Para abrirla, ver «Cómo reproducirlo».

## Datos (no incluidos)

**Por qué no están.** `data/` no se versiona por diseño del repositorio: solo se incluyen
[`data/README.md`](data/README.md) y las carpetas vacías. Cada conjunto se descarga de su fuente:

- La UCI (licencia CC BY 4.0) se descarga de su fuente oficial.
- Los datos del Experimento B tienen licencia CC BY-NC-ND 4.0, que no permite redistribuirlos
  modificados.

| | Experimento C | Experimento B |
| --- | --- | --- |
| Conjunto | UCI Machine Learning Repository, conjunto 697: *Predict Students' Dropout and Academic Success* | Portal de Datos Abiertos de la PUCP: *Replication data for: A potential exodus: what is behind dropping out intentions among university students?* (V1) |
| Enlace | <https://doi.org/10.24432/C5MC89> | <https://hdl.handle.net/20.500.12534/WOYYED> |
| Licencia | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) |
| Cita del conjunto | Realinho, V., Vieira Martins, M., Machado, J. y Baptista, L. (2021). *Predict Students' Dropout and Academic Success* [conjunto de datos]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5MC89> | Herrera, D., Matos, L., Gargurevich, R., Gómez, M., Lira, B. y Ferreyra, C. (2025). *Replication data for: A potential exodus: what is behind dropping out intentions among university students?* (V1). Portal de Datos Abiertos de la PUCP. <https://hdl.handle.net/20.500.12534/WOYYED> |
| Artículo | Realinho, V., Machado, J., Baptista, L. y Martins, M. V. (2022). Predicting Student Dropout and Academic Success. *Data, 7*(11), 146. <https://doi.org/10.3390/data7110146> | Herrera, D., Matos, L., Gargurevich, R., Gómez, M., Lira, B. y Ferreyra, C. (2025). A potential exodus: what is behind dropping out intentions among university students? *Frontiers in Education, 9*, 1476426. <https://doi.org/10.3389/feduc.2024.1476426> |

### Cómo descargarlos y dónde ponerlos

Los notebooks buscan los dos archivos en `data/01_raw/`, con estos nombres exactos:

| Conjunto | Qué se descarga | Qué hay que hacer | Ruta final |
| --- | --- | --- | --- |
| UCI (C) | En la [página del conjunto 697](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success), botón «Download»: `predict+students+dropout+and+academic+success.zip` | Descomprimir (sin `unzip`: `python3 -m zipfile -e predict+students+dropout+and+academic+success.zip uci`) y renombrar `data.csv` | `data/01_raw/uci_dropout_academic_success.csv` |
| PUCP (B) | En la [página del conjunto](https://hdl.handle.net/20.500.12534/WOYYED), descargar el archivo que aparece como `Dropout intentions data.tab`: se descarga el Excel original, sin formulario | Renombrar el Excel (debe tener la hoja `clean_data`) | `data/01_raw/pucp_dropout_intentions.xlsx` |

Para comprobar que son los mismos archivos que se usaron en la tesis (descargados de nuevo y
comparados el 8 de diciembre de 2026):

```bash
sha256sum data/01_raw/uci_dropout_academic_success.csv data/01_raw/pucp_dropout_intentions.xlsx
# 3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae  data/01_raw/uci_dropout_academic_success.csv
# 343097d41d4ce7f360fe8be35ecbcf8e6ad3c2a173961a38dceac96425ca56ac  data/01_raw/pucp_dropout_intentions.xlsx
```

En macOS, `shasum -a 256` con los mismos dos archivos; en Windows, `certutil -hashfile <archivo> SHA256`
con cada archivo (por ejemplo, `certutil -hashfile data\01_raw\pucp_dropout_intentions.xlsx SHA256`).

Las rutas vienen del notebook 1 (UCI) y de `conf/data_preparation/experimento_b_variables.json`
(B). Qué escribe cada notebook en `data/`: [`data/README.md`](data/README.md).

## Cómo reproducirlo

**1. Instalar.** Con [uv](https://docs.astral.sh/uv/) y Python 3.12, desde la raíz del repositorio:

```bash
uv sync
```

Instala las dependencias fijadas en `uv.lock`, incluidos pytest y Jupyter. También se puede abrir
en el contenedor de desarrollo de VS Code (`.devcontainer/`).

**2. Sin los datos funciona:**

- toda la lectura (sección «Leer sin ejecutar»);
- las pruebas: `uv run pytest -rs` da **47 passed, 15 skipped**: 14 pruebas sueltas y el archivo
  de las 16 pruebas de la aplicación, que se salta entero (30 pruebas sin correr), cada uno con su
  motivo («No están los archivos del despliegue…» o «No está el CSV original de la UCI»). Ninguna
  falla. Con los datos descargados en `data/01_raw/`, pasan 48.

**Sin los datos no funcionan** los notebooks ni la aplicación. La aplicación necesita el modelo y
los 842 estudiantes reservados que genera el notebook c_1.

**3. Con los datos en `data/01_raw/`**, en este orden:

| Experimento | Orden | Tiempo aproximado |
| --- | --- | --- |
| C (UCI) | [notebook 1](notebooks/1-data/uci/1_entendimiento_problema.ipynb) → [notebook 2](notebooks/2-exploration/uci/2_exploracion_inicial.ipynb) → [c_1](notebooks/5-models/experimento_c_uci/c_1_clasificacion_target_original.ipynb) → aplicación | 1 hora, casi toda en la búsqueda de hiperparámetros del c_1 (59,3 minutos) |
| C, opcional | [c_2](notebooks/7-deploy/experimento_c_uci/c_2_despliegue.ipynb) (evaluación con los 842 y cupos) → [c_3](notebooks/8-reports/experimento_c_uci/c_3_figuras_informe.ipynb) (figuras del informe) | Menos de 5 minutos cada uno |
| C, opcional | [c_4](notebooks/5-models/experimento_c_uci/c_4_regla_referencia.ipynb) (comparación con una regla simple), después del c_1 | 4 segundos |
| Datos UCI, opcional | [3.1](notebooks/3-analysis/uci/3_1_analisis_univariable.ipynb), [3.2](notebooks/3-analysis/uci/3_2_analisis_bivariable.ipynb) y [3.3](notebooks/3-analysis/uci/3_3_analisis_multivariable.ipynb) (análisis univariable, bivariable y multivariable), después del notebook 2, independientes entre sí | 36 segundos en total |
| B (PUCP) | [3.1 B](notebooks/3-analysis/experimento_b_pucp/3_1_notas_y_psicosociales.ipynb), [3.2 B](notebooks/3-analysis/experimento_b_pucp/3_2_validez_incremental.ipynb) y [3.3 B](notebooks/3-analysis/experimento_b_pucp/3_3_seleccion_factores.ipynb), independientes entre sí | 1,6 minutos en total |

Los tiempos se midieron en el computador del autor. Cada notebook se puede abrir en Jupyter
(`uv run jupyter lab`) o ejecutar sin modificar su archivo. Por ejemplo, el notebook 1, con la
copia ejecutada en `../ejecutados`, fuera del repositorio (nbconvert crea la carpeta):

```bash
uv run jupyter nbconvert --to notebook --execute --output-dir ../ejecutados notebooks/1-data/uci/1_entendimiento_problema.ipynb
```

Los notebooks 1, 2, c_1 y c_2 escriben en `data/`. Los del B, los 3.1 a 3.3 de la UCI, el c_3 y el c_4 solo leen. Las figuras del
informe se guardan solo si la variable de entorno `FIGURAS_INFORME` indica una carpeta; sin ella,
solo se muestran.

**4. Abrir la aplicación** (después del c_1):

```bash
uv run streamlit run notebooks/7-deploy/experimento_c_uci/app_c.py --browser.gatherUsageStats false
```

Con el c_1 ejecutado, `uv run pytest -rs` corre también las 16 pruebas de la aplicación. Después
del c_2, corren las 77.

## Pruebas y calidad del código

```bash
uv run pytest -rs                   # pruebas; -rs muestra por qué se salta cada una
uv run pre-commit run --all-files   # ruff, mypy y demás controles
```

La integración continua de GitHub corre las dos, sin `data/`, en cada pull request y en cada push a
`main`. Detalle de las pruebas
en [`src/README.md`](src/README.md).

## Términos

- **"Deserción"** en el Experimento C es la categoría `Dropout` de la variable objetivo original de
  la UCI: la situación del estudiante al terminar la duración normal del programa.
- En el **Experimento B** todo se refiere a la **intención declarada** de desertar en una encuesta,
  no a la salida real de la universidad.
- **Algoritmos**, con su nombre en inglés: Decision Tree, Random Forest, Neural Network, SVM,
  Gradient Boosting, XGBoost y Logistic Regression.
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
con sus decisiones en
[`docs/decisiones_diseno_experimento_a.md`](https://github.com/Mateoso/Desercion_Estudiantil_MCD/blob/respaldo-antes-de-limpieza/docs/decisiones_diseno_experimento_a.md)
y su plan en
[`docs/plan_accion_experimento_a.md`](https://github.com/Mateoso/Desercion_Estudiantil_MCD/blob/respaldo-antes-de-limpieza/docs/plan_accion_experimento_a.md).

- **Resultado principal:** contactando al 10 % de mayor riesgo (73 de 734 estudiantes de prueba),
  el modelo encontraba 25 de los 39 casos: Recall al 10 % de 0,641, igual que la regla de
  aprobación. En la validación cruzada la superaba en Average Precision (0,502 frente a 0,411; valor
  p de 0,004), y sus porcentajes de riesgo eran calibrados (4,9 % predicho frente a 5,3 % real).
- **Reproducibilidad (Issue 93):** volver a ejecutar en una copia del repositorio, con su `data/`,
  los notebooks 1, 2, 4.1, 4.2, 5.1 a 5.4 y 6.1 reescribió 24 archivos idénticos byte a byte a los
  guardados, incluidos la partición y los dos modelos. Las mediciones largas que esos notebooks
  cargan si ya existen (validación cruzada del 5.1 y del 5.3 por repetición y predicciones de la
  prueba del 5.4) no se recalcularon.
- Los notebooks 1 y 2 (datos de la UCI) siguen en `main`, porque el C los usa. Los 3.1, 3.2 y 3.3
  de la UCI, que usan la variable objetivo original, volvieron a `main` en la Issue 121, en
  `notebooks/3-analysis/uci/`.

## Créditos y licencia

La estructura parte de la plantilla
[data science project template](https://github.com/JoseRZapata/data-science-project-template) de
Jose R. Zapata. Las licencias de los datos están en la sección «Datos (no incluidos)».

# Datos

De `data/` solo se versionan este archivo y los `.gitkeep`: los datos no están en el repositorio.
Para ejecutar los notebooks hay que descargar los dos conjuntos y guardarlos en `01_raw/` con el
nombre indicado.

## Conjuntos que se usan

**UCI, Experimento C.** 4.424 estudiantes de 17 programas del Instituto Politécnico de Portalegre
(Portugal). El modelo usa 16: el programa 171 se excluye por un error de registro (notebook c_1;
ver `docs/decisiones_diseno_experimento_c.md`).

- Artículo: Realinho, V., Machado, J., Baptista, L. y Martins, M. V. (2022). Predicting Student
  Dropout and Academic Success. *Data, 7*(11), 146. <https://doi.org/10.3390/data7110146>
- Conjunto de datos: <https://doi.org/10.5281/zenodo.5777339>, licencia CC BY 4.0. También está en el
  repositorio de la UCI (<https://doi.org/10.24432/C5MC89>), que citan los notebooks 1 y 2.
- Archivo: `01_raw/uci_dropout_academic_success.csv`, separado por `;`.

**PUCP, Experimento B.** 768 estudiantes de universidades peruanas. El artículo dice 9
universidades; en los datos hay 8 identificadas y 1 registro sin universidad.

- Artículo: Herrera, D., Matos, L., Gargurevich, R., Gómez, M., Lira, B. y Ferreyra, C. (2025). A
  potential exodus: what is behind dropping out intentions among university students? *Frontiers
  in Education, 9*, 1476426. <https://doi.org/10.3389/feduc.2024.1476426>
- Datos: <https://hdl.handle.net/20.500.12534/WOYYED>, licencia CC BY-NC-ND 4.0: no se
  redistribuye.
- Archivo: `01_raw/pucp_dropout_intentions.xlsx`, hoja `clean_data`.

Considerados y no usados: University Dropout Factors (Universidad de Castilla-La Mancha), Student
Retention Survey (Universidad Nacional de Colombia, sede La Paz) y UPV Longitudinal Dropout Dataset
(Universitat Politècnica de València).

## Capas

| Carpeta | Contenido | Lo escribe |
| --- | --- | --- |
| `01_raw/` | Los dos archivos descargados y `uci_dropout_selected.csv` (columnas que se usan) | Descarga; notebook 1 |
| `02_intermediate/` | `uci_dropout_typed.parquet`, con los tipos de datos corregidos | 2 |
| `05_model_input/experimento_c/` | `test_entradas.csv` y `test_salidas.csv`: los 842 estudiantes reservados y su resultado real | c_1 |
| `06_models/experimento_c/` | `modelo-cla.pkl`, el modelo elegido | c_1 |
| `07_model_output/experimento_c/` | `resultados_despliegue.xlsx`, el orden de riesgo y los factores de los 842 | c_2 |
| `08_reporting/` | Vacía: las figuras del informe se guardan fuera de `data/`, con `FIGURAS_INFORME` | — |

**Archivadas, sin uso.** Del Experimento A, archivado en la etiqueta
[`respaldo-antes-de-limpieza`](https://github.com/Mateoso/Desercion_Estudiantil_MCD/tree/respaldo-antes-de-limpieza):
ningún notebook ni prueba de `main` las lee ni las escribe.

| Carpeta | Contenido | La escribía |
| --- | --- | --- |
| `03_primary/` | Base de un registro por estudiante y semestre, ya separada en entrenamiento y prueba | 4.1 |
| `04_feature/` | Variables de entrenamiento y prueba | 4.2 |
| `05_model_input/` (archivos sueltos) | Cuatro archivos de una versión anterior que ya no leía ningún notebook | — |
| `06_models/` (archivos sueltos) | Los dos modelos del A (sin y con variables financieras) | 5.2 |
| `07_model_output/` (archivos sueltos y las demás subcarpetas) | Mediciones, predicciones, remuestreos, SHAP y configuraciones del A; las subcarpetas guardan las corridas por repetición | 5.1 a 5.4, 5.7, 5.8 y 6.1 |
| `referencia_revision/` | Copia de `06_models/` y `07_model_output/` con la que comparaba la prueba de reproducibilidad del A | Revisión del código |
| `referencia_revision_antes_issue_f/` y `referencia_revision_antes_issue_62/` | Respaldos de esa copia antes de las Issues F y 62 | Revisión del código |

## Reproducibilidad

La reproducibilidad del Experimento A (24 archivos idénticos byte a byte al volver a ejecutar sus
notebooks; Issue 93) está descrita en la sección «Cómo reproducirlo» del `README.md` de la etiqueta
[`respaldo-antes-de-limpieza`](https://github.com/Mateoso/Desercion_Estudiantil_MCD/blob/respaldo-antes-de-limpieza/README.md).

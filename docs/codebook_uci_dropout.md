# Diccionario de variables — UCI Predict Students' Dropout and Academic Success

Fuente: [UCI ML Repository, DOI 10.24432/C5MC89](https://doi.org/10.24432/C5MC89) — Realinho et al. (2021)
Confianza de la fuente: **Alta** en todas las variables. `Gender` verificado adicionalmente con fuente primaria vía `ucimlrepo` (paquete oficial de UCI).

## Codificación

Este diccionario usa los códigos oficiales portugueses de la tabla de variables de UCI. El anexo
de Realinho et al. (2022) numera las mismas categorías de 1 a n, así que **no aplica a este archivo**
(verificado en el Paso 2, sección «Reproducibilidad frente al artículo original»).

## Variables demográficas

| Variable | Tipo | Categorías / rango |
| --- | --- | --- |
| Marital status | Categórica nominal | 1=Soltero/a, 2=Casado/a, 3=Viudo/a, 4=Divorciado/a, 5=Unión de hecho, 6=Separado/a legalmente |
| Nacionality | Categórica nominal | 21 categorías: 1=Portuguesa, 2=Alemana, 6=Española, 11=Italiana, 13=Holandesa, 14=Inglesa, 17=Lituana, 21=Angoleña, 22=Caboverdiana, 24=Guineana, 25=Mozambiqueña, 26=Santotomense, 32=Turca, 41=Brasileña, 62=Rumana, 100=Moldava, 101=Mexicana, 103=Ucraniana, 105=Rusa, 108=Cubana, 109=Colombiana |
| Gender | Categórica nominal | 1=Masculino, 0=Femenino (confirmado con fuente primaria vía `ucimlrepo`: `fetch_ucirepo(id=697).variables`) |
| Age at enrollment | Numérica discreta | 17 a 70 años |
| International | Booleana | 1=Sí, 0=No |
| Displaced | Booleana | 1=Sí (estudiante desplazado de su lugar de residencia), 0=No |

## Variables académicas (previas a la matrícula)

| Variable | Tipo | Categorías / rango |
| --- | --- | --- |
| Application mode | Categórica nominal | 18 categorías (vías de admisión): 1=1ª fase contingente general, 2=Decreto 612/93, 5=1ª fase contingente especial (Azores), 7=Titulares de otros cursos superiores, 10=Decreto 854-B/99, 15=Estudiante internacional (grado), 16=1ª fase contingente especial (Madeira), 17=2ª fase contingente general, 18=3ª fase contingente general, 26=Decreto 533-A/99 b2, 27=Decreto 533-A/99 b3, 39=Mayor de 23 años, 42=Transferencia, 43=Cambio de curso, 44=Titulados en especialización tecnológica, 51=Cambio de institución/curso, 53=Titulados en ciclo corto, 57=Cambio institución/curso (internacional) |
| Application order | Numérica discreta | 0 (primera opción) a 9 (última opción) |
| Course | Categórica nominal | 17 programas: 33=Tecnologías de Producción de Biocombustibles, 171=Animación y Diseño Multimedia, 8014=Servicio Social (nocturno), 9003=Agronomía, 9070=Diseño de Comunicación, 9085=Enfermería Veterinaria, 9119=Ingeniería Informática, 9130=Equinicultura, 9147=Gestión, 9238=Servicio Social, 9254=Turismo, 9500=Enfermería, 9556=Higiene Oral, 9670=Publicidad y Marketing, 9773=Periodismo y Comunicación, 9853=Educación Básica, 9991=Gestión (nocturno). **El curso 171 tiene 180 de sus 215 estudiantes sin materias inscritas** (probable error de registro; ver Paso 2) |
| Daytime/evening attendance | Booleana | 1=Diurno, 0=Nocturno. **Se deduce del curso:** solo 8014 y 9991 son nocturnos |
| Previous qualification | Categórica nominal | 17 categorías de educación previa (bachillerato, técnico, superior incompleto, etc.) |
| Previous qualification (grade) | Numérica continua | Escala 0-200. **El valor 133,1 aparece 491 veces** (es la mediana): probablemente un relleno de los autores, concentrado en la vía "mayores de 23 años". Ver Paso 2 |
| Admission grade | Numérica continua | Escala 0-200 |

## Variables familiares / socioeconómicas

| Variable | Tipo | Categorías / rango |
| --- | --- | --- |
| Mother's/Father's qualification | Categórica nominal | 29 / 34 categorías. NO ordenable linealmente (ver hallazgo de investigación). Incluye código **34 = "Unknown"** (2.9% madre / 2.5% padre) — ver sección "Valores que significan sin dato" |
| Mother's/Father's occupation | Categórica nominal | 32 / 46 categorías, incluyendo: 0=Estudiante, 1=Directivos/legisladores, 2=Especialistas científicos/intelectuales, 3=Técnicos nivel intermedio, 4=Personal administrativo, 5=Servicios personales/seguridad/ventas, 6=Agricultores/trabajadores cualificados agrícolas, 7=Trabajadores cualificados industria/construcción, 8=Operadores de instalaciones/máquinas, 9=Trabajadores no cualificados, 10=Fuerzas Armadas, 90=Otra situación, 99=(en blanco), 122-194=subcategorías detalladas (salud, docencia, TIC, administrativo, etc.). **0, 90 y 99 son categorías de alto riesgo** (análisis multivariable 3.3 A, en la etiqueta [`respaldo-antes-de-limpieza`](https://github.com/Mateoso/Desercion_Estudiantil_MCD/blob/respaldo-antes-de-limpieza/notebooks/3-analysis/experimento_a_uci/3_3_analisis_multivariable.ipynb)); el 99 significa "sin dato" |
| Debtor | Booleana | 1=Sí, 0=No. **Momento de registro sin confirmar** (la documentación lo ubica al ingreso; ver entendimiento del negocio) |
| Tuition fees up to date | Booleana | 1=Sí, 0=No. **Momento de registro sin confirmar** (ídem) |
| Scholarship holder | Booleana | 1=Sí, 0=No |
| Educational special needs | Booleana | 1=Sí, 0=No |

## Variables de desempeño académico (por semestre)

| Variable | Tipo | Rango |
| --- | --- | --- |
| Curricular units [1st/2nd] sem (credited) | Numérica discreta | 0-21 |
| Curricular units [1st/2nd] sem (enrolled) | Numérica discreta | 0-26 |
| Curricular units [1st/2nd] sem (evaluations) | Numérica discreta | 0-45 |
| Curricular units [1st/2nd] sem (approved) | Numérica discreta | 0-26 |
| Curricular units [1st/2nd] sem (grade) | Numérica continua | Escala 0-20 (máx. observado 18,9). **El 0 no es una calificación**: coincide exactamente con `approved = 0` ("no aprobó ninguna materia"). Ver Paso 2 |
| Curricular units [1st/2nd] sem (without evaluations) | Numérica discreta | 0-12 |

## Variables macroeconómicas (contextuales, por cohorte/año)

| Variable | Tipo | Rango |
| --- | --- | --- |
| Unemployment rate | Numérica continua | 7.6% - 16.2% |
| Inflation rate | Numérica continua | -0.8% - 3.7% |
| GDP | Numérica continua | -4.06 - 3.51 |

Las tres juntas forman solo **10 combinaciones**: se asignan por año, no por estudiante. El año al que corresponde cada combinación no está documentado.

## Variable objetivo

| Variable | Tipo | Categorías |
| --- | --- | --- |
| Target | Categórica nominal (3 niveles) | Dropout, Enrolled, Graduate, según la situación al final de la duración normal de la carrera (3 años; Enfermería 4). Enrolled = matriculado sin graduarse a tiempo. La binarización (Dropout = 1; Enrolled y Graduate = 0) se hace en el notebook c_1 del Experimento C, no aquí |

## Valores que significan "sin dato"

| Variable | Valor | Significado | Tratamiento actual |
| --- | --- | --- | --- |
| Mother's/Father's qualification | 34 | Unknown | Paso 2: se crea la indicadora (`mothers_qualification_unknown`, `fathers_qualification_unknown`) y el 34 se convierte en vacío en la columna original |
| Mother's/Father's occupation | 99 | (en blanco) | Sin transformar: en el Experimento C entra como un código más, pero con 17 y 19 estudiantes el one-hot lo agrupa con las categorías poco frecuentes (`min_frequency=30`) |
| Curricular units [1st/2nd] sem (grade) | 0 | Sin materias aprobadas | Sin transformar en el Experimento C (las del segundo semestre no se usan) |
| Previous qualification (grade) | 133,1 | Probable relleno por mediana | Sin transformar en el Experimento C; pendiente de confirmar con los autores |

## Archivos de códigos válidos

La plantilla del Experimento C (`src/pipelines/feature_pipeline/plantilla.py`) valida los códigos
de 17 columnas con dos archivos de `conf/data_preparation/`, que une al leerlos:

| Archivo | Columnas | Origen |
| --- | --- | --- |
| `codigos_uci.json` | 10: Marital status (6 códigos), Application mode (18), Course (16, sin el 171), Previous qualification (17), Mother's qualification (29), Father's qualification (34), Mother's occupation (32), Father's occupation (46), Displaced (2) y Gender (2) | Tabla oficial de variables de la UCI (conjunto 697), obtenida con `ucimlrepo.fetch_ucirepo(id=697).variables` y descargada el 16 de noviembre de 2026. El campo `original` es la descripción oficial sin cambios; el campo `significado`, incluidos los nombres de los programas, es una traducción hecha para esta tesis |
| `codigos_uci_experimento_c.json` | 7: Daytime/evening attendance, Nacionality (21 códigos), Educational special needs, Debtor, Tuition fees up to date, Scholarship holder e International (2 códigos cada una) | Este codebook (líneas 17, 20, 30 y 41 a 44); no se descargó nada y no tiene campo `original`. Son exactamente los códigos del CSV original sin el programa 171 (prueba `test_los_4209_estudiantes_de_la_uci_pasan_la_validacion`) |

## Fuentes consultadas

- UCI ML Repository — Predict Students' Dropout and Academic Success: <https://archive.ics.uci.edu/dataset/697>
- Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2022). Predicting student dropout and academic success. *Data, 7*(11), 146. <https://doi.org/10.3390/data7110146>
- Martins, M. V., Tolledo, D., Machado, J., Baptista, L. M. T., & Realinho, V. (2021). Early prediction of student's performance in higher education: A case study. AISC 1365, pp. 166–175. Springer. <https://doi.org/10.1007/978-3-030-72657-7_16>
- USCLAP (2023). *Risk factors for college dropout* — precedente de categoría ambigua (código 6) tratada como excluible por los propios investigadores tras no lograr aclararla: <https://causeweb.org/usproc/sites/default/files/usclap/2023-2/usclap%203180%20-%20risk%20factors%20for%20college%20dropout.pdf>

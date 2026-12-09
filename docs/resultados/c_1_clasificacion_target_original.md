> Exportación sin código del notebook [`notebooks/5-models/experimento_c_uci/c_1_clasificacion_target_original.ipynb`](../../notebooks/5-models/experimento_c_uci/c_1_clasificacion_target_original.ipynb). Ejecutado el 3 de diciembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# Experimento C · Clasificación con la variable objetivo original

**Tesis:** Predicción del abandono académico con inteligencia artificial explicable
**Dataset:** Predict Students' Dropout and Academic Success — UCI ML Repository
**Autor:** Mateo Soto
**Issue:** #99 · **Decisiones:** `docs/decisiones_diseno_experimento_c.md`

### Origen

Este notebook sigue un **notebook base de clasificación** (2 de diciembre de 2026): mismos pasos,
misma lógica y mismo orden. El cambio principal es la entrada: los **datos limpios** del repositorio
en lugar de los crudos.

### Decisiones de diseño

| Cambio | Por qué |
|---|---|
| Entrada: `02_intermediate/uci_dropout_typed.parquet`, sin el programa 171 | Datos limpios (error de registro; evidencia en `docs/decisiones_diseno_experimento_c.md`) |
| Se restituye el código 34 («Unknown») en el nivel educativo de los padres y se quitan las 2 banderas | La limpieza lo había convertido en vacío; así la entrada equivale a la del notebook base |
| `Daytime/evening attendance` sin tabulador final | El archivo limpio ya corrigió el nombre |
| `import pickle` y todos los imports en la primera celda | Sin `pickle` la última celda falla; reglas del repositorio |
| Red neuronal sin `momentum` y con más iteraciones | `momentum` no tiene efecto con el optimizador `adam`; con 500 iteraciones no convergía |
| SVM sin `class_weight="balanced"` | Para que «sin SMOTENC» signifique lo mismo en los 6 algoritmos |
| Rejillas de hiperparámetros ampliadas | Las del notebook base son valores típicos; se busca un mejor desempeño |
| Categorías con menos de 30 estudiantes agrupadas en una sola columna (`min_frequency=30` en el one-hot) | Con los códigos originales llegaban 237 columnas al modelo; quedan 108 (sin balanceo) y 111 (con balanceo). Decisión del 3 de diciembre de 2026 (Issue 99). El origen del mínimo de 30 está en `docs/decisiones_diseno_experimento_c.md` |
| Prueba de significancia implementada (Friedman y Nemenyi) | En el notebook base solo estaba descrita |
| Aserciones de conteos en cada paso | Trazabilidad |
| Regla de selección de tres etapas: F1 → Recall → complejidad computacional | Definida el 3 de diciembre de 2026 (Issue 99), después de ver la primera etapa, para priorizar la detección de desertores. El notebook base decía F1 → complejidad; ese resultado se conserva en la sección 5 |

**Variable objetivo:** binaria, como en el notebook base: Dropout = 1; Enrolled y Graduate = 0. Describe la
situación del estudiante **al terminar la duración normal del programa** (Realinho et al., 2022).

**Momento de predicción:** cierre del primer semestre (se usan las variables del primer semestre).

**Conjunto de prueba (20 %):** no se usa para elegir el modelo ni para evaluarlo en este notebook; se
guarda para la predicción en el despliegue (decisión del 3 de diciembre de 2026, Issue 99). Las
métricas reportadas son de validación cruzada con el 80 % de entrenamiento.

**Variables financieras:** se mantienen (`Debtor`, `Tuition fees up to date` y `Scholarship holder`)
por decisión del 3 de diciembre de 2026 (Issue 99): no hay confirmación de los autores ni
argumentos suficientes para excluirlas. No se hace el análisis sin ellas; queda como limitación y
trabajo futuro en `docs/decisiones_diseno_experimento_c.md`.
**Limitación:** el conjunto de datos no documenta en qué momento se registraron estas variables; si
fue al cierre del historial del estudiante, el desempeño en la práctica podría ser menor.

### Validación cruzada para clasificación (texto del notebook base)

**Validación cruzada en clasificación:** muestreo estratificado.

`cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)`

    pandas: 3.0.6
    scikit-learn: 1.9.1
    imbalanced-learn: 0.14.2
    xgboost: 3.4.1
    scipy: 1.18.1
    scikit-posthocs: 0.18.0


### Rutas y cifras esperadas

Las cifras se fijan **antes** de cargar los datos (4.209 estudiantes después de excluir el
programa 171; su origen está en `docs/decisiones_diseno_experimento_c.md`) y se
comprueban con aserciones en cada paso. Los valores del notebook base (semilla 42, 20 % de prueba, 10 pliegues) se dejan escritos
en sus propias celdas, como en el original.

    Archivo de entrada: data/02_intermediate/uci_dropout_typed.parquet


# 1. Preparación de Datos

    salida omitida: datos de estudiantes individuales. La celda comprueba con una aserción que el archivo tiene 4.424 filas y 39 columnas


### Datos limpios: exclusión del programa 171

El programa 171 se excluye completo por error de registro (evidencia y decisión en
`docs/decisiones_diseno_experimento_c.md`).
Se conserva el índice original del archivo: cada estudiante se puede rastrear hasta su fila de origen.

    Estudiantes tras la exclusión: 4209


### Datos limpios: código «Unknown» del nivel educativo de los padres

La limpieza del repositorio (notebook 2) convirtió el código 34 («Unknown») en vacío y guardó esa
señal en dos banderas. Aquí se restituye el código, para que la entrada sea igual a la del notebook base
(donde el 34 es una categoría más), y luego se quitan las banderas.

    Mother's qualification: 129 códigos 34 restituidos
    Father's qualification: 111 códigos 34 restituidos


    <class 'pandas.DataFrame'>
    Index: 4209 entries, 1 to 4423
    Data columns (total 31 columns):
     #   Column                                          Non-Null Count  Dtype   
    ---  ------                                          --------------  -----   
     0   Marital status                                  4209 non-null   category
     1   Application mode                                4209 non-null   category
     2   Application order                               4209 non-null   int8    
     3   Course                                          4209 non-null   category
     4   Daytime/evening attendance                      4209 non-null   bool    
     5   Previous qualification                          4209 non-null   category
     6   Previous qualification (grade)                  4209 non-null   float64 
     7   Nacionality                                     4209 non-null   category
     8   Mother's qualification                          4209 non-null   category
     9   Father's qualification                          4209 non-null   category
     10  Mother's occupation                             4209 non-null   category
     11  Father's occupation                             4209 non-null   category
     12  Admission grade                                 4209 non-null   float64 
     13  Displaced                                       4209 non-null   bool    
     14  Educational special needs                       4209 non-null   bool    
     15  Debtor                                          4209 non-null   bool    
     16  Tuition fees up to date                         4209 non-null   bool    
     17  Gender                                          4209 non-null   category
     18  Scholarship holder                              4209 non-null   bool    
     19  Age at enrollment                               4209 non-null   int8    
     20  International                                   4209 non-null   bool    
     21  Curricular units 1st sem (credited)             4209 non-null   int8    
     22  Curricular units 1st sem (enrolled)             4209 non-null   int8    
     23  Curricular units 1st sem (evaluations)          4209 non-null   int8    
     24  Curricular units 1st sem (approved)             4209 non-null   int8    
     25  Curricular units 1st sem (grade)                4209 non-null   float64 
     26  Curricular units 1st sem (without evaluations)  4209 non-null   int8    
     27  Unemployment rate                               4209 non-null   float64 
     28  Inflation rate                                  4209 non-null   float64 
     29  GDP                                             4209 non-null   float64 
     30  Target                                          4209 non-null   category
    dtypes: bool(7), category(11), float64(6), int8(7)
    memory usage: 337.8 KB


    <class 'pandas.DataFrame'>
    Index: 4209 entries, 1 to 4423
    Data columns (total 31 columns):
     #   Column                                          Non-Null Count  Dtype   
    ---  ------                                          --------------  -----   
     0   Marital status                                  4209 non-null   category
     1   Application mode                                4209 non-null   category
     2   Application order                               4209 non-null   category
     3   Course                                          4209 non-null   category
     4   Daytime/evening attendance                      4209 non-null   category
     5   Previous qualification                          4209 non-null   category
     6   Previous qualification (grade)                  4209 non-null   float64 
     7   Nacionality                                     4209 non-null   category
     8   Mother's qualification                          4209 non-null   category
     9   Father's qualification                          4209 non-null   category
     10  Mother's occupation                             4209 non-null   category
     11  Father's occupation                             4209 non-null   category
     12  Admission grade                                 4209 non-null   float64 
     13  Displaced                                       4209 non-null   category
     14  Educational special needs                       4209 non-null   category
     15  Debtor                                          4209 non-null   category
     16  Tuition fees up to date                         4209 non-null   category
     17  Gender                                          4209 non-null   category
     18  Scholarship holder                              4209 non-null   category
     19  Age at enrollment                               4209 non-null   int8    
     20  International                                   4209 non-null   category
     21  Curricular units 1st sem (credited)             4209 non-null   int8    
     22  Curricular units 1st sem (enrolled)             4209 non-null   int8    
     23  Curricular units 1st sem (evaluations)          4209 non-null   int8    
     24  Curricular units 1st sem (approved)             4209 non-null   int8    
     25  Curricular units 1st sem (grade)                4209 non-null   float64 
     26  Curricular units 1st sem (without evaluations)  4209 non-null   int8    
     27  Unemployment rate                               4209 non-null   float64 
     28  Inflation rate                                  4209 non-null   float64 
     29  GDP                                             4209 non-null   float64 
     30  Target                                          4209 non-null   category
    dtypes: category(19), float64(6), int8(6)
    memory usage: 337.8 KB





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Previous qualification (grade)</th>
      <th>Admission grade</th>
      <th>Age at enrollment</th>
      <th>Curricular units 1st sem (credited)</th>
      <th>Curricular units 1st sem (enrolled)</th>
      <th>Curricular units 1st sem (evaluations)</th>
      <th>Curricular units 1st sem (approved)</th>
      <th>Curricular units 1st sem (grade)</th>
      <th>Curricular units 1st sem (without evaluations)</th>
      <th>Unemployment rate</th>
      <th>Inflation rate</th>
      <th>GDP</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>4209.000000</td>
      <td>4209.000000</td>
      <td>4209.000000</td>
      <td>4209.000000</td>
      <td>4209.000000</td>
      <td>4209.000000</td>
      <td>4209.000000</td>
      <td>4209.000000</td>
      <td>4209.000000</td>
      <td>4209.000000</td>
      <td>4209.000000</td>
      <td>4209.000000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>132.342647</td>
      <td>126.509290</td>
      <td>23.417439</td>
      <td>0.679496</td>
      <td>6.479686</td>
      <td>8.603706</td>
      <td>4.846044</td>
      <td>11.078637</td>
      <td>0.144690</td>
      <td>11.574103</td>
      <td>1.230435</td>
      <td>-0.002889</td>
    </tr>
    <tr>
      <th>std</th>
      <td>13.058286</td>
      <td>14.253009</td>
      <td>7.710783</td>
      <td>2.298880</td>
      <td>2.066993</td>
      <td>3.861953</td>
      <td>2.926956</td>
      <td>4.424428</td>
      <td>0.707591</td>
      <td>2.668003</td>
      <td>1.382809</td>
      <td>2.266250</td>
    </tr>
    <tr>
      <th>min</th>
      <td>95.000000</td>
      <td>95.000000</td>
      <td>17.000000</td>
      <td>0.000000</td>
      <td>1.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>7.600000</td>
      <td>-0.800000</td>
      <td>-4.060000</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>124.000000</td>
      <td>117.600000</td>
      <td>19.000000</td>
      <td>0.000000</td>
      <td>5.000000</td>
      <td>7.000000</td>
      <td>3.000000</td>
      <td>11.250000</td>
      <td>0.000000</td>
      <td>9.400000</td>
      <td>0.300000</td>
      <td>-1.700000</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>133.000000</td>
      <td>125.700000</td>
      <td>20.000000</td>
      <td>0.000000</td>
      <td>6.000000</td>
      <td>8.000000</td>
      <td>5.000000</td>
      <td>12.333333</td>
      <td>0.000000</td>
      <td>11.100000</td>
      <td>1.400000</td>
      <td>0.320000</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>140.000000</td>
      <td>134.000000</td>
      <td>25.000000</td>
      <td>0.000000</td>
      <td>7.000000</td>
      <td>10.000000</td>
      <td>6.000000</td>
      <td>13.428571</td>
      <td>0.000000</td>
      <td>13.900000</td>
      <td>2.600000</td>
      <td>1.790000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>190.000000</td>
      <td>190.000000</td>
      <td>70.000000</td>
      <td>20.000000</td>
      <td>26.000000</td>
      <td>45.000000</td>
      <td>26.000000</td>
      <td>18.875000</td>
      <td>12.000000</td>
      <td>16.200000</td>
      <td>3.700000</td>
      <td>3.510000</td>
    </tr>
  </tbody>
</table>
</div>






    <Axes: >




    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_15_1.png)
    





    <Axes: xlabel='Target'>




    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_16_1.png)
    


# **1 (deserción) y la negativa como 0 (no deserción).**

    Dropout: 1339 de 4209 (31.8%)


    salida omitida: datos de estudiantes individuales


    <class 'pandas.DataFrame'>
    Index: 4209 entries, 1 to 4423
    Data columns (total 30 columns):
     #   Column                                          Non-Null Count  Dtype   
    ---  ------                                          --------------  -----   
     0   Marital status                                  4209 non-null   category
     1   Application mode                                4209 non-null   category
     2   Application order                               4209 non-null   category
     3   Course                                          4209 non-null   category
     4   Daytime/evening attendance                      4209 non-null   category
     5   Previous qualification                          4209 non-null   category
     6   Previous qualification (grade)                  4209 non-null   float64 
     7   Nacionality                                     4209 non-null   category
     8   Mother's qualification                          4209 non-null   category
     9   Father's qualification                          4209 non-null   category
     10  Mother's occupation                             4209 non-null   category
     11  Father's occupation                             4209 non-null   category
     12  Admission grade                                 4209 non-null   float64 
     13  Displaced                                       4209 non-null   category
     14  Educational special needs                       4209 non-null   category
     15  Debtor                                          4209 non-null   category
     16  Tuition fees up to date                         4209 non-null   category
     17  Gender                                          4209 non-null   category
     18  Scholarship holder                              4209 non-null   category
     19  Age at enrollment                               4209 non-null   int8    
     20  International                                   4209 non-null   category
     21  Curricular units 1st sem (credited)             4209 non-null   int8    
     22  Curricular units 1st sem (enrolled)             4209 non-null   int8    
     23  Curricular units 1st sem (evaluations)          4209 non-null   int8    
     24  Curricular units 1st sem (approved)             4209 non-null   int8    
     25  Curricular units 1st sem (grade)                4209 non-null   float64 
     26  Curricular units 1st sem (without evaluations)  4209 non-null   int8    
     27  Unemployment rate                               4209 non-null   float64 
     28  Inflation rate                                  4209 non-null   float64 
     29  GDP                                             4209 non-null   float64 
    dtypes: category(18), float64(6), int8(6)
    memory usage: 333.7 KB


# **2. Separación de conjunto de validación**

    Entrenamiento: 3367 estudiantes, 1071 Dropout (31.8%)
    Prueba: 842 estudiantes, 268 Dropout (31.8%)
    <class 'pandas.DataFrame'>
    Index: 3367 entries, 583 to 80
    Data columns (total 30 columns):
     #   Column                                          Non-Null Count  Dtype   
    ---  ------                                          --------------  -----   
     0   Marital status                                  3367 non-null   category
     1   Application mode                                3367 non-null   category
     2   Application order                               3367 non-null   category
     3   Course                                          3367 non-null   category
     4   Daytime/evening attendance                      3367 non-null   category
     5   Previous qualification                          3367 non-null   category
     6   Previous qualification (grade)                  3367 non-null   float64 
     7   Nacionality                                     3367 non-null   category
     8   Mother's qualification                          3367 non-null   category
     9   Father's qualification                          3367 non-null   category
     10  Mother's occupation                             3367 non-null   category
     11  Father's occupation                             3367 non-null   category
     12  Admission grade                                 3367 non-null   float64 
     13  Displaced                                       3367 non-null   category
     14  Educational special needs                       3367 non-null   category
     15  Debtor                                          3367 non-null   category
     16  Tuition fees up to date                         3367 non-null   category
     17  Gender                                          3367 non-null   category
     18  Scholarship holder                              3367 non-null   category
     19  Age at enrollment                               3367 non-null   int8    
     20  International                                   3367 non-null   category
     21  Curricular units 1st sem (credited)             3367 non-null   int8    
     22  Curricular units 1st sem (enrolled)             3367 non-null   int8    
     23  Curricular units 1st sem (evaluations)          3367 non-null   int8    
     24  Curricular units 1st sem (approved)             3367 non-null   int8    
     25  Curricular units 1st sem (grade)                3367 non-null   float64 
     26  Curricular units 1st sem (without evaluations)  3367 non-null   int8    
     27  Unemployment rate                               3367 non-null   float64 
     28  Inflation rate                                  3367 non-null   float64 
     29  GDP                                             3367 non-null   float64 
    dtypes: category(18), float64(6), int8(6)
    memory usage: 396.9 KB


    Guardados en: data/05_model_input/experimento_c


# 3. Validación Cruzada
En cada entrenamiento: [normalización, balanceo, dummies, modelo]




    Pipeline(steps=[('normalizacion',
                     ColumnTransformer(transformers=[('numericas', StandardScaler(),
                                                      ['Previous qualification '
                                                       '(grade)',
                                                       'Admission grade',
                                                       'Age at enrollment',
                                                       'Curricular units 1st sem '
                                                       '(credited)',
                                                       'Curricular units 1st sem '
                                                       '(enrolled)',
                                                       'Curricular units 1st sem '
                                                       '(evaluations)',
                                                       'Curricular units 1st sem '
                                                       '(approved)',
                                                       'Curricular units 1st sem '
                                                       '(grade)',
                                                       'Curri...
                                                       '(grade)',
                                                       'Admission grade',
                                                       'Age at enrollment',
                                                       'Curricular units 1st sem '
                                                       '(credited)',
                                                       'Curricular units 1st sem '
                                                       '(enrolled)',
                                                       'Curricular units 1st sem '
                                                       '(evaluations)',
                                                       'Curricular units 1st sem '
                                                       '(approved)',
                                                       'Curricular units 1st sem '
                                                       '(grade)',
                                                       'Curricular units 1st sem '
                                                       '(without evaluations)',
                                                       'Unemployment rate',
                                                       'Inflation rate', 'GDP'])],
                                       verbose_feature_names_out=False))])






    Pipeline(steps=[('preprocesamiento',
                     ColumnTransformer(transformers=[('numericas', StandardScaler(),
                                                      ['Previous qualification '
                                                       '(grade)',
                                                       'Admission grade',
                                                       'Age at enrollment',
                                                       'Curricular units 1st sem '
                                                       '(credited)',
                                                       'Curricular units 1st sem '
                                                       '(enrolled)',
                                                       'Curricular units 1st sem '
                                                       '(evaluations)',
                                                       'Curricular units 1st sem '
                                                       '(approved)',
                                                       'Curricular units 1st sem '
                                                       '(grade)',
                                                       'Cu...
                                                       'Application mode',
                                                       'Application order',
                                                       'Course',
                                                       'Daytime/evening attendance',
                                                       'Previous qualification',
                                                       'Nacionality',
                                                       "Mother's qualification",
                                                       "Father's qualification",
                                                       "Mother's occupation",
                                                       "Father's occupation",
                                                       'Displaced',
                                                       'Educational special needs',
                                                       'Debtor',
                                                       'Tuition fees up to date',
                                                       'Gender',
                                                       'Scholarship holder',
                                                       'International'])],
                                       verbose_feature_names_out=False))])



### Verificación del preprocesamiento (trazabilidad)

Se aplican los dos pipelines una vez sobre todo el entrenamiento, **solo para inspeccionar** qué le
llega al modelo. No afecta la búsqueda: allí cada pipeline se clona y se ajusta dentro de cada pliegue.
Con `sampling_strategy="auto"`, SMOTENC crea casos sintéticos de Dropout hasta igualar a la clase
mayoritaria.

    Sin balanceo: 3367 filas y 108 columnas al modelo
    Con balanceo: 4592 filas y 111 columnas al modelo
    Clases después de SMOTENC: {0: 2296, 1: 2296}


### Rejillas de hiperparámetros

Las rejillas del notebook base usan valores típicos. Se amplían para buscar un mejor desempeño, con reglas
fijadas **antes** de correr:

- Si el mejor valor de un hiperparámetro queda en el borde de su rejilla, se amplía una sola vez en
  esa dirección y se deja escrito.
- El conjunto de prueba (20 %) nunca se usa para elegir.

| Algoritmo | Qué se agrega frente al notebook base | Por qué |
|---|---|---|
| Árbol | Profundidades bajas (3, 5, 8) y hojas grandes (20, 40) | Con 3.367 estudiantes, los árboles poco profundos con hojas grandes suelen generalizar mejor |
| Random Forest | 300 árboles fijos; variables probadas en cada división | Más árboles no sobreajusta; el número de variables por división es lo que más mueve el desempeño |
| Red neuronal | Capa de 100 y dos capas (50, 25); regularización (`alpha`) | La regularización controla el sobreajuste y no estaba en la rejilla |
| SVM | C hasta 50 y gamma 0,001 | En la corrida del notebook base el mejor fue C = 10, el borde de su rejilla |
| Gradient Boosting | 400 árboles, aprendizaje 0,02, profundidad 4; se quita la profundidad 10 | En boosting se usan árboles poco profundos con aprendizaje lento |
| XGBoost | Lo mismo que Gradient Boosting, más el peso mínimo por hoja | Regulariza; XGBoost es rápido y aguanta una rejilla más grande |

    {'Tree': 25, 'RF': 36, 'NN': 60, 'SVM': 24, 'GradientBoosting': 64, 'XGBoost': 144} | total: 353


### Estimación del tiempo de la búsqueda

Antes de la búsqueda completa se ajusta **una vez** cada uno de los 12 candidatos, con sus valores
iniciales, para estimar cuánto tardará. Es solo una medición: estos ajustes no se usan después.

    Tree sin SMOTENC: 0.1 s
    Tree con SMOTENC: 0.5 s
    RF sin SMOTENC: 0.5 s
    RF con SMOTENC: 1.0 s
    NN sin SMOTENC: 0.9 s
    NN con SMOTENC: 1.8 s
    SVM sin SMOTENC: 0.4 s
    SVM con SMOTENC: 1.0 s
    GradientBoosting sin SMOTENC: 1.5 s
    GradientBoosting con SMOTENC: 2.3 s
    XGBoost sin SMOTENC: 0.3 s
    XGBoost con SMOTENC: 0.6 s
    
    Núcleos: 12 · Total estimado: 9 minutos





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>candidato</th>
      <th>segundos_un_ajuste</th>
      <th>ajustes</th>
      <th>minutos_estimados</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Tree sin SMOTENC</td>
      <td>0.1</td>
      <td>250</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Tree con SMOTENC</td>
      <td>0.5</td>
      <td>250</td>
      <td>0.2</td>
    </tr>
    <tr>
      <th>2</th>
      <td>RF sin SMOTENC</td>
      <td>0.5</td>
      <td>360</td>
      <td>0.3</td>
    </tr>
    <tr>
      <th>3</th>
      <td>RF con SMOTENC</td>
      <td>1.0</td>
      <td>360</td>
      <td>0.5</td>
    </tr>
    <tr>
      <th>4</th>
      <td>NN sin SMOTENC</td>
      <td>0.9</td>
      <td>600</td>
      <td>0.8</td>
    </tr>
    <tr>
      <th>5</th>
      <td>NN con SMOTENC</td>
      <td>1.8</td>
      <td>600</td>
      <td>1.5</td>
    </tr>
    <tr>
      <th>6</th>
      <td>SVM sin SMOTENC</td>
      <td>0.4</td>
      <td>240</td>
      <td>0.1</td>
    </tr>
    <tr>
      <th>7</th>
      <td>SVM con SMOTENC</td>
      <td>1.0</td>
      <td>240</td>
      <td>0.3</td>
    </tr>
    <tr>
      <th>8</th>
      <td>GradientBoosting sin SMOTENC</td>
      <td>1.5</td>
      <td>640</td>
      <td>1.3</td>
    </tr>
    <tr>
      <th>9</th>
      <td>GradientBoosting con SMOTENC</td>
      <td>2.3</td>
      <td>640</td>
      <td>2.0</td>
    </tr>
    <tr>
      <th>10</th>
      <td>XGBoost sin SMOTENC</td>
      <td>0.3</td>
      <td>1440</td>
      <td>0.6</td>
    </tr>
    <tr>
      <th>11</th>
      <td>XGBoost con SMOTENC</td>
      <td>0.6</td>
      <td>1440</td>
      <td>1.2</td>
    </tr>
  </tbody>
</table>
</div>



    
    Optimizando: Tree sin SMOTENC
    Mejores parámetros: {'modelo__max_depth': 8, 'modelo__min_samples_leaf': 40}
    F1 promedio en búsqueda: 0.7373
    
    Optimizando: Tree con SMOTENC
    Mejores parámetros: {'modelo__max_depth': 3, 'modelo__min_samples_leaf': 60}
    F1 promedio en búsqueda: 0.747
    
    Optimizando: RF sin SMOTENC
    Mejores parámetros: {'modelo__max_depth': 20, 'modelo__max_features': 0.3, 'modelo__min_samples_leaf': 1, 'modelo__n_estimators': 300}
    F1 promedio en búsqueda: 0.7696
    
    Optimizando: RF con SMOTENC
    Mejores parámetros: {'modelo__max_depth': 10, 'modelo__max_features': 0.3, 'modelo__min_samples_leaf': 5, 'modelo__n_estimators': 300}
    F1 promedio en búsqueda: 0.7823
    
    Optimizando: NN sin SMOTENC
    Mejores parámetros: {'modelo__alpha': 0.1, 'modelo__hidden_layer_sizes': (30,), 'modelo__learning_rate_init': 0.001}
    F1 promedio en búsqueda: 0.7835
    
    Optimizando: NN con SMOTENC
    Mejores parámetros: {'modelo__alpha': 0.1, 'modelo__hidden_layer_sizes': (50,), 'modelo__learning_rate_init': 0.001}
    F1 promedio en búsqueda: 0.7769
    
    Optimizando: SVM sin SMOTENC
    Mejores parámetros: {'modelo__C': 10, 'modelo__gamma': 0.01}
    F1 promedio en búsqueda: 0.7779
    
    Optimizando: SVM con SMOTENC
    Mejores parámetros: {'modelo__C': 5, 'modelo__gamma': 0.01}
    F1 promedio en búsqueda: 0.7826
    
    Optimizando: GradientBoosting sin SMOTENC
    Mejores parámetros: {'modelo__learning_rate': 0.2, 'modelo__max_depth': 2, 'modelo__n_estimators': 200}
    F1 promedio en búsqueda: 0.7872
    
    Optimizando: GradientBoosting con SMOTENC
    Mejores parámetros: {'modelo__learning_rate': 0.2, 'modelo__max_depth': 2, 'modelo__n_estimators': 200}
    F1 promedio en búsqueda: 0.7925
    
    Optimizando: XGBoost sin SMOTENC
    Mejores parámetros: {'modelo__learning_rate': 0.05, 'modelo__max_depth': 4, 'modelo__min_child_weight': 5, 'modelo__n_estimators': 400}
    F1 promedio en búsqueda: 0.7904
    
    Optimizando: XGBoost con SMOTENC
    Mejores parámetros: {'modelo__learning_rate': 0.05, 'modelo__max_depth': 2, 'modelo__min_child_weight': 1, 'modelo__n_estimators': 800}
    F1 promedio en búsqueda: 0.7915
    
    Evaluación terminada en 59.3 minutos.


### Resumen de la búsqueda

    Tree sin SMOTENC: F1 = 0.7373 | {'max_depth': 8, 'min_samples_leaf': 40}
    Tree con SMOTENC: F1 = 0.7470 | {'max_depth': 3, 'min_samples_leaf': 60}
    RF sin SMOTENC: F1 = 0.7696 | {'max_depth': 20, 'max_features': 0.3, 'min_samples_leaf': 1, 'n_estimators': 300}
    RF con SMOTENC: F1 = 0.7823 | {'max_depth': 10, 'max_features': 0.3, 'min_samples_leaf': 5, 'n_estimators': 300}
    NN sin SMOTENC: F1 = 0.7835 | {'alpha': 0.1, 'hidden_layer_sizes': (30,), 'learning_rate_init': 0.001}
    NN con SMOTENC: F1 = 0.7769 | {'alpha': 0.1, 'hidden_layer_sizes': (50,), 'learning_rate_init': 0.001}
    SVM sin SMOTENC: F1 = 0.7779 | {'C': 10, 'gamma': 0.01}
    SVM con SMOTENC: F1 = 0.7826 | {'C': 5, 'gamma': 0.01}
    GradientBoosting sin SMOTENC: F1 = 0.7872 | {'learning_rate': 0.2, 'max_depth': 2, 'n_estimators': 200}
    GradientBoosting con SMOTENC: F1 = 0.7925 | {'learning_rate': 0.2, 'max_depth': 2, 'n_estimators': 200}
    XGBoost sin SMOTENC: F1 = 0.7904 | {'learning_rate': 0.05, 'max_depth': 4, 'min_child_weight': 5, 'n_estimators': 400}
    XGBoost con SMOTENC: F1 = 0.7915 | {'learning_rate': 0.05, 'max_depth': 2, 'min_child_weight': 1, 'n_estimators': 800}


### Revisión de bordes de las rejillas

Regla fijada antes de correr: si el mejor valor de un hiperparámetro queda en el borde de su rejilla,
se amplía una sola vez en esa dirección. Esta tabla lista los casos. No todos los bordes se pueden
ampliar: «sin límite» de profundidad o una hoja mínima de 1 ya son extremos naturales.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>candidato</th>
      <th>hiperparametro</th>
      <th>elegido</th>
      <th>rejilla</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Tree con SMOTENC</td>
      <td>max_depth</td>
      <td>3</td>
      <td>[3, 5, 8, 12, None]</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Tree con SMOTENC</td>
      <td>min_samples_leaf</td>
      <td>60</td>
      <td>[5, 10, 20, 40, 60]</td>
    </tr>
    <tr>
      <th>2</th>
      <td>RF sin SMOTENC</td>
      <td>min_samples_leaf</td>
      <td>1</td>
      <td>[1, 5, 10]</td>
    </tr>
    <tr>
      <th>3</th>
      <td>NN sin SMOTENC</td>
      <td>hidden_layer_sizes</td>
      <td>(30,)</td>
      <td>[(30,), (50,), (100,), (50, 25)]</td>
    </tr>
    <tr>
      <th>4</th>
      <td>NN sin SMOTENC</td>
      <td>alpha</td>
      <td>0.1</td>
      <td>[1e-05, 0.0001, 0.001, 0.01, 0.1]</td>
    </tr>
    <tr>
      <th>5</th>
      <td>NN sin SMOTENC</td>
      <td>learning_rate_init</td>
      <td>0.001</td>
      <td>[0.001, 0.01, 0.05]</td>
    </tr>
    <tr>
      <th>6</th>
      <td>NN con SMOTENC</td>
      <td>alpha</td>
      <td>0.1</td>
      <td>[1e-05, 0.0001, 0.001, 0.01, 0.1]</td>
    </tr>
    <tr>
      <th>7</th>
      <td>NN con SMOTENC</td>
      <td>learning_rate_init</td>
      <td>0.001</td>
      <td>[0.001, 0.01, 0.05]</td>
    </tr>
    <tr>
      <th>8</th>
      <td>GradientBoosting sin SMOTENC</td>
      <td>learning_rate</td>
      <td>0.2</td>
      <td>[0.02, 0.05, 0.1, 0.2]</td>
    </tr>
    <tr>
      <th>9</th>
      <td>GradientBoosting con SMOTENC</td>
      <td>learning_rate</td>
      <td>0.2</td>
      <td>[0.02, 0.05, 0.1, 0.2]</td>
    </tr>
    <tr>
      <th>10</th>
      <td>XGBoost con SMOTENC</td>
      <td>n_estimators</td>
      <td>800</td>
      <td>[100, 200, 400, 800]</td>
    </tr>
    <tr>
      <th>11</th>
      <td>XGBoost con SMOTENC</td>
      <td>max_depth</td>
      <td>2</td>
      <td>[2, 3, 4, 5]</td>
    </tr>
    <tr>
      <th>12</th>
      <td>XGBoost con SMOTENC</td>
      <td>min_child_weight</td>
      <td>1</td>
      <td>[1, 5, 10]</td>
    </tr>
  </tbody>
</table>
</div>



**Resultado de la regla de bordes (3 de diciembre de 2026).**

La primera búsqueda (185 combinaciones, 35 minutos) encontró 16 bordes. Se amplió una sola vez cada
rejilla donde el siguiente valor tenía sentido: árbol (hoja 60), red neuronal (regularización 0,00001
y 0,1; aprendizaje 0,05), Gradient Boosting (800 árboles, aprendizaje 0,2, profundidad 1) y XGBoost
(800 árboles, profundidad 5, peso mínimo 10). No se ampliaron los extremos naturales (hoja mínima 1
en Random Forest y peso mínimo 1 en XGBoost) ni el aprendizaje 0,0001 de la red neuronal, que con
2.000 iteraciones como máximo no alcanzaría a converger. Random Forest y SVM no tenían bordes ampliables.

Con la rejilla ampliada (353 combinaciones), la red neuronal mejoró entre 0,02 y 0,03 de F1; los
modelos de cabeza, entre 0,0001 y 0,003. Los bordes que muestra la tabla se declaran como límite de
la búsqueda y no se amplían de nuevo.


    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_43_0.png)
    



    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_43_1.png)
    



    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_43_2.png)
    



    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_43_3.png)
    



    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_43_4.png)
    



    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_43_5.png)
    



    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_43_6.png)
    



    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_43_7.png)
    



    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_43_8.png)
    



    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_43_9.png)
    



    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_43_10.png)
    



    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_43_11.png)
    



    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_44_0.png)
    



    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_44_1.png)
    



    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_44_2.png)
    



    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_44_3.png)
    



    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_44_4.png)
    



    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_44_5.png)
    



    
![png](c_1_clasificacion_target_original_files/c_1_clasificacion_target_original_44_6.png)
    





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Tree sin SMOTENC</th>
      <th>Tree con SMOTENC</th>
      <th>RF sin SMOTENC</th>
      <th>RF con SMOTENC</th>
      <th>NN sin SMOTENC</th>
      <th>NN con SMOTENC</th>
      <th>SVM sin SMOTENC</th>
      <th>SVM con SMOTENC</th>
      <th>GradientBoosting sin SMOTENC</th>
      <th>GradientBoosting con SMOTENC</th>
      <th>XGBoost sin SMOTENC</th>
      <th>XGBoost con SMOTENC</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.727273</td>
      <td>0.750000</td>
      <td>0.755102</td>
      <td>0.746544</td>
      <td>0.753769</td>
      <td>0.721461</td>
      <td>0.755102</td>
      <td>0.761468</td>
      <td>0.748768</td>
      <td>0.763285</td>
      <td>0.762376</td>
      <td>0.755981</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.758621</td>
      <td>0.744186</td>
      <td>0.792079</td>
      <td>0.798165</td>
      <td>0.783920</td>
      <td>0.796380</td>
      <td>0.791878</td>
      <td>0.805430</td>
      <td>0.792079</td>
      <td>0.800000</td>
      <td>0.794118</td>
      <td>0.805687</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.795918</td>
      <td>0.781395</td>
      <td>0.804020</td>
      <td>0.816901</td>
      <td>0.808081</td>
      <td>0.833333</td>
      <td>0.812183</td>
      <td>0.837209</td>
      <td>0.804020</td>
      <td>0.836538</td>
      <td>0.822335</td>
      <td>0.834951</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.762887</td>
      <td>0.769953</td>
      <td>0.780749</td>
      <td>0.821782</td>
      <td>0.802083</td>
      <td>0.796117</td>
      <td>0.776596</td>
      <td>0.764706</td>
      <td>0.795812</td>
      <td>0.802030</td>
      <td>0.793814</td>
      <td>0.812183</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.725490</td>
      <td>0.772727</td>
      <td>0.777778</td>
      <td>0.775120</td>
      <td>0.820000</td>
      <td>0.773585</td>
      <td>0.802030</td>
      <td>0.777251</td>
      <td>0.812183</td>
      <td>0.769231</td>
      <td>0.789744</td>
      <td>0.783019</td>
    </tr>
    <tr>
      <th>5</th>
      <td>0.755102</td>
      <td>0.759615</td>
      <td>0.789744</td>
      <td>0.809756</td>
      <td>0.814070</td>
      <td>0.787037</td>
      <td>0.778947</td>
      <td>0.801887</td>
      <td>0.812183</td>
      <td>0.833333</td>
      <td>0.816327</td>
      <td>0.821782</td>
    </tr>
    <tr>
      <th>6</th>
      <td>0.704663</td>
      <td>0.757991</td>
      <td>0.738462</td>
      <td>0.779343</td>
      <td>0.764398</td>
      <td>0.777251</td>
      <td>0.726316</td>
      <td>0.775701</td>
      <td>0.780000</td>
      <td>0.798122</td>
      <td>0.760000</td>
      <td>0.788462</td>
    </tr>
    <tr>
      <th>7</th>
      <td>0.757576</td>
      <td>0.729064</td>
      <td>0.791667</td>
      <td>0.801932</td>
      <td>0.762887</td>
      <td>0.807512</td>
      <td>0.785714</td>
      <td>0.760563</td>
      <td>0.800000</td>
      <td>0.803828</td>
      <td>0.788177</td>
      <td>0.801932</td>
    </tr>
    <tr>
      <th>8</th>
      <td>0.709360</td>
      <td>0.716981</td>
      <td>0.751269</td>
      <td>0.748815</td>
      <td>0.770000</td>
      <td>0.774194</td>
      <td>0.782178</td>
      <td>0.775701</td>
      <td>0.769231</td>
      <td>0.754902</td>
      <td>0.783505</td>
      <td>0.764706</td>
    </tr>
    <tr>
      <th>9</th>
      <td>0.676471</td>
      <td>0.688073</td>
      <td>0.715026</td>
      <td>0.724771</td>
      <td>0.756219</td>
      <td>0.702222</td>
      <td>0.768473</td>
      <td>0.765766</td>
      <td>0.757576</td>
      <td>0.764151</td>
      <td>0.793970</td>
      <td>0.746411</td>
    </tr>
  </tbody>
</table>
</div>



### Tabla resumen para el informe

Media de las 7 métricas en los 10 pliegues de validación, para la mejor configuración de cada
candidato (elegida por F1 de deserción). Se agregan:

- la desviación del F1 entre pliegues;
- la brecha entre el F1 de entrenamiento y el de validación (indicio de sobreajuste);
- el tiempo medio de ajuste del pipeline completo, que usará la regla de complejidad computacional
  del notebook base.

Los tiempos se midieron con los 12 núcleos ocupados en paralelo: sirven para comparar candidatos
entre sí, no como tiempo absoluto.

                                  precision_desercion  recall_desercion  f1_desercion  precision_no_desercion  recall_no_desercion  f1_no_desercion  roc_auc  f1_desviacion  brecha_f1  segundos_ajuste
    candidato                                                                                                                                                                                          
    GradientBoosting con SMOTENC               0.8211            0.7666        0.7925                  0.8944               0.9216           0.9077   0.9100         0.0289     0.0533           3.6896
    XGBoost con SMOTENC                        0.8232            0.7628        0.7915                  0.8930               0.9229           0.9076   0.9102         0.0291     0.0499           2.3919
    XGBoost sin SMOTENC                        0.8596            0.7321        0.7904                  0.8831               0.9438           0.9124   0.9090         0.0197     0.0829           0.7680
    GradientBoosting sin SMOTENC               0.8570            0.7283        0.7872                  0.8815               0.9429           0.9112   0.9095         0.0224     0.0609           2.6292
    NN sin SMOTENC                             0.8577            0.7218        0.7835                  0.8792               0.9438           0.9103   0.9135         0.0254     0.0156           5.7137
    SVM con SMOTENC                            0.7826            0.7834        0.7826                  0.8990               0.8981           0.8984   0.9082         0.0248     0.0504           3.8136
    RF con SMOTENC                             0.7947            0.7712        0.7823                  0.8946               0.9059           0.9001   0.9008         0.0332     0.0643           7.7699
    SVM sin SMOTENC                            0.8608            0.7106        0.7779                  0.8753               0.9460           0.9092   0.9105         0.0243     0.0632           1.2368
    NN con SMOTENC                             0.7733            0.7815        0.7769                  0.8974               0.8920           0.8946   0.9059         0.0389     0.0531          33.2182
    RF sin SMOTENC                             0.8523            0.7022        0.7696                  0.8717               0.9429           0.9058   0.9041         0.0284     0.2247           3.9998
    Tree con SMOTENC                           0.7488            0.7460        0.7470                  0.8818               0.8828           0.8822   0.8544         0.0286    -0.0016           0.9881
    Tree sin SMOTENC                           0.8059            0.6807        0.7373                  0.8610               0.9224           0.8906   0.8755         0.0351     0.0204           0.1395


# **4. Prueba de Significancia estadística**

H₀ (nula): No hay diferencia significativa en el desempeño (test_f1) entre los modelos.

H₁ (alternativa): Al menos un modelo tiene un desempeño significativamente diferente.

Se puede usar:
* ANOVA + Tukey
* Friedman + Nemenyi

Nota: Si no existe diferencia estadística significativa se selecciona el modelo por complejidad computacional.

### Regla de decisión

**Regla definitiva:** se agrega una etapa con el Recall de
deserción entre la del F1 y la de complejidad, para priorizar la detección de desertores en el uso
previsto (bienestar universitario).

1. **F1:** Friedman sobre el F1 de deserción de los 12 candidatos en los 10 pliegues (α = 0,05). Si es
   significativa, Nemenyi contra el de mayor F1 medio; los que no se distinguen de él (p ≥ 0,05)
   pasan a la etapa 2.
2. **Recall:** entre los que pasan, Friedman sobre el Recall de deserción; si es significativa,
   Nemenyi contra el de mayor Recall medio; los que no se distinguen (p ≥ 0,05) pasan a la etapa 3.
3. **Complejidad computacional:** entre los que quedan, el de menor tiempo medio de ajuste.

**Limitación:** los 10 pliegues comparten datos de entrenamiento, así que no son muestras
independientes y la prueba tiende a encontrar diferencias con más facilidad de la real. Se usa como
criterio de decisión, no como prueba concluyente.

    Friedman: estadístico = 51.94, p = 2.793e-07





    XGBoost con SMOTENC              3.65
    GradientBoosting con SMOTENC     3.70
    XGBoost sin SMOTENC              4.40
    SVM con SMOTENC                  5.30
    GradientBoosting sin SMOTENC     5.80
    NN sin SMOTENC                   6.00
    RF con SMOTENC                   6.05
    NN con SMOTENC                   6.40
    SVM sin SMOTENC                  6.65
    RF sin SMOTENC                   7.85
    Tree con SMOTENC                10.60
    Tree sin SMOTENC                11.60
    dtype: float64



    Valores p de Nemenyi contra GradientBoosting con SMOTENC:
    XGBoost con SMOTENC             1.0000
    XGBoost sin SMOTENC             1.0000
    SVM con SMOTENC                 0.9979
    GradientBoosting sin SMOTENC    0.9790
    NN sin SMOTENC                  0.9586
    RF con SMOTENC                  0.9517
    NN con SMOTENC                  0.8801
    SVM sin SMOTENC                 0.8019
    RF sin SMOTENC                  0.2946
    Tree con SMOTENC                0.0011
    Tree sin SMOTENC                0.0001
    
    Empatados con el mejor (10):
                                  f1_desercion  segundos_ajuste
    candidato                                                  
    GradientBoosting con SMOTENC        0.7925           3.6896
    XGBoost con SMOTENC                 0.7915           2.3919
    XGBoost sin SMOTENC                 0.7904           0.7680
    SVM con SMOTENC                     0.7826           3.8136
    GradientBoosting sin SMOTENC        0.7872           2.6292
    NN sin SMOTENC                      0.7835           5.7137
    RF con SMOTENC                      0.7823           7.7699
    NN con SMOTENC                      0.7769          33.2182
    SVM sin SMOTENC                     0.7779           1.2368
    RF sin SMOTENC                      0.7696           3.9998


### Segunda etapa: significancia con el Recall

    Friedman (Recall, 10 candidatos): estadístico = 66.65, p = 6.871e-11
    
    Valores p de Nemenyi (Recall) contra SVM con SMOTENC:
    NN con SMOTENC                  1.0000
    RF con SMOTENC                  0.9998
    GradientBoosting con SMOTENC    0.9958
    XGBoost con SMOTENC             0.9631
    XGBoost sin SMOTENC             0.0482
    NN sin SMOTENC                  0.0084
    GradientBoosting sin SMOTENC    0.0056
    SVM sin SMOTENC                 0.0006
    RF sin SMOTENC                  0.0000
    
    Pasan a la etapa de complejidad (5):
                                  recall_desercion  f1_desercion  segundos_ajuste
    candidato                                                                    
    SVM con SMOTENC                         0.7834        0.7826           3.8136
    NN con SMOTENC                          0.7815        0.7769          33.2182
    RF con SMOTENC                          0.7712        0.7823           7.7699
    GradientBoosting con SMOTENC            0.7666        0.7925           3.6896
    XGBoost con SMOTENC                     0.7628        0.7915           2.3919


### Tabla completa de resultados

Media ± desviación de las 7 métricas en los 10 pliegues de validación cruzada (solo con el 80 % de
entrenamiento), junto con el resultado de la prueba de significancia. Ordenada por F1 de deserción.

                                  posicion_promedio precision_desercion recall_desercion   f1_desercion precision_no_desercion recall_no_desercion f1_no_desercion        roc_auc  p_nemenyi_f1_vs_mejor  pasa_etapa_f1  p_nemenyi_recall_vs_mejor  pasa_etapa_recall  brecha_f1  segundos_ajuste
    GradientBoosting con SMOTENC               3.70       0.821 ± 0.038    0.767 ± 0.030  0.793 ± 0.029          0.894 ± 0.013       0.922 ± 0.019   0.908 ± 0.014  0.910 ± 0.016                    NaN           True                     0.9958               True      0.053             3.69
    XGBoost con SMOTENC                        3.65       0.823 ± 0.042    0.763 ± 0.026  0.792 ± 0.029          0.893 ± 0.012       0.923 ± 0.021   0.908 ± 0.014  0.910 ± 0.015                 1.0000           True                     0.9631               True      0.050             2.39
    XGBoost sin SMOTENC                        4.40       0.860 ± 0.032    0.732 ± 0.020  0.790 ± 0.020          0.883 ± 0.008       0.944 ± 0.015   0.912 ± 0.009  0.909 ± 0.015                 1.0000           True                     0.0482              False      0.083             0.77
    GradientBoosting sin SMOTENC               5.80       0.857 ± 0.034    0.728 ± 0.021  0.787 ± 0.022          0.882 ± 0.009       0.943 ± 0.015   0.911 ± 0.010  0.909 ± 0.016                 0.9790           True                     0.0056              False      0.061             2.63
    NN sin SMOTENC                             6.00       0.858 ± 0.033    0.722 ± 0.029  0.784 ± 0.025          0.879 ± 0.012       0.944 ± 0.014   0.910 ± 0.011  0.914 ± 0.014                 0.9586           True                     0.0084              False      0.016             5.71
    SVM con SMOTENC                            5.30       0.783 ± 0.028    0.783 ± 0.034  0.783 ± 0.025          0.899 ± 0.014       0.898 ± 0.017   0.898 ± 0.012  0.908 ± 0.015                 0.9979           True                        NaN               True      0.050             3.81
    RF con SMOTENC                             6.05       0.795 ± 0.050    0.771 ± 0.026  0.782 ± 0.033          0.895 ± 0.013       0.906 ± 0.027   0.900 ± 0.018  0.901 ± 0.017                 0.9517           True                     0.9998               True      0.064             7.77
    SVM sin SMOTENC                            6.65       0.861 ± 0.030    0.711 ± 0.034  0.778 ± 0.024          0.875 ± 0.013       0.946 ± 0.014   0.909 ± 0.009  0.910 ± 0.016                 0.8019           True                     0.0006              False      0.063             1.24
    NN con SMOTENC                             6.40       0.773 ± 0.051    0.782 ± 0.034  0.777 ± 0.039          0.897 ± 0.017       0.892 ± 0.029   0.895 ± 0.021  0.906 ± 0.017                 0.8801           True                     1.0000               True      0.053            33.22
    RF sin SMOTENC                             7.85       0.852 ± 0.035    0.702 ± 0.033  0.770 ± 0.028          0.872 ± 0.013       0.943 ± 0.014   0.906 ± 0.011  0.904 ± 0.018                 0.2946           True                     0.0000              False      0.225             4.00
    Tree con SMOTENC                          10.60       0.749 ± 0.032    0.746 ± 0.035  0.747 ± 0.029          0.882 ± 0.015       0.883 ± 0.018   0.882 ± 0.014  0.854 ± 0.023                 0.0011          False                        NaN              False     -0.002             0.99
    Tree sin SMOTENC                          11.60       0.806 ± 0.051    0.681 ± 0.034  0.737 ± 0.035          0.861 ± 0.014       0.922 ± 0.025   0.891 ± 0.017  0.875 ± 0.012                 0.0001          False                        NaN              False      0.020             0.14


# **5. SELECCIÓN DEL MODELO**

    Modelo elegido (F1 → Recall → complejidad): XGBoost con SMOTENC
    Con la regla original (F1 → complejidad): XGBoost sin SMOTENC
    Parámetros: {'learning_rate': 0.05, 'max_depth': 2, 'min_child_weight': 1, 'n_estimators': 800}
                              XGBoost con SMOTENC XGBoost sin SMOTENC
    posicion_promedio                        3.65                 4.4
    precision_desercion             0.823 ± 0.042       0.860 ± 0.032
    recall_desercion                0.763 ± 0.026       0.732 ± 0.020
    f1_desercion                    0.792 ± 0.029       0.790 ± 0.020
    precision_no_desercion          0.893 ± 0.012       0.883 ± 0.008
    recall_no_desercion             0.923 ± 0.021       0.944 ± 0.015
    f1_no_desercion                 0.908 ± 0.014       0.912 ± 0.009
    roc_auc                         0.910 ± 0.015       0.909 ± 0.015
    p_nemenyi_f1_vs_mejor                     1.0                 1.0
    pasa_etapa_f1                            True                True
    p_nemenyi_recall_vs_mejor              0.9631              0.0482
    pasa_etapa_recall                        True               False
    brecha_f1                                0.05               0.083
    segundos_ajuste                          2.39                0.77


**Selección del modelo:**

1. **F1:** la prueba de Friedman es significativa (χ²(11) = 51,94; p = 2,8 × 10⁻⁷), pero Nemenyi solo
   separa a los dos árboles del mejor candidato (Gradient Boosting con SMOTENC, F1 = 0,793). Los
   otros 10 quedan empatados (p ≥ 0,29).
2. **Recall:** entre esos 10, Friedman es significativa (χ²(9) = 66,65; p = 6,9 × 10⁻¹¹). Nemenyi deja
   empatados con el de mayor Recall (SVM con SMOTENC, 0,783) a los cinco candidatos con SMOTENC
   (p ≥ 0,96); los cinco sin SMOTENC quedan por debajo (p ≤ 0,048).
3. **Complejidad computacional:** entre esos cinco, XGBoost con SMOTENC es el más rápido
   (unos 2,4 segundos por ajuste en esta ejecución, frente a 3,7 a 33,2 de los demás).

Se elige **XGBoost con SMOTENC**: F1 de deserción 0,792 (la mejor posición promedio, 3,65),
Recall 0,763, Precision 0,823 y área ROC 0,910. Su brecha de sobreajuste (0,050) es la menor de los
cinco finalistas.

**Con la regla original** (F1 → complejidad) se elegía XGBoost sin SMOTENC (F1 0,790, Recall 0,732,
Precision 0,860). Los dos ordenan a los estudiantes igual de bien (área ROC 0,909 y 0,910); la
diferencia es el punto de corte. Además, XGBoost sin SMOTENC quedó fuera de la etapa de Recall por
muy poco (p = 0,048): la decisión es sensible al umbral de significancia.

**Implicaciones:**

- **Probabilidades infladas:** el modelo aprendió con un 50 % de desertores (SMOTENC) en lugar del
  32 % real, así que sus probabilidades exageran el riesgo. Sirve para ordenar a los estudiantes; por
  eso el despliegue muestra la lista ordenada y los factores de cada estudiante, sin porcentajes.
- **Estudiantes nuevos:** SMOTENC solo actúa al entrenar; al predecir, el pipeline no crea casos
  sintéticos.
- **Borde declarado:** eligió 800 árboles, el máximo de la rejilla ampliada.

**Lo que no se afirma:** su desempeño definitivo; estas métricas son de validación cruzada con el 80 %
de entrenamiento.

# 6. Modelo final (entrenado con el 80 %)

`GridSearchCV` reentrena la configuración ganadora con todo el conjunto de entrenamiento
(3.367 estudiantes). El 20 % de prueba no participa.




    Pipeline(steps=[('normalizacion',
                     ColumnTransformer(transformers=[('numericas', StandardScaler(),
                                                      ['Previous qualification '
                                                       '(grade)',
                                                       'Admission grade',
                                                       'Age at enrollment',
                                                       'Curricular units 1st sem '
                                                       '(credited)',
                                                       'Curricular units 1st sem '
                                                       '(enrolled)',
                                                       'Curricular units 1st sem '
                                                       '(evaluations)',
                                                       'Curricular units 1st sem '
                                                       '(approved)',
                                                       'Curricular units 1st sem '
                                                       '(grade)',
                                                       'Curri...
                                   feature_types=None, feature_weights=None,
                                   gamma=None, grow_policy=None,
                                   importance_type=None,
                                   interaction_constraints=None, learning_rate=0.05,
                                   max_bin=None, max_cat_threshold=None,
                                   max_cat_to_onehot=None, max_delta_step=None,
                                   max_depth=2, max_leaves=None, min_child_weight=1,
                                   missing=nan, monotone_constraints=None,
                                   multi_strategy=None, n_estimators=800, n_jobs=1,
                                   num_parallel_tree=None, ...))])



    Diagrama HTML del Pipeline omitido en esta exportación; parámetros del XGBClassifier con valor, tomados del diagrama: colsample_bytree=0.8, enable_categorical=True, eval_metric='logloss', learning_rate=0.05, max_depth=2, min_child_weight=1, missing=nan, n_estimators=800, n_jobs=1, random_state=42, subsample=0.8


    Guardado y verificado: data/06_models/experimento_c/modelo-cla.pkl


# 7. Resumen del modelo elegido

El modelo elegido, **XGBoost con SMOTENC** (800 árboles, profundidad 2, tasa de aprendizaje 0,05 y
peso mínimo por hoja de 1), obtuvo en la validación cruzada estratificada de 10 pliegues, sobre el
80 % de entrenamiento (3.367 estudiantes), un **F1 de deserción de 0,792 ± 0,029**, con **Precision de
0,823 ± 0,042**, **Recall de 0,763 ± 0,026** y **área ROC de 0,910 ± 0,015**. Es decir, detecta a unos 76
de cada 100 estudiantes que desertan, y de cada 100 que marca como riesgo, 82 efectivamente desertan.

Se eligió con una regla de tres etapas:

1. **F1:** la **prueba de Friedman** sobre el F1 de los 12 candidatos mostró diferencias significativas
   (χ²(11) = 51,94; p = 2,8 × 10⁻⁷), pero la **prueba de Nemenyi** solo separó a los dos árboles de
   decisión del mejor candidato. Los diez restantes quedaron empatados.
2. **Recall:** Friedman sobre el Recall de esos diez también fue significativa (χ²(9) = 66,65;
   p = 6,9 × 10⁻¹¹), y Nemenyi dejó empatados a los cinco candidatos con SMOTENC.
3. **Complejidad:** entre esos cinco, se eligió el de menor costo computacional (unos 2,4 segundos por ajuste en esta ejecución).

En cuanto al **sobreajuste**, el F1 pasa de 0,841 con los datos de entrenamiento a 0,792 en
validación, una **brecha de 0,050**, la menor de los cinco finalistas. Como aprendió con datos
balanceados, sus probabilidades de riesgo están infladas; por eso se usa para ordenar a los
estudiantes y no para reportar porcentajes.

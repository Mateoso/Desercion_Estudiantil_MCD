> Exportación sin código del notebook [`notebooks/5-models/experimento_c_uci/c_1_clasificacion_target_original.ipynb`](../../notebooks/5-models/experimento_c_uci/c_1_clasificacion_target_original.ipynb). Ejecutado el 3 de diciembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# Experimento C · Clasificación con la variable objetivo original

**Tesis:** Predicción del abandono académico con inteligencia artificial explicable
**Dataset:** Predict Students' Dropout and Academic Success — UCI ML Repository
**Autor:** Mateo Soto
**Issue:** #99 · **Plan:** `claude/plan_experimento_c.md` (proyecto de la tesis)

### Origen

Este notebook sigue el **notebook guía de la directora** (2 de diciembre de 2026): mismos pasos,
misma lógica y mismo orden. El cambio pedido es la entrada: los **datos limpios** del repositorio
en lugar de los crudos.

### Decisiones de diseño

| Cambio | Por qué |
|---|---|
| Entrada: `02_intermediate/uci_dropout_typed.parquet`, sin el programa 171 | Datos limpios (error de registro; evidencia en `docs/decisiones_diseno_experimento_c.md`) |
| Se restituye el código 34 («Unknown») en el nivel educativo de los padres y se quitan las 2 banderas | La limpieza lo había convertido en vacío; así la entrada equivale a la de la guía |
| `Daytime/evening attendance` sin tabulador final | El archivo limpio ya corrigió el nombre |
| `import pickle` y todos los imports en la primera celda | Sin `pickle` la última celda falla; reglas del repositorio |
| Red neuronal sin `momentum` y con más iteraciones | `momentum` no tiene efecto con el optimizador `adam`; con 500 iteraciones no convergía |
| SVM sin `class_weight="balanced"` | Para que «sin SMOTENC» signifique lo mismo en los 6 algoritmos |
| Rejillas de hiperparámetros ampliadas | Las de la guía son valores típicos; se busca un mejor desempeño |
| Categorías con menos de 30 estudiantes agrupadas en una sola columna (`min_frequency=30` en el one-hot) | Con los códigos originales llegaban 237 columnas al modelo; quedan 108 (sin balanceo) y 111 (con balanceo). Aprobado por la directora. El origen del mínimo de 30 está en `docs/decisiones_diseno_experimento_c.md` |
| Prueba de significancia implementada (Friedman y Nemenyi) | En la guía solo estaba descrita |
| Aserciones de conteos en cada paso | Trazabilidad |
| Regla de selección de tres etapas: F1 → Recall → complejidad computacional | Definida con la directora el 3 de diciembre de 2026, para priorizar la detección de desertores. La guía decía F1 → complejidad; ese resultado se conserva en la sección 5 |

**Variable objetivo:** binaria, como en la guía: Dropout = 1; Enrolled y Graduate = 0. Describe la
situación del estudiante **al terminar la duración normal del programa** (Realinho et al., 2022).

**Momento de predicción:** cierre del primer semestre (se usan las variables del primer semestre).

**Conjunto de prueba (20 %):** no se usa para elegir el modelo ni para evaluarlo en este notebook; se
guarda para la predicción en el despliegue (decisión de la directora, 3 de diciembre de 2026). Las
métricas reportadas son de validación cruzada con el 80 % de entrenamiento.

**Variables financieras:** se mantienen (`Debtor`, `Tuition fees up to date` y `Scholarship holder`)
por decisión de la directora (3 de diciembre de 2026): no hay confirmación de los autores ni
argumentos suficientes para excluirlas. Por la misma decisión, no se hace la sensibilidad sin ellas.
**Limitación:** el conjunto de datos no documenta en qué momento se registraron estas variables; si
fue al cierre del historial del estudiante, el desempeño en la práctica podría ser menor.

### Validación cruzada para clasificación (texto de la guía)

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
comprueban con aserciones en cada paso. Los valores de la guía (semilla 42, 20 % de prueba, 10 pliegues) se dejan escritos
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
señal en dos banderas. Aquí se restituye el código, para que la entrada sea igual a la de la guía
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




<body><div id="sk-container-id-1" tabindex="0" class="sk-top-container sk-global"><div class="sk-text-repr-fallback"><pre>Pipeline(steps=[(&#x27;normalizacion&#x27;,
                 ColumnTransformer(transformers=[(&#x27;numericas&#x27;, StandardScaler(),
                                                  [&#x27;Previous qualification &#x27;
                                                   &#x27;(grade)&#x27;,
                                                   &#x27;Admission grade&#x27;,
                                                   &#x27;Age at enrollment&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(credited)&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(enrolled)&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(evaluations)&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(approved)&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(grade)&#x27;,
                                                   &#x27;Curri...
                                                   &#x27;(grade)&#x27;,
                                                   &#x27;Admission grade&#x27;,
                                                   &#x27;Age at enrollment&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(credited)&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(enrolled)&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(evaluations)&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(approved)&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(grade)&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(without evaluations)&#x27;,
                                                   &#x27;Unemployment rate&#x27;,
                                                   &#x27;Inflation rate&#x27;, &#x27;GDP&#x27;])],
                                   verbose_feature_names_out=False))])</pre><b>In a Jupyter environment, please rerun this cell to show the HTML representation or trust the notebook. <br />On GitHub, the HTML representation is unable to render, please try loading this page with nbviewer.org.</b></div><div class="sk-container" hidden><div class="sk-item sk-dashed-wrapped"><div class="sk-label-container"><div class="sk-label  sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-1" type="checkbox" ><label for="sk-estimator-id-1" class="sk-toggleable__label  sk-toggleable__label-arrow"><div><div>Pipeline</div></div><div><span class="sk-estimator-doc-link ">i<span>Not fitted</span></span></div></label><div class="sk-toggleable__content " data-param-prefix="">
        <div class="estimator-table">
            <details>
                <summary>Parameters</summary>
                <table class="parameters-table">
                  <tbody>

        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy steps to clipboard"
                 onclick="copyToClipboard('steps',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">steps</td>
            <td class="value">[(&#x27;normalizacion&#x27;, ...), (&#x27;balanceo&#x27;, ...), ...]</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy transform_input to clipboard"
                 onclick="copyToClipboard('transform_input',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">transform_input</td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy memory to clipboard"
                 onclick="copyToClipboard('memory',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">memory</td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy verbose to clipboard"
                 onclick="copyToClipboard('verbose',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">verbose</td>
            <td class="value">False</td>
        </tr>

                  </tbody>
                </table>
            </details>
        </div>
    </div></div></div><div class="sk-serial"><div class="sk-item sk-dashed-wrapped"><div class="sk-label-container"><div class="sk-label  sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-2" type="checkbox" ><label for="sk-estimator-id-2" class="sk-toggleable__label  sk-toggleable__label-arrow"><div><div>normalizacion: ColumnTransformer</div></div><div><a class="sk-estimator-doc-link " rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html">?<span>Documentation for normalizacion: ColumnTransformer</span></a></div></label><div class="sk-toggleable__content " data-param-prefix="normalizacion__">
        <div class="estimator-table">
            <details>
                <summary>Parameters</summary>
                <table class="parameters-table">
                  <tbody>

        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy transformers to clipboard"
                 onclick="copyToClipboard('transformers',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-transformers;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=transformers,-list%20of%20tuples">
            transformers
            <span class="param-doc-description"
            style="position-anchor: --doc-link-transformers;">
            transformers: list of tuples<br><br>List of (name, transformer, columns) tuples specifying the<br>transformer objects to be applied to subsets of the data.<br><br>name : str<br>    Like in Pipeline and FeatureUnion, this allows the transformer and<br>    its parameters to be set using ``set_params`` and searched in grid<br>    search.<br>transformer : {&#x27;drop&#x27;, &#x27;passthrough&#x27;} or estimator<br>    Estimator must support :term:`fit` and :term:`transform`.<br>    Special-cased strings &#x27;drop&#x27; and &#x27;passthrough&#x27; are accepted as<br>    well, to indicate to drop the columns or to pass them through<br>    untransformed, respectively.<br>columns :  str, array-like of str, int, array-like of int,                 array-like of bool, slice or callable<br>    Indexes the data on its second axis. Integers are interpreted as<br>    positional columns, while strings can reference DataFrame columns<br>    by name.  A scalar string or int should be used where<br>    ``transformer`` expects X to be a 1d array-like (vector),<br>    otherwise a 2d array will be passed to the transformer.<br>    A callable is passed the input data `X` and can return any of the<br>    above. To select multiple columns by name or dtype, you can use<br>    :obj:`make_column_selector`.</span>
        </a>
    </td>
            <td class="value">[(&#x27;numericas&#x27;, ...), (&#x27;categoricas&#x27;, ...)]</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy verbose_feature_names_out to clipboard"
                 onclick="copyToClipboard('verbose_feature_names_out',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-verbose_feature_names_out;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=verbose_feature_names_out,-bool%2C%20str%20or%20Callable%5B%5Bstr%2C%20str%5D%2C%20str%5D%2C%20default%3DTrue">
            verbose_feature_names_out
            <span class="param-doc-description"
            style="position-anchor: --doc-link-verbose_feature_names_out;">
            verbose_feature_names_out: bool, str or Callable[[str, str], str], default=True<br><br>- If True, :meth:`ColumnTransformer.get_feature_names_out` will prefix<br>  all feature names with the name of the transformer that generated that<br>  feature. It is equivalent to setting<br>  `verbose_feature_names_out=&quot;{transformer_name}__{feature_name}&quot;`.<br>- If False, :meth:`ColumnTransformer.get_feature_names_out` will not<br>  prefix any feature names and will error if feature names are not<br>  unique.<br>- If ``Callable[[str, str], str]``,<br>  :meth:`ColumnTransformer.get_feature_names_out` will rename all the features<br>  using the name of the transformer. The first argument of the callable is the<br>  transformer name and the second argument is the feature name. The returned<br>  string will be the new feature name.<br>- If ``str``, it must be a string ready for formatting. The given string will<br>  be formatted using two field names: ``transformer_name`` and ``feature_name``.<br>  e.g. ``&quot;{feature_name}__{transformer_name}&quot;``. See :meth:`str.format` method<br>  from the standard library for more info.<br><br>.. versionadded:: 1.0<br><br>.. versionchanged:: 1.6<br>    `verbose_feature_names_out` can be a callable or a string to be formatted.</span>
        </a>
    </td>
            <td class="value">False</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy remainder to clipboard"
                 onclick="copyToClipboard('remainder',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-remainder;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=remainder,-%7B%27drop%27%2C%20%27passthrough%27%7D%20or%20estimator%2C%20default%3D%27drop%27">
            remainder
            <span class="param-doc-description"
            style="position-anchor: --doc-link-remainder;">
            remainder: {&#x27;drop&#x27;, &#x27;passthrough&#x27;} or estimator, default=&#x27;drop&#x27;<br><br>By default, only the specified columns in `transformers` are<br>transformed and combined in the output, and the non-specified<br>columns are dropped. (default of ``&#x27;drop&#x27;``).<br>By specifying ``remainder=&#x27;passthrough&#x27;``, all remaining columns that<br>were not specified in `transformers`, but present in the data passed<br>to `fit` will be automatically passed through. This subset of columns<br>is concatenated with the output of the transformers. For dataframes,<br>extra columns not seen during `fit` will be excluded from the output<br>of `transform`.<br>By setting ``remainder`` to be an estimator, the remaining<br>non-specified columns will use the ``remainder`` estimator. The<br>estimator must support :term:`fit` and :term:`transform`.<br>Note that using this feature requires that the DataFrame columns<br>input at :term:`fit` and :term:`transform` have identical order.</span>
        </a>
    </td>
            <td class="value">&#x27;drop&#x27;</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy sparse_threshold to clipboard"
                 onclick="copyToClipboard('sparse_threshold',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-sparse_threshold;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=sparse_threshold,-float%2C%20default%3D0.3">
            sparse_threshold
            <span class="param-doc-description"
            style="position-anchor: --doc-link-sparse_threshold;">
            sparse_threshold: float, default=0.3<br><br>If the output of the different transformers contains sparse matrices,<br>these will be stacked as a sparse matrix if the overall density is<br>lower than this value. Use ``sparse_threshold=0`` to always return<br>dense.  When the transformed output consists of all dense data, the<br>stacked result will be dense, and this keyword will be ignored.</span>
        </a>
    </td>
            <td class="value">0.3</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy n_jobs to clipboard"
                 onclick="copyToClipboard('n_jobs',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-n_jobs;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=n_jobs,-int%2C%20default%3DNone">
            n_jobs
            <span class="param-doc-description"
            style="position-anchor: --doc-link-n_jobs;">
            n_jobs: int, default=None<br><br>Number of jobs to run in parallel.<br>``None`` means 1 unless in a :obj:`joblib.parallel_backend` context.<br>``-1`` means using all processors. See :term:`Glossary &lt;n_jobs&gt;`<br>for more details.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy transformer_weights to clipboard"
                 onclick="copyToClipboard('transformer_weights',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-transformer_weights;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=transformer_weights,-dict%2C%20default%3DNone">
            transformer_weights
            <span class="param-doc-description"
            style="position-anchor: --doc-link-transformer_weights;">
            transformer_weights: dict, default=None<br><br>Multiplicative weights for features per transformer. The output of the<br>transformer is multiplied by these weights. Keys are transformer names,<br>values the weights.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy verbose to clipboard"
                 onclick="copyToClipboard('verbose',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-verbose;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=verbose,-bool%2C%20default%3DFalse">
            verbose
            <span class="param-doc-description"
            style="position-anchor: --doc-link-verbose;">
            verbose: bool, default=False<br><br>If True, the time elapsed while fitting each transformer will be<br>printed as it is completed.</span>
        </a>
    </td>
            <td class="value">False</td>
        </tr>

                  </tbody>
                </table>
            </details>
        </div>
    </div></div></div><div class="sk-parallel"><div class="sk-parallel-item"><div class="sk-item"><div class="sk-label-container"><div class="sk-label  sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-3" type="checkbox" ><label for="sk-estimator-id-3" class="sk-toggleable__label  sk-toggleable__label-arrow"><div><div>numericas</div></div></label><div class="sk-toggleable__content " data-param-prefix="normalizacion__numericas__"><pre>[&#x27;Previous qualification (grade)&#x27;, &#x27;Admission grade&#x27;, &#x27;Age at enrollment&#x27;, &#x27;Curricular units 1st sem (credited)&#x27;, &#x27;Curricular units 1st sem (enrolled)&#x27;, &#x27;Curricular units 1st sem (evaluations)&#x27;, &#x27;Curricular units 1st sem (approved)&#x27;, &#x27;Curricular units 1st sem (grade)&#x27;, &#x27;Curricular units 1st sem (without evaluations)&#x27;, &#x27;Unemployment rate&#x27;, &#x27;Inflation rate&#x27;, &#x27;GDP&#x27;]</pre></div></div></div><div class="sk-serial"><div class="sk-item"><div class="sk-estimator  sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-4" type="checkbox" ><label for="sk-estimator-id-4" class="sk-toggleable__label  sk-toggleable__label-arrow"><div><div>StandardScaler</div></div><div><a class="sk-estimator-doc-link " rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.StandardScaler.html">?<span>Documentation for StandardScaler</span></a></div></label><div class="sk-toggleable__content " data-param-prefix="normalizacion__numericas__">
        <div class="estimator-table">
            <details>
                <summary>Parameters</summary>
                <table class="parameters-table">
                  <tbody>

        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy copy to clipboard"
                 onclick="copyToClipboard('copy',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-copy;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.StandardScaler.html#:~:text=copy,-bool%2C%20default%3DTrue">
            copy
            <span class="param-doc-description"
            style="position-anchor: --doc-link-copy;">
            copy: bool, default=True<br><br>If False, try to avoid a copy and do inplace scaling instead.<br>This is not guaranteed to always work inplace; e.g. if the data is<br>not a NumPy array or scipy.sparse CSR matrix, a copy may still be<br>returned.</span>
        </a>
    </td>
            <td class="value">True</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy with_mean to clipboard"
                 onclick="copyToClipboard('with_mean',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-with_mean;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.StandardScaler.html#:~:text=with_mean,-bool%2C%20default%3DTrue">
            with_mean
            <span class="param-doc-description"
            style="position-anchor: --doc-link-with_mean;">
            with_mean: bool, default=True<br><br>If True, center the data before scaling.<br>This does not work (and will raise an exception) when attempted on<br>sparse matrices, because centering them entails building a dense<br>matrix which in common use cases is likely to be too large to fit in<br>memory.</span>
        </a>
    </td>
            <td class="value">True</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy with_std to clipboard"
                 onclick="copyToClipboard('with_std',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-with_std;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.StandardScaler.html#:~:text=with_std,-bool%2C%20default%3DTrue">
            with_std
            <span class="param-doc-description"
            style="position-anchor: --doc-link-with_std;">
            with_std: bool, default=True<br><br>If True, scale the data to unit variance (or equivalently,<br>unit standard deviation).</span>
        </a>
    </td>
            <td class="value">True</td>
        </tr>

                  </tbody>
                </table>
            </details>
        </div>
    </div></div></div></div></div></div><div class="sk-parallel-item"><div class="sk-item"><div class="sk-label-container"><div class="sk-label  sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-5" type="checkbox" ><label for="sk-estimator-id-5" class="sk-toggleable__label  sk-toggleable__label-arrow"><div><div>categoricas</div></div></label><div class="sk-toggleable__content " data-param-prefix="normalizacion__categoricas__"><pre>[&#x27;Marital status&#x27;, &#x27;Application mode&#x27;, &#x27;Application order&#x27;, &#x27;Course&#x27;, &#x27;Daytime/evening attendance&#x27;, &#x27;Previous qualification&#x27;, &#x27;Nacionality&#x27;, &quot;Mother&#x27;s qualification&quot;, &quot;Father&#x27;s qualification&quot;, &quot;Mother&#x27;s occupation&quot;, &quot;Father&#x27;s occupation&quot;, &#x27;Displaced&#x27;, &#x27;Educational special needs&#x27;, &#x27;Debtor&#x27;, &#x27;Tuition fees up to date&#x27;, &#x27;Gender&#x27;, &#x27;Scholarship holder&#x27;, &#x27;International&#x27;]</pre></div></div></div><div class="sk-serial"><div class="sk-item"><div class="sk-estimator  sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-6" type="checkbox" ><label for="sk-estimator-id-6" class="sk-toggleable__label  "><div><div>passthrough</div></div></label><div class="sk-toggleable__content " data-param-prefix="normalizacion__categoricas__"><pre></pre></div></div></div></div></div></div></div></div><div class="sk-item"><div class="sk-estimator  sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-7" type="checkbox" ><label for="sk-estimator-id-7" class="sk-toggleable__label  sk-toggleable__label-arrow"><div><div>SMOTENC</div></div></label><div class="sk-toggleable__content " data-param-prefix="balanceo__">
        <div class="estimator-table">
            <details>
                <summary>Parameters</summary>
                <table class="parameters-table">
                  <tbody>

        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy categorical_features to clipboard"
                 onclick="copyToClipboard('categorical_features',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">categorical_features</td>
            <td class="value">[&#x27;Marital status&#x27;, &#x27;Application mode&#x27;, ...]</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy random_state to clipboard"
                 onclick="copyToClipboard('random_state',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">random_state</td>
            <td class="value">42</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy categorical_encoder to clipboard"
                 onclick="copyToClipboard('categorical_encoder',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">categorical_encoder</td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy sampling_strategy to clipboard"
                 onclick="copyToClipboard('sampling_strategy',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">sampling_strategy</td>
            <td class="value">&#x27;auto&#x27;</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy k_neighbors to clipboard"
                 onclick="copyToClipboard('k_neighbors',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">k_neighbors</td>
            <td class="value">5</td>
        </tr>

                  </tbody>
                </table>
            </details>
        </div>
    </div></div></div><div class="sk-item sk-dashed-wrapped"><div class="sk-label-container"><div class="sk-label  sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-8" type="checkbox" ><label for="sk-estimator-id-8" class="sk-toggleable__label  sk-toggleable__label-arrow"><div><div>dummies: ColumnTransformer</div></div><div><a class="sk-estimator-doc-link " rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html">?<span>Documentation for dummies: ColumnTransformer</span></a></div></label><div class="sk-toggleable__content " data-param-prefix="dummies__">
        <div class="estimator-table">
            <details>
                <summary>Parameters</summary>
                <table class="parameters-table">
                  <tbody>

        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy transformers to clipboard"
                 onclick="copyToClipboard('transformers',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-transformers;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=transformers,-list%20of%20tuples">
            transformers
            <span class="param-doc-description"
            style="position-anchor: --doc-link-transformers;">
            transformers: list of tuples<br><br>List of (name, transformer, columns) tuples specifying the<br>transformer objects to be applied to subsets of the data.<br><br>name : str<br>    Like in Pipeline and FeatureUnion, this allows the transformer and<br>    its parameters to be set using ``set_params`` and searched in grid<br>    search.<br>transformer : {&#x27;drop&#x27;, &#x27;passthrough&#x27;} or estimator<br>    Estimator must support :term:`fit` and :term:`transform`.<br>    Special-cased strings &#x27;drop&#x27; and &#x27;passthrough&#x27; are accepted as<br>    well, to indicate to drop the columns or to pass them through<br>    untransformed, respectively.<br>columns :  str, array-like of str, int, array-like of int,                 array-like of bool, slice or callable<br>    Indexes the data on its second axis. Integers are interpreted as<br>    positional columns, while strings can reference DataFrame columns<br>    by name.  A scalar string or int should be used where<br>    ``transformer`` expects X to be a 1d array-like (vector),<br>    otherwise a 2d array will be passed to the transformer.<br>    A callable is passed the input data `X` and can return any of the<br>    above. To select multiple columns by name or dtype, you can use<br>    :obj:`make_column_selector`.</span>
        </a>
    </td>
            <td class="value">[(&#x27;categoricas&#x27;, ...), (&#x27;numericas&#x27;, ...)]</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy verbose_feature_names_out to clipboard"
                 onclick="copyToClipboard('verbose_feature_names_out',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-verbose_feature_names_out;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=verbose_feature_names_out,-bool%2C%20str%20or%20Callable%5B%5Bstr%2C%20str%5D%2C%20str%5D%2C%20default%3DTrue">
            verbose_feature_names_out
            <span class="param-doc-description"
            style="position-anchor: --doc-link-verbose_feature_names_out;">
            verbose_feature_names_out: bool, str or Callable[[str, str], str], default=True<br><br>- If True, :meth:`ColumnTransformer.get_feature_names_out` will prefix<br>  all feature names with the name of the transformer that generated that<br>  feature. It is equivalent to setting<br>  `verbose_feature_names_out=&quot;{transformer_name}__{feature_name}&quot;`.<br>- If False, :meth:`ColumnTransformer.get_feature_names_out` will not<br>  prefix any feature names and will error if feature names are not<br>  unique.<br>- If ``Callable[[str, str], str]``,<br>  :meth:`ColumnTransformer.get_feature_names_out` will rename all the features<br>  using the name of the transformer. The first argument of the callable is the<br>  transformer name and the second argument is the feature name. The returned<br>  string will be the new feature name.<br>- If ``str``, it must be a string ready for formatting. The given string will<br>  be formatted using two field names: ``transformer_name`` and ``feature_name``.<br>  e.g. ``&quot;{feature_name}__{transformer_name}&quot;``. See :meth:`str.format` method<br>  from the standard library for more info.<br><br>.. versionadded:: 1.0<br><br>.. versionchanged:: 1.6<br>    `verbose_feature_names_out` can be a callable or a string to be formatted.</span>
        </a>
    </td>
            <td class="value">False</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy remainder to clipboard"
                 onclick="copyToClipboard('remainder',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-remainder;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=remainder,-%7B%27drop%27%2C%20%27passthrough%27%7D%20or%20estimator%2C%20default%3D%27drop%27">
            remainder
            <span class="param-doc-description"
            style="position-anchor: --doc-link-remainder;">
            remainder: {&#x27;drop&#x27;, &#x27;passthrough&#x27;} or estimator, default=&#x27;drop&#x27;<br><br>By default, only the specified columns in `transformers` are<br>transformed and combined in the output, and the non-specified<br>columns are dropped. (default of ``&#x27;drop&#x27;``).<br>By specifying ``remainder=&#x27;passthrough&#x27;``, all remaining columns that<br>were not specified in `transformers`, but present in the data passed<br>to `fit` will be automatically passed through. This subset of columns<br>is concatenated with the output of the transformers. For dataframes,<br>extra columns not seen during `fit` will be excluded from the output<br>of `transform`.<br>By setting ``remainder`` to be an estimator, the remaining<br>non-specified columns will use the ``remainder`` estimator. The<br>estimator must support :term:`fit` and :term:`transform`.<br>Note that using this feature requires that the DataFrame columns<br>input at :term:`fit` and :term:`transform` have identical order.</span>
        </a>
    </td>
            <td class="value">&#x27;drop&#x27;</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy sparse_threshold to clipboard"
                 onclick="copyToClipboard('sparse_threshold',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-sparse_threshold;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=sparse_threshold,-float%2C%20default%3D0.3">
            sparse_threshold
            <span class="param-doc-description"
            style="position-anchor: --doc-link-sparse_threshold;">
            sparse_threshold: float, default=0.3<br><br>If the output of the different transformers contains sparse matrices,<br>these will be stacked as a sparse matrix if the overall density is<br>lower than this value. Use ``sparse_threshold=0`` to always return<br>dense.  When the transformed output consists of all dense data, the<br>stacked result will be dense, and this keyword will be ignored.</span>
        </a>
    </td>
            <td class="value">0.3</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy n_jobs to clipboard"
                 onclick="copyToClipboard('n_jobs',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-n_jobs;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=n_jobs,-int%2C%20default%3DNone">
            n_jobs
            <span class="param-doc-description"
            style="position-anchor: --doc-link-n_jobs;">
            n_jobs: int, default=None<br><br>Number of jobs to run in parallel.<br>``None`` means 1 unless in a :obj:`joblib.parallel_backend` context.<br>``-1`` means using all processors. See :term:`Glossary &lt;n_jobs&gt;`<br>for more details.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy transformer_weights to clipboard"
                 onclick="copyToClipboard('transformer_weights',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-transformer_weights;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=transformer_weights,-dict%2C%20default%3DNone">
            transformer_weights
            <span class="param-doc-description"
            style="position-anchor: --doc-link-transformer_weights;">
            transformer_weights: dict, default=None<br><br>Multiplicative weights for features per transformer. The output of the<br>transformer is multiplied by these weights. Keys are transformer names,<br>values the weights.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy verbose to clipboard"
                 onclick="copyToClipboard('verbose',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-verbose;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=verbose,-bool%2C%20default%3DFalse">
            verbose
            <span class="param-doc-description"
            style="position-anchor: --doc-link-verbose;">
            verbose: bool, default=False<br><br>If True, the time elapsed while fitting each transformer will be<br>printed as it is completed.</span>
        </a>
    </td>
            <td class="value">False</td>
        </tr>

                  </tbody>
                </table>
            </details>
        </div>
    </div></div></div><div class="sk-parallel"><div class="sk-parallel-item"><div class="sk-item"><div class="sk-label-container"><div class="sk-label  sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-9" type="checkbox" ><label for="sk-estimator-id-9" class="sk-toggleable__label  sk-toggleable__label-arrow"><div><div>categoricas</div></div></label><div class="sk-toggleable__content " data-param-prefix="dummies__categoricas__"><pre>[&#x27;Marital status&#x27;, &#x27;Application mode&#x27;, &#x27;Application order&#x27;, &#x27;Course&#x27;, &#x27;Daytime/evening attendance&#x27;, &#x27;Previous qualification&#x27;, &#x27;Nacionality&#x27;, &quot;Mother&#x27;s qualification&quot;, &quot;Father&#x27;s qualification&quot;, &quot;Mother&#x27;s occupation&quot;, &quot;Father&#x27;s occupation&quot;, &#x27;Displaced&#x27;, &#x27;Educational special needs&#x27;, &#x27;Debtor&#x27;, &#x27;Tuition fees up to date&#x27;, &#x27;Gender&#x27;, &#x27;Scholarship holder&#x27;, &#x27;International&#x27;]</pre></div></div></div><div class="sk-serial"><div class="sk-item"><div class="sk-estimator  sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-10" type="checkbox" ><label for="sk-estimator-id-10" class="sk-toggleable__label  sk-toggleable__label-arrow"><div><div>OneHotEncoder</div></div><div><a class="sk-estimator-doc-link " rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html">?<span>Documentation for OneHotEncoder</span></a></div></label><div class="sk-toggleable__content " data-param-prefix="dummies__categoricas__">
        <div class="estimator-table">
            <details>
                <summary>Parameters</summary>
                <table class="parameters-table">
                  <tbody>

        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy drop to clipboard"
                 onclick="copyToClipboard('drop',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-drop;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=drop,-%7B%27first%27%2C%20%27if_binary%27%7D%20or%20an%20array-like%20of%20shape%20%28n_features%2C%29%2C%20%20%20%20%20%20%20%20%20%20%20%20%20default%3DNone">
            drop
            <span class="param-doc-description"
            style="position-anchor: --doc-link-drop;">
            drop: {&#x27;first&#x27;, &#x27;if_binary&#x27;} or an array-like of shape (n_features,),             default=None<br><br>Specifies a methodology to use to drop one of the categories per<br>feature. This is useful in situations where perfectly collinear<br>features cause problems, such as when feeding the resulting data<br>into an unregularized linear regression model.<br><br>However, dropping one category breaks the symmetry of the original<br>representation and can therefore induce a bias in downstream models,<br>for instance for penalized linear classification or regression models.<br><br>- None : retain all features (the default).<br>- &#x27;first&#x27; : drop the first category in each feature. If only one<br>  category is present, the feature will be dropped entirely.<br>- &#x27;if_binary&#x27; : drop the first category in each feature with two<br>  categories. Features with 1 or more than 2 categories are<br>  left intact.<br>- array : ``drop[i]`` is the category in feature ``X[:, i]`` that<br>  should be dropped.<br><br>When `max_categories` or `min_frequency` is configured to group<br>infrequent categories, the dropping behavior is handled after the<br>grouping.<br><br>.. versionadded:: 0.21<br>   The parameter `drop` was added in 0.21.<br><br>.. versionchanged:: 0.23<br>   The option `drop=&#x27;if_binary&#x27;` was added in 0.23.<br><br>.. versionchanged:: 1.1<br>    Support for dropping infrequent categories.</span>
        </a>
    </td>
            <td class="value">&#x27;if_binary&#x27;</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy sparse_output to clipboard"
                 onclick="copyToClipboard('sparse_output',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-sparse_output;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=sparse_output,-bool%2C%20default%3DTrue">
            sparse_output
            <span class="param-doc-description"
            style="position-anchor: --doc-link-sparse_output;">
            sparse_output: bool, default=True<br><br>When ``True``, it returns a SciPy sparse matrix/array<br>in &quot;Compressed Sparse Row&quot; (CSR) format.<br><br>.. versionadded:: 1.2<br>   `sparse` was renamed to `sparse_output`</span>
        </a>
    </td>
            <td class="value">False</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy handle_unknown to clipboard"
                 onclick="copyToClipboard('handle_unknown',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-handle_unknown;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=handle_unknown,-%7B%27error%27%2C%20%27ignore%27%2C%20%27infrequent_if_exist%27%2C%20%27warn%27%7D%2C%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20default%3D%27error%27">
            handle_unknown
            <span class="param-doc-description"
            style="position-anchor: --doc-link-handle_unknown;">
            handle_unknown: {&#x27;error&#x27;, &#x27;ignore&#x27;, &#x27;infrequent_if_exist&#x27;, &#x27;warn&#x27;},                      default=&#x27;error&#x27;<br><br>Specifies the way unknown categories are handled during :meth:`transform`.<br><br>- &#x27;error&#x27; : Raise an error if an unknown category is present during transform.<br>- &#x27;ignore&#x27; : When an unknown category is encountered during<br>  transform, the resulting one-hot encoded columns for this feature<br>  will be all zeros. In the inverse transform, an unknown category<br>  will be denoted as None.<br>- &#x27;infrequent_if_exist&#x27; : When an unknown category is encountered<br>  during transform, the resulting one-hot encoded columns for this<br>  feature will map to the infrequent category if it exists. The<br>  infrequent category will be mapped to the last position in the<br>  encoding. During inverse transform, an unknown category will be<br>  mapped to the category denoted `&#x27;infrequent&#x27;` if it exists. If the<br>  `&#x27;infrequent&#x27;` category does not exist, then :meth:`transform` and<br>  :meth:`inverse_transform` will handle an unknown category as with<br>  `handle_unknown=&#x27;ignore&#x27;`. Infrequent categories exist based on<br>  `min_frequency` and `max_categories`. Read more in the<br>  :ref:`User Guide &lt;encoder_infrequent_categories&gt;`.<br>- &#x27;warn&#x27; : When an unknown category is encountered during transform<br>  a warning is issued, and the encoding then proceeds as described for<br>  `handle_unknown=&quot;infrequent_if_exist&quot;`.<br><br>.. versionchanged:: 1.1<br>    `&#x27;infrequent_if_exist&#x27;` was added to automatically handle unknown<br>    categories and infrequent categories.<br><br>.. versionadded:: 1.6<br>   The option `&quot;warn&quot;` was added in 1.6.</span>
        </a>
    </td>
            <td class="value">&#x27;infrequent_if_exist&#x27;</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy min_frequency to clipboard"
                 onclick="copyToClipboard('min_frequency',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-min_frequency;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=min_frequency,-int%20or%20float%2C%20default%3DNone">
            min_frequency
            <span class="param-doc-description"
            style="position-anchor: --doc-link-min_frequency;">
            min_frequency: int or float, default=None<br><br>Specifies the minimum frequency below which a category will be<br>considered infrequent.<br><br>- If `int`, categories with a smaller cardinality will be considered<br>  infrequent.<br><br>- If `float`, categories with a smaller cardinality than<br>  `min_frequency * n_samples`  will be considered infrequent.<br><br>.. versionadded:: 1.1<br>    Read more in the :ref:`User Guide &lt;encoder_infrequent_categories&gt;`.</span>
        </a>
    </td>
            <td class="value">30</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy categories to clipboard"
                 onclick="copyToClipboard('categories',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-categories;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=categories,-%27auto%27%20or%20a%20list%20of%20array-like%2C%20default%3D%27auto%27">
            categories
            <span class="param-doc-description"
            style="position-anchor: --doc-link-categories;">
            categories: &#x27;auto&#x27; or a list of array-like, default=&#x27;auto&#x27;<br><br>Categories (unique values) per feature:<br><br>- &#x27;auto&#x27; : Determine categories automatically from the training data.<br>- list : ``categories[i]`` holds the categories expected in the ith<br>  column. The passed categories should not mix strings and numeric<br>  values within a single feature, and should be sorted in case of<br>  numeric values.<br><br>The used categories can be found in the ``categories_`` attribute.<br><br>.. versionadded:: 0.20</span>
        </a>
    </td>
            <td class="value">&#x27;auto&#x27;</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy dtype to clipboard"
                 onclick="copyToClipboard('dtype',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-dtype;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=dtype,-number%20type%2C%20default%3Dnp.float64">
            dtype
            <span class="param-doc-description"
            style="position-anchor: --doc-link-dtype;">
            dtype: number type, default=np.float64<br><br>Desired dtype of output.</span>
        </a>
    </td>
            <td class="value">&lt;class &#x27;numpy.float64&#x27;&gt;</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy max_categories to clipboard"
                 onclick="copyToClipboard('max_categories',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-max_categories;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=max_categories,-int%2C%20default%3DNone">
            max_categories
            <span class="param-doc-description"
            style="position-anchor: --doc-link-max_categories;">
            max_categories: int, default=None<br><br>Specifies an upper limit to the number of output features for each input<br>feature when considering infrequent categories. If there are infrequent<br>categories, `max_categories` includes the category representing the<br>infrequent categories along with the frequent categories. If `None`,<br>there is no limit to the number of output features.<br><br>.. versionadded:: 1.1<br>    Read more in the :ref:`User Guide &lt;encoder_infrequent_categories&gt;`.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy feature_name_combiner to clipboard"
                 onclick="copyToClipboard('feature_name_combiner',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-feature_name_combiner;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=feature_name_combiner,-%22concat%22%20or%20callable%2C%20default%3D%22concat%22">
            feature_name_combiner
            <span class="param-doc-description"
            style="position-anchor: --doc-link-feature_name_combiner;">
            feature_name_combiner: &quot;concat&quot; or callable, default=&quot;concat&quot;<br><br>Callable with signature `def callable(input_feature, category)` that returns a<br>string. This is used to create feature names to be returned by<br>:meth:`get_feature_names_out`.<br><br>`&quot;concat&quot;` concatenates encoded feature name and category with<br>`feature + &quot;_&quot; + str(category)`.E.g. feature X with values 1, 6, 7 create<br>feature names `X_1, X_6, X_7`.<br><br>.. versionadded:: 1.3</span>
        </a>
    </td>
            <td class="value">&#x27;concat&#x27;</td>
        </tr>

                  </tbody>
                </table>
            </details>
        </div>
    </div></div></div></div></div></div><div class="sk-parallel-item"><div class="sk-item"><div class="sk-label-container"><div class="sk-label  sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-11" type="checkbox" ><label for="sk-estimator-id-11" class="sk-toggleable__label  sk-toggleable__label-arrow"><div><div>numericas</div></div></label><div class="sk-toggleable__content " data-param-prefix="dummies__numericas__"><pre>[&#x27;Previous qualification (grade)&#x27;, &#x27;Admission grade&#x27;, &#x27;Age at enrollment&#x27;, &#x27;Curricular units 1st sem (credited)&#x27;, &#x27;Curricular units 1st sem (enrolled)&#x27;, &#x27;Curricular units 1st sem (evaluations)&#x27;, &#x27;Curricular units 1st sem (approved)&#x27;, &#x27;Curricular units 1st sem (grade)&#x27;, &#x27;Curricular units 1st sem (without evaluations)&#x27;, &#x27;Unemployment rate&#x27;, &#x27;Inflation rate&#x27;, &#x27;GDP&#x27;]</pre></div></div></div><div class="sk-serial"><div class="sk-item"><div class="sk-estimator  sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-12" type="checkbox" ><label for="sk-estimator-id-12" class="sk-toggleable__label  "><div><div>passthrough</div></div></label><div class="sk-toggleable__content " data-param-prefix="dummies__numericas__"><pre></pre></div></div></div></div></div></div></div></div></div></div></div></div><script>/*  Authors: The scikit-learn developers
 SPDX-License-Identifier: BSD-3-Clause
*/

function copyToClipboard(text, element) {
    // Get the parameter prefix from the closest toggleable content
    const toggleableContent = element.closest('.sk-toggleable__content');
    const paramPrefix = toggleableContent ? toggleableContent.dataset.paramPrefix : '';
    const fullParamName = paramPrefix ? `${paramPrefix}${text}` : text;

    const originalStyle = element.style;
    const computedStyle = window.getComputedStyle(element);
    const originalWidth = computedStyle.width;
    const originalHTML = element.innerHTML.replace('Copied!', '');

    navigator.clipboard.writeText(fullParamName)
        .then(() => {
            element.style.width = originalWidth;
            element.style.color = 'green';
            element.innerHTML = "Copied!";

            setTimeout(() => {
                element.innerHTML = originalHTML;
                element.style = originalStyle;
            }, 2000);
        })
        .catch(err => {
            console.error('Failed to copy:', err);
            element.style.color = 'red';
            element.innerHTML = "Failed!";
            setTimeout(() => {
                element.innerHTML = originalHTML;
                element.style = originalStyle;
            }, 2000);
        });
    return false;
}

document.querySelectorAll('.copy-paste-icon').forEach(function(element) {
    const toggleableContent = element.closest('.sk-toggleable__content');
    const paramPrefix = toggleableContent ? toggleableContent.dataset.paramPrefix : '';

    const parent = element.parentElement;
    if (!parent || !parent.nextElementSibling) {
        console.warn('Expected copy-paste icon is missing from the DOM structure');
        return;
    }

    const paramName = element.parentElement.nextElementSibling
        .textContent.trim().split(' ')[0];
    const fullParamName = paramPrefix ? `${paramPrefix}${paramName}` : paramName;

    element.setAttribute('title', fullParamName);
});

/**
 * Copy the list of feature names formatted as a Python list.
 *
 * @param {HTMLElement} element - The copy button inside a `.features` block; its siblings
 *   contain a `details` element and a table containing feature named.
 * @returns {boolean} Always returns `false` so callers can prevent the default click behavior.
 */
function copyFeatureNamesToClipboard(element) {
    var detailsElem = element.closest('.features').querySelector('details');
    var wasOpen = detailsElem.open;
    detailsElem.open = true;
    var content = element.closest('.features').querySelector('tbody')
                  .innerText.trim();
    if (!wasOpen) detailsElem.open = false;
    const rows = content.split('\n').map(row => `    "${row}"`);
    const formattedText = `[\n${rows.join(',\n')},\n]`;
    const originalHTML = element.innerHTML.replace('✔', '');
    const originalStyle = element.style;
    const copyMark = document.createElement('span');
    copyMark.innerHTML = '✔';
    copyMark.style.color = 'blue';
    copyMark.style.fontSize = '1em';

    navigator.clipboard.writeText(formattedText)
        .then(() => {
            element.style.display = 'none';
            element.parentElement.appendChild(copyMark);

            setTimeout(() => {
                copyMark.remove();
                element.innerHTML = originalHTML;
                element.style = originalStyle;
            }, 1000);
        })
        .catch(err => {
            console.error('Failed to copy:', err);
            element.style.color = 'orange';
            element.innerHTML = "Failed!";
            setTimeout(() => {
                element.innerHTML = originalHTML;
                element.style = originalStyle;
            }, 1000);
        });
    return false;
}
/**
 * Adapted from Skrub
 * https://github.com/skrub-data/skrub/blob/403466d1d5d4dc76a7ef569b3f8228db59a31dc3/skrub/_reporting/_data/templates/report.js#L789
 * @returns "light" or "dark"
 */
function detectTheme(element) {
    const body = document.querySelector('body');

    // Check VSCode theme
    const themeKindAttr = body.getAttribute('data-vscode-theme-kind');
    const themeNameAttr = body.getAttribute('data-vscode-theme-name');

    if (themeKindAttr && themeNameAttr) {
        const themeKind = themeKindAttr.toLowerCase();
        const themeName = themeNameAttr.toLowerCase();

        if (themeKind.includes("dark") || themeName.includes("dark")) {
            return "dark";
        }
        if (themeKind.includes("light") || themeName.includes("light")) {
            return "light";
        }
    }

    // Check Jupyter theme
    if (body.getAttribute('data-jp-theme-light') === 'false') {
        return 'dark';
    } else if (body.getAttribute('data-jp-theme-light') === 'true') {
        return 'light';
    }

    // Guess based on a parent element's color
    const color = window.getComputedStyle(element.parentNode, null).getPropertyValue('color');
    const match = color.match(/^rgb\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*$/i);
    if (match) {
        const [r, g, b] = [
            parseFloat(match[1]),
            parseFloat(match[2]),
            parseFloat(match[3])
        ];

        // https://en.wikipedia.org/wiki/HSL_and_HSV#Lightness
        const luma = 0.299 * r + 0.587 * g + 0.114 * b;

        if (luma > 180) {
            // If the text is very bright we have a dark theme
            return 'dark';
        }
        if (luma < 75) {
            // If the text is very dark we have a light theme
            return 'light';
        }
        // Otherwise fall back to the next heuristic.
    }

    // Fallback to system preference
    return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}


function forceTheme(elementId) {
    const estimatorElement = document.querySelector(`#${elementId}`);
    if (estimatorElement === null) {
        console.error(`Element with id ${elementId} not found.`);
    } else {
        const theme = detectTheme(estimatorElement);
        estimatorElement.classList.add(theme);
    }
}

forceTheme('sk-container-id-1');</script></body>






<body><div id="sk-container-id-2" tabindex="0" class="sk-top-container sk-global"><div class="sk-text-repr-fallback"><pre>Pipeline(steps=[(&#x27;preprocesamiento&#x27;,
                 ColumnTransformer(transformers=[(&#x27;numericas&#x27;, StandardScaler(),
                                                  [&#x27;Previous qualification &#x27;
                                                   &#x27;(grade)&#x27;,
                                                   &#x27;Admission grade&#x27;,
                                                   &#x27;Age at enrollment&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(credited)&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(enrolled)&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(evaluations)&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(approved)&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(grade)&#x27;,
                                                   &#x27;Cu...
                                                   &#x27;Application mode&#x27;,
                                                   &#x27;Application order&#x27;,
                                                   &#x27;Course&#x27;,
                                                   &#x27;Daytime/evening attendance&#x27;,
                                                   &#x27;Previous qualification&#x27;,
                                                   &#x27;Nacionality&#x27;,
                                                   &quot;Mother&#x27;s qualification&quot;,
                                                   &quot;Father&#x27;s qualification&quot;,
                                                   &quot;Mother&#x27;s occupation&quot;,
                                                   &quot;Father&#x27;s occupation&quot;,
                                                   &#x27;Displaced&#x27;,
                                                   &#x27;Educational special needs&#x27;,
                                                   &#x27;Debtor&#x27;,
                                                   &#x27;Tuition fees up to date&#x27;,
                                                   &#x27;Gender&#x27;,
                                                   &#x27;Scholarship holder&#x27;,
                                                   &#x27;International&#x27;])],
                                   verbose_feature_names_out=False))])</pre><b>In a Jupyter environment, please rerun this cell to show the HTML representation or trust the notebook. <br />On GitHub, the HTML representation is unable to render, please try loading this page with nbviewer.org.</b></div><div class="sk-container" hidden><div class="sk-item sk-dashed-wrapped"><div class="sk-label-container"><div class="sk-label  sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-13" type="checkbox" ><label for="sk-estimator-id-13" class="sk-toggleable__label  sk-toggleable__label-arrow"><div><div>Pipeline</div></div><div><span class="sk-estimator-doc-link ">i<span>Not fitted</span></span></div></label><div class="sk-toggleable__content " data-param-prefix="">
        <div class="estimator-table">
            <details>
                <summary>Parameters</summary>
                <table class="parameters-table">
                  <tbody>

        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy steps to clipboard"
                 onclick="copyToClipboard('steps',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">steps</td>
            <td class="value">[(&#x27;preprocesamiento&#x27;, ...)]</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy transform_input to clipboard"
                 onclick="copyToClipboard('transform_input',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">transform_input</td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy memory to clipboard"
                 onclick="copyToClipboard('memory',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">memory</td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy verbose to clipboard"
                 onclick="copyToClipboard('verbose',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">verbose</td>
            <td class="value">False</td>
        </tr>

                  </tbody>
                </table>
            </details>
        </div>
    </div></div></div><div class="sk-serial"><div class="sk-item sk-dashed-wrapped"><div class="sk-label-container"><div class="sk-label  sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-14" type="checkbox" ><label for="sk-estimator-id-14" class="sk-toggleable__label  sk-toggleable__label-arrow"><div><div>preprocesamiento: ColumnTransformer</div></div><div><a class="sk-estimator-doc-link " rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html">?<span>Documentation for preprocesamiento: ColumnTransformer</span></a></div></label><div class="sk-toggleable__content " data-param-prefix="preprocesamiento__">
        <div class="estimator-table">
            <details>
                <summary>Parameters</summary>
                <table class="parameters-table">
                  <tbody>

        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy transformers to clipboard"
                 onclick="copyToClipboard('transformers',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-transformers;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=transformers,-list%20of%20tuples">
            transformers
            <span class="param-doc-description"
            style="position-anchor: --doc-link-transformers;">
            transformers: list of tuples<br><br>List of (name, transformer, columns) tuples specifying the<br>transformer objects to be applied to subsets of the data.<br><br>name : str<br>    Like in Pipeline and FeatureUnion, this allows the transformer and<br>    its parameters to be set using ``set_params`` and searched in grid<br>    search.<br>transformer : {&#x27;drop&#x27;, &#x27;passthrough&#x27;} or estimator<br>    Estimator must support :term:`fit` and :term:`transform`.<br>    Special-cased strings &#x27;drop&#x27; and &#x27;passthrough&#x27; are accepted as<br>    well, to indicate to drop the columns or to pass them through<br>    untransformed, respectively.<br>columns :  str, array-like of str, int, array-like of int,                 array-like of bool, slice or callable<br>    Indexes the data on its second axis. Integers are interpreted as<br>    positional columns, while strings can reference DataFrame columns<br>    by name.  A scalar string or int should be used where<br>    ``transformer`` expects X to be a 1d array-like (vector),<br>    otherwise a 2d array will be passed to the transformer.<br>    A callable is passed the input data `X` and can return any of the<br>    above. To select multiple columns by name or dtype, you can use<br>    :obj:`make_column_selector`.</span>
        </a>
    </td>
            <td class="value">[(&#x27;numericas&#x27;, ...), (&#x27;categoricas&#x27;, ...)]</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy verbose_feature_names_out to clipboard"
                 onclick="copyToClipboard('verbose_feature_names_out',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-verbose_feature_names_out;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=verbose_feature_names_out,-bool%2C%20str%20or%20Callable%5B%5Bstr%2C%20str%5D%2C%20str%5D%2C%20default%3DTrue">
            verbose_feature_names_out
            <span class="param-doc-description"
            style="position-anchor: --doc-link-verbose_feature_names_out;">
            verbose_feature_names_out: bool, str or Callable[[str, str], str], default=True<br><br>- If True, :meth:`ColumnTransformer.get_feature_names_out` will prefix<br>  all feature names with the name of the transformer that generated that<br>  feature. It is equivalent to setting<br>  `verbose_feature_names_out=&quot;{transformer_name}__{feature_name}&quot;`.<br>- If False, :meth:`ColumnTransformer.get_feature_names_out` will not<br>  prefix any feature names and will error if feature names are not<br>  unique.<br>- If ``Callable[[str, str], str]``,<br>  :meth:`ColumnTransformer.get_feature_names_out` will rename all the features<br>  using the name of the transformer. The first argument of the callable is the<br>  transformer name and the second argument is the feature name. The returned<br>  string will be the new feature name.<br>- If ``str``, it must be a string ready for formatting. The given string will<br>  be formatted using two field names: ``transformer_name`` and ``feature_name``.<br>  e.g. ``&quot;{feature_name}__{transformer_name}&quot;``. See :meth:`str.format` method<br>  from the standard library for more info.<br><br>.. versionadded:: 1.0<br><br>.. versionchanged:: 1.6<br>    `verbose_feature_names_out` can be a callable or a string to be formatted.</span>
        </a>
    </td>
            <td class="value">False</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy remainder to clipboard"
                 onclick="copyToClipboard('remainder',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-remainder;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=remainder,-%7B%27drop%27%2C%20%27passthrough%27%7D%20or%20estimator%2C%20default%3D%27drop%27">
            remainder
            <span class="param-doc-description"
            style="position-anchor: --doc-link-remainder;">
            remainder: {&#x27;drop&#x27;, &#x27;passthrough&#x27;} or estimator, default=&#x27;drop&#x27;<br><br>By default, only the specified columns in `transformers` are<br>transformed and combined in the output, and the non-specified<br>columns are dropped. (default of ``&#x27;drop&#x27;``).<br>By specifying ``remainder=&#x27;passthrough&#x27;``, all remaining columns that<br>were not specified in `transformers`, but present in the data passed<br>to `fit` will be automatically passed through. This subset of columns<br>is concatenated with the output of the transformers. For dataframes,<br>extra columns not seen during `fit` will be excluded from the output<br>of `transform`.<br>By setting ``remainder`` to be an estimator, the remaining<br>non-specified columns will use the ``remainder`` estimator. The<br>estimator must support :term:`fit` and :term:`transform`.<br>Note that using this feature requires that the DataFrame columns<br>input at :term:`fit` and :term:`transform` have identical order.</span>
        </a>
    </td>
            <td class="value">&#x27;drop&#x27;</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy sparse_threshold to clipboard"
                 onclick="copyToClipboard('sparse_threshold',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-sparse_threshold;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=sparse_threshold,-float%2C%20default%3D0.3">
            sparse_threshold
            <span class="param-doc-description"
            style="position-anchor: --doc-link-sparse_threshold;">
            sparse_threshold: float, default=0.3<br><br>If the output of the different transformers contains sparse matrices,<br>these will be stacked as a sparse matrix if the overall density is<br>lower than this value. Use ``sparse_threshold=0`` to always return<br>dense.  When the transformed output consists of all dense data, the<br>stacked result will be dense, and this keyword will be ignored.</span>
        </a>
    </td>
            <td class="value">0.3</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy n_jobs to clipboard"
                 onclick="copyToClipboard('n_jobs',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-n_jobs;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=n_jobs,-int%2C%20default%3DNone">
            n_jobs
            <span class="param-doc-description"
            style="position-anchor: --doc-link-n_jobs;">
            n_jobs: int, default=None<br><br>Number of jobs to run in parallel.<br>``None`` means 1 unless in a :obj:`joblib.parallel_backend` context.<br>``-1`` means using all processors. See :term:`Glossary &lt;n_jobs&gt;`<br>for more details.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy transformer_weights to clipboard"
                 onclick="copyToClipboard('transformer_weights',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-transformer_weights;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=transformer_weights,-dict%2C%20default%3DNone">
            transformer_weights
            <span class="param-doc-description"
            style="position-anchor: --doc-link-transformer_weights;">
            transformer_weights: dict, default=None<br><br>Multiplicative weights for features per transformer. The output of the<br>transformer is multiplied by these weights. Keys are transformer names,<br>values the weights.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy verbose to clipboard"
                 onclick="copyToClipboard('verbose',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-verbose;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=verbose,-bool%2C%20default%3DFalse">
            verbose
            <span class="param-doc-description"
            style="position-anchor: --doc-link-verbose;">
            verbose: bool, default=False<br><br>If True, the time elapsed while fitting each transformer will be<br>printed as it is completed.</span>
        </a>
    </td>
            <td class="value">False</td>
        </tr>

                  </tbody>
                </table>
            </details>
        </div>
    </div></div></div><div class="sk-parallel"><div class="sk-parallel-item"><div class="sk-item"><div class="sk-label-container"><div class="sk-label  sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-15" type="checkbox" ><label for="sk-estimator-id-15" class="sk-toggleable__label  sk-toggleable__label-arrow"><div><div>numericas</div></div></label><div class="sk-toggleable__content " data-param-prefix="preprocesamiento__numericas__"><pre>[&#x27;Previous qualification (grade)&#x27;, &#x27;Admission grade&#x27;, &#x27;Age at enrollment&#x27;, &#x27;Curricular units 1st sem (credited)&#x27;, &#x27;Curricular units 1st sem (enrolled)&#x27;, &#x27;Curricular units 1st sem (evaluations)&#x27;, &#x27;Curricular units 1st sem (approved)&#x27;, &#x27;Curricular units 1st sem (grade)&#x27;, &#x27;Curricular units 1st sem (without evaluations)&#x27;, &#x27;Unemployment rate&#x27;, &#x27;Inflation rate&#x27;, &#x27;GDP&#x27;]</pre></div></div></div><div class="sk-serial"><div class="sk-item"><div class="sk-estimator  sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-16" type="checkbox" ><label for="sk-estimator-id-16" class="sk-toggleable__label  sk-toggleable__label-arrow"><div><div>StandardScaler</div></div><div><a class="sk-estimator-doc-link " rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.StandardScaler.html">?<span>Documentation for StandardScaler</span></a></div></label><div class="sk-toggleable__content " data-param-prefix="preprocesamiento__numericas__">
        <div class="estimator-table">
            <details>
                <summary>Parameters</summary>
                <table class="parameters-table">
                  <tbody>

        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy copy to clipboard"
                 onclick="copyToClipboard('copy',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-copy;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.StandardScaler.html#:~:text=copy,-bool%2C%20default%3DTrue">
            copy
            <span class="param-doc-description"
            style="position-anchor: --doc-link-copy;">
            copy: bool, default=True<br><br>If False, try to avoid a copy and do inplace scaling instead.<br>This is not guaranteed to always work inplace; e.g. if the data is<br>not a NumPy array or scipy.sparse CSR matrix, a copy may still be<br>returned.</span>
        </a>
    </td>
            <td class="value">True</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy with_mean to clipboard"
                 onclick="copyToClipboard('with_mean',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-with_mean;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.StandardScaler.html#:~:text=with_mean,-bool%2C%20default%3DTrue">
            with_mean
            <span class="param-doc-description"
            style="position-anchor: --doc-link-with_mean;">
            with_mean: bool, default=True<br><br>If True, center the data before scaling.<br>This does not work (and will raise an exception) when attempted on<br>sparse matrices, because centering them entails building a dense<br>matrix which in common use cases is likely to be too large to fit in<br>memory.</span>
        </a>
    </td>
            <td class="value">True</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy with_std to clipboard"
                 onclick="copyToClipboard('with_std',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-with_std;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.StandardScaler.html#:~:text=with_std,-bool%2C%20default%3DTrue">
            with_std
            <span class="param-doc-description"
            style="position-anchor: --doc-link-with_std;">
            with_std: bool, default=True<br><br>If True, scale the data to unit variance (or equivalently,<br>unit standard deviation).</span>
        </a>
    </td>
            <td class="value">True</td>
        </tr>

                  </tbody>
                </table>
            </details>
        </div>
    </div></div></div></div></div></div><div class="sk-parallel-item"><div class="sk-item"><div class="sk-label-container"><div class="sk-label  sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-17" type="checkbox" ><label for="sk-estimator-id-17" class="sk-toggleable__label  sk-toggleable__label-arrow"><div><div>categoricas</div></div></label><div class="sk-toggleable__content " data-param-prefix="preprocesamiento__categoricas__"><pre>[&#x27;Marital status&#x27;, &#x27;Application mode&#x27;, &#x27;Application order&#x27;, &#x27;Course&#x27;, &#x27;Daytime/evening attendance&#x27;, &#x27;Previous qualification&#x27;, &#x27;Nacionality&#x27;, &quot;Mother&#x27;s qualification&quot;, &quot;Father&#x27;s qualification&quot;, &quot;Mother&#x27;s occupation&quot;, &quot;Father&#x27;s occupation&quot;, &#x27;Displaced&#x27;, &#x27;Educational special needs&#x27;, &#x27;Debtor&#x27;, &#x27;Tuition fees up to date&#x27;, &#x27;Gender&#x27;, &#x27;Scholarship holder&#x27;, &#x27;International&#x27;]</pre></div></div></div><div class="sk-serial"><div class="sk-item"><div class="sk-estimator  sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-18" type="checkbox" ><label for="sk-estimator-id-18" class="sk-toggleable__label  sk-toggleable__label-arrow"><div><div>OneHotEncoder</div></div><div><a class="sk-estimator-doc-link " rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html">?<span>Documentation for OneHotEncoder</span></a></div></label><div class="sk-toggleable__content " data-param-prefix="preprocesamiento__categoricas__">
        <div class="estimator-table">
            <details>
                <summary>Parameters</summary>
                <table class="parameters-table">
                  <tbody>

        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy drop to clipboard"
                 onclick="copyToClipboard('drop',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-drop;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=drop,-%7B%27first%27%2C%20%27if_binary%27%7D%20or%20an%20array-like%20of%20shape%20%28n_features%2C%29%2C%20%20%20%20%20%20%20%20%20%20%20%20%20default%3DNone">
            drop
            <span class="param-doc-description"
            style="position-anchor: --doc-link-drop;">
            drop: {&#x27;first&#x27;, &#x27;if_binary&#x27;} or an array-like of shape (n_features,),             default=None<br><br>Specifies a methodology to use to drop one of the categories per<br>feature. This is useful in situations where perfectly collinear<br>features cause problems, such as when feeding the resulting data<br>into an unregularized linear regression model.<br><br>However, dropping one category breaks the symmetry of the original<br>representation and can therefore induce a bias in downstream models,<br>for instance for penalized linear classification or regression models.<br><br>- None : retain all features (the default).<br>- &#x27;first&#x27; : drop the first category in each feature. If only one<br>  category is present, the feature will be dropped entirely.<br>- &#x27;if_binary&#x27; : drop the first category in each feature with two<br>  categories. Features with 1 or more than 2 categories are<br>  left intact.<br>- array : ``drop[i]`` is the category in feature ``X[:, i]`` that<br>  should be dropped.<br><br>When `max_categories` or `min_frequency` is configured to group<br>infrequent categories, the dropping behavior is handled after the<br>grouping.<br><br>.. versionadded:: 0.21<br>   The parameter `drop` was added in 0.21.<br><br>.. versionchanged:: 0.23<br>   The option `drop=&#x27;if_binary&#x27;` was added in 0.23.<br><br>.. versionchanged:: 1.1<br>    Support for dropping infrequent categories.</span>
        </a>
    </td>
            <td class="value">&#x27;if_binary&#x27;</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy sparse_output to clipboard"
                 onclick="copyToClipboard('sparse_output',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-sparse_output;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=sparse_output,-bool%2C%20default%3DTrue">
            sparse_output
            <span class="param-doc-description"
            style="position-anchor: --doc-link-sparse_output;">
            sparse_output: bool, default=True<br><br>When ``True``, it returns a SciPy sparse matrix/array<br>in &quot;Compressed Sparse Row&quot; (CSR) format.<br><br>.. versionadded:: 1.2<br>   `sparse` was renamed to `sparse_output`</span>
        </a>
    </td>
            <td class="value">False</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy handle_unknown to clipboard"
                 onclick="copyToClipboard('handle_unknown',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-handle_unknown;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=handle_unknown,-%7B%27error%27%2C%20%27ignore%27%2C%20%27infrequent_if_exist%27%2C%20%27warn%27%7D%2C%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20default%3D%27error%27">
            handle_unknown
            <span class="param-doc-description"
            style="position-anchor: --doc-link-handle_unknown;">
            handle_unknown: {&#x27;error&#x27;, &#x27;ignore&#x27;, &#x27;infrequent_if_exist&#x27;, &#x27;warn&#x27;},                      default=&#x27;error&#x27;<br><br>Specifies the way unknown categories are handled during :meth:`transform`.<br><br>- &#x27;error&#x27; : Raise an error if an unknown category is present during transform.<br>- &#x27;ignore&#x27; : When an unknown category is encountered during<br>  transform, the resulting one-hot encoded columns for this feature<br>  will be all zeros. In the inverse transform, an unknown category<br>  will be denoted as None.<br>- &#x27;infrequent_if_exist&#x27; : When an unknown category is encountered<br>  during transform, the resulting one-hot encoded columns for this<br>  feature will map to the infrequent category if it exists. The<br>  infrequent category will be mapped to the last position in the<br>  encoding. During inverse transform, an unknown category will be<br>  mapped to the category denoted `&#x27;infrequent&#x27;` if it exists. If the<br>  `&#x27;infrequent&#x27;` category does not exist, then :meth:`transform` and<br>  :meth:`inverse_transform` will handle an unknown category as with<br>  `handle_unknown=&#x27;ignore&#x27;`. Infrequent categories exist based on<br>  `min_frequency` and `max_categories`. Read more in the<br>  :ref:`User Guide &lt;encoder_infrequent_categories&gt;`.<br>- &#x27;warn&#x27; : When an unknown category is encountered during transform<br>  a warning is issued, and the encoding then proceeds as described for<br>  `handle_unknown=&quot;infrequent_if_exist&quot;`.<br><br>.. versionchanged:: 1.1<br>    `&#x27;infrequent_if_exist&#x27;` was added to automatically handle unknown<br>    categories and infrequent categories.<br><br>.. versionadded:: 1.6<br>   The option `&quot;warn&quot;` was added in 1.6.</span>
        </a>
    </td>
            <td class="value">&#x27;infrequent_if_exist&#x27;</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy min_frequency to clipboard"
                 onclick="copyToClipboard('min_frequency',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-min_frequency;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=min_frequency,-int%20or%20float%2C%20default%3DNone">
            min_frequency
            <span class="param-doc-description"
            style="position-anchor: --doc-link-min_frequency;">
            min_frequency: int or float, default=None<br><br>Specifies the minimum frequency below which a category will be<br>considered infrequent.<br><br>- If `int`, categories with a smaller cardinality will be considered<br>  infrequent.<br><br>- If `float`, categories with a smaller cardinality than<br>  `min_frequency * n_samples`  will be considered infrequent.<br><br>.. versionadded:: 1.1<br>    Read more in the :ref:`User Guide &lt;encoder_infrequent_categories&gt;`.</span>
        </a>
    </td>
            <td class="value">30</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy categories to clipboard"
                 onclick="copyToClipboard('categories',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-categories;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=categories,-%27auto%27%20or%20a%20list%20of%20array-like%2C%20default%3D%27auto%27">
            categories
            <span class="param-doc-description"
            style="position-anchor: --doc-link-categories;">
            categories: &#x27;auto&#x27; or a list of array-like, default=&#x27;auto&#x27;<br><br>Categories (unique values) per feature:<br><br>- &#x27;auto&#x27; : Determine categories automatically from the training data.<br>- list : ``categories[i]`` holds the categories expected in the ith<br>  column. The passed categories should not mix strings and numeric<br>  values within a single feature, and should be sorted in case of<br>  numeric values.<br><br>The used categories can be found in the ``categories_`` attribute.<br><br>.. versionadded:: 0.20</span>
        </a>
    </td>
            <td class="value">&#x27;auto&#x27;</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy dtype to clipboard"
                 onclick="copyToClipboard('dtype',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-dtype;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=dtype,-number%20type%2C%20default%3Dnp.float64">
            dtype
            <span class="param-doc-description"
            style="position-anchor: --doc-link-dtype;">
            dtype: number type, default=np.float64<br><br>Desired dtype of output.</span>
        </a>
    </td>
            <td class="value">&lt;class &#x27;numpy.float64&#x27;&gt;</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy max_categories to clipboard"
                 onclick="copyToClipboard('max_categories',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-max_categories;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=max_categories,-int%2C%20default%3DNone">
            max_categories
            <span class="param-doc-description"
            style="position-anchor: --doc-link-max_categories;">
            max_categories: int, default=None<br><br>Specifies an upper limit to the number of output features for each input<br>feature when considering infrequent categories. If there are infrequent<br>categories, `max_categories` includes the category representing the<br>infrequent categories along with the frequent categories. If `None`,<br>there is no limit to the number of output features.<br><br>.. versionadded:: 1.1<br>    Read more in the :ref:`User Guide &lt;encoder_infrequent_categories&gt;`.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy feature_name_combiner to clipboard"
                 onclick="copyToClipboard('feature_name_combiner',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-feature_name_combiner;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=feature_name_combiner,-%22concat%22%20or%20callable%2C%20default%3D%22concat%22">
            feature_name_combiner
            <span class="param-doc-description"
            style="position-anchor: --doc-link-feature_name_combiner;">
            feature_name_combiner: &quot;concat&quot; or callable, default=&quot;concat&quot;<br><br>Callable with signature `def callable(input_feature, category)` that returns a<br>string. This is used to create feature names to be returned by<br>:meth:`get_feature_names_out`.<br><br>`&quot;concat&quot;` concatenates encoded feature name and category with<br>`feature + &quot;_&quot; + str(category)`.E.g. feature X with values 1, 6, 7 create<br>feature names `X_1, X_6, X_7`.<br><br>.. versionadded:: 1.3</span>
        </a>
    </td>
            <td class="value">&#x27;concat&#x27;</td>
        </tr>

                  </tbody>
                </table>
            </details>
        </div>
    </div></div></div></div></div></div></div></div></div></div></div></div><script>/*  Authors: The scikit-learn developers
 SPDX-License-Identifier: BSD-3-Clause
*/

function copyToClipboard(text, element) {
    // Get the parameter prefix from the closest toggleable content
    const toggleableContent = element.closest('.sk-toggleable__content');
    const paramPrefix = toggleableContent ? toggleableContent.dataset.paramPrefix : '';
    const fullParamName = paramPrefix ? `${paramPrefix}${text}` : text;

    const originalStyle = element.style;
    const computedStyle = window.getComputedStyle(element);
    const originalWidth = computedStyle.width;
    const originalHTML = element.innerHTML.replace('Copied!', '');

    navigator.clipboard.writeText(fullParamName)
        .then(() => {
            element.style.width = originalWidth;
            element.style.color = 'green';
            element.innerHTML = "Copied!";

            setTimeout(() => {
                element.innerHTML = originalHTML;
                element.style = originalStyle;
            }, 2000);
        })
        .catch(err => {
            console.error('Failed to copy:', err);
            element.style.color = 'red';
            element.innerHTML = "Failed!";
            setTimeout(() => {
                element.innerHTML = originalHTML;
                element.style = originalStyle;
            }, 2000);
        });
    return false;
}

document.querySelectorAll('.copy-paste-icon').forEach(function(element) {
    const toggleableContent = element.closest('.sk-toggleable__content');
    const paramPrefix = toggleableContent ? toggleableContent.dataset.paramPrefix : '';

    const parent = element.parentElement;
    if (!parent || !parent.nextElementSibling) {
        console.warn('Expected copy-paste icon is missing from the DOM structure');
        return;
    }

    const paramName = element.parentElement.nextElementSibling
        .textContent.trim().split(' ')[0];
    const fullParamName = paramPrefix ? `${paramPrefix}${paramName}` : paramName;

    element.setAttribute('title', fullParamName);
});

/**
 * Copy the list of feature names formatted as a Python list.
 *
 * @param {HTMLElement} element - The copy button inside a `.features` block; its siblings
 *   contain a `details` element and a table containing feature named.
 * @returns {boolean} Always returns `false` so callers can prevent the default click behavior.
 */
function copyFeatureNamesToClipboard(element) {
    var detailsElem = element.closest('.features').querySelector('details');
    var wasOpen = detailsElem.open;
    detailsElem.open = true;
    var content = element.closest('.features').querySelector('tbody')
                  .innerText.trim();
    if (!wasOpen) detailsElem.open = false;
    const rows = content.split('\n').map(row => `    "${row}"`);
    const formattedText = `[\n${rows.join(',\n')},\n]`;
    const originalHTML = element.innerHTML.replace('✔', '');
    const originalStyle = element.style;
    const copyMark = document.createElement('span');
    copyMark.innerHTML = '✔';
    copyMark.style.color = 'blue';
    copyMark.style.fontSize = '1em';

    navigator.clipboard.writeText(formattedText)
        .then(() => {
            element.style.display = 'none';
            element.parentElement.appendChild(copyMark);

            setTimeout(() => {
                copyMark.remove();
                element.innerHTML = originalHTML;
                element.style = originalStyle;
            }, 1000);
        })
        .catch(err => {
            console.error('Failed to copy:', err);
            element.style.color = 'orange';
            element.innerHTML = "Failed!";
            setTimeout(() => {
                element.innerHTML = originalHTML;
                element.style = originalStyle;
            }, 1000);
        });
    return false;
}
/**
 * Adapted from Skrub
 * https://github.com/skrub-data/skrub/blob/403466d1d5d4dc76a7ef569b3f8228db59a31dc3/skrub/_reporting/_data/templates/report.js#L789
 * @returns "light" or "dark"
 */
function detectTheme(element) {
    const body = document.querySelector('body');

    // Check VSCode theme
    const themeKindAttr = body.getAttribute('data-vscode-theme-kind');
    const themeNameAttr = body.getAttribute('data-vscode-theme-name');

    if (themeKindAttr && themeNameAttr) {
        const themeKind = themeKindAttr.toLowerCase();
        const themeName = themeNameAttr.toLowerCase();

        if (themeKind.includes("dark") || themeName.includes("dark")) {
            return "dark";
        }
        if (themeKind.includes("light") || themeName.includes("light")) {
            return "light";
        }
    }

    // Check Jupyter theme
    if (body.getAttribute('data-jp-theme-light') === 'false') {
        return 'dark';
    } else if (body.getAttribute('data-jp-theme-light') === 'true') {
        return 'light';
    }

    // Guess based on a parent element's color
    const color = window.getComputedStyle(element.parentNode, null).getPropertyValue('color');
    const match = color.match(/^rgb\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*$/i);
    if (match) {
        const [r, g, b] = [
            parseFloat(match[1]),
            parseFloat(match[2]),
            parseFloat(match[3])
        ];

        // https://en.wikipedia.org/wiki/HSL_and_HSV#Lightness
        const luma = 0.299 * r + 0.587 * g + 0.114 * b;

        if (luma > 180) {
            // If the text is very bright we have a dark theme
            return 'dark';
        }
        if (luma < 75) {
            // If the text is very dark we have a light theme
            return 'light';
        }
        // Otherwise fall back to the next heuristic.
    }

    // Fallback to system preference
    return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}


function forceTheme(elementId) {
    const estimatorElement = document.querySelector(`#${elementId}`);
    if (estimatorElement === null) {
        console.error(`Element with id ${elementId} not found.`);
    } else {
        const theme = detectTheme(estimatorElement);
        estimatorElement.classList.add(theme);
    }
}

forceTheme('sk-container-id-2');</script></body>



### Verificación del preprocesamiento (trazabilidad)

Se aplican los dos pipelines una vez sobre todo el entrenamiento, **solo para inspeccionar** qué le
llega al modelo. No afecta la búsqueda: allí cada pipeline se clona y se ajusta dentro de cada pliegue.
Con `sampling_strategy="auto"`, SMOTENC crea casos sintéticos de Dropout hasta igualar a la clase
mayoritaria.

    Sin balanceo: 3367 filas y 108 columnas al modelo
    Con balanceo: 4592 filas y 111 columnas al modelo
    Clases después de SMOTENC: {0: 2296, 1: 2296}


### Rejillas de hiperparámetros

Las rejillas de la guía usan valores típicos. Se amplían para buscar un mejor desempeño, con reglas
fijadas **antes** de correr:

- Si el mejor valor de un hiperparámetro queda en el borde de su rejilla, se amplía una sola vez en
  esa dirección y se deja escrito.
- El conjunto de prueba (20 %) nunca se usa para elegir.

| Algoritmo | Qué se agrega frente a la guía | Por qué |
|---|---|---|
| Árbol | Profundidades bajas (3, 5, 8) y hojas grandes (20, 40) | Con 3.367 estudiantes, los árboles poco profundos con hojas grandes suelen generalizar mejor |
| Random Forest | 300 árboles fijos; variables probadas en cada división | Más árboles no sobreajusta; el número de variables por división es lo que más mueve el desempeño |
| Red neuronal | Capa de 100 y dos capas (50, 25); regularización (`alpha`) | La regularización controla el sobreajuste y no estaba en la rejilla |
| SVM | C hasta 50 y gamma 0,001 | En la corrida de la guía el mejor fue C = 10, el borde de su rejilla |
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
  de la guía.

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




<body><div id="sk-container-id-3" tabindex="0" class="sk-top-container sk-global"><div class="sk-text-repr-fallback"><pre>Pipeline(steps=[(&#x27;normalizacion&#x27;,
                 ColumnTransformer(transformers=[(&#x27;numericas&#x27;, StandardScaler(),
                                                  [&#x27;Previous qualification &#x27;
                                                   &#x27;(grade)&#x27;,
                                                   &#x27;Admission grade&#x27;,
                                                   &#x27;Age at enrollment&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(credited)&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(enrolled)&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(evaluations)&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(approved)&#x27;,
                                                   &#x27;Curricular units 1st sem &#x27;
                                                   &#x27;(grade)&#x27;,
                                                   &#x27;Curri...
                               feature_types=None, feature_weights=None,
                               gamma=None, grow_policy=None,
                               importance_type=None,
                               interaction_constraints=None, learning_rate=0.05,
                               max_bin=None, max_cat_threshold=None,
                               max_cat_to_onehot=None, max_delta_step=None,
                               max_depth=2, max_leaves=None, min_child_weight=1,
                               missing=nan, monotone_constraints=None,
                               multi_strategy=None, n_estimators=800, n_jobs=1,
                               num_parallel_tree=None, ...))])</pre><b>In a Jupyter environment, please rerun this cell to show the HTML representation or trust the notebook. <br />On GitHub, the HTML representation is unable to render, please try loading this page with nbviewer.org.</b></div><div class="sk-container" hidden><div class="sk-item sk-dashed-wrapped"><div class="sk-label-container"><div class="sk-label fitted sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-19" type="checkbox" ><label for="sk-estimator-id-19" class="sk-toggleable__label fitted sk-toggleable__label-arrow"><div><div>Pipeline</div></div><div><span class="sk-estimator-doc-link fitted">i<span>Fitted</span></span></div></label><div class="sk-toggleable__content fitted" data-param-prefix="">
        <div class="estimator-table">
            <details>
                <summary>Parameters</summary>
                <table class="parameters-table">
                  <tbody>

        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy steps to clipboard"
                 onclick="copyToClipboard('steps',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">steps</td>
            <td class="value">[(&#x27;normalizacion&#x27;, ...), (&#x27;balanceo&#x27;, ...), ...]</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy transform_input to clipboard"
                 onclick="copyToClipboard('transform_input',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">transform_input</td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy memory to clipboard"
                 onclick="copyToClipboard('memory',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">memory</td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy verbose to clipboard"
                 onclick="copyToClipboard('verbose',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">verbose</td>
            <td class="value">False</td>
        </tr>

                  </tbody>
                </table>
            </details>
        </div>

        <div class="estimator-table">
            <details>
                <summary>Fitted attributes</summary>
                <table class="parameters-table">
                    <tbody>
                        <tr>
                        <th>Name</th>
                        <th>Type</th>
                        <th>Value</th>
                        </tr>

       <tr class="default">
           <td class="param"><a class="param-doc-link" style="text-decoration:none;">classes_</a></td>
           <td class="fitted-att-type">ndarray[int64](2,)</td>
           <td>[0,1]</td>


       </tr>


       <tr class="default">
           <td class="param"><a class="param-doc-link" style="text-decoration:none;">feature_names_in_</a></td>
           <td class="fitted-att-type">ndarray[object](30,)</td>
           <td>[&#x27;Marital status&#x27;,&#x27;Application mode&#x27;,&#x27;Application order&#x27;,...,
 &#x27;Unemployment rate&#x27;,&#x27;Inflation rate&#x27;,&#x27;GDP&#x27;]</td>


       </tr>


       <tr class="default">
           <td class="param"><a class="param-doc-link" style="text-decoration:none;">n_features_in_</a></td>
           <td class="fitted-att-type">int</td>
           <td>30</td>


       </tr>

                    </tbody>
                </table>
            </details>
        </div>
    </div></div></div><div class="sk-serial"><div class="sk-item sk-dashed-wrapped"><div class="sk-label-container"><div class="sk-label fitted sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-20" type="checkbox" ><label for="sk-estimator-id-20" class="sk-toggleable__label fitted sk-toggleable__label-arrow"><div><div>normalizacion: ColumnTransformer</div></div><div><a class="sk-estimator-doc-link fitted" rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html">?<span>Documentation for normalizacion: ColumnTransformer</span></a></div></label><div class="sk-toggleable__content fitted" data-param-prefix="normalizacion__">
        <div class="estimator-table">
            <details>
                <summary>Parameters</summary>
                <table class="parameters-table">
                  <tbody>

        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy transformers to clipboard"
                 onclick="copyToClipboard('transformers',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-transformers;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=transformers,-list%20of%20tuples">
            transformers
            <span class="param-doc-description"
            style="position-anchor: --doc-link-transformers;">
            transformers: list of tuples<br><br>List of (name, transformer, columns) tuples specifying the<br>transformer objects to be applied to subsets of the data.<br><br>name : str<br>    Like in Pipeline and FeatureUnion, this allows the transformer and<br>    its parameters to be set using ``set_params`` and searched in grid<br>    search.<br>transformer : {&#x27;drop&#x27;, &#x27;passthrough&#x27;} or estimator<br>    Estimator must support :term:`fit` and :term:`transform`.<br>    Special-cased strings &#x27;drop&#x27; and &#x27;passthrough&#x27; are accepted as<br>    well, to indicate to drop the columns or to pass them through<br>    untransformed, respectively.<br>columns :  str, array-like of str, int, array-like of int,                 array-like of bool, slice or callable<br>    Indexes the data on its second axis. Integers are interpreted as<br>    positional columns, while strings can reference DataFrame columns<br>    by name.  A scalar string or int should be used where<br>    ``transformer`` expects X to be a 1d array-like (vector),<br>    otherwise a 2d array will be passed to the transformer.<br>    A callable is passed the input data `X` and can return any of the<br>    above. To select multiple columns by name or dtype, you can use<br>    :obj:`make_column_selector`.</span>
        </a>
    </td>
            <td class="value">[(&#x27;numericas&#x27;, ...), (&#x27;categoricas&#x27;, ...)]</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy verbose_feature_names_out to clipboard"
                 onclick="copyToClipboard('verbose_feature_names_out',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-verbose_feature_names_out;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=verbose_feature_names_out,-bool%2C%20str%20or%20Callable%5B%5Bstr%2C%20str%5D%2C%20str%5D%2C%20default%3DTrue">
            verbose_feature_names_out
            <span class="param-doc-description"
            style="position-anchor: --doc-link-verbose_feature_names_out;">
            verbose_feature_names_out: bool, str or Callable[[str, str], str], default=True<br><br>- If True, :meth:`ColumnTransformer.get_feature_names_out` will prefix<br>  all feature names with the name of the transformer that generated that<br>  feature. It is equivalent to setting<br>  `verbose_feature_names_out=&quot;{transformer_name}__{feature_name}&quot;`.<br>- If False, :meth:`ColumnTransformer.get_feature_names_out` will not<br>  prefix any feature names and will error if feature names are not<br>  unique.<br>- If ``Callable[[str, str], str]``,<br>  :meth:`ColumnTransformer.get_feature_names_out` will rename all the features<br>  using the name of the transformer. The first argument of the callable is the<br>  transformer name and the second argument is the feature name. The returned<br>  string will be the new feature name.<br>- If ``str``, it must be a string ready for formatting. The given string will<br>  be formatted using two field names: ``transformer_name`` and ``feature_name``.<br>  e.g. ``&quot;{feature_name}__{transformer_name}&quot;``. See :meth:`str.format` method<br>  from the standard library for more info.<br><br>.. versionadded:: 1.0<br><br>.. versionchanged:: 1.6<br>    `verbose_feature_names_out` can be a callable or a string to be formatted.</span>
        </a>
    </td>
            <td class="value">False</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy remainder to clipboard"
                 onclick="copyToClipboard('remainder',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-remainder;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=remainder,-%7B%27drop%27%2C%20%27passthrough%27%7D%20or%20estimator%2C%20default%3D%27drop%27">
            remainder
            <span class="param-doc-description"
            style="position-anchor: --doc-link-remainder;">
            remainder: {&#x27;drop&#x27;, &#x27;passthrough&#x27;} or estimator, default=&#x27;drop&#x27;<br><br>By default, only the specified columns in `transformers` are<br>transformed and combined in the output, and the non-specified<br>columns are dropped. (default of ``&#x27;drop&#x27;``).<br>By specifying ``remainder=&#x27;passthrough&#x27;``, all remaining columns that<br>were not specified in `transformers`, but present in the data passed<br>to `fit` will be automatically passed through. This subset of columns<br>is concatenated with the output of the transformers. For dataframes,<br>extra columns not seen during `fit` will be excluded from the output<br>of `transform`.<br>By setting ``remainder`` to be an estimator, the remaining<br>non-specified columns will use the ``remainder`` estimator. The<br>estimator must support :term:`fit` and :term:`transform`.<br>Note that using this feature requires that the DataFrame columns<br>input at :term:`fit` and :term:`transform` have identical order.</span>
        </a>
    </td>
            <td class="value">&#x27;drop&#x27;</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy sparse_threshold to clipboard"
                 onclick="copyToClipboard('sparse_threshold',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-sparse_threshold;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=sparse_threshold,-float%2C%20default%3D0.3">
            sparse_threshold
            <span class="param-doc-description"
            style="position-anchor: --doc-link-sparse_threshold;">
            sparse_threshold: float, default=0.3<br><br>If the output of the different transformers contains sparse matrices,<br>these will be stacked as a sparse matrix if the overall density is<br>lower than this value. Use ``sparse_threshold=0`` to always return<br>dense.  When the transformed output consists of all dense data, the<br>stacked result will be dense, and this keyword will be ignored.</span>
        </a>
    </td>
            <td class="value">0.3</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy n_jobs to clipboard"
                 onclick="copyToClipboard('n_jobs',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-n_jobs;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=n_jobs,-int%2C%20default%3DNone">
            n_jobs
            <span class="param-doc-description"
            style="position-anchor: --doc-link-n_jobs;">
            n_jobs: int, default=None<br><br>Number of jobs to run in parallel.<br>``None`` means 1 unless in a :obj:`joblib.parallel_backend` context.<br>``-1`` means using all processors. See :term:`Glossary &lt;n_jobs&gt;`<br>for more details.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy transformer_weights to clipboard"
                 onclick="copyToClipboard('transformer_weights',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-transformer_weights;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=transformer_weights,-dict%2C%20default%3DNone">
            transformer_weights
            <span class="param-doc-description"
            style="position-anchor: --doc-link-transformer_weights;">
            transformer_weights: dict, default=None<br><br>Multiplicative weights for features per transformer. The output of the<br>transformer is multiplied by these weights. Keys are transformer names,<br>values the weights.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy verbose to clipboard"
                 onclick="copyToClipboard('verbose',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-verbose;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=verbose,-bool%2C%20default%3DFalse">
            verbose
            <span class="param-doc-description"
            style="position-anchor: --doc-link-verbose;">
            verbose: bool, default=False<br><br>If True, the time elapsed while fitting each transformer will be<br>printed as it is completed.</span>
        </a>
    </td>
            <td class="value">False</td>
        </tr>

                  </tbody>
                </table>
            </details>
        </div>

        <div class="estimator-table">
            <details>
                <summary>Fitted attributes</summary>
                <table class="parameters-table">
                    <tbody>
                        <tr>
                        <th>Name</th>
                        <th>Type</th>
                        <th>Value</th>
                        </tr>

       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-feature_names_in_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=feature_names_in_,-ndarray%20of%20shape%20%28n_features_in_%2C%29">
            feature_names_in_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-feature_names_in_;">
            feature_names_in_: ndarray of shape (`n_features_in_`,)<br><br>Names of features seen during :term:`fit`. Defined only when `X`<br>has feature names that are all strings.<br><br>.. versionadded:: 1.0</span>
        </a>
    </td>
           <td class="fitted-att-type">ndarray[object](30,)</td>
           <td>[&#x27;Marital status&#x27;,&#x27;Application mode&#x27;,&#x27;Application order&#x27;,...,
 &#x27;Unemployment rate&#x27;,&#x27;Inflation rate&#x27;,&#x27;GDP&#x27;]</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-n_features_in_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=n_features_in_,-int">
            n_features_in_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-n_features_in_;">
            n_features_in_: int<br><br>Number of features seen during :term:`fit`. Only defined if the<br>underlying transformers expose such an attribute when fit.<br><br>.. versionadded:: 0.24</span>
        </a>
    </td>
           <td class="fitted-att-type">int</td>
           <td>30</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-named_transformers_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=named_transformers_,-%3Aclass%3A~sklearn.utils.Bunch">
            named_transformers_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-named_transformers_;">
            named_transformers_: :class:`~sklearn.utils.Bunch`<br><br>Read-only attribute to access any transformer by given name.<br>Keys are transformer names and values are the fitted transformer<br>objects.</span>
        </a>
    </td>
           <td class="fitted-att-type">Bunch</td>
           <td>{&#x27;numericas&#x27;:...&#x27;one-to-one&#x27;)}</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-output_indices_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=output_indices_,-dict">
            output_indices_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-output_indices_;">
            output_indices_: dict<br><br>A dictionary from each transformer name to a slice, where the slice<br>corresponds to indices in the transformed output. This is useful to<br>inspect which transformer is responsible for which transformed<br>feature(s).<br><br>.. versionadded:: 1.0</span>
        </a>
    </td>
           <td class="fitted-att-type">dict</td>
           <td>{&#x27;ca...as&#x27;: slice(12, 30, None), &#x27;nu...as&#x27;: slice(0, 12, None), &#x27;re...er&#x27;: slice(0, 0, None)}</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-sparse_output_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=sparse_output_,-bool">
            sparse_output_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-sparse_output_;">
            sparse_output_: bool<br><br>Boolean flag indicating whether the output of ``transform`` is a<br>sparse matrix or a dense numpy array, which depends on the output<br>of the individual transformers and the `sparse_threshold` keyword.</span>
        </a>
    </td>
           <td class="fitted-att-type">bool</td>
           <td>False</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-transformers_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=transformers_,-list">
            transformers_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-transformers_;">
            transformers_: list<br><br>The collection of fitted transformers as tuples of (name,<br>fitted_transformer, column). `fitted_transformer` can be an estimator,<br>or `&#x27;drop&#x27;`; `&#x27;passthrough&#x27;` is replaced with an equivalent<br>:class:`~sklearn.preprocessing.FunctionTransformer`. In case there were<br>no columns selected, this will be the unfitted transformer. If there<br>are remaining columns, the final element is a tuple of the form:<br>(&#x27;remainder&#x27;, transformer, remaining_columns) corresponding to the<br>``remainder`` parameter. If there are remaining columns, then<br>``len(transformers_)==len(transformers)+1``, otherwise<br>``len(transformers_)==len(transformers)``.<br><br>.. versionadded:: 1.7<br>    The format of the remaining columns now attempts to match that of the other<br>    transformers: if all columns were provided as column names (`str`), the<br>    remaining columns are stored as column names; if all columns were provided<br>    as mask arrays (`bool`), so are the remaining columns; in all other cases<br>    the remaining columns are stored as indices (`int`).</span>
        </a>
    </td>
           <td class="fitted-att-type">list</td>
           <td>[(&#x27;nu...as&#x27;, StandardScaler(), [&#x27;Pr...e)&#x27;, &#x27;Ad...de&#x27;, &#x27;Ag...nt&#x27;, &#x27;Cu...d)&#x27;, ...]), (&#x27;ca...as&#x27;, FunctionTrans...=&#x27;one-to-one&#x27;), [&#x27;Ma...us&#x27;, &#x27;Ap...de&#x27;, &#x27;Ap...er&#x27;, &#x27;Course&#x27;, ...])]</td>


       </tr>

                    </tbody>
                </table>
            </details>
        </div>
    </div></div></div><div class="sk-parallel"><div class="sk-parallel-item"><div class="sk-item"><div class="sk-label-container"><div class="sk-label fitted sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-21" type="checkbox" ><label for="sk-estimator-id-21" class="sk-toggleable__label fitted sk-toggleable__label-arrow"><div><div>numericas</div></div></label><div class="sk-toggleable__content fitted" data-param-prefix="normalizacion__numericas__"><pre>[&#x27;Previous qualification (grade)&#x27;, &#x27;Admission grade&#x27;, &#x27;Age at enrollment&#x27;, &#x27;Curricular units 1st sem (credited)&#x27;, &#x27;Curricular units 1st sem (enrolled)&#x27;, &#x27;Curricular units 1st sem (evaluations)&#x27;, &#x27;Curricular units 1st sem (approved)&#x27;, &#x27;Curricular units 1st sem (grade)&#x27;, &#x27;Curricular units 1st sem (without evaluations)&#x27;, &#x27;Unemployment rate&#x27;, &#x27;Inflation rate&#x27;, &#x27;GDP&#x27;]</pre></div></div></div><div class="sk-serial"><div class="sk-item"><div class="sk-estimator fitted sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-22" type="checkbox" ><label for="sk-estimator-id-22" class="sk-toggleable__label fitted sk-toggleable__label-arrow"><div><div>StandardScaler</div></div><div><a class="sk-estimator-doc-link fitted" rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.StandardScaler.html">?<span>Documentation for StandardScaler</span></a></div></label><div class="sk-toggleable__content fitted" data-param-prefix="normalizacion__numericas__">
        <div class="estimator-table">
            <details>
                <summary>Parameters</summary>
                <table class="parameters-table">
                  <tbody>

        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy copy to clipboard"
                 onclick="copyToClipboard('copy',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-copy;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.StandardScaler.html#:~:text=copy,-bool%2C%20default%3DTrue">
            copy
            <span class="param-doc-description"
            style="position-anchor: --doc-link-copy;">
            copy: bool, default=True<br><br>If False, try to avoid a copy and do inplace scaling instead.<br>This is not guaranteed to always work inplace; e.g. if the data is<br>not a NumPy array or scipy.sparse CSR matrix, a copy may still be<br>returned.</span>
        </a>
    </td>
            <td class="value">True</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy with_mean to clipboard"
                 onclick="copyToClipboard('with_mean',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-with_mean;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.StandardScaler.html#:~:text=with_mean,-bool%2C%20default%3DTrue">
            with_mean
            <span class="param-doc-description"
            style="position-anchor: --doc-link-with_mean;">
            with_mean: bool, default=True<br><br>If True, center the data before scaling.<br>This does not work (and will raise an exception) when attempted on<br>sparse matrices, because centering them entails building a dense<br>matrix which in common use cases is likely to be too large to fit in<br>memory.</span>
        </a>
    </td>
            <td class="value">True</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy with_std to clipboard"
                 onclick="copyToClipboard('with_std',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-with_std;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.StandardScaler.html#:~:text=with_std,-bool%2C%20default%3DTrue">
            with_std
            <span class="param-doc-description"
            style="position-anchor: --doc-link-with_std;">
            with_std: bool, default=True<br><br>If True, scale the data to unit variance (or equivalently,<br>unit standard deviation).</span>
        </a>
    </td>
            <td class="value">True</td>
        </tr>

                  </tbody>
                </table>
            </details>
        </div>

        <div class="estimator-table">
            <details>
                <summary>Fitted attributes</summary>
                <table class="parameters-table">
                    <tbody>
                        <tr>
                        <th>Name</th>
                        <th>Type</th>
                        <th>Value</th>
                        </tr>

       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-feature_names_in_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.StandardScaler.html#:~:text=feature_names_in_,-ndarray%20of%20shape%20%28n_features_in_%2C%29">
            feature_names_in_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-feature_names_in_;">
            feature_names_in_: ndarray of shape (`n_features_in_`,)<br><br>Names of features seen during :term:`fit`. Defined only when `X`<br>has feature names that are all strings.<br><br>.. versionadded:: 1.0</span>
        </a>
    </td>
           <td class="fitted-att-type">ndarray[object](12,)</td>
           <td>[&#x27;Previous qualification (grade)&#x27;,&#x27;Admission grade&#x27;,&#x27;Age at enrollment&#x27;,
 ...,&#x27;Unemployment rate&#x27;,&#x27;Inflation rate&#x27;,&#x27;GDP&#x27;]</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-mean_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.StandardScaler.html#:~:text=mean_,-ndarray%20of%20shape%20%28n_features%2C%29%20or%20None">
            mean_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-mean_;">
            mean_: ndarray of shape (n_features,) or None<br><br>The mean value for each feature in the training set.<br>Equal to ``None`` when ``with_mean=False`` and ``with_std=False``.</span>
        </a>
    </td>
           <td class="fitted-att-type">ndarray[float64](12,)</td>
           <td>[132.25,126.34, 23.37,..., 11.56,  1.24,  0.  ]</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-n_features_in_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.StandardScaler.html#:~:text=n_features_in_,-int">
            n_features_in_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-n_features_in_;">
            n_features_in_: int<br><br>Number of features seen during :term:`fit`.<br><br>.. versionadded:: 0.24</span>
        </a>
    </td>
           <td class="fitted-att-type">int</td>
           <td>12</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-n_samples_seen_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.StandardScaler.html#:~:text=n_samples_seen_,-int%20or%20ndarray%20of%20shape%20%28n_features%2C%29">
            n_samples_seen_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-n_samples_seen_;">
            n_samples_seen_: int or ndarray of shape (n_features,)<br><br>The number of samples processed by the estimator for each feature.<br>If there are no missing samples, the ``n_samples_seen`` will be an<br>integer, otherwise it will be an array of dtype int. If<br>`sample_weights` are used it will be a float (if no missing data)<br>or an array of dtype float that sums the weights seen so far.<br>Will be reset on new calls to fit, but increments across<br>``partial_fit`` calls.</span>
        </a>
    </td>
           <td class="fitted-att-type">float64</td>
           <td>3367</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-scale_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.StandardScaler.html#:~:text=scale_,-ndarray%20of%20shape%20%28n_features%2C%29%20or%20None">
            scale_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-scale_;">
            scale_: ndarray of shape (n_features,) or None<br><br>Per feature relative scaling of the data to achieve zero mean and unit<br>variance. Generally this is calculated using `np.sqrt(var_)`. If a<br>variance is zero, we can&#x27;t achieve unit variance, and the data is left<br>as-is, giving a scaling factor of 1. `scale_` is equal to `None`<br>when `with_std=False`.<br><br>.. versionadded:: 0.17<br>   *scale_*</span>
        </a>
    </td>
           <td class="fitted-att-type">ndarray[float64](12,)</td>
           <td>[13.03,14.06, 7.66,..., 2.67, 1.38, 2.26]</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-var_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.StandardScaler.html#:~:text=var_,-ndarray%20of%20shape%20%28n_features%2C%29%20or%20None">
            var_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-var_;">
            var_: ndarray of shape (n_features,) or None<br><br>The variance for each feature in the training set. Used to compute<br>`scale_`. Equal to ``None`` when ``with_mean=False`` and<br>``with_std=False``.</span>
        </a>
    </td>
           <td class="fitted-att-type">ndarray[float64](12,)</td>
           <td>[169.77,197.67, 58.74,...,  7.12,  1.91,  5.1 ]</td>


       </tr>

                    </tbody>
                </table>
            </details>
        </div>
    </div></div></div>
        <div class="features fitted">
          <details>
            <summary>
              <div class="arrow"></div>
              <div>12 features</div>
              <div class="image-container">
                <button type="button" class="copy-paste-icon"
                  title="Copy output features (max 100)"
                  aria-label="Copy output features (max 100)"
                  onclick="
                  event.stopPropagation();
                  event.preventDefault();
                  copyFeatureNamesToClipboard(this);
                  "
                >
                </button>
              </div>
            </summary>
            <div class="features-container">
                <table class="features-table">
                  <tbody>

        <tr>
          <td>Previous qualification (grade)</td>
        </tr>


        <tr>
          <td>Admission grade</td>
        </tr>


        <tr>
          <td>Age at enrollment</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (credited)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (enrolled)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (evaluations)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (approved)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (grade)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (without evaluations)</td>
        </tr>


        <tr>
          <td>Unemployment rate</td>
        </tr>


        <tr>
          <td>Inflation rate</td>
        </tr>


        <tr>
          <td>GDP</td>
        </tr>


                  </tbody>
                </table>
            </div>
          </details>
        </div>
    </div></div></div><div class="sk-parallel-item"><div class="sk-item"><div class="sk-label-container"><div class="sk-label fitted sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-23" type="checkbox" ><label for="sk-estimator-id-23" class="sk-toggleable__label fitted sk-toggleable__label-arrow"><div><div>categoricas</div></div></label><div class="sk-toggleable__content fitted" data-param-prefix="normalizacion__categoricas__"><pre>[&#x27;Marital status&#x27;, &#x27;Application mode&#x27;, &#x27;Application order&#x27;, &#x27;Course&#x27;, &#x27;Daytime/evening attendance&#x27;, &#x27;Previous qualification&#x27;, &#x27;Nacionality&#x27;, &quot;Mother&#x27;s qualification&quot;, &quot;Father&#x27;s qualification&quot;, &quot;Mother&#x27;s occupation&quot;, &quot;Father&#x27;s occupation&quot;, &#x27;Displaced&#x27;, &#x27;Educational special needs&#x27;, &#x27;Debtor&#x27;, &#x27;Tuition fees up to date&#x27;, &#x27;Gender&#x27;, &#x27;Scholarship holder&#x27;, &#x27;International&#x27;]</pre></div></div></div><div class="sk-serial"><div class="sk-item"><div class="sk-estimator fitted sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-24" type="checkbox" ><label for="sk-estimator-id-24" class="sk-toggleable__label fitted "><div><div>passthrough</div></div><div><a class="sk-estimator-doc-link fitted" rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.FunctionTransformer.html">?<span>Documentation for FunctionTransformer</span></a></div></label><div class="sk-toggleable__content fitted" data-param-prefix="normalizacion__categoricas__"><pre></pre></div></div></div>
        <div class="features fitted">
          <details>
            <summary>
              <div class="arrow"></div>
              <div>18 features</div>
              <div class="image-container">
                <button type="button" class="copy-paste-icon"
                  title="Copy output features (max 100)"
                  aria-label="Copy output features (max 100)"
                  onclick="
                  event.stopPropagation();
                  event.preventDefault();
                  copyFeatureNamesToClipboard(this);
                  "
                >
                </button>
              </div>
            </summary>
            <div class="features-container">
                <table class="features-table">
                  <tbody>

        <tr>
          <td>Marital status</td>
        </tr>


        <tr>
          <td>Application mode</td>
        </tr>


        <tr>
          <td>Application order</td>
        </tr>


        <tr>
          <td>Course</td>
        </tr>


        <tr>
          <td>Daytime/evening attendance</td>
        </tr>


        <tr>
          <td>Previous qualification</td>
        </tr>


        <tr>
          <td>Nacionality</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation</td>
        </tr>


        <tr>
          <td>Displaced</td>
        </tr>


        <tr>
          <td>Educational special needs</td>
        </tr>


        <tr>
          <td>Debtor</td>
        </tr>


        <tr>
          <td>Tuition fees up to date</td>
        </tr>


        <tr>
          <td>Gender</td>
        </tr>


        <tr>
          <td>Scholarship holder</td>
        </tr>


        <tr>
          <td>International</td>
        </tr>


                  </tbody>
                </table>
            </div>
          </details>
        </div>
    </div></div></div></div><div class='total_features'>
        <div class="features fitted">
          <details>
            <summary>
              <div class="arrow"></div>
              <div>30 features</div>
              <div class="image-container">
                <button type="button" class="copy-paste-icon"
                  title="Copy output features (max 100)"
                  aria-label="Copy output features (max 100)"
                  onclick="
                  event.stopPropagation();
                  event.preventDefault();
                  copyFeatureNamesToClipboard(this);
                  "
                >
                </button>
              </div>
            </summary>
            <div class="features-container">
                <table class="features-table">
                  <tbody>

        <tr>
          <td>Previous qualification (grade)</td>
        </tr>


        <tr>
          <td>Admission grade</td>
        </tr>


        <tr>
          <td>Age at enrollment</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (credited)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (enrolled)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (evaluations)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (approved)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (grade)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (without evaluations)</td>
        </tr>


        <tr>
          <td>Unemployment rate</td>
        </tr>


        <tr>
          <td>Inflation rate</td>
        </tr>


        <tr>
          <td>GDP</td>
        </tr>


        <tr>
          <td>Marital status</td>
        </tr>


        <tr>
          <td>Application mode</td>
        </tr>


        <tr>
          <td>Application order</td>
        </tr>


        <tr>
          <td>Course</td>
        </tr>


        <tr>
          <td>Daytime/evening attendance</td>
        </tr>


        <tr>
          <td>Previous qualification</td>
        </tr>


        <tr>
          <td>Nacionality</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation</td>
        </tr>


        <tr>
          <td>Displaced</td>
        </tr>


        <tr>
          <td>Educational special needs</td>
        </tr>


        <tr>
          <td>Debtor</td>
        </tr>


        <tr>
          <td>Tuition fees up to date</td>
        </tr>


        <tr>
          <td>Gender</td>
        </tr>


        <tr>
          <td>Scholarship holder</td>
        </tr>


        <tr>
          <td>International</td>
        </tr>


                  </tbody>
                </table>
            </div>
          </details>
        </div>
    </div></div><div class="sk-item"><div class="sk-estimator fitted sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-25" type="checkbox" ><label for="sk-estimator-id-25" class="sk-toggleable__label fitted sk-toggleable__label-arrow"><div><div>SMOTENC</div></div></label><div class="sk-toggleable__content fitted" data-param-prefix="balanceo__">
        <div class="estimator-table">
            <details>
                <summary>Parameters</summary>
                <table class="parameters-table">
                  <tbody>

        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy categorical_features to clipboard"
                 onclick="copyToClipboard('categorical_features',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">categorical_features</td>
            <td class="value">[&#x27;Marital status&#x27;, &#x27;Application mode&#x27;, ...]</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy random_state to clipboard"
                 onclick="copyToClipboard('random_state',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">random_state</td>
            <td class="value">42</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy categorical_encoder to clipboard"
                 onclick="copyToClipboard('categorical_encoder',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">categorical_encoder</td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy sampling_strategy to clipboard"
                 onclick="copyToClipboard('sampling_strategy',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">sampling_strategy</td>
            <td class="value">&#x27;auto&#x27;</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy k_neighbors to clipboard"
                 onclick="copyToClipboard('k_neighbors',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">k_neighbors</td>
            <td class="value">5</td>
        </tr>

                  </tbody>
                </table>
            </details>
        </div>

        <div class="estimator-table">
            <details>
                <summary>Fitted attributes</summary>
                <table class="parameters-table">
                    <tbody>
                        <tr>
                        <th>Name</th>
                        <th>Type</th>
                        <th>Value</th>
                        </tr>

       <tr class="default">
           <td class="param"><a class="param-doc-link" style="text-decoration:none;">categorical_encoder_</a></td>
           <td class="fitted-att-type">OneHotEncoder</td>
           <td>OneHotEncoder...nown=&#x27;ignore&#x27;)</td>


       </tr>


       <tr class="default">
           <td class="param"><a class="param-doc-link" style="text-decoration:none;">categorical_features_</a></td>
           <td class="fitted-att-type">ndarray[int64](18,)</td>
           <td>[12,13,14,...,27,28,29]</td>


       </tr>


       <tr class="default">
           <td class="param"><a class="param-doc-link" style="text-decoration:none;">continuous_features_</a></td>
           <td class="fitted-att-type">ndarray[int64](12,)</td>
           <td>[ 0, 1, 2,..., 9,10,11]</td>


       </tr>


       <tr class="default">
           <td class="param"><a class="param-doc-link" style="text-decoration:none;">feature_names_in_</a></td>
           <td class="fitted-att-type">ndarray[object](30,)</td>
           <td>[&#x27;Previous qualification (grade)&#x27;,&#x27;Admission grade&#x27;,&#x27;Age at enrollment&#x27;,
 ...,&#x27;Gender&#x27;,&#x27;Scholarship holder&#x27;,&#x27;International&#x27;]</td>


       </tr>


       <tr class="default">
           <td class="param"><a class="param-doc-link" style="text-decoration:none;">median_std_</a></td>
           <td class="fitted-att-type">dict</td>
           <td>{np.int64(1): np.float64(1.0229094836706434)}</td>


       </tr>


       <tr class="default">
           <td class="param"><a class="param-doc-link" style="text-decoration:none;">n_features_</a></td>
           <td class="fitted-att-type">int</td>
           <td>30</td>


       </tr>


       <tr class="default">
           <td class="param"><a class="param-doc-link" style="text-decoration:none;">n_features_in_</a></td>
           <td class="fitted-att-type">int</td>
           <td>30</td>


       </tr>


       <tr class="default">
           <td class="param"><a class="param-doc-link" style="text-decoration:none;">nn_k_</a></td>
           <td class="fitted-att-type">NearestNeighbors</td>
           <td>NearestNeighb...n_neighbors=6)</td>


       </tr>


       <tr class="default">
           <td class="param"><a class="param-doc-link" style="text-decoration:none;">sampling_strategy_</a></td>
           <td class="fitted-att-type">OrderedDict</td>
           <td>OrderedDict({....int64(1225)})</td>


       </tr>

                    </tbody>
                </table>
            </details>
        </div>
    </div></div></div>
        <div class="features fitted">
          <details>
            <summary>
              <div class="arrow"></div>
              <div>30 features</div>
              <div class="image-container">
                <button type="button" class="copy-paste-icon"
                  title="Copy output features (max 100)"
                  aria-label="Copy output features (max 100)"
                  onclick="
                  event.stopPropagation();
                  event.preventDefault();
                  copyFeatureNamesToClipboard(this);
                  "
                >
                </button>
              </div>
            </summary>
            <div class="features-container">
                <table class="features-table">
                  <tbody>

        <tr>
          <td>Previous qualification (grade)</td>
        </tr>


        <tr>
          <td>Admission grade</td>
        </tr>


        <tr>
          <td>Age at enrollment</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (credited)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (enrolled)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (evaluations)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (approved)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (grade)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (without evaluations)</td>
        </tr>


        <tr>
          <td>Unemployment rate</td>
        </tr>


        <tr>
          <td>Inflation rate</td>
        </tr>


        <tr>
          <td>GDP</td>
        </tr>


        <tr>
          <td>Marital status</td>
        </tr>


        <tr>
          <td>Application mode</td>
        </tr>


        <tr>
          <td>Application order</td>
        </tr>


        <tr>
          <td>Course</td>
        </tr>


        <tr>
          <td>Daytime/evening attendance</td>
        </tr>


        <tr>
          <td>Previous qualification</td>
        </tr>


        <tr>
          <td>Nacionality</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation</td>
        </tr>


        <tr>
          <td>Displaced</td>
        </tr>


        <tr>
          <td>Educational special needs</td>
        </tr>


        <tr>
          <td>Debtor</td>
        </tr>


        <tr>
          <td>Tuition fees up to date</td>
        </tr>


        <tr>
          <td>Gender</td>
        </tr>


        <tr>
          <td>Scholarship holder</td>
        </tr>


        <tr>
          <td>International</td>
        </tr>


                  </tbody>
                </table>
            </div>
          </details>
        </div>
    <div class="sk-item sk-dashed-wrapped"><div class="sk-label-container"><div class="sk-label fitted sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-26" type="checkbox" ><label for="sk-estimator-id-26" class="sk-toggleable__label fitted sk-toggleable__label-arrow"><div><div>dummies: ColumnTransformer</div></div><div><a class="sk-estimator-doc-link fitted" rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html">?<span>Documentation for dummies: ColumnTransformer</span></a></div></label><div class="sk-toggleable__content fitted" data-param-prefix="dummies__">
        <div class="estimator-table">
            <details>
                <summary>Parameters</summary>
                <table class="parameters-table">
                  <tbody>

        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy transformers to clipboard"
                 onclick="copyToClipboard('transformers',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-transformers;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=transformers,-list%20of%20tuples">
            transformers
            <span class="param-doc-description"
            style="position-anchor: --doc-link-transformers;">
            transformers: list of tuples<br><br>List of (name, transformer, columns) tuples specifying the<br>transformer objects to be applied to subsets of the data.<br><br>name : str<br>    Like in Pipeline and FeatureUnion, this allows the transformer and<br>    its parameters to be set using ``set_params`` and searched in grid<br>    search.<br>transformer : {&#x27;drop&#x27;, &#x27;passthrough&#x27;} or estimator<br>    Estimator must support :term:`fit` and :term:`transform`.<br>    Special-cased strings &#x27;drop&#x27; and &#x27;passthrough&#x27; are accepted as<br>    well, to indicate to drop the columns or to pass them through<br>    untransformed, respectively.<br>columns :  str, array-like of str, int, array-like of int,                 array-like of bool, slice or callable<br>    Indexes the data on its second axis. Integers are interpreted as<br>    positional columns, while strings can reference DataFrame columns<br>    by name.  A scalar string or int should be used where<br>    ``transformer`` expects X to be a 1d array-like (vector),<br>    otherwise a 2d array will be passed to the transformer.<br>    A callable is passed the input data `X` and can return any of the<br>    above. To select multiple columns by name or dtype, you can use<br>    :obj:`make_column_selector`.</span>
        </a>
    </td>
            <td class="value">[(&#x27;categoricas&#x27;, ...), (&#x27;numericas&#x27;, ...)]</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy verbose_feature_names_out to clipboard"
                 onclick="copyToClipboard('verbose_feature_names_out',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-verbose_feature_names_out;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=verbose_feature_names_out,-bool%2C%20str%20or%20Callable%5B%5Bstr%2C%20str%5D%2C%20str%5D%2C%20default%3DTrue">
            verbose_feature_names_out
            <span class="param-doc-description"
            style="position-anchor: --doc-link-verbose_feature_names_out;">
            verbose_feature_names_out: bool, str or Callable[[str, str], str], default=True<br><br>- If True, :meth:`ColumnTransformer.get_feature_names_out` will prefix<br>  all feature names with the name of the transformer that generated that<br>  feature. It is equivalent to setting<br>  `verbose_feature_names_out=&quot;{transformer_name}__{feature_name}&quot;`.<br>- If False, :meth:`ColumnTransformer.get_feature_names_out` will not<br>  prefix any feature names and will error if feature names are not<br>  unique.<br>- If ``Callable[[str, str], str]``,<br>  :meth:`ColumnTransformer.get_feature_names_out` will rename all the features<br>  using the name of the transformer. The first argument of the callable is the<br>  transformer name and the second argument is the feature name. The returned<br>  string will be the new feature name.<br>- If ``str``, it must be a string ready for formatting. The given string will<br>  be formatted using two field names: ``transformer_name`` and ``feature_name``.<br>  e.g. ``&quot;{feature_name}__{transformer_name}&quot;``. See :meth:`str.format` method<br>  from the standard library for more info.<br><br>.. versionadded:: 1.0<br><br>.. versionchanged:: 1.6<br>    `verbose_feature_names_out` can be a callable or a string to be formatted.</span>
        </a>
    </td>
            <td class="value">False</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy remainder to clipboard"
                 onclick="copyToClipboard('remainder',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-remainder;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=remainder,-%7B%27drop%27%2C%20%27passthrough%27%7D%20or%20estimator%2C%20default%3D%27drop%27">
            remainder
            <span class="param-doc-description"
            style="position-anchor: --doc-link-remainder;">
            remainder: {&#x27;drop&#x27;, &#x27;passthrough&#x27;} or estimator, default=&#x27;drop&#x27;<br><br>By default, only the specified columns in `transformers` are<br>transformed and combined in the output, and the non-specified<br>columns are dropped. (default of ``&#x27;drop&#x27;``).<br>By specifying ``remainder=&#x27;passthrough&#x27;``, all remaining columns that<br>were not specified in `transformers`, but present in the data passed<br>to `fit` will be automatically passed through. This subset of columns<br>is concatenated with the output of the transformers. For dataframes,<br>extra columns not seen during `fit` will be excluded from the output<br>of `transform`.<br>By setting ``remainder`` to be an estimator, the remaining<br>non-specified columns will use the ``remainder`` estimator. The<br>estimator must support :term:`fit` and :term:`transform`.<br>Note that using this feature requires that the DataFrame columns<br>input at :term:`fit` and :term:`transform` have identical order.</span>
        </a>
    </td>
            <td class="value">&#x27;drop&#x27;</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy sparse_threshold to clipboard"
                 onclick="copyToClipboard('sparse_threshold',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-sparse_threshold;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=sparse_threshold,-float%2C%20default%3D0.3">
            sparse_threshold
            <span class="param-doc-description"
            style="position-anchor: --doc-link-sparse_threshold;">
            sparse_threshold: float, default=0.3<br><br>If the output of the different transformers contains sparse matrices,<br>these will be stacked as a sparse matrix if the overall density is<br>lower than this value. Use ``sparse_threshold=0`` to always return<br>dense.  When the transformed output consists of all dense data, the<br>stacked result will be dense, and this keyword will be ignored.</span>
        </a>
    </td>
            <td class="value">0.3</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy n_jobs to clipboard"
                 onclick="copyToClipboard('n_jobs',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-n_jobs;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=n_jobs,-int%2C%20default%3DNone">
            n_jobs
            <span class="param-doc-description"
            style="position-anchor: --doc-link-n_jobs;">
            n_jobs: int, default=None<br><br>Number of jobs to run in parallel.<br>``None`` means 1 unless in a :obj:`joblib.parallel_backend` context.<br>``-1`` means using all processors. See :term:`Glossary &lt;n_jobs&gt;`<br>for more details.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy transformer_weights to clipboard"
                 onclick="copyToClipboard('transformer_weights',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-transformer_weights;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=transformer_weights,-dict%2C%20default%3DNone">
            transformer_weights
            <span class="param-doc-description"
            style="position-anchor: --doc-link-transformer_weights;">
            transformer_weights: dict, default=None<br><br>Multiplicative weights for features per transformer. The output of the<br>transformer is multiplied by these weights. Keys are transformer names,<br>values the weights.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy verbose to clipboard"
                 onclick="copyToClipboard('verbose',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-verbose;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=verbose,-bool%2C%20default%3DFalse">
            verbose
            <span class="param-doc-description"
            style="position-anchor: --doc-link-verbose;">
            verbose: bool, default=False<br><br>If True, the time elapsed while fitting each transformer will be<br>printed as it is completed.</span>
        </a>
    </td>
            <td class="value">False</td>
        </tr>

                  </tbody>
                </table>
            </details>
        </div>

        <div class="estimator-table">
            <details>
                <summary>Fitted attributes</summary>
                <table class="parameters-table">
                    <tbody>
                        <tr>
                        <th>Name</th>
                        <th>Type</th>
                        <th>Value</th>
                        </tr>

       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-feature_names_in_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=feature_names_in_,-ndarray%20of%20shape%20%28n_features_in_%2C%29">
            feature_names_in_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-feature_names_in_;">
            feature_names_in_: ndarray of shape (`n_features_in_`,)<br><br>Names of features seen during :term:`fit`. Defined only when `X`<br>has feature names that are all strings.<br><br>.. versionadded:: 1.0</span>
        </a>
    </td>
           <td class="fitted-att-type">ndarray[object](30,)</td>
           <td>[&#x27;Previous qualification (grade)&#x27;,&#x27;Admission grade&#x27;,&#x27;Age at enrollment&#x27;,
 ...,&#x27;Gender&#x27;,&#x27;Scholarship holder&#x27;,&#x27;International&#x27;]</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-n_features_in_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=n_features_in_,-int">
            n_features_in_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-n_features_in_;">
            n_features_in_: int<br><br>Number of features seen during :term:`fit`. Only defined if the<br>underlying transformers expose such an attribute when fit.<br><br>.. versionadded:: 0.24</span>
        </a>
    </td>
           <td class="fitted-att-type">int</td>
           <td>30</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-named_transformers_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=named_transformers_,-%3Aclass%3A~sklearn.utils.Bunch">
            named_transformers_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-named_transformers_;">
            named_transformers_: :class:`~sklearn.utils.Bunch`<br><br>Read-only attribute to access any transformer by given name.<br>Keys are transformer names and values are the fitted transformer<br>objects.</span>
        </a>
    </td>
           <td class="fitted-att-type">Bunch</td>
           <td>{&#x27;categoricas...&#x27;one-to-one&#x27;)}</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-output_indices_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=output_indices_,-dict">
            output_indices_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-output_indices_;">
            output_indices_: dict<br><br>A dictionary from each transformer name to a slice, where the slice<br>corresponds to indices in the transformed output. This is useful to<br>inspect which transformer is responsible for which transformed<br>feature(s).<br><br>.. versionadded:: 1.0</span>
        </a>
    </td>
           <td class="fitted-att-type">dict</td>
           <td>{&#x27;ca...as&#x27;: slice(0, 99, None), &#x27;nu...as&#x27;: slice(99, 111, None), &#x27;re...er&#x27;: slice(0, 0, None)}</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-sparse_output_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=sparse_output_,-bool">
            sparse_output_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-sparse_output_;">
            sparse_output_: bool<br><br>Boolean flag indicating whether the output of ``transform`` is a<br>sparse matrix or a dense numpy array, which depends on the output<br>of the individual transformers and the `sparse_threshold` keyword.</span>
        </a>
    </td>
           <td class="fitted-att-type">bool</td>
           <td>False</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-transformers_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.compose.ColumnTransformer.html#:~:text=transformers_,-list">
            transformers_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-transformers_;">
            transformers_: list<br><br>The collection of fitted transformers as tuples of (name,<br>fitted_transformer, column). `fitted_transformer` can be an estimator,<br>or `&#x27;drop&#x27;`; `&#x27;passthrough&#x27;` is replaced with an equivalent<br>:class:`~sklearn.preprocessing.FunctionTransformer`. In case there were<br>no columns selected, this will be the unfitted transformer. If there<br>are remaining columns, the final element is a tuple of the form:<br>(&#x27;remainder&#x27;, transformer, remaining_columns) corresponding to the<br>``remainder`` parameter. If there are remaining columns, then<br>``len(transformers_)==len(transformers)+1``, otherwise<br>``len(transformers_)==len(transformers)``.<br><br>.. versionadded:: 1.7<br>    The format of the remaining columns now attempts to match that of the other<br>    transformers: if all columns were provided as column names (`str`), the<br>    remaining columns are stored as column names; if all columns were provided<br>    as mask arrays (`bool`), so are the remaining columns; in all other cases<br>    the remaining columns are stored as indices (`int`).</span>
        </a>
    </td>
           <td class="fitted-att-type">list</td>
           <td>[(&#x27;ca...as&#x27;, OneHotEncoder..._output=False), [&#x27;Ma...us&#x27;, &#x27;Ap...de&#x27;, &#x27;Ap...er&#x27;, &#x27;Course&#x27;, ...]), (&#x27;nu...as&#x27;, FunctionTrans...=&#x27;one-to-one&#x27;), [&#x27;Pr...e)&#x27;, &#x27;Ad...de&#x27;, &#x27;Ag...nt&#x27;, &#x27;Cu...d)&#x27;, ...])]</td>


       </tr>

                    </tbody>
                </table>
            </details>
        </div>
    </div></div></div><div class="sk-parallel"><div class="sk-parallel-item"><div class="sk-item"><div class="sk-label-container"><div class="sk-label fitted sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-27" type="checkbox" ><label for="sk-estimator-id-27" class="sk-toggleable__label fitted sk-toggleable__label-arrow"><div><div>categoricas</div></div></label><div class="sk-toggleable__content fitted" data-param-prefix="dummies__categoricas__"><pre>[&#x27;Marital status&#x27;, &#x27;Application mode&#x27;, &#x27;Application order&#x27;, &#x27;Course&#x27;, &#x27;Daytime/evening attendance&#x27;, &#x27;Previous qualification&#x27;, &#x27;Nacionality&#x27;, &quot;Mother&#x27;s qualification&quot;, &quot;Father&#x27;s qualification&quot;, &quot;Mother&#x27;s occupation&quot;, &quot;Father&#x27;s occupation&quot;, &#x27;Displaced&#x27;, &#x27;Educational special needs&#x27;, &#x27;Debtor&#x27;, &#x27;Tuition fees up to date&#x27;, &#x27;Gender&#x27;, &#x27;Scholarship holder&#x27;, &#x27;International&#x27;]</pre></div></div></div><div class="sk-serial"><div class="sk-item"><div class="sk-estimator fitted sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-28" type="checkbox" ><label for="sk-estimator-id-28" class="sk-toggleable__label fitted sk-toggleable__label-arrow"><div><div>OneHotEncoder</div></div><div><a class="sk-estimator-doc-link fitted" rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html">?<span>Documentation for OneHotEncoder</span></a></div></label><div class="sk-toggleable__content fitted" data-param-prefix="dummies__categoricas__">
        <div class="estimator-table">
            <details>
                <summary>Parameters</summary>
                <table class="parameters-table">
                  <tbody>

        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy drop to clipboard"
                 onclick="copyToClipboard('drop',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-drop;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=drop,-%7B%27first%27%2C%20%27if_binary%27%7D%20or%20an%20array-like%20of%20shape%20%28n_features%2C%29%2C%20%20%20%20%20%20%20%20%20%20%20%20%20default%3DNone">
            drop
            <span class="param-doc-description"
            style="position-anchor: --doc-link-drop;">
            drop: {&#x27;first&#x27;, &#x27;if_binary&#x27;} or an array-like of shape (n_features,),             default=None<br><br>Specifies a methodology to use to drop one of the categories per<br>feature. This is useful in situations where perfectly collinear<br>features cause problems, such as when feeding the resulting data<br>into an unregularized linear regression model.<br><br>However, dropping one category breaks the symmetry of the original<br>representation and can therefore induce a bias in downstream models,<br>for instance for penalized linear classification or regression models.<br><br>- None : retain all features (the default).<br>- &#x27;first&#x27; : drop the first category in each feature. If only one<br>  category is present, the feature will be dropped entirely.<br>- &#x27;if_binary&#x27; : drop the first category in each feature with two<br>  categories. Features with 1 or more than 2 categories are<br>  left intact.<br>- array : ``drop[i]`` is the category in feature ``X[:, i]`` that<br>  should be dropped.<br><br>When `max_categories` or `min_frequency` is configured to group<br>infrequent categories, the dropping behavior is handled after the<br>grouping.<br><br>.. versionadded:: 0.21<br>   The parameter `drop` was added in 0.21.<br><br>.. versionchanged:: 0.23<br>   The option `drop=&#x27;if_binary&#x27;` was added in 0.23.<br><br>.. versionchanged:: 1.1<br>    Support for dropping infrequent categories.</span>
        </a>
    </td>
            <td class="value">&#x27;if_binary&#x27;</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy sparse_output to clipboard"
                 onclick="copyToClipboard('sparse_output',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-sparse_output;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=sparse_output,-bool%2C%20default%3DTrue">
            sparse_output
            <span class="param-doc-description"
            style="position-anchor: --doc-link-sparse_output;">
            sparse_output: bool, default=True<br><br>When ``True``, it returns a SciPy sparse matrix/array<br>in &quot;Compressed Sparse Row&quot; (CSR) format.<br><br>.. versionadded:: 1.2<br>   `sparse` was renamed to `sparse_output`</span>
        </a>
    </td>
            <td class="value">False</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy handle_unknown to clipboard"
                 onclick="copyToClipboard('handle_unknown',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-handle_unknown;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=handle_unknown,-%7B%27error%27%2C%20%27ignore%27%2C%20%27infrequent_if_exist%27%2C%20%27warn%27%7D%2C%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20%20default%3D%27error%27">
            handle_unknown
            <span class="param-doc-description"
            style="position-anchor: --doc-link-handle_unknown;">
            handle_unknown: {&#x27;error&#x27;, &#x27;ignore&#x27;, &#x27;infrequent_if_exist&#x27;, &#x27;warn&#x27;},                      default=&#x27;error&#x27;<br><br>Specifies the way unknown categories are handled during :meth:`transform`.<br><br>- &#x27;error&#x27; : Raise an error if an unknown category is present during transform.<br>- &#x27;ignore&#x27; : When an unknown category is encountered during<br>  transform, the resulting one-hot encoded columns for this feature<br>  will be all zeros. In the inverse transform, an unknown category<br>  will be denoted as None.<br>- &#x27;infrequent_if_exist&#x27; : When an unknown category is encountered<br>  during transform, the resulting one-hot encoded columns for this<br>  feature will map to the infrequent category if it exists. The<br>  infrequent category will be mapped to the last position in the<br>  encoding. During inverse transform, an unknown category will be<br>  mapped to the category denoted `&#x27;infrequent&#x27;` if it exists. If the<br>  `&#x27;infrequent&#x27;` category does not exist, then :meth:`transform` and<br>  :meth:`inverse_transform` will handle an unknown category as with<br>  `handle_unknown=&#x27;ignore&#x27;`. Infrequent categories exist based on<br>  `min_frequency` and `max_categories`. Read more in the<br>  :ref:`User Guide &lt;encoder_infrequent_categories&gt;`.<br>- &#x27;warn&#x27; : When an unknown category is encountered during transform<br>  a warning is issued, and the encoding then proceeds as described for<br>  `handle_unknown=&quot;infrequent_if_exist&quot;`.<br><br>.. versionchanged:: 1.1<br>    `&#x27;infrequent_if_exist&#x27;` was added to automatically handle unknown<br>    categories and infrequent categories.<br><br>.. versionadded:: 1.6<br>   The option `&quot;warn&quot;` was added in 1.6.</span>
        </a>
    </td>
            <td class="value">&#x27;infrequent_if_exist&#x27;</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy min_frequency to clipboard"
                 onclick="copyToClipboard('min_frequency',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-min_frequency;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=min_frequency,-int%20or%20float%2C%20default%3DNone">
            min_frequency
            <span class="param-doc-description"
            style="position-anchor: --doc-link-min_frequency;">
            min_frequency: int or float, default=None<br><br>Specifies the minimum frequency below which a category will be<br>considered infrequent.<br><br>- If `int`, categories with a smaller cardinality will be considered<br>  infrequent.<br><br>- If `float`, categories with a smaller cardinality than<br>  `min_frequency * n_samples`  will be considered infrequent.<br><br>.. versionadded:: 1.1<br>    Read more in the :ref:`User Guide &lt;encoder_infrequent_categories&gt;`.</span>
        </a>
    </td>
            <td class="value">30</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy categories to clipboard"
                 onclick="copyToClipboard('categories',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-categories;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=categories,-%27auto%27%20or%20a%20list%20of%20array-like%2C%20default%3D%27auto%27">
            categories
            <span class="param-doc-description"
            style="position-anchor: --doc-link-categories;">
            categories: &#x27;auto&#x27; or a list of array-like, default=&#x27;auto&#x27;<br><br>Categories (unique values) per feature:<br><br>- &#x27;auto&#x27; : Determine categories automatically from the training data.<br>- list : ``categories[i]`` holds the categories expected in the ith<br>  column. The passed categories should not mix strings and numeric<br>  values within a single feature, and should be sorted in case of<br>  numeric values.<br><br>The used categories can be found in the ``categories_`` attribute.<br><br>.. versionadded:: 0.20</span>
        </a>
    </td>
            <td class="value">&#x27;auto&#x27;</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy dtype to clipboard"
                 onclick="copyToClipboard('dtype',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-dtype;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=dtype,-number%20type%2C%20default%3Dnp.float64">
            dtype
            <span class="param-doc-description"
            style="position-anchor: --doc-link-dtype;">
            dtype: number type, default=np.float64<br><br>Desired dtype of output.</span>
        </a>
    </td>
            <td class="value">&lt;class &#x27;numpy.float64&#x27;&gt;</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy max_categories to clipboard"
                 onclick="copyToClipboard('max_categories',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-max_categories;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=max_categories,-int%2C%20default%3DNone">
            max_categories
            <span class="param-doc-description"
            style="position-anchor: --doc-link-max_categories;">
            max_categories: int, default=None<br><br>Specifies an upper limit to the number of output features for each input<br>feature when considering infrequent categories. If there are infrequent<br>categories, `max_categories` includes the category representing the<br>infrequent categories along with the frequent categories. If `None`,<br>there is no limit to the number of output features.<br><br>.. versionadded:: 1.1<br>    Read more in the :ref:`User Guide &lt;encoder_infrequent_categories&gt;`.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy feature_name_combiner to clipboard"
                 onclick="copyToClipboard('feature_name_combiner',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-feature_name_combiner;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=feature_name_combiner,-%22concat%22%20or%20callable%2C%20default%3D%22concat%22">
            feature_name_combiner
            <span class="param-doc-description"
            style="position-anchor: --doc-link-feature_name_combiner;">
            feature_name_combiner: &quot;concat&quot; or callable, default=&quot;concat&quot;<br><br>Callable with signature `def callable(input_feature, category)` that returns a<br>string. This is used to create feature names to be returned by<br>:meth:`get_feature_names_out`.<br><br>`&quot;concat&quot;` concatenates encoded feature name and category with<br>`feature + &quot;_&quot; + str(category)`.E.g. feature X with values 1, 6, 7 create<br>feature names `X_1, X_6, X_7`.<br><br>.. versionadded:: 1.3</span>
        </a>
    </td>
            <td class="value">&#x27;concat&#x27;</td>
        </tr>

                  </tbody>
                </table>
            </details>
        </div>

        <div class="estimator-table">
            <details>
                <summary>Fitted attributes</summary>
                <table class="parameters-table">
                    <tbody>
                        <tr>
                        <th>Name</th>
                        <th>Type</th>
                        <th>Value</th>
                        </tr>

       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-categories_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=categories_,-list%20of%20arrays">
            categories_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-categories_;">
            categories_: list of arrays<br><br>The categories of each feature determined during fitting<br>(in order of the features in X and corresponding with the output<br>of ``transform``). This includes the category specified in ``drop``<br>(if any).</span>
        </a>
    </td>
           <td class="fitted-att-type">list</td>
           <td>[array([&#x27;1&#x27;, &#x27;... dtype=object), array([&#x27;1&#x27;, &#x27;... dtype=object), array([0, 1, ...], dtype=int8), array([&#x27;33&#x27;, ... dtype=object), ...]</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-drop_idx_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=drop_idx_,-array%20of%20shape%20%28n_features%2C%29">
            drop_idx_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-drop_idx_;">
            drop_idx_: array of shape (n_features,)<br><br>- ``drop_idx_[i]`` is the index in ``categories_[i]`` of the category<br>  to be dropped for each feature.<br>- ``drop_idx_[i] = None`` if no category is to be dropped from the<br>  feature with index ``i``, e.g. when `drop=&#x27;if_binary&#x27;` and the<br>  feature isn&#x27;t binary.<br>- ``drop_idx_ = None`` if all the transformed features will be<br>  retained.<br><br>If infrequent categories are enabled by setting `min_frequency` or<br>`max_categories` to a non-default value and `drop_idx[i]` corresponds<br>to an infrequent category, then the entire infrequent category is<br>dropped.<br><br>.. versionchanged:: 0.23<br>   Added the possibility to contain `None` values.</span>
        </a>
    </td>
           <td class="fitted-att-type">ndarray[object](18,)</td>
           <td>[None,None,None,...,0,0,0]</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-feature_names_in_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=feature_names_in_,-ndarray%20of%20shape%20%28n_features_in_%2C%29">
            feature_names_in_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-feature_names_in_;">
            feature_names_in_: ndarray of shape (`n_features_in_`,)<br><br>Names of features seen during :term:`fit`. Defined only when `X`<br>has feature names that are all strings.<br><br>.. versionadded:: 1.0</span>
        </a>
    </td>
           <td class="fitted-att-type">ndarray[object](18,)</td>
           <td>[&#x27;Marital status&#x27;,&#x27;Application mode&#x27;,&#x27;Application order&#x27;,...,&#x27;Gender&#x27;,
 &#x27;Scholarship holder&#x27;,&#x27;International&#x27;]</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-infrequent_categories_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=infrequent_categories_,-list%20of%20ndarray">
            infrequent_categories_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-infrequent_categories_;">
            infrequent_categories_: list of ndarray<br><br>Defined only if infrequent categories are enabled by setting<br>`min_frequency` or `max_categories` to a non-default value.<br>`infrequent_categories_[i]` are the infrequent categories for feature<br>`i`. If the feature `i` has no infrequent categories<br>`infrequent_categories_[i]` is None.<br><br>.. versionadded:: 1.1</span>
        </a>
    </td>
           <td class="fitted-att-type">list</td>
           <td>[array([&#x27;3&#x27;, &#x27;... dtype=object), array([&#x27;10&#x27;, ... dtype=object), array([0, 9], dtype=int8), array([&#x27;33&#x27;], dtype=object), ...]</td>


       </tr>


       <tr class="default">
           <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-n_features_in_;"
            rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.OneHotEncoder.html#:~:text=n_features_in_,-int">
            n_features_in_
            <span class="param-doc-description"
            style="position-anchor: --doc-link-n_features_in_;">
            n_features_in_: int<br><br>Number of features seen during :term:`fit`.<br><br>.. versionadded:: 1.0</span>
        </a>
    </td>
           <td class="fitted-att-type">int</td>
           <td>18</td>


       </tr>

                    </tbody>
                </table>
            </details>
        </div>
    </div></div></div>
        <div class="features fitted">
          <details>
            <summary>
              <div class="arrow"></div>
              <div>99 features</div>
              <div class="image-container">
                <button type="button" class="copy-paste-icon"
                  title="Copy output features (max 100)"
                  aria-label="Copy output features (max 100)"
                  onclick="
                  event.stopPropagation();
                  event.preventDefault();
                  copyFeatureNamesToClipboard(this);
                  "
                >
                </button>
              </div>
            </summary>
            <div class="features-container">
                <table class="features-table">
                  <tbody>

        <tr>
          <td>Marital status_1</td>
        </tr>


        <tr>
          <td>Marital status_2</td>
        </tr>


        <tr>
          <td>Marital status_4</td>
        </tr>


        <tr>
          <td>Marital status_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Application mode_1</td>
        </tr>


        <tr>
          <td>Application mode_17</td>
        </tr>


        <tr>
          <td>Application mode_18</td>
        </tr>


        <tr>
          <td>Application mode_39</td>
        </tr>


        <tr>
          <td>Application mode_42</td>
        </tr>


        <tr>
          <td>Application mode_43</td>
        </tr>


        <tr>
          <td>Application mode_44</td>
        </tr>


        <tr>
          <td>Application mode_51</td>
        </tr>


        <tr>
          <td>Application mode_53</td>
        </tr>


        <tr>
          <td>Application mode_7</td>
        </tr>


        <tr>
          <td>Application mode_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Application order_1</td>
        </tr>


        <tr>
          <td>Application order_2</td>
        </tr>


        <tr>
          <td>Application order_3</td>
        </tr>


        <tr>
          <td>Application order_4</td>
        </tr>


        <tr>
          <td>Application order_5</td>
        </tr>


        <tr>
          <td>Application order_6</td>
        </tr>


        <tr>
          <td>Application order_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Course_8014</td>
        </tr>


        <tr>
          <td>Course_9003</td>
        </tr>


        <tr>
          <td>Course_9070</td>
        </tr>


        <tr>
          <td>Course_9085</td>
        </tr>


        <tr>
          <td>Course_9119</td>
        </tr>


        <tr>
          <td>Course_9130</td>
        </tr>


        <tr>
          <td>Course_9147</td>
        </tr>


        <tr>
          <td>Course_9238</td>
        </tr>


        <tr>
          <td>Course_9254</td>
        </tr>


        <tr>
          <td>Course_9500</td>
        </tr>


        <tr>
          <td>Course_9556</td>
        </tr>


        <tr>
          <td>Course_9670</td>
        </tr>


        <tr>
          <td>Course_9773</td>
        </tr>


        <tr>
          <td>Course_9853</td>
        </tr>


        <tr>
          <td>Course_9991</td>
        </tr>


        <tr>
          <td>Course_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Daytime/evening attendance_1.0</td>
        </tr>


        <tr>
          <td>Previous qualification_1</td>
        </tr>


        <tr>
          <td>Previous qualification_12</td>
        </tr>


        <tr>
          <td>Previous qualification_19</td>
        </tr>


        <tr>
          <td>Previous qualification_3</td>
        </tr>


        <tr>
          <td>Previous qualification_39</td>
        </tr>


        <tr>
          <td>Previous qualification_40</td>
        </tr>


        <tr>
          <td>Previous qualification_42</td>
        </tr>


        <tr>
          <td>Previous qualification_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Nacionality_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_1</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_12</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_19</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_2</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_3</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_34</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_37</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_38</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_4</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_1</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_12</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_19</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_2</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_3</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_34</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_37</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_38</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_4</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_0</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_1</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_2</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_3</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_4</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_5</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_6</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_7</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_9</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_90</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_0</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_1</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_10</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_2</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_3</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_4</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_5</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_6</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_7</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_8</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_9</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_90</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Displaced_1.0</td>
        </tr>


        <tr>
          <td>Educational special needs_1.0</td>
        </tr>


        <tr>
          <td>Debtor_1.0</td>
        </tr>


        <tr>
          <td>Tuition fees up to date_1.0</td>
        </tr>


        <tr>
          <td>Gender_1</td>
        </tr>


        <tr>
          <td>Scholarship holder_1.0</td>
        </tr>


        <tr>
          <td>International_1.0</td>
        </tr>


                  </tbody>
                </table>
            </div>
          </details>
        </div>
    </div></div></div><div class="sk-parallel-item"><div class="sk-item"><div class="sk-label-container"><div class="sk-label fitted sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-29" type="checkbox" ><label for="sk-estimator-id-29" class="sk-toggleable__label fitted sk-toggleable__label-arrow"><div><div>numericas</div></div></label><div class="sk-toggleable__content fitted" data-param-prefix="dummies__numericas__"><pre>[&#x27;Previous qualification (grade)&#x27;, &#x27;Admission grade&#x27;, &#x27;Age at enrollment&#x27;, &#x27;Curricular units 1st sem (credited)&#x27;, &#x27;Curricular units 1st sem (enrolled)&#x27;, &#x27;Curricular units 1st sem (evaluations)&#x27;, &#x27;Curricular units 1st sem (approved)&#x27;, &#x27;Curricular units 1st sem (grade)&#x27;, &#x27;Curricular units 1st sem (without evaluations)&#x27;, &#x27;Unemployment rate&#x27;, &#x27;Inflation rate&#x27;, &#x27;GDP&#x27;]</pre></div></div></div><div class="sk-serial"><div class="sk-item"><div class="sk-estimator fitted sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-30" type="checkbox" ><label for="sk-estimator-id-30" class="sk-toggleable__label fitted "><div><div>passthrough</div></div><div><a class="sk-estimator-doc-link fitted" rel="noreferrer" target="_blank" href="https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.FunctionTransformer.html">?<span>Documentation for FunctionTransformer</span></a></div></label><div class="sk-toggleable__content fitted" data-param-prefix="dummies__numericas__"><pre></pre></div></div></div>
        <div class="features fitted">
          <details>
            <summary>
              <div class="arrow"></div>
              <div>12 features</div>
              <div class="image-container">
                <button type="button" class="copy-paste-icon"
                  title="Copy output features (max 100)"
                  aria-label="Copy output features (max 100)"
                  onclick="
                  event.stopPropagation();
                  event.preventDefault();
                  copyFeatureNamesToClipboard(this);
                  "
                >
                </button>
              </div>
            </summary>
            <div class="features-container">
                <table class="features-table">
                  <tbody>

        <tr>
          <td>Previous qualification (grade)</td>
        </tr>


        <tr>
          <td>Admission grade</td>
        </tr>


        <tr>
          <td>Age at enrollment</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (credited)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (enrolled)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (evaluations)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (approved)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (grade)</td>
        </tr>


        <tr>
          <td>Curricular units 1st sem (without evaluations)</td>
        </tr>


        <tr>
          <td>Unemployment rate</td>
        </tr>


        <tr>
          <td>Inflation rate</td>
        </tr>


        <tr>
          <td>GDP</td>
        </tr>


                  </tbody>
                </table>
            </div>
          </details>
        </div>
    </div></div></div></div><div class='total_features'>
        <div class="features fitted">
          <details>
            <summary>
              <div class="arrow"></div>
              <div>100 of 111 features</div>
              <div class="image-container">
                <button type="button" class="copy-paste-icon"
                  title="Copy output features (max 100)"
                  aria-label="Copy output features (max 100)"
                  onclick="
                  event.stopPropagation();
                  event.preventDefault();
                  copyFeatureNamesToClipboard(this);
                  "
                >
                </button>
              </div>
            </summary>
            <div class="features-container">
                <table class="features-table">
                  <tbody>

        <tr>
          <td>Marital status_1</td>
        </tr>


        <tr>
          <td>Marital status_2</td>
        </tr>


        <tr>
          <td>Marital status_4</td>
        </tr>


        <tr>
          <td>Marital status_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Application mode_1</td>
        </tr>


        <tr>
          <td>Application mode_17</td>
        </tr>


        <tr>
          <td>Application mode_18</td>
        </tr>


        <tr>
          <td>Application mode_39</td>
        </tr>


        <tr>
          <td>Application mode_42</td>
        </tr>


        <tr>
          <td>Application mode_43</td>
        </tr>


        <tr>
          <td>Application mode_44</td>
        </tr>


        <tr>
          <td>Application mode_51</td>
        </tr>


        <tr>
          <td>Application mode_53</td>
        </tr>


        <tr>
          <td>Application mode_7</td>
        </tr>


        <tr>
          <td>Application mode_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Application order_1</td>
        </tr>


        <tr>
          <td>Application order_2</td>
        </tr>


        <tr>
          <td>Application order_3</td>
        </tr>


        <tr>
          <td>Application order_4</td>
        </tr>


        <tr>
          <td>Application order_5</td>
        </tr>


        <tr>
          <td>Application order_6</td>
        </tr>


        <tr>
          <td>Application order_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Course_8014</td>
        </tr>


        <tr>
          <td>Course_9003</td>
        </tr>


        <tr>
          <td>Course_9070</td>
        </tr>


        <tr>
          <td>Course_9085</td>
        </tr>


        <tr>
          <td>Course_9119</td>
        </tr>


        <tr>
          <td>Course_9130</td>
        </tr>


        <tr>
          <td>Course_9147</td>
        </tr>


        <tr>
          <td>Course_9238</td>
        </tr>


        <tr>
          <td>Course_9254</td>
        </tr>


        <tr>
          <td>Course_9500</td>
        </tr>


        <tr>
          <td>Course_9556</td>
        </tr>


        <tr>
          <td>Course_9670</td>
        </tr>


        <tr>
          <td>Course_9773</td>
        </tr>


        <tr>
          <td>Course_9853</td>
        </tr>


        <tr>
          <td>Course_9991</td>
        </tr>


        <tr>
          <td>Course_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Daytime/evening attendance_1.0</td>
        </tr>


        <tr>
          <td>Previous qualification_1</td>
        </tr>


        <tr>
          <td>Previous qualification_12</td>
        </tr>


        <tr>
          <td>Previous qualification_19</td>
        </tr>


        <tr>
          <td>Previous qualification_3</td>
        </tr>


        <tr>
          <td>Previous qualification_39</td>
        </tr>


        <tr>
          <td>Previous qualification_40</td>
        </tr>


        <tr>
          <td>Previous qualification_42</td>
        </tr>


        <tr>
          <td>Previous qualification_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Nacionality_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_1</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_12</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_19</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_2</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_3</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_34</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_37</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_38</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_4</td>
        </tr>


        <tr>
          <td>Mother&#x27;s qualification_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_1</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_12</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_19</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_2</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_3</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_34</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_37</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_38</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_4</td>
        </tr>


        <tr>
          <td>Father&#x27;s qualification_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_0</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_1</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_2</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_3</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_4</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_5</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_6</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_7</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_9</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_90</td>
        </tr>


        <tr>
          <td>Mother&#x27;s occupation_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_0</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_1</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_10</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_2</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_3</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_4</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_5</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_6</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_7</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_8</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_9</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_90</td>
        </tr>


        <tr>
          <td>Father&#x27;s occupation_infrequent_sklearn</td>
        </tr>


        <tr>
          <td>Displaced_1.0</td>
        </tr>


        <tr>
          <td>Educational special needs_1.0</td>
        </tr>


        <tr>
          <td>Debtor_1.0</td>
        </tr>


        <tr>
          <td>Tuition fees up to date_1.0</td>
        </tr>


        <tr>
          <td>Gender_1</td>
        </tr>


        <tr>
          <td>Scholarship holder_1.0</td>
        </tr>


        <tr>
          <td>International_1.0</td>
        </tr>


        <tr>
          <td>Previous qualification (grade)</td>
        </tr>


                  </tbody>
                </table>
            </div>
          </details>
        </div>
    </div></div><div class="sk-item"><div class="sk-estimator fitted sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually sk-global" id="sk-estimator-id-31" type="checkbox" ><label for="sk-estimator-id-31" class="sk-toggleable__label fitted sk-toggleable__label-arrow"><div><div>XGBClassifier</div></div><div><a class="sk-estimator-doc-link fitted" rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier">?<span>Documentation for XGBClassifier</span></a></div></label><div class="sk-toggleable__content fitted" data-param-prefix="modelo__">
        <div class="estimator-table">
            <details>
                <summary>Parameters</summary>
                <table class="parameters-table">
                  <tbody>

        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy base_score to clipboard"
                 onclick="copyToClipboard('base_score',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-base_score;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=base_score,-typing.Union%5Bfloat%2C%20typing.List%5Bfloat%5D%2C%20NoneType%5D">
            base_score
            <span class="param-doc-description"
            style="position-anchor: --doc-link-base_score;">
            base_score: typing.Union[float, typing.List[float], NoneType]<br><br>The initial prediction score of all instances, global bias.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy booster to clipboard"
                 onclick="copyToClipboard('booster',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">booster</td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy callbacks to clipboard"
                 onclick="copyToClipboard('callbacks',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-callbacks;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=callbacks,-typing.Optional%5Btyping.List%5Bxgboost.callback.TrainingCallback%5D%5D">
            callbacks
            <span class="param-doc-description"
            style="position-anchor: --doc-link-callbacks;">
            callbacks: typing.Optional[typing.List[xgboost.callback.TrainingCallback]]<br><br>List of callback functions that are applied at end of each iteration.<br>It is possible to use predefined callbacks by using<br>:ref:`Callback API &lt;callback_api&gt;`.<br><br>.. note::<br><br>   States in callback are not preserved during training, which means callback<br>   objects can not be reused for multiple training sessions without<br>   reinitialization or deepcopy.<br><br>.. code-block:: python<br><br>    for params in parameters_grid:<br>        # be sure to (re)initialize the callbacks before each run<br>        callbacks = [xgb.callback.LearningRateScheduler(custom_rates)]<br>        reg = xgboost.XGBRegressor(**params, callbacks=callbacks)<br>        reg.fit(X, y)</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy colsample_bylevel to clipboard"
                 onclick="copyToClipboard('colsample_bylevel',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-colsample_bylevel;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=colsample_bylevel,-typing.Optional%5Bfloat%5D">
            colsample_bylevel
            <span class="param-doc-description"
            style="position-anchor: --doc-link-colsample_bylevel;">
            colsample_bylevel: typing.Optional[float]<br><br>Subsample ratio of columns for each level.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy colsample_bynode to clipboard"
                 onclick="copyToClipboard('colsample_bynode',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-colsample_bynode;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=colsample_bynode,-typing.Optional%5Bfloat%5D">
            colsample_bynode
            <span class="param-doc-description"
            style="position-anchor: --doc-link-colsample_bynode;">
            colsample_bynode: typing.Optional[float]<br><br>Subsample ratio of columns for each split.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy colsample_bytree to clipboard"
                 onclick="copyToClipboard('colsample_bytree',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-colsample_bytree;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=colsample_bytree,-typing.Optional%5Bfloat%5D">
            colsample_bytree
            <span class="param-doc-description"
            style="position-anchor: --doc-link-colsample_bytree;">
            colsample_bytree: typing.Optional[float]<br><br>Subsample ratio of columns when constructing each tree.</span>
        </a>
    </td>
            <td class="value">0.8</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy device to clipboard"
                 onclick="copyToClipboard('device',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-device;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=device,-typing.Optional%5Bstr%5D">
            device
            <span class="param-doc-description"
            style="position-anchor: --doc-link-device;">
            device: typing.Optional[str]<br><br>.. versionadded:: 2.0.0<br><br>Device ordinal, available options are `cpu`, `cuda`, and `gpu`.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy early_stopping_rounds to clipboard"
                 onclick="copyToClipboard('early_stopping_rounds',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-early_stopping_rounds;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=early_stopping_rounds,-typing.Optional%5Bint%5D">
            early_stopping_rounds
            <span class="param-doc-description"
            style="position-anchor: --doc-link-early_stopping_rounds;">
            early_stopping_rounds: typing.Optional[int]<br><br>.. versionadded:: 1.6.0<br><br>- Activates early stopping. Validation metric needs to improve at least once in<br>  every **early_stopping_rounds** round(s) to continue training.  Requires at<br>  least one item in **eval_set** in :py:meth:`fit`.<br><br>- If early stopping occurs, the model will have two additional attributes:<br>  :py:attr:`best_score` and :py:attr:`best_iteration`. These are used by the<br>  :py:meth:`predict` and :py:meth:`apply` methods to determine the optimal<br>  number of trees during inference. If users want to access the full model<br>  (including trees built after early stopping), they can specify the<br>  `iteration_range` in these inference methods. In addition, other utilities<br>  like model plotting can also use the entire model.<br><br>- If you prefer to discard the trees after `best_iteration`, consider using the<br>  callback function :py:class:`xgboost.callback.EarlyStopping`.<br><br>- If there&#x27;s more than one item in **eval_set**, the last entry will be used for<br>  early stopping.  If there&#x27;s more than one metric in **eval_metric**, the last<br>  metric will be used for early stopping.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy enable_categorical to clipboard"
                 onclick="copyToClipboard('enable_categorical',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-enable_categorical;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=enable_categorical,-bool">
            enable_categorical
            <span class="param-doc-description"
            style="position-anchor: --doc-link-enable_categorical;">
            enable_categorical: bool<br><br>See the same parameter of :py:class:`DMatrix` for details.</span>
        </a>
    </td>
            <td class="value">True</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy eval_metric to clipboard"
                 onclick="copyToClipboard('eval_metric',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-eval_metric;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=eval_metric,-typing.Union%5Bstr%2C%20typing.List%5Btyping.Union%5Bstr%2C%20typing.Callable%5D%5D%2C%20typing.Callable%2C%20NoneType%5D">
            eval_metric
            <span class="param-doc-description"
            style="position-anchor: --doc-link-eval_metric;">
            eval_metric: typing.Union[str, typing.List[typing.Union[str, typing.Callable]], typing.Callable, NoneType]<br><br>.. versionadded:: 1.6.0<br><br>Metric used for monitoring the training result and early stopping.  It can be a<br>string or list of strings as names of predefined metric in XGBoost (See<br>:doc:`/parameter`), one of the metrics in :py:mod:`sklearn.metrics`, or any<br>other user defined metric that looks like `sklearn.metrics`.<br><br>If custom objective is also provided, then custom metric should implement the<br>corresponding reverse link function.<br><br>Unlike the `scoring` parameter commonly used in scikit-learn, when a callable<br>object is provided, it&#x27;s assumed to be a cost function and by default XGBoost<br>will minimize the result during early stopping.<br><br>For advanced usage on Early stopping like directly choosing to maximize instead<br>of minimize, see :py:obj:`xgboost.callback.EarlyStopping`.<br><br>See :doc:`/tutorials/custom_metric_obj` and :ref:`custom-obj-metric` for more<br>information.<br><br>.. code-block:: python<br><br>    from sklearn.datasets import load_diabetes<br>    from sklearn.metrics import mean_absolute_error<br>    X, y = load_diabetes(return_X_y=True)<br>    reg = xgb.XGBRegressor(<br>        tree_method=&quot;hist&quot;,<br>        eval_metric=mean_absolute_error,<br>    )<br>    reg.fit(X, y, eval_set=[(X, y)])</span>
        </a>
    </td>
            <td class="value">&#x27;logloss&#x27;</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy feature_types to clipboard"
                 onclick="copyToClipboard('feature_types',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-feature_types;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=feature_types,-typing.Optional%5Btyping.Sequence%5Bstr%5D%5D">
            feature_types
            <span class="param-doc-description"
            style="position-anchor: --doc-link-feature_types;">
            feature_types: typing.Optional[typing.Sequence[str]]<br><br>.. versionadded:: 1.7.0<br><br>Used for specifying feature types without constructing a dataframe. See<br>the :py:class:`DMatrix` for details.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy feature_weights to clipboard"
                 onclick="copyToClipboard('feature_weights',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-feature_weights;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=feature_weights,-Optional%5BArrayLike%5D">
            feature_weights
            <span class="param-doc-description"
            style="position-anchor: --doc-link-feature_weights;">
            feature_weights: Optional[ArrayLike]<br><br>Weight for each feature, defines the probability of each feature being selected<br>when colsample is being used.  All values must be greater than 0, otherwise a<br>`ValueError` is thrown.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy gamma to clipboard"
                 onclick="copyToClipboard('gamma',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-gamma;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=gamma,-typing.Optional%5Bfloat%5D">
            gamma
            <span class="param-doc-description"
            style="position-anchor: --doc-link-gamma;">
            gamma: typing.Optional[float]<br><br>(min_split_loss) Minimum loss reduction required to make a further partition on<br>a leaf node of the tree.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy grow_policy to clipboard"
                 onclick="copyToClipboard('grow_policy',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-grow_policy;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=grow_policy,-typing.Optional%5Bstr%5D">
            grow_policy
            <span class="param-doc-description"
            style="position-anchor: --doc-link-grow_policy;">
            grow_policy: typing.Optional[str]<br><br>Tree growing policy.<br><br>- depthwise: Favors splitting at nodes closest to the node,<br>- lossguide: Favors splitting at nodes with highest loss change.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy importance_type to clipboard"
                 onclick="copyToClipboard('importance_type',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">importance_type</td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy interaction_constraints to clipboard"
                 onclick="copyToClipboard('interaction_constraints',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-interaction_constraints;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=interaction_constraints,-typing.Union%5Bstr%2C%20typing.List%5Btyping.Tuple%5Bstr%5D%5D%2C%20NoneType%5D">
            interaction_constraints
            <span class="param-doc-description"
            style="position-anchor: --doc-link-interaction_constraints;">
            interaction_constraints: typing.Union[str, typing.List[typing.Tuple[str]], NoneType]<br><br>Constraints for interaction representing permitted interactions.  The<br>constraints must be specified in the form of a nested list, e.g. ``[[0, 1], [2,<br>3, 4]]``, where each inner list is a group of indices of features that are<br>allowed to interact with each other.  See :doc:`tutorial<br>&lt;/tutorials/feature_interaction_constraint&gt;` for more information</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy learning_rate to clipboard"
                 onclick="copyToClipboard('learning_rate',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-learning_rate;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=learning_rate,-typing.Optional%5Bfloat%5D">
            learning_rate
            <span class="param-doc-description"
            style="position-anchor: --doc-link-learning_rate;">
            learning_rate: typing.Optional[float]<br><br>Boosting learning rate (xgb&#x27;s &quot;eta&quot;)</span>
        </a>
    </td>
            <td class="value">0.05</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy max_bin to clipboard"
                 onclick="copyToClipboard('max_bin',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-max_bin;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=max_bin,-typing.Optional%5Bint%5D">
            max_bin
            <span class="param-doc-description"
            style="position-anchor: --doc-link-max_bin;">
            max_bin: typing.Optional[int]<br><br>If using histogram-based algorithm, maximum number of bins per feature</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy max_cat_threshold to clipboard"
                 onclick="copyToClipboard('max_cat_threshold',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-max_cat_threshold;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=max_cat_threshold,-typing.Optional%5Bint%5D">
            max_cat_threshold
            <span class="param-doc-description"
            style="position-anchor: --doc-link-max_cat_threshold;">
            max_cat_threshold: typing.Optional[int]<br><br>.. versionadded:: 1.7.0<br><br>.. note:: This parameter is experimental<br><br>Maximum number of categories considered for each split. Used only by<br>partition-based splits for preventing over-fitting. Also, `enable_categorical`<br>needs to be set to have categorical feature support. See :doc:`Categorical Data<br>&lt;/tutorials/categorical&gt;` and :ref:`cat-param` for details.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy max_cat_to_onehot to clipboard"
                 onclick="copyToClipboard('max_cat_to_onehot',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-max_cat_to_onehot;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=max_cat_to_onehot,-Optional%5Bint%5D">
            max_cat_to_onehot
            <span class="param-doc-description"
            style="position-anchor: --doc-link-max_cat_to_onehot;">
            max_cat_to_onehot: Optional[int]<br><br>.. versionadded:: 1.6.0<br><br>.. note:: This parameter is experimental<br><br>A threshold for deciding whether XGBoost should use one-hot encoding based split<br>for categorical data.  When number of categories is lesser than the threshold<br>then one-hot encoding is chosen, otherwise the categories will be partitioned<br>into children nodes. Also, `enable_categorical` needs to be set to have<br>categorical feature support. See :doc:`Categorical Data<br>&lt;/tutorials/categorical&gt;` and :ref:`cat-param` for details.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy max_delta_step to clipboard"
                 onclick="copyToClipboard('max_delta_step',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-max_delta_step;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=max_delta_step,-typing.Optional%5Bfloat%5D">
            max_delta_step
            <span class="param-doc-description"
            style="position-anchor: --doc-link-max_delta_step;">
            max_delta_step: typing.Optional[float]<br><br>Maximum delta step we allow each tree&#x27;s weight estimation to be.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy max_depth to clipboard"
                 onclick="copyToClipboard('max_depth',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-max_depth;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=max_depth,-%20typing.Optional%5Bint%5D">
            max_depth
            <span class="param-doc-description"
            style="position-anchor: --doc-link-max_depth;">
            max_depth:  typing.Optional[int]<br><br>Maximum tree depth for base learners.</span>
        </a>
    </td>
            <td class="value">2</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy max_leaves to clipboard"
                 onclick="copyToClipboard('max_leaves',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-max_leaves;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=max_leaves,-typing.Optional%5Bint%5D">
            max_leaves
            <span class="param-doc-description"
            style="position-anchor: --doc-link-max_leaves;">
            max_leaves: typing.Optional[int]<br><br>Maximum number of leaves; 0 indicates no limit.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy min_child_weight to clipboard"
                 onclick="copyToClipboard('min_child_weight',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-min_child_weight;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=min_child_weight,-typing.Optional%5Bfloat%5D">
            min_child_weight
            <span class="param-doc-description"
            style="position-anchor: --doc-link-min_child_weight;">
            min_child_weight: typing.Optional[float]<br><br>Minimum sum of instance weight(hessian) needed in a child.</span>
        </a>
    </td>
            <td class="value">1</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy missing to clipboard"
                 onclick="copyToClipboard('missing',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-missing;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=missing,-float">
            missing
            <span class="param-doc-description"
            style="position-anchor: --doc-link-missing;">
            missing: float<br><br>Value in the data which needs to be present as a missing value. Default to<br>:py:data:`numpy.nan`.</span>
        </a>
    </td>
            <td class="value">nan</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy monotone_constraints to clipboard"
                 onclick="copyToClipboard('monotone_constraints',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-monotone_constraints;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=monotone_constraints,-typing.Union%5Btyping.Dict%5Bstr%2C%20int%5D%2C%20str%2C%20NoneType%5D">
            monotone_constraints
            <span class="param-doc-description"
            style="position-anchor: --doc-link-monotone_constraints;">
            monotone_constraints: typing.Union[typing.Dict[str, int], str, NoneType]<br><br>Constraint of variable monotonicity.  See :doc:`tutorial &lt;/tutorials/monotonic&gt;`<br>for more information.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy multi_strategy to clipboard"
                 onclick="copyToClipboard('multi_strategy',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-multi_strategy;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=multi_strategy,-typing.Optional%5Bstr%5D">
            multi_strategy
            <span class="param-doc-description"
            style="position-anchor: --doc-link-multi_strategy;">
            multi_strategy: typing.Optional[str]<br><br>.. versionadded:: 2.0.0<br><br>.. note:: This parameter is working-in-progress.<br><br>The strategy used for training multi-target models, including multi-target<br>regression and multi-class classification. See :doc:`/tutorials/multioutput` for<br>more information.<br><br>- ``one_output_per_tree``: One model for each target.<br>- ``multi_output_tree``:  Use multi-target trees.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy n_estimators to clipboard"
                 onclick="copyToClipboard('n_estimators',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-n_estimators;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=n_estimators,-Optional%5Bint%5D">
            n_estimators
            <span class="param-doc-description"
            style="position-anchor: --doc-link-n_estimators;">
            n_estimators: Optional[int]<br><br>Number of boosting rounds.</span>
        </a>
    </td>
            <td class="value">800</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy n_jobs to clipboard"
                 onclick="copyToClipboard('n_jobs',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-n_jobs;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=n_jobs,-typing.Optional%5Bint%5D">
            n_jobs
            <span class="param-doc-description"
            style="position-anchor: --doc-link-n_jobs;">
            n_jobs: typing.Optional[int]<br><br>Number of parallel threads used to run xgboost.  When used with other<br>Scikit-Learn algorithms like grid search, you may choose which algorithm to<br>parallelize and balance the threads.  Creating thread contention will<br>significantly slow down both algorithms.</span>
        </a>
    </td>
            <td class="value">1</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy num_parallel_tree to clipboard"
                 onclick="copyToClipboard('num_parallel_tree',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">num_parallel_tree</td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy random_state to clipboard"
                 onclick="copyToClipboard('random_state',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-random_state;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=random_state,-typing.Union%5Bnumpy.random.mtrand.RandomState%2C%20numpy.random._generator.Generator%2C%20int%2C%20NoneType%5D">
            random_state
            <span class="param-doc-description"
            style="position-anchor: --doc-link-random_state;">
            random_state: typing.Union[numpy.random.mtrand.RandomState, numpy.random._generator.Generator, int, NoneType]<br><br>Random number seed.<br><br>.. note::<br><br>   Using gblinear booster with shotgun updater is nondeterministic as<br>   it uses Hogwild algorithm.</span>
        </a>
    </td>
            <td class="value">42</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy reg_alpha to clipboard"
                 onclick="copyToClipboard('reg_alpha',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-reg_alpha;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=reg_alpha,-typing.Optional%5Bfloat%5D">
            reg_alpha
            <span class="param-doc-description"
            style="position-anchor: --doc-link-reg_alpha;">
            reg_alpha: typing.Optional[float]<br><br>L1 regularization term on weights (xgb&#x27;s alpha).</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy reg_lambda to clipboard"
                 onclick="copyToClipboard('reg_lambda',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-reg_lambda;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=reg_lambda,-typing.Optional%5Bfloat%5D">
            reg_lambda
            <span class="param-doc-description"
            style="position-anchor: --doc-link-reg_lambda;">
            reg_lambda: typing.Optional[float]<br><br>L2 regularization term on weights (xgb&#x27;s lambda).</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy sampling_method to clipboard"
                 onclick="copyToClipboard('sampling_method',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-sampling_method;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=sampling_method,-typing.Optional%5Bstr%5D">
            sampling_method
            <span class="param-doc-description"
            style="position-anchor: --doc-link-sampling_method;">
            sampling_method: typing.Optional[str]<br><br>Sampling method. Used only by the GPU version of ``hist`` tree method.<br><br>- ``uniform``: Select random training instances uniformly.<br>- ``gradient_based``: Select random training instances with higher probability<br>    when the gradient and hessian are larger. (cf. CatBoost)</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy scale_pos_weight to clipboard"
                 onclick="copyToClipboard('scale_pos_weight',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-scale_pos_weight;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=scale_pos_weight,-typing.Optional%5Bfloat%5D">
            scale_pos_weight
            <span class="param-doc-description"
            style="position-anchor: --doc-link-scale_pos_weight;">
            scale_pos_weight: typing.Optional[float]<br><br>Balancing of positive and negative weights.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy subsample to clipboard"
                 onclick="copyToClipboard('subsample',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-subsample;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=subsample,-typing.Optional%5Bfloat%5D">
            subsample
            <span class="param-doc-description"
            style="position-anchor: --doc-link-subsample;">
            subsample: typing.Optional[float]<br><br>Subsample ratio of the training instance.</span>
        </a>
    </td>
            <td class="value">0.8</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy tree_method to clipboard"
                 onclick="copyToClipboard('tree_method',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-tree_method;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=tree_method,-typing.Optional%5Bstr%5D">
            tree_method
            <span class="param-doc-description"
            style="position-anchor: --doc-link-tree_method;">
            tree_method: typing.Optional[str]<br><br>Specify which tree method to use.  Default to auto.  If this parameter is set to<br>default, XGBoost will choose the most conservative option available.  It&#x27;s<br>recommended to study this option from the parameters document :doc:`tree method<br>&lt;/treemethod&gt;`</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy validate_parameters to clipboard"
                 onclick="copyToClipboard('validate_parameters',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-validate_parameters;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=validate_parameters,-typing.Optional%5Bbool%5D">
            validate_parameters
            <span class="param-doc-description"
            style="position-anchor: --doc-link-validate_parameters;">
            validate_parameters: typing.Optional[bool]<br><br>Give warnings for unknown parameter.</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="user-set">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy verbosity to clipboard"
                 onclick="copyToClipboard('verbosity',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-verbosity;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=verbosity,-typing.Optional%5Bint%5D">
            verbosity
            <span class="param-doc-description"
            style="position-anchor: --doc-link-verbosity;">
            verbosity: typing.Optional[int]<br><br>The degree of verbosity. Valid values are 0 (silent) - 3 (debug).</span>
        </a>
    </td>
            <td class="value">None</td>
        </tr>


        <tr class="default">
            <td><button type="button" class="copy-paste-icon"
                 aria-label="Copy objective to clipboard"
                 onclick="copyToClipboard('objective',
                          this.parentElement.nextElementSibling)"
            ></button></td>
            <td class="param">
        <a class="param-doc-link"
            style="anchor-name: --doc-link-objective;"
            rel="noreferrer" target="_blank" href="https://xgboost.readthedocs.io/en/release_3.4.0/python/python_api.html#xgboost.XGBClassifier#:~:text=objective,-typing.Union%5Bstr%2C%20xgboost.objective.Objective%2C%20xgboost.sklearn._SklObjWProto%2C%20typing.Callable%5B%5Btyping.Any%2C%20typing.Any%5D%2C%20typing.Tuple%5Bnumpy.ndarray%2C%20numpy.ndarray%5D%5D%2C%20NoneType%5D">
            objective
            <span class="param-doc-description"
            style="position-anchor: --doc-link-objective;">
            objective: typing.Union[str, xgboost.objective.Objective, xgboost.sklearn._SklObjWProto, typing.Callable[[typing.Any, typing.Any], typing.Tuple[numpy.ndarray, numpy.ndarray]], NoneType]<br><br>Specify the learning task and the corresponding learning objective or a custom<br>objective to be used.<br><br>For custom objective, see :doc:`/tutorials/custom_metric_obj` and<br>:ref:`custom-obj-metric` for more information, along with the end note for<br>function signatures.</span>
        </a>
    </td>
            <td class="value">&#x27;binary:logistic&#x27;</td>
        </tr>

                  </tbody>
                </table>
            </details>
        </div>

        <div class="estimator-table">
            <details>
                <summary>Fitted attributes</summary>
                <table class="parameters-table">
                    <tbody>
                        <tr>
                        <th>Name</th>
                        <th>Type</th>
                        <th>Value</th>
                        </tr>

       <tr class="default">
           <td class="param"><a class="param-doc-link" style="text-decoration:none;">classes_</a></td>
           <td class="fitted-att-type">ndarray[int64](2,)</td>
           <td>[0,1]</td>


       </tr>


       <tr class="default">
           <td class="param"><a class="param-doc-link" style="text-decoration:none;">feature_importances_</a></td>
           <td class="fitted-att-type">ndarray[float32](111,)</td>
           <td>[0.01,0.  ,0.01,...,0.01,0.01,0.01]</td>


       </tr>


       <tr class="default">
           <td class="param"><a class="param-doc-link" style="text-decoration:none;">feature_names_in_</a></td>
           <td class="fitted-att-type">ndarray[&lt;U46](111,)</td>
           <td>[&#x27;Marital status_1&#x27;,&#x27;Marital status_2&#x27;,&#x27;Marital status_4&#x27;,...,
 &#x27;Unemployment rate&#x27;,&#x27;Inflation rate&#x27;,&#x27;GDP&#x27;]</td>


       </tr>


       <tr class="default">
           <td class="param"><a class="param-doc-link" style="text-decoration:none;">intercept_</a></td>
           <td class="fitted-att-type">ndarray[float32](1,)</td>
           <td>[0.5]</td>


       </tr>


       <tr class="default">
           <td class="param"><a class="param-doc-link" style="text-decoration:none;">n_classes_</a></td>
           <td class="fitted-att-type">int</td>
           <td>2</td>


       </tr>


       <tr class="default">
           <td class="param"><a class="param-doc-link" style="text-decoration:none;">n_features_in_</a></td>
           <td class="fitted-att-type">int</td>
           <td>111</td>


       </tr>

                    </tbody>
                </table>
            </details>
        </div>
    </div></div></div></div></div></div></div><script>/*  Authors: The scikit-learn developers
 SPDX-License-Identifier: BSD-3-Clause
*/

function copyToClipboard(text, element) {
    // Get the parameter prefix from the closest toggleable content
    const toggleableContent = element.closest('.sk-toggleable__content');
    const paramPrefix = toggleableContent ? toggleableContent.dataset.paramPrefix : '';
    const fullParamName = paramPrefix ? `${paramPrefix}${text}` : text;

    const originalStyle = element.style;
    const computedStyle = window.getComputedStyle(element);
    const originalWidth = computedStyle.width;
    const originalHTML = element.innerHTML.replace('Copied!', '');

    navigator.clipboard.writeText(fullParamName)
        .then(() => {
            element.style.width = originalWidth;
            element.style.color = 'green';
            element.innerHTML = "Copied!";

            setTimeout(() => {
                element.innerHTML = originalHTML;
                element.style = originalStyle;
            }, 2000);
        })
        .catch(err => {
            console.error('Failed to copy:', err);
            element.style.color = 'red';
            element.innerHTML = "Failed!";
            setTimeout(() => {
                element.innerHTML = originalHTML;
                element.style = originalStyle;
            }, 2000);
        });
    return false;
}

document.querySelectorAll('.copy-paste-icon').forEach(function(element) {
    const toggleableContent = element.closest('.sk-toggleable__content');
    const paramPrefix = toggleableContent ? toggleableContent.dataset.paramPrefix : '';

    const parent = element.parentElement;
    if (!parent || !parent.nextElementSibling) {
        console.warn('Expected copy-paste icon is missing from the DOM structure');
        return;
    }

    const paramName = element.parentElement.nextElementSibling
        .textContent.trim().split(' ')[0];
    const fullParamName = paramPrefix ? `${paramPrefix}${paramName}` : paramName;

    element.setAttribute('title', fullParamName);
});

/**
 * Copy the list of feature names formatted as a Python list.
 *
 * @param {HTMLElement} element - The copy button inside a `.features` block; its siblings
 *   contain a `details` element and a table containing feature named.
 * @returns {boolean} Always returns `false` so callers can prevent the default click behavior.
 */
function copyFeatureNamesToClipboard(element) {
    var detailsElem = element.closest('.features').querySelector('details');
    var wasOpen = detailsElem.open;
    detailsElem.open = true;
    var content = element.closest('.features').querySelector('tbody')
                  .innerText.trim();
    if (!wasOpen) detailsElem.open = false;
    const rows = content.split('\n').map(row => `    "${row}"`);
    const formattedText = `[\n${rows.join(',\n')},\n]`;
    const originalHTML = element.innerHTML.replace('✔', '');
    const originalStyle = element.style;
    const copyMark = document.createElement('span');
    copyMark.innerHTML = '✔';
    copyMark.style.color = 'blue';
    copyMark.style.fontSize = '1em';

    navigator.clipboard.writeText(formattedText)
        .then(() => {
            element.style.display = 'none';
            element.parentElement.appendChild(copyMark);

            setTimeout(() => {
                copyMark.remove();
                element.innerHTML = originalHTML;
                element.style = originalStyle;
            }, 1000);
        })
        .catch(err => {
            console.error('Failed to copy:', err);
            element.style.color = 'orange';
            element.innerHTML = "Failed!";
            setTimeout(() => {
                element.innerHTML = originalHTML;
                element.style = originalStyle;
            }, 1000);
        });
    return false;
}
/**
 * Adapted from Skrub
 * https://github.com/skrub-data/skrub/blob/403466d1d5d4dc76a7ef569b3f8228db59a31dc3/skrub/_reporting/_data/templates/report.js#L789
 * @returns "light" or "dark"
 */
function detectTheme(element) {
    const body = document.querySelector('body');

    // Check VSCode theme
    const themeKindAttr = body.getAttribute('data-vscode-theme-kind');
    const themeNameAttr = body.getAttribute('data-vscode-theme-name');

    if (themeKindAttr && themeNameAttr) {
        const themeKind = themeKindAttr.toLowerCase();
        const themeName = themeNameAttr.toLowerCase();

        if (themeKind.includes("dark") || themeName.includes("dark")) {
            return "dark";
        }
        if (themeKind.includes("light") || themeName.includes("light")) {
            return "light";
        }
    }

    // Check Jupyter theme
    if (body.getAttribute('data-jp-theme-light') === 'false') {
        return 'dark';
    } else if (body.getAttribute('data-jp-theme-light') === 'true') {
        return 'light';
    }

    // Guess based on a parent element's color
    const color = window.getComputedStyle(element.parentNode, null).getPropertyValue('color');
    const match = color.match(/^rgb\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*$/i);
    if (match) {
        const [r, g, b] = [
            parseFloat(match[1]),
            parseFloat(match[2]),
            parseFloat(match[3])
        ];

        // https://en.wikipedia.org/wiki/HSL_and_HSV#Lightness
        const luma = 0.299 * r + 0.587 * g + 0.114 * b;

        if (luma > 180) {
            // If the text is very bright we have a dark theme
            return 'dark';
        }
        if (luma < 75) {
            // If the text is very dark we have a light theme
            return 'light';
        }
        // Otherwise fall back to the next heuristic.
    }

    // Fallback to system preference
    return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}


function forceTheme(elementId) {
    const estimatorElement = document.querySelector(`#${elementId}`);
    if (estimatorElement === null) {
        console.error(`Element with id ${elementId} not found.`);
    } else {
        const theme = detectTheme(estimatorElement);
        estimatorElement.classList.add(theme);
    }
}

forceTheme('sk-container-id-3');</script></body>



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

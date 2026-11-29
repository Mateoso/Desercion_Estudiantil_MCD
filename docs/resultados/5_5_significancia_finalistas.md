> Exportación sin código del notebook [`notebooks/5-models/experimento_a_uci/5_5_significancia_finalistas.ipynb`](../../notebooks/5-models/experimento_a_uci/5_5_significancia_finalistas.ipynb). Ejecutado el 28 de noviembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# 5.5 Significancia entre los cinco finalistas

**Objetivo.** Responder una pregunta que pidió la directora en la asesoría del 13 de noviembre de 2026: ¿hay diferencia real entre los mejores modelos, o se puede elegir simplemente el más sencillo? Se comparan los cinco finalistas de la regla del error estándar (notebook 5.3) con un análisis de varianza y con valores p, en la validación cruzada y en la prueba.

**Finalistas:** Gradient Boosting sin balanceo (elegido), XGBoost sin balanceo, Gradient Boosting con balanceo, XGBoost con balanceo y stacking.

**Decisiones fijadas antes de calcular** (Issue 78):

| Tema | Decisión |
| --- | --- |
| Dónde | Este notebook. Solo lee archivos guardados: no entrena, no escribe en `data/` y no cambia los notebooks 5.3 ni 5.4 |
| Métricas | Average Precision (selección) y Recall al 10 % (presentación) |
| 1. Análisis de varianza (validación cruzada) | Prueba de Friedman con los 5 finalistas sobre los 30 grupos (10 × 3), una por métrica. Se reporta el estadístico, 4 grados de libertad, el valor p y el rango promedio de cada finalista (Demšar, 2006) |
| 2. Comparaciones de a dos (validación cruzada) | El elegido frente a cada uno de los otros 4, por métrica: diferencia promedio, intervalo del 95 % y valor p con la prueba t corregida de Nadeau y Bengio (2003), con la función `corrected_p_value` del proyecto. Corrección de Holm sobre las 4 comparaciones de cada métrica. Se reportan siempre, salga lo que salga Friedman |
| 3. Valores p en la prueba | El elegido frente a cada uno de los otros 4, por métrica, con remuestreo en pares (`bootstrap_p_value`), sobre las mismas 2.000 pruebas alternativas del notebook 5.4 |
| Criterio | Hay diferencia si el valor p corregido es menor que 0,05 y el intervalo excluye el cero. En la validación cruzada las dos condiciones coinciden por construcción y se verifica con una aserción. En la prueba (intervalo por percentiles y valor p por remuestreo con empates en las dos colas) no está garantizado: se reporta si coinciden y, si no, hay diferencia solo si se cumplen las dos |
| Valor puntual en la prueba | Se calcula como en el notebook 5.4, con `uci_finalistas_prueba.json` y `uci_prueba_modelos_predicciones.parquet` (solo lectura) |
| Relevancia práctica | Una diferencia significativa menor que un error estándar del mejor promedio de cada métrica se reporta como estadísticamente detectable pero sin relevancia práctica, coherente con la regla del error estándar. Umbrales (notebook 5.3, sección 12): 0,044 en Average Precision (XGBoost con balanceo) y 0,037 en Recall al 10 % (empate exacto en el mejor promedio; se toma el más simple, Gradient Boosting sin balanceo, como en el desempate del 5.3) |
| Control de coherencia | Las diferencias e intervalos de la prueba deben reproducir los del notebook 5.4 (por ejemplo, stacking +0,025 de −0,034 a +0,086 en Average Precision). Si no, el notebook se detiene |
| Advertencia | Los 30 grupos no son independientes, así que los valores p de la validación cruzada tienden a salir menores de lo que deberían. Un resultado no significativo es un argumento fuerte; uno significativo se lee con cautela |
| Qué no cambia | El ganador lo eligió la regla del error estándar, fijada antes de ver resultados. Este análisis es descriptivo: si encuentra una diferencia significativa, se reporta como resultado y se discute con la directora, pero el modelo final no cambia de forma automática |

**Entradas** (todas en `data/07_model_output/`): `uci_cv_ampliada_10_grupos_metricas.parquet`, `uci_cv_stacking_10_grupos_metricas.parquet`, `uci_prueba_finalistas_remuestreo.parquet`, `uci_finalistas_prueba.json` y `uci_prueba_modelos_predicciones.parquet`.
**Salidas:** ninguna. El notebook solo lee.

## 1. Librerías

    Pandas version: 3.0.6
    SciPy version: 1.18.1
    scikit-learn version: 1.9.1
    statsmodels version: 0.15.0


## 2. Datos

Se leen los archivos guardados por los notebooks 5.3 y 5.4, sin volver a entrenar:

| Archivo | Qué trae | Para qué sección |
| --- | --- | --- |
| `uci_cv_ampliada_10_grupos_metricas.parquet` | Métricas de los 12 candidatos en cada repetición y grupo de la validación cruzada (notebook 5.3) | 4 a 6 y 8 |
| `uci_cv_stacking_10_grupos_metricas.parquet` | Las mismas métricas del stacking, en los mismos grupos (notebook 5.3, sección 18) | 4 a 6 y 8 |
| `uci_prueba_finalistas_remuestreo.parquet` | Métricas de los 5 finalistas en las 2.000 pruebas alternativas (notebook 5.4, sección 8) | 7 |
| `uci_finalistas_prueba.json` | Lista de finalistas y elegido (notebook 5.3, sección 19) | Todas |
| `uci_prueba_modelos_predicciones.parquet` | Predicciones de la prueba (notebook 5.4, sección 6), para el valor puntual como en el 5.4 | 7 |

Las aserciones verifican que los finalistas son los de la Issue 78, que las mediciones de los cinco están completas y en los mismos grupos, y que los archivos de la prueba traen las columnas necesarias.

    Elegido: sin_balanceo__aumento_gradiente
    Finalistas: ['sin_balanceo__aumento_gradiente', 'sin_balanceo__xgboost', 'con_balanceo__aumento_gradiente', 'con_balanceo__xgboost', 'stacking']
    Validación cruzada, mediciones por finalista:
    configuracion
    sin_balanceo__aumento_gradiente    30
    sin_balanceo__xgboost              30
    con_balanceo__aumento_gradiente    30
    con_balanceo__xgboost              30
    stacking                           30
    Pruebas alternativas: 2000
    Predicciones de la prueba: 1576 registros


## 3. Constantes

Las mismas del notebook 5.3: 10 grupos por repetición y 3 repeticiones, 30 mediciones por finalista. `N_FOLDS` es el número de grupos con que se llama a `corrected_p_value` (Nadeau y Bengio, 2003); el número de mediciones sale del largo de las diferencias. El nivel de significancia es 0,05, el complemento de la confianza del 95 % de los intervalos.

    Mediciones por finalista: 10 grupos por 3 repeticiones
    Nivel de significancia: 0.05
    Comparados con el elegido: ['sin_balanceo__xgboost', 'con_balanceo__aumento_gradiente', 'con_balanceo__xgboost', 'stacking']


## 4. Mediciones por grupo

Una tabla por métrica: una fila por medición (repetición y grupo, 30 en total) y una columna por finalista. Es la entrada de la prueba de Friedman (sección 5) y de las comparaciones de a dos (sección 6): en cada fila, los cinco finalistas se midieron con los mismos estudiantes. Al final, el promedio de las 30 mediciones, que debe coincidir con el del notebook 5.3.

    Average Precision: 30 mediciones por 5 finalistas
    configuracion     sin_balanceo__aumento_gradiente  sin_balanceo__xgboost  con_balanceo__aumento_gradiente  con_balanceo__xgboost  stacking
    repeticion grupo                                                                                                                          
    0          0                                0.575                  0.581                            0.689                  0.694     0.514
               1                                0.510                  0.484                            0.484                  0.463     0.505
               2                                0.560                  0.572                            0.499                  0.474     0.579
               3                                0.628                  0.609                            0.530                  0.565     0.629
               4                                0.340                  0.409                            0.419                  0.407     0.419
               5                                0.485                  0.458                            0.412                  0.369     0.496
               6                                0.553                  0.529                            0.517                  0.492     0.437
               7                                0.502                  0.571                            0.580                  0.565     0.476
               8                                0.518                  0.511                            0.491                  0.556     0.469
               9                                0.562                  0.558                            0.549                  0.526     0.535
    1          0                                0.539                  0.441                            0.551                  0.607     0.470
               1                                0.546                  0.552                            0.568                  0.550     0.523
               2                                0.627                  0.620                            0.567                  0.578     0.606
               3                                0.596                  0.606                            0.585                  0.581     0.557
               4                                0.347                  0.347                            0.365                  0.374     0.365
               5                                0.510                  0.487                            0.460                  0.479     0.524
               6                                0.634                  0.602                            0.646                  0.656     0.646
               7                                0.422                  0.425                            0.309                  0.356     0.390
               8                                0.651                  0.653                            0.729                  0.738     0.634
               9                                0.336                  0.328                            0.381                  0.344     0.336
    2          0                                0.368                  0.375                            0.395                  0.397     0.362
               1                                0.545                  0.500                            0.481                  0.485     0.524
               2                                0.376                  0.387                            0.486                  0.472     0.389
               3                                0.350                  0.403                            0.335                  0.333     0.382
               4                                0.357                  0.355                            0.415                  0.412     0.349
               5                                0.517                  0.528                            0.561                  0.560     0.485
               6                                0.624                  0.595                            0.590                  0.618     0.546
               7                                0.547                  0.637                            0.539                  0.574     0.654
               8                                0.701                  0.696                            0.676                  0.690     0.678
               9                                0.664                  0.717                            0.747                  0.706     0.669
    
    Promedio de las 30 mediciones (Average Precision):
    configuracion
    sin_balanceo__aumento_gradiente    0.516
    sin_balanceo__xgboost              0.518
    con_balanceo__aumento_gradiente    0.518
    con_balanceo__xgboost              0.521
    stacking                           0.505 
    
    Recall al 10 %: 30 mediciones por 5 finalistas
    configuracion     sin_balanceo__aumento_gradiente  sin_balanceo__xgboost  con_balanceo__aumento_gradiente  con_balanceo__xgboost  stacking
    repeticion grupo                                                                                                                          
    0          0                                0.667                  0.667                            0.733                  0.733     0.667
               1                                0.600                  0.600                            0.600                  0.600     0.733
               2                                0.500                  0.500                            0.562                  0.562     0.562
               3                                0.750                  0.750                            0.750                  0.812     0.750
               4                                0.500                  0.625                            0.750                  0.625     0.625
               5                                0.688                  0.688                            0.625                  0.562     0.688
               6                                0.688                  0.625                            0.688                  0.625     0.500
               7                                0.667                  0.733                            0.667                  0.733     0.667
               8                                0.800                  0.800                            0.667                  0.733     0.800
               9                                0.667                  0.733                            0.667                  0.667     0.667
    1          0                                0.733                  0.733                            0.800                  0.800     0.667
               1                                0.667                  0.667                            0.667                  0.667     0.667
               2                                0.750                  0.750                            0.688                  0.750     0.688
               3                                0.875                  0.875                            0.750                  0.750     0.875
               4                                0.625                  0.625                            0.438                  0.438     0.562
               5                                0.625                  0.625                            0.625                  0.688     0.625
               6                                0.688                  0.688                            0.625                  0.625     0.750
               7                                0.533                  0.533                            0.533                  0.533     0.467
               8                                0.733                  0.667                            0.867                  0.867     0.733
               9                                0.533                  0.533                            0.533                  0.600     0.533
    2          0                                0.733                  0.667                            0.667                  0.733     0.667
               1                                0.733                  0.733                            0.600                  0.667     0.733
               2                                0.562                  0.562                            0.562                  0.562     0.625
               3                                0.688                  0.625                            0.625                  0.625     0.688
               4                                0.438                  0.438                            0.438                  0.438     0.438
               5                                0.625                  0.625                            0.688                  0.625     0.625
               6                                0.688                  0.688                            0.688                  0.688     0.688
               7                                0.667                  0.667                            0.667                  0.667     0.667
               8                                0.800                  0.733                            0.733                  0.733     0.667
               9                                0.667                  0.733                            0.733                  0.733     0.667
    
    Promedio de las 30 mediciones (Recall al 10 %):
    configuracion
    sin_balanceo__aumento_gradiente    0.663
    sin_balanceo__xgboost              0.663
    con_balanceo__aumento_gradiente    0.654
    con_balanceo__xgboost              0.661
    stacking                           0.656 
    


## 5. Análisis de varianza: prueba de Friedman con los cinco finalistas

La prueba de Friedman pregunta si los cinco finalistas difieren en algo, sin decir cuáles (Demšar, 2006). En cada uno de los 30 grupos, los finalistas se ordenan del mejor (rango 1) al peor (rango 5); los empates reciben el rango promedio, como en el notebook 5.3. Si ningún finalista fuera mejor que otro, los rangos se repartirían al azar y los rangos promedio quedarían cerca de 3. Una prueba por métrica, con 4 grados de libertad (5 finalistas menos 1). La implementación de scipy (`friedmanchisquare`) corrige el estadístico por los empates, frecuentes en Recall al 10 %.

**Tabla 1.** Estadístico, grados de libertad y valor p de cada métrica, y rango promedio de cada finalista en los 30 grupos.

El valor p de Friedman no condiciona la sección 6: las comparaciones de a dos se reportan siempre (decisión 2 de la Issue 78).

    Tabla 1. Prueba de Friedman con los cinco finalistas (30 grupos)
                       estadistico  grados_libertad valor_p
    Average Precision         2.19                4   0.701
    Recall al 10 %            1.60                4   0.809 
    
    Rango promedio en los 30 grupos (1 = mejor, 5 = peor)





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>rango_Average Precision</th>
      <th>rango_Recall al 10 %</th>
    </tr>
    <tr>
      <th>configuracion</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>sin_balanceo__aumento_gradiente</th>
      <td>2.87</td>
      <td>2.92</td>
    </tr>
    <tr>
      <th>sin_balanceo__xgboost</th>
      <td>2.83</td>
      <td>2.95</td>
    </tr>
    <tr>
      <th>con_balanceo__aumento_gradiente</th>
      <td>2.97</td>
      <td>3.15</td>
    </tr>
    <tr>
      <th>con_balanceo__xgboost</th>
      <td>2.97</td>
      <td>2.83</td>
    </tr>
    <tr>
      <th>stacking</th>
      <td>3.37</td>
      <td>3.15</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura de la Tabla 1 (descriptiva).** En Average Precision, estadístico de 2,19 con 4 grados de libertad y valor p de 0,701; en Recall al 10 %, 1,60 con 4 grados de libertad y valor p de 0,809. Los rangos promedio quedan todos entre 2,83 y 3,37, cerca de 3, que es lo esperado si ningún finalista fuera mejor que otro: en unos grupos queda primero uno y en otros, otro. Como los 30 grupos no son independientes, el valor p tiende a salir más pequeño de lo que debería. Aun así sale lejos de 0,05, y ese es el caso en que el resultado es un argumento fuerte: con estos datos, los cinco finalistas no se distinguen entre sí. La prueba de Friedman con los 12 candidatos (notebook 5.3) sí salió significativa, pero esa diferencia venía de la distancia entre familias de algoritmos y no se repite entre los finalistas. El elegido queda segundo en las dos métricas (2,87 en Average Precision y 2,92 en Recall al 10 %), a 0,04 y 0,09 del primero. El stacking tiene el rango promedio más alto en Average Precision (3,37).

## 6. Comparaciones de a dos en la validación cruzada

El elegido frente a cada uno de los otros 4 finalistas, por métrica. En cada uno de los 30 grupos, la diferencia es el finalista menos el elegido, medidos con los mismos estudiantes: positiva significa que el finalista queda por encima, el mismo signo del notebook 5.4.

**Tabla 2.** Columnas:

| Columna | Qué es |
| --- | --- |
| `diferencia` | Promedio de las 30 diferencias |
| `limite_inferior`, `limite_superior` | Intervalo del 95 %: t de Student con 29 grados de libertad y la varianza corregida de Nadeau y Bengio (2003), `corrected_variance` con 10 grupos |
| `valor_p` | Prueba t corregida, `corrected_p_value` con 10 grupos |
| `valor_p_holm` | Valor p con la corrección de Holm (1979) sobre las 4 comparaciones de esa métrica |
| `gana`, `empata`, `pierde` | En cuántos de los 30 grupos el finalista queda por encima del elegido, igual o por debajo |
| `¿Diferencia?` | Sí si el valor p de Holm es menor que 0,05 y el intervalo excluye el cero; No en otro caso |

Por construcción, el valor p sin corregir es menor que 0,05 si y solo si el intervalo excluye el cero; una aserción lo verifica en cada comparación (como en el notebook 5.3).

    t de Student con 29 grados de libertad: 2.045
    Control: en las 8 comparaciones, valor p < 0,05 si y solo si el intervalo excluye el cero
    
    Tabla 2. Average Precision: finalista menos elegido en los 30 grupos
                                     diferencia  limite_inferior  limite_superior valor_p valor_p_holm  gana  empata  pierde ¿Diferencia?
    sin_balanceo__xgboost                 0.002           -0.027            0.031   0.913        1.000    14       0      16           No
    con_balanceo__aumento_gradiente       0.002           -0.045            0.049   0.926        1.000    14       0      16           No
    con_balanceo__xgboost                 0.004           -0.041            0.050   0.847        1.000    16       0      14           No
    stacking                             -0.011           -0.045            0.022   0.495        1.000    12       0      18           No 
    
    Tabla 2. Recall al 10 %: finalista menos elegido en los 30 grupos
                                     diferencia  limite_inferior  limite_superior valor_p valor_p_holm  gana  empata  pierde ¿Diferencia?
    sin_balanceo__xgboost                 0.000           -0.032            0.032   1.000        1.000     4      21       5           No
    con_balanceo__aumento_gradiente      -0.008           -0.075            0.058   0.795        1.000     7      13      10           No
    con_balanceo__xgboost                -0.002           -0.059            0.056   0.957        1.000    10      11       9           No
    stacking                             -0.007           -0.056            0.043   0.785        1.000     5      18       7           No 
    


**Lectura de la Tabla 2.** Ninguna de las 8 comparaciones muestra una diferencia frente al elegido: todos los intervalos incluyen el cero.

- **Average Precision.** Las diferencias promedio van de −0,011 (stacking) a +0,004 (XGBoost con balanceo). Los valores p sin corregir van de 0,495 a 0,926. Con la corrección de Holm, que multiplica el menor valor p por 4, el siguiente por 3 y así sucesivamente, sin pasar de 1, quedan todos en 1,000. Grupo a grupo, cada finalista queda por encima del elegido en cerca de la mitad de los grupos (de 12 a 16 de los 30).
- **Recall al 10 %.** Las diferencias van de −0,008 a 0,000, con valores p de 0,785 a 1,000. Muchos grupos terminan en empate (de 11 a 21 de los 30): con 15 o 16 desertores por grupo, el Recall al 10 % cambia de a un desertor (en cada grupo, un desertor vale cerca de 0,06 de Recall), y varios modelos encuentran a los mismos. XGBoost sin balanceo tiene exactamente el mismo promedio que el elegido y empata en 21 de los 30 grupos.
- **Stacking.** En la prueba quedó +0,025 por encima del elegido en Average Precision (notebook 5.4); en la validación cruzada queda 0,011 por debajo. El signo cambia de una medición a otra, lo que es coherente con una distancia que cabe en el margen de variación.

Como los 30 grupos no son independientes, estos valores p tienden a salir más pequeños de lo que deberían. Ninguno se acerca a 0,05, así que el resultado es un argumento fuerte: elegir el finalista más sencillo no deja una diferencia detectable en estas mediciones. Un resultado no significativo no demuestra que los modelos sean iguales: indica que estas mediciones no muestran evidencia de diferencia. Ante ese empate se aplica la regla fijada antes de ver los resultados: elegir el más simple.

## 7. Comparaciones en la prueba

El elegido frente a cada uno de los otros 4 finalistas, por métrica, en los estudiantes del segundo semestre de la prueba (734 estudiantes, 39 desertores). La diferencia es el finalista menos el elegido: positiva significa que el finalista queda por encima.

| Columna | Qué es |
| --- | --- |
| `diferencia` | Valor en la prueba, calculado como en el notebook 5.4: Average Precision con `average_precision_score` y Recall al 10 % llamando al 10 % de mayor riesgo con `top_ranked` (mismo desempate con semilla fija) |
| `limite_inferior`, `limite_superior` | Intervalo del 95 % por percentiles (`percentile_interval`) de la diferencia fila a fila en las 2.000 pruebas alternativas del notebook 5.4 |
| `valor_p` | Remuestreo en pares (`bootstrap_p_value`; Davison y Hinkley, 1997) sobre esas mismas diferencias; los empates en cero cuentan en las dos colas |
| `valor_p_holm` | Corrección de Holm sobre las 4 comparaciones de esa métrica, igual que en la validación cruzada: es más estricta y no puede crear diferencias |
| `coinciden` | Sí si el valor p sin corregir es menor que 0,05 exactamente cuando el intervalo excluye el cero. Aquí no está garantizado por construcción; se reporta y no detiene el notebook |
| `¿Diferencia?` | Sí solo si el valor p de Holm es menor que 0,05 y el intervalo excluye el cero |

**Control de coherencia.** Las 8 diferencias e intervalos, a 3 decimales, deben ser los del notebook 5.4 (sección 18). Si no, el notebook se detiene.

    Control de coherencia: las 8 diferencias e intervalos reproducen el notebook 5.4
    Prueba, segundo semestre: 734 estudiantes, 39 desertores
    
    Tabla 3. Average Precision: finalista menos elegido en la prueba
                                     diferencia  limite_inferior  limite_superior valor_p valor_p_holm coinciden ¿Diferencia?
    sin_balanceo__xgboost                 0.001           -0.036            0.036   0.955        0.955        Sí           No
    con_balanceo__aumento_gradiente      -0.049           -0.118            0.021   0.159        0.477        Sí           No
    con_balanceo__xgboost                -0.066           -0.131            0.005   0.071        0.284        Sí           No
    stacking                              0.025           -0.034            0.086   0.358        0.716        Sí           No 
    
    Tabla 3. Recall al 10 %: finalista menos elegido en la prueba
                                     diferencia  limite_inferior  limite_superior valor_p valor_p_holm coinciden ¿Diferencia?
    sin_balanceo__xgboost                 0.000           -0.070            0.098   1.000        1.000        Sí           No
    con_balanceo__aumento_gradiente       0.000           -0.104            0.125   1.000        1.000        Sí           No
    con_balanceo__xgboost                 0.000           -0.116            0.098   1.000        1.000        Sí           No
    stacking                              0.051            0.000            0.156   0.222        0.888        Sí           No 
    


**Lectura de la Tabla 3.** En la prueba, ninguna de las 8 comparaciones muestra una diferencia frente al elegido, y en las 8 el valor p y el intervalo coinciden. Las diferencias y los intervalos son los del notebook 5.4 (el control de coherencia pasa); lo nuevo son los valores p.

- **Average Precision.** Los valores p son 0,955 para XGBoost sin balanceo (+0,001), 0,358 para el stacking (+0,025), 0,159 para Gradient Boosting con balanceo (−0,049) y 0,071 para XGBoost con balanceo (−0,066). Con Holm van de 0,284 a 0,955. El más cercano a 0,05 es XGBoost con balanceo, que queda por debajo del elegido; su intervalo llega a +0,005, apenas por encima del cero. Ningún finalista queda por encima del elegido con una diferencia detectable.
- **Recall al 10 %.** Los tres finalistas de boosting encuentran los mismos 25 desertores que el elegido: diferencia de 0,000 y valor p de 1,000. El stacking encuentra 27, una diferencia de +0,051, con valor p de 0,222 (0,888 con Holm). Su intervalo empieza exactamente en 0,000. En 216 de las 2.000 pruebas alternativas empata con el elegido y en 5 queda por debajo; el valor p cuenta esos casos, porque los empates van a las dos colas.

Con 39 desertores en la prueba, cada desertor mueve el Recall al 10 % en 0,026, y los intervalos miden de 0,07 a 0,23 de ancho. Con ese margen, la prueba solo podría mostrar diferencias grandes.

## 8. Relevancia práctica

Regla de la Issue 78: una diferencia significativa menor que un error estándar del mejor promedio de cada métrica se reporta como estadísticamente detectable pero sin relevancia práctica, coherente con la regla del error estándar (Breiman y colaboradores, 1984) con que se eligió al ganador (notebook 5.3, sección 13).

**Umbrales.** Se calculan aquí con las mediciones de los 12 candidatos de la validación cruzada, como en el notebook 5.3 (sección 12): el error estándar corregido (Nadeau y Bengio, 2003) del candidato con el mejor promedio en cada métrica. Si hay empate exacto en el mejor promedio, se toma el primero en el orden de simplicidad. Una aserción verifica que den 0,044 en Average Precision (XGBoost con balanceo) y 0,037 en Recall al 10 % (empate exacto entre Gradient Boosting y XGBoost sin balanceo; se toma Gradient Boosting, el más simple).

**Tabla 4.** Las 16 comparaciones de las Tablas 2 y 3:

| Columna | Qué es |
| --- | --- |
| `diferencia` | Finalista menos elegido (Tabla 2 o 3) |
| `umbral` | Error estándar del mejor promedio de esa métrica |
| `¿significativa?` | La columna `¿Diferencia?` de la Tabla 2 o 3 |
| `¿mayor que el umbral?` | Sí si la diferencia, en valor absoluto, supera el umbral. Es descriptiva: la regla de relevancia práctica se aplica solo a las diferencias significativas |

    Average Precision: mejor promedio con_balanceo__xgboost (0.521), error estándar 0.044
    Recall al 10 %: mejor promedio sin_balanceo__aumento_gradiente (0.663), error estándar 0.037
    Control: los umbrales son 0,044 y 0,037, los de la Issue 78
    


    Diferencias significativas: 0 de 16
    Significativas y menores que el umbral (sin relevancia práctica): 0
    
    Tabla 4. Relevancia práctica de las 16 comparaciones
                                                                          diferencia  umbral ¿significativa? ¿mayor que el umbral?
    medicion           metrica           finalista                                                                                
    validación cruzada Average Precision sin_balanceo__xgboost                 0.002   0.044              No                    No
                                         con_balanceo__aumento_gradiente       0.002   0.044              No                    No
                                         con_balanceo__xgboost                 0.004   0.044              No                    No
                                         stacking                             -0.011   0.044              No                    No
                       Recall al 10 %    sin_balanceo__xgboost                 0.000   0.037              No                    No
                                         con_balanceo__aumento_gradiente      -0.008   0.037              No                    No
                                         con_balanceo__xgboost                -0.002   0.037              No                    No
                                         stacking                             -0.007   0.037              No                    No
    prueba             Average Precision sin_balanceo__xgboost                 0.001   0.044              No                    No
                                         con_balanceo__aumento_gradiente      -0.049   0.044              No                    Sí
                                         con_balanceo__xgboost                -0.066   0.044              No                    Sí
                                         stacking                              0.025   0.044              No                    No
                       Recall al 10 %    sin_balanceo__xgboost                 0.000   0.037              No                    No
                                         con_balanceo__aumento_gradiente       0.000   0.037              No                    No
                                         con_balanceo__xgboost                 0.000   0.037              No                    No
                                         stacking                              0.051   0.037              No                    Sí


**Lectura de la Tabla 4.** Ninguna de las 16 comparaciones es significativa, así que la regla de relevancia práctica no tiene diferencias que calificar. Los umbrales, calculados con los datos, son 0,044 en Average Precision y 0,037 en Recall al 10 %. Como dato descriptivo, en la validación cruzada las 8 diferencias quedan muy por debajo del umbral: la mayor, 0,011, es un cuarto del error estándar. En la prueba, tres superan el umbral en valor absoluto: Gradient Boosting con balanceo (−0,049) y XGBoost con balanceo (−0,066) en Average Precision, los dos por debajo del elegido, y el stacking en Recall al 10 % (+0,051, dos desertores más). Ninguna de las tres es significativa. Con 39 desertores, el margen de la prueba es más ancho que el de la validación cruzada, y una diferencia de ese tamaño cabe en él. Son las mismas distancias que el notebook 5.4 ya había leído como "sin diferencia clara".

## 9. Advertencias

- **Dependencia.** Los 30 grupos no son independientes: cada ronda entrena con casi los mismos estudiantes y cada estudiante aparece en las 3 repeticiones. Por eso los valores p de la validación cruzada tienden a salir más pequeños de lo que deberían. Un resultado no significativo es un argumento fuerte; uno significativo se lee con cautela.
- **Tamaño de la prueba.** Con 39 desertores, los intervalos de la prueba son anchos y solo podrían mostrar diferencias grandes. Por eso la validación cruzada es la base de la comparación y la prueba es la confirmación.
- **No significativo no es igual.** Un valor p alto indica que no hay evidencia de diferencia, no que los modelos sean iguales. Por eso la elección se apoya en la regla del error estándar, fijada antes de ver los resultados.

## 10. Resumen

- **Respuesta a la pregunta de la directora: entre los cinco finalistas no hay diferencia significativa**, ni en el análisis de varianza (Friedman, valores p de 0,701 en Average Precision y 0,809 en Recall al 10 %) ni en las 16 comparaciones de a dos (validación cruzada y prueba).
- **Elegir el más sencillo, Gradient Boosting sin balanceo, no deja una diferencia detectable en estas mediciones.**
- **En la validación cruzada, todas las diferencias quedan por debajo de un error estándar** (0,044 en Average Precision y 0,037 en Recall al 10 %).
- **En la prueba, tres diferencias superan ese umbral, pero ninguna es significativa, y dos favorecen al elegido**: Gradient Boosting con balanceo (−0,049) y XGBoost con balanceo (−0,066) en Average Precision. La tercera es la del stacking en Recall al 10 % (+0,051, dos desertores más).
- **El modelo final no cambia.** Este análisis es descriptivo y confirma la elección hecha con la regla del error estándar, fijada antes de ver los resultados.

## Referencias

- Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). *Classification and regression trees*. Wadsworth.
- Davison, A. C., & Hinkley, D. V. (1997). *Bootstrap methods and their application*. Cambridge University Press.
- Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research, 7*, 1–30.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281.

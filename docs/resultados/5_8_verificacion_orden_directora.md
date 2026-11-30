> Exportación sin código del notebook [`notebooks/5-models/experimento_a_uci/5_8_verificacion_orden_directora.ipynb`](../../notebooks/5-models/experimento_a_uci/5_8_verificacion_orden_directora.ipynb). Ejecutado el 29 de noviembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# 5.8 Verificación del pipeline balanceado con el orden de la directora

**Objetivo.** La directora propone este orden para los modelos con balanceo: 1) escalar las variables numéricas; 2) SMOTENC con las categóricas declaradas; 3) dummies de las categóricas; 4) modelo. En los notebooks 5.3, 5.4 y 5.7, `PeriodSMOTENC` escala las numéricas por dentro solo para buscar vecinos, devuelve los registros creados a la escala original, y después el preprocesador escala las numéricas y crea los dummies. Este notebook repite los 6 algoritmos con balanceo (0,25) en el orden exacto de la directora (versión `escalar_primero`) y los compara con la versión actual: comprueba que el pipeline funciona con ese orden y si los resultados cambian.

**Reglas fijadas antes de ejecutar:** sección 5.14 del plan de acción (`docs/plan_accion_experimento_a.md`), resumidas en la sección 1.

**Entradas** (solo lectura): `data/04_feature/uci_features_{train,test}.parquet`, `conf/data_preparation/experimento_a_features.json` y, en `data/07_model_output/`, `uci_cv_ampliada_10_grupos_metricas.parquet` y `uci_cv_ampliada_10_grupos_predicciones.parquet` (notebook 5.3) y `uci_prueba_modelos_predicciones.parquet` (notebook 5.4).

**Salidas** (archivos nuevos en `data/07_model_output/`; ningún archivo existente se modifica): la carpeta `verificacion_escalar_primero/` con 36 archivos (6 algoritmos × 3 repeticiones, métricas y predicciones), `uci_cv_escalar_primero_metricas.parquet`, `uci_cv_escalar_primero_predicciones.parquet` y `uci_prueba_escalar_primero_predicciones.parquet`. Antes de escribir cada archivo se comprueba que no exista. Si existen todos, se cargan sin volver a calcular ni escribir; si existe solo una parte, el notebook se detiene.

## 1. Decisiones fijadas antes de ejecutar

Fijadas el 29 de noviembre de 2026 (Issue 95; sección 5.14 del plan de acción), antes de correr la variante en los 30 pliegues.

### El orden, paso por paso

La comparación solo es válida si cambia una sola cosa: el orden de los pasos.

| Paso de la directora | Versión actual (notebooks 5.3, 5.4 y 5.7) | Versión `escalar_primero` (este notebook) |
| --- | --- | --- |
| 1. Escalar las numéricas | `PeriodSMOTENC` escala las 7 numéricas de ingreso (y las 4 del primer semestre en el segundo momento) con la media y la desviación de cada momento, solo para buscar vecinos | `NumericScaler`: `StandardScaler` en las 11 numéricas, ajustado solo con los estudiantes reales de la parte de entrenamiento; los vacíos del primer semestre no cuentan y siguen vacíos |
| 2. SMOTENC con las categóricas declaradas | Por momento, con las 8 categóricas y las variables de sí o no declaradas como categorías; los registros creados vuelven a la escala original | Por momento, con las mismas categóricas declaradas y sin escalado interno (`normalize=False`); los registros creados se quedan en la escala del paso 1 |
| 3. Dummies de las categóricas | El preprocesador vuelve a escalar las numéricas, ahora con reales y creados, y crea los dummies (`OneHotEncoder`) | El preprocesador no vuelve a escalar (`scale=False`) y crea los mismos dummies |
| 4. Modelo | Los 6 algoritmos con su búsqueda interna de perillas | Los mismos |

En código, la única diferencia es `build_model(..., balance=True, scale_first=True)`.

### Lo que queda igual a propósito

Si cambiara algo más que el orden, una diferencia no se podría atribuir al orden. Por eso todo lo demás queda igual, y `tests/test_experimento_a.py` lo comprueba:

| Elemento | Valor, igual en las dos versiones |
| --- | --- |
| Perillas y cuadrículas | Las del notebook 5.3 (`PARAMETER_GRIDS`), con la misma búsqueda interna de 3 grupos por estudiante y la misma métrica de selección |
| Proporción del balanceo | 0,25: un desertor por cada cuatro no desertores, en cada momento |
| Vecinos de SMOTENC | `k_neighbors` = 5 |
| Semillas | 42 en SMOTENC, en los modelos, en los pliegues y en los desempates |
| Pliegues | Los mismos 30 del notebook 5.3 (10 grupos × 3 repeticiones), comprobado con una aserción |
| Agrupación de categorías | `OneHotEncoder` con `min_frequency` = 30: los programas con menos de 30 registros se agrupan |
| Variables de sí o no | Una columna 0/1 que no pasa por el codificador; en SMOTENC se declaran como categorías |
| Relleno con cero | En la regresión logística y la red neuronal, los vacíos del primer semestre del periodo 1 se llenan con 0 |
| Corrección de probabilidades | La del notebook 5.3 (Saerens, Latinne y Decaestecker, 2002), dividiendo entre 0,25 |
| Variables y desempates | Las mismas variables; el 10 % de mayor riesgo se elige con el mismo desempate (`top_k_metrics`) |

### Dos consecuencias propias del orden

No son cambios adicionales: vienen de escalar antes del balanceo.

1. **Vecinos con la escala de todo el entrenamiento.** En la versión actual, SMOTENC busca vecinos con la escala de cada momento (desviación con n − 1). En `escalar_primero`, con la escala de los dos momentos juntos (desviación con n). En las 4 numéricas del primer semestre solo el periodo 2 tiene valores, así que solo cambia n − 1 por n; en las 7 de ingreso cambia la escala. Por eso pueden cambiar los vecinos y los registros creados, también en los modelos de árboles.
2. **Escalado del modelo ajustado solo con reales.** En la versión actual, el `StandardScaler` del preprocesador se ajusta con reales y creados; en `escalar_primero`, solo con los reales. A los modelos de árboles no les cambia nada, porque no dependen de la escala de cada variable. En la regresión logística y la red neuronal sí puede cambiar, y también el valor que representa el 0 del relleno: la media de los reales del periodo 2, en lugar de la de reales y creados.

### `drop='if_binary'`

El esquema de la directora menciona `OneHotEncoder(drop='if_binary')`. Ninguna de las 8 categóricas tiene dos niveles en el entrenamiento: la que menos tiene es `estado_civil`, con 3, y su nivel más pequeño tiene 137 registros. Las 6 variables de sí o no ya son una columna 0/1 y no pasan por el codificador. Por eso `drop='if_binary'` da lo mismo que `drop=None`, y se deja el codificador del notebook 5.3.

### Comparaciones y criterio de diferencia

| Tema | Qué se hace |
| --- | --- |
| Validación cruzada | Los 6 algoritmos con `escalar_primero` en los mismos 30 pliegues del 5.3. La versión actual y la versión sin balanceo se leen de lo guardado por el 5.3 |
| Tabla 1 | Promedio y error estándar corregido (Nadeau y Bengio, 2003) de Average Precision, ROC AUC y, al 10 %, Recall, Precision y F1-score de los desertores, para las 3 versiones de cada algoritmo |
| Tabla 2 (formal) | `escalar_primero` menos la versión actual, emparejada por pliegue, en Average Precision y Recall al 10 %: diferencia promedio, intervalo del 95 % y valor p de la prueba t corregida con 10 grupos, y corrección de Holm (1979) sobre las 6 comparaciones de cada métrica |
| Tabla 3 | Solo descriptiva: cada versión con balanceo menos sin balanceo |
| Tabla 4 (prueba, descriptiva) | Las 18 versiones: Average Precision, ROC AUC, pendiente de calibración y riesgo promedio corregido; al 10 % (73 marcados), Recall, Precision y F1-score; y con el corte de 0,5 sobre la probabilidad sin corregir (el uso clásico de un modelo balanceado), marcados, detectados, Recall, Precision y F1-score. Incluye la versión sin balanceo de cada algoritmo, también con el corte de 0,5 |
| Tabla 5 (formal, prueba) | `escalar_primero` menos la versión actual en Average Precision y Recall al 10 %: remuestreo pareado del notebook 5.5 (2.000 pruebas alternativas, semilla 42), intervalo por percentiles, valor p y Holm sobre las 6 comparaciones de cada métrica |
| Criterio de diferencia | Las Tablas 2 y 5 marcan una diferencia solo si se cumplen las tres condiciones de los notebooks 5.5 y 5.7: valor p de Holm menor que 0,05, intervalo del 95 % que excluye el cero y diferencia, en valor absoluto, mayor que el umbral de relevancia práctica: 0,044 en Average Precision y 0,037 en Recall al 10 % (un error estándar del mejor promedio del 5.3). Las demás métricas son descriptivas |
| Conjunto de prueba | **Es el quinto uso del conjunto de prueba** (antes: el notebook 5.2, las dos corridas del 5.4 y el 5.7). Es descriptivo: la prueba no elige |
| Modelo final | El modelo elegido, Gradient Boosting sin balanceo, no lleva SMOTENC. Esta verificación no lo toca, ni toca los resultados de los notebooks 5.3, 5.4 y 5.7 ni la demo. Si alguna diferencia resulta relevante, se revisa con la directora antes de decidir si se reemplaza el pipeline |
| Orden de las tablas | Por algoritmo, en el orden de simplicidad del 5.3; dentro de cada uno, sin balanceo, versión actual y `escalar_primero` |
| Lectura | Se escribe después de ejecutar, con las cifras |

## 2. Librerías

    Pandas version: 3.0.6
    scikit-learn version: 1.9.1
    imbalanced-learn version: 0.14.2
    xgboost version: 3.4.1
    statsmodels version: 0.15.0
    scipy version: 1.18.1


## 3. Datos y constantes

Mismos datos de entrenamiento y prueba de los notebooks 5.3, 5.4 y 5.7. Cada candidato se nombra con su versión y su algoritmo, separados por `__`: `sin_balanceo` y `con_balanceo` (la versión actual, 0,25), del 5.3, y `escalar_primero` (orden de la directora, 0,25), nueva.

La celda revisa los 39 archivos de salida. Si no existe ninguno, el notebook los calcula y los escribe; si existen todos, los carga sin escribir nada; si existe solo una parte, se detiene.

    Archivos de salida: 39. Ya existen todos: se cargan sin escribir.
    Entrenamiento: (6304, 32) | Prueba: (1576, 32)
    Candidatos nuevos (6): ['escalar_primero__arbol_decision', 'escalar_primero__regresion_logistica', 'escalar_primero__bosque_aleatorio', 'escalar_primero__aumento_gradiente', 'escalar_primero__xgboost', 'escalar_primero__red_neuronal']


## 4. Pliegues

Los estudiantes se reparten igual que en el notebook 5.3: 10 grupos, 3 veces con sorteos distintos, conservando la proporción de quienes desertan en cada momento y con los dos registros de un estudiante en el mismo grupo. La celda comprueba que cada estudiante del segundo semestre queda en la misma repetición y el mismo grupo que en los resultados guardados del 5.3. Así las comparaciones de la sección 10 son emparejadas: en cada pliegue, las tres versiones se miden con los mismos estudiantes.

    Pliegues: 10 grupos por 3 repeticiones, los mismos del notebook 5.3


## 5. Balanceo con el orden de la directora

Pasos 1 y 2 de la directora: `NumericScaler` y después `PeriodSMOTENC` sin escalado interno. Antes de entrenar, la celda los aplica a las 30 partes de entrenamiento de la validación cruzada (las mismas que verá cada ronda) y comprueba en cada una y en cada momento:

| Control | Qué se exige |
| --- | --- |
| Reales | Salen con los mismos valores que entraron (ya escalados), en todas las variables del modelo |
| Proporción | 0,25 desertores por no desertor, o apenas por debajo: SMOTENC redondea hacia abajo el número de desertores que crea |
| Creados | Todos son desertores y no tienen vacíos en las numéricas de su momento |
| Primer semestre | En el periodo 1, los creados tienen vacío el primer semestre, como los reales |
| Rango | Cada numérica creada está entre el mínimo y el máximo de los desertores reales del mismo momento |
| Categorías | Cada categoría y cada valor de sí o no de los creados aparece en los desertores reales del mismo momento |

Después, solo como ilustración, el balanceo sobre **todo** el entrenamiento: cuántos registros crea en cada momento y, para las numéricas, el promedio de los desertores reales y de los creados con cada versión, en la escala original. Los dos órdenes crean el mismo número de registros; los creados pueden ser distintos porque los vecinos se buscan con otra escala (sección 1).

    Balanceo con el orden de la directora en las 30 partes de entrenamiento y los 2 momentos: todos los controles se cumplen (11 s)
            reales       creados      proporcion      
               min   max     min  max        min   max
    periodo                                           
    1         3030  3031     273  274     0.2497  0.25
    2         2643  2644     485  487     0.2497  0.25 
    


    Registros creados sobre todo el entrenamiento, por momento
             creados_actual  creados_escalar_primero
    periodo                                         
    1                   304                      304
    2                   540                      540 
    
    Periodo 1: promedio de las numéricas en la escala original (descriptivo)
                                    desertores_reales  creados_actual  creados_escalar_primero
    Age at enrollment                          27.509          26.210                   26.206
    Admission grade                           123.681         123.231                  123.407
    Previous qualification (grade)            130.811         129.371                  129.364
    Application order                           1.614           1.714                    1.714
    Unemployment rate                          11.422          11.528                   11.535
    Inflation rate                              1.343           1.294                    1.290
    GDP                                        -0.067          -0.056                   -0.044 
    
    Periodo 2: promedio de las numéricas en la escala original (descriptivo)
                                            desertores_reales  creados_actual  creados_escalar_primero
    Age at enrollment                                  25.845          25.100                   25.125
    Admission grade                                   124.719         124.029                  124.257
    Previous qualification (grade)                    131.339         130.473                  130.476
    Application order                                   1.652           1.713                    1.708
    Unemployment rate                                  12.061          11.977                   11.974
    Inflation rate                                      1.416           1.299                    1.304
    GDP                                                -0.209          -0.080                   -0.085
    Curricular units 1st sem (enrolled)                 5.832           5.837                    5.840
    Curricular units 1st sem (evaluations)              9.361           9.366                    9.431
    Curricular units 1st sem (grade)                   11.897          11.763                   11.763
    tasa_aprobacion_1er_sem                             0.442           0.440                    0.439 
    


## 6. Validación cruzada con el orden de la directora

El mismo procedimiento de los notebooks 5.3 y 5.7: en cada ronda, el candidato se entrena con los otros 9 grupos (con su búsqueda interna de perillas) y se mide en el grupo que quedó afuera, solo con registros reales del segundo semestre. Los pasos 1 y 2 de la directora van dentro del pipeline, así que en cada ronda, y en cada parte de la búsqueda interna, el escalado se ajusta solo con los estudiantes reales de esa parte de entrenamiento. Se guardan las mismas métricas y columnas que en el 5.3.

Los porcentajes se corrigen con las chances reales de la parte de entrenamiento de cada ronda, dividiendo entre 0,25. La corrección no cambia el orden de la lista: solo cambia la calibración.

Cada repetición de cada candidato se guarda en un archivo propio dentro de `verificacion_escalar_primero/`, solo si no existe.

    Ejecución por repetición lista; resultados en data/07_model_output/verificacion_escalar_primero


## 7. Control de regresión

Antes de la corrida, la celda entrena la versión actual de los 6 algoritmos en el pliegue 0 de la repetición 0 con el código de este notebook y la compara con lo guardado por el notebook 5.3. Así se comprueba que agregar `escalar_primero` no cambió la versión actual. El Gradient Boosting con balanceo debe dar Average Precision 0,6886, la cifra del 5.3 y de la Issue 91, y los 6 deben reproducir el Average Precision y el Recall al 10 % guardados. Si no, la celda se detiene.

    Control: Gradient Boosting con balanceo, Average Precision 0.6886 (esperado 0.6886)
    Los 6 algoritmos con la versión actual reproducen el notebook 5.3 en el pliegue 0
    (28 s)





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Average Precision</th>
      <th>Average Precision (5.3)</th>
      <th>Recall al 10 %</th>
      <th>Recall al 10 % (5.3)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>arbol_decision</th>
      <td>0.4502</td>
      <td>0.4502</td>
      <td>0.5333</td>
      <td>0.5333</td>
    </tr>
    <tr>
      <th>regresion_logistica</th>
      <td>0.4662</td>
      <td>0.4662</td>
      <td>0.6667</td>
      <td>0.6667</td>
    </tr>
    <tr>
      <th>bosque_aleatorio</th>
      <td>0.4457</td>
      <td>0.4457</td>
      <td>0.7333</td>
      <td>0.7333</td>
    </tr>
    <tr>
      <th>aumento_gradiente</th>
      <td>0.6886</td>
      <td>0.6886</td>
      <td>0.7333</td>
      <td>0.7333</td>
    </tr>
    <tr>
      <th>xgboost</th>
      <td>0.6940</td>
      <td>0.6940</td>
      <td>0.7333</td>
      <td>0.7333</td>
    </tr>
    <tr>
      <th>red_neuronal</th>
      <td>0.4408</td>
      <td>0.4408</td>
      <td>0.7333</td>
      <td>0.7333</td>
    </tr>
  </tbody>
</table>
</div>



## 8. Corrida y verificación

Las 3 repeticiones de los 6 candidatos con `escalar_primero` (30 mediciones por candidato). Después se comprueba que cada candidato tenga sus 30 mediciones y que cada estudiante del segundo semestre se haya medido exactamente una vez por repetición.

    Validación cruzada con escalar_primero cargada desde data/07_model_output
    30 mediciones por candidato
    Cada uno de los 2937 estudiantes del segundo semestre se midió una vez
    por repetición, en un grupo que no se usó para entrenar


## 9. Validación cruzada: las tres versiones de cada algoritmo

**Tabla 1.** Una tabla por métrica, con una fila por algoritmo en el orden de simplicidad del 5.3. Para cada versión (sin balanceo, actual y `escalar_primero`), el promedio de las 30 mediciones y su error estándar corregido para validación cruzada repetida (Nadeau y Bengio, 2003), igual que en el notebook 5.3. Las versiones sin balanceo y actual se leen de `uci_cv_ampliada_10_grupos_metricas.parquet`, así que sus cifras son las del 5.3.

| Métrica | Qué es |
| --- | --- |
| Average Precision | Área bajo la curva de Precision y Recall (métrica de selección) |
| ROC AUC | Área bajo la curva ROC |
| Recall al 10 % | De los desertores del grupo, qué proporción queda entre el 10 % de mayor riesgo (métrica de presentación) |
| Precision al 10 % | De los marcados (el 10 % de mayor riesgo), qué proporción deserta |
| F1-score al 10 % | Media armónica de la Precision y el Recall al 10 %, para la clase de los desertores |

**Al 10 %, la Precision y el F1-score dependen directamente del Recall.** Todos los modelos marcan al mismo número de estudiantes en cada grupo (el 10 %), así que con d detectados, m marcados y D desertores: Recall = d / D, Precision = d / m y F1-score = 2d / (m + D). En un mismo grupo, el modelo con más Recall tiene también más Precision y más F1-score. Por eso las comparaciones formales se quedan en Average Precision y Recall al 10 %, y las otras tres métricas son descriptivas.

**Corte de 0,5 sobre la probabilidad sin corregir (descriptivo, sin prueba formal; agregado el 29 de noviembre de 2026, después de ver las Tablas 1 a 5, a pedido del autor).** Las últimas cinco tablas siguen el uso clásico de un modelo: se marca a quien tiene una probabilidad sin corregir mayor que 0,5, como en la Tabla 4b. Se calculan en cada pliegue con las predicciones guardadas (del notebook 5.3 para sin balanceo y la versión actual, y de este notebook para `escalar_primero`), sin reentrenar ni escribir archivos, y se muestran con su promedio por pliegue y su error estándar corregido. Cada grupo de medición tiene unos 294 estudiantes del segundo semestre. A diferencia del 10 %, aquí el número de marcados cambia de un modelo a otro; la Precision vale 0 en un pliegue sin marcados.

| Métrica | Qué es |
| --- | --- |
| `marcados` | Estudiantes del grupo con probabilidad sin corregir mayor que 0,5 |
| `detectados` | Desertores entre los marcados |
| `Recall`, `Precision`, `F1-score` | Para los desertores, con ese corte |

    Tabla 1. Average Precision en la validación cruzada (30 mediciones por versión)
                        sin_balanceo                con_balanceo                escalar_primero               
                            promedio error_estandar     promedio error_estandar        promedio error_estandar
    arbol_decision             0.367          0.044        0.369          0.032           0.363          0.035
    regresion_logistica        0.465          0.036        0.465          0.037           0.462          0.039
    bosque_aleatorio           0.466          0.043        0.461          0.041           0.449          0.039
    aumento_gradiente          0.516          0.041        0.518          0.043           0.512          0.045
    xgboost                    0.518          0.041        0.521          0.044           0.518          0.043
    red_neuronal               0.365          0.047        0.426          0.036           0.426          0.039 
    
    Tabla 1. ROC AUC en la validación cruzada (30 mediciones por versión)
                        sin_balanceo                con_balanceo                escalar_primero               
                            promedio error_estandar     promedio error_estandar        promedio error_estandar
    arbol_decision             0.852          0.018        0.843          0.022           0.845          0.023
    regresion_logistica        0.902          0.013        0.897          0.016           0.898          0.015
    bosque_aleatorio           0.879          0.018        0.883          0.016           0.879          0.017
    aumento_gradiente          0.908          0.014        0.894          0.018           0.897          0.018
    xgboost                    0.911          0.014        0.895          0.019           0.893          0.018
    red_neuronal               0.842          0.046        0.889          0.015           0.881          0.017 
    
    Tabla 1. Recall al 10 % en la validación cruzada (30 mediciones por versión)
                        sin_balanceo                con_balanceo                escalar_primero               
                            promedio error_estandar     promedio error_estandar        promedio error_estandar
    arbol_decision             0.578          0.048        0.592          0.033           0.582          0.038
    regresion_logistica        0.638          0.036        0.644          0.036           0.644          0.041
    bosque_aleatorio           0.620          0.037        0.605          0.037           0.618          0.038
    aumento_gradiente          0.663          0.037        0.654          0.036           0.652          0.036
    xgboost                    0.663          0.035        0.661          0.038           0.658          0.039
    red_neuronal               0.542          0.067        0.604          0.038           0.595          0.040 
    
    Tabla 1. Precision al 10 % en la validación cruzada (30 mediciones por versión)
                        sin_balanceo                con_balanceo                escalar_primero               
                            promedio error_estandar     promedio error_estandar        promedio error_estandar
    arbol_decision             0.308          0.024        0.316          0.017           0.310          0.019
    regresion_logistica        0.340          0.018        0.344          0.018           0.344          0.021
    bosque_aleatorio           0.331          0.020        0.323          0.019           0.330          0.019
    aumento_gradiente          0.354          0.020        0.349          0.019           0.348          0.019
    xgboost                    0.354          0.019        0.353          0.019           0.351          0.019
    red_neuronal               0.290          0.036        0.323          0.021           0.318          0.022 
    
    Tabla 1. F1-score al 10 % en la validación cruzada (30 mediciones por versión)
                        sin_balanceo                con_balanceo                escalar_primero               
                            promedio error_estandar     promedio error_estandar        promedio error_estandar
    arbol_decision             0.402          0.032        0.412          0.022           0.405          0.025
    regresion_logistica        0.444          0.024        0.448          0.024           0.448          0.027
    bosque_aleatorio           0.431          0.026        0.421          0.025           0.430          0.025
    aumento_gradiente          0.461          0.026        0.455          0.025           0.454          0.025
    xgboost                    0.461          0.024        0.460          0.026           0.457          0.025
    red_neuronal               0.378          0.047        0.421          0.027           0.415          0.028 
    


    Tabla 1. marcados con el corte de 0.5 sobre la probabilidad sin corregir (promedio por pliegue; descriptiva)
                        sin_balanceo                con_balanceo                escalar_primero               
                            promedio error_estandar     promedio error_estandar        promedio error_estandar
    arbol_decision             5.833          0.983       19.033          1.942          18.933          1.978
    regresion_logistica        8.233          0.997       21.300          1.467          21.400          1.435
    bosque_aleatorio           0.100          0.116        8.900          1.020           8.700          0.974
    aumento_gradiente          7.233          0.981       13.767          1.319          14.167          1.321
    xgboost                    7.133          1.069       13.767          1.213          14.133          1.382
    red_neuronal               5.133          1.609       20.000          1.619          19.500          1.452 
    
    Tabla 1. detectados con el corte de 0.5 sobre la probabilidad sin corregir (promedio por pliegue; descriptiva)
                        sin_balanceo                con_balanceo                escalar_primero               
                            promedio error_estandar     promedio error_estandar        promedio error_estandar
    arbol_decision             2.933          0.581        7.233          0.689           7.067          0.712
    regresion_logistica        4.733          0.733        8.667          0.568           8.733          0.590
    bosque_aleatorio           0.000          0.000        4.900          0.722           5.033          0.658
    aumento_gradiente          4.833          0.647        7.200          0.642           7.233          0.745
    xgboost                    4.700          0.678        7.067          0.691           7.100          0.708
    red_neuronal               2.467          0.891        7.900          0.769           7.767          0.778 
    
    Tabla 1. Recall con el corte de 0.5 sobre la probabilidad sin corregir (promedio por pliegue; descriptiva)
                        sin_balanceo                con_balanceo                escalar_primero               
                            promedio error_estandar     promedio error_estandar        promedio error_estandar
    arbol_decision             0.189          0.037        0.468          0.046           0.457          0.048
    regresion_logistica        0.305          0.046        0.559          0.036           0.563          0.038
    bosque_aleatorio           0.000          0.000        0.317          0.047           0.325          0.043
    aumento_gradiente          0.312          0.041        0.465          0.042           0.467          0.049
    xgboost                    0.303          0.043        0.457          0.045           0.459          0.046
    red_neuronal               0.158          0.056        0.508          0.048           0.500          0.049 
    
    Tabla 1. Precision con el corte de 0.5 sobre la probabilidad sin corregir (promedio por pliegue; descriptiva)
                        sin_balanceo                con_balanceo                escalar_primero               
                            promedio error_estandar     promedio error_estandar        promedio error_estandar
    arbol_decision             0.521          0.104        0.393          0.036           0.383          0.036
    regresion_logistica        0.570          0.073        0.412          0.025           0.413          0.028
    bosque_aleatorio           0.000          0.000        0.550          0.056           0.585          0.059
    aumento_gradiente          0.693          0.071        0.538          0.051           0.519          0.046
    xgboost                    0.690          0.069        0.518          0.037           0.514          0.048
    red_neuronal               0.351          0.111        0.397          0.032           0.402          0.034 
    
    Tabla 1. F1-score con el corte de 0.5 sobre la probabilidad sin corregir (promedio por pliegue; descriptiva)
                        sin_balanceo                con_balanceo                escalar_primero               
                            promedio error_estandar     promedio error_estandar        promedio error_estandar
    arbol_decision             0.267          0.051        0.419          0.032           0.410          0.034
    regresion_logistica        0.390          0.053        0.471          0.025           0.474          0.028
    bosque_aleatorio           0.000          0.000        0.394          0.050           0.409          0.044
    aumento_gradiente          0.418          0.047        0.492          0.039           0.486          0.044
    xgboost                    0.406          0.048        0.480          0.039           0.478          0.043
    red_neuronal               0.206          0.069        0.442          0.035           0.442          0.038 
    


## 10. Comparación de `escalar_primero` frente a la versión actual

**Tabla 2.** Para cada algoritmo y métrica, en cada uno de los 30 pliegues se resta la medición de la versión actual de la medición con `escalar_primero`, sobre los mismos estudiantes: una diferencia positiva significa que `escalar_primero` queda por encima.

| Columna | Qué es |
| --- | --- |
| `diferencia` | Promedio de las 30 diferencias (`escalar_primero` menos actual) |
| `limite_inferior`, `limite_superior` | Intervalo del 95 % con el error estándar corregido de Nadeau y Bengio (2003) y la t de Student de 29 grados de libertad, la misma de `corrected_p_value` |
| `valor_p` | Prueba t corregida de Nadeau y Bengio (2003), `corrected_p_value` con 10 grupos |
| `valor_p_holm` | Valor p con la corrección de Holm (1979) sobre las 6 comparaciones de esa métrica |
| `¿Diferencia?` | Sí solo si se cumplen las tres condiciones de la sección 1: valor p de Holm menor que 0,05, intervalo que excluye el cero y diferencia, en valor absoluto, mayor que 0,044 en Average Precision o 0,037 en Recall al 10 % |

**Tabla 3.** Solo descriptiva: la diferencia promedio de cada versión con balanceo frente a sin balanceo, sin prueba. La columna de la versión actual es la del notebook 5.3, sección 14.

**Advertencia.** Los 30 pliegues no son independientes: cada ronda entrena con casi los mismos estudiantes y cada estudiante aparece en las 3 repeticiones. La corrección de Nadeau y Bengio compensa una parte, pero los valores p pueden salir más pequeños de lo que deberían. Un resultado no significativo es un argumento fuerte; uno significativo se lee con cautela.

    Tabla 2. Average Precision: escalar_primero menos actual en los 30 pliegues
    (umbral de relevancia práctica: 0.044)
                         diferencia  limite_inferior  limite_superior valor_p valor_p_holm ¿Diferencia?
    arbol_decision           -0.006           -0.038            0.026   0.707        1.000           No
    regresion_logistica      -0.003           -0.017            0.011   0.637        1.000           No
    bosque_aleatorio         -0.012           -0.027            0.004   0.127        0.760           No
    aumento_gradiente        -0.007           -0.032            0.018   0.581        1.000           No
    xgboost                  -0.003           -0.017            0.012   0.717        1.000           No
    red_neuronal              0.000           -0.033            0.032   0.989        1.000           No 
    
    Tabla 2. Recall al 10 %: escalar_primero menos actual en los 30 pliegues
    (umbral de relevancia práctica: 0.037)
                         diferencia  limite_inferior  limite_superior valor_p valor_p_holm ¿Diferencia?
    arbol_decision           -0.010           -0.058            0.037   0.660        1.000           No
    regresion_logistica       0.000           -0.023            0.023   0.981        1.000           No
    bosque_aleatorio          0.013           -0.025            0.052   0.489        1.000           No
    aumento_gradiente        -0.002           -0.053            0.049   0.929        1.000           No
    xgboost                  -0.004           -0.045            0.037   0.848        1.000           No
    red_neuronal             -0.009           -0.061            0.043   0.728        1.000           No 
    
    Tabla 3. Average Precision: diferencia frente a sin balanceo (descriptiva, sin prueba)
                         con_balanceo_menos_sin_balanceo  escalar_primero_menos_sin_balanceo
    arbol_decision                                 0.003                              -0.003
    regresion_logistica                            0.000                              -0.003
    bosque_aleatorio                              -0.005                              -0.017
    aumento_gradiente                              0.002                              -0.005
    xgboost                                        0.003                               0.000
    red_neuronal                                   0.061                               0.061 
    
    Tabla 3. Recall al 10 %: diferencia frente a sin balanceo (descriptiva, sin prueba)
                         con_balanceo_menos_sin_balanceo  escalar_primero_menos_sin_balanceo
    arbol_decision                                 0.014                               0.003
    regresion_logistica                            0.006                               0.006
    bosque_aleatorio                              -0.014                              -0.001
    aumento_gradiente                             -0.008                              -0.011
    xgboost                                       -0.002                              -0.005
    red_neuronal                                   0.062                               0.053 
    


## 11. Modelos finales con `escalar_primero` y predicciones de la prueba

**Desde aquí se usa el conjunto de prueba. Es el quinto uso** (los anteriores fueron el notebook 5.2, las dos corridas del notebook 5.4 y el notebook 5.7). Es descriptivo: la prueba no elige.

Cada uno de los 6 candidatos con `escalar_primero` se entrena con los 3.367 estudiantes de entrenamiento, con su mismo procedimiento, y da el riesgo de los 842 de prueba. La probabilidad se corrige con las chances reales de todo el entrenamiento, dividiendo entre 0,25, y se guardan las dos versiones (sin corregir y corregida), como en el 5.4. Las 12 versiones sin balanceo y actual no se entrenan: se leen de `uci_prueba_modelos_predicciones.parquet` (notebook 5.4), y la celda comprueba que sus registros sean los mismos de la prueba, en el mismo orden.

    Predicciones de la prueba con escalar_primero cargadas desde data/07_model_output
    Prueba: 1576 registros y 18 versiones


## 12. Métricas en la prueba

**Tabla 4.** Las 18 versiones en los 734 estudiantes del segundo semestre de la prueba (39 desertores), calculadas como en el notebook 5.4. Son descriptivas: la prueba no elige.

**Tabla 4a. Orden de la lista, calibración y 10 % de mayor riesgo.**

| Columna | Qué es |
| --- | --- |
| `Average Precision` | Área bajo la curva de Precision y Recall |
| `ROC AUC` | Área bajo la curva ROC |
| `pendiente_calibracion` | 1 es ideal; menor que 1, porcentajes demasiado extremos; mayor que 1, demasiado moderados |
| `riesgo_promedio_corregido` | Riesgo promedio estimado, con la corrección en las versiones con balanceo; en las versiones sin balanceo no hay corrección |
| `Recall al 10 %`, `Precision al 10 %`, `F1-score al 10 %` | Para los desertores, marcando al 10 % de mayor riesgo (73 estudiantes), con el mismo desempate con semilla fija (`top_k_metrics`) |

La pendiente y el riesgo promedio usan los porcentajes corregidos; las demás columnas dependen solo del orden de la lista, que la corrección no cambia. Al 10 %, todos los modelos marcan a 73 estudiantes, así que la Precision y el F1-score dependen directamente del Recall (sección 9): con d detectados, Recall = d / 39, Precision = d / 73 y F1-score = 2d / 112.

**Tabla 4b. Corte de 0,5 sobre la probabilidad sin corregir.** Es el uso clásico de un modelo: se marca a quien tiene una probabilidad mayor que 0,5, como hace `predict` de scikit-learn. En las versiones con balanceo se usa la probabilidad **sin corregir**, la que sale del modelo entrenado con los datos balanceados; en las versiones sin balanceo, la probabilidad del modelo. Aquí el número de marcados cambia de un modelo a otro.

| Columna | Qué es |
| --- | --- |
| `marcados` | Estudiantes con probabilidad sin corregir mayor que 0,5 |
| `detectados` | Desertores entre los marcados |
| `Recall`, `Precision`, `F1-score` | Para los desertores, con ese corte; la Precision vale 0 si no se marca a nadie |

Como control, las cifras del Gradient Boosting sin balanceo deben ser las del notebook 5.4: 0,641 en Recall al 10 % y 0,484 en Average Precision.

    Prueba, segundo semestre: 734 estudiantes y 39 desertores
    Deserción real: 0.053
    Control: el Gradient Boosting sin balanceo reproduce las cifras del notebook 5.4
    
    Tabla 4a. Orden de la lista, calibración y 10 % de mayor riesgo (73 marcados)
                                         Average Precision  ROC AUC  pendiente_calibracion  riesgo_promedio_corregido  Recall al 10 %  Precision al 10 %  F1-score al 10 %
    algoritmo           version                                                                                                                                           
    arbol_decision      sin_balanceo                 0.375    0.836                  0.604                      0.047           0.564              0.301             0.393
                        con_balanceo                 0.313    0.886                  0.825                      0.038           0.487              0.260             0.339
                        escalar_primero              0.315    0.895                  0.806                      0.038           0.487              0.260             0.339
    regresion_logistica sin_balanceo                 0.474    0.909                  1.063                      0.049           0.744              0.397             0.518
                        con_balanceo                 0.470    0.890                  0.884                      0.048           0.692              0.370             0.482
                        escalar_primero              0.461    0.889                  0.883                      0.048           0.692              0.370             0.482
    bosque_aleatorio    sin_balanceo                 0.486    0.894                  1.660                      0.052           0.718              0.384             0.500
                        con_balanceo                 0.398    0.882                  1.624                      0.035           0.667              0.356             0.464
                        escalar_primero              0.410    0.892                  1.501                      0.032           0.667              0.356             0.464
    aumento_gradiente   sin_balanceo                 0.484    0.908                  1.144                      0.049           0.641              0.342             0.446
                        con_balanceo                 0.435    0.862                  0.969                      0.028           0.641              0.342             0.446
                        escalar_primero              0.418    0.883                  1.102                      0.031           0.641              0.342             0.446
    xgboost             sin_balanceo                 0.486    0.904                  1.044                      0.048           0.641              0.342             0.446
                        con_balanceo                 0.418    0.861                  0.943                      0.026           0.641              0.342             0.446
                        escalar_primero              0.416    0.870                  0.964                      0.026           0.615              0.329             0.429
    red_neuronal        sin_balanceo                 0.528    0.927                  1.042                      0.054           0.718              0.384             0.500
                        con_balanceo                 0.427    0.910                  1.035                      0.051           0.692              0.370             0.482
                        escalar_primero              0.425    0.910                  1.062                      0.047           0.667              0.356             0.464 
    
    Tabla 4b. Corte de 0.5 sobre la probabilidad sin corregir
                                         marcados  detectados  Recall  Precision  F1-score
    algoritmo           version                                                           
    arbol_decision      sin_balanceo            9           6   0.154      0.667     0.250
                        con_balanceo           45          16   0.410      0.356     0.381
                        escalar_primero        45          16   0.410      0.356     0.381
    regresion_logistica sin_balanceo           12           7   0.179      0.583     0.275
                        con_balanceo           54          22   0.564      0.407     0.473
                        escalar_primero        53          22   0.564      0.415     0.478
    bosque_aleatorio    sin_balanceo            0           0   0.000      0.000     0.000
                        con_balanceo           19           8   0.205      0.421     0.276
                        escalar_primero        22          11   0.282      0.500     0.361
    aumento_gradiente   sin_balanceo           10           8   0.205      0.800     0.327
                        con_balanceo           29          15   0.385      0.517     0.441
                        escalar_primero        30          15   0.385      0.500     0.435
    xgboost             sin_balanceo           16          10   0.256      0.625     0.364
                        con_balanceo           25          13   0.333      0.520     0.406
                        escalar_primero        26          14   0.359      0.538     0.431
    red_neuronal        sin_balanceo           18          11   0.282      0.611     0.386
                        con_balanceo           62          25   0.641      0.403     0.495
                        escalar_primero        54          23   0.590      0.426     0.495


### Comparaciones en la prueba (Tabla 5)

**Tabla 5.** `escalar_primero` menos la versión actual para los 6 algoritmos, en Average Precision y Recall al 10 %. Una diferencia positiva significa que `escalar_primero` queda por encima. Usa las predicciones de la sección 11 y no escribe archivos.

| Columna | Qué es |
| --- | --- |
| `diferencia` | Valor en la prueba (734 estudiantes del segundo semestre, 39 desertores) |
| `limite_inferior`, `limite_superior` | Intervalo del 95 % por percentiles de la diferencia fila a fila en 2.000 pruebas alternativas: se sortean estudiantes con reemplazo, con todos sus registros, con la semilla 42 (`resample_students`), como en los notebooks 5.4, 5.5 y 5.7 |
| `valor_p` | Remuestreo en pares (`bootstrap_p_value`); los empates en cero cuentan en las dos colas |
| `valor_p_holm` | Corrección de Holm sobre las 6 comparaciones de cada métrica |
| `¿Diferencia?` | Sí solo si se cumplen las tres condiciones de la sección 1: valor p de Holm menor que 0,05, intervalo que excluye el cero y diferencia, en valor absoluto, mayor que 0,044 en Average Precision o 0,037 en Recall al 10 % |

**Control de coherencia.** Las pruebas alternativas son las mismas de los notebooks 5.4 y 5.7, porque se sortean con la misma semilla sobre los mismos registros. Por eso la diferencia del Gradient Boosting con la versión actual menos sin balanceo debe reproducir la del 5.4, a 3 decimales: −0,049 (de −0,118 a +0,021) en Average Precision y 0,000 (de −0,104 a +0,125) en Recall al 10 %. Si no, la celda se detiene. Esa comparación es solo un control y no forma parte de la Tabla 5.

    2000 pruebas alternativas en 0.7 minutos
    
    Control: el Gradient Boosting actual menos sin balanceo reproduce el notebook 5.4
    


    Tabla 5. Average Precision: escalar_primero menos actual en la prueba
    (umbral de relevancia práctica: 0.044)
                         diferencia  limite_inferior  limite_superior valor_p valor_p_holm ¿Diferencia?
    arbol_decision            0.002           -0.001            0.007   0.454        1.000           No
    regresion_logistica      -0.009           -0.036            0.012   0.548        1.000           No
    bosque_aleatorio          0.012           -0.020            0.041   0.414        1.000           No
    aumento_gradiente        -0.017           -0.071            0.045   0.712        1.000           No
    xgboost                  -0.001           -0.030            0.036   0.904        1.000           No
    red_neuronal             -0.002           -0.028            0.022   0.919        1.000           No 
    
    Tabla 5. Recall al 10 %: escalar_primero menos actual en la prueba
    (umbral de relevancia práctica: 0.037)
                         diferencia  limite_inferior  limite_superior valor_p valor_p_holm ¿Diferencia?
    arbol_decision            0.000            0.000            0.000   1.000        1.000           No
    regresion_logistica       0.000           -0.029            0.061   1.000        1.000           No
    bosque_aleatorio          0.000           -0.064            0.065   1.000        1.000           No
    aumento_gradiente         0.000           -0.100            0.093   1.000        1.000           No
    xgboost                  -0.026           -0.065            0.065   1.000        1.000           No
    red_neuronal             -0.026           -0.081            0.057   1.000        1.000           No 
    


## 13. Lectura

**Controles.** Los pliegues son los mismos del notebook 5.3. En el pliegue de control (repetición 0, grupo 0), los 6 algoritmos con la versión actual reproducen el Average Precision y el Recall al 10 % guardados por el 5.3; el Gradient Boosting con balanceo da 0,6886. El balanceo con el orden de la directora pasa todos los controles en las 30 partes de entrenamiento y los 2 momentos: de 0,2497 a 0,25 desertores por no desertor, creados sin vacíos en sus numéricas, primer semestre vacío en los creados del periodo 1, numéricas dentro del rango de los desertores reales del momento y categorías que existen en ellos. Sobre todo el entrenamiento, los dos órdenes crean el mismo número de registros: 304 en el periodo 1 y 540 en el periodo 2. Cada candidato tiene sus 30 mediciones, y cada uno de los 2.937 estudiantes del segundo semestre se midió una vez por repetición. En la prueba, el Gradient Boosting sin balanceo reproduce las cifras del notebook 5.4 (0,641 en Recall al 10 % y 0,484 en Average Precision), y su diferencia con la versión actual con balanceo reproduce la del 5.4.

**Validación cruzada: orden de la directora frente al actual (Tabla 2).** Ninguna de las 12 comparaciones muestra una diferencia. Las diferencias van de −0,012 a 0,000 en Average Precision y de −0,010 a +0,013 en Recall al 10 %, todas por debajo de los umbrales de relevancia práctica (0,044 y 0,037); los 12 intervalos incluyen el cero y los valores p de Holm son de 0,760 o más. La diferencia más grande en Average Precision es la del Random Forest: −0,012 (de −0,027 a +0,004; valor p de 0,127 sin corregir y de 0,760 con Holm). En el Gradient Boosting, −0,007 en Average Precision y −0,002 en Recall al 10 %.

**Las demás métricas (Tabla 1, descriptiva).** Entre los dos órdenes, los promedios de ROC AUC, Precision al 10 % y F1-score al 10 % difieren 0,009 o menos en los 6 algoritmos. Al 10 %, la Precision y el F1-score siguen al Recall, porque todos los modelos marcan al mismo número de estudiantes (sección 9).

**Corte de 0,5 en la validación cruzada (Tabla 1, descriptiva).** Con el corte de 0,5 sobre la probabilidad sin corregir, los dos órdenes con balanceo dan casi lo mismo: en cada algoritmo, el promedio de marcados por grupo difiere 0,5 o menos, el de detectados 0,2 o menos, el Recall 0,011 o menos, el F1-score 0,015 o menos y la Precision 0,035 o menos. En el Gradient Boosting, la versión actual marca 13,8 estudiantes por grupo y detecta 7,2 (Recall de 0,465, Precision de 0,538 y F1-score de 0,492), y el orden de la directora marca 14,2 y detecta 7,2 (0,467, 0,519 y 0,486). En la red neuronal, 20,0 marcados y 7,9 detectados (0,508, 0,397 y 0,442) frente a 19,5 y 7,8 (0,500, 0,402 y 0,442). Sin balanceo, los modelos marcan a muy pocos estudiantes con ese corte: el Gradient Boosting, 7,2 por grupo (Recall de 0,312 y Precision de 0,693); la red neuronal, 5,1 (Recall de 0,158), y el Random Forest, 0,1, sin ningún desertor detectado. Con el corte de 0,5, el balanceo sube el Recall porque marca a más estudiantes, no porque ordene mejor la lista: marcando al 10 % de mayor riesgo (unos 29 por grupo), el Gradient Boosting sin balanceo llega a un Recall de 0,663.

**Frente a sin balanceo (Tabla 3, descriptiva).** Con el orden de la directora, las diferencias con la versión sin balanceo quedan cerca de las del orden actual. En Average Precision van de −0,017 a 0,000 en 5 de los 6 algoritmos, y la red neuronal queda en +0,061, igual que con el orden actual. En Recall al 10 % van de −0,011 a +0,006 en esos 5 algoritmos, y la red neuronal queda en +0,053 (+0,062 con el orden actual). La red neuronal parte del promedio más bajo sin balanceo (0,365 en Average Precision) y, con balanceo, sigue lejos de los mejores (0,426 con los dos órdenes, frente a 0,512 a 0,521 del Gradient Boosting y XGBoost).

**Prueba: orden de la directora frente al actual (Tablas 4 y 5, descriptivas).** Es el quinto uso de la prueba, con 734 estudiantes del segundo semestre y 39 desertores: un desertor mueve el Recall al 10 % en 0,026. Ninguna de las 12 comparaciones de la Tabla 5 muestra una diferencia: van de −0,017 a +0,012 en Average Precision y de −0,026 a 0,000 en Recall al 10 %, con valores p de Holm de 1,000 e intervalos que incluyen el cero.

- **10 % de mayor riesgo (73 marcados).** El Gradient Boosting encuentra los mismos 25 de los 39 desertores con los dos órdenes (Recall de 0,641). El árbol de decisión, la regresión logística y el Random Forest también encuentran los mismos (19, 27 y 26). XGBoost y la red neuronal encuentran uno menos con el orden de la directora: 24 frente a 25, y 26 frente a 27.
- **Corte de 0,5 sobre la probabilidad sin corregir (Tabla 4b).** Las dos versiones marcan y detectan casi lo mismo en el árbol de decisión (45 marcados y 16 detectados con las dos), la regresión logística (54 y 53 marcados, 22 detectados), el Gradient Boosting (29 y 30 marcados, 15 detectados) y XGBoost (25 y 26 marcados, 13 y 14 detectados). La distancia es mayor en el Random Forest (19 y 22 marcados, 8 y 11 detectados) y en la red neuronal (62 y 54 marcados, 25 y 23 detectados).

**Frente a sin balanceo en la prueba (Tabla 4).** Con los dos órdenes, cada algoritmo con balanceo queda por debajo de su versión sin balanceo en Average Precision (el Gradient Boosting, 0,435 y 0,418 frente a 0,484) e igual o por debajo en Recall al 10 % (el Gradient Boosting, 0,641 con las tres versiones). Las 12 versiones con balanceo subestiman el riesgo promedio aun con la corrección: de 2,6 % a 5,1 %, frente a una deserción real de 5,3 %; sin balanceo, de 4,7 % a 5,4 %. Los ensambles de árboles con balanceo quedan más lejos: de 2,6 % a 3,5 %.

**El corte de 0,5 (Tabla 4b).** Sin balanceo, los modelos marcan a pocos estudiantes con el corte de 0,5 (de 0 a 18), y el Random Forest sin balanceo no marca a nadie: con una deserción de 5,3 %, pocas probabilidades pasan de 0,5. Con balanceo marcan más (de 19 a 62), pero el número cambia de un modelo a otro. Esto muestra por qué en este trabajo el número de marcados se fija por la capacidad de contacto (el 10 % de mayor riesgo) y no con un corte fijo de probabilidad.

## Conclusión

1. **El orden propuesto por la directora funciona y da resultados equivalentes al actual.** Escalar las numéricas, aplicar SMOTENC por momento con las categóricas declaradas, crear los dummies y entrenar el modelo pasa todos los controles del balanceo, con todo lo demás igual.
2. **Validación cruzada:** ninguna de las 12 comparaciones muestra una diferencia. Average Precision de −0,012 a 0,000 y Recall al 10 % de −0,010 a +0,013, todas por debajo de los umbrales (0,044 y 0,037) y con valores p de Holm de 0,760 o más. ROC AUC, Precision y F1-score al 10 % difieren 0,009 o menos. En el Gradient Boosting, −0,007 en Average Precision y −0,002 en Recall al 10 %.
3. **Prueba (descriptiva, 39 desertores):** ninguna diferencia. El Gradient Boosting encuentra los mismos 25 de los 39 desertores con los dos órdenes; XGBoost y la red neuronal, uno menos. Con el corte de 0,5, las dos versiones marcan y detectan casi lo mismo (Gradient Boosting: 29 o 30 marcados y 15 detectados); la distancia es mayor en el Random Forest y la red neuronal.
4. **Frente a sin balanceo**, con los dos órdenes, cada algoritmo con balanceo queda por debajo de su versión sin balanceo en Average Precision en la prueba, e igual o por debajo en Recall al 10 %, y subestima el riesgo promedio (de 2,6 % a 5,1 %, frente a 5,3 % real). Con el corte de 0,5, el Random Forest sin balanceo no marca a nadie: por eso el número de marcados se fija por la capacidad de contacto.
5. **Las conclusiones de los notebooks 5.3 y 5.7 y el modelo final no cambian.** El modelo elegido, Gradient Boosting sin balanceo, no lleva SMOTENC. Como no hay ninguna diferencia, los resultados de los notebooks 5.3, 5.4 y 5.7 se mantienen.

Este fue el quinto uso del conjunto de prueba, descriptivo.

## Referencias

- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research, 16*, 321–357.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281.
- Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation, 14*(1), 21–41.

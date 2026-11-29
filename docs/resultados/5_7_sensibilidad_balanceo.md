> Exportación sin código del notebook [`notebooks/5-models/experimento_a_uci/5_7_sensibilidad_balanceo.ipynb`](../../notebooks/5-models/experimento_a_uci/5_7_sensibilidad_balanceo.ipynb). Ejecutado el 28 de noviembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# 5.7 Sensibilidad del balanceo: SMOTENC con 0,50 frente a 0,25

**Objetivo.** Responder una pregunta de la directora: ¿cómo rinden los modelos con balanceo si SMOTENC crea más desertores? En el notebook 5.3, SMOTENC creó un desertor por cada cuatro no desertores (`sampling_strategy` = 0,25), y los modelos sin balanceo rindieron igual o mejor. Aquí se repite el balanceo con un desertor por cada dos no desertores (0,50) y se compara con las dos versiones del 5.3.

**Reglas fijadas antes de ejecutar:** sección 5.13 del plan de acción (`docs/plan_accion_experimento_a.md`), resumidas en la sección 1.

**Entradas** (solo lectura): `data/04_feature/uci_features_{train,test}.parquet`, `conf/data_preparation/experimento_a_features.json` y, en `data/07_model_output/`, `uci_cv_ampliada_10_grupos_metricas.parquet` y `uci_cv_ampliada_10_grupos_predicciones.parquet` (notebook 5.3) y `uci_prueba_modelos_predicciones.parquet` (notebook 5.4).

**Salidas** (archivos nuevos en `data/07_model_output/`; ningún archivo existente se modifica): la carpeta `sensibilidad_balanceo_050/` con los resultados por candidato y repetición, `uci_cv_balanceo_050_metricas.parquet`, `uci_cv_balanceo_050_predicciones.parquet` y `uci_prueba_balanceo_050_predicciones.parquet`.

## 1. Decisiones fijadas antes de ejecutar

Fijadas el 26 de noviembre de 2026 (Issue 91; sección 5.13 del plan de acción).

| Tema | Qué se hace |
| --- | --- |
| Candidatos nuevos | Los 6 algoritmos del 5.3 con SMOTENC y `sampling_strategy` = 0,50 (`con_balanceo_050__<algoritmo>`). Todo lo demás igual: `k_neighbors` = 5, semilla 42, las mismas variables, las mismas cuadrículas de perillas y la misma búsqueda interna en cada pliegue |
| Corrección de porcentajes | La del 5.3 (Saerens, Latinne y Decaestecker, 2002), dividiendo entre 0,50 en lugar de 0,25 |
| Validación cruzada | Los mismos 30 pliegues del 5.3 (10 grupos × 3 repeticiones), comprobado con una aserción. Cada repetición se guarda en su archivo y se carga si ya existe |
| Tabla de la validación cruzada | Average Precision (métrica de selección) y Recall al 10 % (métrica de presentación), con su promedio y su error estándar corregido (Nadeau y Bengio, 2003), de las 3 versiones de cada algoritmo: sin balanceo, 0,25 y 0,50. Las dos primeras se leen de lo guardado por el 5.3 |
| Comparación formal | Solo 0,50 frente a 0,25, por algoritmo y emparejada por pliegue: diferencia promedio (0,50 menos 0,25), valor p de la prueba t corregida (`corrected_p_value` con 10 grupos) y corrección de Holm (1979) sobre las 6 comparaciones de cada métrica. Hay diferencia si el valor p de Holm es menor que 0,05 |
| Frente a sin balanceo | La diferencia promedio (0,50 menos sin balanceo) solo se muestra, sin prueba |
| Conjunto de prueba | Los 6 modelos con 0,50 se entrenan con todo el entrenamiento. Tabla con Average Precision, ROC AUC, Recall al 10 %, pendiente de calibración y riesgo promedio corregido de las 18 versiones en el segundo semestre; las 12 de 0,25 y sin balanceo se leen de lo guardado por el notebook 5.4. **Es el cuarto uso del conjunto de prueba**, descriptivo: la prueba no elige |
| Orden | Por algoritmo, en el orden de simplicidad del 5.3; dentro de cada uno, sin balanceo, 0,25 y 0,50 |
| Fuera de este notebook | Brecha entre entrenamiento y validación, métricas por clase, remuestreo y comparaciones en la prueba. Se pueden agregar después con los archivos guardados |
| Lectura | Se escribe después de ejecutar, con las cifras. No se fija de antemano si cambia el modelo elegido |
| Agregado después de ver las Tablas 1 a 4 | Tabla 5 (sección 11, pedida por el autor el 26 de noviembre de 2026): 0,50 frente a 0,25 en la prueba para los 6 algoritmos, y 0,50 y 0,25 frente a sin balanceo solo para el Gradient Boosting, en Average Precision y Recall al 10 %. Remuestreo pareado del notebook 5.5 (2.000 pruebas alternativas, semilla 42, `resample_students` y `bootstrap_p_value`), intervalo por percentiles y Holm sobre las 6 comparaciones (o las 2 del Gradient Boosting) de cada métrica. Usa las predicciones guardadas y no escribe archivos |

## 2. Librerías

    Pandas version: 3.0.6
    scikit-learn version: 1.9.1
    imbalanced-learn version: 0.14.2
    xgboost version: 3.4.1
    statsmodels version: 0.15.0


## 3. Datos y constantes

Mismos datos de entrenamiento y prueba de los notebooks 5.3 y 5.4. Cada candidato se nombra con su versión y su algoritmo, separados por `__`: `sin_balanceo`, `con_balanceo` (0,25, del 5.3) y `con_balanceo_050` (0,50, nuevo). La versión se lee completa, antes de `__`, para que 0,25 y 0,50 no se confundan.

    Entrenamiento: (6304, 32) | Prueba: (1576, 32)
    Candidatos nuevos (6): ['con_balanceo_050__arbol_decision', 'con_balanceo_050__regresion_logistica', 'con_balanceo_050__bosque_aleatorio', 'con_balanceo_050__aumento_gradiente', 'con_balanceo_050__xgboost', 'con_balanceo_050__red_neuronal']


## 4. Pliegues

Los estudiantes se reparten igual que en el notebook 5.3: 10 grupos, 3 veces con sorteos distintos, conservando la proporción de quienes desertan en cada momento y con los dos registros de un estudiante en el mismo grupo. La celda comprueba que cada estudiante del segundo semestre queda en la misma repetición y el mismo grupo que en los resultados guardados del 5.3. Así las comparaciones de la sección 9 son emparejadas: en cada pliegue, las tres versiones se miden con los mismos estudiantes.

    Pliegues: 10 grupos por 3 repeticiones, los mismos del notebook 5.3


## 5. Balanceo con 0,50

El mismo balanceo por momento del notebook 5.3 (`PeriodSMOTENC`), con 0,50 en lugar de 0,25. La tabla muestra cuántos registros crea sobre **todo** el conjunto de entrenamiento, solo como ilustración: en la validación cruzada, el balanceo se aplica en cada ronda y solo a su parte de entrenamiento, y los grupos de medición conservan solo registros reales.

SMOTENC redondea hacia abajo el número de desertores que crea, así que la proporción queda en 0,50 o apenas por debajo. La celda lo comprueba en cada momento.

    Desertores por cada no desertor tras balancear: {1: 0.4998, 2: 0.5}





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th></th>
      <th>registros</th>
      <th>desertores</th>
    </tr>
    <tr>
      <th>periodo</th>
      <th>creado</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th rowspan="2" valign="top">1</th>
      <th>False</th>
      <td>3367</td>
      <td>430</td>
    </tr>
    <tr>
      <th>True</th>
      <td>1038</td>
      <td>1038</td>
    </tr>
    <tr>
      <th rowspan="2" valign="top">2</th>
      <th>False</th>
      <td>2937</td>
      <td>155</td>
    </tr>
    <tr>
      <th>True</th>
      <td>1236</td>
      <td>1236</td>
    </tr>
  </tbody>
</table>
</div>



## 6. Validación cruzada con 0,50

El mismo procedimiento del notebook 5.3, secciones 6 a 8: en cada ronda, el candidato se entrena con los otros 9 grupos (con su búsqueda interna de perillas) y se mide en el grupo que quedó afuera, solo con registros reales del segundo semestre. Se guardan las mismas métricas y columnas que en el 5.3, incluidas las de la parte de entrenamiento, para poder agregar más análisis después sin volver a entrenar.

Los porcentajes se corrigen con las chances reales de la parte de entrenamiento de cada ronda, dividiendo entre 0,50. La corrección no cambia el orden de la lista, así que solo cambia la calibración.

Cada repetición de cada candidato se guarda en un archivo propio dentro de `sensibilidad_balanceo_050/`. Si los dos archivos de una repetición ya existen, se cargan; si existe solo uno, la celda se detiene para no sobrescribirlo.

    Ejecución por repetición lista; resultados en data/07_model_output/sensibilidad_balanceo_050


## 7. Corrida y verificación

Las 3 repeticiones de los 6 candidatos con 0,50 (30 mediciones por candidato). Si los archivos consolidados ya existen, se cargan sin volver a calcular; si existe solo uno, la celda se detiene. Después se comprueba que cada candidato tenga sus 30 mediciones y que cada estudiante del segundo semestre se haya medido exactamente una vez por repetición.

    Validación cruzada con 0,50 cargada desde data/07_model_output
    30 mediciones por candidato
    Cada uno de los 2937 estudiantes del segundo semestre se midió una vez
    por repetición, en un grupo que no se usó para entrenar


## 8. Validación cruzada: las tres versiones de cada algoritmo

**Tabla 1.** Una tabla por métrica, con una fila por algoritmo en el orden de simplicidad del 5.3. Para cada versión (sin balanceo, 0,25 y 0,50), el promedio de las 30 mediciones y su error estándar corregido para validación cruzada repetida (Nadeau y Bengio, 2003), igual que en el notebook 5.3. Las versiones sin balanceo y 0,25 se leen de `uci_cv_ampliada_10_grupos_metricas.parquet`, así que sus cifras son las del 5.3.

    Tabla 1. Average Precision en la validación cruzada (30 mediciones por versión)
                        sin_balanceo                con_balanceo                con_balanceo_050               
                            promedio error_estandar     promedio error_estandar         promedio error_estandar
    arbol_decision             0.367          0.044        0.369          0.032            0.375          0.045
    regresion_logistica        0.465          0.036        0.465          0.037            0.462          0.034
    bosque_aleatorio           0.466          0.043        0.461          0.041            0.424          0.035
    aumento_gradiente          0.516          0.041        0.518          0.043            0.502          0.043
    xgboost                    0.518          0.041        0.521          0.044            0.503          0.044
    red_neuronal               0.365          0.047        0.426          0.036            0.431          0.033 
    
    Tabla 1. Recall al 10 % en la validación cruzada (30 mediciones por versión)
                        sin_balanceo                con_balanceo                con_balanceo_050               
                            promedio error_estandar     promedio error_estandar         promedio error_estandar
    arbol_decision             0.578          0.048        0.592          0.033            0.579          0.039
    regresion_logistica        0.638          0.036        0.644          0.036            0.637          0.033
    bosque_aleatorio           0.620          0.037        0.605          0.037            0.602          0.036
    aumento_gradiente          0.663          0.037        0.654          0.036            0.642          0.042
    xgboost                    0.663          0.035        0.661          0.038            0.659          0.037
    red_neuronal               0.542          0.067        0.604          0.038            0.593          0.035 
    


## 9. Comparación de 0,50 frente a 0,25

**Tabla 2.** Para cada algoritmo y métrica, en cada uno de los 30 pliegues se resta la medición con 0,25 de la medición con 0,50, sobre los mismos estudiantes: una diferencia positiva significa que 0,50 queda por encima.

| Columna | Qué es |
| --- | --- |
| `diferencia` | Promedio de las 30 diferencias (0,50 menos 0,25) |
| `valor_p` | Prueba t corregida de Nadeau y Bengio (2003), `corrected_p_value` con 10 grupos |
| `valor_p_holm` | Valor p con la corrección de Holm (1979) sobre las 6 comparaciones de esa métrica |
| `¿Diferencia?` | Sí si el valor p de Holm es menor que 0,05 |

**Tabla 3.** Solo descriptiva: la diferencia promedio de 0,50 frente a sin balanceo, y como referencia la de 0,25 frente a sin balanceo (la del notebook 5.3, sección 14), sin prueba.

**Advertencia.** Los 30 pliegues no son independientes: cada ronda entrena con casi los mismos estudiantes y cada estudiante aparece en las 3 repeticiones. La corrección de Nadeau y Bengio compensa una parte, pero los valores p pueden salir más pequeños de lo que deberían. Un resultado no significativo es un argumento fuerte; uno significativo se lee con cautela.

    Tabla 2. Average Precision: 0,50 menos 0,25 en los 30 pliegues
                         diferencia valor_p valor_p_holm ¿Diferencia?
    arbol_decision            0.006   0.860        1.000           No
    regresion_logistica      -0.003   0.772        1.000           No
    bosque_aleatorio         -0.036   0.012        0.071           No
    aumento_gradiente        -0.016   0.454        1.000           No
    xgboost                  -0.018   0.220        1.000           No
    red_neuronal              0.005   0.860        1.000           No 
    


    Tabla 2. Recall al 10 %: 0,50 menos 0,25 en los 30 pliegues
                         diferencia valor_p valor_p_holm ¿Diferencia?
    arbol_decision           -0.013   0.694        1.000           No
    regresion_logistica      -0.007   0.710        1.000           No
    bosque_aleatorio         -0.003   0.904        1.000           No
    aumento_gradiente        -0.012   0.687        1.000           No
    xgboost                  -0.002   0.913        1.000           No
    red_neuronal             -0.011   0.757        1.000           No 
    
    Tabla 3. Average Precision: diferencia frente a sin balanceo (descriptiva, sin prueba)
                         con_balanceo_menos_sin_balanceo  con_balanceo_050_menos_sin_balanceo
    arbol_decision                                 0.003                                0.009
    regresion_logistica                            0.000                               -0.003
    bosque_aleatorio                              -0.005                               -0.042
    aumento_gradiente                              0.002                               -0.014
    xgboost                                        0.003                               -0.015
    red_neuronal                                   0.061                                0.066 
    
    Tabla 3. Recall al 10 %: diferencia frente a sin balanceo (descriptiva, sin prueba)
                         con_balanceo_menos_sin_balanceo  con_balanceo_050_menos_sin_balanceo
    arbol_decision                                 0.014                                0.001
    regresion_logistica                            0.006                               -0.001
    bosque_aleatorio                              -0.014                               -0.017
    aumento_gradiente                             -0.008                               -0.021
    xgboost                                       -0.002                               -0.004
    red_neuronal                                   0.062                                0.051 
    


## 10. Modelos finales con 0,50 y predicciones de la prueba

**Desde aquí se usa el conjunto de prueba. Es el cuarto uso** (los anteriores fueron el notebook 5.2 y las dos corridas del notebook 5.4). Es descriptivo y pedido por la directora: la prueba no elige.

Cada uno de los 6 candidatos con 0,50 se entrena con los 3.367 estudiantes de entrenamiento, con su mismo procedimiento, y da el riesgo de los 842 de prueba. La probabilidad se corrige con las chances reales de todo el entrenamiento, dividiendo entre 0,50; se guardan las dos versiones, como en el 5.4. Si el archivo ya existe, se carga sin volver a entrenar. Las 12 versiones sin balanceo y con 0,25 no se entrenan: se leen de `uci_prueba_modelos_predicciones.parquet` (notebook 5.4), y la celda comprueba que sus registros sean los mismos de la prueba, en el mismo orden.

    Predicciones de la prueba con 0,50 cargadas desde data/07_model_output
    Prueba: 1576 registros y 18 versiones


## 11. Métricas en la prueba

**Tabla 4.** Las 18 versiones en los estudiantes del segundo semestre de la prueba, calculadas como en el notebook 5.4:

| Columna | Qué es |
| --- | --- |
| `Recall al 10 %` | De los desertores, qué proporción queda entre el 10 % de mayor riesgo (73 llamadas), con el mismo desempate con semilla fija (`top_k_metrics`) |
| `Average Precision` | Área bajo la curva de Precision y Recall |
| `ROC AUC` | Área bajo la curva ROC |
| `pendiente_calibracion` | 1 es ideal; menor que 1, porcentajes demasiado extremos; mayor que 1, demasiado moderados |
| `riesgo_promedio_corregido` | Riesgo promedio predicho, con la corrección en las versiones con balanceo; en las versiones sin balanceo no hay corrección |

La pendiente y el riesgo promedio usan los porcentajes corregidos; las otras tres métricas dependen solo del orden de la lista, que la corrección no cambia. Como control, las cifras del Gradient Boosting sin balanceo deben ser las del notebook 5.4 (0,641 en Recall al 10 % y 0,484 en Average Precision).

    Prueba, segundo semestre: 734 estudiantes y 39 desertores
    Deserción real: 0.053
    Control: el Gradient Boosting sin balanceo reproduce las cifras del notebook 5.4
    
    Tabla 4. Métricas de las 18 versiones en la prueba (descriptivas: la prueba no elige)





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th></th>
      <th>Recall al 10 %</th>
      <th>Average Precision</th>
      <th>ROC AUC</th>
      <th>pendiente_calibracion</th>
      <th>riesgo_promedio_corregido</th>
    </tr>
    <tr>
      <th>algoritmo</th>
      <th>version</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th rowspan="3" valign="top">arbol_decision</th>
      <th>sin_balanceo</th>
      <td>0.564</td>
      <td>0.375</td>
      <td>0.836</td>
      <td>0.604</td>
      <td>0.047</td>
    </tr>
    <tr>
      <th>con_balanceo</th>
      <td>0.487</td>
      <td>0.313</td>
      <td>0.886</td>
      <td>0.825</td>
      <td>0.038</td>
    </tr>
    <tr>
      <th>con_balanceo_050</th>
      <td>0.615</td>
      <td>0.350</td>
      <td>0.893</td>
      <td>0.910</td>
      <td>0.039</td>
    </tr>
    <tr>
      <th rowspan="3" valign="top">regresion_logistica</th>
      <th>sin_balanceo</th>
      <td>0.744</td>
      <td>0.474</td>
      <td>0.909</td>
      <td>1.063</td>
      <td>0.049</td>
    </tr>
    <tr>
      <th>con_balanceo</th>
      <td>0.692</td>
      <td>0.470</td>
      <td>0.890</td>
      <td>0.884</td>
      <td>0.048</td>
    </tr>
    <tr>
      <th>con_balanceo_050</th>
      <td>0.667</td>
      <td>0.477</td>
      <td>0.917</td>
      <td>1.054</td>
      <td>0.048</td>
    </tr>
    <tr>
      <th rowspan="3" valign="top">bosque_aleatorio</th>
      <th>sin_balanceo</th>
      <td>0.718</td>
      <td>0.486</td>
      <td>0.894</td>
      <td>1.660</td>
      <td>0.052</td>
    </tr>
    <tr>
      <th>con_balanceo</th>
      <td>0.667</td>
      <td>0.398</td>
      <td>0.882</td>
      <td>1.624</td>
      <td>0.035</td>
    </tr>
    <tr>
      <th>con_balanceo_050</th>
      <td>0.692</td>
      <td>0.406</td>
      <td>0.892</td>
      <td>1.530</td>
      <td>0.022</td>
    </tr>
    <tr>
      <th rowspan="3" valign="top">aumento_gradiente</th>
      <th>sin_balanceo</th>
      <td>0.641</td>
      <td>0.484</td>
      <td>0.908</td>
      <td>1.144</td>
      <td>0.049</td>
    </tr>
    <tr>
      <th>con_balanceo</th>
      <td>0.641</td>
      <td>0.435</td>
      <td>0.862</td>
      <td>0.969</td>
      <td>0.028</td>
    </tr>
    <tr>
      <th>con_balanceo_050</th>
      <td>0.641</td>
      <td>0.409</td>
      <td>0.849</td>
      <td>0.929</td>
      <td>0.021</td>
    </tr>
    <tr>
      <th rowspan="3" valign="top">xgboost</th>
      <th>sin_balanceo</th>
      <td>0.641</td>
      <td>0.486</td>
      <td>0.904</td>
      <td>1.044</td>
      <td>0.048</td>
    </tr>
    <tr>
      <th>con_balanceo</th>
      <td>0.641</td>
      <td>0.418</td>
      <td>0.861</td>
      <td>0.943</td>
      <td>0.026</td>
    </tr>
    <tr>
      <th>con_balanceo_050</th>
      <td>0.615</td>
      <td>0.399</td>
      <td>0.856</td>
      <td>0.945</td>
      <td>0.020</td>
    </tr>
    <tr>
      <th rowspan="3" valign="top">red_neuronal</th>
      <th>sin_balanceo</th>
      <td>0.718</td>
      <td>0.528</td>
      <td>0.927</td>
      <td>1.042</td>
      <td>0.054</td>
    </tr>
    <tr>
      <th>con_balanceo</th>
      <td>0.692</td>
      <td>0.427</td>
      <td>0.910</td>
      <td>1.035</td>
      <td>0.051</td>
    </tr>
    <tr>
      <th>con_balanceo_050</th>
      <td>0.590</td>
      <td>0.413</td>
      <td>0.868</td>
      <td>0.631</td>
      <td>0.036</td>
    </tr>
  </tbody>
</table>
</div>



### Comparaciones en la prueba (Tabla 5)

*Agregada el 26 de noviembre de 2026, después de ver las Tablas 1 a 4, a pedido del autor.* Usa las predicciones guardadas: no entrena ni escribe archivos, y el remuestreo se calcula al ejecutar.

**Tabla 5a.** 0,50 menos 0,25 para los 6 algoritmos, en Average Precision y Recall al 10 %. **Tabla 5b.** Solo para el Gradient Boosting: 0,25 y 0,50 menos sin balanceo, el modelo elegido. Una diferencia positiva significa que la primera versión queda por encima.

| Columna | Qué es |
| --- | --- |
| `diferencia` | Valor en la prueba (734 estudiantes del segundo semestre, 39 desertores) |
| `limite_inferior`, `limite_superior` | Intervalo del 95 % por percentiles de la diferencia fila a fila en 2.000 pruebas alternativas: se sortean estudiantes con reemplazo, con todos sus registros, con la semilla 42 (`resample_students`), como en los notebooks 5.4 y 5.5 |
| `valor_p` | Remuestreo en pares (`bootstrap_p_value`); los empates en cero cuentan en las dos colas |
| `valor_p_holm` | Corrección de Holm sobre las 6 comparaciones de cada métrica en la Tabla 5a, y sobre las 2 en la Tabla 5b |
| `¿Diferencia?` | Sí solo si el valor p de Holm es menor que 0,05 y el intervalo excluye el cero, como en el notebook 5.5 |

**Control de coherencia.** Las pruebas alternativas son las mismas del notebook 5.4, porque se sortean con la misma semilla sobre los mismos registros. Por eso la diferencia del Gradient Boosting con 0,25 menos sin balanceo debe reproducir la del 5.4, a 3 decimales: −0,049 (de −0,118 a +0,021) en Average Precision y 0,000 (de −0,104 a +0,125) en Recall al 10 %. Si no, la celda se detiene.

    2000 pruebas alternativas en 0.6 minutos
    


    Control: el Gradient Boosting con 0,25 menos sin balanceo reproduce el notebook 5.4
    
    Tabla 5a. Average Precision: 0,50 menos 0,25 en la prueba
                         diferencia  limite_inferior  limite_superior valor_p valor_p_holm ¿Diferencia?
    arbol_decision            0.037           -0.052            0.118   0.470        1.000           No
    regresion_logistica       0.006           -0.055            0.057   0.826        1.000           No
    bosque_aleatorio          0.008           -0.041            0.059   0.738        1.000           No
    aumento_gradiente        -0.026           -0.086            0.036   0.419        1.000           No
    xgboost                  -0.019           -0.065            0.032   0.558        1.000           No
    red_neuronal             -0.014           -0.142            0.104   0.770        1.000           No 
    
    Tabla 5a. Recall al 10 %: 0,50 menos 0,25 en la prueba
                         diferencia  limite_inferior  limite_superior valor_p valor_p_holm ¿Diferencia?
    arbol_decision            0.128           -0.045            0.262   0.256        1.000           No
    regresion_logistica      -0.026           -0.104            0.068   0.959        1.000           No
    bosque_aleatorio          0.026           -0.030            0.079   1.000        1.000           No
    aumento_gradiente         0.000           -0.093            0.103   1.000        1.000           No
    xgboost                  -0.026           -0.103            0.108   1.000        1.000           No
    red_neuronal             -0.103           -0.214            0.028   0.165        0.990           No 
    
    Tabla 5b. Average Precision: Gradient Boosting con balanceo menos sin balanceo en la prueba
                             diferencia  limite_inferior  limite_superior valor_p valor_p_holm ¿Diferencia?
    0,25 menos sin balanceo      -0.049           -0.118            0.021   0.159        0.159           No
    0,50 menos sin balanceo      -0.075           -0.147           -0.003   0.043        0.086           No 
    
    Tabla 5b. Recall al 10 %: Gradient Boosting con balanceo menos sin balanceo en la prueba
                             diferencia  limite_inferior  limite_superior valor_p valor_p_holm ¿Diferencia?
    0,25 menos sin balanceo         0.0           -0.104            0.125   1.000        1.000           No
    0,50 menos sin balanceo         0.0           -0.074            0.095   1.000        1.000           No 
    


## 12. Lectura

**Verificación.** Los pliegues son los mismos del notebook 5.3. Con 0,50, SMOTENC deja 0,4998 desertores por cada no desertor en el primer momento y 0,5 en el segundo. Cada candidato tiene sus 30 mediciones, y cada uno de los 2.937 estudiantes del segundo semestre se midió una vez por repetición. En la prueba, el Gradient Boosting sin balanceo reproduce las cifras del notebook 5.4: 0,641 en Recall al 10 % y 0,484 en Average Precision.

**Validación cruzada: 0,50 frente a 0,25 (Tabla 2).** Ninguna de las 12 comparaciones muestra una diferencia. Con la corrección de Holm, los valores p son de 0,071 o más en Average Precision y de 1,000 en las seis de Recall al 10 %. La diferencia más grande es la del Random Forest en Average Precision: −0,036, con valor p de 0,012 sin corregir y de 0,071 con Holm. Todas las diferencias son menores que un error estándar del mejor promedio, el umbral de relevancia práctica del notebook 5.5: la mayor es 0,036 frente a 0,044 en Average Precision, y 0,013 frente a 0,037 en Recall al 10 %. Cuando hay movimiento, va hacia un rendimiento algo menor con 0,50:

- En Average Precision, 4 de los 6 algoritmos quedan por debajo (de −0,003 a −0,036) y 2 apenas por encima (árbol de decisión, +0,006, y red neuronal, +0,005).
- En Recall al 10 %, los 6 quedan por debajo (de −0,002 a −0,013).

**Frente a sin balanceo (Tabla 3, descriptiva).** Con 0,50, cuatro algoritmos quedan por debajo de su versión sin balanceo en las dos métricas: regresión logística (−0,003 en Average Precision y −0,001 en Recall al 10 %), Random Forest (−0,042 y −0,017), Gradient Boosting (−0,014 y −0,021) y XGBoost (−0,015 y −0,004). La red neuronal queda claramente por encima (+0,066 y +0,051) y el árbol de decisión, apenas (+0,009 y +0,001). Los dos parten de los promedios más bajos sin balanceo (0,365 y 0,367 en Average Precision) y, con 0,50, siguen lejos de los mejores: 0,431 y 0,375, frente a 0,516 a 0,521 del Gradient Boosting y XGBoost sin balanceo o con 0,25.

**El modelo elegido no cambia (Tabla 1).** El mejor promedio de Average Precision sigue siendo el de XGBoost con 0,25 (0,521, error estándar de 0,044), así que el umbral de la regla del error estándar sigue en 0,477. De las versiones con 0,50, solo el Gradient Boosting (0,502) y XGBoost (0,503) quedan dentro del umbral; las otras cuatro quedan por debajo (de 0,375 a 0,462). Las dos que entran son las menos simples del orden acordado (sin balanceo, 0,25 y 0,50), así que la regla sigue eligiendo el Gradient Boosting sin balanceo (0,516). En Average Precision, los mejores promedios siguen siendo los del Gradient Boosting y XGBoost sin balanceo o con 0,25 (de 0,516 a 0,521). En Recall al 10 %, esos cuatro quedan entre 0,654 y 0,663, y XGBoost con 0,50 (0,659) queda entre ellos.

**Prueba (Tabla 4, descriptiva).** Es el cuarto uso de la prueba, con 734 estudiantes y 39 desertores: un desertor mueve el Recall al 10 % en 0,026, así que una diferencia de pocos desertores cabe en el margen de la prueba. El Gradient Boosting encuentra los mismos 25 desertores con las tres versiones (Recall de 0,641), pero su Average Precision y su ROC AUC bajan al aumentar el balanceo: 0,484, 0,435 y 0,409 en Average Precision, y 0,908, 0,862 y 0,849 en ROC AUC. Entre algoritmos, los cambios no siguen un patrón fijo. Con 0,50 frente a 0,25, el Recall al 10 % sube en el árbol de decisión (de 0,487 a 0,615) y en el Random Forest (de 0,667 a 0,692), y baja en la regresión logística (de 0,692 a 0,667), XGBoost (de 0,641 a 0,615) y la red neuronal (de 0,692 a 0,590). La prueba no elige.

**Comparaciones en la prueba (Tabla 5, agregada después de ver las Tablas 1 a 4).** Ninguna de las 16 comparaciones muestra una diferencia con el criterio del notebook 5.5 (valor p de Holm menor que 0,05 e intervalo que excluye el cero).

- **0,50 frente a 0,25 (Tabla 5a).** Los valores p de Holm son de 1,000 en las seis de Average Precision y de 0,990 o más en Recall al 10 %, y todos los intervalos incluyen el cero. Las diferencias van de −0,026 a +0,037 en Average Precision y de −0,103 a +0,128 en Recall al 10 %. Las más grandes son las del árbol de decisión (+0,128, cinco desertores más; de −0,045 a +0,262) y la red neuronal (−0,103, cuatro desertores menos; de −0,214 a +0,028), en Recall al 10 %.
- **Gradient Boosting frente a sin balanceo (Tabla 5b).** En Average Precision, 0,25 queda en −0,049 (de −0,118 a +0,021; valor p de 0,159), la misma cifra del notebook 5.4, y 0,50 en −0,075. El intervalo de 0,50 (de −0,147 a −0,003) excluye el cero y su valor p es 0,043, pero con Holm sube a 0,086, así que no cumple el criterio: queda por debajo del modelo elegido sin una diferencia clara. En Recall al 10 %, las dos diferencias son 0,000 (valor p de 1,000), porque las tres versiones encuentran los mismos 25 desertores.

**Riesgo promedio (Tabla 4).** La deserción real del segundo semestre de la prueba es 5,3 %. Sin balanceo, los seis modelos quedan entre 4,7 % y 5,4 %. Los ensambles de árboles con balanceo (Random Forest, Gradient Boosting y XGBoost) lo subestiman aun con la corrección: entre 2,6 % y 3,5 % con 0,25, y entre 2,0 % y 2,2 % con 0,50. En ellos, más balanceo aleja más el riesgo promedio de la tasa real. La red neuronal sigue el mismo camino (5,1 % con 0,25 y 3,6 % con 0,50). En el árbol de decisión y la regresión logística casi no cambia entre 0,25 y 0,50: 3,8 % y 3,9 % en el árbol, y 4,8 % en las dos versiones de la regresión logística.

## Conclusión

1. **Con 0,50 se mantiene la conclusión del notebook 5.3:** el balanceo no mejora el ordenamiento de la lista y empeora el riesgo promedio.
2. **Validación cruzada:** ninguna diferencia significativa entre 0,50 y 0,25. Los valores p de Holm son de 0,071 o más en Average Precision y de 1,000 en Recall al 10 %, y todas las diferencias quedan por debajo de un error estándar del mejor promedio (0,044 y 0,037). Cuando hay movimiento, es hacia un rendimiento algo menor con 0,50: en 4 de los 6 algoritmos en Average Precision y en los 6 en Recall al 10 %.
3. **Frente a sin balanceo**, 0,50 iguala o queda por debajo, salvo en la red neuronal (+0,066 en Average Precision) y, por poco, en el árbol de decisión (+0,009). Los dos parten de los promedios más bajos (0,365 y 0,367) y siguen lejos de los mejores.
4. **El modelo elegido no cambia:** el Gradient Boosting sin balanceo. El Gradient Boosting y XGBoost con 0,50 quedan dentro de un error estándar del mejor promedio, pero son las versiones menos simples del orden acordado. Los mejores promedios de Average Precision siguen siendo los del Gradient Boosting y XGBoost sin balanceo o con 0,25.
5. **Prueba (descriptiva, 39 desertores):** el Gradient Boosting encuentra los mismos 25 desertores con las tres versiones. Su Average Precision baja de 0,484 a 0,435 y 0,409, y su ROC AUC, de 0,908 a 0,862 y 0,849, al aumentar el balanceo. Entre algoritmos, los cambios no siguen un patrón fijo. Con el remuestreo pareado (Tabla 5), ninguna de las 16 comparaciones muestra una diferencia; la más cercana es la del Gradient Boosting con 0,50 frente a sin balanceo en Average Precision (−0,075, de −0,147 a −0,003; valor p de 0,043 y de 0,086 con Holm).
6. **Riesgo promedio:** sin balanceo, de 4,7 % a 5,4 % frente a 5,3 % real. Los ensambles de árboles con balanceo lo subestiman aun con la corrección: de 2,6 % a 3,5 % con 0,25, y de 2,0 % a 2,2 % con 0,50.

Este fue el cuarto uso del conjunto de prueba, descriptivo y pedido por la directora.

## Referencias

- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research, 16*, 321–357.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281.
- Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation, 14*(1), 21–41.
- van den Goorbergh, R., van Smeden, M., Timmerman, D., & Van Calster, B. (2022). The harm of class imbalance corrections for risk prediction models: Illustration and simulation using logistic regression. *Journal of the American Medical Informatics Association, 29*(9), 1525–1534.

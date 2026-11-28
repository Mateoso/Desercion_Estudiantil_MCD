> Exportación sin código del notebook [`notebooks/5-models/experimento_a_uci/5_4_evaluacion_finalistas.ipynb`](../../notebooks/5-models/experimento_a_uci/5_4_evaluacion_finalistas.ipynb). Ejecutado el 28 de noviembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# 5.4 Evaluación en el conjunto de prueba y tabla resumen por clase

**Objetivo.** Ver cómo se comportan, con estudiantes que nadie usó, los 13 candidatos de la comparación ampliada (notebook 5.3), y reunir en una tabla sus métricas de entrenamiento, validación y prueba para quienes desertan y quienes no.

**Reglas fijadas antes de ejecutar:** sección 5.6 del plan de acción (`docs/plan_accion_experimento_a.md`), decisiones 5 y 6, y sección 5.7 (asesoría del 3 de noviembre de 2026).

| Tema | Qué se hace |
| --- | --- |
| Modelos | Los 13 candidatos se reentrenan con todo el conjunto de entrenamiento con su mismo procedimiento y predicen la prueba. El Gradient Boosting sin balanceo usa el modelo guardado del notebook 5.2 |
| Finalistas | Los candidatos dentro del umbral de la regla del error estándar (notebook 5.3, sección 19) tienen además intervalos por remuestreo y diferencias frente al ganador |
| Tabla resumen por clase | Precision, Recall y F1-score (definidas por clase en el notebook 5.3, sección 7) de desertores y no desertores, llamando al 10 % de mayor riesgo; Average Precision (área bajo la curva de Precision y Recall; `average_precision_score` en scikit-learn) y ROC AUC (área bajo la curva ROC). En entrenamiento, validación (promedio de 30 mediciones) y prueba |
| **El conjunto de prueba no elige** | El ganador es el que dio la regla con la validación cruzada. Este notebook es descriptivo: su resultado se reporta tal cual y no cambia el modelo final, aunque otro modelo salga mejor |

**Métricas.** Desde la asesoría del 7 de noviembre de 2026, los resultados se presentan primero con el **Recall al 10 %** de los desertores: qué proporción de ellos queda entre el 10 % de estudiantes con mayor riesgo (73 llamadas de 734 en la prueba). **Average Precision** sigue siendo la **métrica de selección**: con ella se eligieron el ganador y los finalistas en el notebook 5.3, por la regla fijada antes de correr.

Este es el tercer uso del conjunto de prueba (el primero fue el notebook 5.2 y el segundo la corrida anterior de este notebook, con los finalistas de 5 grupos). Se declara en el informe como un análisis descriptivo pedido por la directora.

**Entradas:** `data/04_feature/uci_features_{train,test}.parquet`, `data/07_model_output/uci_finalistas_prueba.json`, `uci_cv_ampliada_10_grupos_metricas.parquet`, `uci_cv_stacking_10_grupos_metricas.parquet`, `data/06_models/uci_modelo_escenario_A.joblib` y `data/07_model_output/uci_prueba_predicciones.parquet`.
**Salidas:** `data/07_model_output/uci_prueba_modelos_predicciones.parquet`, `uci_prueba_finalistas_remuestreo.parquet` y `uci_tabla_resumen_por_clase.parquet`.

## 1. Librerías

    Pandas version: 3.0.6
    scikit-learn version: 1.9.1
    imbalanced-learn version: 0.14.2
    xgboost version: 3.4.1


## 2. Datos y finalistas

Mismos conjuntos de entrenamiento y prueba de los notebooks anteriores. La lista de finalistas y el ganador vienen del notebook 5.3.

    Entrenamiento: (6304, 32) | Prueba: (1576, 32)
    Ganador (elegido con la validación cruzada): sin_balanceo__aumento_gradiente
    Finalistas: ['sin_balanceo__aumento_gradiente', 'sin_balanceo__xgboost', 'con_balanceo__aumento_gradiente', 'con_balanceo__xgboost', 'stacking']


## 3. Constantes

Las mismas del notebook 5.3, para que cada finalista se entrene exactamente con su procedimiento.

## 4. Balanceo por momento

El mismo balanceo del notebook 5.3: SMOTENC por separado en cada momento, solo al entrenar. Está en `balanceo.py` del paquete `desercion.experimento_a` (`PeriodSMOTENC`), y `build_model` lo pone primero en los candidatos con balanceo.

    Balanceo por momento listo


## 5. Procedimientos de los candidatos

Los mismos procedimientos del notebook 5.3, que están en el paquete `desercion.experimento_a`, compartidos por los notebooks 5.1 a 5.4:

- `modelos.py`: preparación de variables y algoritmos con su búsqueda de perillas (`build_model`).
- `balanceo.py`: corrección de porcentajes para los modelos balanceados (`real_odds` y `correct_probability`).
- `stacking.py`: stacking (`fit_stacking`).

La celda siguiente solo define `fit_candidate`, que traduce el nombre de un candidato a `build_model` o `fit_stacking`.

    Procedimientos de los candidatos listos


## 6. Modelos finales y predicciones

Cada uno de los 13 candidatos se entrena con los 3.367 estudiantes de entrenamiento y predice los 842 de prueba. En los modelos balanceados, la probabilidad se corrige con las chances reales de todo el entrenamiento; se guardan las dos versiones. El Gradient Boosting sin balanceo usa el modelo guardado del notebook 5.2, y la celda verifica que reproduce sus predicciones exactamente. Las predicciones se guardan y, si el archivo ya existe, se cargan sin volver a entrenar.

    Predicciones de la prueba cargadas desde data/07_model_output
    sin_balanceo__aumento_gradiente: reproduce las predicciones del notebook 5.2 (diferencia 0.0e+00)


## 7. Métricas

Por finalista, en el segundo semestre: Average Precision, ROC AUC, pendiente de calibración, riesgo promedio, desertores encontrados al llamar al 5 % (37 estudiantes) y al 10 % (73), y el Recall al 10 %. En el primer semestre, Average Precision como referencia. Además, la diferencia de Average Precision de cada finalista frente al ganador.

    Prueba: 734 registros del segundo semestre





    area__sin_balanceo__aumento_gradiente    0.484
    area__sin_balanceo__xgboost              0.486
    area__con_balanceo__aumento_gradiente    0.435
    area__con_balanceo__xgboost              0.418
    area__stacking                           0.509
    dtype: float64



## 8. Remuestreo de estudiantes

2.000 pruebas alternativas: se sortean estudiantes con reemplazo, con todos sus registros, igual que en el notebook 5.2. Da el margen de cada métrica.

    2000 pruebas alternativas en 1.8 minutos


## 9. Recall al 10 % y Average Precision por finalista

Valor en la prueba e intervalo del 95 %.

1. **Recall al 10 % (métrica de presentación)** de cada finalista, y su diferencia frente al ganador, sobre los mismos estudiantes en cada prueba alternativa. Las diferencias se calculan aquí y no se guardan. Son descriptivas: la prueba no elige (decisión 6 de la sección 5.6).
2. **Average Precision (métrica de selección).** Sus diferencias frente al ganador van en la sección 10.

    Recall al 10 % (métrica de presentación)
                                     valor  limite_inferior  limite_superior
    sin_balanceo__aumento_gradiente  0.641            0.489            0.781
    sin_balanceo__xgboost            0.641            0.500            0.791
    con_balanceo__aumento_gradiente  0.641            0.489            0.795
    con_balanceo__xgboost            0.641            0.481            0.778
    stacking                         0.692            0.562            0.838
    
    Recall al 10 %: finalista menos ganador (descriptivo)
                                     diferencia  limite_inferior  limite_superior               lectura
    sin_balanceo__xgboost                 0.000           -0.070            0.098  sin diferencia clara
    con_balanceo__aumento_gradiente       0.000           -0.104            0.125  sin diferencia clara
    con_balanceo__xgboost                 0.000           -0.116            0.098  sin diferencia clara
    stacking                              0.051            0.000            0.156  sin diferencia clara
    
    Average Precision (métrica de selección)





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>valor</th>
      <th>limite_inferior</th>
      <th>limite_superior</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>sin_balanceo__aumento_gradiente</th>
      <td>0.484</td>
      <td>0.331</td>
      <td>0.632</td>
    </tr>
    <tr>
      <th>sin_balanceo__xgboost</th>
      <td>0.486</td>
      <td>0.326</td>
      <td>0.633</td>
    </tr>
    <tr>
      <th>con_balanceo__aumento_gradiente</th>
      <td>0.435</td>
      <td>0.275</td>
      <td>0.589</td>
    </tr>
    <tr>
      <th>con_balanceo__xgboost</th>
      <td>0.418</td>
      <td>0.266</td>
      <td>0.583</td>
    </tr>
    <tr>
      <th>stacking</th>
      <td>0.509</td>
      <td>0.345</td>
      <td>0.663</td>
    </tr>
  </tbody>
</table>
</div>



## 10. Diferencias frente al ganador

Diferencia de Average Precision de cada finalista menos la del ganador, sobre los mismos estudiantes en cada prueba alternativa. Es una lectura descriptiva: no cambia al ganador (decisión 6 de la sección 5.6).




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>valor</th>
      <th>limite_inferior</th>
      <th>limite_superior</th>
      <th>lectura</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>sin_balanceo__xgboost</th>
      <td>0.001</td>
      <td>-0.036</td>
      <td>0.036</td>
      <td>sin diferencia clara</td>
    </tr>
    <tr>
      <th>con_balanceo__aumento_gradiente</th>
      <td>-0.049</td>
      <td>-0.118</td>
      <td>0.021</td>
      <td>sin diferencia clara</td>
    </tr>
    <tr>
      <th>con_balanceo__xgboost</th>
      <td>-0.066</td>
      <td>-0.131</td>
      <td>0.005</td>
      <td>sin diferencia clara</td>
    </tr>
    <tr>
      <th>stacking</th>
      <td>0.025</td>
      <td>-0.034</td>
      <td>0.086</td>
      <td>sin diferencia clara</td>
    </tr>
  </tbody>
</table>
</div>



## 11. Calibración

Pendiente de calibración (con su intervalo) y riesgo promedio predicho frente a la deserción real del segundo semestre. En los modelos balanceados se muestran el riesgo promedio antes y después de la corrección.

    Deserción real en el segundo semestre de la prueba: 0.053
                                     valor  limite_inferior  limite_superior
    sin_balanceo__aumento_gradiente  1.144            0.941            1.423
    sin_balanceo__xgboost            1.044            0.850            1.308
    con_balanceo__aumento_gradiente  0.969            0.740            1.267
    con_balanceo__xgboost            0.943            0.716            1.246
    stacking                         1.086            0.888            1.355 
    





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>pendiente</th>
      <th>riesgo_promedio</th>
      <th>riesgo_promedio_sin_corregir</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>sin_balanceo__aumento_gradiente</th>
      <td>1.144</td>
      <td>0.049</td>
      <td>0.049</td>
    </tr>
    <tr>
      <th>sin_balanceo__xgboost</th>
      <td>1.044</td>
      <td>0.048</td>
      <td>0.048</td>
    </tr>
    <tr>
      <th>con_balanceo__aumento_gradiente</th>
      <td>0.969</td>
      <td>0.028</td>
      <td>0.085</td>
    </tr>
    <tr>
      <th>con_balanceo__xgboost</th>
      <td>0.943</td>
      <td>0.026</td>
      <td>0.079</td>
    </tr>
    <tr>
      <th>stacking</th>
      <td>1.086</td>
      <td>0.047</td>
      <td>0.047</td>
    </tr>
  </tbody>
</table>
</div>



## 12. ROC AUC, llamadas y primer semestre

Valores en la prueba: ROC AUC, desertores encontrados al llamar al 5 % y al 10 %, y Average Precision del primer semestre como referencia.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>area_roc</th>
      <th>casos_5%</th>
      <th>casos_10%</th>
      <th>area_primer_semestre</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>sin_balanceo__aumento_gradiente</th>
      <td>0.908</td>
      <td>16.0</td>
      <td>25.0</td>
      <td>0.363</td>
    </tr>
    <tr>
      <th>sin_balanceo__xgboost</th>
      <td>0.904</td>
      <td>17.0</td>
      <td>25.0</td>
      <td>0.389</td>
    </tr>
    <tr>
      <th>con_balanceo__aumento_gradiente</th>
      <td>0.862</td>
      <td>17.0</td>
      <td>25.0</td>
      <td>0.307</td>
    </tr>
    <tr>
      <th>con_balanceo__xgboost</th>
      <td>0.861</td>
      <td>17.0</td>
      <td>25.0</td>
      <td>0.320</td>
    </tr>
    <tr>
      <th>stacking</th>
      <td>0.917</td>
      <td>18.0</td>
      <td>27.0</td>
      <td>0.374</td>
    </tr>
  </tbody>
</table>
</div>



## 13. Métricas por clase en la prueba

Para los 13 modelos, en los 734 estudiantes del segundo semestre de la prueba: Average Precision, ROC AUC y, llamando al 10 % de mayor riesgo (73 estudiantes), Precision, Recall y F1-score de cada clase. Un estudiante llamado cuenta como predicción de deserción; uno no llamado, como no deserción.

    Prueba: 734 estudiantes del segundo semestre, 39 desertores
    Llamadas al 10 %: 73





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>area_precision_exhaustividad</th>
      <th>area_roc</th>
      <th>desertores__precision</th>
      <th>desertores__exhaustividad</th>
      <th>desertores__f1</th>
      <th>no_desertores__precision</th>
      <th>no_desertores__exhaustividad</th>
      <th>no_desertores__f1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>sin_balanceo__arbol_decision</th>
      <td>0.375</td>
      <td>0.836</td>
      <td>0.301</td>
      <td>0.564</td>
      <td>0.393</td>
      <td>0.974</td>
      <td>0.927</td>
      <td>0.950</td>
    </tr>
    <tr>
      <th>sin_balanceo__regresion_logistica</th>
      <td>0.474</td>
      <td>0.909</td>
      <td>0.397</td>
      <td>0.744</td>
      <td>0.518</td>
      <td>0.985</td>
      <td>0.937</td>
      <td>0.960</td>
    </tr>
    <tr>
      <th>sin_balanceo__bosque_aleatorio</th>
      <td>0.486</td>
      <td>0.894</td>
      <td>0.384</td>
      <td>0.718</td>
      <td>0.500</td>
      <td>0.983</td>
      <td>0.935</td>
      <td>0.959</td>
    </tr>
    <tr>
      <th>sin_balanceo__aumento_gradiente</th>
      <td>0.484</td>
      <td>0.908</td>
      <td>0.342</td>
      <td>0.641</td>
      <td>0.446</td>
      <td>0.979</td>
      <td>0.931</td>
      <td>0.954</td>
    </tr>
    <tr>
      <th>sin_balanceo__xgboost</th>
      <td>0.486</td>
      <td>0.904</td>
      <td>0.342</td>
      <td>0.641</td>
      <td>0.446</td>
      <td>0.979</td>
      <td>0.931</td>
      <td>0.954</td>
    </tr>
    <tr>
      <th>sin_balanceo__red_neuronal</th>
      <td>0.528</td>
      <td>0.927</td>
      <td>0.384</td>
      <td>0.718</td>
      <td>0.500</td>
      <td>0.983</td>
      <td>0.935</td>
      <td>0.959</td>
    </tr>
    <tr>
      <th>con_balanceo__arbol_decision</th>
      <td>0.313</td>
      <td>0.886</td>
      <td>0.260</td>
      <td>0.487</td>
      <td>0.339</td>
      <td>0.970</td>
      <td>0.922</td>
      <td>0.945</td>
    </tr>
    <tr>
      <th>con_balanceo__regresion_logistica</th>
      <td>0.470</td>
      <td>0.890</td>
      <td>0.370</td>
      <td>0.692</td>
      <td>0.482</td>
      <td>0.982</td>
      <td>0.934</td>
      <td>0.957</td>
    </tr>
    <tr>
      <th>con_balanceo__bosque_aleatorio</th>
      <td>0.398</td>
      <td>0.882</td>
      <td>0.356</td>
      <td>0.667</td>
      <td>0.464</td>
      <td>0.980</td>
      <td>0.932</td>
      <td>0.956</td>
    </tr>
    <tr>
      <th>con_balanceo__aumento_gradiente</th>
      <td>0.435</td>
      <td>0.862</td>
      <td>0.342</td>
      <td>0.641</td>
      <td>0.446</td>
      <td>0.979</td>
      <td>0.931</td>
      <td>0.954</td>
    </tr>
    <tr>
      <th>con_balanceo__xgboost</th>
      <td>0.418</td>
      <td>0.861</td>
      <td>0.342</td>
      <td>0.641</td>
      <td>0.446</td>
      <td>0.979</td>
      <td>0.931</td>
      <td>0.954</td>
    </tr>
    <tr>
      <th>con_balanceo__red_neuronal</th>
      <td>0.427</td>
      <td>0.910</td>
      <td>0.370</td>
      <td>0.692</td>
      <td>0.482</td>
      <td>0.982</td>
      <td>0.934</td>
      <td>0.957</td>
    </tr>
    <tr>
      <th>stacking</th>
      <td>0.509</td>
      <td>0.917</td>
      <td>0.370</td>
      <td>0.692</td>
      <td>0.482</td>
      <td>0.982</td>
      <td>0.934</td>
      <td>0.957</td>
    </tr>
  </tbody>
</table>
</div>



## 14. Tabla resumen: desertores

Pedido de la directora en la asesoría del 3 de noviembre: evaluar al modelo frente a quienes desertan, que es su objetivo principal. Una fila por modelo, en el orden de simplicidad. El Recall va primero (métrica de presentación); `metrica_principal` es Average Precision, la métrica de selección, y conserva el nombre con que está guardada. Para cada métrica, tres columnas:

| Columna | Qué es |
| --- | --- |
| `entrenamiento` | El modelo midiéndose con los registros reales del segundo semestre que vio al entrenar, promedio de las 30 rondas del notebook 5.3 |
| `validacion` | El modelo midiéndose con el grupo que dejó afuera en cada ronda, promedio de las 30 mediciones |
| `prueba` | El modelo entrenado con todo el entrenamiento, medido con los 734 estudiantes de prueba |

Una brecha grande entre entrenamiento y validación es señal de sobreajuste. La tabla completa, con la desviación de la validación y la brecha, queda en `data/07_model_output/uci_tabla_resumen_por_clase.parquet` (variable `summary_long`).

    Mediciones por modelo en la validación cruzada:
    configuracion
    sin_balanceo__arbol_decision         30
    sin_balanceo__regresion_logistica    30
    sin_balanceo__bosque_aleatorio       30
    sin_balanceo__aumento_gradiente      30
    sin_balanceo__xgboost                30
    sin_balanceo__red_neuronal           30
    con_balanceo__arbol_decision         30
    con_balanceo__regresion_logistica    30
    con_balanceo__bosque_aleatorio       30
    con_balanceo__aumento_gradiente      30
    con_balanceo__xgboost                30
    con_balanceo__red_neuronal           30
    stacking                             30 
    
    DESERTORES (clase 1)
                                      exhaustividad                       precision                              f1                   metrica_principal                  
                                      entrenamiento validacion prueba entrenamiento validacion prueba entrenamiento validacion prueba     entrenamiento validacion prueba
    modelo                                                                                                                                                               
    sin_balanceo__arbol_decision              0.659      0.578  0.564         0.348      0.308  0.301         0.455      0.402  0.393             0.447      0.367  0.375
    sin_balanceo__regresion_logistica         0.672      0.638  0.744         0.355      0.340  0.397         0.464      0.444  0.518             0.472      0.465  0.474
    sin_balanceo__bosque_aleatorio            0.939      0.620  0.718         0.496      0.331  0.384         0.649      0.431  0.500             0.814      0.466  0.486
    sin_balanceo__aumento_gradiente           0.796      0.663  0.641         0.421      0.354  0.342         0.551      0.461  0.446             0.686      0.516  0.484
    sin_balanceo__xgboost                     0.799      0.663  0.641         0.422      0.354  0.342         0.553      0.461  0.446             0.705      0.518  0.486
    sin_balanceo__red_neuronal                0.603      0.542  0.718         0.318      0.290  0.384         0.417      0.378  0.500             0.417      0.365  0.528
    con_balanceo__arbol_decision              0.652      0.592  0.487         0.345      0.316  0.260         0.451      0.412  0.339             0.439      0.369  0.313
    con_balanceo__regresion_logistica         0.673      0.644  0.692         0.356      0.344  0.370         0.465      0.448  0.482             0.469      0.465  0.470
    con_balanceo__bosque_aleatorio            0.885      0.605  0.667         0.468      0.323  0.356         0.612      0.421  0.464             0.789      0.461  0.398
    con_balanceo__aumento_gradiente           0.761      0.654  0.641         0.402      0.349  0.342         0.526      0.455  0.446             0.640      0.518  0.435
    con_balanceo__xgboost                     0.774      0.661  0.641         0.409      0.353  0.342         0.535      0.460  0.446             0.651      0.521  0.418
    con_balanceo__red_neuronal                0.786      0.604  0.692         0.415      0.323  0.370         0.543      0.421  0.482             0.628      0.426  0.427
    stacking                                  0.797      0.656  0.692         0.421      0.351  0.370         0.551      0.457  0.482             0.680      0.505  0.509


## 15. Tabla resumen: no desertores y ROC AUC

Las mismas columnas para quienes no desertan. ROC AUC va aparte: mide si el modelo ordena a un desertor por encima de un no desertor, y da el mismo valor mirada desde cualquiera de las dos clases.

    NO DESERTORES (clase 0)
                                          precision                   exhaustividad                              f1                  
                                      entrenamiento validacion prueba entrenamiento validacion prueba entrenamiento validacion prueba
    modelo                                                                                                                           
    sin_balanceo__arbol_decision              0.980      0.975  0.974         0.931      0.928  0.927         0.955      0.951  0.950
    sin_balanceo__regresion_logistica         0.981      0.979  0.985         0.932      0.931  0.937         0.956      0.954  0.960
    sin_balanceo__bosque_aleatorio            0.996      0.978  0.983         0.947      0.930  0.935         0.971      0.953  0.959
    sin_balanceo__aumento_gradiente           0.988      0.980  0.979         0.939      0.933  0.931         0.963      0.956  0.954
    sin_balanceo__xgboost                     0.988      0.980  0.979         0.939      0.933  0.931         0.963      0.956  0.954
    sin_balanceo__red_neuronal                0.977      0.973  0.983         0.928      0.926  0.935         0.952      0.949  0.959
    con_balanceo__arbol_decision              0.980      0.976  0.970         0.931      0.929  0.922         0.955      0.952  0.945
    con_balanceo__regresion_logistica         0.981      0.979  0.982         0.932      0.932  0.934         0.956      0.955  0.957
    con_balanceo__bosque_aleatorio            0.993      0.977  0.980         0.944      0.929  0.932         0.968      0.953  0.956
    con_balanceo__aumento_gradiente           0.986      0.980  0.979         0.937      0.932  0.931         0.961      0.955  0.954
    con_balanceo__xgboost                     0.987      0.980  0.979         0.938      0.933  0.931         0.962      0.956  0.954
    con_balanceo__red_neuronal                0.987      0.977  0.982         0.938      0.929  0.934         0.962      0.953  0.957
    stacking                                  0.988      0.980  0.982         0.939      0.932  0.934         0.963      0.955  0.957 
    
    AMBAS CLASES: ROC AUC
                                           area_roc                  
                                      entrenamiento validacion prueba
    modelo                                                           
    sin_balanceo__arbol_decision              0.911      0.852  0.836
    sin_balanceo__regresion_logistica         0.912      0.902  0.909
    sin_balanceo__bosque_aleatorio            0.984      0.879  0.894
    sin_balanceo__aumento_gradiente           0.959      0.908  0.908
    sin_balanceo__xgboost                     0.961      0.911  0.904
    sin_balanceo__red_neuronal                0.857      0.842  0.927
    con_balanceo__arbol_decision              0.901      0.843  0.886
    con_balanceo__regresion_logistica         0.911      0.897  0.890
    con_balanceo__bosque_aleatorio            0.975      0.883  0.882
    con_balanceo__aumento_gradiente           0.943      0.894  0.862
    con_balanceo__xgboost                     0.944      0.895  0.861
    con_balanceo__red_neuronal                0.951      0.889  0.910
    stacking                                  0.963      0.909  0.917


## 16. Matriz de confusión del ganador en la prueba

Llamando al 10 % de mayor riesgo (73 de 734): cuántos desertores quedan dentro de las llamadas (aciertos) y fuera (no detectados), y cuántos no desertores se llaman (falsas alarmas) o no.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Llamado (predice deserta)</th>
      <th>No llamado (predice no deserta)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Real: deserta</th>
      <td>25</td>
      <td>14</td>
    </tr>
    <tr>
      <th>Real: no deserta</th>
      <td>48</td>
      <td>647</td>
    </tr>
  </tbody>
</table>
</div>



## 17. Línea base: regla de aprobación

La regla más simple: ordenar a los estudiantes de menor a mayor tasa de aprobación del primer semestre (notebooks 3.4, 5.1 y 5.2). No se entrena, así que no tiene métricas de entrenamiento. Se mide en los mismos 30 grupos de validación del notebook 5.3 y en la misma prueba, con las mismas métricas. Los empates de la regla (muchos estudiantes con el 100 % de aprobación) se rompen al azar con la semilla fija, como en los modelos.

    Regla de aprobación: 30 mediciones en validación, los mismos grupos del 5.3
    Desertores encontrados en la prueba con 73 llamadas: 25 de 39





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>validacion</th>
      <th>desviacion_validacion</th>
      <th>prueba</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>area_precision_exhaustividad</th>
      <td>0.415</td>
      <td>0.095</td>
      <td>0.391</td>
    </tr>
    <tr>
      <th>area_roc</th>
      <td>0.879</td>
      <td>0.046</td>
      <td>0.904</td>
    </tr>
    <tr>
      <th>desertores__precision</th>
      <td>0.340</td>
      <td>0.049</td>
      <td>0.342</td>
    </tr>
    <tr>
      <th>desertores__exhaustividad</th>
      <td>0.637</td>
      <td>0.094</td>
      <td>0.641</td>
    </tr>
    <tr>
      <th>desertores__f1</th>
      <td>0.444</td>
      <td>0.064</td>
      <td>0.446</td>
    </tr>
    <tr>
      <th>no_desertores__precision</th>
      <td>0.979</td>
      <td>0.006</td>
      <td>0.979</td>
    </tr>
    <tr>
      <th>no_desertores__exhaustividad</th>
      <td>0.931</td>
      <td>0.005</td>
      <td>0.931</td>
    </tr>
    <tr>
      <th>no_desertores__f1</th>
      <td>0.954</td>
      <td>0.005</td>
      <td>0.954</td>
    </tr>
  </tbody>
</table>
</div>



## 18. Lectura

**Verificación.** El modelo guardado del notebook 5.2 reprodujo sus predicciones exactamente. Prueba: 734 estudiantes del segundo semestre y 39 desertores; llamar al 10 % son 73 estudiantes.

**Recall al 10 % de los finalistas (métrica de presentación).** Con 73 llamadas, el ganador encuentra 25 de los 39 desertores: Recall de 0,641 (intervalo de 0,489 a 0,781). XGBoost sin balanceo y los dos modelos balanceados encuentran también 25, con diferencias de 0,000 frente al ganador (intervalos de −0,070 a +0,098, de −0,104 a +0,125 y de −0,116 a +0,098). El stacking encuentra 27: 0,692 (de 0,562 a 0,838). Su diferencia con el ganador es +0,051, con intervalo de 0,000 a +0,156: el límite inferior es exactamente cero, así que el intervalo incluye el cero y la lectura es **sin diferencia clara**. En 1.779 de las 2.000 pruebas alternativas el stacking encuentra más desertores, en 216 tantos como el ganador y en 5 menos: la ventaja apunta a su favor, pero no alcanza a excluir el cero. Es una lectura descriptiva: la prueba no elige (decisión 6 de la sección 5.6).

**Average Precision de los finalistas (métrica de selección).** Los resultados de los cinco finalistas son idénticos a los de la evaluación anterior: los finalistas son los mismos y sus modelos finales se entrenan con todo el entrenamiento, sin depender de cómo se armaron los grupos. Average Precision: stacking 0,509; XGBoost sin balanceo 0,486; Gradient Boosting sin balanceo 0,484 (de 0,331 a 0,632); Gradient Boosting con balanceo 0,435; XGBoost con balanceo 0,418. Ninguna diferencia con el ganador excluye el cero: stacking +0,025 (de −0,034 a +0,086), XGBoost sin balanceo +0,001, Gradient Boosting con balanceo −0,049 (de −0,118 a +0,021) y XGBoost con balanceo −0,066 (de −0,131 a +0,005).

**Calibración, ROC AUC y llamadas.** Los tres finalistas sin balanceo aciertan el nivel de los porcentajes: 4,7 % a 4,9 % de riesgo promedio frente a 5,3 % real. Los balanceados quedan en 7,9 % a 8,5 % sin corregir y en 2,6 % a 2,8 % con la corrección. Con balanceo, ROC AUC baja de 0,90 a 0,86. Con 37 llamadas, los cinco encuentran de 16 a 18 desertores.

**Desertores: la clase que distingue a los modelos.** El ganador, llamando al 10 %, tiene en la prueba una Precision de 0,342, un Recall de 0,641 y un F1-score de 0,446: encuentra 25 de los 39 desertores, y 25 de cada 73 llamados desertan (matriz de confusión: 25 aciertos, 14 desertores no detectados, 48 falsas alarmas y 647 no desertores sin llamar). En la validación cruzada había dado 0,354, 0,663 y 0,461: la prueba confirma lo que anticipó la validación. En el entrenamiento da 0,421, 0,796 y 0,551, una brecha moderada.

**No desertores: casi iguales en todos los modelos.** Los 13 modelos tienen una Precision de 0,970 a 0,985, un Recall de 0,922 a 0,937 y un F1-score de 0,945 a 0,960 en la clase de los no desertores. No es un mérito de los modelos sino aritmética: con 73 llamadas entre 695 no desertores, ningún modelo puede bajar de 0,895 en ese Recall. Medido frente a todos los estudiantes, cualquier modelo parece excelente; lo que separa a un modelo bueno de uno malo está en la clase de los desertores, como señaló la directora.

**Los 13 modelos en la prueba.** Algunos modelos que la validación cruzada ubicó por debajo del ganador salen mejor en la prueba: la red neuronal sin balanceo saca 0,528 y encuentra 28 desertores; la regresión logística sin balanceo encuentra 29. La red neuronal sacó 0,365 en la validación y 0,417 con los mismos estudiantes que vio al entrenar: un modelo no rinde mejor con estudiantes nuevos que con los que memorizó, así que su 0,528 refleja el azar de esta muestra. Las diferencias son de pocos estudiantes (29 frente a 25 desertores encontrados; con 39 desertores, cada uno mueve el Recall en 0,026) y caben en el margen de la prueba, de cerca de ±0,15. Por eso la prueba no elige (decisión 6 de la sección 5.6): si eligiera, ganaría un modelo que la validación ubicó entre los peores.

**Balanceo en la tabla por clase.** El Gradient Boosting y XGBoost, con y sin balanceo, encuentran los mismos 25 desertores en las primeras 73 llamadas, así que sus métricas por clase son idénticas. Los balanceados ordenan peor a los estudiantes que quedan más abajo en la lista: su Average Precision baja a 0,435 y 0,418, y su ROC AUC a 0,86.

**Línea base: regla de aprobación (sección 17).** Medida en los mismos 30 grupos y en la misma prueba. Average Precision: 0,415 en validación y 0,391 en la prueba (la misma del notebook 5.2), frente a 0,516 y 0,484 del ganador. Llamando al 10 %, la regla encuentra casi los mismos desertores: Recall de 0,637 en validación frente a 0,663 del ganador, y 25 de 39 en la prueba, tantos como él. La ventaja del modelo está en el orden completo de la lista, en los primeros lugares (con 5 llamadas en la prueba, 5 desertores frente a 2; notebook 5.2) y en que da porcentajes de riesgo, que la regla no da.

## Conclusión

1. **Recall al 10 %: el ganador encuentra 25 de los 39 desertores con 73 llamadas** (0,641, intervalo de 0,489 a 0,781), en línea con la validación cruzada (0,663). Los otros tres finalistas encuentran también 25, y el stacking 27.
2. **El modelo final no cambia:** Gradient Boosting sin balanceo, elegido con Average Precision por la regla fijada antes con la validación cruzada de 10 grupos. Ningún finalista mostró en la prueba una diferencia clara frente a él, ni en Average Precision ni en Recall al 10 %.
3. **Precision y F1-score de los desertores:** 0,342 y 0,446 en la prueba (25 de cada 73 llamados desertan), en línea con la validación cruzada (0,354 y 0,461).
4. **Las métricas de los no desertores no distinguen a los modelos:** todas quedan cerca de 0,93 a 0,98 por cómo se construyen. La evaluación debe mirar a los desertores, que son el objetivo del modelo.
5. **Balancear no conviene en este problema:** no cambia los desertores encontrados en las primeras llamadas, empeora el orden del resto de la lista y deja los porcentajes de riesgo en la mitad o en el doble del nivel real.
6. **El stacking no mostró una ventaja clara:** encuentra 27 desertores frente a 25, y la diferencia apunta a su favor en 1.779 de 2.000 pruebas alternativas, pero su intervalo incluye el cero. Con la regla fijada antes de mirar la prueba, no justifica mantener seis modelos y un modelo jefe. Queda como trabajo futuro con datos que aporten señales distintas, como las variables psicológicas del Experimento B.
7. **La prueba no elige:** con 39 desertores, modelos que la validación ubicó entre los peores pueden salir primeros por azar.

Este fue el tercer uso del conjunto de prueba, descriptivo y pedido por la directora en la asesoría del 3 de noviembre de 2026. El resultado queda registrado en la decisión 10 del documento de decisiones de diseño.

## Referencias

- Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.
- Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation, 14*(1), 21–41.
- van den Goorbergh, R., van Smeden, M., Timmerman, D., & Van Calster, B. (2022). The harm of class imbalance corrections for risk prediction models: Illustration and simulation using logistic regression. *Journal of the American Medical Informatics Association, 29*(9), 1525–1534.
- Wolpert, D. H. (1992). Stacked generalization. *Neural Networks, 5*(2), 241–259.

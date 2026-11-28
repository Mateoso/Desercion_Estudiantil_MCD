> Exportación sin código del notebook [`notebooks/5-models/experimento_a_uci/5_3_comparacion_ampliada.ipynb`](../../notebooks/5-models/experimento_a_uci/5_3_comparacion_ampliada.ipynb). Ejecutado el 28 de noviembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# 5.3 Comparación ampliada de algoritmos y balanceo

**Objetivo.** Responder dos preguntas que sugirió la directora en la asesoría del 30 de octubre de 2026:

1. ¿Algún otro algoritmo predice mejor la deserción del segundo semestre que el Gradient Boosting elegido en el notebook 5.1?
2. ¿Balancear las clases del entrenamiento ayuda?

**Reglas fijadas antes de ejecutar:** sección 5.5 del plan de acción (`docs/plan_accion_experimento_a.md`) y decisión 10 del documento de decisiones (`docs/decisiones_diseno_experimento_a.md`); el análisis complementario, en la sección 5.6; los ajustes de la asesoría del 3 de noviembre de 2026, en la sección 5.7.

| Tema | Qué se hace |
| --- | --- |
| Candidatos | 12: seis algoritmos (árbol de decisión, regresión logística, Random Forest, Gradient Boosting, XGBoost y red neuronal), sin balanceo y con balanceo |
| Balanceo | SMOTENC con un desertor por cada cuatro no desertores, por separado en cada momento y solo en la parte de entrenamiento de cada ronda |
| Medición | Validación cruzada repetida y agrupada por estudiante: 10 grupos × 3 repeticiones (30 mediciones por candidato); perillas elegidas dentro de cada ronda. La corrida anterior, de 5 grupos × 5 repeticiones, quedó registrada en la decisión 10 |
| Métricas por clase | Precision, Recall y F1-score (definidas por clase en la sección 7) de desertores y no desertores, llamando al 10 % de mayor riesgo, en la parte de entrenamiento y en el grupo de validación de cada ronda; la tabla resumen va en el notebook 5.4 |
| Selección | Regla del error estándar: gana el candidato más simple cuyo promedio de Average Precision quede a menos de un error estándar del mejor |
| Análisis complementario | Stacking de los seis algoritmos sin balanceo, fijado después de ver la comparación (sección 5.6 del plan); se suma a la regla como candidato número 13 |
| Conjunto de prueba | **No se usa en este notebook.** La evaluación descriptiva de los finalistas va en el notebook 5.4 |
| Ampliación (asesoría del 13 de noviembre de 2026; sección 5.8) | Valor p de la comparación del Recall al 10 % frente a la regla de aprobación (prueba t corregida de Nadeau y Bengio) y prueba de Friedman descriptiva entre los 12 candidatos, en Average Precision y en Recall al 10 %. Se agregaron después de la comparación y no cambian el ganador ni la regla del error estándar |

**Métricas.** Desde la asesoría del 7 de noviembre de 2026, los resultados se presentan primero con el **Recall al 10 %** de los desertores, con su promedio y su error estándar corregido. **Average Precision** sigue siendo la **métrica de selección**: la regla del error estándar, el ganador y los finalistas se deciden con ella, como se fijó antes de ejecutar. En las tablas y en los archivos guardados aparece como `metrica_principal`, un nombre que se conserva porque así está guardada.

**Entradas:** `data/04_feature/uci_features_train.parquet` y `conf/data_preparation/experimento_a_features.json`.
**Salidas:** resultados por candidato y repetición en `data/07_model_output/comparacion_ampliada_10_grupos/`, archivos consolidados, configuración ganadora y lista de finalistas en `data/07_model_output/`.

## 1. Librerías

    Pandas version: 3.0.6
    scikit-learn version: 1.9.1
    imbalanced-learn version: 0.14.2
    xgboost version: 3.4.1


## 2. Datos

Mismos datos de entrenamiento del notebook 5.1: 3.367 estudiantes y 6.304 registros. Las variables financieras se cargan, pero el modelo principal no las usa (decisión 6).

    Registros de entrenamiento: (6304, 32)
             registros  desertores
    periodo                       
    1             3367         430
    2             2937         155


## 3. Constantes y candidatos

Cuadrículas de perillas de la sección 5.5 del plan. Los candidatos se listan en el **orden de simplicidad** de la decisión 9: primero los seis sin balanceo y luego los seis con balanceo; dentro de cada grupo, del algoritmo más simple al más complejo. Ese orden es el que usa la regla del error estándar para desempatar.

    12 candidatos; variables del primer semestre vacías en el periodo 1:
    ['Curricular units 1st sem (enrolled)', 'Curricular units 1st sem (evaluations)', 'Curricular units 1st sem (grade)', 'tasa_aprobacion_1er_sem', 'sin_evaluaciones_1er_sem', 'tiene_materias_homologadas_1er_sem']


## 4. Grupos de medición

Los estudiantes se reparten en **10 grupos**, 3 veces con sorteos distintos (sección 5.7 del plan). Cada grupo conserva la proporción de quienes desertan en el primer momento, en el segundo o no desertan, y los dos registros de un estudiante siempre quedan en el mismo grupo. Con 10 grupos, cada grupo de medición tiene cerca de 294 estudiantes del segundo semestre y 15 o 16 desertores. Los mismos grupos se usan para los 13 candidatos.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>registros_periodo_2</th>
      <th>casos_periodo_2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>min</th>
      <td>293.0</td>
      <td>15.0</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>293.7</td>
      <td>15.5</td>
    </tr>
    <tr>
      <th>max</th>
      <td>294.0</td>
      <td>16.0</td>
    </tr>
  </tbody>
</table>
</div>



## 5. Balanceo por momento con SMOTENC

SMOTENC crea desertores nuevos a partir de desertores reales parecidos (sus vecinos). Las variables numéricas se interpolan; en las categóricas y en las de sí o no se toma la categoría más frecuente entre los vecinos, para no inventar valores intermedios (Chawla y colaboradores, 2002).

Se aplica **por separado en cada momento**, para no mezclar registros con y sin notas del primer semestre. En el primer momento, las variables del primer semestre no participan y quedan vacías en los registros creados, como en los reales.

La tabla siguiente muestra el efecto sobre **todo** el conjunto de entrenamiento, solo como ilustración. En la validación cruzada, el balanceo se aplica en cada ronda y solo a su parte de entrenamiento; los grupos de medición conservan solo registros reales.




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
      <td>304</td>
      <td>304</td>
    </tr>
    <tr>
      <th rowspan="2" valign="top">2</th>
      <th>False</th>
      <td>2937</td>
      <td>155</td>
    </tr>
    <tr>
      <th>True</th>
      <td>540</td>
      <td>540</td>
    </tr>
  </tbody>
</table>
</div>



## 6. Candidatos

Cada candidato es una cadena de pasos de imbalanced-learn: balanceo (si corresponde), preparación de variables y algoritmo. El balanceo solo actúa al entrenar; al predecir, la cadena no crea registros.

- Árbol de decisión, Random Forest, Gradient Boosting y XGBoost reciben los vacíos del primer momento tal cual, porque los manejan de forma nativa.
- La regresión logística y la red neuronal reciben cero en esos vacíos, con las variables numéricas en la misma escala (igual que la regresión logística del notebook 5.1).
- Las perillas se eligen dentro de cada ronda, con una validación interna de 3 grupos por estudiante y Average Precision (área bajo la curva de Precision y Recall; `average_precision_score` en scikit-learn) del segundo semestre.

    Candidatos listos: ['sin_balanceo__arbol_decision', 'sin_balanceo__regresion_logistica', 'sin_balanceo__bosque_aleatorio', 'sin_balanceo__aumento_gradiente', 'sin_balanceo__xgboost', 'sin_balanceo__red_neuronal', 'con_balanceo__arbol_decision', 'con_balanceo__regresion_logistica', 'con_balanceo__bosque_aleatorio', 'con_balanceo__aumento_gradiente', 'con_balanceo__xgboost', 'con_balanceo__red_neuronal']


## 7. Corrección de porcentajes y métricas

Un modelo balanceado aprende como si la deserción fuera mayor que la real, y los porcentajes que entrega `predict_proba` salen inflados. Se corrigen por momento con la fórmula de cambio de proporción (Saerens, Latinne y Decaestecker, 2002):

$$\text{chances corregidas} = \text{chances del modelo} \times \frac{\text{chances reales del momento}}{0{,}25}$$

donde las chances son la probabilidad dividida entre su complemento, y las chances reales se calculan en la parte de entrenamiento de cada ronda. La corrección **no cambia el orden** de la lista, así que solo afecta a la calibración.

Por grupo de medición se calculan Average Precision, ROC AUC (área bajo la curva ROC) y, al llamar al 5 % y al 10 % de mayor riesgo, los desertores encontrados, Precision, Recall y F1-score.

**Métricas por clase (sección 5.7).** Llamando al 10 % de mayor riesgo, un estudiante llamado cuenta como predicción de deserción y uno no llamado como no deserción. Con eso se calculan Precision, Recall y F1-score de cada clase:

| Métrica | Desertores | No desertores |
| --- | --- | --- |
| Precision | De los llamados, cuántos desertan | De los no llamados, cuántos no desertan |
| Recall | De los desertores, cuántos se llaman | De los no desertores, cuántos no se llaman |
| F1-score | Equilibrio entre las dos anteriores | Equilibrio entre las dos anteriores |

    Funciones de medición listas


## 8. Ejecución por repetición

Cada repetición de cada candidato se guarda en un archivo propio. Si la corrida se interrumpe, al volver a ejecutar se cargan las repeticiones ya terminadas y solo se calculan las que faltan.

Para vigilar el sobreajuste, en cada ronda se miden también Average Precision, ROC AUC y las métricas por clase en la parte de entrenamiento, **solo con registros reales** del segundo momento. Una brecha amplia entre entrenamiento y validación es señal de sobreajuste.

    Ejecución por repetición lista; resultados en data/07_model_output/comparacion_ampliada_10_grupos


## 9. Prueba de tiempo (decisión 13)

Corre la repetición 0 de los 12 candidatos y muestra **solo el tiempo**, sin mirar el desempeño. Los resultados quedan guardados y se reutilizan en la corrida completa, así que este tiempo no se pierde.

    Repetición 0: 0 minutos
    Estimado de las 2 repeticiones restantes: 0.0 horas





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>minutos_repeticion_0</th>
      <th>minutos_estimados_total</th>
    </tr>
    <tr>
      <th>candidato</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>sin_balanceo__arbol_decision</th>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>sin_balanceo__regresion_logistica</th>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>sin_balanceo__bosque_aleatorio</th>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>sin_balanceo__aumento_gradiente</th>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>sin_balanceo__xgboost</th>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>sin_balanceo__red_neuronal</th>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>con_balanceo__arbol_decision</th>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>con_balanceo__regresion_logistica</th>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>con_balanceo__bosque_aleatorio</th>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>con_balanceo__aumento_gradiente</th>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>con_balanceo__xgboost</th>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>con_balanceo__red_neuronal</th>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
  </tbody>
</table>
</div>



## 10. Corrida completa

Completa las 3 repeticiones de los 12 candidatos (30 mediciones por candidato). La repetición 0 ya quedó guardada en la prueba de tiempo y se carga sin volver a calcularla. Los resultados consolidados se guardan en `data/07_model_output/uci_cv_ampliada_10_grupos_metricas.parquet` y `uci_cv_ampliada_10_grupos_predicciones.parquet`.

    Corrida completa: 0.0 minutos
    Mediciones por candidato: [30]


## 11. Verificación de la corrida

Con 10 grupos ya no se puede reproducir el notebook 5.1, que usó 5. En su lugar, la celda comprueba que cada candidato tenga sus 30 mediciones y que cada estudiante del segundo semestre se haya medido exactamente una vez por repetición. Si algo falla, la celda se detiene.

    30 mediciones por candidato
    Cada uno de los 2937 estudiantes del segundo semestre se midió una vez
    por repetición, en un grupo que no se usó para entrenar


## 12. Resultados por candidato

Promedios de las 30 mediciones, en el orden de simplicidad de la decisión 9. Columnas:

| Columna | Qué mide |
| --- | --- |
| `exhaustividad_10%` | Recall al 10 % (métrica de presentación): de los desertores de cada grupo, qué proporción queda entre el 10 % de mayor riesgo |
| `error_estandar_exhaustividad_10%` | Su error estándar, corregido igual que el de Average Precision |
| `casos_10%`, `precision_10%`, `f1_10%` | Desertores encontrados (de 15 o 16), Precision y F1-score al llamar al 10 % |
| `metrica_principal` | Average Precision en el segundo semestre (métrica de selección; el nombre se conserva porque así está guardado) |
| `error_estandar` | Error estándar del promedio de Average Precision, corregido para validación cruzada repetida (Nadeau y Bengio, 2003) |
| `area_roc` | ROC AUC |
| `casos_5%` | Desertores encontrados al llamar al 5 % de mayor riesgo |
| `metrica_entrenamiento` | Average Precision en la parte de entrenamiento, solo con registros reales |
| `pendiente_calibracion` | 1 es ideal; menor que 1, porcentajes demasiado extremos (señal de sobreajuste) |
| `riesgo_promedio_sin_corregir`, `riesgo_promedio_corregido` | Riesgo promedio predicho antes y después de la corrección de la decisión 4; en los candidatos sin balanceo son iguales |
| `brecha_sobreajuste` | Métrica de entrenamiento menos métrica de validación |

    Deserción real en los grupos de medición: 0.053
    Regla de aprobación (referencia), Recall al 10 %: 0.637 (error estándar 0.036)
    Recall al 10 %, sin_balanceo__aumento_gradiente menos la regla (descriptiva): +0.026, intervalo del 95 % [-0.036; +0.087]; gana en el 50 % de los grupos, empata en el 17 % y pierde en el 33 %; valor p 0.399
    Control: valor p e intervalo coinciden: True
    





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>exhaustividad_10%</th>
      <th>error_estandar_exhaustividad_10%</th>
      <th>casos_10%</th>
      <th>precision_10%</th>
      <th>f1_10%</th>
      <th>metrica_principal</th>
      <th>error_estandar</th>
      <th>area_roc</th>
      <th>casos_5%</th>
      <th>metrica_entrenamiento</th>
      <th>pendiente_calibracion</th>
      <th>riesgo_promedio_sin_corregir</th>
      <th>riesgo_promedio_corregido</th>
      <th>brecha_sobreajuste</th>
    </tr>
    <tr>
      <th>configuracion</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>sin_balanceo__arbol_decision</th>
      <td>0.578</td>
      <td>0.048</td>
      <td>8.933</td>
      <td>0.308</td>
      <td>0.402</td>
      <td>0.367</td>
      <td>0.044</td>
      <td>0.852</td>
      <td>6.200</td>
      <td>0.447</td>
      <td>0.660</td>
      <td>0.051</td>
      <td>0.051</td>
      <td>0.081</td>
    </tr>
    <tr>
      <th>sin_balanceo__regresion_logistica</th>
      <td>0.638</td>
      <td>0.036</td>
      <td>9.867</td>
      <td>0.340</td>
      <td>0.444</td>
      <td>0.465</td>
      <td>0.036</td>
      <td>0.902</td>
      <td>7.033</td>
      <td>0.472</td>
      <td>0.906</td>
      <td>0.055</td>
      <td>0.055</td>
      <td>0.007</td>
    </tr>
    <tr>
      <th>sin_balanceo__bosque_aleatorio</th>
      <td>0.620</td>
      <td>0.037</td>
      <td>9.600</td>
      <td>0.331</td>
      <td>0.431</td>
      <td>0.466</td>
      <td>0.043</td>
      <td>0.879</td>
      <td>7.500</td>
      <td>0.814</td>
      <td>1.434</td>
      <td>0.054</td>
      <td>0.054</td>
      <td>0.348</td>
    </tr>
    <tr>
      <th>sin_balanceo__aumento_gradiente</th>
      <td>0.663</td>
      <td>0.037</td>
      <td>10.267</td>
      <td>0.354</td>
      <td>0.461</td>
      <td>0.516</td>
      <td>0.041</td>
      <td>0.908</td>
      <td>7.300</td>
      <td>0.686</td>
      <td>0.992</td>
      <td>0.054</td>
      <td>0.054</td>
      <td>0.170</td>
    </tr>
    <tr>
      <th>sin_balanceo__xgboost</th>
      <td>0.663</td>
      <td>0.035</td>
      <td>10.267</td>
      <td>0.354</td>
      <td>0.461</td>
      <td>0.518</td>
      <td>0.041</td>
      <td>0.911</td>
      <td>7.400</td>
      <td>0.705</td>
      <td>0.973</td>
      <td>0.054</td>
      <td>0.054</td>
      <td>0.187</td>
    </tr>
    <tr>
      <th>sin_balanceo__red_neuronal</th>
      <td>0.542</td>
      <td>0.067</td>
      <td>8.400</td>
      <td>0.290</td>
      <td>0.378</td>
      <td>0.365</td>
      <td>0.047</td>
      <td>0.842</td>
      <td>5.967</td>
      <td>0.417</td>
      <td>1.019</td>
      <td>0.070</td>
      <td>0.070</td>
      <td>0.052</td>
    </tr>
    <tr>
      <th>con_balanceo__arbol_decision</th>
      <td>0.592</td>
      <td>0.033</td>
      <td>9.167</td>
      <td>0.316</td>
      <td>0.412</td>
      <td>0.369</td>
      <td>0.032</td>
      <td>0.843</td>
      <td>6.233</td>
      <td>0.439</td>
      <td>0.609</td>
      <td>0.113</td>
      <td>0.045</td>
      <td>0.069</td>
    </tr>
    <tr>
      <th>con_balanceo__regresion_logistica</th>
      <td>0.644</td>
      <td>0.036</td>
      <td>9.967</td>
      <td>0.344</td>
      <td>0.448</td>
      <td>0.465</td>
      <td>0.037</td>
      <td>0.897</td>
      <td>7.267</td>
      <td>0.469</td>
      <td>0.923</td>
      <td>0.132</td>
      <td>0.052</td>
      <td>0.004</td>
    </tr>
    <tr>
      <th>con_balanceo__bosque_aleatorio</th>
      <td>0.605</td>
      <td>0.037</td>
      <td>9.367</td>
      <td>0.323</td>
      <td>0.421</td>
      <td>0.461</td>
      <td>0.041</td>
      <td>0.883</td>
      <td>7.367</td>
      <td>0.789</td>
      <td>1.561</td>
      <td>0.123</td>
      <td>0.035</td>
      <td>0.329</td>
    </tr>
    <tr>
      <th>con_balanceo__aumento_gradiente</th>
      <td>0.654</td>
      <td>0.036</td>
      <td>10.133</td>
      <td>0.349</td>
      <td>0.455</td>
      <td>0.518</td>
      <td>0.043</td>
      <td>0.894</td>
      <td>7.500</td>
      <td>0.640</td>
      <td>1.055</td>
      <td>0.097</td>
      <td>0.034</td>
      <td>0.122</td>
    </tr>
    <tr>
      <th>con_balanceo__xgboost</th>
      <td>0.661</td>
      <td>0.038</td>
      <td>10.233</td>
      <td>0.353</td>
      <td>0.460</td>
      <td>0.521</td>
      <td>0.044</td>
      <td>0.895</td>
      <td>7.533</td>
      <td>0.651</td>
      <td>1.025</td>
      <td>0.092</td>
      <td>0.033</td>
      <td>0.130</td>
    </tr>
    <tr>
      <th>con_balanceo__red_neuronal</th>
      <td>0.604</td>
      <td>0.038</td>
      <td>9.367</td>
      <td>0.323</td>
      <td>0.421</td>
      <td>0.426</td>
      <td>0.036</td>
      <td>0.889</td>
      <td>6.567</td>
      <td>0.628</td>
      <td>0.687</td>
      <td>0.104</td>
      <td>0.046</td>
      <td>0.202</td>
    </tr>
  </tbody>
</table>
</div>



## 13. Selección con la regla del error estándar

Decisión 9 de la sección 5.5: se toma el mejor promedio de Average Precision, se le resta su error estándar, y gana el primer candidato del orden de simplicidad cuyo promedio quede por encima de ese umbral (Breiman y colaboradores, 1984; Hastie, Tibshirani y Friedman, 2009).

    Mejor promedio: con_balanceo__xgboost (0.521)
    Error estándar del mejor: 0.044
    Umbral (mejor promedio menos un error estándar): 0.477
    Candidatos dentro del umbral, en orden de simplicidad:
      sin_balanceo__aumento_gradiente: 0.516
      sin_balanceo__xgboost: 0.518
      con_balanceo__aumento_gradiente: 0.518
      con_balanceo__xgboost: 0.521
    
    Ganador por la regla del error estándar: sin_balanceo__aumento_gradiente


### Complemento descriptivo: prueba de Friedman

*Agregado el 14 de noviembre de 2026, después de la comparación y antes de calcularlo (plan de acción, sección 5.8).* La prueba de Friedman pregunta si los 12 candidatos difieren en algo, sin decir cuáles. En cada uno de los 30 grupos de medición, los candidatos se ordenan del mejor (rango 1) al peor (rango 12); si ningún candidato fuera mejor que otro, los rangos se repartirían al azar. Se calcula con Average Precision (métrica de selección) y con el Recall al 10 % (métrica de presentación). La tabla muestra el rango promedio de cada candidato en los 30 grupos. Es descriptiva: no hay pruebas posteriores para decir qué par de candidatos difiere.

    Average Precision: estadístico 132.28, grados de libertad 11, valor p < 0.001
    Recall al 10 %: estadístico 49.44, grados de libertad 11, valor p < 0.001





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
      <th>sin_balanceo__xgboost</th>
      <td>3.90</td>
      <td>5.05</td>
    </tr>
    <tr>
      <th>sin_balanceo__aumento_gradiente</th>
      <td>3.97</td>
      <td>4.97</td>
    </tr>
    <tr>
      <th>con_balanceo__xgboost</th>
      <td>4.13</td>
      <td>4.90</td>
    </tr>
    <tr>
      <th>con_balanceo__aumento_gradiente</th>
      <td>4.30</td>
      <td>5.42</td>
    </tr>
    <tr>
      <th>con_balanceo__regresion_logistica</th>
      <td>6.10</td>
      <td>5.65</td>
    </tr>
    <tr>
      <th>sin_balanceo__bosque_aleatorio</th>
      <td>6.17</td>
      <td>7.00</td>
    </tr>
    <tr>
      <th>con_balanceo__bosque_aleatorio</th>
      <td>6.20</td>
      <td>7.77</td>
    </tr>
    <tr>
      <th>sin_balanceo__regresion_logistica</th>
      <td>6.47</td>
      <td>6.05</td>
    </tr>
    <tr>
      <th>con_balanceo__red_neuronal</th>
      <td>7.70</td>
      <td>7.37</td>
    </tr>
    <tr>
      <th>sin_balanceo__red_neuronal</th>
      <td>8.83</td>
      <td>8.05</td>
    </tr>
    <tr>
      <th>con_balanceo__arbol_decision</th>
      <td>9.73</td>
      <td>7.70</td>
    </tr>
    <tr>
      <th>sin_balanceo__arbol_decision</th>
      <td>10.50</td>
      <td>8.08</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura (descriptiva).**

- **Resultado.** En Average Precision, estadístico de 132,28 con 11 grados de libertad y valor p < 0,001; en Recall al 10 %, 49,44 con 11 grados de libertad y valor p < 0,001. Los rangos promedio repiten los escalones de la sección 16: los cuatro candidatos de boosting arriba (rangos promedio de 3,90 a 4,30 en Average Precision y de 4,90 a 5,42 en Recall al 10 %), y los árboles de decisión (con y sin balanceo) y la red neuronal sin balanceo abajo. Dentro de la familia de boosting (Gradient Boosting y XGBoost) los rangos quedan muy juntos.
- **Advertencia de dependencia.** Los 30 grupos no son 30 experimentos independientes: en cada ronda los modelos se entrenan con casi los mismos estudiantes, y cada estudiante aparece en las tres repeticiones. La prueba cree tener más información de la que hay, y por eso su valor p sale más pequeño de lo que debería. Para la prueba t existe la corrección de Nadeau y Bengio; para Friedman no hay una equivalente.
- **Cómo leerlo.** La advertencia funciona en una sola dirección. Como el valor p tiende a salir demasiado pequeño, un resultado no significativo sería un argumento fuerte de que los candidatos no se distinguen. Un resultado significativo, como estos dos, debe leerse con cautela, porque puede deberse en parte a la dependencia. Aquí indica que no todos los candidatos rinden de forma parecida; la diferencia más visible es entre escalones, no dentro de la familia de boosting.
- **El ganador.** La regla del error estándar, fijada antes de ver resultados, eligió el Gradient Boosting sin balanceo (`sin_balanceo__aumento_gradiente`). La evidencia muestra además que es el candidato más consistente de la familia de boosting: el único que queda segundo en las dos métricas (rango 3,97 en Average Precision y 4,97 en Recall al 10 %), con diferencias de rango de 0,07 frente al primero de cada métrica, y es más simple que XGBoost y que las versiones con balanceo. En Average Precision, los cuatro candidatos de boosting promedian 0,516 (Gradient Boosting sin balanceo, error estándar 0,041), 0,518 (XGBoost sin balanceo, 0,041), 0,518 (Gradient Boosting con balanceo, 0,043) y 0,521 (XGBoost con balanceo, 0,044): la diferencia del ganador con el mejor, 0,005, es mucho menor que un error estándar (0,044). La regla no busca el mejor rango ni el mejor promedio, así que el ganador no tiene por qué tener el rango 1.
- **Qué no cambia.** La prueba no cambia el ganador ni la regla del error estándar, y no se hacen pruebas posteriores para decir qué par de candidatos difiere.

## 14. ¿Ayuda balancear?

Tabla descriptiva: para cada algoritmo, Average Precision sin y con balanceo, medidas sobre los mismos estudiantes, y la pendiente de calibración de cada uno (con los porcentajes corregidos). La decisión no sale de esta tabla sino de la regla de la sección anterior; la tabla muestra el porqué.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>sin_balanceo</th>
      <th>con_balanceo</th>
      <th>diferencia</th>
      <th>grupos_donde_gana_el_balanceo_%</th>
      <th>pendiente_sin_balanceo</th>
      <th>pendiente_con_balanceo</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>arbol_decision</th>
      <td>0.367</td>
      <td>0.369</td>
      <td>0.003</td>
      <td>53.333</td>
      <td>0.660</td>
      <td>0.609</td>
    </tr>
    <tr>
      <th>regresion_logistica</th>
      <td>0.465</td>
      <td>0.465</td>
      <td>-0.000</td>
      <td>53.333</td>
      <td>0.906</td>
      <td>0.923</td>
    </tr>
    <tr>
      <th>bosque_aleatorio</th>
      <td>0.466</td>
      <td>0.461</td>
      <td>-0.005</td>
      <td>56.667</td>
      <td>1.434</td>
      <td>1.561</td>
    </tr>
    <tr>
      <th>aumento_gradiente</th>
      <td>0.516</td>
      <td>0.518</td>
      <td>0.002</td>
      <td>46.667</td>
      <td>0.992</td>
      <td>1.055</td>
    </tr>
    <tr>
      <th>xgboost</th>
      <td>0.518</td>
      <td>0.521</td>
      <td>0.003</td>
      <td>40.000</td>
      <td>0.973</td>
      <td>1.025</td>
    </tr>
    <tr>
      <th>red_neuronal</th>
      <td>0.365</td>
      <td>0.426</td>
      <td>0.061</td>
      <td>56.667</td>
      <td>1.019</td>
      <td>0.687</td>
    </tr>
  </tbody>
</table>
</div>



## 15. Configuración ganadora

Se guarda en `data/07_model_output/uci_configuracion_ampliada_ganadora.json`, con las perillas elegidas con más frecuencia como referencia. Si el ganador es el Gradient Boosting sin balanceo, su modelo final es el mismo del notebook 5.2 (decisión 11 de la sección 5.5).

    {
      "candidato": "sin_balanceo__aumento_gradiente",
      "algoritmo": "aumento_gradiente",
      "balanceo": "sin_balanceo",
      "regla": "error estándar: el más simple dentro de un error estándar del mejor promedio",
      "mejor_promedio": {
        "candidato": "con_balanceo__xgboost",
        "valor": 0.5206452652506719
      },
      "error_estandar_del_mejor": 0.043686582896118646,
      "umbral": 0.47695868235455324,
      "candidatos_dentro_del_umbral": [
        "sin_balanceo__aumento_gradiente",
        "sin_balanceo__xgboost",
        "con_balanceo__aumento_gradiente",
        "con_balanceo__xgboost"
      ],
      "perillas_mas_frecuentes": {
        "modelo__max_depth": "2",
        "modelo__learning_rate": "0.1"
      },
      "metrica_principal_del_ganador": 0.5163349693413378
    }


## 16. Lectura de la comparación ampliada

**Verificación.** Cada candidato tiene sus 30 mediciones, y cada uno de los 2.937 estudiantes del segundo semestre se midió una vez por repetición, en un grupo que no se usó para entrenar. Cada grupo de medición tiene entre 293 y 294 estudiantes del segundo semestre y entre 15 y 16 desertores.

**Recall al 10 % (métrica de presentación).** Llamando al 10 % de cada grupo (29 de unos 294 estudiantes, con 15 o 16 desertores), el Gradient Boosting y XGBoost sin balanceo encuentran en promedio el 66,3 % de los desertores (errores estándar de 0,037 y 0,035); XGBoost con balanceo, el 66,1 %; Gradient Boosting con balanceo, el 65,4 %; la regresión logística, el 63,8 % (64,4 % con balanceo); Random Forest, el 62,0 %; el árbol, el 57,8 %, y la red neuronal sin balanceo, el 54,2 %. Entre los cuatro algoritmos de potenciación, las diferencias son menores que un error estándar. La regla de aprobación, medida en los mismos grupos, encuentra el 63,7 % (0,036). Frente a ella, el Gradient Boosting sin balanceo tiene +0,026, con intervalo de −0,036 a +0,087 y valor p de 0,399: **sin diferencia clara** (gana en el 50 % de los grupos, empata en el 17 % y pierde en el 33 %). Es una comparación descriptiva: la selección usa Average Precision.

**Ganador.** El mejor promedio de Average Precision fue XGBoost con balanceo (0,521, error estándar de 0,044), así que el umbral de la regla fue 0,477. Quedaron dentro los mismos cuatro candidatos de la corrida de 5 grupos: Gradient Boosting y XGBoost, sin y con balanceo. Gana el más simple, **el Gradient Boosting sin balanceo (0,516)**, el mismo modelo de los notebooks 5.1 y 5.2 (hiperparámetros más frecuentes: profundidad 2 y velocidad 0,1). El candidato con el mejor promedio cambió respecto a la corrida de 5 grupos (allá fue el Gradient Boosting con balanceo); el ganador por la regla fue el mismo en las dos.

**Prueba de Friedman (descriptiva; sección 13).** En Average Precision y en Recall al 10 % el valor p es < 0,001: no todos los candidatos rinden de forma parecida. Por la dependencia entre grupos, se lee con cautela, y no cambia el ganador ni la regla del error estándar.

**Comparación con la corrida de 5 grupos.** Casi todos los candidatos suben cerca de 0,02 (el ganador, de 0,495 a 0,516; la regresión logística, de 0,445 a 0,465), porque con 10 grupos cada modelo entrena con el 90 % de los estudiantes y no con el 80 %. Cambió la medición, no los modelos: el orden entre candidatos se mantuvo.

**Escalones.** La familia de algoritmos de ensamble queda arriba (0,516 a 0,521); la regresión logística y el Random Forest en el medio (0,461 a 0,466); la red neuronal con balanceo más abajo (0,426); y el árbol de decisión y la red neuronal sin balanceo al fondo (0,365 a 0,369).

**¿Ayuda balancear?** Con 10 grupos, menos que antes. En el orden de la lista: árbol +0,003, regresión logística 0,000, Random Forest −0,005, Gradient Boosting +0,002 (mejor en el 47 % de los grupos) y XGBoost +0,003 (40 %). Con 5 grupos, el balanceo parecía mejorar levemente al Gradient Boosting y a XGBoost (+0,022, mejor en 18 de 25 grupos); esa ventaja desaparece. Solo la red neuronal, la más débil sin balanceo, mejora (+0,061). En los porcentajes: el Gradient Boosting sin balanceo predice 5,4 % de riesgo promedio frente a 5,3 % real; balanceado predice 9,7 % sin corregir y 3,4 % con la corrección. Para 734 estudiantes, eso es esperar 40, 71 o 25 desertores.

**Sobreajuste y subajuste.** El Random Forest sobreajusta (0,814 con los estudiantes que vio frente a 0,466 con los que no; brecha de 0,348) y su pendiente de calibración de 1,43 indica porcentajes demasiado moderados. El árbol de decisión y la red neuronal sin balanceo subajustan (notas bajas en las dos partes: 0,447 y 0,367; 0,417 y 0,365). La regresión logística es la más estable (brecha de 0,007), pero con un techo menor. El ganador tiene una brecha moderada (0,686 frente a 0,516; 0,170, menor que el 0,205 de la corrida de 5 grupos) y una pendiente de calibración de 0,992.

## 17. Análisis complementario: stacking

Fijado el 1 de noviembre de 2026, **después de ver los resultados anteriores** y antes de ejecutarlo (sección 5.6 del plan de acción). Un stacking combina varios modelos con un modelo jefe que aprende cuánto creerle a cada uno (Wolpert, 1992).

- **Modelos base:** los seis algoritmos sin balanceo, todos, sin filtrar por su resultado de la sección 12, cada uno con su búsqueda de perillas.
- **Modelo jefe:** una regresión logística con sus valores por defecto, que recibe las probabilidades de los seis en escala logit.
- **Cómo aprende el jefe:** en cada ronda, la parte de entrenamiento se divide en 3 grupos por estudiante; cada modelo base predice cada grupo después de entrenar con los otros dos, y el jefe aprende con esas predicciones. Así no confía en el modelo que más memoriza. Después, los modelos base se reentrenan con toda la parte de entrenamiento.
- **Medición:** los mismos 30 grupos de medición y las mismas métricas. Cada ronda guarda también los pesos del jefe.

    Stacking listo. Modelos base: ['sin_balanceo__arbol_decision', 'sin_balanceo__regresion_logistica', 'sin_balanceo__bosque_aleatorio', 'sin_balanceo__aumento_gradiente', 'sin_balanceo__xgboost', 'sin_balanceo__red_neuronal']


## 18. Corrida del stacking

Mismo esquema de guardado por repetición que los 12 candidatos; los resultados consolidados van a `data/07_model_output/uci_cv_stacking_10_grupos_metricas.parquet` y `uci_cv_stacking_10_grupos_predicciones.parquet`, que lee el notebook 5.4. La tabla muestra los pesos del modelo jefe para cada modelo base (promedio, mínimo y máximo de las 30 rondas), en escala logit: un peso mayor significa que el jefe le cree más a ese modelo, y un peso negativo que lo usa para corregir a los demás.

    Stacking: 0.0 minutos, 30 mediciones





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>mean</th>
      <th>min</th>
      <th>max</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>arbol_decision</th>
      <td>-0.010</td>
      <td>-0.074</td>
      <td>0.040</td>
    </tr>
    <tr>
      <th>regresion_logistica</th>
      <td>0.254</td>
      <td>0.122</td>
      <td>0.405</td>
    </tr>
    <tr>
      <th>bosque_aleatorio</th>
      <td>0.303</td>
      <td>0.070</td>
      <td>0.440</td>
    </tr>
    <tr>
      <th>aumento_gradiente</th>
      <td>0.304</td>
      <td>-0.142</td>
      <td>0.649</td>
    </tr>
    <tr>
      <th>xgboost</th>
      <td>0.217</td>
      <td>-0.158</td>
      <td>0.844</td>
    </tr>
    <tr>
      <th>red_neuronal</th>
      <td>0.010</td>
      <td>-0.168</td>
      <td>0.290</td>
    </tr>
  </tbody>
</table>
</div>



## 19. Regla con los 13 candidatos y finalistas

La regla del error estándar se recalcula con el stacking de último en el orden de simplicidad (decisión 4 de la sección 5.6). Los candidatos dentro del umbral son los **finalistas** que el notebook 5.4 evalúa de forma descriptiva en el conjunto de prueba; se guardan en `data/07_model_output/uci_finalistas_prueba.json`. El conjunto de prueba no cambia al ganador (decisión 6).

    configuracion                     stacking  sin_balanceo__aumento_gradiente
    exhaustividad_10%                    0.656                            0.663
    error_estandar_exhaustividad_10%     0.036                            0.037
    casos_10%                           10.167                           10.267
    precision_10%                        0.351                            0.354
    f1_10%                               0.457                            0.461
    metrica_principal                    0.505                            0.516
    error_estandar                       0.039                            0.041
    area_roc                             0.909                            0.908
    casos_5%                             7.567                            7.300
    metrica_entrenamiento                0.680                            0.686
    pendiente_calibracion                1.031                            0.992
    riesgo_promedio_sin_corregir         0.053                            0.054
    riesgo_promedio_corregido            0.053                            0.054
    brecha_sobreajuste                   0.175                            0.170 
    
    Mejor promedio: con_balanceo__xgboost (0.521)
    Error estándar del mejor: 0.044
    Umbral (mejor promedio menos un error estándar): 0.477
    Candidatos dentro del umbral, en orden de simplicidad:
      sin_balanceo__aumento_gradiente: 0.516
      sin_balanceo__xgboost: 0.518
      con_balanceo__aumento_gradiente: 0.518
      con_balanceo__xgboost: 0.521
      stacking: 0.505
    
    Ganador por la regla del error estándar: sin_balanceo__aumento_gradiente
    
    Finalistas para la evaluación descriptiva del notebook 5.4: ['sin_balanceo__aumento_gradiente', 'sin_balanceo__xgboost', 'con_balanceo__aumento_gradiente', 'con_balanceo__xgboost', 'stacking']


## 20. Lectura del stacking

**Desempeño.** En Recall al 10 %, el stacking encuentra el 65,6 % de los desertores (error estándar 0,036), frente al 66,3 % del ganador: 10,2 desertores por grupo frente a 10,3. En Average Precision saca 0,505 (error estándar de 0,039), frente a 0,516 del Gradient Boosting sin balanceo: combinar los seis modelos no mejoró al mejor de ellos, igual que con 5 grupos (0,486 frente a 0,495). Su brecha de sobreajuste (0,175) es casi igual a la del ganador (0,170).

**Calibración.** Pendiente de 1,031 y riesgo promedio de 5,3 %, igual a la deserción real: el modelo jefe es una regresión logística entrenada con datos reales sin balancear, y ajusta bien el nivel de los porcentajes. El ganador ya estaba casi igual (0,992 y 5,4 %).

**Pesos del modelo jefe** (promedio de las 30 rondas): Gradient Boosting 0,304, Random Forest 0,303, regresión logística 0,254, XGBoost 0,217, red neuronal 0,010 y árbol de decisión −0,010.

- El jefe descarta por su cuenta a los dos modelos que subajustan: el árbol y la red neuronal.
- El Random Forest recibe peso a pesar de su sobreajuste, porque el jefe aprende con sus predicciones sobre estudiantes que no vio, no con lo que memorizó.
- El Gradient Boosting y XGBoost se reparten el peso de forma inestable entre rondas (el Gradient Boosting va de −0,14 a 0,65 y XGBoost de −0,16 a 0,84): dicen casi lo mismo, y lo que el jefe le da a uno se lo quita al otro.

**Por qué no gana.** El stacking mejora cuando los modelos se equivocan con estudiantes distintos. Aquí todos se apoyan sobre todo en la tasa de aprobación del primer semestre y se equivocan con casi los mismos estudiantes, así que combinarlos no aporta información nueva.

**Regla con 13 candidatos.** No cambia: el umbral sigue en 0,477 y gana el Gradient Boosting sin balanceo. El stacking queda dentro del umbral y es el quinto finalista, como en la corrida de 5 grupos.

## 21. Conclusión

1. **Recall al 10 %:** el ganador encuentra en promedio el 66,3 % de los desertores de cada grupo (error estándar 0,037). Los otros tres candidatos de potenciación quedan entre el 65,4 % y el 66,3 %, y el stacking en el 65,6 %. La regla de aprobación, en los mismos grupos, encuentra el 63,7 %; la diferencia con el ganador (+0,026, de −0,036 a +0,087; valor p de 0,399) no es clara.
2. **Con 10 grupos, el resultado no cambia.** La regla del error estándar, fijada antes de ver resultados, eligió el Gradient Boosting sin balanceo, el mismo modelo de los notebooks 5.1 y 5.2, con los mismos cuatro candidatos dentro del umbral. La evidencia muestra además que es el candidato más consistente de la familia de boosting: el único que queda segundo en las dos métricas de la prueba de Friedman (rango 3,97 en Average Precision y 4,97 en Recall al 10 %), con diferencias de rango de 0,07 frente al primero de cada métrica, y es más simple que XGBoost y que las versiones con balanceo. Su promedio de Average Precision (0,516) queda a 0,005 del mejor (0,521), mucho menos que un error estándar (0,044).
3. **Otros algoritmos:** XGBoost empata con el Gradient Boosting; la regresión logística, el Random Forest, la red neuronal y el árbol de decisión quedan por debajo.
4. **Balanceo:** con 10 grupos ya no mejora el orden de la lista en los algoritmos de potenciación (+0,002 y +0,003) y sigue alterando el nivel de los porcentajes.
5. **Sobreajuste y subajuste:** el Random Forest sobreajusta; el árbol y la red neuronal sin balanceo subajustan; el ganador queda en un punto sano, con la brecha más baja de la familia de boosting (Gradient Boosting y XGBoost) sin balanceo y una calibración casi perfecta.
6. **El stacking no mejora al mejor modelo individual**, porque los modelos base comparten la misma señal.
7. **Los cinco finalistas** (Gradient Boosting y XGBoost, sin y con balanceo, y stacking) pasan a la evaluación del notebook 5.4, que mide además a los 13 candidatos en el conjunto de prueba y arma la tabla resumen por clase.
8. **Prueba de Friedman (descriptiva):** los candidatos no rinden todos de forma parecida (valor p < 0,001 en las dos métricas), un resultado que se lee con cautela porque los grupos de medición no son independientes. La diferencia más visible es entre escalones, no dentro de la familia de boosting. No cambia el ganador ni la regla del error estándar.

El resultado queda registrado en la decisión 10 del documento de decisiones de diseño.

## Referencias

- Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). *Classification and regression trees*. Wadsworth.
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research, 16*, 321–357.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The elements of statistical learning* (2.ª ed.). Springer.
- Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy estimation and model selection. *Proceedings of the 14th International Joint Conference on Artificial Intelligence*, 1137–1143.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281.
- Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation, 14*(1), 21–41.
- van den Goorbergh, R., van Smeden, M., Timmerman, D., & Van Calster, B. (2022). The harm of class imbalance corrections for risk prediction models: Illustration and simulation using logistic regression. *Journal of the American Medical Informatics Association, 29*(9), 1525–1534.
- Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics, 7*, 91.
- Wolpert, D. H. (1992). Stacked generalization. *Neural Networks, 5*(2), 241–259.

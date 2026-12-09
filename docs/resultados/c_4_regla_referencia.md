> Exportación sin código del notebook [`notebooks/5-models/experimento_c_uci/c_4_regla_referencia.ipynb`](../../notebooks/5-models/experimento_c_uci/c_4_regla_referencia.ipynb). Ejecutado el 8 de diciembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# Experimento C · Regla simple de referencia

**Tesis:** Más allá del rendimiento académico: predicción de la deserción universitaria con machine
learning e inteligencia artificial explicable, y el aporte complementario de las variables
psicosociales para el bienestar universitario
**Dataset:** Predict Students' Dropout and Academic Success — UCI ML Repository
**Autor:** Mateo Soto
**Issue:** #119

### Qué pregunta responde

¿Cuánto mejor que una regla simple, sin entrenamiento, es el modelo elegido en el notebook c_1
(XGBoost con SMOTENC)? Se compara con dos reglas basadas solo en el desempeño del primer
semestre, con los mismos datos y las mismas métricas del Experimento C:

1. con los 842 estudiantes reservados: Precision, Recall, F1 y área ROC;
2. con los cupos de atención del 10, 20 y 30 % (84, 168 y 253 estudiantes) del notebook c_2;
3. con los mismos 10 pliegues de validación cruzada del c_1, sobre los 3.367 estudiantes de
   entrenamiento.

### Lo que no hace

- **No entrena:** ni las reglas ni el modelo. El modelo se carga tal como lo guardó el c_1; sus
  cifras de validación cruzada son las que ya reporta el c_1 (no se recalculan).
- **No escribe en `data/` ni en ningún otro lugar:** solo lee y muestra tablas.
- **No cambia el modelo elegido ni la regla de selección del c_1.**

### Qué lee

| Qué | Archivo | Lo escribe |
| --- | --- | --- |
| Los 842 reservados y su resultado real | `data/05_model_input/experimento_c/test_entradas.csv` y `test_salidas.csv` | c_1 |
| Los 3.367 de entrenamiento (el c_1 no los guarda: se reconstruyen) | `data/02_intermediate/uci_dropout_typed.parquet` | notebook 2 |
| El modelo elegido | `data/06_models/experimento_c/modelo-cla.pkl` | c_1 |

Las rutas y las funciones de carga, orden, cupos y métricas son las de
`pipelines.inference_pipeline.despliegue`, las mismas que reproducen el c_2.

    pandas: 3.0.6
    scikit-learn: 1.9.1
    imbalanced-learn: 0.14.2
    xgboost: 3.4.1


### Reglas de referencia, fijadas antes de calcular

Las dos reglas se definieron el **8 de diciembre de 2026, después de elegir el modelo** (c_1, 3 de
diciembre de 2026) y de evaluarlo con los 842 reservados (c_2). **No se entrenan:** no tienen
parámetros que se ajusten con los datos.

1. **Regla de decisión:** se marca como desertor a quien tiene **0 materias aprobadas** en el primer
   semestre (`Curricular units 1st sem (approved)`).
2. **Regla de orden** (para los cupos y el área ROC): de menor a mayor **tasa de aprobación** del
   primer semestre (aprobadas / inscritas); los empates se resuelven por la **nota promedio** del
   primer semestre, de menor a mayor, y luego por `fila_original`, de menor a mayor. El puesto 1 es
   el de mayor riesgo.

**Estudiantes con 0 materias inscritas.** La tasa no está definida para ellos. Ninguno de los 4.209
estudiantes los tiene (comprobado sin mirar la variable objetivo); el c_1 y el c_2 no calculan
tasas, y la plantilla de la aplicación rechaza esas filas. La celda siguiente se detiene si
apareciera alguno.

Las métricas son las del c_1 y el c_2, con la deserción como clase positiva: Precision, Recall y F1
para las decisiones (la regla 1 y el modelo con su umbral de 0,5) y área ROC para los órdenes (la
regla 2 y el puntaje del modelo).

### Rutas y cifras esperadas

Las cifras se fijan antes de cargar los datos y se comprueban con aserciones: la partición del c_1
(celdas 5 y 22) y las cifras del modelo con los 842 reservados en el c_2 (sección 7). Las de
validación cruzada del modelo son las de la tabla completa del c_1 (celda 55): media ± desviación
en los 10 pliegues.

    Archivos: data/02_intermediate/uci_dropout_typed.parquet, data/05_model_input/experimento_c/test_entradas.csv, data/05_model_input/experimento_c/test_salidas.csv, data/06_models/experimento_c/modelo-cla.pkl


# 1. Partición del c_1

El c_1 guarda solo los 842 reservados. Los 3.367 de entrenamiento se reconstruyen con los mismos
pasos: el archivo tipado sin el programa 171, la variable objetivo binaria (Dropout = 1) y
`train_test_split` con el 20 %, estratificado y con semilla 42. La partición depende solo del orden
de las filas, de la variable objetivo y de la semilla. Se comprueba que los 842 reconstruidos son
las mismas filas que guardó el c_1, en el mismo orden y con las mismas etiquetas, y que las tres
columnas que usan las reglas tienen los mismos valores.

    Entrenamiento: 3367 estudiantes, 1071 Dropout
    Reservados: 842 estudiantes, 268 Dropout (iguales a los del c_1)


# 2. El modelo reproduce el c_2

El modelo se carga sin reentrenar y se evalúa con las funciones de `despliegue.py`, que tienen
pruebas de equivalencia con el c_2. Si no reproduce exactamente las cifras del c_2, el notebook se
detiene.

    Reproduce el c_2: {'precision': 0.794, 'recall': 0.746, 'f1': 0.769, 'area_roc': 0.904} | cupo del 10 %: 83 de 84


# 3. Con los 842 reservados

La regla 1 y el modelo (umbral de 0,5, `predict`) se comparan con Precision, Recall y F1; la regla 2
y el puntaje del modelo, con el área ROC. «Marcados» es cuántos estudiantes señala cada decisión.

    Desertores entre los 842: 268
    Marcados como desertores: regla 1, 107; modelo, 252





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Regla 1 (0 aprobadas)</th>
      <th>Regla 2 (orden por tasa)</th>
      <th>Modelo</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Precision</th>
      <td>0.916</td>
      <td>NaN</td>
      <td>0.794</td>
    </tr>
    <tr>
      <th>Recall</th>
      <td>0.366</td>
      <td>NaN</td>
      <td>0.746</td>
    </tr>
    <tr>
      <th>F1</th>
      <td>0.523</td>
      <td>NaN</td>
      <td>0.769</td>
    </tr>
    <tr>
      <th>Área ROC</th>
      <td>NaN</td>
      <td>0.856</td>
      <td>0.904</td>
    </tr>
  </tbody>
</table>
</div>



# 4. Cupos de atención

Con cada cupo se contacta a los primeros del orden: 84, 168 y 253 estudiantes. Para la regla 2 y el
modelo, cuántos de los contactados desertaron y qué parte de todos los desertores se alcanza, frente
al máximo posible con ese cupo. Se usa `quota_results`, la misma función del c_2, con los dos
órdenes.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Contactados</th>
      <th>Regla 2: desertaron</th>
      <th>Regla 2: alcanzados (%)</th>
      <th>Modelo: desertaron</th>
      <th>Modelo: alcanzados (%)</th>
      <th>Máximo posible (%)</th>
    </tr>
    <tr>
      <th>Cupo</th>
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
      <th>10%</th>
      <td>84</td>
      <td>77</td>
      <td>28.7</td>
      <td>83</td>
      <td>31.0</td>
      <td>31.3</td>
    </tr>
    <tr>
      <th>20%</th>
      <td>168</td>
      <td>141</td>
      <td>52.6</td>
      <td>148</td>
      <td>55.2</td>
      <td>62.7</td>
    </tr>
    <tr>
      <th>30%</th>
      <td>253</td>
      <td>185</td>
      <td>69.0</td>
      <td>200</td>
      <td>74.6</td>
      <td>94.4</td>
    </tr>
  </tbody>
</table>
</div>



# 5. Los 10 pliegues del c_1

Los mismos pliegues del c_1 (`StratifiedKFold`, 10 pliegues, barajado y semilla 42) sobre los 3.367
de entrenamiento. Como las reglas no se entrenan, solo se aplican a la parte de validación de cada
pliegue. Las cifras del modelo no se recalculan: son las de la validación cruzada del c_1. La
desviación es la de pandas (`std`), como en el c_1.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>estudiantes</th>
      <th>desertores</th>
      <th>regla1_precision</th>
      <th>regla1_recall</th>
      <th>regla1_f1</th>
      <th>regla2_area_roc</th>
    </tr>
    <tr>
      <th>pliegue</th>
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
      <th>0</th>
      <td>337</td>
      <td>107</td>
      <td>0.930</td>
      <td>0.374</td>
      <td>0.533</td>
      <td>0.846</td>
    </tr>
    <tr>
      <th>1</th>
      <td>337</td>
      <td>107</td>
      <td>0.918</td>
      <td>0.421</td>
      <td>0.577</td>
      <td>0.856</td>
    </tr>
    <tr>
      <th>2</th>
      <td>337</td>
      <td>107</td>
      <td>0.943</td>
      <td>0.467</td>
      <td>0.625</td>
      <td>0.891</td>
    </tr>
    <tr>
      <th>3</th>
      <td>337</td>
      <td>107</td>
      <td>1.000</td>
      <td>0.355</td>
      <td>0.524</td>
      <td>0.890</td>
    </tr>
    <tr>
      <th>4</th>
      <td>337</td>
      <td>107</td>
      <td>0.864</td>
      <td>0.355</td>
      <td>0.503</td>
      <td>0.858</td>
    </tr>
    <tr>
      <th>5</th>
      <td>337</td>
      <td>107</td>
      <td>0.897</td>
      <td>0.327</td>
      <td>0.479</td>
      <td>0.857</td>
    </tr>
    <tr>
      <th>6</th>
      <td>337</td>
      <td>108</td>
      <td>0.892</td>
      <td>0.306</td>
      <td>0.455</td>
      <td>0.854</td>
    </tr>
    <tr>
      <th>7</th>
      <td>336</td>
      <td>107</td>
      <td>0.977</td>
      <td>0.402</td>
      <td>0.570</td>
      <td>0.844</td>
    </tr>
    <tr>
      <th>8</th>
      <td>336</td>
      <td>107</td>
      <td>0.875</td>
      <td>0.393</td>
      <td>0.542</td>
      <td>0.885</td>
    </tr>
    <tr>
      <th>9</th>
      <td>336</td>
      <td>107</td>
      <td>0.861</td>
      <td>0.290</td>
      <td>0.434</td>
      <td>0.828</td>
    </tr>
  </tbody>
</table>
</div>



    Lectura: sus 17 cifras coinciden con las salidas





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Regla 1 (0 aprobadas)</th>
      <th>Regla 2 (orden por tasa)</th>
      <th>Modelo (c_1)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Precision</th>
      <td>0.916 ± 0.047</td>
      <td>—</td>
      <td>0.823 ± 0.042</td>
    </tr>
    <tr>
      <th>Recall</th>
      <td>0.369 ± 0.054</td>
      <td>—</td>
      <td>0.763 ± 0.026</td>
    </tr>
    <tr>
      <th>F1</th>
      <td>0.524 ± 0.059</td>
      <td>—</td>
      <td>0.792 ± 0.029</td>
    </tr>
    <tr>
      <th>Área ROC</th>
      <td>—</td>
      <td>0.861 ± 0.021</td>
      <td>0.910 ± 0.015</td>
    </tr>
  </tbody>
</table>
</div>



### Lectura

- **Con los 842 reservados**, el modelo tiene más Recall (0,746 frente a 0,366), F1 (0,769 frente a
  0,523) y área ROC (0,904 frente a 0,856) que las reglas. La regla 1 tiene más Precision (0,916
  frente a 0,794) y marca a 107 estudiantes, frente a 252 del modelo.
- **Con los cupos del 10, 20 y 30 %**, el modelo alcanza a 83, 148 y 200 desertores, y la regla 2, a
  77, 141 y 185: 6, 7 y 15 más con el modelo.
- **En los 10 pliegues del c_1**, las diferencias van en el mismo sentido: Recall de 0,369 ± 0,054
  (regla 1) frente a 0,763 ± 0,026 (modelo), F1 de 0,524 ± 0,059 frente a 0,792 ± 0,029, Precision
  de 0,916 ± 0,047 frente a 0,823 ± 0,042 y área ROC de 0,861 ± 0,021 (regla 2) frente a
  0,910 ± 0,015.

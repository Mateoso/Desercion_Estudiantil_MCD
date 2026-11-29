> Exportación sin código del notebook [`notebooks/5-models/experimento_a_uci/5_6_sensibilidad.ipynb`](../../notebooks/5-models/experimento_a_uci/5_6_sensibilidad.ipynb). Ejecutado el 25 de noviembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# 5.6 Sensibilidad a los empates de la regla de aprobación

**Objetivo.** La revisión como jurado del 25 de noviembre de 2026 encontró que, en la prueba, la regla de aprobación tiene 20 estudiantes empatados en el corte del 10 % y solo caben 13. Según cómo se desempaten, la regla encuentra entre 23 y 26 de los 39 casos; con la semilla 42 encuentra 25, igual que el modelo. Este notebook mide cuánto depende de ese desempate la comparación entre el modelo y la regla, en la prueba y en la validación cruzada, sin cambiar el modelo final.

> **Trabajo futuro.** La revisión también planteó medir el modelo sin la variable sexo (`es_hombre`). El 25 de noviembre de 2026 se decidió dejarlo fuera de esta Issue y declararlo en el informe como limitación y trabajo futuro, con la justificación de la decisión D3 del notebook 3.3 y el análisis de equidad del notebook 6.1.

**Decisiones fijadas antes de calcular** (Issue 86):

| Tema | Decisión |
| --- | --- |
| Dónde | Notebook nuevo `notebooks/5-models/experimento_a_uci/5_6_sensibilidad.ipynb`, de solo lectura: no entrena ni escribe en `data/` |
| Función nueva | `tied_hits_distribution` en `src/desercion/experimento_a/metricas.py`: con k cupos, los estudiantes estrictamente por encima del corte se llaman siempre, y los cupos que quedan se reparten al azar entre los empatados. Los casos que entran siguen una hipergeométrica exacta (N empatados, K casos entre ellos, m cupos). Da la distribución exacta, el valor esperado, el mínimo y el máximo, sin semillas |
| Prueba | En `tests/test_experimento_a.py`, sin `data/`: la distribución suma 1; coincide con 4.000 simulaciones de `top_ranked` (diferencia menor que 0,03 en cada valor y menor que 0,05 en la media); sin empates, da un solo valor igual al de `top_ranked` |
| En la prueba | Al 10 %, 20 % y 30 %: desglose del corte, distribución exacta, Recall esperado y rango de la regla. Diferencia con el modelo, contando con la misma función sus predicciones ya guardadas (`uci_prueba_predicciones.parquet`, columna `modelo_A`): probabilidad de que la regla encuentre más, igual o menos casos que el modelo. Solo se cuentan otra vez las mismas predicciones; la prueba no elige nada |
| En la validación cruzada | En los 30 grupos del notebook 5.3: Recall esperado de la regla en cada grupo y su promedio frente al 0,637 actual. Diferencia del modelo (métricas guardadas del 5.3) frente al Recall esperado, con la prueba t corregida de Nadeau y Bengio |
| Alcance | Solo las métricas por cupos (Recall, casos encontrados). Average Precision y ROC AUC tratan los empates sin semilla y no cambian |
| Qué no cambia | El modelo final, los notebooks 5.2 y 5.3 y las cifras guardadas. El resultado se reporta como precisión adicional de la comparación entre el modelo y la regla |

**Entradas** (solo lectura): `data/04_feature/uci_features_train.parquet`, `data/07_model_output/uci_prueba_predicciones.parquet` (notebook 5.2) y `data/07_model_output/uci_cv_ampliada_10_grupos_metricas.parquet` y `uci_cv_ampliada_10_grupos_predicciones.parquet` (notebook 5.3). **Salidas:** ninguna.

## 1. Librerías

    Pandas version: 3.0.6
    SciPy version: 1.18.1


## 2. Datos y grupos

Se leen el entrenamiento, las predicciones de la prueba que guardó el notebook 5.2 y las métricas y predicciones del modelo elegido que guardó el notebook 5.3. Los 30 grupos de medición se arman con la misma función y la misma semilla del 5.3 (10 grupos × 3 repeticiones). Las aserciones comprueban los tamaños y que los grupos sean los mismos que los de las predicciones guardadas.

    Entrenamiento: 3367 estudiantes; prueba: 734 y 39 casos
    30 grupos de medición, iguales a los de las predicciones guardadas del 5.3


## 3. Cómo se cuentan los empates

Al llamar a k estudiantes, `top_ranked` ordena de mayor a menor riesgo y, si en el lugar k hay varios estudiantes con el mismo puntaje, los ordena al azar con la semilla 42. En la regla de aprobación esto pasa a menudo: muchos estudiantes comparten la misma tasa de aprobación.

`tied_hits_distribution` cuenta todos los desempates posibles a la vez. Los estudiantes estrictamente por encima del corte se llaman siempre. Los cupos que quedan se reparten al azar entre los empatados, así que el número de casos que entran sigue una hipergeométrica: N empatados, K casos entre ellos y m cupos. El resultado es la probabilidad de cada número de casos encontrados, sin semillas.

La celda comprueba que, con la semilla 42, la regla reproduce los 25 casos del notebook 5.2 y el Recall promedio de 0,637 del 5.3, y que ese valor siempre es uno de los posibles según la función.

    Semilla 42: 25 casos en la prueba (5.2) y Recall promedio de 0.637 en la validación cruzada (5.3)


## 4. La regla en la prueba

Segundo semestre de la prueba: 734 estudiantes y 39 casos. Para cada cupo (10 %, 20 % y 30 %), la tabla 1 muestra el desglose del corte de la regla, sus casos encontrados (mínimo, esperado y máximo) y su Recall, frente a los casos del modelo contados con la misma función. El modelo y la regla se desempatan de forma independiente, así que la probabilidad de que la regla encuentre más, igual o menos casos combina las dos distribuciones. La tabla 2 da la distribución exacta de la regla en cada cupo.

    Tabla 1a. Corte de la regla y casos encontrados en la prueba, por cupo



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>10%</th>
      <th>20%</th>
      <th>30%</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>llamados</th>
      <td>73</td>
      <td>147</td>
      <td>220</td>
    </tr>
    <tr>
      <th>por_encima_del_corte</th>
      <td>60</td>
      <td>130</td>
      <td>184</td>
    </tr>
    <tr>
      <th>casos_por_encima</th>
      <td>23</td>
      <td>29</td>
      <td>34</td>
    </tr>
    <tr>
      <th>empatados_en_el_corte</th>
      <td>20</td>
      <td>38</td>
      <td>46</td>
    </tr>
    <tr>
      <th>cupos_para_empatados</th>
      <td>13</td>
      <td>17</td>
      <td>36</td>
    </tr>
    <tr>
      <th>casos_entre_empatados</th>
      <td>3</td>
      <td>4</td>
      <td>2</td>
    </tr>
    <tr>
      <th>minimo</th>
      <td>23</td>
      <td>29</td>
      <td>34</td>
    </tr>
    <tr>
      <th>maximo</th>
      <td>26</td>
      <td>33</td>
      <td>36</td>
    </tr>
    <tr>
      <th>semilla_42</th>
      <td>25</td>
      <td>30</td>
      <td>35</td>
    </tr>
    <tr>
      <th>modelo_casos_minimo</th>
      <td>25</td>
      <td>32</td>
      <td>34</td>
    </tr>
    <tr>
      <th>modelo_casos_maximo</th>
      <td>25</td>
      <td>32</td>
      <td>34</td>
    </tr>
  </tbody>
</table>
</div>


    Tabla 1b. Casos esperados, Recall y probabilidades frente al modelo, por cupo





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>10%</th>
      <th>20%</th>
      <th>30%</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>esperado</th>
      <td>24.950</td>
      <td>30.789</td>
      <td>35.565</td>
    </tr>
    <tr>
      <th>recall_minimo</th>
      <td>0.590</td>
      <td>0.744</td>
      <td>0.872</td>
    </tr>
    <tr>
      <th>recall_esperado</th>
      <td>0.640</td>
      <td>0.789</td>
      <td>0.912</td>
    </tr>
    <tr>
      <th>recall_maximo</th>
      <td>0.667</td>
      <td>0.846</td>
      <td>0.923</td>
    </tr>
    <tr>
      <th>modelo_menos_regla_esperada</th>
      <td>0.050</td>
      <td>1.211</td>
      <td>-1.565</td>
    </tr>
    <tr>
      <th>p_regla_encuentra_mas</th>
      <td>0.251</td>
      <td>0.032</td>
      <td>0.957</td>
    </tr>
    <tr>
      <th>p_igual</th>
      <td>0.479</td>
      <td>0.193</td>
      <td>0.043</td>
    </tr>
    <tr>
      <th>p_regla_encuentra_menos</th>
      <td>0.270</td>
      <td>0.774</td>
      <td>0.000</td>
    </tr>
  </tbody>
</table>
</div>



    Tabla 2. Distribución exacta de los casos que encuentra la regla en la prueba





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th></th>
      <th>probabilidad</th>
    </tr>
    <tr>
      <th>cupo</th>
      <th>casos_encontrados</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th rowspan="4" valign="top">10%</th>
      <th>23</th>
      <td>0.0307</td>
    </tr>
    <tr>
      <th>24</th>
      <td>0.2395</td>
    </tr>
    <tr>
      <th>25</th>
      <td>0.4789</td>
    </tr>
    <tr>
      <th>26</th>
      <td>0.2509</td>
    </tr>
    <tr>
      <th rowspan="5" valign="top">20%</th>
      <th>29</th>
      <td>0.0811</td>
    </tr>
    <tr>
      <th>30</th>
      <td>0.3063</td>
    </tr>
    <tr>
      <th>31</th>
      <td>0.3869</td>
    </tr>
    <tr>
      <th>32</th>
      <td>0.1935</td>
    </tr>
    <tr>
      <th>33</th>
      <td>0.0322</td>
    </tr>
    <tr>
      <th rowspan="3" valign="top">30%</th>
      <th>34</th>
      <td>0.0435</td>
    </tr>
    <tr>
      <th>35</th>
      <td>0.3478</td>
    </tr>
    <tr>
      <th>36</th>
      <td>0.6087</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura de las tablas 1a, 1b y 2.**

- **Al 10 % (73 llamadas).** 60 estudiantes quedan por encima del corte de la regla y entran siempre; entre ellos hay 23 casos. En el corte hay 20 estudiantes empatados para los 13 cupos que quedan, y 3 de esos 20 son casos. Según cómo se ordenen los empatados, la regla encuentra entre 23 y 26 de los 39 casos (Recall de 0,590 a 0,667), y en promedio 24,95 (Recall esperado de 0,640). El modelo encuentra 25 en cualquier orden, porque no tiene empates en el corte. Sobre todos los órdenes posibles, la regla encuentra más casos que el modelo con probabilidad 0,25, los mismos con 0,48 y menos con 0,27. El "25 frente a 25" de la semilla 42 es el resultado más probable; uno más o uno menos para la regla son igual de probables, y en ningún caso la diferencia pasa de 2 casos.
- **Al 20 % (147 llamadas).** La regla encuentra entre 29 y 33 casos, 30,8 en promedio (Recall esperado de 0,789). El modelo encuentra 32. La regla encuentra menos casos que el modelo con probabilidad 0,77, los mismos con 0,19 y más con 0,03.
- **Al 30 % (220 llamadas).** La regla encuentra entre 34 y 36 casos, 35,6 en promedio (Recall esperado de 0,912). El modelo encuentra 34. La regla encuentra más casos que el modelo con probabilidad 0,96, y los mismos con 0,04.
- **En resumen:** en los tres cupos, el orden de los empatados mueve el resultado de la regla en 2 a 4 casos de 39, y la comparación con el modelo no cambia de sentido respecto a la semilla 42: al 10 % empatan en promedio, al 20 % el modelo encuentra algo más y al 30 % la regla.

## 5. La regla en la validación cruzada

En cada uno de los 30 grupos del 5.3 se calcula el Recall al 10 % de la regla de dos formas: con la semilla 42, como en el 5.3, y su valor esperado sobre todos los desempates. El Recall del modelo sale de las métricas guardadas del 5.3, y se comprueba que no tiene empates en el corte. La tabla 3 da el detalle por grupo; la tabla 4 compara el modelo con la regla en las dos formas, con la prueba t corregida de Nadeau y Bengio (2003), la misma del 5.3.

    Grupos donde el Recall de la regla depende del desempate: 16 de 30
    Tabla 3. Recall al 10 % por grupo (regla: mínimo, esperado, máximo y semilla 42)





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th></th>
      <th>casos</th>
      <th>empatados_en_el_corte</th>
      <th>cupos_para_empatados</th>
      <th>regla_minimo</th>
      <th>regla_esperado</th>
      <th>regla_maximo</th>
      <th>regla_semilla_42</th>
      <th>modelo</th>
    </tr>
    <tr>
      <th>repeticion</th>
      <th>grupo</th>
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
      <th rowspan="10" valign="top">0</th>
      <th>0</th>
      <td>15</td>
      <td>1</td>
      <td>1</td>
      <td>0.667</td>
      <td>0.667</td>
      <td>0.667</td>
      <td>0.667</td>
      <td>0.667</td>
    </tr>
    <tr>
      <th>1</th>
      <td>15</td>
      <td>11</td>
      <td>4</td>
      <td>0.600</td>
      <td>0.648</td>
      <td>0.733</td>
      <td>0.667</td>
      <td>0.600</td>
    </tr>
    <tr>
      <th>2</th>
      <td>16</td>
      <td>2</td>
      <td>2</td>
      <td>0.562</td>
      <td>0.562</td>
      <td>0.562</td>
      <td>0.562</td>
      <td>0.500</td>
    </tr>
    <tr>
      <th>3</th>
      <td>16</td>
      <td>8</td>
      <td>1</td>
      <td>0.750</td>
      <td>0.766</td>
      <td>0.812</td>
      <td>0.812</td>
      <td>0.750</td>
    </tr>
    <tr>
      <th>4</th>
      <td>16</td>
      <td>9</td>
      <td>3</td>
      <td>0.562</td>
      <td>0.583</td>
      <td>0.625</td>
      <td>0.562</td>
      <td>0.500</td>
    </tr>
    <tr>
      <th>5</th>
      <td>16</td>
      <td>8</td>
      <td>5</td>
      <td>0.562</td>
      <td>0.562</td>
      <td>0.562</td>
      <td>0.562</td>
      <td>0.688</td>
    </tr>
    <tr>
      <th>6</th>
      <td>16</td>
      <td>13</td>
      <td>9</td>
      <td>0.500</td>
      <td>0.587</td>
      <td>0.625</td>
      <td>0.625</td>
      <td>0.688</td>
    </tr>
    <tr>
      <th>7</th>
      <td>15</td>
      <td>10</td>
      <td>2</td>
      <td>0.600</td>
      <td>0.627</td>
      <td>0.733</td>
      <td>0.667</td>
      <td>0.667</td>
    </tr>
    <tr>
      <th>8</th>
      <td>15</td>
      <td>10</td>
      <td>2</td>
      <td>0.667</td>
      <td>0.667</td>
      <td>0.667</td>
      <td>0.667</td>
      <td>0.800</td>
    </tr>
    <tr>
      <th>9</th>
      <td>15</td>
      <td>8</td>
      <td>7</td>
      <td>0.600</td>
      <td>0.658</td>
      <td>0.667</td>
      <td>0.667</td>
      <td>0.667</td>
    </tr>
    <tr>
      <th rowspan="10" valign="top">1</th>
      <th>0</th>
      <td>15</td>
      <td>15</td>
      <td>12</td>
      <td>0.467</td>
      <td>0.627</td>
      <td>0.667</td>
      <td>0.600</td>
      <td>0.733</td>
    </tr>
    <tr>
      <th>1</th>
      <td>15</td>
      <td>4</td>
      <td>3</td>
      <td>0.667</td>
      <td>0.717</td>
      <td>0.733</td>
      <td>0.733</td>
      <td>0.667</td>
    </tr>
    <tr>
      <th>2</th>
      <td>16</td>
      <td>9</td>
      <td>6</td>
      <td>0.500</td>
      <td>0.583</td>
      <td>0.625</td>
      <td>0.625</td>
      <td>0.750</td>
    </tr>
    <tr>
      <th>3</th>
      <td>16</td>
      <td>1</td>
      <td>1</td>
      <td>0.750</td>
      <td>0.750</td>
      <td>0.750</td>
      <td>0.750</td>
      <td>0.875</td>
    </tr>
    <tr>
      <th>4</th>
      <td>16</td>
      <td>5</td>
      <td>1</td>
      <td>0.562</td>
      <td>0.562</td>
      <td>0.562</td>
      <td>0.562</td>
      <td>0.625</td>
    </tr>
    <tr>
      <th>5</th>
      <td>16</td>
      <td>12</td>
      <td>3</td>
      <td>0.625</td>
      <td>0.625</td>
      <td>0.625</td>
      <td>0.625</td>
      <td>0.625</td>
    </tr>
    <tr>
      <th>6</th>
      <td>16</td>
      <td>2</td>
      <td>1</td>
      <td>0.688</td>
      <td>0.719</td>
      <td>0.750</td>
      <td>0.750</td>
      <td>0.688</td>
    </tr>
    <tr>
      <th>7</th>
      <td>15</td>
      <td>12</td>
      <td>8</td>
      <td>0.467</td>
      <td>0.511</td>
      <td>0.533</td>
      <td>0.533</td>
      <td>0.533</td>
    </tr>
    <tr>
      <th>8</th>
      <td>15</td>
      <td>12</td>
      <td>7</td>
      <td>0.800</td>
      <td>0.800</td>
      <td>0.800</td>
      <td>0.800</td>
      <td>0.733</td>
    </tr>
    <tr>
      <th>9</th>
      <td>15</td>
      <td>10</td>
      <td>3</td>
      <td>0.600</td>
      <td>0.600</td>
      <td>0.600</td>
      <td>0.600</td>
      <td>0.533</td>
    </tr>
    <tr>
      <th rowspan="10" valign="top">2</th>
      <th>0</th>
      <td>15</td>
      <td>3</td>
      <td>1</td>
      <td>0.533</td>
      <td>0.533</td>
      <td>0.533</td>
      <td>0.533</td>
      <td>0.733</td>
    </tr>
    <tr>
      <th>1</th>
      <td>15</td>
      <td>8</td>
      <td>8</td>
      <td>0.667</td>
      <td>0.667</td>
      <td>0.667</td>
      <td>0.667</td>
      <td>0.733</td>
    </tr>
    <tr>
      <th>2</th>
      <td>16</td>
      <td>11</td>
      <td>6</td>
      <td>0.500</td>
      <td>0.602</td>
      <td>0.688</td>
      <td>0.500</td>
      <td>0.562</td>
    </tr>
    <tr>
      <th>3</th>
      <td>16</td>
      <td>8</td>
      <td>6</td>
      <td>0.625</td>
      <td>0.625</td>
      <td>0.625</td>
      <td>0.625</td>
      <td>0.688</td>
    </tr>
    <tr>
      <th>4</th>
      <td>16</td>
      <td>9</td>
      <td>6</td>
      <td>0.375</td>
      <td>0.375</td>
      <td>0.375</td>
      <td>0.375</td>
      <td>0.438</td>
    </tr>
    <tr>
      <th>5</th>
      <td>16</td>
      <td>7</td>
      <td>3</td>
      <td>0.625</td>
      <td>0.679</td>
      <td>0.750</td>
      <td>0.688</td>
      <td>0.625</td>
    </tr>
    <tr>
      <th>6</th>
      <td>16</td>
      <td>13</td>
      <td>2</td>
      <td>0.625</td>
      <td>0.644</td>
      <td>0.750</td>
      <td>0.625</td>
      <td>0.688</td>
    </tr>
    <tr>
      <th>7</th>
      <td>15</td>
      <td>11</td>
      <td>10</td>
      <td>0.733</td>
      <td>0.776</td>
      <td>0.800</td>
      <td>0.733</td>
      <td>0.667</td>
    </tr>
    <tr>
      <th>8</th>
      <td>15</td>
      <td>11</td>
      <td>5</td>
      <td>0.733</td>
      <td>0.764</td>
      <td>0.800</td>
      <td>0.733</td>
      <td>0.800</td>
    </tr>
    <tr>
      <th>9</th>
      <td>15</td>
      <td>10</td>
      <td>10</td>
      <td>0.600</td>
      <td>0.600</td>
      <td>0.600</td>
      <td>0.600</td>
      <td>0.667</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura de la tabla 3.** En 16 de los 30 grupos, el Recall de la regla depende del orden de los empatados en el corte; en los otros 14, no. Donde depende, el rango suele ser de uno o dos casos (de 15 o 16). El caso más amplio es el grupo 0 de la repetición 1: 15 empatados para 12 cupos, con un Recall que va de 0,467 a 0,667. La semilla 42 no favorece a la regla de forma sistemática: a veces queda en el mínimo, a veces en el máximo y a veces en medio.

    Tabla 4. Modelo menos regla, Recall al 10 % en los 30 grupos





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>recall_regla</th>
      <th>recall_modelo</th>
      <th>diferencia_promedio</th>
      <th>limite_inferior</th>
      <th>limite_superior</th>
      <th>valor_p</th>
      <th>grupos_gana_el_modelo</th>
      <th>grupos_empate</th>
      <th>grupos_gana_la_regla</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Regla con la semilla 42 (5.3)</th>
      <td>0.637</td>
      <td>0.663</td>
      <td>0.026</td>
      <td>-0.036</td>
      <td>0.087</td>
      <td>0.399</td>
      <td>15</td>
      <td>5</td>
      <td>10</td>
    </tr>
    <tr>
      <th>Regla esperada (todos los desempates)</th>
      <td>0.636</td>
      <td>0.663</td>
      <td>0.027</td>
      <td>-0.035</td>
      <td>0.089</td>
      <td>0.386</td>
      <td>17</td>
      <td>2</td>
      <td>11</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura de la tabla 4.** Con la semilla 42, como en el 5.3, el modelo encuentra en promedio el 66,3 % de los casos y la regla el 63,7 %: diferencia de +0,026, con intervalo de −0,036 a +0,087 y valor p de 0,399. Con el Recall esperado de la regla (el promedio sobre todos los órdenes de los empatados), la regla queda en 63,6 % y la diferencia en +0,027, con intervalo de −0,035 a +0,089 y valor p de 0,386. Cambia el reparto de grupos (el modelo queda arriba en 17, empatan en 2 y la regla queda arriba en 11, frente a 15, 5 y 10 con la semilla), pero no la conclusión: **sin diferencia clara** entre el modelo y la regla en el Recall al 10 %.

## 6. Resumen

    Tabla 5. Recall al 10 %: regla según el desempate y modelo





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>prueba, 10 %</th>
      <th>validación cruzada, 10 % (promedio de 30 grupos)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>regla, semilla 42</th>
      <td>0.641</td>
      <td>0.637</td>
    </tr>
    <tr>
      <th>regla, esperado</th>
      <td>0.640</td>
      <td>0.636</td>
    </tr>
    <tr>
      <th>regla, mínimo</th>
      <td>0.590</td>
      <td>0.607</td>
    </tr>
    <tr>
      <th>regla, máximo</th>
      <td>0.667</td>
      <td>0.663</td>
    </tr>
    <tr>
      <th>modelo</th>
      <td>0.641</td>
      <td>0.663</td>
    </tr>
  </tbody>
</table>
</div>



**Resumen.**

- La regla de aprobación tiene muchos estudiantes con la misma tasa de aprobación. Cuando esos empates caen justo en el corte de las llamadas, el número de casos que encuentra depende de cómo se ordenen. El modelo no tiene ese problema: no tiene empates en ningún corte.
- **En la prueba, al 10 %,** la regla encuentra entre 23 y 26 de los 39 casos según el orden de los empates, y 24,95 en promedio. El modelo encuentra 25. El empate "25 frente a 25" que reportó el 5.2 con la semilla 42 es el resultado más probable, y el promedio sobre todos los órdenes lo confirma: la diferencia esperada es de 0,05 casos.
- **En la validación cruzada,** el Recall promedio de la regla es 0,637 con la semilla 42 y 0,636 en promedio sobre todos los órdenes. La diferencia con el modelo pasa de +0,026 (valor p 0,399) a +0,027 (valor p 0,386): sigue sin diferencia clara.
- **Conclusión:** la comparación entre el modelo y la regla en el Recall al 10 % no depende de la semilla con que se desempatan los empates. Las cifras de los notebooks 5.2 y 5.3 se mantienen; este análisis las precisa con el rango y el valor esperado de la regla. Average Precision y ROC AUC no cambian, porque tratan los empates sin semilla.

## Referencias

- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281.
- Virtanen, P., Gommers, R., Oliphant, T. E., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods, 17*, 261–272 (`scipy.stats.hypergeom`).
- Plan de acción y decisiones: `docs/plan_accion_experimento_a.md` y `docs/decisiones_diseno_experimento_a.md`.
- Notebooks 5.2 (evaluación en la prueba) y 5.3 (comparación ampliada).

> Exportación sin código del notebook [`notebooks/5-models/experimento_a_uci/5_2_evaluacion_final.ipynb`](../../notebooks/5-models/experimento_a_uci/5_2_evaluacion_final.ipynb). Ejecutado el 28 de noviembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# 5.2 Evaluación final en el conjunto de prueba (Experimento A)

**Pregunta:** ¿se sostiene con estudiantes nuevos lo que encontró el notebook 5.1?

El conjunto de prueba se separó en el notebook 4.1 y no se ha usado en ninguna decisión: 842 estudiantes, de los cuales 734 llegan al segundo semestre y 39 desertan en él. **Se usa una sola vez, en este notebook.**

**Reglas fijadas antes de mirar la prueba** (plan de acción, sección 5.3):

1. **Modelo final:** se repite el procedimiento del notebook 5.1 (búsqueda de perillas y ajuste) con los 3.367 estudiantes de entrenamiento. Un modelo por escenario: A sin variables financieras y B con ellas.
2. **Incertidumbre:** 2.000 pruebas alternativas por remuestreo de estudiantes, con intervalo del 95 % por percentiles.
3. **Comparaciones en pares:** escenario A frente a la tasa de aprobación sola (principal), escenario B frente a A y escenario B frente a la regla H1. Cada una se lee como "confirma", "no alcanza a confirmar" o "contradice".
4. **Además:** calibración, desertores encontrados al llamar al 5 % y al 10 %, y el primer semestre como referencia.
5. **Una sola evaluación:** los resultados se reportan tal cual, sin cambiar nada del modelo después de verlos.

**Métricas.** Desde la asesoría del 7 de noviembre de 2026, los resultados se presentan primero con el **Recall al 10 %**: de los desertores del segundo semestre, qué proporción queda entre el 10 % de estudiantes con mayor riesgo, que son los que llamaría bienestar. **Average Precision** (área bajo la curva de Precision y Recall) sigue siendo la **métrica de selección**: con ella se eligió el modelo en el notebook 5.1 y con ella se leen las comparaciones de la decisión 3, como se fijó antes de mirar la prueba.

**Ampliación de la asesoría del 13 de noviembre de 2026** (plan de acción, sección 5.8). Se fijó después de la primera evaluación de la prueba, pero antes de calcular estas cifras, y no cambia el modelo ni las métricas: Recall al 20 % y al 30 % como análisis de sensibilidad, valores p junto a los intervalos y coincidencia de las listas del modelo y de la regla al 10 %. Se reporta todo, salga lo que salga.

**Qué esperar:** con 39 casos, los intervalos de Average Precision son amplios (cerca de ±0,15). En un ensayo con datos de entrenamiento, la prueba confirmó una ventaja real solo en cerca de la mitad de los casos.

## Librerías

    Pandas version: 3.0.6
    scikit-learn version: 1.9.1


## Carga de datos y configuración ganadora

Se cargan el entrenamiento, la prueba y la configuración ganadora que guardó el notebook 5.1. La prueba se carga aquí, pero **no se usa hasta la sección 2**.

    Entrenamiento: (6304, 32) | Prueba: (1576, 32)
    Configuración ganadora: ambos_semestres + aumento_gradiente


## Constantes

Las variables de cada escenario se toman del archivo de la configuración ganadora, para usar exactamente las mismas del notebook 5.1. Dos verificaciones confirman que el notebook 5.1 escogió dos semestres con Gradient Boosting; si no fuera así, este notebook se detiene.

    Escenarios: {'A': 6, 'B': 9} booleanas


## 1. Modelos finales (decisión 1)

El procedimiento es el mismo del notebook 5.1, sin cambios: el mismo preprocesador, la misma cuadrícula de perillas y la misma validación interna por estudiante, calificada con Average Precision (`average_precision_score` en scikit-learn) en el segundo semestre. Solo cambia que ahora se aplica a los 3.367 estudiantes de entrenamiento completos.

Los modelos se guardan en `data/06_models/` para el paso 7 (interpretación) y el paso 8 (demostración).

    Procedimiento listo


**Entrenamiento de los modelos finales.** Esta celda solo usa el conjunto de entrenamiento.

    Escenario A: perillas {'modelo__learning_rate': 0.05, 'modelo__max_depth': 2} -> uci_modelo_escenario_A.joblib


    Escenario B: perillas {'modelo__learning_rate': 0.1, 'modelo__max_depth': 2} -> uci_modelo_escenario_B.joblib


**Lectura.** La búsqueda con todo el entrenamiento escogió:

- **Escenario A:** profundidad 2 y velocidad 0,05.
- **Escenario B:** profundidad 2 y velocidad 0,1.

En el escenario A no salió la combinación más frecuente del notebook 5.1 (profundidad 2 y velocidad 0,1, elegida en 31 de 50 grupos), sino la segunda (13 de 50). Es justo la situación que motivó la decisión 1: con todos los datos, la búsqueda puede escoger distinto, y el procedimiento validado es la búsqueda, no una combinación fija. Las dos combinaciones estaban entre las que el notebook 5.1 ya había evaluado.

---

## 2. Predicciones en el conjunto de prueba

**Desde aquí se usa el conjunto de prueba, por única vez.**

Los dos modelos predicen el riesgo de todos los registros de prueba (primer y segundo semestre). Junto a ellos se calculan los puntajes de las reglas de referencia:

- **Tasa de aprobación** y **regla H1**, para el segundo semestre.
- **24 años o más**, para el primer semestre.

Las predicciones se guardan en `data/07_model_output/` para el paso 7.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>registros</th>
      <th>casos</th>
      <th>estudiantes</th>
    </tr>
    <tr>
      <th>periodo</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>842</td>
      <td>108</td>
      <td>842</td>
    </tr>
    <tr>
      <th>2</th>
      <td>734</td>
      <td>39</td>
      <td>734</td>
    </tr>
  </tbody>
</table>
</div>



## 3. Métricas sobre la prueba real

Una función calcula **todas** las métricas acordadas a partir de un conjunto de registros:

- **Segundo semestre:** Average Precision y ROC AUC (área bajo la curva ROC) de los dos modelos y de las dos referencias; pendiente de calibración y riesgo promedio de los modelos; desertores encontrados al llamar al 5 % y al 10 %, y el Recall al 10 %; tasa real de deserción.
- **Primer semestre:** Average Precision de los modelos y de la regla "24 años o más".
- **Diferencias de la decisión 3:** A menos tasa, B menos A y B menos regla H1.
- **Análisis de sensibilidad:** Recall al 20 % y al 30 % del escenario A y de la tasa de aprobación (plan de acción, sección 5.8).

La misma función se aplica primero a la prueba real (esta celda) y después a cada prueba alternativa (sección 4). Así los intervalos miden exactamente lo mismo que el valor reportado.




    area_modelo_A                         0.484
    area_roc_modelo_A                     0.908
    area_modelo_B                         0.470
    area_roc_modelo_B                     0.890
    area_tasa_aprobacion                  0.391
    area_roc_tasa_aprobacion              0.904
    area_regla_h1                         0.158
    area_roc_regla_h1                     0.748
    pendiente_modelo_A                    1.144
    riesgo_promedio_modelo_A              0.049
    pendiente_modelo_B                    0.983
    riesgo_promedio_modelo_B              0.047
    casos_5%_modelo_A                    16.000
    casos_5%_tasa_aprobacion             17.000
    casos_10%_modelo_A                   25.000
    casos_10%_tasa_aprobacion            25.000
    tasa_real                             0.053
    area_primer_semestre_modelo_A         0.363
    area_primer_semestre_modelo_B         0.437
    area_primer_semestre_regla_edad       0.212
    dif_A_menos_tasa                      0.093
    dif_B_menos_A                        -0.014
    dif_B_menos_h1                        0.312
    exhaustividad_10%_modelo_A            0.641
    exhaustividad_10%_tasa_aprobacion     0.641
    exhaustividad_20%_modelo_A            0.821
    exhaustividad_20%_tasa_aprobacion     0.769
    exhaustividad_30%_modelo_A            0.872
    exhaustividad_30%_tasa_aprobacion     0.897
    dtype: float64



## 4. Pruebas alternativas (decisión 2)

Se sortean 2.000 veces los 842 estudiantes de prueba, con reemplazo. Cada estudiante sorteado trae todos sus registros, y en cada prueba alternativa se calculan las mismas métricas de la sección 3. Los resultados se guardan en `data/07_model_output/`.

    2000 pruebas alternativas calculadas


## 5. Resultados

### 5.1 Desempeño en el segundo semestre

Valor en la prueba real e intervalo del 95 % de las 2.000 pruebas alternativas.

1. **Recall al 10 % (métrica de presentación):** escenario A, tasa de aprobación y la diferencia entre ambos. La diferencia se calcula aquí, sobre los mismos estudiantes en cada prueba alternativa, y no se guarda. Junto a ella se muestra su valor p por remuestreo en pares (plan de acción, sección 5.8). Es descriptiva: la comparación fijada en la decisión 3 usa Average Precision (sección 5.2).
2. **Average Precision (métrica de selección) y ROC AUC.**

    Recall al 10 % (métrica de presentación)
                                          valor  limite_inferior  limite_superior
    Escenario A                           0.641            0.489            0.781
    Tasa de aprobación                    0.641            0.500            0.780
    Escenario A menos tasa de aprobación  0.000           -0.111            0.100
    Lectura de la diferencia: sin diferencia clara
    Valor p (remuestreo en pares): 1.000
    
    Average Precision (métrica de selección) y ROC AUC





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
      <th>Escenario A (sin financieras)</th>
      <td>0.484</td>
      <td>0.331</td>
      <td>0.632</td>
    </tr>
    <tr>
      <th>Escenario B (con financieras)</th>
      <td>0.470</td>
      <td>0.317</td>
      <td>0.615</td>
    </tr>
    <tr>
      <th>Referencia: tasa de aprobación</th>
      <td>0.391</td>
      <td>0.257</td>
      <td>0.557</td>
    </tr>
    <tr>
      <th>Referencia: regla H1</th>
      <td>0.158</td>
      <td>0.093</td>
      <td>0.232</td>
    </tr>
    <tr>
      <th>ROC AUC, escenario A</th>
      <td>0.908</td>
      <td>0.864</td>
      <td>0.946</td>
    </tr>
    <tr>
      <th>ROC AUC, escenario B</th>
      <td>0.890</td>
      <td>0.828</td>
      <td>0.940</td>
    </tr>
    <tr>
      <th>ROC AUC, tasa de aprobación</th>
      <td>0.904</td>
      <td>0.851</td>
      <td>0.945</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura.** Nombres usados: *escenario A* es el modelo sin variables financieras (el principal); *escenario B*, el modelo con variables financieras; *tasa de aprobación*, la regla que ordena a los estudiantes de menor a mayor tasa de aprobación del primer semestre; *regla H1*, "aprobó menos de la mitad o es deudor".

- **Recall al 10 %.** Llamando a 73 de los 734 estudiantes, el modelo encuentra 25 de los 39 desertores: Recall de 0,641 (intervalo de 0,489 a 0,781). La regla de aprobación encuentra también 25: 0,641 (de 0,500 a 0,780). La diferencia es 0,000, con intervalo de −0,111 a +0,100 y valor p de 1,000: **sin diferencia clara**. Las celdas siguientes repiten la comparación llamando al 20 % y al 30 % (análisis de sensibilidad); su lectura está al final de la sección 5.2 de este notebook.
- En Average Precision, la métrica de selección, el modelo obtiene 0,484 (intervalo de 0,331 a 0,632). En el notebook 5.1 había obtenido 0,502: **con estudiantes nuevos mantiene su desempeño**, sin señales de sobreajuste.
- La regla de aprobación obtiene 0,391 (0,411 en el notebook 5.1), y la regla de aprobación o deuda, 0,158.
- En ROC AUC, el modelo y la regla de aprobación quedan muy parecidos (0,908 y 0,904). La diferencia se ve en Average Precision, que premia los aciertos en los primeros lugares de la lista (sección 5.6).

#### Análisis de sensibilidad: Recall al 20 % y al 30 %

*Fijado el 14 de noviembre de 2026, antes de calcular (plan de acción, sección 5.8).* El Recall al 10 % sigue siendo la métrica de presentación. Aquí se mira qué pasaría si la oficina de bienestar pudiera llamar a más estudiantes: al 20 % (147 de 734) y al 30 % (220 de 734), con el escenario A y la tasa de aprobación. **Se reporta siempre, salga lo que salga:** el corte lo decide la capacidad de la oficina, no cuál favorece al modelo.

Igual que en el 10 %, la diferencia se calcula sobre los mismos estudiantes en cada prueba alternativa, con su intervalo del 95 % y su valor p por remuestreo en pares. Los desertores encontrados son el Recall por los 39 desertores de la prueba.

    Recall al 20% (147 llamadas; análisis de sensibilidad)
                                          valor  limite_inferior  limite_superior
    Escenario A                           0.821            0.706            0.935
    Tasa de aprobación                    0.769            0.659            0.917
    Escenario A menos tasa de aprobación  0.051           -0.062            0.139
    Lectura de la diferencia: sin diferencia clara
    Valor p (remuestreo en pares): 0.660
    Escenario A: 32 de 39 desertores
    Tasa de aprobación: 30 de 39 desertores
    
    Recall al 30% (220 llamadas; análisis de sensibilidad)
                                          valor  limite_inferior  limite_superior
    Escenario A                           0.872            0.767            0.972
    Tasa de aprobación                    0.897            0.814            1.000
    Escenario A menos tasa de aprobación -0.026           -0.111            0.027
    Lectura de la diferencia: sin diferencia clara
    Valor p (remuestreo en pares): 0.595
    Escenario A: 34 de 39 desertores
    Tasa de aprobación: 35 de 39 desertores
    


### 5.2 Comparaciones en pares (decisión 3)

La columna "lectura" aplica la regla fijada antes de ver la prueba: **confirma** si el intervalo queda completo por encima de cero, **no alcanza a confirmar** si incluye el cero y **contradice** si queda completo por debajo.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>valor</th>
      <th>limite_inferior</th>
      <th>limite_superior</th>
      <th>lectura</th>
      <th>valor_p</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Escenario A menos tasa de aprobación (principal)</th>
      <td>0.093</td>
      <td>-0.016</td>
      <td>0.185</td>
      <td>no alcanza a confirmar</td>
      <td>0.095</td>
    </tr>
    <tr>
      <th>Escenario B menos escenario A</th>
      <td>-0.014</td>
      <td>-0.060</td>
      <td>0.030</td>
      <td>no alcanza a confirmar</td>
      <td>0.526</td>
    </tr>
    <tr>
      <th>Escenario B menos regla H1</th>
      <td>0.312</td>
      <td>0.198</td>
      <td>0.430</td>
      <td>confirma</td>
      <td>&lt; 0.001</td>
    </tr>
  </tbody>
</table>
</div>



**Valor p y control (plan de acción, sección 5.8).** La columna `valor_p` es el valor p bilateral del remuestreo en pares, con las mismas 2.000 pruebas alternativas del intervalo: p = mín(1; 2 · mín(#{d\* ≤ 0} + 1; #{d\* ≥ 0} + 1) / 2.001). Se muestra con 3 decimales, y como "< 0.001" cuando es menor. La lectura sigue siendo la del intervalo, fijada en la decisión 3; el valor p la hace explícita.

La celda siguiente revisa, en todas las diferencias de este notebook que tienen valor p, que "p < 0,05" coincida con "el intervalo excluye el cero". Por el + 1 y la interpolación de los percentiles pueden no coincidir en casos límite; si ocurre, se reporta.

    Valor p e intervalo coinciden en 6 de 6 diferencias
    No coinciden: ninguna





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>limite_inferior</th>
      <th>limite_superior</th>
      <th>valor_p</th>
      <th>excluye_cero</th>
      <th>p_menor_0_05</th>
      <th>coinciden</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Recall al 10%, escenario A menos tasa</th>
      <td>-0.111</td>
      <td>0.100</td>
      <td>1.000</td>
      <td>False</td>
      <td>False</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Recall al 20%, escenario A menos tasa</th>
      <td>-0.062</td>
      <td>0.139</td>
      <td>0.660</td>
      <td>False</td>
      <td>False</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Recall al 30%, escenario A menos tasa</th>
      <td>-0.111</td>
      <td>0.027</td>
      <td>0.595</td>
      <td>False</td>
      <td>False</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Escenario A menos tasa de aprobación (principal)</th>
      <td>-0.016</td>
      <td>0.185</td>
      <td>0.095</td>
      <td>False</td>
      <td>False</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Escenario B menos escenario A</th>
      <td>-0.060</td>
      <td>0.030</td>
      <td>0.526</td>
      <td>False</td>
      <td>False</td>
      <td>True</td>
    </tr>
    <tr>
      <th>Escenario B menos regla H1</th>
      <td>0.198</td>
      <td>0.430</td>
      <td>&lt; 0.001</td>
      <td>True</td>
      <td>True</td>
      <td>True</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura, con la regla fijada en la decisión 3.**

- **Principal: el modelo frente a la regla de aprobación.** Ventaja de +0,093, con intervalo de −0,016 a +0,185 y valor p de 0,095: **no alcanza a confirmar**. El valor es prácticamente el mismo del notebook 5.1 (+0,091), pero con 39 desertores el intervalo incluye el cero por poco. Se había anticipado: en un ensayo con 40 pruebas del mismo tamaño, una ventaja real se confirmó solo en el 48 % de los casos. Se reporta como **compatible con el paso 5**, no como evidencia de que el modelo no supere a la regla.
- **El modelo con variables financieras frente al modelo sin ellas:** −0,014, con intervalo de −0,060 a +0,030 y valor p de 0,526. **Sin diferencia clara**, como en el paso 5: una vez conocidas las notas del primer semestre, la información financiera no agrega nada.
- **El modelo con variables financieras frente a la regla de aprobación o deuda:** +0,312, con intervalo de +0,198 a +0,430 y valor p < 0,001: **confirma**.
- En las seis diferencias con valor p de este notebook, "p < 0,05" coincide con "el intervalo excluye el cero" (celda anterior).

**Análisis de sensibilidad: Recall al 20 % y al 30 %** (celdas de sensibilidad de la sección 5.1 de este notebook).

- **Al 20 % (147 llamadas),** el modelo encuentra 32 de los 39 desertores (0,821) y la regla de aprobación 30 (0,769). Diferencia de +0,051, con intervalo de −0,062 a +0,139 y valor p de 0,660: **sin diferencia clara**.
- **Al 30 % (220 llamadas),** el modelo encuentra 34 (0,872) y la regla 35 (0,897). Diferencia de −0,026, con intervalo de −0,111 a +0,027 y valor p de 0,595: **sin diferencia clara**.
- **En ningún corte (10 %, 20 % y 30 %) hay diferencia clara en el Recall entre el escenario A y la regla de aprobación** (valores p de 1,000, 0,660 y 0,595). Con más capacidad de llamadas, el modelo no pasa a encontrar claramente más desertores que la regla.
- **El 10 % se mantiene como corte de presentación:** se fijó antes de ver resultados (sección 5.2 del plan, decisión 5), y este análisis no lo cambia.

### 5.3 Calibración (decisión 4)

Dos formas de ver si las probabilidades son realistas:

- **La pendiente,** donde 1 es ideal, y el **riesgo promedio predicho frente a la tasa real.**
- **Por grupos de riesgo:** los 734 estudiantes se ordenan por riesgo y se dividen en cinco grupos iguales. En cada grupo se compara el riesgo que predijo el modelo con la proporción que realmente desertó.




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
      <th>Pendiente, escenario A</th>
      <td>1.144</td>
      <td>0.941</td>
      <td>1.423</td>
    </tr>
    <tr>
      <th>Pendiente, escenario B</th>
      <td>0.983</td>
      <td>0.779</td>
      <td>1.234</td>
    </tr>
    <tr>
      <th>Riesgo promedio predicho, escenario A</th>
      <td>0.049</td>
      <td>0.042</td>
      <td>0.057</td>
    </tr>
    <tr>
      <th>Riesgo promedio predicho, escenario B</th>
      <td>0.047</td>
      <td>0.039</td>
      <td>0.055</td>
    </tr>
    <tr>
      <th>Tasa real de deserción</th>
      <td>0.053</td>
      <td>0.037</td>
      <td>0.070</td>
    </tr>
  </tbody>
</table>
</div>






<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>estudiantes</th>
      <th>casos</th>
      <th>riesgo_predicho</th>
      <th>tasa_real</th>
    </tr>
    <tr>
      <th>grupo_de_riesgo</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>147</td>
      <td>0</td>
      <td>0.004</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>147</td>
      <td>0</td>
      <td>0.009</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>3</th>
      <td>146</td>
      <td>3</td>
      <td>0.017</td>
      <td>0.021</td>
    </tr>
    <tr>
      <th>4</th>
      <td>147</td>
      <td>4</td>
      <td>0.031</td>
      <td>0.027</td>
    </tr>
    <tr>
      <th>5</th>
      <td>147</td>
      <td>32</td>
      <td>0.184</td>
      <td>0.218</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura. Los porcentajes de riesgo del modelo son creíbles.**

- En promedio, el modelo predijo 4,9 % de riesgo y la deserción real fue 5,3 %.
- Por grupos de 147 estudiantes, ordenados de menor a mayor riesgo, lo predicho y lo real quedan cerca en todos: en el grupo de mayor riesgo, 18,4 % predicho frente a 21,8 % real; en los dos de menor riesgo, menos de 1 % predicho y ningún desertor.
- **El 20 % de estudiantes con mayor riesgo concentra 32 de los 39 desertores (82 %). El 40 % con menor riesgo no tuvo ninguno.**
- La pendiente de calibración es 1,144 (intervalo de 0,941 a 1,423). Un valor mayor que 1 indica porcentajes algo más moderados de lo debido: el modelo tiende a sobreestimar levemente el riesgo de quienes tienen riesgo bajo y a subestimar el de quienes tienen riesgo alto (18,4 % predicho frente a 21,8 % real en el grupo de mayor riesgo). Como el intervalo incluye el 1, la diferencia con una calibración perfecta no es clara; en la validación cruzada la pendiente fue 0,992.

Este es el aporte que la regla de aprobación no puede dar: un porcentaje de riesgo confiable para cada estudiante, con el que la universidad puede decidir a cuántos atender.

### 5.4 Resultado práctico: llamadas (decisión 4)

Desertores encontrados al llamar al 5 % y al 10 % de los estudiantes con mayor riesgo, con el modelo del escenario A y con la tasa de aprobación sola.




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
      <th>Escenario A: 5% (37 llamadas)</th>
      <td>16.0</td>
      <td>10.0</td>
      <td>23.0</td>
    </tr>
    <tr>
      <th>Tasa de aprobación: 5% (37 llamadas)</th>
      <td>17.0</td>
      <td>10.0</td>
      <td>23.0</td>
    </tr>
    <tr>
      <th>Escenario A: 10% (73 llamadas)</th>
      <td>25.0</td>
      <td>16.0</td>
      <td>33.0</td>
    </tr>
    <tr>
      <th>Tasa de aprobación: 10% (73 llamadas)</th>
      <td>25.0</td>
      <td>16.0</td>
      <td>34.0</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura.** En las llamadas al 5 % y al 10 %, el modelo y la regla de aprobación encuentran un número de desertores sin diferencia clara: 16 frente a 17 con 37 llamadas, y 25 frente a 25 con 73. Los intervalos son amplios, así que una diferencia de un estudiante no se distingue del azar. La sección 5.6 muestra dónde está entonces la ventaja del modelo.

**Coincidencia de las listas al 10 %** (celdas siguientes). Las dos listas de 73 llamadas comparten 54 estudiantes. De los 25 desertores que encuentra cada una, 24 están en las dos: el modelo encuentra 1 que la regla no encuentra, y la regla 1 que el modelo no encuentra. 13 de los 39 desertores no los encuentra ninguno de los dos. En el corte de la regla hay 20 estudiantes empatados con 50 % de aprobación, de los que 13 entran a la lista; se desempatan al azar con semilla fija, así que con otra semilla podrían cambiar algunos estudiantes de la lista de la regla.

**Coincidencia de las listas al 10 %** (descriptiva, plan de acción, sección 5.8). ¿Llaman el modelo y la regla de aprobación a los mismos estudiantes? Se comparan las dos listas de 73 llamadas: cuántos estudiantes están en las dos y cuántos desertores encuentra cada una.

La regla de aprobación tiene empates: muchos estudiantes comparten la misma tasa de aprobación, y en el corte de la lista puede haber más empatados que lugares. Como en todo el experimento, esos empates se ordenan al azar con una semilla fija (`top_ranked`): con otra semilla podrían cambiar algunos estudiantes de la lista de la regla.

    Llamados por cada método: 73
    Estudiantes en las dos listas: 54
    Desertores encontrados por los dos: 24
    Solo por el modelo: 1
    Solo por la regla: 1
    Por ninguno: 13 de 39
    Empates en el corte de la regla (aprobación de 50%): 20 estudiantes, de los que 13 quedan en la lista; se desempatan al azar con semilla fija (42), como en top_ranked


### 5.5 Primer semestre (referencia)

Average Precision en los registros del primer semestre (842 estudiantes, 108 casos). El modelo solo cuenta con variables de ingreso; la referencia es la regla "24 años o más" del notebook 3.4.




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
      <th>Escenario A</th>
      <td>0.363</td>
      <td>0.284</td>
      <td>0.457</td>
    </tr>
    <tr>
      <th>Escenario B</th>
      <td>0.437</td>
      <td>0.346</td>
      <td>0.538</td>
    </tr>
    <tr>
      <th>Regla: 24 años o más</th>
      <td>0.212</td>
      <td>0.167</td>
      <td>0.260</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura (referencia).** En el primer semestre, solo con datos de ingreso, el modelo supera con claridad a la regla "24 años o más": 0,363 frente a 0,212, con intervalos que no se cruzan. Pero es una predicción mucho más débil que la del segundo semestre:

| Momento | Proporción de desertores (nota del azar) | Nota del modelo | Veces mejor que el azar |
| --- | --- | --- | --- |
| Al ingresar (primer semestre) | 12,8 % | 0,363 | Cerca de 3 |
| Al cerrar el primer semestre (segundo semestre) | 5,3 % | 0,484 | Cerca de 9 |

El mejor momento para alertar es al cerrar el primer semestre.

**Observación no planificada.** En el primer semestre, el modelo con variables financieras sale más alto (0,437 frente a 0,363). Una lectura posible es que, sin notas disponibles, la situación financiera aporta información. Pero esa comparación no se fijó antes, y en ese momento la posible fuga de información pesaría más. Se reporta solo como observación para la discusión.

---

### 5.6 Análisis descriptivo: dónde está la ventaja del modelo

*Esta sección se agregó después de ver los resultados, para explicarlos. Es descriptiva: no cambia ninguna decisión ni el modelo (decisión 5).*

Desertores acumulados al recorrer la lista de mayor a menor riesgo, con cada método.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>llamadas</th>
      <th>5</th>
      <th>10</th>
      <th>15</th>
      <th>20</th>
      <th>25</th>
      <th>30</th>
      <th>37</th>
      <th>73</th>
      <th>110</th>
      <th>147</th>
      <th>220</th>
      <th>294</th>
      <th>367</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>modelo</th>
      <td>5.0</td>
      <td>8.0</td>
      <td>10.0</td>
      <td>12.0</td>
      <td>13.0</td>
      <td>15.0</td>
      <td>16.0</td>
      <td>25.0</td>
      <td>29.0</td>
      <td>32.0</td>
      <td>34.0</td>
      <td>36.0</td>
      <td>38.0</td>
    </tr>
    <tr>
      <th>regla_de_aprobacion</th>
      <td>2.0</td>
      <td>6.0</td>
      <td>9.0</td>
      <td>12.0</td>
      <td>14.0</td>
      <td>15.0</td>
      <td>17.0</td>
      <td>25.0</td>
      <td>28.0</td>
      <td>30.0</td>
      <td>35.0</td>
      <td>38.0</td>
      <td>38.0</td>
    </tr>
  </tbody>
</table>
</div>



    Estudiantes empatados en 100 % de aprobación: 351
    Regla de aprobación, con empates: 0.391
    Regla de aprobación, empates ordenados al azar (promedio): 0.409
    Modelo: 0.484


**Lectura.**

**1. La ventaja del modelo está en los primeros lugares de la lista.** En las primeras 5 llamadas, el modelo encuentra 5 desertores y la regla de aprobación 2; en las primeras 10, 8 frente a 6. Desde unas 20 llamadas en adelante, los dos encuentran prácticamente los mismos. Average Precision premia mucho los aciertos al principio, y por eso el modelo gana en ella aunque empate en las llamadas al 5 % y al 10 %.

Una explicación: la regla de aprobación tiene muchos empates (por ejemplo, 23 estudiantes con exactamente 40 % de aprobación) y no sabe a quién poner primero dentro de cada uno. El modelo combina la aprobación con la edad, la vía de ingreso y las demás variables, y ordena mejor a esos estudiantes. Esta ventaja inicial descansa en pocos estudiantes y puede tener algo de azar.

**2. Nota de método sobre los empates.** Average Precision castiga un poco a una lista con empates: no le da el beneficio de ordenarlos al azar. La regla de aprobación tiene 351 estudiantes empatados en 100 %, entre otros. Si sus empates se ordenan al azar, su métrica sube de 0,391 a 0,409. De la ventaja de 0,093 del modelo, cerca de 0,02 se explica por este tratamiento de los empates, y la ventaja ajustada es de +0,075. Lo mismo ocurre en el notebook 5.1 (de 0,40 a cerca de 0,42). No cambia ninguna decisión, pero se reporta en la tesis.

**Implicación práctica.** Si la oficina de bienestar solo puede contactar a muy pocos estudiantes (unos 15 por cada 734), el modelo encuentra más desertores. Con mayor capacidad, el modelo y la regla de aprobación encuentran un número de desertores sin diferencia clara, y el aporte del modelo pasa a ser su porcentaje de riesgo confiable.

## 6. Conclusión

| Pregunta | Resultado en la prueba | Lectura |
| --- | --- | --- |
| ¿Qué proporción de desertores encuentra llamando al 10 % de mayor riesgo? | Recall de 0,641: 25 de 39 con 73 llamadas (intervalo de 0,489 a 0,781); la regla de aprobación, también 25 | Sin diferencia clara con la regla: 0,000 (de −0,111 a +0,100; valor p de 1,000) |
| ¿Y si se llama a más estudiantes (análisis de sensibilidad)? | Al 20 %, 32 de 39 frente a 30 de la regla; al 30 %, 34 frente a 35 | Sin diferencia clara en ningún corte (valores p de 0,660 y 0,595). El 10 % se mantiene como corte de presentación |
| ¿Llaman el modelo y la regla a los mismos estudiantes? | Al 10 %, las listas comparten 54 de 73 estudiantes y 24 de los 25 desertores encontrados; 13 desertores no los encuentra ninguno | Las dos listas comparten la mayor parte de los estudiantes llamados |
| ¿El modelo mantiene su desempeño con estudiantes nuevos? | Average Precision de 0,484 (0,502 en el notebook 5.1) | Sí, sin señales de sobreajuste |
| ¿Supera a la regla de aprobación en Average Precision (decisión 3)? | +0,093 (intervalo de −0,016 a +0,185; valor p de 0,095); +0,075 descontando empates | No alcanza a confirmar; compatible con el paso 5 |
| ¿Dónde está su ventaja? | En los primeros lugares: 5 de 5 frente a 2 de 5 | Útil cuando se puede contactar a muy pocos |
| ¿Aportan las variables financieras? | −0,014 en Average Precision (valor p de 0,526) | No |
| ¿Son creíbles sus porcentajes de riesgo? | 4,9 % predicho frente a 5,3 % real; el 20 % de mayor riesgo concentra el 82 % de los desertores | Sí |
| ¿Cuándo alertar? | Al ingresar, 3 veces mejor que el azar; al cerrar el primer semestre, 9 veces | Al cerrar el primer semestre |

**Mensaje central.** Llamando al 10 % de mayor riesgo, el modelo encuentra el 64 % de los desertores del segundo semestre (25 de 39), sin diferencia clara con la regla de aprobación; tampoco hay diferencia clara al llamar al 20 % o al 30 %. Lo que más anticipa la deserción del segundo semestre es el desempeño del primero, y una regla simple, ordenar por tasa de aprobación, ya captura buena parte de esa señal: las dos listas comparten la mayor parte de los estudiantes llamados. El modelo aporta dos cosas que la regla no da: **porcentajes de riesgo calibrados** para decidir a cuántos estudiantes atender, y, en esta prueba, **más aciertos en los primeros lugares de la lista** (5 de 5 frente a 2 de 5), una ventaja que descansa en pocos estudiantes y que importa cuando la capacidad de atención es muy limitada.

**Siguiente paso:** el paso 7 interpreta el modelo con SHAP y compara su desempeño entre hombres y mujeres, con los modelos guardados en `data/06_models/` y las predicciones de `data/07_model_output/`.

## Referencias

- Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.
- Plan de acción, sección 5.3: `docs/plan_accion_experimento_a.md`.
- Decisiones de diseño, decisión 7: `docs/decisiones_diseno_experimento_a.md`.
- Selección del modelo: notebook 5.1.

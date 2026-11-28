> Exportación sin código del notebook [`notebooks/5-models/experimento_a_uci/5_1_seleccion_modelos.ipynb`](../../notebooks/5-models/experimento_a_uci/5_1_seleccion_modelos.ipynb). Ejecutado el 28 de noviembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# 5.1 Selección de modelos en dos etapas (Experimento A)

**Pregunta central:** ¿qué configuración predice mejor la deserción en el segundo semestre? Se responde solo con el conjunto de entrenamiento. El conjunto de prueba no se usa hasta el notebook 5.2.

**Primera etapa (sin variables financieras):** ¿es mejor entrenar solo con los registros del segundo semestre o con los registros de los dos semestres? Y, con la forma ganadora, ¿regresión logística o Gradient Boosting?

**Segunda etapa:** con la configuración ganadora, ¿cuánto agregan las variables financieras? Además, ¿qué pasa si se quitan las variables de contexto económico?

**Reglas fijadas antes de ejecutar** (plan de acción, sección 5.2):

1. Medición con validación cruzada repetida, estratificada y agrupada por estudiante: 5 grupos y 10 repeticiones.
2. Comparación sobre los mismos estudiantes, grupo por grupo, con intervalo de confianza corregido (Nadeau y Bengio, 2003).
3. Empate entre formas de entrenar: decide la calibración; si también empatan, gana "dos semestres".
4. Las perillas de cada modelo se escogen dentro de los grupos de entrenamiento (validación cruzada anidada).
5. Resultado práctico al señalar al 5 % y al 10 % de estudiantes con mayor riesgo.
6. Los programas con menos de 30 registros se agrupan.
7. Empate entre algoritmos: gana la regresión logística.

**Métrica de selección:** Average Precision (área bajo la curva de Precision y Recall; `average_precision_score` en scikit-learn), medida solo en los registros del segundo semestre.

**Métrica de presentación:** desde la asesoría del 7 de noviembre de 2026, los resultados se presentan primero con el Recall al 10 %: de los desertores del segundo semestre de cada grupo de medición, qué proporción queda entre el 10 % de estudiantes con mayor riesgo. Se reporta con su promedio y su error estándar corregido (Nadeau y Bengio, 2003). Las reglas de decisión se fijaron con Average Precision y se aplican con ella.

**Valores p** (asesoría del 13 de noviembre de 2026; plan de acción, sección 5.8). Cada comparación en pares muestra también su valor p, de la prueba t corregida de Nadeau y Bengio (2003), con la misma distribución y los mismos grados de libertad que el intervalo. Se agregaron después de ejecutar y **no cambian ninguna decisión**: el ganador se eligió con las reglas fijadas antes, y los valores p solo hacen explícito lo que ya decían los intervalos.

## Librerías

    Pandas version: 3.0.6
    scikit-learn version: 1.9.1


## Carga de datos

Se cargan las variables de entrenamiento del notebook 4.2 y el archivo de configuración. Las variables financieras se convierten a números (0 y 1) para que el preprocesador las trate igual que las demás booleanas. Los resultados de este notebook se guardan en `data/07_model_output/`.

    Registros de entrenamiento: (6304, 32)


## Constantes

Las perillas que se prueban en el ajuste anidado:

- **Regresión logística:** la fuerza de la penalización (`C`). Un valor menor penaliza más. La mezcla entre los dos tipos de penalización de la red elástica queda fija en la mitad.
- **Gradient Boosting:** la profundidad de los árboles (2 o 3) y la velocidad de aprendizaje (0,05 o 0,1), con 200 árboles.

Las variables de contexto económico se listan aparte, para la comparación de la segunda etapa.

    7 de ingreso, 4 del primer semestre,
    6 booleanas, 8 categóricas, 3 financieras


## 1. Grupos de medición

Los grupos se arman **por estudiante, no por registro**: los dos registros de un estudiante siempre quedan en el mismo grupo. Así ningún modelo se mide con un estudiante que ya vio al entrenar.

Cada estudiante recibe un estrato: desertó en el primer semestre, desertó en el segundo o no desertó. Los grupos se arman de forma que cada uno tenga más o menos la misma proporción de cada estrato. Esto se repite 10 veces, con un sorteo distinto en cada repetición.

**Estos mismos grupos se usan para todas las configuraciones.** Es lo que permite comparar grupo por grupo (decisión 2): en cada grupo, todas las configuraciones se miden sobre los mismos estudiantes del segundo semestre.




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
      <td>587.0</td>
      <td>31.0</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>587.4</td>
      <td>31.0</td>
    </tr>
    <tr>
      <th>max</th>
      <td>588.0</td>
      <td>31.0</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura.** En las 50 combinaciones de repetición y grupo, cada grupo de medición tiene entre 587 y 588 registros del segundo semestre, con exactamente 31 casos. La estratificación por estudiante reparte los 155 casos del segundo semestre en partes iguales. Así, ningún grupo es "fácil" o "difícil" por tener más o menos casos, aunque sigue habiendo diferencias entre grupos por **cuáles** estudiantes caen en cada uno.

---

## 2. Los competidores

Cada modelo es una **cadena de dos pasos**: primero el preprocesador, que prepara las variables, y luego el algoritmo. La cadena completa se ajusta dentro de cada grupo de entrenamiento, para que el preprocesador nunca vea a los estudiantes con los que se mide.

**El preprocesador** sigue al notebook 4.2, con dos diferencias:

- **Programas pequeños (decisión 6):** el codificador agrupa en una categoría "poco frecuente" los programas con menos de 30 registros.
- **Variables vacías del primer semestre** (en los registros del primer semestre, porque esas variables todavía no existen):
  - *Regresión logística:* no acepta vacíos. Se llenan con cero después de estandarizar, que equivale al promedio. El indicador `es_periodo_2` le dice al modelo que en esos registros el cero no es un dato real.
  - *Gradient Boosting:* maneja los vacíos de forma nativa, así que se dejan como están.

**Ajuste anidado (decisión 4).** Cada algoritmo va dentro de una búsqueda que prueba sus perillas con una validación interna de 3 grupos, armada también por estudiante. Las perillas se califican con Average Precision **solo en los registros del segundo semestre**, porque esa es la pregunta central.

    Competidores listos: ['regresion_logistica', 'aumento_gradiente']


## 3. Motor de evaluación

Para cada configuración y cada uno de los 50 grupos de medición:

1. Se separan los registros de entrenamiento según la forma de entrenar: solo los del segundo semestre, o los de los dos semestres, siempre sin los estudiantes del grupo de medición.
2. Se ajusta el modelo, con su búsqueda interna de perillas.
3. Se mide **solo en los registros del segundo semestre** del grupo de medición:
   - Average Precision (métrica de selección) y ROC AUC (área bajo la curva ROC).
   - Al señalar al 5 % y al 10 % con mayor riesgo: casos encontrados, Precision (de los estudiantes llamados, qué proporción deserta) y Recall (de los desertores, qué proporción se encuentra), según la decisión 5. Si varios estudiantes empatan en riesgo, el empate se rompe al azar con una semilla fija.
4. Se guardan las probabilidades de cada estudiante. Con ellas se calcula la pendiente de calibración de cada repetición.

Las reglas de referencia no se entrenan: solo se miden en los mismos grupos.

    Funciones de evaluación listas


## 4. Reglas de referencia

Las dos referencias del notebook 3.4, medidas en los mismos 50 grupos:

- **Tasa de aprobación como puntaje** (referencia sin variables financieras): se ordena a los estudiantes de menor a mayor tasa de aprobación del primer semestre.
- **Regla H1** (referencia con variables financieras): "aprobó menos de la mitad de sus materias o es deudor". Es una regla de sí o no, así que su puntaje tiene solo dos valores.

    Recall al 10 % (métrica de presentación)
                                exhaustividad_10%  error_estandar
    configuracion                                                
    referencia_regla_h1                     0.401           0.041
    referencia_tasa_aprobacion              0.635           0.038
    





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>area_precision_exhaustividad</th>
      <th>area_roc</th>
      <th>casos_5%</th>
      <th>casos_10%</th>
    </tr>
    <tr>
      <th>configuracion</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>referencia_regla_h1</th>
      <td>0.170</td>
      <td>0.780</td>
      <td>6.1</td>
      <td>12.44</td>
    </tr>
    <tr>
      <th>referencia_tasa_aprobacion</th>
      <td>0.411</td>
      <td>0.879</td>
      <td>13.9</td>
      <td>19.70</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura.**

| Referencia | Recall al 10 % (error estándar) | Average Precision | ROC AUC | Casos al 5 % | Casos al 10 % |
| --- | --- | --- | --- | --- | --- |
| Tasa de aprobación | 0,635 (0,038) | 0,411 | 0,879 | 13,9 de 31 | 19,7 de 31 |
| Regla H1 | 0,401 (0,041) | 0,170 | 0,780 | 6,1 de 31 | 12,4 de 31 |

- La tasa de aprobación da 0,411, coherente con el 0,396 del notebook 3.4 (allí se calculó sin dividir en grupos).
- La regla H1 queda muy por debajo. Al ser de sí o no, señala a cerca del 17 % de los estudiantes con el mismo puntaje. Cuando solo se puede llamar al 5 %, se escoge al azar entre ellos, y por eso encuentra tan pocos casos.

**El modelo sin variables financieras debe superar 0,411 en Average Precision. El modelo con variables financieras debe superar a las dos referencias.**

---

## 5. Primera etapa: forma de entrenar y algoritmo (sin variables financieras)

Se entrenan las cuatro combinaciones de forma de entrenar (solo segundo semestre o dos semestres) y algoritmo (regresión logística o Gradient Boosting), cada una en los 50 grupos de medición.

⏱️ **Esta celda tarda varios minutos.** Los resultados se guardan en `data/07_model_output/`. Si los archivos ya existen, la celda los carga en lugar de volver a entrenar. Para repetir el entrenamiento hay que borrar primero esos archivos.

    Resultados de la primera etapa cargados desde data/07_model_output
    Recall al 10 % (métrica de presentación)
                                                exhaustividad_10%  error_estandar
    configuracion                                                                
    ambos_semestres__aumento_gradiente                      0.670           0.031
    ambos_semestres__regresion_logistica                    0.642           0.031
    solo_segundo_semestre__aumento_gradiente                0.643           0.030
    solo_segundo_semestre__regresion_logistica              0.650           0.035
    





<div>
<table border="1" class="dataframe">
  <thead>
    <tr>
      <th></th>
      <th colspan="2" halign="left">area_precision_exhaustividad</th>
      <th colspan="2" halign="left">area_roc</th>
      <th colspan="2" halign="left">casos_5%</th>
      <th colspan="2" halign="left">casos_10%</th>
    </tr>
    <tr>
      <th></th>
      <th>mean</th>
      <th>std</th>
      <th>mean</th>
      <th>std</th>
      <th>mean</th>
      <th>std</th>
      <th>mean</th>
      <th>std</th>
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
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>ambos_semestres__aumento_gradiente</th>
      <td>0.502</td>
      <td>0.078</td>
      <td>0.907</td>
      <td>0.021</td>
      <td>14.68</td>
      <td>2.104</td>
      <td>20.76</td>
      <td>1.825</td>
    </tr>
    <tr>
      <th>ambos_semestres__regresion_logistica</th>
      <td>0.447</td>
      <td>0.076</td>
      <td>0.901</td>
      <td>0.025</td>
      <td>13.70</td>
      <td>2.297</td>
      <td>19.90</td>
      <td>1.876</td>
    </tr>
    <tr>
      <th>solo_segundo_semestre__aumento_gradiente</th>
      <td>0.493</td>
      <td>0.081</td>
      <td>0.902</td>
      <td>0.023</td>
      <td>14.38</td>
      <td>2.165</td>
      <td>19.92</td>
      <td>1.816</td>
    </tr>
    <tr>
      <th>solo_segundo_semestre__regresion_logistica</th>
      <td>0.471</td>
      <td>0.081</td>
      <td>0.907</td>
      <td>0.026</td>
      <td>14.28</td>
      <td>2.176</td>
      <td>20.16</td>
      <td>2.103</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura de la celda 17.**

| Combinación | Recall al 10 % (error estándar) | Average Precision | ROC AUC | Casos al 5 % | Casos al 10 % |
| --- | --- | --- | --- | --- | --- |
| Dos semestres, Gradient Boosting | 0,670 (0,031) | **0,502** | 0,907 | 14,7 de 31 | 20,8 de 31 |
| Solo segundo semestre, Gradient Boosting | 0,643 (0,030) | 0,493 | 0,902 | 14,4 | 19,9 |
| Solo segundo semestre, regresión logística | 0,650 (0,035) | 0,471 | 0,907 | 14,3 | 20,2 |
| Dos semestres, regresión logística | 0,642 (0,031) | 0,447 | 0,901 | 13,7 | 19,9 |
| *Referencia: tasa de aprobación* | *0,635 (0,038)* | *0,411* | *0,879* | *13,9* | *19,7* |

- En Recall al 10 %, las cuatro combinaciones quedan entre 0,642 y 0,670, a menos de un error estándar entre sí (cerca de 0,03); la tasa de aprobación sola, 0,635.
- Las cuatro combinaciones superan en promedio a la tasa de aprobación sola.
- La variación entre grupos es grande (desviación de cerca de 0,08), igual a la que anticipó la prueba exploratoria. Por eso las decisiones se toman con la comparación en pares y no con estos promedios.
- Con la regresión logística, entrenar con los dos semestres empeora el resultado (0,447 frente a 0,471). Con el Gradient Boosting pasa lo contrario, aunque por poco. Una explicación posible: el Gradient Boosting maneja de forma nativa las variables vacías del primer semestre y aprende relaciones distintas según el periodo, mientras que la regresión logística llena esos vacíos con cero y aplica un mismo efecto lineal a los dos periodos.

---

### Herramientas de comparación y calibración

- **Comparación en pares (decisión 2):** en cada uno de los 50 grupos se resta la métrica de una configuración menos la de otra. Se reporta la diferencia promedio, su intervalo de confianza del 95 % y el porcentaje de grupos en que gana la primera. El intervalo usa la corrección de Nadeau y Bengio (2003): como los grupos repetidos comparten estudiantes, un intervalo calculado de forma ingenua saldría demasiado estrecho. Junto al intervalo se muestra el valor p de la misma prueba t corregida (plan de acción, sección 5.8): p < 0,05 si y solo si el intervalo excluye el cero. Se muestra con 3 decimales, y como "< 0,001" cuando es menor.
- **Pendiente de calibración:** mide si las probabilidades son realistas. Un valor de 1 es ideal; menor que 1 indica probabilidades exageradas. Se calcula una vez por repetición, con todos los registros del segundo semestre (cada estudiante aparece una vez por repetición).




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>mean</th>
      <th>min</th>
      <th>max</th>
    </tr>
    <tr>
      <th>configuracion</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>ambos_semestres__aumento_gradiente</th>
      <td>0.982</td>
      <td>0.931</td>
      <td>1.023</td>
    </tr>
    <tr>
      <th>ambos_semestres__regresion_logistica</th>
      <td>0.903</td>
      <td>0.854</td>
      <td>0.959</td>
    </tr>
    <tr>
      <th>solo_segundo_semestre__aumento_gradiente</th>
      <td>0.962</td>
      <td>0.900</td>
      <td>1.021</td>
    </tr>
    <tr>
      <th>solo_segundo_semestre__regresion_logistica</th>
      <td>0.998</td>
      <td>0.952</td>
      <td>1.071</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura de la celda 19.** Las cuatro combinaciones tienen una pendiente de calibración promedio de 0,9 o más, la meta del plan:

- Gradient Boosting: 0,982 con dos semestres y 0,962 con solo el segundo.
- Regresión logística: 0,998 con solo el segundo semestre y 0,903 con dos semestres. Esta última queda al límite, y en algunas repeticiones baja hasta 0,854: sus probabilidades tienden a exagerar.

---

### Aplicación de las reglas de decisión

Las reglas se aplican **tal como se fijaron** en la sección 5.2 del plan de acción, sin ajustes después de ver los resultados:

1. **Forma de entrenar (decisión 3):** se toma la mejor combinación por Average Precision y se compara en pares con la otra forma de entrenar, usando el mismo algoritmo. Si hay empate, decide la calibración; si también empatan, gana "dos semestres".
2. **Algoritmo (decisión 7):** con la forma ganadora, se compara en pares el Gradient Boosting con la regresión logística. Si hay empate, gana la regresión logística.

    Mejor combinación: ambos_semestres__aumento_gradiente
    Average Precision, ambos_semestres__aumento_gradiente menos solo_segundo_semestre__aumento_gradiente:
      diferencia +0.008, intervalo del 95 % [-0.036; +0.053], gana en el 56 % de los grupos, valor p 0.706
    Distancia a 1 de la pendiente, solo_segundo_semestre__aumento_gradiente menos ambos_semestres__aumento_gradiente:
      diferencia +0.016, intervalo del 95 % [-0.028; +0.061], gana en el 60 % de los grupos, valor p 0.431
    Gradient Boosting menos regresión logística (ambos_semestres):
      diferencia +0.054, intervalo del 95 % [+0.005; +0.103], gana en el 86 % de los grupos, valor p 0.031
    
    Forma de entrenar ganadora: ambos_semestres (empate en métrica y en calibración)
    Algoritmo ganador: aumento_gradiente (el aumento de gradiente es claramente mejor)


**Lectura: aplicación de las reglas.**

**Forma de entrenar (decisión 3).**

1. La mejor combinación es dos semestres con Gradient Boosting (0,502).
2. Frente a solo el segundo semestre con el mismo algoritmo, la diferencia es +0,008, con intervalo de −0,036 a +0,053 (valor p de 0,706), y gana en el 56 % de los grupos. **Empate.**
3. Desempate por calibración: la diferencia en la distancia a 1 es +0,016, con intervalo de −0,028 a +0,061 (valor p de 0,431). **Empate otra vez.**
4. Por la regla fijada, **gana dos semestres**.

**Algoritmo (decisión 7).** Con dos semestres, el Gradient Boosting supera a la regresión logística por +0,054, con intervalo de +0,005 a +0,103 (valor p de 0,031), y gana en el 86 % de los grupos. **Gana el Gradient Boosting.** El límite inferior está muy cerca de cero: la ventaja es real pero ajustada.

**Cómo se reporta.**

- Entrenar con los dos semestres **no demostró ser mejor** que entrenar solo con el segundo: se escogió por la regla de desempate, respaldada por el notebook 3.4, donde las variables de ingreso actúan igual en ambos semestres.
- La configuración que pasa a la segunda etapa es **dos semestres con Gradient Boosting**.
- Los valores p se agregaron después (sección 5.8 del plan) y no cambian estas decisiones: las reglas se aplicaron con los intervalos, y los valores p solo hacen explícito lo que ya decían.

---

## 6. Segunda etapa: variables financieras y contexto económico

Con la configuración ganadora (dos semestres, Gradient Boosting) se entrenan dos variantes:

- **Con variables financieras** (escenario B): se agregan "deudor", "matrícula al día" y "becado".
- **Sin variables de contexto económico:** se quitan desempleo, inflación y producto interno bruto (notebook 3.4, sección 8).

Luego se comparan en pares las configuraciones finales con las referencias y entre sí.

⏱️ Esta celda tarda unos minutos. Sus resultados también se guardan en `data/07_model_output/`.

    Resultados de la segunda etapa cargados desde data/07_model_output





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>diferencia</th>
      <th>limite_inferior</th>
      <th>limite_superior</th>
      <th>gana_en_%</th>
      <th>valor_p</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Escenario A frente a la tasa de aprobación</th>
      <td>0.091</td>
      <td>0.031</td>
      <td>0.151</td>
      <td>92.0</td>
      <td>0.004</td>
    </tr>
    <tr>
      <th>Escenario B frente a la tasa de aprobación</th>
      <td>0.094</td>
      <td>0.036</td>
      <td>0.152</td>
      <td>96.0</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>Escenario B frente a la regla H1</th>
      <td>0.335</td>
      <td>0.262</td>
      <td>0.409</td>
      <td>100.0</td>
      <td>&lt; 0.001</td>
    </tr>
    <tr>
      <th>Aporte de las variables financieras (B menos A)</th>
      <td>0.003</td>
      <td>-0.026</td>
      <td>0.033</td>
      <td>58.0</td>
      <td>0.833</td>
    </tr>
    <tr>
      <th>Sin contexto económico menos con él</th>
      <td>0.005</td>
      <td>-0.013</td>
      <td>0.023</td>
      <td>62.0</td>
      <td>0.611</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura.**

| Comparación | Diferencia en Average Precision | Intervalo del 95 % | Valor p | Gana en | Conclusión |
| --- | --- | --- | --- | --- | --- |
| Escenario A frente a la tasa de aprobación | +0,091 | +0,031 a +0,151 | 0,004 | 92 % de los grupos | **El modelo supera a la referencia** |
| Escenario B frente a la tasa de aprobación | +0,094 | +0,036 a +0,152 | 0,002 | 96 % | **Supera a la referencia** |
| Escenario B frente a la regla H1 | +0,335 | +0,262 a +0,409 | < 0,001 | 100 % | **Supera ampliamente a la referencia** |
| Aporte de las variables financieras | +0,003 | −0,026 a +0,033 | 0,833 | 58 % | **Sin aporte claro** |
| Sin contexto económico frente a con él | +0,005 | −0,013 a +0,023 | 0,611 | 62 % | **Sin diferencia clara** |

**1. El modelo supera a la tasa de aprobación sola.** La mejora es de 0,09, y el intervalo no incluye el cero (valor p de 0,004). La exploración de ayer, sin ajuste anidado, había anticipado 0,05.

**2. Las variables financieras no agregan nada a la predicción del segundo semestre.** Esto es así aunque por sí solas son fuertes (en el notebook 3.4, "matrícula al día" era la categórica más fuerte). La información que llevan ya está contenida en el desempeño académico del primer semestre. Consecuencia para la tesis: la duda sobre si son una fuga de información **deja de afectar el resultado central**, porque con o sin ellas el desempeño no muestra diferencia clara.

**3. Quitar las variables de contexto económico no cambia el resultado.** No hay una regla fijada que pida quitarlas, así que la configuración del escenario A se mantiene tal como se definió. Se reporta que no aportan ni perjudican.

    Recall al 10 %, escenario A menos tasa de aprobación (descriptiva):
      diferencia +0.034, intervalo del 95 % [-0.033; +0.101], gana en el 68 % de los grupos, valor p 0.311
      empata en el 16 % de los grupos
    





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>exhaustividad_10%</th>
      <th>error_estandar</th>
      <th>casos_10%</th>
      <th>precision_10%</th>
      <th>area_precision_exhaustividad</th>
      <th>area_roc</th>
      <th>casos_5%</th>
      <th>precision_5%</th>
      <th>pendiente_calibracion</th>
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
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>ambos_semestres__aumento_gradiente__sin_contexto_economico</th>
      <td>0.668</td>
      <td>0.032</td>
      <td>20.70</td>
      <td>0.351</td>
      <td>0.506</td>
      <td>0.908</td>
      <td>14.62</td>
      <td>0.504</td>
      <td>0.991</td>
    </tr>
    <tr>
      <th>ambos_semestres__aumento_gradiente__con_financieras</th>
      <td>0.692</td>
      <td>0.032</td>
      <td>21.46</td>
      <td>0.364</td>
      <td>0.505</td>
      <td>0.915</td>
      <td>14.86</td>
      <td>0.512</td>
      <td>0.987</td>
    </tr>
    <tr>
      <th>ambos_semestres__aumento_gradiente</th>
      <td>0.670</td>
      <td>0.031</td>
      <td>20.76</td>
      <td>0.352</td>
      <td>0.502</td>
      <td>0.907</td>
      <td>14.68</td>
      <td>0.506</td>
      <td>0.982</td>
    </tr>
    <tr>
      <th>solo_segundo_semestre__aumento_gradiente</th>
      <td>0.643</td>
      <td>0.030</td>
      <td>19.92</td>
      <td>0.338</td>
      <td>0.493</td>
      <td>0.902</td>
      <td>14.38</td>
      <td>0.496</td>
      <td>0.962</td>
    </tr>
    <tr>
      <th>solo_segundo_semestre__regresion_logistica</th>
      <td>0.650</td>
      <td>0.035</td>
      <td>20.16</td>
      <td>0.342</td>
      <td>0.471</td>
      <td>0.907</td>
      <td>14.28</td>
      <td>0.492</td>
      <td>0.998</td>
    </tr>
    <tr>
      <th>ambos_semestres__regresion_logistica</th>
      <td>0.642</td>
      <td>0.031</td>
      <td>19.90</td>
      <td>0.337</td>
      <td>0.447</td>
      <td>0.901</td>
      <td>13.70</td>
      <td>0.472</td>
      <td>0.903</td>
    </tr>
    <tr>
      <th>referencia_tasa_aprobacion</th>
      <td>0.635</td>
      <td>0.038</td>
      <td>19.70</td>
      <td>0.334</td>
      <td>0.411</td>
      <td>0.879</td>
      <td>13.90</td>
      <td>0.479</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>referencia_regla_h1</th>
      <td>0.401</td>
      <td>0.041</td>
      <td>12.44</td>
      <td>0.211</td>
      <td>0.170</td>
      <td>0.780</td>
      <td>6.10</td>
      <td>0.210</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura: resultado práctico (decisión 5) y calibración.**

Cada grupo de medición tiene unos 587 estudiantes del segundo semestre y 31 casos.

| Configuración | Recall al 10 % (error estándar) | Casos al 10 % (59 llamadas) | Precision al 10 % | Casos al 5 % (29 llamadas) | Precision al 5 % | Pendiente de calibración |
| --- | --- | --- | --- | --- | --- | --- |
| Escenario A: dos semestres, Gradient Boosting | 0,670 (0,031) | 20,8 | 0,352 | 14,7 | 0,506 | 0,982 |
| Escenario B: con variables financieras | 0,692 (0,032) | 21,5 | 0,364 | 14,9 | 0,512 | 0,987 |
| Referencia: tasa de aprobación | 0,635 (0,038) | 19,7 | 0,334 | 13,9 | 0,479 | — |
| Referencia: regla H1 | 0,401 (0,041) | 12,4 | 0,211 | 6,1 | 0,210 | — |

**Recall al 10 %.** Llamando al 10 % de cada grupo (59 de unos 587 estudiantes), el escenario A encuentra en promedio el 67,0 % de los desertores (error estándar 0,031), y la tasa de aprobación sola, el 63,5 % (0,038). Comparada grupo por grupo, la diferencia es de +0,034, con intervalo de −0,033 a +0,101 y valor p de 0,311: **no es clara**. El modelo gana en el 68 % de los grupos y empata en el 16 %. Es una comparación descriptiva: la regla fijada antes de ejecutar usa Average Precision.

**En términos de llamadas.** Llevado a los 2.937 estudiantes del segundo semestre de entrenamiento, que son 5 grupos:

- Llamando a 294 (el 10 %), el modelo encuentra unos **104 desertores** y la tasa de aprobación sola, unos 99.
- Llamando a 147 (el 5 %), el modelo encuentra unos **73** y la tasa sola, unos 70.

Es decir, como estimación puntual, **3 a 5 desertores más** con la misma cantidad de llamadas. La mejora es modesta: en Recall al 10 % no es clara, aunque en Average Precision, que mide el orden de toda la lista, sí lo es (+0,09). Coincide con lo anticipado: el desempeño del primer semestre concentra casi toda la señal.

**Calibración.** Todas las configuraciones finales quedan entre 0,98 y 0,99, por encima de la meta de 0,9. Cuando el modelo dice "30 % de riesgo", ese número es realista.

**Control de los valores p (plan de acción, sección 5.8).** Cada comparación en pares de este notebook muestra su valor p: el de la prueba t corregida de Nadeau y Bengio (2003), con la misma t de Student y los mismos grados de libertad que el intervalo. Por eso "p < 0,05" debe coincidir con "el intervalo excluye el cero"; la celda siguiente lo revisa en las nueve comparaciones. **Los valores p no cambian ninguna decisión de este notebook:** el ganador se eligió con las reglas fijadas antes de ejecutar, y los valores p solo hacen explícito lo que ya decían los intervalos.

    Valor p e intervalo coinciden en 9 de 9 comparaciones
    No coinciden: ninguna
                                                                                                                            limite_inferior  limite_superior  valor_p  excluye_cero  p_menor_0_05  coinciden
    Average Precision, ambos_semestres__aumento_gradiente menos solo_segundo_semestre__aumento_gradiente                             -0.036            0.053    0.706         False         False       True
    Distancia a 1 de la pendiente, solo_segundo_semestre__aumento_gradiente menos ambos_semestres__aumento_gradiente                 -0.028            0.061    0.431         False         False       True
    Average Precision, ambos_semestres__aumento_gradiente menos ambos_semestres__regresion_logistica                                  0.005            0.103    0.031          True          True       True
    Average Precision, ambos_semestres__aumento_gradiente menos referencia_tasa_aprobacion                                            0.031            0.151    0.004          True          True       True
    Average Precision, ambos_semestres__aumento_gradiente__con_financieras menos referencia_tasa_aprobacion                           0.036            0.152    0.002          True          True       True
    Average Precision, ambos_semestres__aumento_gradiente__con_financieras menos referencia_regla_h1                                  0.262            0.409  < 0.001          True          True       True
    Average Precision, ambos_semestres__aumento_gradiente__con_financieras menos ambos_semestres__aumento_gradiente                  -0.026            0.033    0.833         False         False       True
    Average Precision, ambos_semestres__aumento_gradiente__sin_contexto_economico menos ambos_semestres__aumento_gradiente           -0.013            0.023    0.611         False         False       True
    Recall al 10 %, ambos_semestres__aumento_gradiente menos referencia_tasa_aprobacion                                              -0.033            0.101    0.311         False         False       True





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>mean</th>
      <th>std</th>
    </tr>
    <tr>
      <th>fraccion_entrenamiento</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0.25</th>
      <td>0.413</td>
      <td>0.059</td>
    </tr>
    <tr>
      <th>0.50</th>
      <td>0.480</td>
      <td>0.060</td>
    </tr>
    <tr>
      <th>0.75</th>
      <td>0.482</td>
      <td>0.082</td>
    </tr>
    <tr>
      <th>1.00</th>
      <td>0.495</td>
      <td>0.053</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura: curva de aprendizaje.** La curva responde: ¿mejoraría el modelo con más estudiantes? Se entrena el escenario A con el 25 %, 50 %, 75 % y 100 % de los estudiantes de entrenamiento, en los 5 grupos de la primera repetición.

| Fracción de estudiantes | Average Precision |
| --- | --- |
| 25 % | 0,413 |
| 50 % | 0,480 |
| 75 % | 0,482 |
| 100 % | 0,495 |

El modelo mejora mucho entre el 25 % y el 50 %, y después crece despacio. Con los datos disponibles ya está cerca de su techo: más estudiantes ayudarían poco. Es una sola repetición, así que la curva tiene ruido (desviación de cerca de 0,06), pero la forma es clara.

    {
      "forma_de_entrenar": "ambos_semestres",
      "algoritmo": "aumento_gradiente",
      "razon_forma": "empate en métrica y en calibración",
      "razon_algoritmo": "el aumento de gradiente es claramente mejor",
      "perillas_mas_frecuentes": {
        "escenario_A": {
          "modelo__learning_rate": 0.1,
          "modelo__max_depth": 2.0
        },
        "escenario_B": {
          "modelo__learning_rate": 0.1,
          "modelo__max_depth": 2.0
        }
      },
      "variables_escenario_A": {
        "numericas_ingreso": [
          "Age at enrollment",
          "Admission grade",
          "Previous qualification (grade)",
          "Application order",
          "Unemployment rate",
          "Inflation rate",
          "GDP"
        ],
        "booleanas": [
          "Displaced",
          "es_hombre",
          "nota_previa_posible_relleno",
          "es_periodo_2",
          "sin_evaluaciones_1er_sem",
          "tiene_materias_homologadas_1er_sem"
        ]
      },
      "variables_escenario_B": {
        "numericas_ingreso": [
          "Age at enrollment",
          "Admission grade",
          "Previous qualification (grade)",
          "Application order",
          "Unemployment rate",
          "Inflation rate",
          "GDP"
        ],
        "booleanas": [
          "Displaced",
          "es_hombre",
          "nota_previa_posible_relleno",
          "es_periodo_2",
          "sin_evaluaciones_1er_sem",
          "tiene_materias_homologadas_1er_sem",
          "Debtor",
          "Tuition fees up to date",
          "Scholarship holder"
        ]
      }
    }


## 7. Conclusión

**Configuración que pasa al notebook 5.2** (guardada en `data/07_model_output/uci_configuracion_ganadora.json`):

- **Forma de entrenar:** los dos semestres, elegida por la regla de desempate y no por una diferencia demostrada.
- **Algoritmo:** Gradient Boosting, claramente mejor que la regresión logística con esta forma de entrenar (valor p de 0,031).
- **Perillas más frecuentes en el ajuste anidado:** profundidad 2 y velocidad de aprendizaje 0,1, en ambos escenarios.
- **Dos escenarios:** A sin variables financieras y B con ellas, evaluados ambos en el conjunto de prueba, como se acordó.

**Hallazgos principales:**

1. **Recall al 10 %:** llamando al 10 % de mayor riesgo, el modelo encuentra en promedio el 67 % de los desertores de cada grupo (error estándar 0,031), frente al 63,5 % de la tasa de aprobación sola (0,038). La diferencia no es clara: +0,034, con intervalo de −0,033 a +0,101 y valor p de 0,311. Como estimación puntual, son unos 5 desertores más por cada 294 llamadas.
2. En Average Precision, la métrica de selección, el modelo supera a la tasa de aprobación sola (+0,09, con valor p de 0,004, ganando en el 92 % de los grupos).
3. Las variables financieras no aportan a la predicción del segundo semestre (+0,003, valor p de 0,833, sin diferencia clara).
4. Las variables de contexto económico tampoco cambian el resultado.
5. Las probabilidades del modelo son realistas: pendiente de calibración de 0,98.
6. Con los datos disponibles, el modelo está cerca de su techo de aprendizaje.

**Valores p.** Se agregaron después de ejecutar (sección 5.8 del plan) y no cambian ninguna decisión de este notebook: el ganador se eligió con las reglas fijadas antes, y los valores p solo hacen explícito lo que ya decían los intervalos. En las nueve comparaciones, "p < 0,05" coincide con "el intervalo excluye el cero".

**Siguiente paso: notebook 5.2.** Se entrena la configuración ganadora con todo el conjunto de entrenamiento y se evalúa **una sola vez** en el conjunto de prueba, que tiene 39 casos del segundo semestre, con intervalos de confianza.

## Referencias

- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281.
- Riley, R. D., et al. (2020). Calculating the sample size required for developing a clinical prediction model. *BMJ, 368*, m441.
- Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics, 7*, 91.
- Plan de acción, sección 5.2: `docs/plan_accion_experimento_a.md`.
- Decisiones de diseño: `docs/decisiones_diseno_experimento_a.md`.

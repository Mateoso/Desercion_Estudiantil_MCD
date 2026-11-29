> Exportación sin código del notebook [`notebooks/6-interpretation/experimento_a_uci/6_1_interpretacion.ipynb`](../../notebooks/6-interpretation/experimento_a_uci/6_1_interpretacion.ipynb). Ejecutado el 28 de noviembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# 6.1 Interpretación del modelo y equidad

**Objetivo.** Explicar qué aprendió el modelo final del Experimento A (Gradient Boosting sin balanceo y sin variables financieras) y revisar si es justo entre hombres y mujeres, sin cambiarlo.

**Reglas fijadas antes de interpretar:** sección 5.4 del plan de acción (`docs/plan_accion_experimento_a.md`), del 27 de octubre de 2026, con su actualización del 2 de noviembre.

| Tema | Qué se hace |
| --- | --- |
| Herramienta | SHAP: reparte el puntaje de riesgo de cada estudiante entre sus variables, como dividir una cuenta según lo que consumió cada uno (Lundberg y Lee, 2017) |
| Qué se explica | El modelo sin variables financieras, completo; el modelo con ellas, solo para comparar la importancia. Los 842 estudiantes de prueba (1.576 registros), por semestre |
| Lógica del modelo | Importancia y dirección de cada variable, contrastadas con 9 expectativas escritas antes de mirar |
| Equidad | Desempeño por sexo con las predicciones de la validación cruzada del paso 5 (principal) y del conjunto de prueba (complemento) |
| Casos | 8 estudiantes del segundo semestre elegidos con una regla fija |
| Hallazgos incómodos | Se reportan y se discuten; el modelo no se cambia |

SHAP explica al modelo, no las causas de la deserción.

**Entradas:** `data/04_feature/uci_features_test.parquet`, `data/06_models/uci_modelo_escenario_{A,B}.joblib` y `data/07_model_output/uci_prueba_predicciones.parquet`.
**Salidas:** `data/07_model_output/uci_shap_prueba_{sin_financieras,con_financieras}.parquet`.

## 1. Librerías

    Pandas version: 3.0.6
    scikit-learn version: 1.9.1
    shap version: 0.54.1


## 2. Datos y modelos

Los dos modelos finales guardados en el notebook 5.2 y el conjunto de prueba.

    Prueba: (1576, 32)
             registros  desertores
    periodo                       
    1              842         108
    2              734          39


## 3. Verificación de los modelos

Antes de explicar, se comprueba que los modelos cargados reproducen exactamente las predicciones del notebook 5.2. Si no, la celda se detiene.

    Modelo sin_financieras: reproduce las predicciones del notebook 5.2 (diferencia 0.0e+00)
      Perillas: {'learning_rate': 0.05, 'max_depth': 2, 'max_iter': 200}
    Modelo con_financieras: reproduce las predicciones del notebook 5.2 (diferencia 0.0e+00)
      Perillas: {'learning_rate': 0.1, 'max_depth': 2, 'max_iter': 200}


## 4. Piezas SHAP por estudiante

Para cada estudiante, SHAP reparte su **puntaje** de riesgo (la escala interna del modelo, antes de convertirla en porcentaje) en una pieza por variable. Se usa esa escala porque ahí las piezas suman exactamente: puntaje base más la suma de las piezas igual al puntaje del estudiante. La celda lo verifica. Los valores están en log-odds (logaritmo de las chances), la escala de `decision_function`, y el explainer (`TreeExplainer`) usa su modo por defecto, sin datos de fondo.

Las columnas que el preprocesador crea para cada categoría (por ejemplo, una por programa) se suman en su variable original. Así cada variable tiene una sola pieza.

    Suma de piezas igual al puntaje (diferencia máxima 8.4e-15)


    Suma de piezas igual al puntaje (diferencia máxima 8.9e-15)
    sin_financieras: 1576 registros, 24 variables originales
    con_financieras: 1576 registros, 27 variables originales


## 5. Importancia por semestre

La importancia de una variable es el tamaño promedio de su pieza, sin importar si sube o baja el riesgo. Se calcula por separado al ingresar (periodo 1) y al cerrar el primer semestre (periodo 2).

**Pieza de diseño.** En el periodo 1, las variables del primer semestre están vacías porque las notas todavía no existen: su pieza mide eso, no el desempeño del estudiante. Esas piezas, junto con la de la columna que indica el momento, se suman en una sola **pieza de diseño** que se informa aparte y queda fuera del ranking (actualización del 2 de noviembre en la sección 5.4 del plan). En el periodo 1, las variables del primer semestre aparecen vacías en la tabla.

    Pieza de diseño al ingresar: 0.845 (fuera del ranking)
    Pieza de diseño al cerrar el primer semestre: 0.000 (fuera del ranking)





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>importancia al ingresar</th>
      <th>% al ingresar</th>
      <th>importancia al cerrar el primer semestre</th>
      <th>% al cerrar el primer semestre</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>tasa_aprobacion_1er_sem</th>
      <td>NaN</td>
      <td>NaN</td>
      <td>1.320</td>
      <td>47.036</td>
    </tr>
    <tr>
      <th>Curricular units 1st sem (evaluations)</th>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.223</td>
      <td>7.944</td>
    </tr>
    <tr>
      <th>Age at enrollment</th>
      <td>0.281</td>
      <td>27.077</td>
      <td>0.166</td>
      <td>5.930</td>
    </tr>
    <tr>
      <th>Curricular units 1st sem (grade)</th>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.150</td>
      <td>5.357</td>
    </tr>
    <tr>
      <th>Curricular units 1st sem (enrolled)</th>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.150</td>
      <td>5.346</td>
    </tr>
    <tr>
      <th>es_hombre</th>
      <td>0.193</td>
      <td>18.650</td>
      <td>0.147</td>
      <td>5.232</td>
    </tr>
    <tr>
      <th>tiene_materias_homologadas_1er_sem</th>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.077</td>
      <td>2.759</td>
    </tr>
    <tr>
      <th>Admission grade</th>
      <td>0.068</td>
      <td>6.603</td>
      <td>0.077</td>
      <td>2.758</td>
    </tr>
    <tr>
      <th>Application order</th>
      <td>0.075</td>
      <td>7.264</td>
      <td>0.076</td>
      <td>2.699</td>
    </tr>
    <tr>
      <th>Course</th>
      <td>0.076</td>
      <td>7.296</td>
      <td>0.062</td>
      <td>2.216</td>
    </tr>
    <tr>
      <th>ocupacion_padre</th>
      <td>0.028</td>
      <td>2.749</td>
      <td>0.058</td>
      <td>2.077</td>
    </tr>
    <tr>
      <th>via_ingreso</th>
      <td>0.082</td>
      <td>7.914</td>
      <td>0.051</td>
      <td>1.810</td>
    </tr>
    <tr>
      <th>nota_previa_posible_relleno</th>
      <td>0.056</td>
      <td>5.362</td>
      <td>0.043</td>
      <td>1.530</td>
    </tr>
    <tr>
      <th>nivel_educativo_madre</th>
      <td>0.019</td>
      <td>1.869</td>
      <td>0.040</td>
      <td>1.421</td>
    </tr>
    <tr>
      <th>ocupacion_madre</th>
      <td>0.049</td>
      <td>4.684</td>
      <td>0.037</td>
      <td>1.326</td>
    </tr>
    <tr>
      <th>Inflation rate</th>
      <td>0.019</td>
      <td>1.857</td>
      <td>0.027</td>
      <td>0.980</td>
    </tr>
    <tr>
      <th>Displaced</th>
      <td>0.025</td>
      <td>2.385</td>
      <td>0.024</td>
      <td>0.864</td>
    </tr>
    <tr>
      <th>Previous qualification (grade)</th>
      <td>0.018</td>
      <td>1.737</td>
      <td>0.018</td>
      <td>0.649</td>
    </tr>
    <tr>
      <th>Unemployment rate</th>
      <td>0.008</td>
      <td>0.755</td>
      <td>0.018</td>
      <td>0.626</td>
    </tr>
    <tr>
      <th>nivel_educativo_padre</th>
      <td>0.016</td>
      <td>1.506</td>
      <td>0.015</td>
      <td>0.534</td>
    </tr>
    <tr>
      <th>formacion_previa_nivel</th>
      <td>0.015</td>
      <td>1.439</td>
      <td>0.013</td>
      <td>0.452</td>
    </tr>
    <tr>
      <th>GDP</th>
      <td>0.004</td>
      <td>0.341</td>
      <td>0.007</td>
      <td>0.234</td>
    </tr>
    <tr>
      <th>estado_civil</th>
      <td>0.005</td>
      <td>0.511</td>
      <td>0.005</td>
      <td>0.173</td>
    </tr>
    <tr>
      <th>sin_evaluaciones_1er_sem</th>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.001</td>
      <td>0.049</td>
    </tr>
  </tbody>
</table>
</div>



## 6. Dirección de cada variable

La importancia dice cuánto mueve una variable el riesgo; la dirección dice hacia dónde.

- **Variables numéricas:** correlación de Spearman entre el valor de la variable y su pieza, en cada momento. Positiva: a más valor, más riesgo. Negativa: a más valor, menos riesgo. Mide si la relación va en un mismo sentido, aunque no sea en línea recta.
- **Variables de sí o no:** pieza promedio de los estudiantes que tienen la característica frente a los que no. Si la pieza es mayor con la característica, la característica sube el riesgo.

Las variables del primer semestre solo se leen al cerrar el primer semestre, porque al ingresar no existen.

    Variables numéricas: correlación entre el valor y su pieza
                                  variable                      momento  correlacion_valor_pieza                   lectura
                         Age at enrollment                  al ingresar                    0.925   a más valor, más riesgo
                           Admission grade                  al ingresar                   -0.764 a más valor, menos riesgo
            Previous qualification (grade)                  al ingresar                   -0.037 a más valor, menos riesgo
                         Application order                  al ingresar                    0.798   a más valor, más riesgo
                         Unemployment rate                  al ingresar                    0.807   a más valor, más riesgo
                            Inflation rate                  al ingresar                    0.840   a más valor, más riesgo
                                       GDP                  al ingresar                   -0.539 a más valor, menos riesgo
                         Age at enrollment al cerrar el primer semestre                    0.875   a más valor, más riesgo
                           Admission grade al cerrar el primer semestre                   -0.545 a más valor, menos riesgo
            Previous qualification (grade) al cerrar el primer semestre                   -0.073 a más valor, menos riesgo
                         Application order al cerrar el primer semestre                    0.810   a más valor, más riesgo
                         Unemployment rate al cerrar el primer semestre                    0.573   a más valor, más riesgo
                            Inflation rate al cerrar el primer semestre                    0.798   a más valor, más riesgo
                                       GDP al cerrar el primer semestre                   -0.055 a más valor, menos riesgo
       Curricular units 1st sem (enrolled) al cerrar el primer semestre                    0.032   a más valor, más riesgo
    Curricular units 1st sem (evaluations) al cerrar el primer semestre                   -0.918 a más valor, menos riesgo
          Curricular units 1st sem (grade) al cerrar el primer semestre                   -0.428 a más valor, menos riesgo
                   tasa_aprobacion_1er_sem al cerrar el primer semestre                   -0.908 a más valor, menos riesgo 
    
    Variables de sí o no: pieza promedio con y sin la característica
                              variable                      momento  registros_con_1  pieza_promedio_si  pieza_promedio_no        lectura
                             Displaced                  al ingresar              442             -0.015              0.035 baja el riesgo
                             es_hombre                  al ingresar              304              0.286             -0.141 sube el riesgo
           nota_previa_posible_relleno                  al ingresar               89              0.252             -0.032 sube el riesgo
                             Displaced al cerrar el primer semestre              403             -0.016              0.035 baja el riesgo
                             es_hombre al cerrar el primer semestre              236              0.224             -0.110 sube el riesgo
           nota_previa_posible_relleno al cerrar el primer semestre               64              0.207             -0.027 sube el riesgo
              sin_evaluaciones_1er_sem al cerrar el primer semestre               50              0.009             -0.001 sube el riesgo
    tiene_materias_homologadas_1er_sem al cerrar el primer semestre               89             -0.408              0.032 baja el riesgo


## 7. Dirección en las variables categóricas

Pieza promedio de cada categoría, por momento, con el número de registros. Se muestran las tres variables que piden las expectativas: la vía de ingreso y el nivel educativo de la madre y del padre. Las demás quedan en el diccionario `categories`.

Una pieza positiva indica que, en promedio, esa categoría sube el riesgo frente al estudiante promedio; negativa, que lo baja. Con pocas observaciones (por ejemplo, la categoría "no registrado" tiene pocas decenas), la pieza es menos estable.

    
    via_ingreso
                                                registros                           pieza_promedio            
    momento                  al cerrar el primer semestre al ingresar al cerrar el primer semestre al ingresar
    categoria                                                                                                 
    general                                           481         513                       -0.030      -0.049
    mayor_23                                          115         156                        0.146       0.216
    otras                                              23          23                       -0.105      -0.122
    titulado_o_transferencia                          115         150                       -0.031      -0.048
    
    nivel_educativo_madre
                                             registros                           pieza_promedio            
    momento               al cerrar el primer semestre al ingresar al cerrar el primer semestre al ingresar
    categoria                                                                                              
    no_registrado                                   19          26                        0.014       0.043
    primaria_o_menos                               173         204                       -0.056      -0.039
    secundaria_completa                            174         194                        0.015       0.004
    secundaria_incompleta                          268         302                        0.042       0.018
    superior                                       100         116                       -0.025      -0.003
    
    nivel_educativo_padre
                                             registros                           pieza_promedio            
    momento               al cerrar el primer semestre al ingresar al cerrar el primer semestre al ingresar
    categoria                                                                                              
    no_registrado                                   13          20                        0.006       0.007
    primaria_o_menos                               198         235                        0.004       0.005
    secundaria_completa                            139         164                        0.021       0.023
    secundaria_incompleta                          321         351                       -0.018      -0.020
    superior                                        63          72                        0.008       0.008


## 8. Contraste con las expectativas escritas antes de mirar

Las nueve expectativas de la sección 5.4 del plan, más la pregunta abierta sobre las evaluaciones. Para las expectativas de dirección, la lectura es automática y solo mira el signo: **se cumple** si el signo es el esperado en todos los momentos que pide la expectativa, **se cumple en parte** si solo en algunos, y **no se cumple** si en ninguno. Para las expectativas de peso (8 y la parte de bloque de la 9) no se fijó antes un umbral, así que la tabla muestra el porcentaje y la lectura se hace en el texto.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>expectativa</th>
      <th>evidencia</th>
      <th>lectura</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1. Tasa de aprobación: la más importante en el...</td>
      <td>primera variable: tasa_aprobacion_1er_sem; cor...</td>
      <td>se cumple</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2. Más edad, más riesgo, en ambos semestres</td>
      <td>correlación al ingresar 0.92; al cerrar el sem...</td>
      <td>se cumple</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3. La vía de mayores de 23 años sube el riesgo</td>
      <td>pieza promedio al ingresar +0.216; al cerrar e...</td>
      <td>se cumple</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4. Ser hombre sube el riesgo</td>
      <td>diferencia de pieza al ingresar +0.427; al cer...</td>
      <td>se cumple</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5. Tener materias homologadas baja el riesgo e...</td>
      <td>diferencia de pieza -0.440</td>
      <td>se cumple</td>
    </tr>
    <tr>
      <th>5</th>
      <td>6. Ser desplazado baja levemente el riesgo</td>
      <td>diferencia de pieza al ingresar -0.050; al cer...</td>
      <td>se cumple</td>
    </tr>
    <tr>
      <th>6</th>
      <td>7. Una nota previa posiblemente rellenada sube...</td>
      <td>diferencia de pieza al ingresar +0.284; al cer...</td>
      <td>se cumple</td>
    </tr>
    <tr>
      <th>7</th>
      <td>8. El contexto económico pesa poco</td>
      <td>% de la importancia al ingresar 3.0; al cerrar...</td>
      <td>ver la lectura del notebook</td>
    </tr>
    <tr>
      <th>8</th>
      <td>9. Padres: el nivel educativo pesa poco como e...</td>
      <td>% del bloque familiar al ingresar 10.8; al cer...</td>
      <td>se cumple en 'no registrado'; la escalera se l...</td>
    </tr>
    <tr>
      <th>9</th>
      <td>Pregunta abierta: evaluaciones presentadas en ...</td>
      <td>correlación valor-pieza en el segundo semestre...</td>
      <td>a más evaluaciones, menos riesgo</td>
    </tr>
  </tbody>
</table>
</div>



## 9. Comparación con el modelo con variables financieras

Porcentaje de la importancia de cada variable en los dos modelos, por momento, ordenado por el modelo con variables financieras. Responde si el orden cambia cuando el modelo dispone de la deuda, la matrícula al día y la beca, que el notebook 5.2 mostró que no mejoran la predicción.

    Modelo con variables financieras:
    Pieza de diseño al ingresar: 0.850 (fuera del ranking)
    Pieza de diseño al cerrar el primer semestre: 0.000 (fuera del ranking)





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>% sin financieras, al cerrar el semestre</th>
      <th>% con financieras, al cerrar el semestre</th>
      <th>% sin financieras, al ingresar</th>
      <th>% con financieras, al ingresar</th>
      <th>puesto con financieras, al cerrar el semestre</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>tasa_aprobacion_1er_sem</th>
      <td>47.04</td>
      <td>33.30</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>1</td>
    </tr>
    <tr>
      <th>Curricular units 1st sem (evaluations)</th>
      <td>7.94</td>
      <td>8.55</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>2</td>
    </tr>
    <tr>
      <th>Scholarship holder</th>
      <td>NaN</td>
      <td>8.41</td>
      <td>NaN</td>
      <td>24.03</td>
      <td>3</td>
    </tr>
    <tr>
      <th>Curricular units 1st sem (enrolled)</th>
      <td>5.35</td>
      <td>7.22</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>4</td>
    </tr>
    <tr>
      <th>Curricular units 1st sem (grade)</th>
      <td>5.36</td>
      <td>6.36</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>5</td>
    </tr>
    <tr>
      <th>Tuition fees up to date</th>
      <td>NaN</td>
      <td>3.68</td>
      <td>NaN</td>
      <td>12.09</td>
      <td>6</td>
    </tr>
    <tr>
      <th>tiene_materias_homologadas_1er_sem</th>
      <td>2.76</td>
      <td>3.34</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>7</td>
    </tr>
    <tr>
      <th>es_hombre</th>
      <td>5.23</td>
      <td>3.27</td>
      <td>18.65</td>
      <td>9.05</td>
      <td>8</td>
    </tr>
    <tr>
      <th>Age at enrollment</th>
      <td>5.93</td>
      <td>3.13</td>
      <td>27.08</td>
      <td>10.72</td>
      <td>9</td>
    </tr>
    <tr>
      <th>Application order</th>
      <td>2.70</td>
      <td>2.55</td>
      <td>7.26</td>
      <td>5.57</td>
      <td>10</td>
    </tr>
    <tr>
      <th>Admission grade</th>
      <td>2.76</td>
      <td>2.14</td>
      <td>6.60</td>
      <td>4.22</td>
      <td>11</td>
    </tr>
    <tr>
      <th>nivel_educativo_madre</th>
      <td>1.42</td>
      <td>2.07</td>
      <td>1.87</td>
      <td>2.37</td>
      <td>12</td>
    </tr>
    <tr>
      <th>via_ingreso</th>
      <td>1.81</td>
      <td>2.04</td>
      <td>7.91</td>
      <td>6.25</td>
      <td>13</td>
    </tr>
    <tr>
      <th>ocupacion_padre</th>
      <td>2.08</td>
      <td>1.72</td>
      <td>2.75</td>
      <td>2.07</td>
      <td>14</td>
    </tr>
    <tr>
      <th>nota_previa_posible_relleno</th>
      <td>1.53</td>
      <td>1.56</td>
      <td>5.36</td>
      <td>3.99</td>
      <td>15</td>
    </tr>
    <tr>
      <th>Course</th>
      <td>2.22</td>
      <td>1.53</td>
      <td>7.30</td>
      <td>3.96</td>
      <td>16</td>
    </tr>
    <tr>
      <th>Previous qualification (grade)</th>
      <td>0.65</td>
      <td>1.44</td>
      <td>1.74</td>
      <td>3.07</td>
      <td>17</td>
    </tr>
    <tr>
      <th>Unemployment rate</th>
      <td>0.63</td>
      <td>1.37</td>
      <td>0.75</td>
      <td>1.66</td>
      <td>18</td>
    </tr>
    <tr>
      <th>ocupacion_madre</th>
      <td>1.33</td>
      <td>1.33</td>
      <td>4.68</td>
      <td>3.26</td>
      <td>19</td>
    </tr>
    <tr>
      <th>Inflation rate</th>
      <td>0.98</td>
      <td>1.17</td>
      <td>1.86</td>
      <td>2.27</td>
      <td>20</td>
    </tr>
    <tr>
      <th>sin_evaluaciones_1er_sem</th>
      <td>0.05</td>
      <td>1.05</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>21</td>
    </tr>
    <tr>
      <th>formacion_previa_nivel</th>
      <td>0.45</td>
      <td>0.65</td>
      <td>1.44</td>
      <td>1.52</td>
      <td>22</td>
    </tr>
    <tr>
      <th>nivel_educativo_padre</th>
      <td>0.53</td>
      <td>0.58</td>
      <td>1.51</td>
      <td>1.32</td>
      <td>23</td>
    </tr>
    <tr>
      <th>Displaced</th>
      <td>0.86</td>
      <td>0.58</td>
      <td>2.39</td>
      <td>1.28</td>
      <td>24</td>
    </tr>
    <tr>
      <th>GDP</th>
      <td>0.23</td>
      <td>0.56</td>
      <td>0.34</td>
      <td>0.26</td>
      <td>25</td>
    </tr>
    <tr>
      <th>estado_civil</th>
      <td>0.17</td>
      <td>0.28</td>
      <td>0.51</td>
      <td>0.66</td>
      <td>26</td>
    </tr>
    <tr>
      <th>Debtor</th>
      <td>NaN</td>
      <td>0.16</td>
      <td>NaN</td>
      <td>0.38</td>
      <td>27</td>
    </tr>
  </tbody>
</table>
</div>



## 10. Equidad entre hombres y mujeres: datos

Decisión 4 de la sección 5.4 del plan. Pregunta: ¿el modelo es igual de útil para hombres y para mujeres?

- **Datos principales:** las predicciones de la validación cruzada del notebook 5.1 para el modelo ganador (2.937 estudiantes del segundo semestre en cada una de las 10 repeticiones, 155 desertores). Cada predicción se hizo sin ver a ese estudiante.
- **Complemento:** las predicciones del conjunto de prueba del notebook 5.2 (734 estudiantes, 39 desertores).

La tabla muestra cuántos estudiantes, desertores y qué tasa de deserción tiene cada sexo. Como la tasa es distinta, Average Precision (área bajo la curva de Precision y Recall; `average_precision_score` en scikit-learn), que depende de esa tasa, **no se compara entre sexos**.

    Validación cruzada (10 repeticiones):
               estudiantes  desertores   tasa
    es_hombre                                
    mujeres           2024          75  0.037
    hombres            913          80  0.088 
    
    Prueba (1 repeticiones):
               estudiantes  desertores   tasa
    es_hombre                                
    mujeres            498          21  0.042
    hombres            236          18  0.076 
    


## 11. Métricas por sexo

| Métrica | Pregunta |
| --- | --- |
| ROC AUC (área bajo la curva ROC) | ¿Ordena igual de bien a los estudiantes de cada sexo? |
| Pendiente de calibración y riesgo predicho frente a tasa real | ¿Sus porcentajes se cumplen igual en cada sexo? |
| Recall al llamar al 10 % | De los desertores de cada sexo, ¿a qué proporción encuentra? |
| Falsas alarmas al llamar al 10 % | De los que no desertan, ¿a qué proporción de cada sexo llama sin necesidad? |

La lista de llamadas es **una sola para todos**, como la usaría bienestar: se llama al 10 % de mayor riesgo y luego se cuenta a quiénes encontró en cada sexo. En la validación cruzada, la lista se arma en cada repetición. Las diferencias son hombres menos mujeres.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>validación cruzada</th>
      <th>prueba</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>area_roc_hombres</th>
      <td>0.884</td>
      <td>0.863</td>
    </tr>
    <tr>
      <th>pendiente_hombres</th>
      <td>0.882</td>
      <td>1.060</td>
    </tr>
    <tr>
      <th>riesgo_predicho_hombres</th>
      <td>0.087</td>
      <td>0.071</td>
    </tr>
    <tr>
      <th>tasa_real_hombres</th>
      <td>0.088</td>
      <td>0.076</td>
    </tr>
    <tr>
      <th>exhaustividad_hombres</th>
      <td>0.708</td>
      <td>0.667</td>
    </tr>
    <tr>
      <th>falsas_alarmas_hombres</th>
      <td>0.119</td>
      <td>0.124</td>
    </tr>
    <tr>
      <th>llamados_hombres</th>
      <td>0.531</td>
      <td>0.534</td>
    </tr>
    <tr>
      <th>area_roc_mujeres</th>
      <td>0.909</td>
      <td>0.925</td>
    </tr>
    <tr>
      <th>pendiente_mujeres</th>
      <td>1.062</td>
      <td>1.200</td>
    </tr>
    <tr>
      <th>riesgo_predicho_mujeres</th>
      <td>0.039</td>
      <td>0.039</td>
    </tr>
    <tr>
      <th>tasa_real_mujeres</th>
      <td>0.037</td>
      <td>0.042</td>
    </tr>
    <tr>
      <th>exhaustividad_mujeres</th>
      <td>0.617</td>
      <td>0.619</td>
    </tr>
    <tr>
      <th>falsas_alarmas_mujeres</th>
      <td>0.047</td>
      <td>0.044</td>
    </tr>
    <tr>
      <th>llamados_mujeres</th>
      <td>0.469</td>
      <td>0.466</td>
    </tr>
    <tr>
      <th>diferencia_area_roc</th>
      <td>-0.026</td>
      <td>-0.063</td>
    </tr>
    <tr>
      <th>diferencia_pendiente</th>
      <td>-0.180</td>
      <td>-0.140</td>
    </tr>
    <tr>
      <th>diferencia_exhaustividad</th>
      <td>0.090</td>
      <td>0.048</td>
    </tr>
    <tr>
      <th>diferencia_falsas_alarmas</th>
      <td>0.072</td>
      <td>0.080</td>
    </tr>
  </tbody>
</table>
</div>



## 12. Remuestreo de estudiantes

2.000 pruebas alternativas, sorteando estudiantes con reemplazo (con todas sus filas), para obtener el intervalo del 95 % de cada diferencia. En la validación cruzada puede tardar algunos minutos.

    2000 pruebas alternativas para la validación cruzada y para la prueba


## 13. Resultado de equidad

Para cada métrica: el valor en hombres y en mujeres, la diferencia y su intervalo del 95 %. **Sin diferencia clara** si el intervalo incluye el cero; **mayor en hombres** o **mayor en mujeres** si queda completo a un lado. Se muestran además el riesgo predicho frente a la tasa real de cada sexo y la composición de la lista de llamadas.

    Validación cruzada (principal)
                    hombres  mujeres  diferencia  limite_inferior  limite_superior               lectura
    area_roc          0.884    0.909      -0.026           -0.075            0.024  sin diferencia clara
    pendiente         0.882    1.062      -0.180           -0.416            0.054  sin diferencia clara
    exhaustividad     0.708    0.617       0.090           -0.050            0.233  sin diferencia clara
    falsas_alarmas    0.119    0.047       0.072            0.052            0.093      mayor en hombres 
    
      Riesgo predicho frente a tasa real: hombres 0.087 frente a 0.088; mujeres 0.039 frente a 0.037
      De cada 100 estudiantes llamados: 53 hombres y 47 mujeres
    
    Prueba (complemento)
                    hombres  mujeres  diferencia  limite_inferior  limite_superior               lectura
    area_roc          0.863    0.925      -0.063           -0.167            0.031  sin diferencia clara
    pendiente         1.060    1.200      -0.140           -0.663            0.390  sin diferencia clara
    exhaustividad     0.667    0.619       0.048           -0.287            0.353  sin diferencia clara
    falsas_alarmas    0.124    0.044       0.080            0.035            0.127      mayor en hombres 
    
      Riesgo predicho frente a tasa real: hombres 0.071 frente a 0.076; mujeres 0.039 frente a 0.042
      De cada 100 estudiantes llamados: 53 hombres y 47 mujeres
    


## 14. Casos individuales: selección

Decisión 5 de la sección 5.4 del plan. Los números generales dicen qué aprendió el modelo en promedio; los casos muestran cómo razona con estudiantes concretos. Para no escoger los que "quedan bonitos", la regla se fijó antes de mirar: 8 estudiantes del conjunto de prueba, en el segundo semestre (734 estudiantes, 39 desertores).

| Grupo | Quiénes | Qué muestra |
| --- | --- | --- |
| Desertor con mayor riesgo | Los 2 desertores con la probabilidad más alta | Aciertos claros: qué ve el modelo cuando está seguro |
| Desertor con menor riesgo | Los 2 desertores con la probabilidad más baja | Desertores que el modelo no detecta: sus límites |
| No desertor con mayor riesgo | Los 2 no desertores con la probabilidad más alta | Falsas alarmas: por qué llamaría a alguien que no deserta |
| No desertor cercano a la mediana | Los 2 no desertores con la probabilidad más cercana a la mediana de los 734 | El estudiante típico, como referencia |

Los empates se resuelven por número de estudiante. El **puesto** es el lugar del estudiante en la lista ordenada de mayor a menor riesgo, y **llamado** indica si quedaría dentro del 10 % que bienestar llamaría (73 de 734), con la misma lista única de la sección 11.

    salida omitida: datos de estudiantes individuales


## 15. Casos individuales: de dónde sale cada riesgo

Para cada caso, el recorrido completo del puntaje: el **puntaje base** (el riesgo de un estudiante promedio, el mismo para todos), las cinco piezas más grandes en tamaño con el valor que tiene el estudiante en esa variable, y el **resto de variables** sumado en una sola pieza. Puntaje base más todas las piezas da el **puntaje final**, que se convierte en la probabilidad del modelo.

Una pieza positiva sube el riesgo de ese estudiante frente al promedio; negativa, lo baja. En el segundo semestre la pieza de diseño vale cero, así que no aparece. Como en toda la sección SHAP, esto explica la decisión del modelo, no las causas de la deserción del estudiante.

    salida omitida: datos de estudiantes individuales


## 16. Casos individuales: resumen

Una fila por caso: su probabilidad, su puesto, si sería llamado y las tres variables que más suben y más bajan su riesgo, con el tamaño de su pieza. Permite comparar de un vistazo qué distingue a los aciertos, a los desertores no detectados y a las falsas alarmas.

    salida omitida: datos de estudiantes individuales


## 17. Desertores no detectados: revisión de la variable original

Revisión exploratoria, fuera de las decisiones de la sección 5.4: la variable objetivo es "promedio igual a cero por primera vez" y se sabe que tiene algo de ruido (58 de los 732 casos de deserción no son desertores según la variable original). Para los dos desertores con menor riesgo, la celda muestra sus materias del primer y del segundo semestre y la variable original del conjunto de datos (`Dropout`: desertó, `Enrolled`: sigue matriculado, `Graduate`: se graduó).

Como contexto, la segunda tabla cruza los 39 desertores del segundo semestre en la prueba por su variable original y por si inscribieron materias en el segundo semestre. Inscribir y sacar cero no es lo mismo que no inscribir. No cambia el modelo ni sus resultados. En la asesoría del 3 de noviembre de 2026 quedó como análisis opcional, igual que la equidad entre hombres y mujeres (secciones 10 a 13).

    salida omitida: datos de estudiantes individuales


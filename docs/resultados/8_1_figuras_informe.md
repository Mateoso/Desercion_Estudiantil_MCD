> Exportación sin código del notebook [`notebooks/8-reports/experimento_a_uci/8_1_figuras_informe.ipynb`](../../notebooks/8-reports/experimento_a_uci/8_1_figuras_informe.ipynb). Ejecutado el 1 de diciembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# Experimento A (UCI) — 8.1: Figuras del informe final

**Tesis:** Predicción de deserción universitaria con ML y XAI
**Dataset:** Predict Students' Dropout and Academic Success — UCI ML Repository
**Autor:** Mateo Soto

### Description

Este notebook dibuja las figuras del informe final del Experimento A (Issue 74). **Solo lee** datos ya guardados: los resultados de los notebooks 5.1, 5.2, 5.3 y 6.1 en `data/07_model_output/`, la base persona-periodo en `data/03_primary/`, el sexo de cada estudiante en `data/04_feature/` y el archivo tipado en `data/02_intermediate/` (para la auditoría de la etiqueta del notebook 4.1). Los diagramas leen además los nombres de los pasos de `src/pipelines` y de la demostración. No entrena modelos, no usa el conjunto de prueba para decidir nada y no escribe en `data/`.

Cada figura se guarda solo si la variable de entorno `FIGURAS_INFORME` indica una carpeta: allí quedan un PNG a 300 dpi, un SVG y un CSV con los valores exactos que se grafican (punto decimal y precisión completa). Sin la variable, las figuras se muestran pero no se guardan. El estilo común (colores, tipografía, coma decimal y ancho máximo de 16 cm) está en `desercion.figuras`.

Antes de cada figura, una celda comprueba sus cifras contra los archivos guardados y contra los valores del notebook de origen. Si algo no coincide, la celda se detiene.

| Figura | Qué muestra | Origen |
| --- | --- | --- |
| F3 | Los 12 candidatos y el stacking, con la regla del error estándar | Notebook 5.3 |
| F4 | Casos encontrados según el número de contactos | Notebook 5.2 |
| F5 | Calibración por grupos de riesgo | Notebook 5.2 |
| F6 | Importancia SHAP al ingresar y al cerrar el primer semestre | Notebook 6.1 |
| F7 | Auditoría de la etiqueta frente al resultado original | Notebook 4.1 |
| F8 | Equidad entre hombres y mujeres | Notebook 6.1 |
| F1 | Diseño persona-periodo (diagrama) | Notebook 4.1 |
| F2 | Procedimiento completo y uso del conjunto de prueba (diagrama) | Notebooks 4.1 y 5.3 |
| F9 | Flujo de la fase 2 (diagrama) | `src/pipelines` y la demostración |
| F13 | Arquitectura del proyecto (diagrama) | Notebooks 1 a 6.1 y el prototipo |

## 📚 Librerías

    Pandas version: 3.0.6
    matplotlib version: 3.11.2
    FIGURAS_INFORME: no definida (no se guarda nada)


## 💾 Resultados guardados (solo lectura)

- **Notebook 5.3:** Average Precision de los 12 candidatos y del stacking en cada una de las 30 mediciones (10 grupos y 3 repeticiones), y el archivo de finalistas con el umbral de la regla del error estándar.
- **Notebook 5.2:** probabilidades del modelo elegido y tasa de aprobación de cada registro del conjunto de prueba.

Las secciones de F6, F7 y F8 leen además sus propios archivos, indicados en cada una.

    Mediciones de la validación cruzada: (390, 39)
    Registros del segundo periodo en la prueba: 734


## F3. Los 12 candidatos, el stacking y la regla del error estándar

Average Precision media de cada candidato en las 30 mediciones del notebook 5.3, de mayor a menor. El intervalo es la **media ± 1 error estándar corregido** para validación cruzada repetida (Nadeau y Bengio, 2003), el mismo que usa la regla. La línea vertical es el umbral de la regla: el mejor promedio menos su error estándar. Gana el candidato más simple que queda por encima del umbral.

**Comprobación:** el mejor candidato, el umbral, los finalistas y sus promedios deben coincidir exactamente con `uci_finalistas_prueba.json`.

    Mejor promedio: con_balanceo__xgboost (0.521)
    Umbral: 0.477; finalistas: ['sin_balanceo__aumento_gradiente', 'sin_balanceo__xgboost', 'con_balanceo__aumento_gradiente', 'con_balanceo__xgboost', 'stacking']
    Elegido: sin_balanceo__aumento_gradiente (0.516)
    Coinciden exactamente con uci_finalistas_prueba.json





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>etiqueta</th>
      <th>media_average_precision</th>
      <th>error_estandar_corregido</th>
      <th>dentro_del_umbral</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>XGBoost, con balanceo</td>
      <td>0.521</td>
      <td>0.044</td>
      <td>True</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Gradient Boosting, con balanceo</td>
      <td>0.518</td>
      <td>0.043</td>
      <td>True</td>
    </tr>
    <tr>
      <th>2</th>
      <td>XGBoost, sin balanceo</td>
      <td>0.518</td>
      <td>0.041</td>
      <td>True</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Gradient Boosting, sin balanceo (elegido)</td>
      <td>0.516</td>
      <td>0.041</td>
      <td>True</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Stacking</td>
      <td>0.505</td>
      <td>0.039</td>
      <td>True</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Random Forest, sin balanceo</td>
      <td>0.466</td>
      <td>0.043</td>
      <td>False</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Logistic Regression, sin balanceo</td>
      <td>0.465</td>
      <td>0.036</td>
      <td>False</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Logistic Regression, con balanceo</td>
      <td>0.465</td>
      <td>0.037</td>
      <td>False</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Random Forest, con balanceo</td>
      <td>0.461</td>
      <td>0.041</td>
      <td>False</td>
    </tr>
    <tr>
      <th>9</th>
      <td>Neural Network, con balanceo</td>
      <td>0.426</td>
      <td>0.036</td>
      <td>False</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Decision Tree, con balanceo</td>
      <td>0.369</td>
      <td>0.032</td>
      <td>False</td>
    </tr>
    <tr>
      <th>11</th>
      <td>Decision Tree, sin balanceo</td>
      <td>0.367</td>
      <td>0.044</td>
      <td>False</td>
    </tr>
    <tr>
      <th>12</th>
      <td>Neural Network, sin balanceo</td>
      <td>0.365</td>
      <td>0.047</td>
      <td>False</td>
    </tr>
  </tbody>
</table>
</div>



    F3_candidatos_regla_error_estandar: ancho real 16,0 cm
    FIGURAS_INFORME no está definida: F3_candidatos_regla_error_estandar se muestra, pero no se guarda



    
![png](8_1_figuras_informe_files/8_1_figuras_informe_8_1.png)
    


## F4. Casos encontrados según el número de contactos

Segundo periodo del conjunto de prueba: 734 estudiantes y 39 casos de abandono académico temprano. Se contacta a los estudiantes de mayor a menor riesgo y se cuenta qué porcentaje de los casos se encontró (Recall). Tres listas:

- **Modelo elegido:** de mayor a menor probabilidad del modelo.
- **Regla simple:** de menor a mayor tasa de aprobación del primer semestre.
- **Azar:** lo que se espera al contactar sin orden.

Los empates se ordenan con `top_ranked`, con la misma semilla fija del notebook 5.2, así que cada punto es exactamente el del notebook. El punto marca a todos los estudiantes con tasa de aprobación menor a 0,5.

**Comprobación:** los casos encontrados con 5, 10, 37 y 73 contactos deben coincidir con las lecturas del notebook 5.2 (secciones 5.4 y 5.6).

    Coinciden con el notebook 5.2: {5: (5, 2), 10: (8, 6), 37: (16, 17), 73: (25, 25)}
    Tasa de aprobación menor a 0,5: 60 estudiantes, 23 casos





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>serie</th>
      <th>azar</th>
      <th>modelo_elegido</th>
      <th>regla_simple</th>
    </tr>
    <tr>
      <th>contactos</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>73</th>
      <td>9.9</td>
      <td>64.1</td>
      <td>64.1</td>
    </tr>
    <tr>
      <th>147</th>
      <td>20.0</td>
      <td>82.1</td>
      <td>76.9</td>
    </tr>
    <tr>
      <th>220</th>
      <td>30.0</td>
      <td>87.2</td>
      <td>89.7</td>
    </tr>
  </tbody>
</table>
</div>



    F4_desertores_segun_llamadas: ancho real 16,0 cm
    FIGURAS_INFORME no está definida: F4_desertores_segun_llamadas se muestra, pero no se guarda



    
![png](8_1_figuras_informe_files/8_1_figuras_informe_11_1.png)
    


## F5. Calibración por grupos de riesgo

Los 734 estudiantes del segundo periodo de la prueba se ordenan por el riesgo que predijo el modelo y se dividen en cinco grupos iguales, exactamente como en el notebook 5.2 (sección 5.3). En cada grupo se compara el riesgo predicho promedio con la proporción de casos de abandono observados. Si el modelo estuviera perfectamente calibrado, los puntos caerían sobre la diagonal.

**Comprobación:** el grupo de mayor riesgo debe tener 18,4 % predicho, 21,8 % observado y 32 casos, y los dos de menor riesgo menos de 1 % predicho y ningún caso (lectura del notebook 5.2).

    Coinciden con la lectura del notebook 5.2





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>grupo_de_riesgo</th>
      <th>estudiantes</th>
      <th>casos</th>
      <th>riesgo_predicho_promedio</th>
      <th>tasa_observada</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>147</td>
      <td>0</td>
      <td>0.004</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>147</td>
      <td>0</td>
      <td>0.009</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>146</td>
      <td>3</td>
      <td>0.017</td>
      <td>0.021</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>147</td>
      <td>4</td>
      <td>0.031</td>
      <td>0.027</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>147</td>
      <td>32</td>
      <td>0.184</td>
      <td>0.218</td>
    </tr>
  </tbody>
</table>
</div>



    F5_calibracion_grupos_riesgo: ancho real 15,2 cm
    FIGURAS_INFORME no está definida: F5_calibracion_grupos_riesgo se muestra, pero no se guarda



    
![png](8_1_figuras_informe_files/8_1_figuras_informe_14_1.png)
    


## F6. Importancia SHAP al ingresar y al cerrar el primer semestre

Modelo elegido sin variables financieras (escenario A), en el conjunto de prueba. La **importancia** de una variable es el tamaño promedio de su pieza SHAP (Lundberg y Lee, 2017), sin importar si sube o baja el riesgo, expresado como porcentaje del total de cada momento. Se muestran las 8 variables más importantes de cada momento, con los nombres legibles de la demostración.

Igual que en el notebook 6.1 (sección 5), la **pieza de diseño** queda fuera: al ingresar, las variables del primer semestre todavía no existen, y su pieza y la de la columna del momento miden eso, no al estudiante.

**Lee:** `uci_shap_prueba_sin_financieras.parquet` (notebook 6.1).

**Comprobación:** las piezas suman el puntaje del modelo; las probabilidades son las del notebook 5.2; la pieza de diseño al ingresar es 0,845, y las 8 variables de cada momento y sus porcentajes son los que imprime el notebook 6.1.

    Coinciden con el notebook 6.1 (sección 5): pieza de diseño y las 8 primeras de cada momento
    Rótulos con redondeo convencional sobre el valor exacto





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>momento</th>
      <th>puesto</th>
      <th>variable</th>
      <th>nombre_legible</th>
      <th>importancia_media_absoluta</th>
      <th>porcentaje_importancia</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Al ingresar</td>
      <td>1</td>
      <td>Age at enrollment</td>
      <td>Edad al ingresar</td>
      <td>0.281</td>
      <td>27.077</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Al ingresar</td>
      <td>2</td>
      <td>es_hombre</td>
      <td>Sexo</td>
      <td>0.193</td>
      <td>18.650</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Al ingresar</td>
      <td>3</td>
      <td>via_ingreso</td>
      <td>Vía de ingreso</td>
      <td>0.082</td>
      <td>7.914</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Al ingresar</td>
      <td>4</td>
      <td>Course</td>
      <td>Programa académico</td>
      <td>0.076</td>
      <td>7.296</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Al ingresar</td>
      <td>5</td>
      <td>Application order</td>
      <td>Orden de preferencia del programa al postular</td>
      <td>0.075</td>
      <td>7.264</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Al ingresar</td>
      <td>6</td>
      <td>Admission grade</td>
      <td>Nota de admisión (escala de 0 a 200)</td>
      <td>0.068</td>
      <td>6.603</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Al ingresar</td>
      <td>7</td>
      <td>nota_previa_posible_relleno</td>
      <td>La nota previa podría haberse completado con u...</td>
      <td>0.056</td>
      <td>5.362</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Al ingresar</td>
      <td>8</td>
      <td>ocupacion_madre</td>
      <td>Ocupación de la madre</td>
      <td>0.049</td>
      <td>4.684</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Al cerrar el primer semestre</td>
      <td>1</td>
      <td>tasa_aprobacion_1er_sem</td>
      <td>Materias aprobadas en el primer semestre (% de...</td>
      <td>1.320</td>
      <td>47.036</td>
    </tr>
    <tr>
      <th>9</th>
      <td>Al cerrar el primer semestre</td>
      <td>2</td>
      <td>Curricular units 1st sem (evaluations)</td>
      <td>Evaluaciones presentadas en el primer semestre</td>
      <td>0.223</td>
      <td>7.944</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Al cerrar el primer semestre</td>
      <td>3</td>
      <td>Age at enrollment</td>
      <td>Edad al ingresar</td>
      <td>0.166</td>
      <td>5.930</td>
    </tr>
    <tr>
      <th>11</th>
      <td>Al cerrar el primer semestre</td>
      <td>4</td>
      <td>Curricular units 1st sem (grade)</td>
      <td>Nota promedio del primer semestre (escala de 0...</td>
      <td>0.150</td>
      <td>5.357</td>
    </tr>
    <tr>
      <th>12</th>
      <td>Al cerrar el primer semestre</td>
      <td>5</td>
      <td>Curricular units 1st sem (enrolled)</td>
      <td>Materias inscritas en el primer semestre</td>
      <td>0.150</td>
      <td>5.346</td>
    </tr>
    <tr>
      <th>13</th>
      <td>Al cerrar el primer semestre</td>
      <td>6</td>
      <td>es_hombre</td>
      <td>Sexo</td>
      <td>0.147</td>
      <td>5.232</td>
    </tr>
    <tr>
      <th>14</th>
      <td>Al cerrar el primer semestre</td>
      <td>7</td>
      <td>tiene_materias_homologadas_1er_sem</td>
      <td>Tiene materias homologadas en el primer semestre</td>
      <td>0.077</td>
      <td>2.759</td>
    </tr>
    <tr>
      <th>15</th>
      <td>Al cerrar el primer semestre</td>
      <td>8</td>
      <td>Admission grade</td>
      <td>Nota de admisión (escala de 0 a 200)</td>
      <td>0.077</td>
      <td>2.758</td>
    </tr>
  </tbody>
</table>
</div>



    F6_importancia_shap_por_momento: ancho real 16,1 cm
    FIGURAS_INFORME no está definida: F6_importancia_shap_por_momento se muestra, pero no se guarda



    
![png](8_1_figuras_informe_files/8_1_figuras_informe_17_1.png)
    


## F7. Auditoría de la etiqueta

La etiqueta de este experimento (nota promedio igual a cero por primera vez) no es la variable original `Target` del conjunto de datos (Dropout, Enrolled, Graduate). Se comparan, con un registro por estudiante, en los cuatro grupos del notebook 4.1 (sección "Auditoría de la etiqueta"). La tabla no está guardada; se recalcula aquí con la misma lógica, leyendo solo el archivo tipado.

Los grupos son los de `label_audit_group` en el notebook 4.1, según si la nota promedio de cada semestre es cero o distinta de cero:

| Grupo | Primer semestre | Segundo semestre |
| --- | --- | --- |
| a | cero | cero |
| b | cero | distinta de cero |
| c | distinta de cero | cero |
| d | distinta de cero | distinta de cero |

**Lee:** `data/02_intermediate/uci_dropout_typed.parquet` (notebook 2).

**Comprobación:** tamaños de los grupos (496, 42, 194 y 3.477), 56 estudiantes con la etiqueta que siguen matriculados y 2 que se gradúan, y los Dropout de cada grupo de la lectura del notebook 4.1.

    Coinciden con el notebook 4.1: tamaños, eventos con Enrolled y Graduate, y Dropout





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
      <th>total</th>
    </tr>
    <tr>
      <th>row_0</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>a</th>
      <td>469</td>
      <td>27</td>
      <td>0</td>
      <td>496</td>
    </tr>
    <tr>
      <th>b</th>
      <td>24</td>
      <td>16</td>
      <td>2</td>
      <td>42</td>
    </tr>
    <tr>
      <th>c</th>
      <td>181</td>
      <td>13</td>
      <td>0</td>
      <td>194</td>
    </tr>
    <tr>
      <th>d</th>
      <td>665</td>
      <td>701</td>
      <td>2111</td>
      <td>3477</td>
    </tr>
  </tbody>
</table>
</div>



    F7_auditoria_etiqueta: ancho real 16,0 cm
    FIGURAS_INFORME no está definida: F7_auditoria_etiqueta se muestra, pero no se guarda



    
![png](8_1_figuras_informe_files/8_1_figuras_informe_20_1.png)
    


## F8. Equidad entre hombres y mujeres

Diferencia entre hombres y mujeres (hombres menos mujeres) en cuatro métricas del modelo elegido, en el segundo semestre, con su intervalo del 95 % de 2.000 remuestreos de estudiantes. A la derecha de cero, la métrica es mayor en hombres.

- **Validación cruzada:** predicciones de la validación cruzada del notebook 5.1 (análisis principal del notebook 6.1).
- **Prueba:** predicciones del conjunto de prueba del notebook 5.2 (complemento).

Los remuestreos están guardados; el valor central no, así que se recalcula aquí con una copia de las funciones `flag_top` y `fairness_statistics` del notebook 6.1 (sección 11), sobre los mismos registros y en el mismo orden.

**Lee:** `uci_cv_etapa1_predicciones.parquet`, `uci_prueba_predicciones.parquet`, `uci_equidad_cv_remuestreo.parquet`, `uci_equidad_prueba_remuestreo.parquet`, `uci_configuracion_ganadora.json` y el sexo de `data/04_feature/`.

**Comprobación:** cada diferencia, su intervalo y su lectura deben coincidir con la tabla que imprime el notebook 6.1 (sección 13).

    Coinciden con el notebook 6.1 (sección 13): diferencias, intervalos y lecturas
    Modelo elegido: Gradient Boosting sin balanceo y sin variables financieras.
    Barras: intervalo del 95 %; a la derecha de cero, la métrica es mayor en hombres.
    Validación cruzada del notebook 5.1: 5 grupos × 10 repeticiones, con 2.937 estudiantes del segundo semestre
    (155 casos) en cada repetición. Prueba: los 734 estudiantes del segundo semestre del conjunto de prueba
    (39 casos), que el modelo no vio al entrenar.





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>metrica</th>
      <th>nombre</th>
      <th>conjunto</th>
      <th>hombres</th>
      <th>mujeres</th>
      <th>diferencia_hombres_menos_mujeres</th>
      <th>limite_inferior_95</th>
      <th>limite_superior_95</th>
      <th>lectura</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>area_roc</td>
      <td>ROC AUC</td>
      <td>validacion_cruzada</td>
      <td>0.884</td>
      <td>0.909</td>
      <td>-0.026</td>
      <td>-0.075</td>
      <td>0.024</td>
      <td>sin diferencia clara</td>
    </tr>
    <tr>
      <th>1</th>
      <td>pendiente</td>
      <td>Pendiente de calibración</td>
      <td>validacion_cruzada</td>
      <td>0.882</td>
      <td>1.062</td>
      <td>-0.180</td>
      <td>-0.416</td>
      <td>0.054</td>
      <td>sin diferencia clara</td>
    </tr>
    <tr>
      <th>2</th>
      <td>exhaustividad</td>
      <td>Recall al 10 %</td>
      <td>validacion_cruzada</td>
      <td>0.708</td>
      <td>0.617</td>
      <td>0.090</td>
      <td>-0.050</td>
      <td>0.233</td>
      <td>sin diferencia clara</td>
    </tr>
    <tr>
      <th>3</th>
      <td>falsas_alarmas</td>
      <td>Falsas alarmas al 10 %</td>
      <td>validacion_cruzada</td>
      <td>0.119</td>
      <td>0.047</td>
      <td>0.072</td>
      <td>0.052</td>
      <td>0.093</td>
      <td>mayor en hombres</td>
    </tr>
    <tr>
      <th>4</th>
      <td>area_roc</td>
      <td>ROC AUC</td>
      <td>prueba</td>
      <td>0.863</td>
      <td>0.925</td>
      <td>-0.063</td>
      <td>-0.167</td>
      <td>0.031</td>
      <td>sin diferencia clara</td>
    </tr>
    <tr>
      <th>5</th>
      <td>pendiente</td>
      <td>Pendiente de calibración</td>
      <td>prueba</td>
      <td>1.060</td>
      <td>1.200</td>
      <td>-0.140</td>
      <td>-0.663</td>
      <td>0.390</td>
      <td>sin diferencia clara</td>
    </tr>
    <tr>
      <th>6</th>
      <td>exhaustividad</td>
      <td>Recall al 10 %</td>
      <td>prueba</td>
      <td>0.667</td>
      <td>0.619</td>
      <td>0.048</td>
      <td>-0.287</td>
      <td>0.353</td>
      <td>sin diferencia clara</td>
    </tr>
    <tr>
      <th>7</th>
      <td>falsas_alarmas</td>
      <td>Falsas alarmas al 10 %</td>
      <td>prueba</td>
      <td>0.124</td>
      <td>0.044</td>
      <td>0.080</td>
      <td>0.035</td>
      <td>0.127</td>
      <td>mayor en hombres</td>
    </tr>
  </tbody>
</table>
</div>



    F8_equidad_hombres_mujeres: ancho real 16,0 cm
    FIGURAS_INFORME no está definida: F8_equidad_hombres_mujeres se muestra, pero no se guarda



    
![png](8_1_figuras_informe_files/8_1_figuras_informe_23_1.png)
    


## Diagramas: F1, F2, F9 y F13

Se dibujan con matplotlib, sin librerías nuevas. Cada diagrama es una figura de 16 cm de ancho cuyas coordenadas son centímetros, sin ejes ni rejilla, con letra de 8 puntos. Las cifras no se escriben a mano: se calculan de los archivos guardados (o se leen de los módulos del proyecto) y se comprueban antes de dibujar. El CSV de cada diagrama guarda el texto y las cifras de cada caja.

    Funciones de los diagramas listas


## F1. Diseño persona-periodo

Cada estudiante aporta un registro por cada semestre en que está en riesgo de abandono académico temprano (notebook 4.1, decisiones 4 y 5): el **periodo 1** va del ingreso al cierre del primer semestre y el **periodo 2**, del cierre del primer semestre al cierre del segundo. Quien abandona en el periodo 1 ya no aporta registro al periodo 2. El diagrama muestra los tres recorridos posibles.

**Lee:** `data/03_primary/uci_persona_periodo_train.parquet` y `uci_persona_periodo_test.parquet` (notebook 4.1), unidos: es la base completa, antes de separar entrenamiento y prueba.

**Comprobación:** registros, casos y porcentaje de cada periodo (4.209, 538 y 12,8 %; 3.671, 194 y 5,3 %), como en el notebook 4.1, y que cada estudiante siga uno solo de los tres recorridos.

    Coinciden con el notebook 4.1; estudiantes por recorrido: {'abandona_periodo_1': 538, 'abandona_periodo_2': 194, 'no_abandona_primer_ano': 3477}





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>elemento</th>
      <th>texto</th>
      <th>registros</th>
      <th>casos</th>
      <th>porcentaje</th>
      <th>estudiantes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>periodo_1</td>
      <td>Periodo 1: del ingreso al cierre del primer se...</td>
      <td>4209</td>
      <td>538</td>
      <td>12.782134</td>
      <td>&lt;NA&gt;</td>
    </tr>
    <tr>
      <th>1</th>
      <td>periodo_2</td>
      <td>Periodo 2: del cierre del primer semestre al c...</td>
      <td>3671</td>
      <td>194</td>
      <td>5.284664</td>
      <td>&lt;NA&gt;</td>
    </tr>
    <tr>
      <th>2</th>
      <td>abandona_periodo_1</td>
      <td>Abandona en el periodo 1 | 538 estudiantes</td>
      <td>&lt;NA&gt;</td>
      <td>&lt;NA&gt;</td>
      <td>&lt;NA&gt;</td>
      <td>538</td>
    </tr>
    <tr>
      <th>3</th>
      <td>abandona_periodo_2</td>
      <td>Abandona en el periodo 2 | 194 estudiantes</td>
      <td>&lt;NA&gt;</td>
      <td>&lt;NA&gt;</td>
      <td>&lt;NA&gt;</td>
      <td>194</td>
    </tr>
    <tr>
      <th>4</th>
      <td>no_abandona_primer_ano</td>
      <td>No abandona en el primer año | 3.477 estudiantes</td>
      <td>&lt;NA&gt;</td>
      <td>&lt;NA&gt;</td>
      <td>&lt;NA&gt;</td>
      <td>3477</td>
    </tr>
  </tbody>
</table>
</div>



    F1_diseno_persona_periodo: ancho real 16,2 cm
    FIGURAS_INFORME no está definida: F1_diseno_persona_periodo se muestra, pero no se guarda



    
![png](8_1_figuras_informe_files/8_1_figuras_informe_28_1.png)
    


## F2. Procedimiento completo y uso del conjunto de prueba

Los pasos del Experimento A, de la exploración a la demostración. El borde de cada caja y el rótulo de la derecha dicen si el paso usa el conjunto de prueba:

- **Borde fino:** no mide nada con el conjunto de prueba. El rótulo dice qué hace con él: nada (paso 4), lo separa (paso 2) o le aplica las reglas del entrenamiento (paso 3). La exploración (paso 1) es anterior a la partición y usó a todos los estudiantes.
- **Borde grueso:** usa el conjunto de prueba, una sola vez, con las reglas fijadas antes de mirar (notebook 5.2).
- **Borde grueso discontinuo:** reutiliza las predicciones de la prueba ya calculadas, para describir; no decide nada.

El notebook 3.4 va en el paso 3: su celda de carga lee solo `uci_features_train.parquet` y sus reglas dicen "Solo se usa el conjunto de entrenamiento". El notebook 4.2 construye también las variables de la prueba, con reglas ajustadas solo con el entrenamiento.

**Lee:** la base persona-periodo (`data/03_primary/`), el archivo tipado (`data/02_intermediate/`), las mediciones de la validación cruzada del notebook 5.1 y las del notebook 5.3, ya cargadas.

**Comprobación:** estudiantes del archivo original, de entrenamiento y de prueba (4.424, 3.367 y 842), la partición 80/20, los 12 candidatos más el stacking, y los dos esquemas de validación cruzada: 5 grupos × 10 repeticiones en el notebook 5.1 y 10 grupos × 3 repeticiones en el 5.3.

    Coinciden con los notebooks 4.1, 5.1 y 5.3: {'estudiantes_originales': 4424, 'estudiantes_entrenamiento': 3367, 'estudiantes_prueba': 842, 'porcentaje_prueba': 20, 'candidatos': 12, 'grupos_5_1': 5, 'repeticiones_5_1': 10, 'grupos_5_3': 10, 'repeticiones_5_3': 3}





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>paso</th>
      <th>titulo</th>
      <th>texto</th>
      <th>uso_del_conjunto_de_prueba</th>
      <th>rotulo</th>
      <th>origen</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>1. Exploración y calidad de datos</td>
      <td>Notebooks 1, 2 y 3.1 a 3.3: tipos, faltantes, ...</td>
      <td>sin_prueba</td>
      <td>Antes de separar la prueba: todos los estudiantes</td>
      <td></td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>2. Base persona-periodo y partición por estudi...</td>
      <td>Notebook 4.1: un registro por estudiante y sem...</td>
      <td>sin_prueba</td>
      <td>Separa la prueba sin mirarla</td>
      <td></td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>3. Variables</td>
      <td>Notebooks 3.4 y 4.2: reglas ajustadas solo con...</td>
      <td>sin_prueba</td>
      <td>Prepara la prueba con las reglas del entrenami...</td>
      <td></td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>4. Selección del modelo</td>
      <td>Notebooks 5.1 y 5.3: validación cruzada anidad...</td>
      <td>sin_prueba</td>
      <td>No usa el conjunto de prueba</td>
      <td></td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>5. Evaluación final en la prueba</td>
      <td>Notebook 5.2: el modelo elegido, con las regla...</td>
      <td>prueba_una_vez</td>
      <td>Usa el conjunto de prueba, una sola vez</td>
      <td></td>
    </tr>
    <tr>
      <th>5</th>
      <td>6</td>
      <td>6. Interpretación SHAP y equidad</td>
      <td>Notebook 6.1: importancia y dirección de cada ...</td>
      <td>reutiliza_prueba</td>
      <td>Reutiliza las predicciones de la prueba; no de...</td>
      <td></td>
    </tr>
    <tr>
      <th>6</th>
      <td>7</td>
      <td>7. Fase 2 y demostración</td>
      <td>Fase 2: califica la plantilla cargada; los est...</td>
      <td>reutiliza_prueba</td>
      <td>Reutiliza las predicciones de la prueba; no de...</td>
      <td>src/pipelines; notebooks/7-deploy/experimento_...</td>
    </tr>
  </tbody>
</table>
</div>



    F2_procedimiento_y_conjunto_de_prueba: ancho real 16,2 cm
    FIGURAS_INFORME no está definida: F2_procedimiento_y_conjunto_de_prueba se muestra, pero no se guarda



    
![png](8_1_figuras_informe_files/8_1_figuras_informe_31_1.png)
    


## F9. Flujo de la fase 2

Cómo se califica a un estudiante nuevo, con los pasos de `src/pipelines` y de la demostración tal como existen: las páginas «Inicio», «Predecir mis estudiantes» y «Resumen del grupo». Las cajas describen cada paso en español; los nombres de las funciones y de los archivos van en la columna `origen` del CSV, para rastrearlos. Las cajas con fondo gris son pasos automáticos; las numeradas, las que hace el usuario. Ningún paso entrena ni escribe en `data/`: el modelo guardado solo se lee.

**Comprobación:** cada función de la columna `origen` existe en su módulo, las tres páginas de `app.py` coinciden con los títulos de `comun.py`, los tres pasos existen en «Predecir mis estudiantes», el número de columnas de la plantilla se toma de `preparacion.UCI_COLUMNS`, y ninguna caja lleva nombres de funciones o de archivos ni la expresión "modelo A" (en el Experimento B significa otra cosa).

    Páginas: Inicio, Predecir mis estudiantes, Resumen del grupo; funciones encontradas; la plantilla tiene 23 columnas de la UCI





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>caja</th>
      <th>columna</th>
      <th>titulo</th>
      <th>texto</th>
      <th>flecha</th>
      <th>origen</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>plantilla</td>
      <td>principal</td>
      <td>1. Descargar la plantilla</td>
      <td>en «Predecir mis estudiantes»: hojas de instru...</td>
      <td></td>
      <td>plantilla.write_template; paginas/predecir.py ...</td>
    </tr>
    <tr>
      <th>1</th>
      <td>carga</td>
      <td>principal</td>
      <td>2. Cargar y validar</td>
      <td>la plantilla llena se lee en memoria y se sepa...</td>
      <td>desde plantilla</td>
      <td>plantilla.read_template; preparacion.validate;...</td>
    </tr>
    <tr>
      <th>2</th>
      <td>preparacion</td>
      <td>principal</td>
      <td>Preparación de variables</td>
      <td>registro del segundo periodo con las reglas de...</td>
      <td>desde carga</td>
      <td>preparacion.prepare_period_2</td>
    </tr>
    <tr>
      <th>3</th>
      <td>riesgo</td>
      <td>principal</td>
      <td>Riesgo y aporte de cada variable</td>
      <td>riesgo del segundo semestre y cuánto aporta ca...</td>
      <td>desde preparacion</td>
      <td>inferencia.score_new_students</td>
    </tr>
    <tr>
      <th>4</th>
      <td>lista</td>
      <td>principal</td>
      <td>3. Lista de riesgo y ficha</td>
      <td>de mayor a menor riesgo, con el riesgo alto re...</td>
      <td>desde riesgo</td>
      <td>demostracion.risk_list; paginas/predecir.py (p...</td>
    </tr>
    <tr>
      <th>5</th>
      <td>excel</td>
      <td>abajo, desde lista</td>
      <td>Excel de resultados</td>
      <td>la lista, para descargar</td>
      <td>desde lista</td>
      <td>demostracion.results_excel; paginas/predecir.p...</td>
    </tr>
    <tr>
      <th>6</th>
      <td>resumen</td>
      <td>abajo, desde lista</td>
      <td>«Resumen del grupo»</td>
      <td>cifras del grupo cargado, distribución del rie...</td>
      <td>desde lista</td>
      <td>paginas/resumen.py</td>
    </tr>
    <tr>
      <th>7</th>
      <td>inicio</td>
      <td>lateral, junto a plantilla</td>
      <td>«Inicio»</td>
      <td>qué es, manual de uso, el modelo y la posibili...</td>
      <td>hacia plantilla</td>
      <td>paginas/inicio.py</td>
    </tr>
    <tr>
      <th>8</th>
      <td>rechazados</td>
      <td>lateral, junto a carga</td>
      <td>Filas rechazadas</td>
      <td>con su motivo; se corrigen y se vuelve a subir...</td>
      <td>desde carga</td>
      <td>preparacion.validate</td>
    </tr>
    <tr>
      <th>9</th>
      <td>modelo</td>
      <td>lateral, junto a riesgo</td>
      <td>Modelo guardado</td>
      <td>modelo elegido, sin variables financieras (not...</td>
      <td>hacia riesgo</td>
      <td>inferencia.load_model_a</td>
    </tr>
    <tr>
      <th>10</th>
      <td>prueba</td>
      <td>lateral, junto a lista</td>
      <td>Estudiantes de prueba</td>
      <td>fijan el umbral de riesgo alto (el 10 % de may...</td>
      <td>hacia lista</td>
      <td>demostracion.load_test_demo_table; demostracio...</td>
    </tr>
  </tbody>
</table>
</div>



    F9_flujo_fase_2: ancho real 16,2 cm
    FIGURAS_INFORME no está definida: F9_flujo_fase_2 se muestra, pero no se guarda



    
![png](8_1_figuras_informe_files/8_1_figuras_informe_34_1.png)
    


## F13. Arquitectura del proyecto

Los ocho pasos del Experimento A, de los datos de origen al prototipo, y el soporte común a todos ellos. Cada caja dice qué notebooks hacen el paso y, en negrita, su decisión metodológica; debajo, en gris, la carpeta de `data/` donde queda su resultado. Las cajas se leen en zigzag, siguiendo las flechas. La visualización va resaltada con el gris de la F9, y el recuadro de borde discontinuo es el flujo de estudiantes nuevos que la alimenta, detallado en la F9. Los nombres de los notebooks, carpetas y celdas de cada caja van en la columna `origen` del CSV.

**Lee:** nada nuevo de `data/`: las cifras son las ya calculadas en este notebook (secciones de F1, F2, F4 y F7) y los títulos de las páginas son los leídos en la sección de la F9.

**Comprobación:** las cifras de las cajas coinciden con las ya comprobadas en este notebook (4.424 estudiantes de 17 programas; 4.209 sin el programa 171, 3.367 de entrenamiento y 842 de prueba; 12 candidatos de 6 algoritmos; 73 de 734); cada notebook, carpeta y archivo citado existe; las cinco exportaciones de los notebooks 5.4 a 5.8 dicen que el modelo elegido no cambia; ninguna caja de los pasos lleva nombres de funciones o de archivos, y ningún texto se sale de su caja.

    Coinciden con las cifras ya comprobadas en este notebook: {'programas': 17, 'estudiantes_modelo': 4209, 'algoritmos': 6, 'formas_de_balanceo': 2, 'contactos_10': 73, 'estudiantes_prueba_periodo_2': 734}
    Notebooks, carpetas, archivos y conclusiones citados: encontrados





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>elemento</th>
      <th>titulo</th>
      <th>texto</th>
      <th>decision</th>
      <th>carpeta</th>
      <th>carpeta_data</th>
      <th>origen</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>paso_1</td>
      <td>1. Datos de origen</td>
      <td>Base pública de la UCI: 4.424 estudiantes de 1...</td>
      <td>Resultado original: Dropout, Enrolled, Graduat...</td>
      <td>01 Crudos</td>
      <td>data/01_raw/</td>
      <td>notebook 1; data/README.md; docs/decisiones_di...</td>
    </tr>
    <tr>
      <th>1</th>
      <td>paso_2</td>
      <td>2. Exploración y calidad</td>
      <td>Notebooks 1 a 3.3: tipos, faltantes, rangos y ...</td>
      <td>Se detecta un programa con error de registro, ...</td>
      <td>02 Intermedios</td>
      <td>data/02_intermediate/</td>
      <td>notebooks 1, 2 y 3.1 a 3.3; programa 171: note...</td>
    </tr>
    <tr>
      <th>2</th>
      <td>paso_3</td>
      <td>3. Base persona-periodo</td>
      <td>Notebook 4.1: un registro por semestre en ries...</td>
      <td>Evento: abandono académico temprano (primera n...</td>
      <td>03 Persona-periodo</td>
      <td>data/03_primary/</td>
      <td>notebook 4.1 (decisiones 3 a 5 y auditoría de ...</td>
    </tr>
    <tr>
      <th>3</th>
      <td>paso_4</td>
      <td>4. Variables</td>
      <td>Notebooks 3.4 y 4.2: reglas ajustadas solo con...</td>
      <td>Dos escenarios, sin y con variables financiera...</td>
      <td>04 Variables</td>
      <td>data/04_feature/</td>
      <td>notebooks 3.4 y 4.2; notebook 5.1, celda 22 (a...</td>
    </tr>
    <tr>
      <th>4</th>
      <td>paso_5</td>
      <td>5. Selección del modelo</td>
      <td>Notebooks 5.1 y 5.3: 12 candidatos (6 algoritm...</td>
      <td>Average Precision; gana el más simple dentro d...</td>
      <td>07 Resultados</td>
      <td>data/07_model_output/</td>
      <td>notebooks 5.1 y 5.3; F3 de este notebook (uci_...</td>
    </tr>
    <tr>
      <th>5</th>
      <td>paso_6</td>
      <td>6. Evaluación final</td>
      <td>Notebook 5.2: prueba evaluada una sola vez, co...</td>
      <td>Recall al 10 % (73 de 734): lo que bienestar p...</td>
      <td>06 Modelos y 07 Resultados</td>
      <td>data/06_models/; data/07_model_output/</td>
      <td>notebook 5.2; F4 de este notebook; «el modelo ...</td>
    </tr>
    <tr>
      <th>6</th>
      <td>paso_7</td>
      <td>7. Interpretación</td>
      <td>Notebook 6.1: SHAP por estudiante y por momento</td>
      <td>¿Funciona igual para hombres y mujeres? Área R...</td>
      <td>07 Resultados</td>
      <td>data/07_model_output/</td>
      <td>notebook 6.1 (secciones 5 y 13); F6 y F8 de es...</td>
    </tr>
    <tr>
      <th>7</th>
      <td>paso_8</td>
      <td>8. Visualización</td>
      <td>Prototipo Streamlit con tres páginas: «Inicio»...</td>
      <td>Solo lee el modelo guardado; nunca entrena</td>
      <td></td>
      <td></td>
      <td>notebooks/7-deploy/experimento_a_uci/app.py y ...</td>
    </tr>
    <tr>
      <th>8</th>
      <td>estudiantes_nuevos</td>
      <td>Estudiantes nuevos</td>
      <td>plantilla de Excel → validación, con el motivo...</td>
      <td></td>
      <td></td>
      <td></td>
      <td>plantilla.write_template; paginas/predecir.py ...</td>
    </tr>
    <tr>
      <th>9</th>
      <td>pie</td>
      <td></td>
      <td>En negrita, la decisión metodológica de cada p...</td>
      <td></td>
      <td></td>
      <td></td>
      <td></td>
    </tr>
    <tr>
      <th>10</th>
      <td>soporte</td>
      <td>Soporte común a todos los pasos: Código compar...</td>
      <td>src/desercion y src/pipelines: datos, métricas...</td>
      <td></td>
      <td></td>
      <td></td>
      <td>src/desercion/experimento_a/datos.py; src/dese...</td>
    </tr>
    <tr>
      <th>11</th>
      <td>soporte</td>
      <td>Soporte común a todos los pasos: Configuración</td>
      <td>conf/: variables del modelo y códigos válidos ...</td>
      <td></td>
      <td></td>
      <td></td>
      <td>conf</td>
    </tr>
    <tr>
      <th>12</th>
      <td>soporte</td>
      <td>Soporte común a todos los pasos: Calidad</td>
      <td>Pruebas automáticas (una parte corre sin data/...</td>
      <td></td>
      <td></td>
      <td></td>
      <td>tests; .pre-commit-config.yaml; .github/workfl...</td>
    </tr>
  </tbody>
</table>
</div>



    Ningún texto se sale de su caja


    F13_arquitectura: ancho real 16,2 cm
    FIGURAS_INFORME no está definida: F13_arquitectura se muestra, pero no se guarda



    
![png](8_1_figuras_informe_files/8_1_figuras_informe_37_2.png)
    


## 📖 Referencias

- Lundberg, S. M., y Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems, 30*.
- Nadeau, C., y Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281.
- Okabe, M., e Ito, K. (2008). *Color Universal Design (CUD): How to make figures and presentations that are friendly to colorblind people*. J*Fly.
- Realinho, V., Machado, J., Baptista, L., y Martins, M. V. (2022). Predicting student dropout and academic success. *Data, 7*(11), 146.
- Notebook 4.1: base persona-periodo y auditoría de la etiqueta.
- Notebook 5.2: evaluación final en el conjunto de prueba.
- Notebook 5.3: comparación ampliada y regla del error estándar.
- Notebook 6.1: interpretación y equidad.

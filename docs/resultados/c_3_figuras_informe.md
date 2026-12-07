> Exportación sin código del notebook [`notebooks/8-reports/experimento_c_uci/c_3_figuras_informe.ipynb`](../../notebooks/8-reports/experimento_c_uci/c_3_figuras_informe.ipynb). Ejecutado el 7 de diciembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# Experimento C (UCI) — c_3: Figuras del informe final

**Tesis:** Predicción de deserción universitaria con ML y XAI
**Dataset:** Predict Students' Dropout and Academic Success — UCI ML Repository
**Autor:** Mateo Soto
**Issue:** #107

### Descripción

Este notebook dibuja las figuras del Experimento C para el informe final. **Solo lee**: el modelo
guardado por el notebook c_1 y los 842 estudiantes reservados, con las funciones de
`pipelines.inference_pipeline.despliegue`, que tienen pruebas de equivalencia con el notebook c_2.
No entrena, no modifica el modelo y no escribe en `data/`.

Cada figura se guarda solo si la variable de entorno `FIGURAS_INFORME` indica una carpeta fuera de
`data/`: allí quedan un PNG a 300 dpi, un SVG y un CSV con los valores exactos que se grafican. Sin
la variable, las figuras se muestran pero no se guardan. El estilo común está en
`desercion.figuras`, el mismo de las figuras del Experimento A (archivado; etiqueta
`respaldo-antes-de-limpieza`).

Antes de cada figura, una celda calcula sus cifras desde variables del notebook y las compara con
las del notebook de origen. Si algo no coincide, la celda se detiene.

| Figura | Qué muestra | Origen |
| --- | --- | --- |
| N1 | Procedimiento del Experimento C: datos, partición, selección del modelo, evaluación única y aplicación | Notebooks c_1 y c_2 |
| N3 | Desertores alcanzados según el porcentaje contactado, con los cupos del 10, 20 y 30 % | Notebook c_2, sección 7 |
| N4 | Variable que más elevó el riesgo de cada estudiante de riesgo alto (cupo del 10 %), según SHAP | Notebook c_2, sección 4 |
| N6 | Las 10 variables con mayor importancia SHAP en los 842 reservados (promedio del tamaño de las piezas) | Notebook c_2, sección 4 |
| F13 | Arquitectura implementada: flujo de datos entre los notebooks y `data/`, código por etapas en `src/pipelines/` y soporte | Repositorio (`src/`, `conf/` y `data/`) y notebook c_1 |

## 📚 Librerías

    Pandas version: 3.0.6
    matplotlib version: 3.11.2
    FIGURAS_INFORME: no definida (no se guarda nada)


## Datos comunes

El modelo del c_1 y los 842 estudiantes reservados, leídos una sola vez. El orden de riesgo
(`deployment_ranking`) usa solo los puntajes; las etiquetas se leen aparte y solo sirven para
medir. Las piezas SHAP, sumadas por variable original, son las del c_2 (sección 4) y las usan la
N4 y la N6.

El modelo avisa «Found unknown categories» porque 11 valores de los 842 no aparecieron al
entrenar; los trata como «poco frecuentes», como en el c_2. El aviso se silencia solo en esta celda.




    {'estudiantes': 842, 'desertores': 268, 'variables': 30}



## N3. Cupos de atención con los 842 reservados

Si el equipo de bienestar contacta a los estudiantes de mayor a menor riesgo, ¿qué porcentaje de
todos los desertores alcanza? La curva recorre la lista completa; los puntos marcan los cupos del
10, 20 y 30 %. Los umbrales de cada cupo se calculan solo con los puntajes (`quota_thresholds` no
recibe las etiquetas); las etiquetas solo cuentan cuántos de los contactados desertaron.

Dos referencias:

- **Máximo posible:** que todos los contactados fueran desertores. Con 253 contactos (30 %) y 268
  desertores, como mucho se alcanzan 253 de 268.
- **Azar:** contactar a estudiantes al azar alcanza, en promedio, el mismo porcentaje de
  desertores que de estudiantes contactados.

Las cifras de cada cupo salen de `quota_results`, la función con pruebas de equivalencia con el
c_2, y se comprueban contra las del c_2. La curva completa debe coincidir con esa función en los
tres cupos.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>contactados</th>
      <th>porcentaje_contactados</th>
      <th>modelo</th>
      <th>maximo_posible</th>
      <th>azar</th>
      <th>cupo</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>84</th>
      <td>84</td>
      <td>9.976247</td>
      <td>30.970149</td>
      <td>31.343284</td>
      <td>9.976247</td>
      <td>0.1</td>
    </tr>
    <tr>
      <th>168</th>
      <td>168</td>
      <td>19.952494</td>
      <td>55.223881</td>
      <td>62.686567</td>
      <td>19.952494</td>
      <td>0.2</td>
    </tr>
    <tr>
      <th>253</th>
      <td>253</td>
      <td>30.047506</td>
      <td>74.626866</td>
      <td>94.402985</td>
      <td>30.047506</td>
      <td>0.3</td>
    </tr>
  </tbody>
</table>
</div>



    N3_cupos_de_atencion: ancho real 16,0 cm
    FIGURAS_INFORME no está definida: N3_cupos_de_atencion se muestra, pero no se guarda



    
![png](c_3_figuras_informe_files/c_3_figuras_informe_9_1.png)
    


## N4. Factor de mayor peso en los estudiantes de riesgo alto

Con el cupo principal (10 %), ¿qué variable elevó más el riesgo de cada estudiante de riesgo alto?
Para cada estudiante, el primer factor es la variable con la pieza SHAP positiva más grande
(`top_factors`, la misma función del c_2 y de la aplicación); las barras cuentan cuántos
estudiantes tienen cada variable como primer factor. Los nombres en español son los de la
aplicación (`plantilla.VARIABLE_LABELS`).

El riesgo alto sale del umbral del cupo, calculado solo con los puntajes. Las cifras se comprueban
contra las del c_2 y, además, contra `main_factor_counts`, la función del «Resumen del grupo» de la
aplicación.

En cada barra, la variable tiene el mismo valor en todos sus estudiantes, y la etiqueta lo
muestra: la celda siguiente lo comprueba.

    De los 84 estudiantes de riesgo alto, 69 no aprobaron ninguna materia en el primer semestre y 50 no tienen la matrícula al día; de los 842 reservados, 91 no la tienen al día.





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>variable</th>
      <th>nombre</th>
      <th>valor</th>
      <th>estudiantes</th>
      <th>etiqueta</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Curricular units 1st sem (approved)</td>
      <td>Materias aprobadas en el primer semestre</td>
      <td>0.0</td>
      <td>38</td>
      <td>Materias aprobadas en el primer semestre: 0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Tuition fees up to date</td>
      <td>Pago de la matrícula al día</td>
      <td>0.0</td>
      <td>26</td>
      <td>Pago de la matrícula al día: No</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Curricular units 1st sem (evaluations)</td>
      <td>Evaluaciones presentadas en el primer semestre</td>
      <td>0.0</td>
      <td>20</td>
      <td>Evaluaciones presentadas en el primer semestre: 0</td>
    </tr>
  </tbody>
</table>
</div>



    N4_factor_mayor_peso_riesgo_alto: ancho real 16,1 cm
    FIGURAS_INFORME no está definida: N4_factor_mayor_peso_riesgo_alto se muestra, pero no se guarda



    
![png](c_3_figuras_informe_files/c_3_figuras_informe_12_1.png)
    


## N1. Procedimiento del Experimento C

Diagrama de cajas, de los datos a la aplicación, con la misma convención de bordes de la F2 del
Experimento A (archivado; etiqueta `respaldo-antes-de-limpieza`): borde fino si el paso no usa los 842 reservados, grueso si los usa una sola vez y
discontinuo si reutiliza sus resultados sin cambiar el modelo.

Ninguna cifra se escribe a mano:

- estudiantes y desertores, del archivo tipado (`data/02_intermediate/uci_dropout_typed.parquet`)
  y de las etiquetas de los 842 reservados (`test_salidas.csv`, que se cruzan con el archivo tipado);
- partición, validación cruzada, algoritmos, preprocesamientos y rejillas, del código del c_1
  leído con `ast`, sin ejecutarlo;
- perillas del modelo, del modelo guardado (`model_description`);
- umbral de 0,5, atado a la decisión del modelo (`predict`) sobre los 842;
- cupos, de `despliegue.QUOTAS`.

El modelo elegido se reentrena con todo el entrenamiento. En el c_1 (celdas contadas desde 0),
`GridSearchCV` con `refit="f1_desercion"` (celda 36) deja en `pipelines[nombre]` el
`best_estimator_` reentrenado con los datos de entrenamiento; la celda 58 («6. Modelo final
(entrenado con el 80 %)») lo explica y la celda 59 guarda el del elegido
(`modelo_final = pipelines[nombre_elegido]`). Que el modelo no se modificó después lo respaldan el
c_2 y `despliegue.py`, que solo predicen.

    Funciones de los diagramas listas


    Coinciden con los notebooks c_1 y c_2: {'programa_excluido': '171', 'estudiantes': 4209, 'desertores': 1339, 'entrenamiento': 3367, 'desertores_entrenamiento': 1071, 'reservados': 842, 'desertores_reservados': 268, 'porcentaje_reservado': 20, 'semilla': 42, 'pliegues': 10, 'algoritmos': 6, 'preprocesamientos': 2, 'candidatos': 12, 'combinaciones': 353, 'configuraciones': 706, 'frecuencia_minima': 30, 'modelo': {'algoritmo': 'XGBClassifier', 'balanceo': 'SMOTENC', 'arboles': 800, 'profundidad': 2, 'velocidad': 0.05, 'peso_minimo': 1}, 'umbral': 0.5, 'cupos': (0.1, 0.2, 0.3)}





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>paso</th>
      <th>titulo</th>
      <th>texto</th>
      <th>borde</th>
      <th>rotulo</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>1. Datos</td>
      <td>Notebook c_1: 4.209 estudiantes de la UCI, sin...</td>
      <td>sin_prueba</td>
      <td>Antes de separar: todos los estudiantes</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>2. Partición estratificada 80/20, semilla 42</td>
      <td>Entrenamiento: 3.367 estudiantes (1.071 desert...</td>
      <td>sin_prueba</td>
      <td>Aparta los 842 sin mirarlos</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>3. Validación cruzada estratificada de 10 plie...</td>
      <td>12 candidatos: 6 algoritmos (Decision Tree, Ra...</td>
      <td>sin_prueba</td>
      <td>Solo los 3.367 de entrenamiento</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>4. Regla de selección en tres etapas</td>
      <td>1) F1, con las pruebas de Friedman y Nemenyi; ...</td>
      <td>sin_prueba</td>
      <td>Solo los 3.367 de entrenamiento</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>5. Modelo elegido: XGBoost con SMOTENC</td>
      <td>800 árboles, profundidad 2, tasa de aprendizaj...</td>
      <td>sin_prueba</td>
      <td>Solo los 3.367 de entrenamiento</td>
    </tr>
    <tr>
      <th>5</th>
      <td>6</td>
      <td>6. Evaluación única con los 842 reservados</td>
      <td>Notebook c_2: decisión del modelo con umbral d...</td>
      <td>prueba_una_vez</td>
      <td>Usa los 842, una sola vez</td>
    </tr>
    <tr>
      <th>6</th>
      <td>7</td>
      <td>7. Aplicación</td>
      <td>Lista ordenada por riesgo, sin porcentajes; cu...</td>
      <td>reutiliza_prueba</td>
      <td>Usa los umbrales fijados con los 842; no cambi...</td>
    </tr>
  </tbody>
</table>
</div>



    Ningún texto se sale de su caja


    N1_procedimiento_experimento_c: ancho real 16,2 cm
    FIGURAS_INFORME no está definida: N1_procedimiento_experimento_c se muestra, pero no se guarda



    
![png](c_3_figuras_informe_files/c_3_figuras_informe_16_2.png)
    


## N6. Importancia SHAP en los 842 reservados

¿Qué variables pesan más, en general, en el riesgo que calcula el modelo? Para cada variable
original, el promedio del tamaño de su pieza SHAP (el valor absoluto, sin importar si sube o baja
el riesgo) en los 842 estudiantes reservados. Las piezas son las de la celda 5 (`shap_pieces`, la
función del c_2 y de la aplicación): las columnas del one-hot, también las de «poco frecuentes», ya
están sumadas en su variable. Se muestran las 10 primeras de las 30, con los nombres en español de
la aplicación (`plantilla.VARIABLE_LABELS`); el CSV guarda las 30 y marca las 10 de la figura.

Las piezas están en la escala interna del modelo (log-odds), no en porcentajes. Como el modelo
aprendió con SMOTENC, su puntaje está inflado; aquí solo se comparan las variables entre sí.

No hay cifras de referencia en el c_2 para esta figura: se comprueba su estructura (842
estudiantes, 30 variables, valores no negativos, orden descendente y sin empate en el límite de las
10 primeras).

    Las 10 primeras suman el 74,1 % de la importancia total de las 30 variables.





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>puesto</th>
      <th>variable</th>
      <th>etiqueta</th>
      <th>importancia</th>
      <th>primeras</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>Curricular units 1st sem (approved)</td>
      <td>Materias aprobadas en el primer semestre</td>
      <td>1.303276</td>
      <td>True</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>Tuition fees up to date</td>
      <td>Pago de la matrícula al día</td>
      <td>0.419765</td>
      <td>True</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>Age at enrollment</td>
      <td>Edad al ingresar</td>
      <td>0.379034</td>
      <td>True</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>Curricular units 1st sem (grade)</td>
      <td>Nota promedio del primer semestre (escala de 0...</td>
      <td>0.333077</td>
      <td>True</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>Curricular units 1st sem (enrolled)</td>
      <td>Materias inscritas en el primer semestre</td>
      <td>0.326289</td>
      <td>True</td>
    </tr>
    <tr>
      <th>5</th>
      <td>6</td>
      <td>Course</td>
      <td>Programa académico</td>
      <td>0.283510</td>
      <td>True</td>
    </tr>
    <tr>
      <th>6</th>
      <td>7</td>
      <td>Scholarship holder</td>
      <td>Becado</td>
      <td>0.261261</td>
      <td>True</td>
    </tr>
    <tr>
      <th>7</th>
      <td>8</td>
      <td>Curricular units 1st sem (credited)</td>
      <td>Materias homologadas en el primer semestre</td>
      <td>0.255157</td>
      <td>True</td>
    </tr>
    <tr>
      <th>8</th>
      <td>9</td>
      <td>Unemployment rate</td>
      <td>Tasa de desempleo del país en el año de su coh...</td>
      <td>0.231222</td>
      <td>True</td>
    </tr>
    <tr>
      <th>9</th>
      <td>10</td>
      <td>Curricular units 1st sem (evaluations)</td>
      <td>Evaluaciones presentadas en el primer semestre</td>
      <td>0.202222</td>
      <td>True</td>
    </tr>
  </tbody>
</table>
</div>



    N6_importancia_shap_842: ancho real 16,0 cm
    FIGURAS_INFORME no está definida: N6_importancia_shap_842 se muestra, pero no se guarda



    
![png](c_3_figuras_informe_files/c_3_figuras_informe_19_1.png)
    


## F13. Arquitectura implementada del Experimento C

¿Dónde vive cada parte en el repositorio? La N1 responde cómo se construyó y evaluó el modelo; la
F13, dónde está cada parte. Tiene tres franjas: el flujo de datos (qué escribe cada notebook en
`data/`), el código por etapas de `src/pipelines/` y el soporte (`src/desercion/`, `conf/` y las
herramientas de calidad).

Ninguna ruta se escribe sin comprobarla:

- las carpetas de `data/`, `src/` y `conf/` que aparecen en la figura deben existir, y
  `training_pipeline/` debe seguir siendo un esqueleto (solo `__init__.py`);
- las lecturas del modelo y de los 842 reservados salen de las rutas de `despliegue.py`
  (`MODEL_FILE`, `INPUTS_FILE` y `LABELS_FILE`); las entradas y las etiquetas están en la misma
  carpeta;
- la dependencia de preparación hacia inferencia sale de las importaciones de `plantilla.py`,
  leídas con `ast`: importa las rutas (`DATA_DIR` y `PROJECT_DIR`) y los datos de ejemplo
  (`load_deployment_students`).

Las cifras son las de la N1. El conjunto 697 de la UCI viene de
`docs/decisiones_diseno_experimento_c.md` y el número de pruebas, de `uv run pytest` en la
Issue 115; ninguno de los dos se puede leer desde el notebook.

La aplicación no usa lo que escribe el c_2, así que no hay flecha entre ellos. La figura no
muestra los nombres de archivo de la aplicación, el Experimento B ni las figuras de este notebook.

    Ningún texto se sale de su caja


    F13_arquitectura_implementada: ancho real 16,2 cm
    FIGURAS_INFORME no está definida: F13_arquitectura_implementada se muestra, pero no se guarda



    
![png](c_3_figuras_informe_files/c_3_figuras_informe_21_2.png)
    


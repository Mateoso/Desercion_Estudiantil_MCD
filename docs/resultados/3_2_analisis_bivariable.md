> Exportación sin código del notebook [`notebooks/3-analysis/uci/3_2_analisis_bivariable.ipynb`](../../notebooks/3-analysis/uci/3_2_analisis_bivariable.ipynb). Ejecutado el 10 de diciembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# Datos UCI — Paso 3.2: Análisis Bivariable

**Tesis:** Predicción de deserción universitaria con ML
**Dataset:** Predict Students' Dropout and Academic Success — UCI ML Repository
**Autor:** Mateo Soto

> **Nota (diciembre de 2026).** Este notebook usa la variable objetivo original de la UCI, la misma
> del modelo predictivo (Experimento C). Las notas de octubre de 2026 se refieren a la primera
> versión del estudio, conservada en la etiqueta
> [`respaldo-antes-de-limpieza`](https://github.com/Mateoso/Desercion_Estudiantil_MCD/tree/respaldo-antes-de-limpieza),
> donde están los documentos y notebooks que citan.

> **🔄 Actualización (octubre de 2026).** Este notebook cruza las variables con la variable
> objetivo original (deserción en algún momento de la carrera). El diseño actual predice si un
> estudiante dejará de aprobar en el **segundo semestre** (`docs/decisiones_diseno_experimento_a.md`).
>
> - **Sigue vigente:** la resolución de la fuga temporal del 2do semestre (origen del rediseño),
>   la matriz de correlaciones de Spearman y los cruces entre variables que no involucran la
>   variable objetivo.
> - **Superado o por revisar:** todas las relaciones con la variable objetivo. Cada hallazgo
>   tiene una nota junto al texto original; la versión vigente está en el notebook 3.4.

### Description

Análisis de relaciones entre pares de variables, priorizando `Target`.
Dado que el dataset tiene 19 numéricas × 19 categóricas (frente a las
4×3 del ejemplo de referencia), se adapta la estructura oficial así:

- **Target vs Numérica / Target vs Categórica**: exhaustivo (38 pares),
  con funciones reutilizables y test estadístico formal.
- **Numérica vs Numérica**: matriz de correlación de Spearman (no
  exhaustivo par por par — 171 combinaciones sería inviable e inútil).
- **Categórica vs Categórica / Categórica vs Numérica**: subconjunto
  justificado de 12 pares, no las 532 combinaciones posibles.

**Objetivo central de este paso**: resolver formalmente, con evidencia
estadística, la hipótesis de leakage temporal sobre `Curricular units
2nd sem (*)` documentada desde el Paso 1.

    Python version:  3.12.13 (main, Jul 23 2026, 14:43:28) [Clang 22.1.3 ]
    Pandas version:  3.0.6


### 💾 Load data

    <class 'pandas.DataFrame'>
    RangeIndex: 4424 entries, 0 to 4423
    Data columns (total 39 columns):
     #   Column                                          Non-Null Count  Dtype   
    ---  ------                                          --------------  -----   
     0   Marital status                                  4424 non-null   category
     1   Application mode                                4424 non-null   category
     2   Application order                               4424 non-null   int8    
     3   Course                                          4424 non-null   category
     4   Daytime/evening attendance                      4424 non-null   bool    
     5   Previous qualification                          4424 non-null   category
     6   Previous qualification (grade)                  4424 non-null   float64 
     7   Nacionality                                     4424 non-null   category
     8   Mother's qualification                          4294 non-null   category
     9   Father's qualification                          4312 non-null   category
     10  Mother's occupation                             4424 non-null   category
     11  Father's occupation                             4424 non-null   category
     12  Admission grade                                 4424 non-null   float64 
     13  Displaced                                       4424 non-null   bool    
     14  Educational special needs                       4424 non-null   bool    
     15  Debtor                                          4424 non-null   bool    
     16  Tuition fees up to date                         4424 non-null   bool    
     17  Gender                                          4424 non-null   category
     18  Scholarship holder                              4424 non-null   bool    
     19  Age at enrollment                               4424 non-null   int8    
     20  International                                   4424 non-null   bool    
     21  Curricular units 1st sem (credited)             4424 non-null   int8    
     22  Curricular units 1st sem (enrolled)             4424 non-null   int8    
     23  Curricular units 1st sem (evaluations)          4424 non-null   int8    
     24  Curricular units 1st sem (approved)             4424 non-null   int8    
     25  Curricular units 1st sem (grade)                4424 non-null   float64 
     26  Curricular units 1st sem (without evaluations)  4424 non-null   int8    
     27  Curricular units 2nd sem (credited)             4424 non-null   int8    
     28  Curricular units 2nd sem (enrolled)             4424 non-null   int8    
     29  Curricular units 2nd sem (evaluations)          4424 non-null   int8    
     30  Curricular units 2nd sem (approved)             4424 non-null   int8    
     31  Curricular units 2nd sem (grade)                4424 non-null   float64 
     32  Curricular units 2nd sem (without evaluations)  4424 non-null   int8    
     33  Unemployment rate                               4424 non-null   float64 
     34  Inflation rate                                  4424 non-null   float64 
     35  GDP                                             4424 non-null   float64 
     36  Target                                          4424 non-null   category
     37  mothers_qualification_unknown                   4424 non-null   bool    
     38  fathers_qualification_unknown                   4424 non-null   bool    
    dtypes: bool(9), category(11), float64(7), int8(12)
    memory usage: 382.5 KB


### 📊 Data description




    Mother's qualification    130
    Father's qualification    112
    dtype: int64



Target Variable = `Target`

> **🔄 Actualización (octubre de 2026).** Los cruces de este notebook usan la variable objetivo
> original. Con la variable objetivo vigente se repiten en el notebook 3.4, solo con el conjunto
> de entrenamiento.

## 📈 Bivariate Analysis

### Target vs Numerical Variables

    
    ============================================================
    Target vs Application order
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_1.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_2.png)
    


    Kruskal-Wallis H = 47.304, p-value = 0.0000
    
    ============================================================
    Target vs Previous qualification (grade)
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_4.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_5.png)
    


    Kruskal-Wallis H = 63.677, p-value = 0.0000
    
    ============================================================
    Target vs Admission grade
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_7.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_8.png)
    


    Kruskal-Wallis H = 73.235, p-value = 0.0000
    
    ============================================================
    Target vs Age at enrollment
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_10.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_11.png)
    


    Kruskal-Wallis H = 375.107, p-value = 0.0000
    
    ============================================================
    Target vs Curricular units 1st sem (credited)
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_13.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_14.png)
    


    Kruskal-Wallis H = 2.408, p-value = 0.3000
    
    ============================================================
    Target vs Curricular units 1st sem (enrolled)
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_16.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_17.png)
    


    Kruskal-Wallis H = 246.617, p-value = 0.0000
    
    ============================================================
    Target vs Curricular units 1st sem (evaluations)
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_19.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_20.png)
    


    Kruskal-Wallis H = 130.659, p-value = 0.0000
    
    ============================================================
    Target vs Curricular units 1st sem (approved)
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_22.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_23.png)
    


    Kruskal-Wallis H = 1561.739, p-value = 0.0000
    
    ============================================================
    Target vs Curricular units 1st sem (grade)
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_25.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_26.png)
    


    Kruskal-Wallis H = 1094.186, p-value = 0.0000
    
    ============================================================
    Target vs Curricular units 1st sem (without evaluations)
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_28.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_29.png)
    


    Kruskal-Wallis H = 32.607, p-value = 0.0000
    
    ============================================================
    Target vs Curricular units 2nd sem (credited)
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_31.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_32.png)
    


    Kruskal-Wallis H = 7.125, p-value = 0.0284
    
    ============================================================
    Target vs Curricular units 2nd sem (enrolled)
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_34.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_35.png)
    


    Kruskal-Wallis H = 270.732, p-value = 0.0000
    
    ============================================================
    Target vs Curricular units 2nd sem (evaluations)
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_37.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_38.png)
    


    Kruskal-Wallis H = 182.946, p-value = 0.0000
    
    ============================================================
    Target vs Curricular units 2nd sem (approved)
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_40.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_41.png)
    


    Kruskal-Wallis H = 1892.276, p-value = 0.0000
    
    ============================================================
    Target vs Curricular units 2nd sem (grade)
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_43.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_44.png)
    


    Kruskal-Wallis H = 1390.731, p-value = 0.0000
    
    ============================================================
    Target vs Curricular units 2nd sem (without evaluations)
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_46.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_47.png)
    


    Kruskal-Wallis H = 38.743, p-value = 0.0000
    
    ============================================================
    Target vs Unemployment rate
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_49.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_50.png)
    


    Kruskal-Wallis H = 12.881, p-value = 0.0016
    
    ============================================================
    Target vs Inflation rate
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_52.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_53.png)
    


    Kruskal-Wallis H = 2.438, p-value = 0.2956
    
    ============================================================
    Target vs GDP
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_55.png)
    



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_14_56.png)
    


    Kruskal-Wallis H = 14.411, p-value = 0.0007


### Target vs Categorical Variables

    
    ============================================================
    Target vs Marital status
    ============================================================



<table id="T_34fdf">
  <caption>Target vs Marital status</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_34fdf_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_34fdf_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_34fdf_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_34fdf_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Marital status</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_34fdf_level0_row0" class="row_heading level0 row0" >1</th>
      <td id="T_34fdf_row0_col0" class="data row0 col0" >1184</td>
      <td id="T_34fdf_row0_col1" class="data row0 col1" >720</td>
      <td id="T_34fdf_row0_col2" class="data row0 col2" >2015</td>
      <td id="T_34fdf_row0_col3" class="data row0 col3" >3919</td>
    </tr>
    <tr>
      <th id="T_34fdf_level0_row1" class="row_heading level0 row1" >2</th>
      <td id="T_34fdf_row1_col0" class="data row1 col0" >179</td>
      <td id="T_34fdf_row1_col1" class="data row1 col1" >52</td>
      <td id="T_34fdf_row1_col2" class="data row1 col2" >148</td>
      <td id="T_34fdf_row1_col3" class="data row1 col3" >379</td>
    </tr>
    <tr>
      <th id="T_34fdf_level0_row2" class="row_heading level0 row2" >3</th>
      <td id="T_34fdf_row2_col0" class="data row2 col0" >1</td>
      <td id="T_34fdf_row2_col1" class="data row2 col1" >2</td>
      <td id="T_34fdf_row2_col2" class="data row2 col2" >1</td>
      <td id="T_34fdf_row2_col3" class="data row2 col3" >4</td>
    </tr>
    <tr>
      <th id="T_34fdf_level0_row3" class="row_heading level0 row3" >4</th>
      <td id="T_34fdf_row3_col0" class="data row3 col0" >42</td>
      <td id="T_34fdf_row3_col1" class="data row3 col1" >16</td>
      <td id="T_34fdf_row3_col2" class="data row3 col2" >33</td>
      <td id="T_34fdf_row3_col3" class="data row3 col3" >91</td>
    </tr>
    <tr>
      <th id="T_34fdf_level0_row4" class="row_heading level0 row4" >5</th>
      <td id="T_34fdf_row4_col0" class="data row4 col0" >11</td>
      <td id="T_34fdf_row4_col1" class="data row4 col1" >3</td>
      <td id="T_34fdf_row4_col2" class="data row4 col2" >11</td>
      <td id="T_34fdf_row4_col3" class="data row4 col3" >25</td>
    </tr>
    <tr>
      <th id="T_34fdf_level0_row5" class="row_heading level0 row5" >6</th>
      <td id="T_34fdf_row5_col0" class="data row5 col0" >4</td>
      <td id="T_34fdf_row5_col1" class="data row5 col1" >1</td>
      <td id="T_34fdf_row5_col2" class="data row5 col2" >1</td>
      <td id="T_34fdf_row5_col3" class="data row5 col3" >6</td>
    </tr>
    <tr>
      <th id="T_34fdf_level0_row6" class="row_heading level0 row6" >All</th>
      <td id="T_34fdf_row6_col0" class="data row6 col0" >1421</td>
      <td id="T_34fdf_row6_col1" class="data row6 col1" >794</td>
      <td id="T_34fdf_row6_col2" class="data row6 col2" >2209</td>
      <td id="T_34fdf_row6_col3" class="data row6 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>Marital status</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>30.212</td>
      <td>18.372</td>
      <td>51.416</td>
    </tr>
    <tr>
      <th>2</th>
      <td>47.230</td>
      <td>13.720</td>
      <td>39.050</td>
    </tr>
    <tr>
      <th>3</th>
      <td>25.000</td>
      <td>50.000</td>
      <td>25.000</td>
    </tr>
    <tr>
      <th>4</th>
      <td>46.154</td>
      <td>17.582</td>
      <td>36.264</td>
    </tr>
    <tr>
      <th>5</th>
      <td>44.000</td>
      <td>12.000</td>
      <td>44.000</td>
    </tr>
    <tr>
      <th>6</th>
      <td>66.667</td>
      <td>16.667</td>
      <td>16.667</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_3.png)
    


    Chi-cuadrado = 63.439, p-value = 0.0000, dof = 10
    
    ============================================================
    Target vs Application mode
    ============================================================



<table id="T_e5b71">
  <caption>Target vs Application mode</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_e5b71_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_e5b71_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_e5b71_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_e5b71_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Application mode</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_e5b71_level0_row0" class="row_heading level0 row0" >1</th>
      <td id="T_e5b71_row0_col0" class="data row0 col0" >345</td>
      <td id="T_e5b71_row0_col1" class="data row0 col1" >300</td>
      <td id="T_e5b71_row0_col2" class="data row0 col2" >1063</td>
      <td id="T_e5b71_row0_col3" class="data row0 col3" >1708</td>
    </tr>
    <tr>
      <th id="T_e5b71_level0_row1" class="row_heading level0 row1" >16</th>
      <td id="T_e5b71_row1_col0" class="data row1 col0" >5</td>
      <td id="T_e5b71_row1_col1" class="data row1 col1" >8</td>
      <td id="T_e5b71_row1_col2" class="data row1 col2" >25</td>
      <td id="T_e5b71_row1_col3" class="data row1 col3" >38</td>
    </tr>
    <tr>
      <th id="T_e5b71_level0_row2" class="row_heading level0 row2" >17</th>
      <td id="T_e5b71_row2_col0" class="data row2 col0" >256</td>
      <td id="T_e5b71_row2_col1" class="data row2 col1" >159</td>
      <td id="T_e5b71_row2_col2" class="data row2 col2" >457</td>
      <td id="T_e5b71_row2_col3" class="data row2 col3" >872</td>
    </tr>
    <tr>
      <th id="T_e5b71_level0_row3" class="row_heading level0 row3" >18</th>
      <td id="T_e5b71_row3_col0" class="data row3 col0" >45</td>
      <td id="T_e5b71_row3_col1" class="data row3 col1" >16</td>
      <td id="T_e5b71_row3_col2" class="data row3 col2" >63</td>
      <td id="T_e5b71_row3_col3" class="data row3 col3" >124</td>
    </tr>
    <tr>
      <th id="T_e5b71_level0_row4" class="row_heading level0 row4" >39</th>
      <td id="T_e5b71_row4_col0" class="data row4 col0" >435</td>
      <td id="T_e5b71_row4_col1" class="data row4 col1" >121</td>
      <td id="T_e5b71_row4_col2" class="data row4 col2" >229</td>
      <td id="T_e5b71_row4_col3" class="data row4 col3" >785</td>
    </tr>
    <tr>
      <th id="T_e5b71_level0_row5" class="row_heading level0 row5" >42</th>
      <td id="T_e5b71_row5_col0" class="data row5 col0" >34</td>
      <td id="T_e5b71_row5_col1" class="data row5 col1" >11</td>
      <td id="T_e5b71_row5_col2" class="data row5 col2" >32</td>
      <td id="T_e5b71_row5_col3" class="data row5 col3" >77</td>
    </tr>
    <tr>
      <th id="T_e5b71_level0_row6" class="row_heading level0 row6" >43</th>
      <td id="T_e5b71_row6_col0" class="data row6 col0" >115</td>
      <td id="T_e5b71_row6_col1" class="data row6 col1" >75</td>
      <td id="T_e5b71_row6_col2" class="data row6 col2" >122</td>
      <td id="T_e5b71_row6_col3" class="data row6 col3" >312</td>
    </tr>
    <tr>
      <th id="T_e5b71_level0_row7" class="row_heading level0 row7" >44</th>
      <td id="T_e5b71_row7_col0" class="data row7 col0" >63</td>
      <td id="T_e5b71_row7_col1" class="data row7 col1" >56</td>
      <td id="T_e5b71_row7_col2" class="data row7 col2" >94</td>
      <td id="T_e5b71_row7_col3" class="data row7 col3" >213</td>
    </tr>
    <tr>
      <th id="T_e5b71_level0_row8" class="row_heading level0 row8" >51</th>
      <td id="T_e5b71_row8_col0" class="data row8 col0" >20</td>
      <td id="T_e5b71_row8_col1" class="data row8 col1" >13</td>
      <td id="T_e5b71_row8_col2" class="data row8 col2" >26</td>
      <td id="T_e5b71_row8_col3" class="data row8 col3" >59</td>
    </tr>
    <tr>
      <th id="T_e5b71_level0_row9" class="row_heading level0 row9" >7</th>
      <td id="T_e5b71_row9_col0" class="data row9 col0" >85</td>
      <td id="T_e5b71_row9_col1" class="data row9 col1" >7</td>
      <td id="T_e5b71_row9_col2" class="data row9 col2" >47</td>
      <td id="T_e5b71_row9_col3" class="data row9 col3" >139</td>
    </tr>
    <tr>
      <th id="T_e5b71_level0_row10" class="row_heading level0 row10" >Otros</th>
      <td id="T_e5b71_row10_col0" class="data row10 col0" >18</td>
      <td id="T_e5b71_row10_col1" class="data row10 col1" >28</td>
      <td id="T_e5b71_row10_col2" class="data row10 col2" >51</td>
      <td id="T_e5b71_row10_col3" class="data row10 col3" >97</td>
    </tr>
    <tr>
      <th id="T_e5b71_level0_row11" class="row_heading level0 row11" >All</th>
      <td id="T_e5b71_row11_col0" class="data row11 col0" >1421</td>
      <td id="T_e5b71_row11_col1" class="data row11 col1" >794</td>
      <td id="T_e5b71_row11_col2" class="data row11 col2" >2209</td>
      <td id="T_e5b71_row11_col3" class="data row11 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>Application mode</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>20.199</td>
      <td>17.564</td>
      <td>62.237</td>
    </tr>
    <tr>
      <th>16</th>
      <td>13.158</td>
      <td>21.053</td>
      <td>65.789</td>
    </tr>
    <tr>
      <th>17</th>
      <td>29.358</td>
      <td>18.234</td>
      <td>52.408</td>
    </tr>
    <tr>
      <th>18</th>
      <td>36.290</td>
      <td>12.903</td>
      <td>50.806</td>
    </tr>
    <tr>
      <th>39</th>
      <td>55.414</td>
      <td>15.414</td>
      <td>29.172</td>
    </tr>
    <tr>
      <th>42</th>
      <td>44.156</td>
      <td>14.286</td>
      <td>41.558</td>
    </tr>
    <tr>
      <th>43</th>
      <td>36.859</td>
      <td>24.038</td>
      <td>39.103</td>
    </tr>
    <tr>
      <th>44</th>
      <td>29.577</td>
      <td>26.291</td>
      <td>44.131</td>
    </tr>
    <tr>
      <th>51</th>
      <td>33.898</td>
      <td>22.034</td>
      <td>44.068</td>
    </tr>
    <tr>
      <th>7</th>
      <td>61.151</td>
      <td>5.036</td>
      <td>33.813</td>
    </tr>
    <tr>
      <th>Otros</th>
      <td>18.557</td>
      <td>28.866</td>
      <td>52.577</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_7.png)
    


    Chi-cuadrado = 443.649, p-value = 0.0000, dof = 20
    
    ============================================================
    Target vs Course
    ============================================================



<table id="T_c329f">
  <caption>Target vs Course</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_c329f_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_c329f_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_c329f_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_c329f_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Course</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_c329f_level0_row0" class="row_heading level0 row0" >171</th>
      <td id="T_c329f_row0_col0" class="data row0 col0" >82</td>
      <td id="T_c329f_row0_col1" class="data row0 col1" >37</td>
      <td id="T_c329f_row0_col2" class="data row0 col2" >96</td>
      <td id="T_c329f_row0_col3" class="data row0 col3" >215</td>
    </tr>
    <tr>
      <th id="T_c329f_level0_row1" class="row_heading level0 row1" >9070</th>
      <td id="T_c329f_row1_col0" class="data row1 col0" >51</td>
      <td id="T_c329f_row1_col1" class="data row1 col1" >42</td>
      <td id="T_c329f_row1_col2" class="data row1 col2" >133</td>
      <td id="T_c329f_row1_col3" class="data row1 col3" >226</td>
    </tr>
    <tr>
      <th id="T_c329f_level0_row2" class="row_heading level0 row2" >9085</th>
      <td id="T_c329f_row2_col0" class="data row2 col0" >90</td>
      <td id="T_c329f_row2_col1" class="data row2 col1" >75</td>
      <td id="T_c329f_row2_col2" class="data row2 col2" >172</td>
      <td id="T_c329f_row2_col3" class="data row2 col3" >337</td>
    </tr>
    <tr>
      <th id="T_c329f_level0_row3" class="row_heading level0 row3" >9147</th>
      <td id="T_c329f_row3_col0" class="data row3 col0" >134</td>
      <td id="T_c329f_row3_col1" class="data row3 col1" >108</td>
      <td id="T_c329f_row3_col2" class="data row3 col2" >138</td>
      <td id="T_c329f_row3_col3" class="data row3 col3" >380</td>
    </tr>
    <tr>
      <th id="T_c329f_level0_row4" class="row_heading level0 row4" >9238</th>
      <td id="T_c329f_row4_col0" class="data row4 col0" >65</td>
      <td id="T_c329f_row4_col1" class="data row4 col1" >42</td>
      <td id="T_c329f_row4_col2" class="data row4 col2" >248</td>
      <td id="T_c329f_row4_col3" class="data row4 col3" >355</td>
    </tr>
    <tr>
      <th id="T_c329f_level0_row5" class="row_heading level0 row5" >9254</th>
      <td id="T_c329f_row5_col0" class="data row5 col0" >96</td>
      <td id="T_c329f_row5_col1" class="data row5 col1" >41</td>
      <td id="T_c329f_row5_col2" class="data row5 col2" >115</td>
      <td id="T_c329f_row5_col3" class="data row5 col3" >252</td>
    </tr>
    <tr>
      <th id="T_c329f_level0_row6" class="row_heading level0 row6" >9500</th>
      <td id="T_c329f_row6_col0" class="data row6 col0" >118</td>
      <td id="T_c329f_row6_col1" class="data row6 col1" >100</td>
      <td id="T_c329f_row6_col2" class="data row6 col2" >548</td>
      <td id="T_c329f_row6_col3" class="data row6 col3" >766</td>
    </tr>
    <tr>
      <th id="T_c329f_level0_row7" class="row_heading level0 row7" >9670</th>
      <td id="T_c329f_row7_col0" class="data row7 col0" >95</td>
      <td id="T_c329f_row7_col1" class="data row7 col1" >48</td>
      <td id="T_c329f_row7_col2" class="data row7 col2" >125</td>
      <td id="T_c329f_row7_col3" class="data row7 col3" >268</td>
    </tr>
    <tr>
      <th id="T_c329f_level0_row8" class="row_heading level0 row8" >9773</th>
      <td id="T_c329f_row8_col0" class="data row8 col0" >101</td>
      <td id="T_c329f_row8_col1" class="data row8 col1" >34</td>
      <td id="T_c329f_row8_col2" class="data row8 col2" >196</td>
      <td id="T_c329f_row8_col3" class="data row8 col3" >331</td>
    </tr>
    <tr>
      <th id="T_c329f_level0_row9" class="row_heading level0 row9" >9991</th>
      <td id="T_c329f_row9_col0" class="data row9 col0" >136</td>
      <td id="T_c329f_row9_col1" class="data row9 col1" >54</td>
      <td id="T_c329f_row9_col2" class="data row9 col2" >78</td>
      <td id="T_c329f_row9_col3" class="data row9 col3" >268</td>
    </tr>
    <tr>
      <th id="T_c329f_level0_row10" class="row_heading level0 row10" >Otros</th>
      <td id="T_c329f_row10_col0" class="data row10 col0" >453</td>
      <td id="T_c329f_row10_col1" class="data row10 col1" >213</td>
      <td id="T_c329f_row10_col2" class="data row10 col2" >360</td>
      <td id="T_c329f_row10_col3" class="data row10 col3" >1026</td>
    </tr>
    <tr>
      <th id="T_c329f_level0_row11" class="row_heading level0 row11" >All</th>
      <td id="T_c329f_row11_col0" class="data row11 col0" >1421</td>
      <td id="T_c329f_row11_col1" class="data row11 col1" >794</td>
      <td id="T_c329f_row11_col2" class="data row11 col2" >2209</td>
      <td id="T_c329f_row11_col3" class="data row11 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>Course</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>171</th>
      <td>38.140</td>
      <td>17.209</td>
      <td>44.651</td>
    </tr>
    <tr>
      <th>9070</th>
      <td>22.566</td>
      <td>18.584</td>
      <td>58.850</td>
    </tr>
    <tr>
      <th>9085</th>
      <td>26.706</td>
      <td>22.255</td>
      <td>51.039</td>
    </tr>
    <tr>
      <th>9147</th>
      <td>35.263</td>
      <td>28.421</td>
      <td>36.316</td>
    </tr>
    <tr>
      <th>9238</th>
      <td>18.310</td>
      <td>11.831</td>
      <td>69.859</td>
    </tr>
    <tr>
      <th>9254</th>
      <td>38.095</td>
      <td>16.270</td>
      <td>45.635</td>
    </tr>
    <tr>
      <th>9500</th>
      <td>15.405</td>
      <td>13.055</td>
      <td>71.540</td>
    </tr>
    <tr>
      <th>9670</th>
      <td>35.448</td>
      <td>17.910</td>
      <td>46.642</td>
    </tr>
    <tr>
      <th>9773</th>
      <td>30.514</td>
      <td>10.272</td>
      <td>59.215</td>
    </tr>
    <tr>
      <th>9991</th>
      <td>50.746</td>
      <td>20.149</td>
      <td>29.104</td>
    </tr>
    <tr>
      <th>Otros</th>
      <td>44.152</td>
      <td>20.760</td>
      <td>35.088</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_11.png)
    


    Chi-cuadrado = 435.572, p-value = 0.0000, dof = 20
    
    ============================================================
    Target vs Daytime/evening attendance
    ============================================================



<table id="T_28a27">
  <caption>Target vs Daytime/evening attendance</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_28a27_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_28a27_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_28a27_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_28a27_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Daytime/evening attendance</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_28a27_level0_row0" class="row_heading level0 row0" >False</th>
      <td id="T_28a27_row0_col0" class="data row0 col0" >207</td>
      <td id="T_28a27_row0_col1" class="data row0 col1" >75</td>
      <td id="T_28a27_row0_col2" class="data row0 col2" >201</td>
      <td id="T_28a27_row0_col3" class="data row0 col3" >483</td>
    </tr>
    <tr>
      <th id="T_28a27_level0_row1" class="row_heading level0 row1" >True</th>
      <td id="T_28a27_row1_col0" class="data row1 col0" >1214</td>
      <td id="T_28a27_row1_col1" class="data row1 col1" >719</td>
      <td id="T_28a27_row1_col2" class="data row1 col2" >2008</td>
      <td id="T_28a27_row1_col3" class="data row1 col3" >3941</td>
    </tr>
    <tr>
      <th id="T_28a27_level0_row2" class="row_heading level0 row2" >All</th>
      <td id="T_28a27_row2_col0" class="data row2 col0" >1421</td>
      <td id="T_28a27_row2_col1" class="data row2 col1" >794</td>
      <td id="T_28a27_row2_col2" class="data row2 col2" >2209</td>
      <td id="T_28a27_row2_col3" class="data row2 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>Daytime/evening attendance</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>False</th>
      <td>42.857</td>
      <td>15.528</td>
      <td>41.615</td>
    </tr>
    <tr>
      <th>True</th>
      <td>30.804</td>
      <td>18.244</td>
      <td>50.952</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_15.png)
    


    Chi-cuadrado = 28.740, p-value = 0.0000, dof = 2
    
    ============================================================
    Target vs Previous qualification
    ============================================================



<table id="T_2c031">
  <caption>Target vs Previous qualification</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_2c031_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_2c031_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_2c031_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_2c031_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Previous qualification</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_2c031_level0_row0" class="row_heading level0 row0" >1</th>
      <td id="T_2c031_row0_col0" class="data row0 col0" >1078</td>
      <td id="T_2c031_row0_col1" class="data row0 col1" >698</td>
      <td id="T_2c031_row0_col2" class="data row0 col2" >1941</td>
      <td id="T_2c031_row0_col3" class="data row0 col3" >3717</td>
    </tr>
    <tr>
      <th id="T_2c031_level0_row1" class="row_heading level0 row1" >12</th>
      <td id="T_2c031_row1_col0" class="data row1 col0" >26</td>
      <td id="T_2c031_row1_col1" class="data row1 col1" >6</td>
      <td id="T_2c031_row1_col2" class="data row1 col2" >13</td>
      <td id="T_2c031_row1_col3" class="data row1 col3" >45</td>
    </tr>
    <tr>
      <th id="T_2c031_level0_row2" class="row_heading level0 row2" >19</th>
      <td id="T_2c031_row2_col0" class="data row2 col0" >104</td>
      <td id="T_2c031_row2_col1" class="data row2 col1" >13</td>
      <td id="T_2c031_row2_col2" class="data row2 col2" >45</td>
      <td id="T_2c031_row2_col3" class="data row2 col3" >162</td>
    </tr>
    <tr>
      <th id="T_2c031_level0_row3" class="row_heading level0 row3" >2</th>
      <td id="T_2c031_row3_col0" class="data row3 col0" >16</td>
      <td id="T_2c031_row3_col1" class="data row3 col1" >1</td>
      <td id="T_2c031_row3_col2" class="data row3 col2" >6</td>
      <td id="T_2c031_row3_col3" class="data row3 col3" >23</td>
    </tr>
    <tr>
      <th id="T_2c031_level0_row4" class="row_heading level0 row4" >3</th>
      <td id="T_2c031_row4_col0" class="data row4 col0" >75</td>
      <td id="T_2c031_row4_col1" class="data row4 col1" >4</td>
      <td id="T_2c031_row4_col2" class="data row4 col2" >47</td>
      <td id="T_2c031_row4_col3" class="data row4 col3" >126</td>
    </tr>
    <tr>
      <th id="T_2c031_level0_row5" class="row_heading level0 row5" >39</th>
      <td id="T_2c031_row5_col0" class="data row5 col0" >69</td>
      <td id="T_2c031_row5_col1" class="data row5 col1" >55</td>
      <td id="T_2c031_row5_col2" class="data row5 col2" >95</td>
      <td id="T_2c031_row5_col3" class="data row5 col3" >219</td>
    </tr>
    <tr>
      <th id="T_2c031_level0_row6" class="row_heading level0 row6" >40</th>
      <td id="T_2c031_row6_col0" class="data row6 col0" >14</td>
      <td id="T_2c031_row6_col1" class="data row6 col1" >6</td>
      <td id="T_2c031_row6_col2" class="data row6 col2" >20</td>
      <td id="T_2c031_row6_col3" class="data row6 col3" >40</td>
    </tr>
    <tr>
      <th id="T_2c031_level0_row7" class="row_heading level0 row7" >42</th>
      <td id="T_2c031_row7_col0" class="data row7 col0" >6</td>
      <td id="T_2c031_row7_col1" class="data row7 col1" >8</td>
      <td id="T_2c031_row7_col2" class="data row7 col2" >22</td>
      <td id="T_2c031_row7_col3" class="data row7 col3" >36</td>
    </tr>
    <tr>
      <th id="T_2c031_level0_row8" class="row_heading level0 row8" >6</th>
      <td id="T_2c031_row8_col0" class="data row8 col0" >7</td>
      <td id="T_2c031_row8_col1" class="data row8 col1" >1</td>
      <td id="T_2c031_row8_col2" class="data row8 col2" >8</td>
      <td id="T_2c031_row8_col3" class="data row8 col3" >16</td>
    </tr>
    <tr>
      <th id="T_2c031_level0_row9" class="row_heading level0 row9" >9</th>
      <td id="T_2c031_row9_col0" class="data row9 col0" >11</td>
      <td id="T_2c031_row9_col1" class="data row9 col1" >0</td>
      <td id="T_2c031_row9_col2" class="data row9 col2" >0</td>
      <td id="T_2c031_row9_col3" class="data row9 col3" >11</td>
    </tr>
    <tr>
      <th id="T_2c031_level0_row10" class="row_heading level0 row10" >Otros</th>
      <td id="T_2c031_row10_col0" class="data row10 col0" >15</td>
      <td id="T_2c031_row10_col1" class="data row10 col1" >2</td>
      <td id="T_2c031_row10_col2" class="data row10 col2" >12</td>
      <td id="T_2c031_row10_col3" class="data row10 col3" >29</td>
    </tr>
    <tr>
      <th id="T_2c031_level0_row11" class="row_heading level0 row11" >All</th>
      <td id="T_2c031_row11_col0" class="data row11 col0" >1421</td>
      <td id="T_2c031_row11_col1" class="data row11 col1" >794</td>
      <td id="T_2c031_row11_col2" class="data row11 col2" >2209</td>
      <td id="T_2c031_row11_col3" class="data row11 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>Previous qualification</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>29.002</td>
      <td>18.779</td>
      <td>52.220</td>
    </tr>
    <tr>
      <th>12</th>
      <td>57.778</td>
      <td>13.333</td>
      <td>28.889</td>
    </tr>
    <tr>
      <th>19</th>
      <td>64.198</td>
      <td>8.025</td>
      <td>27.778</td>
    </tr>
    <tr>
      <th>2</th>
      <td>69.565</td>
      <td>4.348</td>
      <td>26.087</td>
    </tr>
    <tr>
      <th>3</th>
      <td>59.524</td>
      <td>3.175</td>
      <td>37.302</td>
    </tr>
    <tr>
      <th>39</th>
      <td>31.507</td>
      <td>25.114</td>
      <td>43.379</td>
    </tr>
    <tr>
      <th>40</th>
      <td>35.000</td>
      <td>15.000</td>
      <td>50.000</td>
    </tr>
    <tr>
      <th>42</th>
      <td>16.667</td>
      <td>22.222</td>
      <td>61.111</td>
    </tr>
    <tr>
      <th>6</th>
      <td>43.750</td>
      <td>6.250</td>
      <td>50.000</td>
    </tr>
    <tr>
      <th>9</th>
      <td>100.000</td>
      <td>0.000</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>Otros</th>
      <td>51.724</td>
      <td>6.897</td>
      <td>41.379</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_19.png)
    


    Chi-cuadrado = 214.293, p-value = 0.0000, dof = 20
    
    ============================================================
    Target vs Nacionality
    ============================================================



<table id="T_57d04">
  <caption>Target vs Nacionality</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_57d04_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_57d04_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_57d04_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_57d04_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Nacionality</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_57d04_level0_row0" class="row_heading level0 row0" >1</th>
      <td id="T_57d04_row0_col0" class="data row0 col0" >1389</td>
      <td id="T_57d04_row0_col1" class="data row0 col1" >770</td>
      <td id="T_57d04_row0_col2" class="data row0 col2" >2155</td>
      <td id="T_57d04_row0_col3" class="data row0 col3" >4314</td>
    </tr>
    <tr>
      <th id="T_57d04_level0_row1" class="row_heading level0 row1" >100</th>
      <td id="T_57d04_row1_col0" class="data row1 col0" >2</td>
      <td id="T_57d04_row1_col1" class="data row1 col1" >1</td>
      <td id="T_57d04_row1_col2" class="data row1 col2" >0</td>
      <td id="T_57d04_row1_col3" class="data row1 col3" >3</td>
    </tr>
    <tr>
      <th id="T_57d04_level0_row2" class="row_heading level0 row2" >101</th>
      <td id="T_57d04_row2_col0" class="data row2 col0" >1</td>
      <td id="T_57d04_row2_col1" class="data row2 col1" >0</td>
      <td id="T_57d04_row2_col2" class="data row2 col2" >1</td>
      <td id="T_57d04_row2_col3" class="data row2 col3" >2</td>
    </tr>
    <tr>
      <th id="T_57d04_level0_row3" class="row_heading level0 row3" >103</th>
      <td id="T_57d04_row3_col0" class="data row3 col0" >1</td>
      <td id="T_57d04_row3_col1" class="data row3 col1" >0</td>
      <td id="T_57d04_row3_col2" class="data row3 col2" >2</td>
      <td id="T_57d04_row3_col3" class="data row3 col3" >3</td>
    </tr>
    <tr>
      <th id="T_57d04_level0_row4" class="row_heading level0 row4" >11</th>
      <td id="T_57d04_row4_col0" class="data row4 col0" >0</td>
      <td id="T_57d04_row4_col1" class="data row4 col1" >0</td>
      <td id="T_57d04_row4_col2" class="data row4 col2" >3</td>
      <td id="T_57d04_row4_col3" class="data row4 col3" >3</td>
    </tr>
    <tr>
      <th id="T_57d04_level0_row5" class="row_heading level0 row5" >22</th>
      <td id="T_57d04_row5_col0" class="data row5 col0" >4</td>
      <td id="T_57d04_row5_col1" class="data row5 col1" >1</td>
      <td id="T_57d04_row5_col2" class="data row5 col2" >8</td>
      <td id="T_57d04_row5_col3" class="data row5 col3" >13</td>
    </tr>
    <tr>
      <th id="T_57d04_level0_row6" class="row_heading level0 row6" >24</th>
      <td id="T_57d04_row6_col0" class="data row6 col0" >1</td>
      <td id="T_57d04_row6_col1" class="data row6 col1" >0</td>
      <td id="T_57d04_row6_col2" class="data row6 col2" >4</td>
      <td id="T_57d04_row6_col3" class="data row6 col3" >5</td>
    </tr>
    <tr>
      <th id="T_57d04_level0_row7" class="row_heading level0 row7" >26</th>
      <td id="T_57d04_row7_col0" class="data row7 col0" >1</td>
      <td id="T_57d04_row7_col1" class="data row7 col1" >5</td>
      <td id="T_57d04_row7_col2" class="data row7 col2" >8</td>
      <td id="T_57d04_row7_col3" class="data row7 col3" >14</td>
    </tr>
    <tr>
      <th id="T_57d04_level0_row8" class="row_heading level0 row8" >41</th>
      <td id="T_57d04_row8_col0" class="data row8 col0" >14</td>
      <td id="T_57d04_row8_col1" class="data row8 col1" >6</td>
      <td id="T_57d04_row8_col2" class="data row8 col2" >18</td>
      <td id="T_57d04_row8_col3" class="data row8 col3" >38</td>
    </tr>
    <tr>
      <th id="T_57d04_level0_row9" class="row_heading level0 row9" >6</th>
      <td id="T_57d04_row9_col0" class="data row9 col0" >4</td>
      <td id="T_57d04_row9_col1" class="data row9 col1" >5</td>
      <td id="T_57d04_row9_col2" class="data row9 col2" >4</td>
      <td id="T_57d04_row9_col3" class="data row9 col3" >13</td>
    </tr>
    <tr>
      <th id="T_57d04_level0_row10" class="row_heading level0 row10" >Otros</th>
      <td id="T_57d04_row10_col0" class="data row10 col0" >4</td>
      <td id="T_57d04_row10_col1" class="data row10 col1" >6</td>
      <td id="T_57d04_row10_col2" class="data row10 col2" >6</td>
      <td id="T_57d04_row10_col3" class="data row10 col3" >16</td>
    </tr>
    <tr>
      <th id="T_57d04_level0_row11" class="row_heading level0 row11" >All</th>
      <td id="T_57d04_row11_col0" class="data row11 col0" >1421</td>
      <td id="T_57d04_row11_col1" class="data row11 col1" >794</td>
      <td id="T_57d04_row11_col2" class="data row11 col2" >2209</td>
      <td id="T_57d04_row11_col3" class="data row11 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>Nacionality</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>32.197</td>
      <td>17.849</td>
      <td>49.954</td>
    </tr>
    <tr>
      <th>100</th>
      <td>66.667</td>
      <td>33.333</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>101</th>
      <td>50.000</td>
      <td>0.000</td>
      <td>50.000</td>
    </tr>
    <tr>
      <th>103</th>
      <td>33.333</td>
      <td>0.000</td>
      <td>66.667</td>
    </tr>
    <tr>
      <th>11</th>
      <td>0.000</td>
      <td>0.000</td>
      <td>100.000</td>
    </tr>
    <tr>
      <th>22</th>
      <td>30.769</td>
      <td>7.692</td>
      <td>61.538</td>
    </tr>
    <tr>
      <th>24</th>
      <td>20.000</td>
      <td>0.000</td>
      <td>80.000</td>
    </tr>
    <tr>
      <th>26</th>
      <td>7.143</td>
      <td>35.714</td>
      <td>57.143</td>
    </tr>
    <tr>
      <th>41</th>
      <td>36.842</td>
      <td>15.789</td>
      <td>47.368</td>
    </tr>
    <tr>
      <th>6</th>
      <td>30.769</td>
      <td>38.462</td>
      <td>30.769</td>
    </tr>
    <tr>
      <th>Otros</th>
      <td>25.000</td>
      <td>37.500</td>
      <td>37.500</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_23.png)
    


    Chi-cuadrado = 24.373, p-value = 0.2265, dof = 20
    
    ============================================================
    Target vs Mother's qualification
    ============================================================



<table id="T_5c1b9">
  <caption>Target vs Mother's qualification</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_5c1b9_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_5c1b9_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_5c1b9_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_5c1b9_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Mother's qualification</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_5c1b9_level0_row0" class="row_heading level0 row0" >1</th>
      <td id="T_5c1b9_row0_col0" class="data row0 col0" >300</td>
      <td id="T_5c1b9_row0_col1" class="data row0 col1" >204</td>
      <td id="T_5c1b9_row0_col2" class="data row0 col2" >565</td>
      <td id="T_5c1b9_row0_col3" class="data row0 col3" >1069</td>
    </tr>
    <tr>
      <th id="T_5c1b9_level0_row1" class="row_heading level0 row1" >12</th>
      <td id="T_5c1b9_row1_col0" class="data row1 col0" >22</td>
      <td id="T_5c1b9_row1_col1" class="data row1 col1" >3</td>
      <td id="T_5c1b9_row1_col2" class="data row1 col2" >17</td>
      <td id="T_5c1b9_row1_col3" class="data row1 col3" >42</td>
    </tr>
    <tr>
      <th id="T_5c1b9_level0_row2" class="row_heading level0 row2" >19</th>
      <td id="T_5c1b9_row2_col0" class="data row2 col0" >271</td>
      <td id="T_5c1b9_row2_col1" class="data row2 col1" >176</td>
      <td id="T_5c1b9_row2_col2" class="data row2 col2" >506</td>
      <td id="T_5c1b9_row2_col3" class="data row2 col3" >953</td>
    </tr>
    <tr>
      <th id="T_5c1b9_level0_row3" class="row_heading level0 row3" >2</th>
      <td id="T_5c1b9_row3_col0" class="data row3 col0" >20</td>
      <td id="T_5c1b9_row3_col1" class="data row3 col1" >23</td>
      <td id="T_5c1b9_row3_col2" class="data row3 col2" >40</td>
      <td id="T_5c1b9_row3_col3" class="data row3 col3" >83</td>
    </tr>
    <tr>
      <th id="T_5c1b9_level0_row4" class="row_heading level0 row4" >3</th>
      <td id="T_5c1b9_row4_col0" class="data row4 col0" >139</td>
      <td id="T_5c1b9_row4_col1" class="data row4 col1" >101</td>
      <td id="T_5c1b9_row4_col2" class="data row4 col2" >198</td>
      <td id="T_5c1b9_row4_col3" class="data row4 col3" >438</td>
    </tr>
    <tr>
      <th id="T_5c1b9_level0_row5" class="row_heading level0 row5" >37</th>
      <td id="T_5c1b9_row5_col0" class="data row5 col0" >383</td>
      <td id="T_5c1b9_row5_col1" class="data row5 col1" >169</td>
      <td id="T_5c1b9_row5_col2" class="data row5 col2" >457</td>
      <td id="T_5c1b9_row5_col3" class="data row5 col3" >1009</td>
    </tr>
    <tr>
      <th id="T_5c1b9_level0_row6" class="row_heading level0 row6" >38</th>
      <td id="T_5c1b9_row6_col0" class="data row6 col0" >140</td>
      <td id="T_5c1b9_row6_col1" class="data row6 col1" >91</td>
      <td id="T_5c1b9_row6_col2" class="data row6 col2" >331</td>
      <td id="T_5c1b9_row6_col3" class="data row6 col3" >562</td>
    </tr>
    <tr>
      <th id="T_5c1b9_level0_row7" class="row_heading level0 row7" >4</th>
      <td id="T_5c1b9_row7_col0" class="data row7 col0" >8</td>
      <td id="T_5c1b9_row7_col1" class="data row7 col1" >15</td>
      <td id="T_5c1b9_row7_col2" class="data row7 col2" >26</td>
      <td id="T_5c1b9_row7_col3" class="data row7 col3" >49</td>
    </tr>
    <tr>
      <th id="T_5c1b9_level0_row8" class="row_heading level0 row8" >40</th>
      <td id="T_5c1b9_row8_col0" class="data row8 col0" >3</td>
      <td id="T_5c1b9_row8_col1" class="data row8 col1" >1</td>
      <td id="T_5c1b9_row8_col2" class="data row8 col2" >5</td>
      <td id="T_5c1b9_row8_col3" class="data row8 col3" >9</td>
    </tr>
    <tr>
      <th id="T_5c1b9_level0_row9" class="row_heading level0 row9" >5</th>
      <td id="T_5c1b9_row9_col0" class="data row9 col0" >8</td>
      <td id="T_5c1b9_row9_col1" class="data row9 col1" >5</td>
      <td id="T_5c1b9_row9_col2" class="data row9 col2" >8</td>
      <td id="T_5c1b9_row9_col3" class="data row9 col3" >21</td>
    </tr>
    <tr>
      <th id="T_5c1b9_level0_row10" class="row_heading level0 row10" >Otros</th>
      <td id="T_5c1b9_row10_col0" class="data row10 col0" >127</td>
      <td id="T_5c1b9_row10_col1" class="data row10 col1" >6</td>
      <td id="T_5c1b9_row10_col2" class="data row10 col2" >56</td>
      <td id="T_5c1b9_row10_col3" class="data row10 col3" >189</td>
    </tr>
    <tr>
      <th id="T_5c1b9_level0_row11" class="row_heading level0 row11" >All</th>
      <td id="T_5c1b9_row11_col0" class="data row11 col0" >1421</td>
      <td id="T_5c1b9_row11_col1" class="data row11 col1" >794</td>
      <td id="T_5c1b9_row11_col2" class="data row11 col2" >2209</td>
      <td id="T_5c1b9_row11_col3" class="data row11 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>Mother's qualification</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>28.064</td>
      <td>19.083</td>
      <td>52.853</td>
    </tr>
    <tr>
      <th>12</th>
      <td>52.381</td>
      <td>7.143</td>
      <td>40.476</td>
    </tr>
    <tr>
      <th>19</th>
      <td>28.437</td>
      <td>18.468</td>
      <td>53.095</td>
    </tr>
    <tr>
      <th>2</th>
      <td>24.096</td>
      <td>27.711</td>
      <td>48.193</td>
    </tr>
    <tr>
      <th>3</th>
      <td>31.735</td>
      <td>23.059</td>
      <td>45.205</td>
    </tr>
    <tr>
      <th>37</th>
      <td>37.958</td>
      <td>16.749</td>
      <td>45.292</td>
    </tr>
    <tr>
      <th>38</th>
      <td>24.911</td>
      <td>16.192</td>
      <td>58.897</td>
    </tr>
    <tr>
      <th>4</th>
      <td>16.327</td>
      <td>30.612</td>
      <td>53.061</td>
    </tr>
    <tr>
      <th>40</th>
      <td>33.333</td>
      <td>11.111</td>
      <td>55.556</td>
    </tr>
    <tr>
      <th>5</th>
      <td>38.095</td>
      <td>23.810</td>
      <td>38.095</td>
    </tr>
    <tr>
      <th>Otros</th>
      <td>67.196</td>
      <td>3.175</td>
      <td>29.630</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_27.png)
    


    Chi-cuadrado = 193.227, p-value = 0.0000, dof = 20
    
    ============================================================
    Target vs Father's qualification
    ============================================================



<table id="T_43654">
  <caption>Target vs Father's qualification</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_43654_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_43654_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_43654_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_43654_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Father's qualification</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_43654_level0_row0" class="row_heading level0 row0" >1</th>
      <td id="T_43654_row0_col0" class="data row0 col0" >281</td>
      <td id="T_43654_row0_col1" class="data row0 col1" >172</td>
      <td id="T_43654_row0_col2" class="data row0 col2" >451</td>
      <td id="T_43654_row0_col3" class="data row0 col3" >904</td>
    </tr>
    <tr>
      <th id="T_43654_level0_row1" class="row_heading level0 row1" >12</th>
      <td id="T_43654_row1_col0" class="data row1 col0" >14</td>
      <td id="T_43654_row1_col1" class="data row1 col1" >4</td>
      <td id="T_43654_row1_col2" class="data row1 col2" >20</td>
      <td id="T_43654_row1_col3" class="data row1 col3" >38</td>
    </tr>
    <tr>
      <th id="T_43654_level0_row2" class="row_heading level0 row2" >19</th>
      <td id="T_43654_row2_col0" class="data row2 col0" >264</td>
      <td id="T_43654_row2_col1" class="data row2 col1" >183</td>
      <td id="T_43654_row2_col2" class="data row2 col2" >521</td>
      <td id="T_43654_row2_col3" class="data row2 col3" >968</td>
    </tr>
    <tr>
      <th id="T_43654_level0_row3" class="row_heading level0 row3" >2</th>
      <td id="T_43654_row3_col0" class="data row3 col0" >22</td>
      <td id="T_43654_row3_col1" class="data row3 col1" >25</td>
      <td id="T_43654_row3_col2" class="data row3 col2" >21</td>
      <td id="T_43654_row3_col3" class="data row3 col3" >68</td>
    </tr>
    <tr>
      <th id="T_43654_level0_row4" class="row_heading level0 row4" >3</th>
      <td id="T_43654_row4_col0" class="data row4 col0" >90</td>
      <td id="T_43654_row4_col1" class="data row4 col1" >62</td>
      <td id="T_43654_row4_col2" class="data row4 col2" >130</td>
      <td id="T_43654_row4_col3" class="data row4 col3" >282</td>
    </tr>
    <tr>
      <th id="T_43654_level0_row5" class="row_heading level0 row5" >37</th>
      <td id="T_43654_row5_col0" class="data row5 col0" >432</td>
      <td id="T_43654_row5_col1" class="data row5 col1" >199</td>
      <td id="T_43654_row5_col2" class="data row5 col2" >578</td>
      <td id="T_43654_row5_col3" class="data row5 col3" >1209</td>
    </tr>
    <tr>
      <th id="T_43654_level0_row6" class="row_heading level0 row6" >38</th>
      <td id="T_43654_row6_col0" class="data row6 col0" >167</td>
      <td id="T_43654_row6_col1" class="data row6 col1" >127</td>
      <td id="T_43654_row6_col2" class="data row6 col2" >408</td>
      <td id="T_43654_row6_col3" class="data row6 col3" >702</td>
    </tr>
    <tr>
      <th id="T_43654_level0_row7" class="row_heading level0 row7" >39</th>
      <td id="T_43654_row7_col0" class="data row7 col0" >8</td>
      <td id="T_43654_row7_col1" class="data row7 col1" >7</td>
      <td id="T_43654_row7_col2" class="data row7 col2" >5</td>
      <td id="T_43654_row7_col3" class="data row7 col3" >20</td>
    </tr>
    <tr>
      <th id="T_43654_level0_row8" class="row_heading level0 row8" >4</th>
      <td id="T_43654_row8_col0" class="data row8 col0" >14</td>
      <td id="T_43654_row8_col1" class="data row8 col1" >7</td>
      <td id="T_43654_row8_col2" class="data row8 col2" >18</td>
      <td id="T_43654_row8_col3" class="data row8 col3" >39</td>
    </tr>
    <tr>
      <th id="T_43654_level0_row9" class="row_heading level0 row9" >5</th>
      <td id="T_43654_row9_col0" class="data row9 col0" >10</td>
      <td id="T_43654_row9_col1" class="data row9 col1" >3</td>
      <td id="T_43654_row9_col2" class="data row9 col2" >5</td>
      <td id="T_43654_row9_col3" class="data row9 col3" >18</td>
    </tr>
    <tr>
      <th id="T_43654_level0_row10" class="row_heading level0 row10" >Otros</th>
      <td id="T_43654_row10_col0" class="data row10 col0" >119</td>
      <td id="T_43654_row10_col1" class="data row10 col1" >5</td>
      <td id="T_43654_row10_col2" class="data row10 col2" >52</td>
      <td id="T_43654_row10_col3" class="data row10 col3" >176</td>
    </tr>
    <tr>
      <th id="T_43654_level0_row11" class="row_heading level0 row11" >All</th>
      <td id="T_43654_row11_col0" class="data row11 col0" >1421</td>
      <td id="T_43654_row11_col1" class="data row11 col1" >794</td>
      <td id="T_43654_row11_col2" class="data row11 col2" >2209</td>
      <td id="T_43654_row11_col3" class="data row11 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>Father's qualification</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>31.084</td>
      <td>19.027</td>
      <td>49.889</td>
    </tr>
    <tr>
      <th>12</th>
      <td>36.842</td>
      <td>10.526</td>
      <td>52.632</td>
    </tr>
    <tr>
      <th>19</th>
      <td>27.273</td>
      <td>18.905</td>
      <td>53.822</td>
    </tr>
    <tr>
      <th>2</th>
      <td>32.353</td>
      <td>36.765</td>
      <td>30.882</td>
    </tr>
    <tr>
      <th>3</th>
      <td>31.915</td>
      <td>21.986</td>
      <td>46.099</td>
    </tr>
    <tr>
      <th>37</th>
      <td>35.732</td>
      <td>16.460</td>
      <td>47.808</td>
    </tr>
    <tr>
      <th>38</th>
      <td>23.789</td>
      <td>18.091</td>
      <td>58.120</td>
    </tr>
    <tr>
      <th>39</th>
      <td>40.000</td>
      <td>35.000</td>
      <td>25.000</td>
    </tr>
    <tr>
      <th>4</th>
      <td>35.897</td>
      <td>17.949</td>
      <td>46.154</td>
    </tr>
    <tr>
      <th>5</th>
      <td>55.556</td>
      <td>16.667</td>
      <td>27.778</td>
    </tr>
    <tr>
      <th>Otros</th>
      <td>67.614</td>
      <td>2.841</td>
      <td>29.545</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_31.png)
    


    Chi-cuadrado = 184.056, p-value = 0.0000, dof = 20
    
    ============================================================
    Target vs Mother's occupation
    ============================================================



<table id="T_2aa92">
  <caption>Target vs Mother's occupation</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_2aa92_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_2aa92_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_2aa92_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_2aa92_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Mother's occupation</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_2aa92_level0_row0" class="row_heading level0 row0" >0</th>
      <td id="T_2aa92_row0_col0" class="data row0 col0" >99</td>
      <td id="T_2aa92_row0_col1" class="data row0 col1" >1</td>
      <td id="T_2aa92_row0_col2" class="data row0 col2" >44</td>
      <td id="T_2aa92_row0_col3" class="data row0 col3" >144</td>
    </tr>
    <tr>
      <th id="T_2aa92_level0_row1" class="row_heading level0 row1" >1</th>
      <td id="T_2aa92_row1_col0" class="data row1 col0" >39</td>
      <td id="T_2aa92_row1_col1" class="data row1 col1" >15</td>
      <td id="T_2aa92_row1_col2" class="data row1 col2" >48</td>
      <td id="T_2aa92_row1_col3" class="data row1 col3" >102</td>
    </tr>
    <tr>
      <th id="T_2aa92_level0_row2" class="row_heading level0 row2" >2</th>
      <td id="T_2aa92_row2_col0" class="data row2 col0" >102</td>
      <td id="T_2aa92_row2_col1" class="data row2 col1" >78</td>
      <td id="T_2aa92_row2_col2" class="data row2 col2" >138</td>
      <td id="T_2aa92_row2_col3" class="data row2 col3" >318</td>
    </tr>
    <tr>
      <th id="T_2aa92_level0_row3" class="row_heading level0 row3" >3</th>
      <td id="T_2aa92_row3_col0" class="data row3 col0" >95</td>
      <td id="T_2aa92_row3_col1" class="data row3 col1" >79</td>
      <td id="T_2aa92_row3_col2" class="data row3 col2" >177</td>
      <td id="T_2aa92_row3_col3" class="data row3 col3" >351</td>
    </tr>
    <tr>
      <th id="T_2aa92_level0_row4" class="row_heading level0 row4" >4</th>
      <td id="T_2aa92_row4_col0" class="data row4 col0" >248</td>
      <td id="T_2aa92_row4_col1" class="data row4 col1" >147</td>
      <td id="T_2aa92_row4_col2" class="data row4 col2" >422</td>
      <td id="T_2aa92_row4_col3" class="data row4 col3" >817</td>
    </tr>
    <tr>
      <th id="T_2aa92_level0_row5" class="row_heading level0 row5" >5</th>
      <td id="T_2aa92_row5_col0" class="data row5 col0" >156</td>
      <td id="T_2aa92_row5_col1" class="data row5 col1" >94</td>
      <td id="T_2aa92_row5_col2" class="data row5 col2" >280</td>
      <td id="T_2aa92_row5_col3" class="data row5 col3" >530</td>
    </tr>
    <tr>
      <th id="T_2aa92_level0_row6" class="row_heading level0 row6" >6</th>
      <td id="T_2aa92_row6_col0" class="data row6 col0" >26</td>
      <td id="T_2aa92_row6_col1" class="data row6 col1" >14</td>
      <td id="T_2aa92_row6_col2" class="data row6 col2" >51</td>
      <td id="T_2aa92_row6_col3" class="data row6 col3" >91</td>
    </tr>
    <tr>
      <th id="T_2aa92_level0_row7" class="row_heading level0 row7" >7</th>
      <td id="T_2aa92_row7_col0" class="data row7 col0" >80</td>
      <td id="T_2aa92_row7_col1" class="data row7 col1" >48</td>
      <td id="T_2aa92_row7_col2" class="data row7 col2" >144</td>
      <td id="T_2aa92_row7_col3" class="data row7 col3" >272</td>
    </tr>
    <tr>
      <th id="T_2aa92_level0_row8" class="row_heading level0 row8" >9</th>
      <td id="T_2aa92_row8_col0" class="data row8 col0" >490</td>
      <td id="T_2aa92_row8_col1" class="data row8 col1" >264</td>
      <td id="T_2aa92_row8_col2" class="data row8 col2" >823</td>
      <td id="T_2aa92_row8_col3" class="data row8 col3" >1577</td>
    </tr>
    <tr>
      <th id="T_2aa92_level0_row9" class="row_heading level0 row9" >90</th>
      <td id="T_2aa92_row9_col0" class="data row9 col0" >51</td>
      <td id="T_2aa92_row9_col1" class="data row9 col1" >0</td>
      <td id="T_2aa92_row9_col2" class="data row9 col2" >19</td>
      <td id="T_2aa92_row9_col3" class="data row9 col3" >70</td>
    </tr>
    <tr>
      <th id="T_2aa92_level0_row10" class="row_heading level0 row10" >Otros</th>
      <td id="T_2aa92_row10_col0" class="data row10 col0" >35</td>
      <td id="T_2aa92_row10_col1" class="data row10 col1" >54</td>
      <td id="T_2aa92_row10_col2" class="data row10 col2" >63</td>
      <td id="T_2aa92_row10_col3" class="data row10 col3" >152</td>
    </tr>
    <tr>
      <th id="T_2aa92_level0_row11" class="row_heading level0 row11" >All</th>
      <td id="T_2aa92_row11_col0" class="data row11 col0" >1421</td>
      <td id="T_2aa92_row11_col1" class="data row11 col1" >794</td>
      <td id="T_2aa92_row11_col2" class="data row11 col2" >2209</td>
      <td id="T_2aa92_row11_col3" class="data row11 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>Mother's occupation</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>68.750</td>
      <td>0.694</td>
      <td>30.556</td>
    </tr>
    <tr>
      <th>1</th>
      <td>38.235</td>
      <td>14.706</td>
      <td>47.059</td>
    </tr>
    <tr>
      <th>2</th>
      <td>32.075</td>
      <td>24.528</td>
      <td>43.396</td>
    </tr>
    <tr>
      <th>3</th>
      <td>27.066</td>
      <td>22.507</td>
      <td>50.427</td>
    </tr>
    <tr>
      <th>4</th>
      <td>30.355</td>
      <td>17.993</td>
      <td>51.652</td>
    </tr>
    <tr>
      <th>5</th>
      <td>29.434</td>
      <td>17.736</td>
      <td>52.830</td>
    </tr>
    <tr>
      <th>6</th>
      <td>28.571</td>
      <td>15.385</td>
      <td>56.044</td>
    </tr>
    <tr>
      <th>7</th>
      <td>29.412</td>
      <td>17.647</td>
      <td>52.941</td>
    </tr>
    <tr>
      <th>9</th>
      <td>31.072</td>
      <td>16.741</td>
      <td>52.188</td>
    </tr>
    <tr>
      <th>90</th>
      <td>72.857</td>
      <td>0.000</td>
      <td>27.143</td>
    </tr>
    <tr>
      <th>Otros</th>
      <td>23.026</td>
      <td>35.526</td>
      <td>41.447</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_35.png)
    


    Chi-cuadrado = 211.669, p-value = 0.0000, dof = 20
    
    ============================================================
    Target vs Father's occupation
    ============================================================



<table id="T_49c75">
  <caption>Target vs Father's occupation</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_49c75_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_49c75_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_49c75_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_49c75_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Father's occupation</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_49c75_level0_row0" class="row_heading level0 row0" >1</th>
      <td id="T_49c75_row0_col0" class="data row0 col0" >48</td>
      <td id="T_49c75_row0_col1" class="data row0 col1" >23</td>
      <td id="T_49c75_row0_col2" class="data row0 col2" >63</td>
      <td id="T_49c75_row0_col3" class="data row0 col3" >134</td>
    </tr>
    <tr>
      <th id="T_49c75_level0_row1" class="row_heading level0 row1" >10</th>
      <td id="T_49c75_row1_col0" class="data row1 col0" >85</td>
      <td id="T_49c75_row1_col1" class="data row1 col1" >54</td>
      <td id="T_49c75_row1_col2" class="data row1 col2" >127</td>
      <td id="T_49c75_row1_col3" class="data row1 col3" >266</td>
    </tr>
    <tr>
      <th id="T_49c75_level0_row2" class="row_heading level0 row2" >2</th>
      <td id="T_49c75_row2_col0" class="data row2 col0" >70</td>
      <td id="T_49c75_row2_col1" class="data row2 col1" >50</td>
      <td id="T_49c75_row2_col2" class="data row2 col2" >77</td>
      <td id="T_49c75_row2_col3" class="data row2 col3" >197</td>
    </tr>
    <tr>
      <th id="T_49c75_level0_row3" class="row_heading level0 row3" >3</th>
      <td id="T_49c75_row3_col0" class="data row3 col0" >114</td>
      <td id="T_49c75_row3_col1" class="data row3 col1" >63</td>
      <td id="T_49c75_row3_col2" class="data row3 col2" >207</td>
      <td id="T_49c75_row3_col3" class="data row3 col3" >384</td>
    </tr>
    <tr>
      <th id="T_49c75_level0_row4" class="row_heading level0 row4" >4</th>
      <td id="T_49c75_row4_col0" class="data row4 col0" >139</td>
      <td id="T_49c75_row4_col1" class="data row4 col1" >74</td>
      <td id="T_49c75_row4_col2" class="data row4 col2" >173</td>
      <td id="T_49c75_row4_col3" class="data row4 col3" >386</td>
    </tr>
    <tr>
      <th id="T_49c75_level0_row5" class="row_heading level0 row5" >5</th>
      <td id="T_49c75_row5_col0" class="data row5 col0" >148</td>
      <td id="T_49c75_row5_col1" class="data row5 col1" >107</td>
      <td id="T_49c75_row5_col2" class="data row5 col2" >261</td>
      <td id="T_49c75_row5_col3" class="data row5 col3" >516</td>
    </tr>
    <tr>
      <th id="T_49c75_level0_row6" class="row_heading level0 row6" >6</th>
      <td id="T_49c75_row6_col0" class="data row6 col0" >69</td>
      <td id="T_49c75_row6_col1" class="data row6 col1" >48</td>
      <td id="T_49c75_row6_col2" class="data row6 col2" >125</td>
      <td id="T_49c75_row6_col3" class="data row6 col3" >242</td>
    </tr>
    <tr>
      <th id="T_49c75_level0_row7" class="row_heading level0 row7" >7</th>
      <td id="T_49c75_row7_col0" class="data row7 col0" >184</td>
      <td id="T_49c75_row7_col1" class="data row7 col1" >111</td>
      <td id="T_49c75_row7_col2" class="data row7 col2" >371</td>
      <td id="T_49c75_row7_col3" class="data row7 col3" >666</td>
    </tr>
    <tr>
      <th id="T_49c75_level0_row8" class="row_heading level0 row8" >8</th>
      <td id="T_49c75_row8_col0" class="data row8 col0" >94</td>
      <td id="T_49c75_row8_col1" class="data row8 col1" >55</td>
      <td id="T_49c75_row8_col2" class="data row8 col2" >169</td>
      <td id="T_49c75_row8_col3" class="data row8 col3" >318</td>
    </tr>
    <tr>
      <th id="T_49c75_level0_row9" class="row_heading level0 row9" >9</th>
      <td id="T_49c75_row9_col0" class="data row9 col0" >323</td>
      <td id="T_49c75_row9_col1" class="data row9 col1" >163</td>
      <td id="T_49c75_row9_col2" class="data row9 col2" >524</td>
      <td id="T_49c75_row9_col3" class="data row9 col3" >1010</td>
    </tr>
    <tr>
      <th id="T_49c75_level0_row10" class="row_heading level0 row10" >Otros</th>
      <td id="T_49c75_row10_col0" class="data row10 col0" >147</td>
      <td id="T_49c75_row10_col1" class="data row10 col1" >46</td>
      <td id="T_49c75_row10_col2" class="data row10 col2" >112</td>
      <td id="T_49c75_row10_col3" class="data row10 col3" >305</td>
    </tr>
    <tr>
      <th id="T_49c75_level0_row11" class="row_heading level0 row11" >All</th>
      <td id="T_49c75_row11_col0" class="data row11 col0" >1421</td>
      <td id="T_49c75_row11_col1" class="data row11 col1" >794</td>
      <td id="T_49c75_row11_col2" class="data row11 col2" >2209</td>
      <td id="T_49c75_row11_col3" class="data row11 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>Father's occupation</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>35.821</td>
      <td>17.164</td>
      <td>47.015</td>
    </tr>
    <tr>
      <th>10</th>
      <td>31.955</td>
      <td>20.301</td>
      <td>47.744</td>
    </tr>
    <tr>
      <th>2</th>
      <td>35.533</td>
      <td>25.381</td>
      <td>39.086</td>
    </tr>
    <tr>
      <th>3</th>
      <td>29.688</td>
      <td>16.406</td>
      <td>53.906</td>
    </tr>
    <tr>
      <th>4</th>
      <td>36.010</td>
      <td>19.171</td>
      <td>44.819</td>
    </tr>
    <tr>
      <th>5</th>
      <td>28.682</td>
      <td>20.736</td>
      <td>50.581</td>
    </tr>
    <tr>
      <th>6</th>
      <td>28.512</td>
      <td>19.835</td>
      <td>51.653</td>
    </tr>
    <tr>
      <th>7</th>
      <td>27.628</td>
      <td>16.667</td>
      <td>55.706</td>
    </tr>
    <tr>
      <th>8</th>
      <td>29.560</td>
      <td>17.296</td>
      <td>53.145</td>
    </tr>
    <tr>
      <th>9</th>
      <td>31.980</td>
      <td>16.139</td>
      <td>51.881</td>
    </tr>
    <tr>
      <th>Otros</th>
      <td>48.197</td>
      <td>15.082</td>
      <td>36.721</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_39.png)
    


    Chi-cuadrado = 75.554, p-value = 0.0000, dof = 20
    
    ============================================================
    Target vs Displaced
    ============================================================



<table id="T_bc0eb">
  <caption>Target vs Displaced</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_bc0eb_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_bc0eb_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_bc0eb_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_bc0eb_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Displaced</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_bc0eb_level0_row0" class="row_heading level0 row0" >False</th>
      <td id="T_bc0eb_row0_col0" class="data row0 col0" >752</td>
      <td id="T_bc0eb_row0_col1" class="data row0 col1" >361</td>
      <td id="T_bc0eb_row0_col2" class="data row0 col2" >885</td>
      <td id="T_bc0eb_row0_col3" class="data row0 col3" >1998</td>
    </tr>
    <tr>
      <th id="T_bc0eb_level0_row1" class="row_heading level0 row1" >True</th>
      <td id="T_bc0eb_row1_col0" class="data row1 col0" >669</td>
      <td id="T_bc0eb_row1_col1" class="data row1 col1" >433</td>
      <td id="T_bc0eb_row1_col2" class="data row1 col2" >1324</td>
      <td id="T_bc0eb_row1_col3" class="data row1 col3" >2426</td>
    </tr>
    <tr>
      <th id="T_bc0eb_level0_row2" class="row_heading level0 row2" >All</th>
      <td id="T_bc0eb_row2_col0" class="data row2 col0" >1421</td>
      <td id="T_bc0eb_row2_col1" class="data row2 col1" >794</td>
      <td id="T_bc0eb_row2_col2" class="data row2 col2" >2209</td>
      <td id="T_bc0eb_row2_col3" class="data row2 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>Displaced</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>False</th>
      <td>37.638</td>
      <td>18.068</td>
      <td>44.294</td>
    </tr>
    <tr>
      <th>True</th>
      <td>27.576</td>
      <td>17.848</td>
      <td>54.575</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_43.png)
    


    Chi-cuadrado = 57.754, p-value = 0.0000, dof = 2
    
    ============================================================
    Target vs Educational special needs
    ============================================================



<table id="T_09932">
  <caption>Target vs Educational special needs</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_09932_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_09932_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_09932_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_09932_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Educational special needs</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_09932_level0_row0" class="row_heading level0 row0" >False</th>
      <td id="T_09932_row0_col0" class="data row0 col0" >1404</td>
      <td id="T_09932_row0_col1" class="data row0 col1" >783</td>
      <td id="T_09932_row0_col2" class="data row0 col2" >2186</td>
      <td id="T_09932_row0_col3" class="data row0 col3" >4373</td>
    </tr>
    <tr>
      <th id="T_09932_level0_row1" class="row_heading level0 row1" >True</th>
      <td id="T_09932_row1_col0" class="data row1 col0" >17</td>
      <td id="T_09932_row1_col1" class="data row1 col1" >11</td>
      <td id="T_09932_row1_col2" class="data row1 col2" >23</td>
      <td id="T_09932_row1_col3" class="data row1 col3" >51</td>
    </tr>
    <tr>
      <th id="T_09932_level0_row2" class="row_heading level0 row2" >All</th>
      <td id="T_09932_row2_col0" class="data row2 col0" >1421</td>
      <td id="T_09932_row2_col1" class="data row2 col1" >794</td>
      <td id="T_09932_row2_col2" class="data row2 col2" >2209</td>
      <td id="T_09932_row2_col3" class="data row2 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>Educational special needs</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>False</th>
      <td>32.106</td>
      <td>17.905</td>
      <td>49.989</td>
    </tr>
    <tr>
      <th>True</th>
      <td>33.333</td>
      <td>21.569</td>
      <td>45.098</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_47.png)
    


    Chi-cuadrado = 0.642, p-value = 0.7254, dof = 2
    
    ============================================================
    Target vs Debtor
    ============================================================



<table id="T_6efc5">
  <caption>Target vs Debtor</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_6efc5_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_6efc5_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_6efc5_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_6efc5_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Debtor</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_6efc5_level0_row0" class="row_heading level0 row0" >False</th>
      <td id="T_6efc5_row0_col0" class="data row0 col0" >1109</td>
      <td id="T_6efc5_row0_col1" class="data row0 col1" >704</td>
      <td id="T_6efc5_row0_col2" class="data row0 col2" >2108</td>
      <td id="T_6efc5_row0_col3" class="data row0 col3" >3921</td>
    </tr>
    <tr>
      <th id="T_6efc5_level0_row1" class="row_heading level0 row1" >True</th>
      <td id="T_6efc5_row1_col0" class="data row1 col0" >312</td>
      <td id="T_6efc5_row1_col1" class="data row1 col1" >90</td>
      <td id="T_6efc5_row1_col2" class="data row1 col2" >101</td>
      <td id="T_6efc5_row1_col3" class="data row1 col3" >503</td>
    </tr>
    <tr>
      <th id="T_6efc5_level0_row2" class="row_heading level0 row2" >All</th>
      <td id="T_6efc5_row2_col0" class="data row2 col0" >1421</td>
      <td id="T_6efc5_row2_col1" class="data row2 col1" >794</td>
      <td id="T_6efc5_row2_col2" class="data row2 col2" >2209</td>
      <td id="T_6efc5_row2_col3" class="data row2 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>Debtor</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>False</th>
      <td>28.284</td>
      <td>17.955</td>
      <td>53.762</td>
    </tr>
    <tr>
      <th>True</th>
      <td>62.028</td>
      <td>17.893</td>
      <td>20.080</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_51.png)
    


    Chi-cuadrado = 259.333, p-value = 0.0000, dof = 2
    
    ============================================================
    Target vs Tuition fees up to date
    ============================================================



<table id="T_d37cc">
  <caption>Target vs Tuition fees up to date</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_d37cc_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_d37cc_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_d37cc_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_d37cc_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Tuition fees up to date</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_d37cc_level0_row0" class="row_heading level0 row0" >False</th>
      <td id="T_d37cc_row0_col0" class="data row0 col0" >457</td>
      <td id="T_d37cc_row0_col1" class="data row0 col1" >42</td>
      <td id="T_d37cc_row0_col2" class="data row0 col2" >29</td>
      <td id="T_d37cc_row0_col3" class="data row0 col3" >528</td>
    </tr>
    <tr>
      <th id="T_d37cc_level0_row1" class="row_heading level0 row1" >True</th>
      <td id="T_d37cc_row1_col0" class="data row1 col0" >964</td>
      <td id="T_d37cc_row1_col1" class="data row1 col1" >752</td>
      <td id="T_d37cc_row1_col2" class="data row1 col2" >2180</td>
      <td id="T_d37cc_row1_col3" class="data row1 col3" >3896</td>
    </tr>
    <tr>
      <th id="T_d37cc_level0_row2" class="row_heading level0 row2" >All</th>
      <td id="T_d37cc_row2_col0" class="data row2 col0" >1421</td>
      <td id="T_d37cc_row2_col1" class="data row2 col1" >794</td>
      <td id="T_d37cc_row2_col2" class="data row2 col2" >2209</td>
      <td id="T_d37cc_row2_col3" class="data row2 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>Tuition fees up to date</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>False</th>
      <td>86.553</td>
      <td>7.955</td>
      <td>5.492</td>
    </tr>
    <tr>
      <th>True</th>
      <td>24.743</td>
      <td>19.302</td>
      <td>55.955</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_55.png)
    


    Chi-cuadrado = 823.553, p-value = 0.0000, dof = 2
    
    ============================================================
    Target vs Gender
    ============================================================



<table id="T_4f3af">
  <caption>Target vs Gender</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_4f3af_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_4f3af_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_4f3af_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_4f3af_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Gender</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_4f3af_level0_row0" class="row_heading level0 row0" >0</th>
      <td id="T_4f3af_row0_col0" class="data row0 col0" >720</td>
      <td id="T_4f3af_row0_col1" class="data row0 col1" >487</td>
      <td id="T_4f3af_row0_col2" class="data row0 col2" >1661</td>
      <td id="T_4f3af_row0_col3" class="data row0 col3" >2868</td>
    </tr>
    <tr>
      <th id="T_4f3af_level0_row1" class="row_heading level0 row1" >1</th>
      <td id="T_4f3af_row1_col0" class="data row1 col0" >701</td>
      <td id="T_4f3af_row1_col1" class="data row1 col1" >307</td>
      <td id="T_4f3af_row1_col2" class="data row1 col2" >548</td>
      <td id="T_4f3af_row1_col3" class="data row1 col3" >1556</td>
    </tr>
    <tr>
      <th id="T_4f3af_level0_row2" class="row_heading level0 row2" >All</th>
      <td id="T_4f3af_row2_col0" class="data row2 col0" >1421</td>
      <td id="T_4f3af_row2_col1" class="data row2 col1" >794</td>
      <td id="T_4f3af_row2_col2" class="data row2 col2" >2209</td>
      <td id="T_4f3af_row2_col3" class="data row2 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>Gender</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>25.105</td>
      <td>16.980</td>
      <td>57.915</td>
    </tr>
    <tr>
      <th>1</th>
      <td>45.051</td>
      <td>19.730</td>
      <td>35.219</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_59.png)
    


    Chi-cuadrado = 233.266, p-value = 0.0000, dof = 2
    
    ============================================================
    Target vs Scholarship holder
    ============================================================



<table id="T_8e66d">
  <caption>Target vs Scholarship holder</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_8e66d_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_8e66d_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_8e66d_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_8e66d_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Scholarship holder</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_8e66d_level0_row0" class="row_heading level0 row0" >False</th>
      <td id="T_8e66d_row0_col0" class="data row0 col0" >1287</td>
      <td id="T_8e66d_row0_col1" class="data row0 col1" >664</td>
      <td id="T_8e66d_row0_col2" class="data row0 col2" >1374</td>
      <td id="T_8e66d_row0_col3" class="data row0 col3" >3325</td>
    </tr>
    <tr>
      <th id="T_8e66d_level0_row1" class="row_heading level0 row1" >True</th>
      <td id="T_8e66d_row1_col0" class="data row1 col0" >134</td>
      <td id="T_8e66d_row1_col1" class="data row1 col1" >130</td>
      <td id="T_8e66d_row1_col2" class="data row1 col2" >835</td>
      <td id="T_8e66d_row1_col3" class="data row1 col3" >1099</td>
    </tr>
    <tr>
      <th id="T_8e66d_level0_row2" class="row_heading level0 row2" >All</th>
      <td id="T_8e66d_row2_col0" class="data row2 col0" >1421</td>
      <td id="T_8e66d_row2_col1" class="data row2 col1" >794</td>
      <td id="T_8e66d_row2_col2" class="data row2 col2" >2209</td>
      <td id="T_8e66d_row2_col3" class="data row2 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>Scholarship holder</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>False</th>
      <td>38.707</td>
      <td>19.970</td>
      <td>41.323</td>
    </tr>
    <tr>
      <th>True</th>
      <td>12.193</td>
      <td>11.829</td>
      <td>75.978</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_63.png)
    


    Chi-cuadrado = 409.943, p-value = 0.0000, dof = 2
    
    ============================================================
    Target vs International
    ============================================================



<table id="T_87346">
  <caption>Target vs International</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_87346_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_87346_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_87346_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_87346_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >International</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_87346_level0_row0" class="row_heading level0 row0" >False</th>
      <td id="T_87346_row0_col0" class="data row0 col0" >1389</td>
      <td id="T_87346_row0_col1" class="data row0 col1" >770</td>
      <td id="T_87346_row0_col2" class="data row0 col2" >2155</td>
      <td id="T_87346_row0_col3" class="data row0 col3" >4314</td>
    </tr>
    <tr>
      <th id="T_87346_level0_row1" class="row_heading level0 row1" >True</th>
      <td id="T_87346_row1_col0" class="data row1 col0" >32</td>
      <td id="T_87346_row1_col1" class="data row1 col1" >24</td>
      <td id="T_87346_row1_col2" class="data row1 col2" >54</td>
      <td id="T_87346_row1_col3" class="data row1 col3" >110</td>
    </tr>
    <tr>
      <th id="T_87346_level0_row2" class="row_heading level0 row2" >All</th>
      <td id="T_87346_row2_col0" class="data row2 col0" >1421</td>
      <td id="T_87346_row2_col1" class="data row2 col1" >794</td>
      <td id="T_87346_row2_col2" class="data row2 col2" >2209</td>
      <td id="T_87346_row2_col3" class="data row2 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>International</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>False</th>
      <td>32.197</td>
      <td>17.849</td>
      <td>49.954</td>
    </tr>
    <tr>
      <th>True</th>
      <td>29.091</td>
      <td>21.818</td>
      <td>49.091</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_67.png)
    


    Chi-cuadrado = 1.280, p-value = 0.5273, dof = 2
    
    ============================================================
    Target vs mothers_qualification_unknown
    ============================================================



<table id="T_e466a">
  <caption>Target vs mothers_qualification_unknown</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_e466a_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_e466a_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_e466a_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_e466a_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >mothers_qualification_unknown</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_e466a_level0_row0" class="row_heading level0 row0" >False</th>
      <td id="T_e466a_row0_col0" class="data row0 col0" >1325</td>
      <td id="T_e466a_row0_col1" class="data row0 col1" >791</td>
      <td id="T_e466a_row0_col2" class="data row0 col2" >2178</td>
      <td id="T_e466a_row0_col3" class="data row0 col3" >4294</td>
    </tr>
    <tr>
      <th id="T_e466a_level0_row1" class="row_heading level0 row1" >True</th>
      <td id="T_e466a_row1_col0" class="data row1 col0" >96</td>
      <td id="T_e466a_row1_col1" class="data row1 col1" >3</td>
      <td id="T_e466a_row1_col2" class="data row1 col2" >31</td>
      <td id="T_e466a_row1_col3" class="data row1 col3" >130</td>
    </tr>
    <tr>
      <th id="T_e466a_level0_row2" class="row_heading level0 row2" >All</th>
      <td id="T_e466a_row2_col0" class="data row2 col0" >1421</td>
      <td id="T_e466a_row2_col1" class="data row2 col1" >794</td>
      <td id="T_e466a_row2_col2" class="data row2 col2" >2209</td>
      <td id="T_e466a_row2_col3" class="data row2 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>mothers_qualification_unknown</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>False</th>
      <td>30.857</td>
      <td>18.421</td>
      <td>50.722</td>
    </tr>
    <tr>
      <th>True</th>
      <td>73.846</td>
      <td>2.308</td>
      <td>23.846</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_71.png)
    


    Chi-cuadrado = 109.106, p-value = 0.0000, dof = 2
    
    ============================================================
    Target vs fathers_qualification_unknown
    ============================================================



<table id="T_f2f81">
  <caption>Target vs fathers_qualification_unknown</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_f2f81_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_f2f81_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_f2f81_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_f2f81_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >fathers_qualification_unknown</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_f2f81_level0_row0" class="row_heading level0 row0" >False</th>
      <td id="T_f2f81_row0_col0" class="data row0 col0" >1340</td>
      <td id="T_f2f81_row0_col1" class="data row0 col1" >791</td>
      <td id="T_f2f81_row0_col2" class="data row0 col2" >2181</td>
      <td id="T_f2f81_row0_col3" class="data row0 col3" >4312</td>
    </tr>
    <tr>
      <th id="T_f2f81_level0_row1" class="row_heading level0 row1" >True</th>
      <td id="T_f2f81_row1_col0" class="data row1 col0" >81</td>
      <td id="T_f2f81_row1_col1" class="data row1 col1" >3</td>
      <td id="T_f2f81_row1_col2" class="data row1 col2" >28</td>
      <td id="T_f2f81_row1_col3" class="data row1 col3" >112</td>
    </tr>
    <tr>
      <th id="T_f2f81_level0_row2" class="row_heading level0 row2" >All</th>
      <td id="T_f2f81_row2_col0" class="data row2 col0" >1421</td>
      <td id="T_f2f81_row2_col1" class="data row2 col1" >794</td>
      <td id="T_f2f81_row2_col2" class="data row2 col2" >2209</td>
      <td id="T_f2f81_row2_col3" class="data row2 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>fathers_qualification_unknown</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>False</th>
      <td>31.076</td>
      <td>18.344</td>
      <td>50.580</td>
    </tr>
    <tr>
      <th>True</th>
      <td>72.321</td>
      <td>2.679</td>
      <td>25.000</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_17_75.png)
    


    Chi-cuadrado = 87.049, p-value = 0.0000, dof = 2


### Resolución de la hipótesis de leakage temporal

Cruce directo de `Curricular units 2nd sem (approved) == 0` (bandera de
"no aprobó nada en 2do semestre") contra `Target`, con chi-cuadrado —
la prueba estadística formal que veníamos posponiendo desde el Paso 1.

    
    ============================================================
    Target vs zero_approved_2nd_sem
    ============================================================



<table id="T_57fa6">
  <caption>Target vs zero_approved_2nd_sem</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Target</th>
      <th id="T_57fa6_level0_col0" class="col_heading level0 col0" >Dropout</th>
      <th id="T_57fa6_level0_col1" class="col_heading level0 col1" >Enrolled</th>
      <th id="T_57fa6_level0_col2" class="col_heading level0 col2" >Graduate</th>
      <th id="T_57fa6_level0_col3" class="col_heading level0 col3" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >zero_approved_2nd_sem</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_57fa6_level0_row0" class="row_heading level0 row0" >False</th>
      <td id="T_57fa6_row0_col0" class="data row0 col0" >694</td>
      <td id="T_57fa6_row0_col1" class="data row0 col1" >726</td>
      <td id="T_57fa6_row0_col2" class="data row0 col2" >2134</td>
      <td id="T_57fa6_row0_col3" class="data row0 col3" >3554</td>
    </tr>
    <tr>
      <th id="T_57fa6_level0_row1" class="row_heading level0 row1" >True</th>
      <td id="T_57fa6_row1_col0" class="data row1 col0" >727</td>
      <td id="T_57fa6_row1_col1" class="data row1 col1" >68</td>
      <td id="T_57fa6_row1_col2" class="data row1 col2" >75</td>
      <td id="T_57fa6_row1_col3" class="data row1 col3" >870</td>
    </tr>
    <tr>
      <th id="T_57fa6_level0_row2" class="row_heading level0 row2" >All</th>
      <td id="T_57fa6_row2_col0" class="data row2 col0" >1421</td>
      <td id="T_57fa6_row2_col1" class="data row2 col1" >794</td>
      <td id="T_57fa6_row2_col2" class="data row2 col2" >2209</td>
      <td id="T_57fa6_row2_col3" class="data row2 col3" >4424</td>
    </tr>
  </tbody>
</table>




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Target</th>
      <th>Dropout</th>
      <th>Enrolled</th>
      <th>Graduate</th>
    </tr>
    <tr>
      <th>zero_approved_2nd_sem</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>False</th>
      <td>19.527</td>
      <td>20.428</td>
      <td>60.045</td>
    </tr>
    <tr>
      <th>True</th>
      <td>83.563</td>
      <td>7.816</td>
      <td>8.621</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_19_3.png)
    


    Chi-cuadrado = 1324.345, p-value = 0.0000, dof = 2


### Numerical vs Numerical Variables


    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_21_0.png)
    


### Age at enrollment — chequeo de relación no lineal con Target

`Age at enrollment` tiene un outlier documentado (máx. 70 años) y una
hipótesis de relación no monótona (jóvenes y adultos mayores podrían
desertar por razones distintas, con el grupo "típico" en el medio con
menor riesgo) — algo que Kruskal-Wallis/Spearman no detectarían bien.


    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_23_0.png)
    


### Categorical vs Categorical Variables (subconjunto justificado)

    
    ============================================================
    Nacionality vs International
    ============================================================



<table id="T_ff072">
  <caption>Nacionality vs International</caption>
  <thead>
    <tr>
      <th class="index_name level0" >International</th>
      <th id="T_ff072_level0_col0" class="col_heading level0 col0" >False</th>
      <th id="T_ff072_level0_col1" class="col_heading level0 col1" >True</th>
      <th id="T_ff072_level0_col2" class="col_heading level0 col2" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Nacionality</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_ff072_level0_row0" class="row_heading level0 row0" >1</th>
      <td id="T_ff072_row0_col0" class="data row0 col0" >4314</td>
      <td id="T_ff072_row0_col1" class="data row0 col1" >0</td>
      <td id="T_ff072_row0_col2" class="data row0 col2" >4314</td>
    </tr>
    <tr>
      <th id="T_ff072_level0_row1" class="row_heading level0 row1" >100</th>
      <td id="T_ff072_row1_col0" class="data row1 col0" >0</td>
      <td id="T_ff072_row1_col1" class="data row1 col1" >3</td>
      <td id="T_ff072_row1_col2" class="data row1 col2" >3</td>
    </tr>
    <tr>
      <th id="T_ff072_level0_row2" class="row_heading level0 row2" >101</th>
      <td id="T_ff072_row2_col0" class="data row2 col0" >0</td>
      <td id="T_ff072_row2_col1" class="data row2 col1" >2</td>
      <td id="T_ff072_row2_col2" class="data row2 col2" >2</td>
    </tr>
    <tr>
      <th id="T_ff072_level0_row3" class="row_heading level0 row3" >103</th>
      <td id="T_ff072_row3_col0" class="data row3 col0" >0</td>
      <td id="T_ff072_row3_col1" class="data row3 col1" >3</td>
      <td id="T_ff072_row3_col2" class="data row3 col2" >3</td>
    </tr>
    <tr>
      <th id="T_ff072_level0_row4" class="row_heading level0 row4" >11</th>
      <td id="T_ff072_row4_col0" class="data row4 col0" >0</td>
      <td id="T_ff072_row4_col1" class="data row4 col1" >3</td>
      <td id="T_ff072_row4_col2" class="data row4 col2" >3</td>
    </tr>
    <tr>
      <th id="T_ff072_level0_row5" class="row_heading level0 row5" >22</th>
      <td id="T_ff072_row5_col0" class="data row5 col0" >0</td>
      <td id="T_ff072_row5_col1" class="data row5 col1" >13</td>
      <td id="T_ff072_row5_col2" class="data row5 col2" >13</td>
    </tr>
    <tr>
      <th id="T_ff072_level0_row6" class="row_heading level0 row6" >24</th>
      <td id="T_ff072_row6_col0" class="data row6 col0" >0</td>
      <td id="T_ff072_row6_col1" class="data row6 col1" >5</td>
      <td id="T_ff072_row6_col2" class="data row6 col2" >5</td>
    </tr>
    <tr>
      <th id="T_ff072_level0_row7" class="row_heading level0 row7" >26</th>
      <td id="T_ff072_row7_col0" class="data row7 col0" >0</td>
      <td id="T_ff072_row7_col1" class="data row7 col1" >14</td>
      <td id="T_ff072_row7_col2" class="data row7 col2" >14</td>
    </tr>
    <tr>
      <th id="T_ff072_level0_row8" class="row_heading level0 row8" >41</th>
      <td id="T_ff072_row8_col0" class="data row8 col0" >0</td>
      <td id="T_ff072_row8_col1" class="data row8 col1" >38</td>
      <td id="T_ff072_row8_col2" class="data row8 col2" >38</td>
    </tr>
    <tr>
      <th id="T_ff072_level0_row9" class="row_heading level0 row9" >6</th>
      <td id="T_ff072_row9_col0" class="data row9 col0" >0</td>
      <td id="T_ff072_row9_col1" class="data row9 col1" >13</td>
      <td id="T_ff072_row9_col2" class="data row9 col2" >13</td>
    </tr>
    <tr>
      <th id="T_ff072_level0_row10" class="row_heading level0 row10" >Otros</th>
      <td id="T_ff072_row10_col0" class="data row10 col0" >0</td>
      <td id="T_ff072_row10_col1" class="data row10 col1" >16</td>
      <td id="T_ff072_row10_col2" class="data row10 col2" >16</td>
    </tr>
    <tr>
      <th id="T_ff072_level0_row11" class="row_heading level0 row11" >All</th>
      <td id="T_ff072_row11_col0" class="data row11 col0" >4314</td>
      <td id="T_ff072_row11_col1" class="data row11 col1" >110</td>
      <td id="T_ff072_row11_col2" class="data row11 col2" >4424</td>
    </tr>
  </tbody>
</table>



    Chi-cuadrado = 4424.000, p-value = 0.0000, dof = 10
    
    ============================================================
    Mother's qualification vs Father's qualification
    ============================================================



<table id="T_7b9be">
  <caption>Mother's qualification vs Father's qualification</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Father's qualification</th>
      <th id="T_7b9be_level0_col0" class="col_heading level0 col0" >1</th>
      <th id="T_7b9be_level0_col1" class="col_heading level0 col1" >12</th>
      <th id="T_7b9be_level0_col2" class="col_heading level0 col2" >19</th>
      <th id="T_7b9be_level0_col3" class="col_heading level0 col3" >2</th>
      <th id="T_7b9be_level0_col4" class="col_heading level0 col4" >3</th>
      <th id="T_7b9be_level0_col5" class="col_heading level0 col5" >37</th>
      <th id="T_7b9be_level0_col6" class="col_heading level0 col6" >38</th>
      <th id="T_7b9be_level0_col7" class="col_heading level0 col7" >39</th>
      <th id="T_7b9be_level0_col8" class="col_heading level0 col8" >4</th>
      <th id="T_7b9be_level0_col9" class="col_heading level0 col9" >5</th>
      <th id="T_7b9be_level0_col10" class="col_heading level0 col10" >Otros</th>
      <th id="T_7b9be_level0_col11" class="col_heading level0 col11" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Mother's qualification</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
      <th class="blank col4" >&nbsp;</th>
      <th class="blank col5" >&nbsp;</th>
      <th class="blank col6" >&nbsp;</th>
      <th class="blank col7" >&nbsp;</th>
      <th class="blank col8" >&nbsp;</th>
      <th class="blank col9" >&nbsp;</th>
      <th class="blank col10" >&nbsp;</th>
      <th class="blank col11" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_7b9be_level0_row0" class="row_heading level0 row0" >1</th>
      <td id="T_7b9be_row0_col0" class="data row0 col0" >424</td>
      <td id="T_7b9be_row0_col1" class="data row0 col1" >12</td>
      <td id="T_7b9be_row0_col2" class="data row0 col2" >275</td>
      <td id="T_7b9be_row0_col3" class="data row0 col3" >19</td>
      <td id="T_7b9be_row0_col4" class="data row0 col4" >76</td>
      <td id="T_7b9be_row0_col5" class="data row0 col5" >100</td>
      <td id="T_7b9be_row0_col6" class="data row0 col6" >136</td>
      <td id="T_7b9be_row0_col7" class="data row0 col7" >5</td>
      <td id="T_7b9be_row0_col8" class="data row0 col8" >9</td>
      <td id="T_7b9be_row0_col9" class="data row0 col9" >2</td>
      <td id="T_7b9be_row0_col10" class="data row0 col10" >11</td>
      <td id="T_7b9be_row0_col11" class="data row0 col11" >1069</td>
    </tr>
    <tr>
      <th id="T_7b9be_level0_row1" class="row_heading level0 row1" >12</th>
      <td id="T_7b9be_row1_col0" class="data row1 col0" >10</td>
      <td id="T_7b9be_row1_col1" class="data row1 col1" >9</td>
      <td id="T_7b9be_row1_col2" class="data row1 col2" >9</td>
      <td id="T_7b9be_row1_col3" class="data row1 col3" >1</td>
      <td id="T_7b9be_row1_col4" class="data row1 col4" >3</td>
      <td id="T_7b9be_row1_col5" class="data row1 col5" >3</td>
      <td id="T_7b9be_row1_col6" class="data row1 col6" >4</td>
      <td id="T_7b9be_row1_col7" class="data row1 col7" >0</td>
      <td id="T_7b9be_row1_col8" class="data row1 col8" >0</td>
      <td id="T_7b9be_row1_col9" class="data row1 col9" >2</td>
      <td id="T_7b9be_row1_col10" class="data row1 col10" >1</td>
      <td id="T_7b9be_row1_col11" class="data row1 col11" >42</td>
    </tr>
    <tr>
      <th id="T_7b9be_level0_row2" class="row_heading level0 row2" >19</th>
      <td id="T_7b9be_row2_col0" class="data row2 col0" >167</td>
      <td id="T_7b9be_row2_col1" class="data row2 col1" >6</td>
      <td id="T_7b9be_row2_col2" class="data row2 col2" >348</td>
      <td id="T_7b9be_row2_col3" class="data row2 col3" >6</td>
      <td id="T_7b9be_row2_col4" class="data row2 col4" >24</td>
      <td id="T_7b9be_row2_col5" class="data row2 col5" >198</td>
      <td id="T_7b9be_row2_col6" class="data row2 col6" >189</td>
      <td id="T_7b9be_row2_col7" class="data row2 col7" >3</td>
      <td id="T_7b9be_row2_col8" class="data row2 col8" >2</td>
      <td id="T_7b9be_row2_col9" class="data row2 col9" >1</td>
      <td id="T_7b9be_row2_col10" class="data row2 col10" >9</td>
      <td id="T_7b9be_row2_col11" class="data row2 col11" >953</td>
    </tr>
    <tr>
      <th id="T_7b9be_level0_row3" class="row_heading level0 row3" >2</th>
      <td id="T_7b9be_row3_col0" class="data row3 col0" >27</td>
      <td id="T_7b9be_row3_col1" class="data row3 col1" >1</td>
      <td id="T_7b9be_row3_col2" class="data row3 col2" >11</td>
      <td id="T_7b9be_row3_col3" class="data row3 col3" >11</td>
      <td id="T_7b9be_row3_col4" class="data row3 col4" >15</td>
      <td id="T_7b9be_row3_col5" class="data row3 col5" >7</td>
      <td id="T_7b9be_row3_col6" class="data row3 col6" >6</td>
      <td id="T_7b9be_row3_col7" class="data row3 col7" >1</td>
      <td id="T_7b9be_row3_col8" class="data row3 col8" >2</td>
      <td id="T_7b9be_row3_col9" class="data row3 col9" >0</td>
      <td id="T_7b9be_row3_col10" class="data row3 col10" >2</td>
      <td id="T_7b9be_row3_col11" class="data row3 col11" >83</td>
    </tr>
    <tr>
      <th id="T_7b9be_level0_row4" class="row_heading level0 row4" >3</th>
      <td id="T_7b9be_row4_col0" class="data row4 col0" >142</td>
      <td id="T_7b9be_row4_col1" class="data row4 col1" >2</td>
      <td id="T_7b9be_row4_col2" class="data row4 col2" >80</td>
      <td id="T_7b9be_row4_col3" class="data row4 col3" >24</td>
      <td id="T_7b9be_row4_col4" class="data row4 col4" >128</td>
      <td id="T_7b9be_row4_col5" class="data row4 col5" >14</td>
      <td id="T_7b9be_row4_col6" class="data row4 col6" >24</td>
      <td id="T_7b9be_row4_col7" class="data row4 col7" >5</td>
      <td id="T_7b9be_row4_col8" class="data row4 col8" >13</td>
      <td id="T_7b9be_row4_col9" class="data row4 col9" >4</td>
      <td id="T_7b9be_row4_col10" class="data row4 col10" >2</td>
      <td id="T_7b9be_row4_col11" class="data row4 col11" >438</td>
    </tr>
    <tr>
      <th id="T_7b9be_level0_row5" class="row_heading level0 row5" >37</th>
      <td id="T_7b9be_row5_col0" class="data row5 col0" >46</td>
      <td id="T_7b9be_row5_col1" class="data row5 col1" >4</td>
      <td id="T_7b9be_row5_col2" class="data row5 col2" >98</td>
      <td id="T_7b9be_row5_col3" class="data row5 col3" >4</td>
      <td id="T_7b9be_row5_col4" class="data row5 col4" >7</td>
      <td id="T_7b9be_row5_col5" class="data row5 col5" >705</td>
      <td id="T_7b9be_row5_col6" class="data row5 col6" >128</td>
      <td id="T_7b9be_row5_col7" class="data row5 col7" >1</td>
      <td id="T_7b9be_row5_col8" class="data row5 col8" >0</td>
      <td id="T_7b9be_row5_col9" class="data row5 col9" >0</td>
      <td id="T_7b9be_row5_col10" class="data row5 col10" >16</td>
      <td id="T_7b9be_row5_col11" class="data row5 col11" >1009</td>
    </tr>
    <tr>
      <th id="T_7b9be_level0_row6" class="row_heading level0 row6" >38</th>
      <td id="T_7b9be_row6_col0" class="data row6 col0" >53</td>
      <td id="T_7b9be_row6_col1" class="data row6 col1" >1</td>
      <td id="T_7b9be_row6_col2" class="data row6 col2" >124</td>
      <td id="T_7b9be_row6_col3" class="data row6 col3" >1</td>
      <td id="T_7b9be_row6_col4" class="data row6 col4" >7</td>
      <td id="T_7b9be_row6_col5" class="data row6 col5" >168</td>
      <td id="T_7b9be_row6_col6" class="data row6 col6" >203</td>
      <td id="T_7b9be_row6_col7" class="data row6 col7" >0</td>
      <td id="T_7b9be_row6_col8" class="data row6 col8" >0</td>
      <td id="T_7b9be_row6_col9" class="data row6 col9" >0</td>
      <td id="T_7b9be_row6_col10" class="data row6 col10" >5</td>
      <td id="T_7b9be_row6_col11" class="data row6 col11" >562</td>
    </tr>
    <tr>
      <th id="T_7b9be_level0_row7" class="row_heading level0 row7" >4</th>
      <td id="T_7b9be_row7_col0" class="data row7 col0" >13</td>
      <td id="T_7b9be_row7_col1" class="data row7 col1" >2</td>
      <td id="T_7b9be_row7_col2" class="data row7 col2" >9</td>
      <td id="T_7b9be_row7_col3" class="data row7 col3" >2</td>
      <td id="T_7b9be_row7_col4" class="data row7 col4" >7</td>
      <td id="T_7b9be_row7_col5" class="data row7 col5" >1</td>
      <td id="T_7b9be_row7_col6" class="data row7 col6" >2</td>
      <td id="T_7b9be_row7_col7" class="data row7 col7" >1</td>
      <td id="T_7b9be_row7_col8" class="data row7 col8" >9</td>
      <td id="T_7b9be_row7_col9" class="data row7 col9" >3</td>
      <td id="T_7b9be_row7_col10" class="data row7 col10" >0</td>
      <td id="T_7b9be_row7_col11" class="data row7 col11" >49</td>
    </tr>
    <tr>
      <th id="T_7b9be_level0_row8" class="row_heading level0 row8" >40</th>
      <td id="T_7b9be_row8_col0" class="data row8 col0" >2</td>
      <td id="T_7b9be_row8_col1" class="data row8 col1" >0</td>
      <td id="T_7b9be_row8_col2" class="data row8 col2" >2</td>
      <td id="T_7b9be_row8_col3" class="data row8 col3" >0</td>
      <td id="T_7b9be_row8_col4" class="data row8 col4" >0</td>
      <td id="T_7b9be_row8_col5" class="data row8 col5" >0</td>
      <td id="T_7b9be_row8_col6" class="data row8 col6" >1</td>
      <td id="T_7b9be_row8_col7" class="data row8 col7" >0</td>
      <td id="T_7b9be_row8_col8" class="data row8 col8" >1</td>
      <td id="T_7b9be_row8_col9" class="data row8 col9" >1</td>
      <td id="T_7b9be_row8_col10" class="data row8 col10" >2</td>
      <td id="T_7b9be_row8_col11" class="data row8 col11" >9</td>
    </tr>
    <tr>
      <th id="T_7b9be_level0_row9" class="row_heading level0 row9" >5</th>
      <td id="T_7b9be_row9_col0" class="data row9 col0" >5</td>
      <td id="T_7b9be_row9_col1" class="data row9 col1" >0</td>
      <td id="T_7b9be_row9_col2" class="data row9 col2" >0</td>
      <td id="T_7b9be_row9_col3" class="data row9 col3" >0</td>
      <td id="T_7b9be_row9_col4" class="data row9 col4" >7</td>
      <td id="T_7b9be_row9_col5" class="data row9 col5" >0</td>
      <td id="T_7b9be_row9_col6" class="data row9 col6" >0</td>
      <td id="T_7b9be_row9_col7" class="data row9 col7" >0</td>
      <td id="T_7b9be_row9_col8" class="data row9 col8" >3</td>
      <td id="T_7b9be_row9_col9" class="data row9 col9" >4</td>
      <td id="T_7b9be_row9_col10" class="data row9 col10" >2</td>
      <td id="T_7b9be_row9_col11" class="data row9 col11" >21</td>
    </tr>
    <tr>
      <th id="T_7b9be_level0_row10" class="row_heading level0 row10" >Otros</th>
      <td id="T_7b9be_row10_col0" class="data row10 col0" >15</td>
      <td id="T_7b9be_row10_col1" class="data row10 col1" >1</td>
      <td id="T_7b9be_row10_col2" class="data row10 col2" >12</td>
      <td id="T_7b9be_row10_col3" class="data row10 col3" >0</td>
      <td id="T_7b9be_row10_col4" class="data row10 col4" >8</td>
      <td id="T_7b9be_row10_col5" class="data row10 col5" >13</td>
      <td id="T_7b9be_row10_col6" class="data row10 col6" >9</td>
      <td id="T_7b9be_row10_col7" class="data row10 col7" >4</td>
      <td id="T_7b9be_row10_col8" class="data row10 col8" >0</td>
      <td id="T_7b9be_row10_col9" class="data row10 col9" >1</td>
      <td id="T_7b9be_row10_col10" class="data row10 col10" >126</td>
      <td id="T_7b9be_row10_col11" class="data row10 col11" >189</td>
    </tr>
    <tr>
      <th id="T_7b9be_level0_row11" class="row_heading level0 row11" >All</th>
      <td id="T_7b9be_row11_col0" class="data row11 col0" >904</td>
      <td id="T_7b9be_row11_col1" class="data row11 col1" >38</td>
      <td id="T_7b9be_row11_col2" class="data row11 col2" >968</td>
      <td id="T_7b9be_row11_col3" class="data row11 col3" >68</td>
      <td id="T_7b9be_row11_col4" class="data row11 col4" >282</td>
      <td id="T_7b9be_row11_col5" class="data row11 col5" >1209</td>
      <td id="T_7b9be_row11_col6" class="data row11 col6" >702</td>
      <td id="T_7b9be_row11_col7" class="data row11 col7" >20</td>
      <td id="T_7b9be_row11_col8" class="data row11 col8" >39</td>
      <td id="T_7b9be_row11_col9" class="data row11 col9" >18</td>
      <td id="T_7b9be_row11_col10" class="data row11 col10" >176</td>
      <td id="T_7b9be_row11_col11" class="data row11 col11" >4424</td>
    </tr>
  </tbody>
</table>



    Chi-cuadrado = 5209.850, p-value = 0.0000, dof = 100
    
    ============================================================
    Scholarship holder vs Debtor
    ============================================================



<table id="T_8c72f">
  <caption>Scholarship holder vs Debtor</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Debtor</th>
      <th id="T_8c72f_level0_col0" class="col_heading level0 col0" >False</th>
      <th id="T_8c72f_level0_col1" class="col_heading level0 col1" >True</th>
      <th id="T_8c72f_level0_col2" class="col_heading level0 col2" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Scholarship holder</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_8c72f_level0_row0" class="row_heading level0 row0" >False</th>
      <td id="T_8c72f_row0_col0" class="data row0 col0" >2906</td>
      <td id="T_8c72f_row0_col1" class="data row0 col1" >419</td>
      <td id="T_8c72f_row0_col2" class="data row0 col2" >3325</td>
    </tr>
    <tr>
      <th id="T_8c72f_level0_row1" class="row_heading level0 row1" >True</th>
      <td id="T_8c72f_row1_col0" class="data row1 col0" >1015</td>
      <td id="T_8c72f_row1_col1" class="data row1 col1" >84</td>
      <td id="T_8c72f_row1_col2" class="data row1 col2" >1099</td>
    </tr>
    <tr>
      <th id="T_8c72f_level0_row2" class="row_heading level0 row2" >All</th>
      <td id="T_8c72f_row2_col0" class="data row2 col0" >3921</td>
      <td id="T_8c72f_row2_col1" class="data row2 col1" >503</td>
      <td id="T_8c72f_row2_col2" class="data row2 col2" >4424</td>
    </tr>
  </tbody>
</table>



    Chi-cuadrado = 19.661, p-value = 0.0000, dof = 1
    
    ============================================================
    Gender vs Course
    ============================================================



<table id="T_03d9f">
  <caption>Gender vs Course</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Course</th>
      <th id="T_03d9f_level0_col0" class="col_heading level0 col0" >171</th>
      <th id="T_03d9f_level0_col1" class="col_heading level0 col1" >9070</th>
      <th id="T_03d9f_level0_col2" class="col_heading level0 col2" >9085</th>
      <th id="T_03d9f_level0_col3" class="col_heading level0 col3" >9147</th>
      <th id="T_03d9f_level0_col4" class="col_heading level0 col4" >9238</th>
      <th id="T_03d9f_level0_col5" class="col_heading level0 col5" >9254</th>
      <th id="T_03d9f_level0_col6" class="col_heading level0 col6" >9500</th>
      <th id="T_03d9f_level0_col7" class="col_heading level0 col7" >9670</th>
      <th id="T_03d9f_level0_col8" class="col_heading level0 col8" >9773</th>
      <th id="T_03d9f_level0_col9" class="col_heading level0 col9" >9991</th>
      <th id="T_03d9f_level0_col10" class="col_heading level0 col10" >Otros</th>
      <th id="T_03d9f_level0_col11" class="col_heading level0 col11" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >Gender</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
      <th class="blank col4" >&nbsp;</th>
      <th class="blank col5" >&nbsp;</th>
      <th class="blank col6" >&nbsp;</th>
      <th class="blank col7" >&nbsp;</th>
      <th class="blank col8" >&nbsp;</th>
      <th class="blank col9" >&nbsp;</th>
      <th class="blank col10" >&nbsp;</th>
      <th class="blank col11" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_03d9f_level0_row0" class="row_heading level0 row0" >0</th>
      <td id="T_03d9f_row0_col0" class="data row0 col0" >98</td>
      <td id="T_03d9f_row0_col1" class="data row0 col1" >130</td>
      <td id="T_03d9f_row0_col2" class="data row0 col2" >277</td>
      <td id="T_03d9f_row0_col3" class="data row0 col3" >218</td>
      <td id="T_03d9f_row0_col4" class="data row0 col4" >309</td>
      <td id="T_03d9f_row0_col5" class="data row0 col5" >152</td>
      <td id="T_03d9f_row0_col6" class="data row0 col6" >617</td>
      <td id="T_03d9f_row0_col7" class="data row0 col7" >146</td>
      <td id="T_03d9f_row0_col8" class="data row0 col8" >216</td>
      <td id="T_03d9f_row0_col9" class="data row0 col9" >132</td>
      <td id="T_03d9f_row0_col10" class="data row0 col10" >573</td>
      <td id="T_03d9f_row0_col11" class="data row0 col11" >2868</td>
    </tr>
    <tr>
      <th id="T_03d9f_level0_row1" class="row_heading level0 row1" >1</th>
      <td id="T_03d9f_row1_col0" class="data row1 col0" >117</td>
      <td id="T_03d9f_row1_col1" class="data row1 col1" >96</td>
      <td id="T_03d9f_row1_col2" class="data row1 col2" >60</td>
      <td id="T_03d9f_row1_col3" class="data row1 col3" >162</td>
      <td id="T_03d9f_row1_col4" class="data row1 col4" >46</td>
      <td id="T_03d9f_row1_col5" class="data row1 col5" >100</td>
      <td id="T_03d9f_row1_col6" class="data row1 col6" >149</td>
      <td id="T_03d9f_row1_col7" class="data row1 col7" >122</td>
      <td id="T_03d9f_row1_col8" class="data row1 col8" >115</td>
      <td id="T_03d9f_row1_col9" class="data row1 col9" >136</td>
      <td id="T_03d9f_row1_col10" class="data row1 col10" >453</td>
      <td id="T_03d9f_row1_col11" class="data row1 col11" >1556</td>
    </tr>
    <tr>
      <th id="T_03d9f_level0_row2" class="row_heading level0 row2" >All</th>
      <td id="T_03d9f_row2_col0" class="data row2 col0" >215</td>
      <td id="T_03d9f_row2_col1" class="data row2 col1" >226</td>
      <td id="T_03d9f_row2_col2" class="data row2 col2" >337</td>
      <td id="T_03d9f_row2_col3" class="data row2 col3" >380</td>
      <td id="T_03d9f_row2_col4" class="data row2 col4" >355</td>
      <td id="T_03d9f_row2_col5" class="data row2 col5" >252</td>
      <td id="T_03d9f_row2_col6" class="data row2 col6" >766</td>
      <td id="T_03d9f_row2_col7" class="data row2 col7" >268</td>
      <td id="T_03d9f_row2_col8" class="data row2 col8" >331</td>
      <td id="T_03d9f_row2_col9" class="data row2 col9" >268</td>
      <td id="T_03d9f_row2_col10" class="data row2 col10" >1026</td>
      <td id="T_03d9f_row2_col11" class="data row2 col11" >4424</td>
    </tr>
  </tbody>
</table>



    Chi-cuadrado = 333.591, p-value = 0.0000, dof = 10
    
    ============================================================
    any_qualification_unknown vs Displaced
    ============================================================



<table id="T_00e63">
  <caption>any_qualification_unknown vs Displaced</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Displaced</th>
      <th id="T_00e63_level0_col0" class="col_heading level0 col0" >False</th>
      <th id="T_00e63_level0_col1" class="col_heading level0 col1" >True</th>
      <th id="T_00e63_level0_col2" class="col_heading level0 col2" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >any_qualification_unknown</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_00e63_level0_row0" class="row_heading level0 row0" >False</th>
      <td id="T_00e63_row0_col0" class="data row0 col0" >1923</td>
      <td id="T_00e63_row0_col1" class="data row0 col1" >2359</td>
      <td id="T_00e63_row0_col2" class="data row0 col2" >4282</td>
    </tr>
    <tr>
      <th id="T_00e63_level0_row1" class="row_heading level0 row1" >True</th>
      <td id="T_00e63_row1_col0" class="data row1 col0" >75</td>
      <td id="T_00e63_row1_col1" class="data row1 col1" >67</td>
      <td id="T_00e63_row1_col2" class="data row1 col2" >142</td>
    </tr>
    <tr>
      <th id="T_00e63_level0_row2" class="row_heading level0 row2" >All</th>
      <td id="T_00e63_row2_col0" class="data row2 col0" >1998</td>
      <td id="T_00e63_row2_col1" class="data row2 col1" >2426</td>
      <td id="T_00e63_row2_col2" class="data row2 col2" >4424</td>
    </tr>
  </tbody>
</table>



    Chi-cuadrado = 3.159, p-value = 0.0755, dof = 1
    
    ============================================================
    zero_approved_1st_sem vs Debtor
    ============================================================



<table id="T_8f763">
  <caption>zero_approved_1st_sem vs Debtor</caption>
  <thead>
    <tr>
      <th class="index_name level0" >Debtor</th>
      <th id="T_8f763_level0_col0" class="col_heading level0 col0" >False</th>
      <th id="T_8f763_level0_col1" class="col_heading level0 col1" >True</th>
      <th id="T_8f763_level0_col2" class="col_heading level0 col2" >All</th>
    </tr>
    <tr>
      <th class="index_name level0" >zero_approved_1st_sem</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_8f763_level0_row0" class="row_heading level0 row0" >False</th>
      <td id="T_8f763_row0_col0" class="data row0 col0" >3331</td>
      <td id="T_8f763_row0_col1" class="data row0 col1" >375</td>
      <td id="T_8f763_row0_col2" class="data row0 col2" >3706</td>
    </tr>
    <tr>
      <th id="T_8f763_level0_row1" class="row_heading level0 row1" >True</th>
      <td id="T_8f763_row1_col0" class="data row1 col0" >590</td>
      <td id="T_8f763_row1_col1" class="data row1 col1" >128</td>
      <td id="T_8f763_row1_col2" class="data row1 col2" >718</td>
    </tr>
    <tr>
      <th id="T_8f763_level0_row2" class="row_heading level0 row2" >All</th>
      <td id="T_8f763_row2_col0" class="data row2 col0" >3921</td>
      <td id="T_8f763_row2_col1" class="data row2 col1" >503</td>
      <td id="T_8f763_row2_col2" class="data row2 col2" >4424</td>
    </tr>
  </tbody>
</table>



    Chi-cuadrado = 34.706, p-value = 0.0000, dof = 1


### Categorical vs Numerical Variables (subconjunto justificado)

    
    ============================================================
    Marital status vs Age at enrollment
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_29_1.png)
    


    Kruskal-Wallis H = 1039.951, p-value = 0.0000
    
    ============================================================
    Daytime/evening attendance vs Age at enrollment
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_29_3.png)
    


    Kruskal-Wallis H = 781.551, p-value = 0.0000
    
    ============================================================
    Course vs Application order
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_29_5.png)
    


    Kruskal-Wallis H = 430.810, p-value = 0.0000
    
    ============================================================
    Debtor vs Admission grade
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_29_7.png)
    


    Kruskal-Wallis H = 2.725, p-value = 0.0988
    
    ============================================================
    applied_as_mature_student vs Age at enrollment
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_29_9.png)
    


    Kruskal-Wallis H = 1542.932, p-value = 0.0000
    
    ============================================================
    Scholarship holder vs Curricular units 1st sem (credited)
    ============================================================



    
![png](3_2_analisis_bivariable_files/3_2_analisis_bivariable_29_11.png)
    


    Kruskal-Wallis H = 40.597, p-value = 0.0000


## 📊 Analysis of Results

### Target vs Numerical Variables

**Jerarquía clara de fuerza predictiva** (por estadístico H de Kruskal-Wallis):
resultados académicos (`approved`, `grade`: H entre 1000-1900) >> actividad
académica (`enrolled`, `evaluations`: H entre 130-270) >> eventos raros
(`credited`, `without evaluations`: H entre 2-40, algunos ni siquiera
significativos). El desempeño real importa mucho más que la sola
participación.

`Age at enrollment` (H=375.1) y `Admission grade` (H=73.2) confirman su
relevancia ya anticipada desde el Paso 3.1.

**Hallazgo no anticipado**: `Unemployment rate` (H=12.9) y `GDP` (H=14.4)
sí muestran relación estadísticamente significativa con `Target`, pese a
ser variables de cohorte, no individuales (advertencia del Paso 3.1). Esto
sugiere que las condiciones macroeconómicas del año de ingreso sí dejan
una huella real en la tasa de deserción de esa cohorte — un efecto de
contexto histórico, no de característica del estudiante, pero real.

> **🔄 Actualización (octubre de 2026).** Estas relaciones se recalculan en el notebook 3.4. Las
> variables macroeconómicas se mantienen como indicadores de cohorte y su aporte se valida con
> ablación en el Paso 5.


### Target vs Categorical Variables

**Confirmación sistemática, no solo puntual, de la hipótesis de leakage.**
Las seis variables de "2do semestre" muestran, sin excepción, un H más
alto que su contraparte de "1er semestre":

| Variable | H (1er sem) | H (2do sem) | Incremento |
|---|---|---|---|
| approved | 1561.7 | 1892.3 | +21% |
| grade | 1094.2 | 1390.7 | +27% |
| evaluations | 130.7 | 182.9 | +40% |
| enrolled | 246.6 | 270.7 | +10% |
| without evaluations | 32.6 | 38.7 | +19% |
| credited | 2.4 (ns) | 7.1 | — |

No es un hallazgo aislado en una sola columna — es un patrón consistente
en las seis, lo cual es evidencia bastante más sólida que mirar una sola
variable.

> **🔄 Actualización (octubre de 2026).** `credited` aparece aquí sin relación significativa con
> la variable objetivo original (H = 2,4). Con la variable objetivo vigente resulta protectora:
> 2,0 % de deserción frente a 5,9 % en el segundo semestre (notebook 4.2).

**Tamaño de efecto (Cramér's V) — calibrando qué tan importante es cada
variable, más allá del p-valor.** Con n=4424, el chi-cuadrado crudo no es
comparable directamente entre variables con subgrupos de tamaño distinto.
Cramér's V normaliza por tamaño de muestra:

| Variable | χ² | Cramér's V | Interpretación |
|---|---|---|---|
| `zero_approved_2nd_sem` | 1324.3 | **0.55** | Efecto muy grande |
| `Tuition fees up to date` | 823.6 | **0.43** | Efecto grande |
| `Scholarship holder` | 409.9 | **0.30** | Efecto mediano-grande |
| `Debtor` | 259.3 | 0.24 | Efecto mediano |
| `Gender` | 233.3 | 0.23 | Efecto mediano |
| `mothers_qualification_unknown` | 109.1 | **0.16** | Efecto pequeño-moderado |
| `fathers_qualification_unknown` | 87.0 | **0.14** | Efecto pequeño-moderado |
| `Displaced` | 57.8 | 0.11 | Efecto pequeño |

Las variables financieras (`Tuition fees up to date`, `Scholarship
holder`) dominan claramente en tamaño de efecto global — más que
cualquier variable categórica individual salvo la propia bandera de
leakage.

> **🔄 Actualización (octubre de 2026).** Su peso se explica, al menos en parte, porque siguen al
> resultado final y no al momento de la salida (notebook 2, C12; notebook 4.1). Como la fuga de
> información no está confirmada, se evalúan en dos escenarios con el mismo peso (decisión 6).

**Banderas `*_qualification_unknown` — hallazgo real, pero de magnitud
más modesta de lo que sugiere el salto porcentual bruto:**

| | Dropout (conocido) | Dropout (desconocido) | n (desconocido) |
|---|---|---|---|
| Madre | 30.9% | **73.8%** | 130 (2.9%) |
| Padre | 31.1% | **72.3%** | 112 (2.5%) |

El salto dentro del subgrupo es dramático (más del doble), pero como el
subgrupo mismo es diminuto (~3% de la muestra), el tamaño de efecto
agregado (Cramér's V ≈ 0.14-0.16) es modesto — mucho menor que las
variables financieras. **Distinción importante para la tesis**: esto es
una señal individualmente muy fuerte para un subgrupo pequeño, no
necesariamente una variable globalmente importante para el modelo
completo — SHAP (Paso 7) dará la medida definitiva de cuál de las dos
cosas termina pesando más en la práctica.

Un patrón adicional dentro de este hallazgo: cuando el dato es
desconocido, la categoría `Enrolled` casi desaparece (2.3-2.7%, frente al
17.9% base) — estos estudiantes tienen desenlaces más "resueltos"
(desertan o se gradúan, rara vez quedan en curso indefinidamente). Este
mismo patrón se repite después en el grupo de edad 31+ (ver más abajo).

También conecta con otro hallazgo: la categoría **"Otros"** de
`Mother's/Father's qualification` (niveles educativos menos frecuentes,
agrupados) mostró 67.2%/67.6% de deserción — muy cercano al 72-74% del
flag "Unknown". Es plausible que "no se sabe" funcione como una versión
aún más extrema de "nivel educativo bajo o atípico", no como un fenómeno
completamente distinto — misma desventaja familiar, un paso más allá.

> **🔄 Actualización (octubre de 2026).** Las banderas de dato desconocido se reemplazaron por la
> categoría `no_registrado` del nivel educativo agrupado por significado (notebook 4.2). Su
> relación con la variable objetivo vigente se revisa en el notebook 3.4.

**Hallazgo contraintuitivo**: `Displaced` (estudiante desplazado de su
lugar de residencia) muestra **menor** deserción que quienes no se
desplazaron:

| | Dropout |
|---|---|
| No desplazado | 37.6% |
| **Desplazado** | **27.6%** (menor) |

Es lo opuesto a lo esperable si se asume que alejarse de casa añade
dificultad. Una interpretación plausible (a validar, no una conclusión
cerrada): mudarse para estudiar exige una inversión y decisión mayores,
lo que podría filtrar hacia estudiantes más comprometidos desde el
inicio — mientras que estudiantes locales podrían tener más obligaciones
paralelas (trabajo, familia) que compiten con sus estudios.

> **🔄 Actualización (octubre de 2026).** Hallazgo por revisar con la variable objetivo vigente en
> el notebook 3.4.

**Asimetría entre ocupación de madre y padre**: `Mother's occupation`
(χ²=211.7) tiene una asociación notablemente más fuerte con `Target` que
`Father's occupation` (χ²=75.6), con la misma estructura de categorías
(dof=20 ambas). Además, en `Mother's occupation` las categorías atípicas
(código 0 = "Estudiante", 68.8% dropout; código 90 = "Otra situación",
72.9% dropout) muestran tasas mucho más altas que las categorías
ocupacionales "normales" (todas entre 27-38%) — sugiriendo que lo que
más pesa no es tanto el nivel socioeconómico de la ocupación materna en
sí, sino situaciones familiares atípicas.

> **🔄 Actualización (octubre de 2026).** Se revisa en el notebook 3.4 con la ocupación agrupada
> por nivel de calificación. El notebook 3.3 ya mostró que la asimetría es en parte un artefacto
> del agrupamiento por frecuencia.

**Vías de admisión no tradicionales, más allá de la edad**:
`Application mode` (χ²=443.6, la más fuerte entre las multi-categoría)
muestra un patrón claro: entrada por vía estándar (código 1 = "1ª fase
contingente general") tiene 20.2% de deserción, mientras que vías
alternativas tienen deserción mucho mayor — código 7 ("ya tiene otro
título superior"): 61.2%; código 39 ("mayor de 23 años"): 55.4%; código
42 ("transferencia"): 44.2%. Esto complementa, y va más allá de, el
hallazgo de `Age at enrollment` — no es solo la edad, es el *tipo de
trayectoria* de ingreso lo que señala riesgo.

> **🔄 Actualización (octubre de 2026).** Corregido en el notebook 3.3: controlando la edad, las
> vías de ingreso se parecen. Se revisa de nuevo con la variable objetivo vigente en el notebook 3.4.

**Heterogeneidad real entre programas**: `Course` (χ²=435.6) muestra
extremos marcados — "Gestión (nocturno)" con 50.7% de deserción frente a
"Enfermería" con apenas 15.4%. La sección nocturna de Gestión (50.7%)
duplica la deserción de su versión diurna (35.3%), consistente con el
hallazgo de que `Daytime/evening attendance` está fuertemente asociado a
`Age at enrollment` (estudiantes nocturnos, probablemente con más
obligaciones externas).

### Resolución de la hipótesis de leakage temporal

**Confirmada, con magnitud que refuerza la interpretación de leakage por
sobre la de predictor legítimo.** χ²=1324.3, p<0.0001, Cramér's V=0.55
(el efecto más grande de todo el análisis categórico):

| `zero_approved_2nd_sem` | Dropout |
|---|---|
| False | 19.5% |
| **True** | **83.6%** |

Una relación de esta magnitud (83.6% vs. 19.5%, con el mayor tamaño de
efecto detectado en todo el paso) es más consistente con que ambas
variables midan esencialmente *el mismo evento* que con una relación
predictiva genuina — sumado al argumento temporal ya documentado, hay
ahora **tres** líneas de evidencia independientes apuntando a excluir
`Curricular units 2nd sem (approved)` del modelo de identificación
temprana: lógica de disponibilidad temporal, magnitud estadística
extrema, y el mayor tamaño de efecto de todo el análisis.

> **🔄 Actualización (octubre de 2026).** La hipótesis se confirmó: las variables del segundo
> semestre describen la deserción en vez de anticiparla. Esto llevó al rediseño de la variable
> objetivo (decisiones 1, 2 y 5): el segundo semestre ya no se usa para predecir y su nota cero
> define el evento del periodo 2 (notebook 4.1).

### Numerical vs Numerical Variables

La matriz de correlación de Spearman confirma dos bloques internos
fuertemente correlacionados (las 5 variables de 1er semestre entre sí, y
las 5 de 2do semestre entre sí) — esperable, ya que quien se matricula en
más materias también las evalúa y aprueba más.

**Hallazgo relevante para la decisión de exclusión por leakage**: existe
correlación notable *entre* el bloque de 1er y el de 2do semestre, no
solo dentro de cada uno — un estudiante con buen desempeño en 1er
semestre tiende a tener buen desempeño en 2do también. Esto significa que
excluir las variables de 2do semestre (por el leakage confirmado) **no
pierde tanta información única** como parecería a primera vista: buena
parte de lo que "2do semestre aprobado" aportaría ya está capturado por
"1er semestre aprobado", sin el problema temporal.

`Age at enrollment` aparece con correlación cercana a cero frente a todo
el bloque académico — consistente con que su relación con la deserción
no es lineal/monótona simple (ver siguiente sección). Las tres variables
macroeconómicas (`Unemployment rate`, `Inflation rate`, `GDP`) aparecen
prácticamente aisladas del resto de variables, consistente con ser efecto
de cohorte y no características individuales del estudiante.

### Relación de Age at enrollment con Target — no es una "U", es un umbral que se satura

Corrección de la hipótesis inicial: no se observa la forma de "U" que se
esperaba (jóvenes y mayores con más riesgo, grupo medio más seguro). El
patrón real es un **umbral que se satura**:

| Grupo de edad | Dropout | Enrolled | Graduate |
|---|---|---|---|
| 17-20 | ~21% | ~19% | ~60% |
| 21-23 | ~32% | ~21% | ~46% |
| 24-30 | ~55% | ~17% | ~27% |
| 31+ | ~54% | ~12% | ~34% |

La deserción sube de forma consistente hasta los 24-30 años, y luego se
estabiliza en el grupo de 31+ (54%, prácticamente igual) — no vuelve a
bajar. Sigue siendo una relación monótona entre estos 4 grupos, por lo
que Kruskal-Wallis (H=375.1) y Spearman sí la detectan adecuadamente; el
valor real de este chequeo adicional fue precisar *dónde* se satura el
umbral, no revelar una relación oculta que los tests hubieran pasado por
alto.

Un matiz dentro de esto: aunque la tasa de Dropout es casi idéntica entre
24-30 y 31+, el grupo de 31+ tiene más `Graduate` (33.5% vs 27.5%) y menos
`Enrolled` (12.5% vs 17.5%) — mismo patrón de "desenlaces más resueltos"
ya visto en las banderas de qualification unknown: entre los estudiantes
mayores hay menos gente todavía en curso sin desenlace definido.

> **🔄 Actualización (octubre de 2026).** El patrón de umbral se revisa con la variable objetivo
> vigente en el notebook 3.4.

### Categorical vs Numerical Variables

- **`Marital status` vs `Age at enrollment`** (H=1040.0): el boxplot
  revela algo que el estadístico solo no muestra — el grupo "Soltero/a"
  (88.6% de la muestra) no es homogéneo: mezcla la mayoría de estudiantes
  tradicionales (mediana 20 años) con un número considerable de outliers
  hasta 61 años. Implicación práctica: `Marital status` por sí sola no
  distingue bien entre un estudiante joven y uno maduro si ambos están
  codificados como "soltero" — `Age at enrollment` o
  `applied_as_mature_student` son proxies más confiables para capturar el
  efecto de "estudiante no tradicional". Curiosamente, el grupo
  "Separado/a legalmente" (categoría pequeña) tiene la mediana de edad
  más alta de todas (44 años), aunque con un grupo tan chico podría ser
  ruido muestral.
- `applied_as_mature_student` vs `Age at enrollment`: H=1542.9 —
  confirma que el código 39 de `Application mode` captura efectivamente
  a estudiantes mayores, validando su uso como proxy categórico limpio
  del subgrupo "no tradicional".
- `Debtor` vs `Admission grade`: **no significativo** (p=0.099) — la
  precariedad financiera no proviene de haber entrado con notas de
  admisión más bajas; es un efecto independiente sobre la deserción, no
  mediado por el desempeño de admisión.
- `Daytime/evening attendance` vs `Age at enrollment`: H=781.6,
  significativo — coherente con la estructura demográfica esperada
  (estudiantes nocturnos, más probablemente mayores).
- `Course` vs `Application order`: H=430.8 — algunos programas
  consistentemente son "primera opción" de los estudiantes, otros no.
- `Scholarship holder` vs `Curricular units 1st sem (credited)`: H=40.6,
  significativo — confirma la interacción sugerida por la literatura
  internacional entre factor socioeconómico y créditos convalidados.

### Key Takeaways

1. **La hipótesis de leakage temporal queda resuelta con triple
   evidencia** (patrón sistemático en las 6 variables de semestre +
   magnitud estadística extrema + mayor tamaño de efecto de todo el
   análisis categórico) — recomendación: excluir `Curricular units 2nd
   sem (approved)` del modelo de identificación temprana en el Paso 4.
   La correlación con el bloque de 1er semestre sugiere que esta
   exclusión no pierde tanta información única como parecería.
2. **Las banderas de "unknown" son una señal fuerte pero acotada, no
   globalmente dominante**: el salto dentro del subgrupo es dramático
   (72-74% de deserción), pero al normalizar por tamaño de muestra
   (Cramér's V ≈ 0.14-0.16), su efecto agregado es modesto frente a las
   variables financieras (V=0.30-0.55). Aun así, valida la decisión de
   diseño del Paso 2 de preservarlas en vez de convertirlas en `NaN` sin
   más.
3. **Hallazgo contraintuitivo a documentar en la tesis**: estar
   `Displaced` se asocia con *menor* deserción, no mayor.
4. **`Age at enrollment` no tiene una relación en "U" con la deserción,
   sino un umbral que se satura** alrededor de los 24-30 años — y a
   partir de ahí los desenlaces se "resuelven" más (menos `Enrolled`,
   más `Graduate` proporcionalmente que en el grupo 24-30).
5. **No es solo la edad — es la vía de ingreso**: `Application mode`
   revela que entradas no tradicionales (transferencia, mayores de 23,
   ya poseer otro título) predicen deserción más allá de lo que explica
   `Age at enrollment` por sí sola. `Marital status`, en cambio, es un
   proxy poco confiable de "estudiante no tradicional" pese a su fuerte
   H estadístico.
6. **Asimetría madre/padre**: la ocupación de la madre pesa más que la
   del padre sobre la deserción — y lo que más importa dentro de esa
   variable son situaciones familiares atípicas, no un gradiente
   socioeconómico suave. La misma lógica de "atípico = mayor riesgo"
   conecta con el hallazgo de las banderas "unknown" y la categoría
   "Otros" de qualification.
7. `Gender` debe interpretarse con cautela en el modelo final — su
   relación con `Target` está parcialmente confundida con `Course`.
8. Con n=4424, la significancia estadística es fácil de alcanzar incluso
   para efectos pequeños — el tamaño del efecto (Cramér's V, no solo el
   p-valor) debe guiar qué variables priorizar, y SHAP (Paso 7) dará la
   medida definitiva de importancia práctica en el modelo conjunto.

   > **🔄 Actualización (octubre de 2026).** El punto 1 sigue vigente y llevó al rediseño. El punto 2
> cambió de forma: las banderas pasaron a la categoría `no_registrado`. Los puntos 3 a 7 se
> revisan con la variable objetivo vigente en el notebook 3.4. El punto 8 sigue vigente.

---

## 💡 Proposals and Ideas

- Los hallazgos de este paso alimentan directamente las decisiones del
  Paso 4 (Feature Engineering): exclusión/tratamiento de `Curricular
  units 2nd sem (approved)`, y confirmación de que las banderas
  `*_qualification_unknown` deben mantenerse como predictoras (con
  expectativa de contribución modesta pero real).
- Evaluar en el Paso 4 si `Application mode` aporta señal incremental
  sobre `Age at enrollment` y `applied_as_mature_student`, o si hay
  redundancia entre las tres.
- Documentar el hallazgo de `Displaced` como una observación a discutir
  cualitativamente en la tesis, no solo cuantitativamente.
- El Paso 3.3 (Multivariable) es el lugar natural para explorar si el
  efecto de `Gender` persiste al controlar por `Course` simultáneamente,
  y si la correlación entre bloques de 1er/2do semestre se mantiene al
  considerar más variables a la vez.

  > **🔄 Actualización (octubre de 2026).** Estado de estas propuestas: las variables del 2do
> semestre no se usan como predictoras (decisiones 1 y 5); las banderas de dato desconocido se
> reemplazaron por la categoría `no_registrado`; la redundancia entre vía de ingreso y edad se
> analizó en el notebook 3.3; y el efecto de género controlando el programa se revisa de nuevo
> en el notebook 3.4.

## 📖 References

- Zapata, J. R. (2024). *3.2 Análisis Bivariable*. Ciencia de datos en
  producción. <https://joserzapata.github.io/post/ciencia-datos-proyecto-python/3-analysis/bivariate-data-analysis/>
- Diccionario de variables completo: `docs/codebook_uci_dropout.md` (este
  repositorio)
- Jiménez-Macias et al. (2023). *Analyzing feature importance for a
  predictive undergraduate student dropout model*. Computer Science and
  Information Systems, 20(1), 175-194.
- Vaarma & Li (2024). *Predicting student dropouts with machine learning:
  An empirical study in Finnish higher education*. Technology in Society, 76.



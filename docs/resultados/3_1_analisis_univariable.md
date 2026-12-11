> Exportación sin código del notebook [`notebooks/3-analysis/uci/3_1_analisis_univariable.ipynb`](../../notebooks/3-analysis/uci/3_1_analisis_univariable.ipynb). Ejecutado el 10 de diciembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# Datos UCI — Paso 3.1: Análisis Univariable

**Tesis:** Predicción de deserción universitaria con ML
**Dataset:** Predict Students' Dropout and Academic Success — UCI ML Repository
**Autor:** Mateo Soto

> **Nota (diciembre de 2026).** Este notebook usa la variable objetivo original de la UCI, la misma
> del modelo predictivo (Experimento C). Las notas de octubre de 2026 se refieren a la primera
> versión del estudio, conservada en la etiqueta
> [`respaldo-antes-de-limpieza`](https://github.com/Mateoso/Desercion_Estudiantil_MCD/tree/respaldo-antes-de-limpieza),
> donde están los documentos y notebooks que citan.

> **🔄 Actualización (octubre de 2026).** Este notebook describe las variables con la variable
> objetivo original (deserción en algún momento de la carrera). El diseño actual predice si un
> estudiante dejará de aprobar en el **segundo semestre** (`docs/decisiones_diseno_experimento_a.md`).
>
> - **Sigue vigente:** las distribuciones, los ceros, la cardinalidad, los valores atípicos de
>   edad, la advertencia sobre las variables macroeconómicas como efecto de cohorte y la evidencia
>   de fuga temporal del 2do semestre (origen del rediseño).
> - **Superado:** la distribución de la variable objetivo y la "señal de alerta temprana" de cero
>   materias inscritas. Cada punto tiene una nota junto al texto original.
>
> La exploración con la variable objetivo definitiva está en el notebook 3.4.

### Description

Caracterización individual de cada una de las 39 columnas resultantes del
Paso 2 (`uci_dropout_typed.parquet`): estadísticas descriptivas y
visualización por variable, empezando por el target. Dado el volumen de
variables, se
usan dos funciones reutilizables en vez de repetir el código a mano por
cada columna.

    Python version:  3.12.13 (main, Jul 23 2026, 14:43:28) [Clang 22.1.3 ]
    Pandas version:  3.0.6


### 💾 Load data

El dataset ya tiene los tipos de datos correctos, resueltos en:
[Paso 2 - Exploración inicial de datos](../../notebooks/2-exploration/uci/2_exploracion_inicial.ipynb)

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





    Marital status                                    category
    Application mode                                  category
    Application order                                     int8
    Course                                            category
    Daytime/evening attendance                            bool
    Previous qualification                            category
    Previous qualification (grade)                     float64
    Nacionality                                       category
    Mother's qualification                            category
    Father's qualification                            category
    Mother's occupation                               category
    Father's occupation                               category
    Admission grade                                    float64
    Displaced                                             bool
    Educational special needs                             bool
    Debtor                                                bool
    Tuition fees up to date                               bool
    Gender                                            category
    Scholarship holder                                    bool
    Age at enrollment                                     int8
    International                                         bool
    Curricular units 1st sem (credited)                   int8
    Curricular units 1st sem (enrolled)                   int8
    Curricular units 1st sem (evaluations)                int8
    Curricular units 1st sem (approved)                   int8
    Curricular units 1st sem (grade)                   float64
    Curricular units 1st sem (without evaluations)        int8
    Curricular units 2nd sem (credited)                   int8
    Curricular units 2nd sem (enrolled)                   int8
    Curricular units 2nd sem (evaluations)                int8
    Curricular units 2nd sem (approved)                   int8
    Curricular units 2nd sem (grade)                   float64
    Curricular units 2nd sem (without evaluations)        int8
    Unemployment rate                                  float64
    Inflation rate                                     float64
    GDP                                                float64
    Target                                            category
    mothers_qualification_unknown                         bool
    fathers_qualification_unknown                         bool
    dtype: object






    (4424, 39)



    salida omitida: datos de estudiantes individuales


### 📊 Data description

**Nota:** Aquí no queda ningún ajuste de tipo pendiente — ya se resolvió en el Paso 2 que ninguna de estas
categóricas tiene un orden confiable (ver investigación documentada sobre
`Mother's/Father's qualification`).




    Mother's qualification    130
    Father's qualification    112
    dtype: int64






<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Application order</th>
      <th>Previous qualification (grade)</th>
      <th>Admission grade</th>
      <th>Age at enrollment</th>
      <th>Curricular units 1st sem (credited)</th>
      <th>Curricular units 1st sem (enrolled)</th>
      <th>Curricular units 1st sem (evaluations)</th>
      <th>Curricular units 1st sem (approved)</th>
      <th>Curricular units 1st sem (grade)</th>
      <th>Curricular units 1st sem (without evaluations)</th>
      <th>Curricular units 2nd sem (credited)</th>
      <th>Curricular units 2nd sem (enrolled)</th>
      <th>Curricular units 2nd sem (evaluations)</th>
      <th>Curricular units 2nd sem (approved)</th>
      <th>Curricular units 2nd sem (grade)</th>
      <th>Curricular units 2nd sem (without evaluations)</th>
      <th>Unemployment rate</th>
      <th>Inflation rate</th>
      <th>GDP</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>4424.00</td>
      <td>4424.00</td>
      <td>4424.00</td>
      <td>4424.00</td>
      <td>4424.00</td>
      <td>4424.00</td>
      <td>4424.00</td>
      <td>4424.00</td>
      <td>4424.00</td>
      <td>4424.00</td>
      <td>4424.00</td>
      <td>4424.00</td>
      <td>4424.00</td>
      <td>4424.00</td>
      <td>4424.00</td>
      <td>4424.00</td>
      <td>4424.00</td>
      <td>4424.00</td>
      <td>4424.00</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>1.73</td>
      <td>132.61</td>
      <td>126.98</td>
      <td>23.27</td>
      <td>0.71</td>
      <td>6.27</td>
      <td>8.30</td>
      <td>4.71</td>
      <td>10.64</td>
      <td>0.14</td>
      <td>0.54</td>
      <td>6.23</td>
      <td>8.06</td>
      <td>4.44</td>
      <td>10.23</td>
      <td>0.15</td>
      <td>11.57</td>
      <td>1.23</td>
      <td>0.00</td>
    </tr>
    <tr>
      <th>std</th>
      <td>1.31</td>
      <td>13.19</td>
      <td>14.48</td>
      <td>7.59</td>
      <td>2.36</td>
      <td>2.48</td>
      <td>4.18</td>
      <td>3.09</td>
      <td>4.84</td>
      <td>0.69</td>
      <td>1.92</td>
      <td>2.20</td>
      <td>3.95</td>
      <td>3.01</td>
      <td>5.21</td>
      <td>0.75</td>
      <td>2.66</td>
      <td>1.38</td>
      <td>2.27</td>
    </tr>
    <tr>
      <th>min</th>
      <td>0.00</td>
      <td>95.00</td>
      <td>95.00</td>
      <td>17.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>7.60</td>
      <td>-0.80</td>
      <td>-4.06</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>1.00</td>
      <td>125.00</td>
      <td>117.90</td>
      <td>19.00</td>
      <td>0.00</td>
      <td>5.00</td>
      <td>6.00</td>
      <td>3.00</td>
      <td>11.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>5.00</td>
      <td>6.00</td>
      <td>2.00</td>
      <td>10.75</td>
      <td>0.00</td>
      <td>9.40</td>
      <td>0.30</td>
      <td>-1.70</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>1.00</td>
      <td>133.10</td>
      <td>126.10</td>
      <td>20.00</td>
      <td>0.00</td>
      <td>6.00</td>
      <td>8.00</td>
      <td>5.00</td>
      <td>12.29</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>6.00</td>
      <td>8.00</td>
      <td>5.00</td>
      <td>12.20</td>
      <td>0.00</td>
      <td>11.10</td>
      <td>1.40</td>
      <td>0.32</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>2.00</td>
      <td>140.00</td>
      <td>134.80</td>
      <td>25.00</td>
      <td>0.00</td>
      <td>7.00</td>
      <td>10.00</td>
      <td>6.00</td>
      <td>13.40</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>7.00</td>
      <td>10.00</td>
      <td>6.00</td>
      <td>13.33</td>
      <td>0.00</td>
      <td>13.90</td>
      <td>2.60</td>
      <td>1.79</td>
    </tr>
    <tr>
      <th>max</th>
      <td>9.00</td>
      <td>190.00</td>
      <td>190.00</td>
      <td>70.00</td>
      <td>20.00</td>
      <td>26.00</td>
      <td>45.00</td>
      <td>26.00</td>
      <td>18.88</td>
      <td>12.00</td>
      <td>19.00</td>
      <td>23.00</td>
      <td>33.00</td>
      <td>20.00</td>
      <td>18.57</td>
      <td>12.00</td>
      <td>16.20</td>
      <td>3.70</td>
      <td>3.51</td>
    </tr>
  </tbody>
</table>
</div>






<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Marital status</th>
      <th>Application mode</th>
      <th>Course</th>
      <th>Daytime/evening attendance</th>
      <th>Previous qualification</th>
      <th>Nacionality</th>
      <th>Mother's qualification</th>
      <th>Father's qualification</th>
      <th>Mother's occupation</th>
      <th>Father's occupation</th>
      <th>Displaced</th>
      <th>Educational special needs</th>
      <th>Debtor</th>
      <th>Tuition fees up to date</th>
      <th>Gender</th>
      <th>Scholarship holder</th>
      <th>International</th>
      <th>Target</th>
      <th>mothers_qualification_unknown</th>
      <th>fathers_qualification_unknown</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>4424</td>
      <td>4424</td>
      <td>4424</td>
      <td>4424</td>
      <td>4424</td>
      <td>4424</td>
      <td>4294</td>
      <td>4312</td>
      <td>4424</td>
      <td>4424</td>
      <td>4424</td>
      <td>4424</td>
      <td>4424</td>
      <td>4424</td>
      <td>4424</td>
      <td>4424</td>
      <td>4424</td>
      <td>4424</td>
      <td>4424</td>
      <td>4424</td>
    </tr>
    <tr>
      <th>unique</th>
      <td>6</td>
      <td>18</td>
      <td>17</td>
      <td>2</td>
      <td>17</td>
      <td>21</td>
      <td>28</td>
      <td>33</td>
      <td>32</td>
      <td>46</td>
      <td>2</td>
      <td>2</td>
      <td>2</td>
      <td>2</td>
      <td>2</td>
      <td>2</td>
      <td>2</td>
      <td>3</td>
      <td>2</td>
      <td>2</td>
    </tr>
    <tr>
      <th>top</th>
      <td>1</td>
      <td>1</td>
      <td>9500</td>
      <td>True</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
      <td>37</td>
      <td>9</td>
      <td>9</td>
      <td>True</td>
      <td>False</td>
      <td>False</td>
      <td>True</td>
      <td>0</td>
      <td>False</td>
      <td>False</td>
      <td>Graduate</td>
      <td>False</td>
      <td>False</td>
    </tr>
    <tr>
      <th>freq</th>
      <td>3919</td>
      <td>1708</td>
      <td>766</td>
      <td>3941</td>
      <td>3717</td>
      <td>4314</td>
      <td>1069</td>
      <td>1209</td>
      <td>1577</td>
      <td>1010</td>
      <td>2426</td>
      <td>4373</td>
      <td>3921</td>
      <td>3896</td>
      <td>2868</td>
      <td>3325</td>
      <td>4314</td>
      <td>2209</td>
      <td>4294</td>
      <td>4312</td>
    </tr>
  </tbody>
</table>
</div>



## Target Variable = Target

Se analiza primero y por separado — no entra en los loops de abajo.

> **🔄 Actualización (octubre de 2026).** La variable objetivo vigente es la nota promedio igual a
> cero por primera vez en el semestre siguiente: 12,8 % de deserción en el periodo 1 y 5,3 % en
> el periodo 2, el resultado central. Su análisis está en el notebook 3.4.




    Target
    Graduate    2209
    Dropout     1421
    Enrolled     794
    Name: count, dtype: int64




    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_16_0.png)
    


## 📈 Univariate Analysis

### Numerical Variables

    19 variables numéricas





    ['Application order',
     'Previous qualification (grade)',
     'Admission grade',
     'Age at enrollment',
     'Curricular units 1st sem (credited)',
     'Curricular units 1st sem (enrolled)',
     'Curricular units 1st sem (evaluations)',
     'Curricular units 1st sem (approved)',
     'Curricular units 1st sem (grade)',
     'Curricular units 1st sem (without evaluations)',
     'Curricular units 2nd sem (credited)',
     'Curricular units 2nd sem (enrolled)',
     'Curricular units 2nd sem (evaluations)',
     'Curricular units 2nd sem (approved)',
     'Curricular units 2nd sem (grade)',
     'Curricular units 2nd sem (without evaluations)',
     'Unemployment rate',
     'Inflation rate',
     'GDP']



    
    ============================================================
    Application order
    ============================================================
    count   4424.00
    mean       1.73
    std        1.31
    min        0.00
    25%        1.00
    50%        1.00
    75%        2.00
    max        9.00
    Name: Application order, dtype: float64
    
    Valores únicos: 8
    % de ceros: 0.0%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_1.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_2.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_3.png)
    


    
    ============================================================
    Previous qualification (grade)
    ============================================================
    count   4424.00
    mean     132.61
    std       13.19
    min       95.00
    25%      125.00
    50%      133.10
    75%      140.00
    max      190.00
    Name: Previous qualification (grade), dtype: float64
    
    Valores únicos: 101
    % de ceros: 0.0%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_5.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_6.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_7.png)
    


    
    ============================================================
    Admission grade
    ============================================================
    count   4424.00
    mean     126.98
    std       14.48
    min       95.00
    25%      117.90
    50%      126.10
    75%      134.80
    max      190.00
    Name: Admission grade, dtype: float64
    
    Valores únicos: 620
    % de ceros: 0.0%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_9.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_10.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_11.png)
    


    
    ============================================================
    Age at enrollment
    ============================================================
    count   4424.00
    mean      23.27
    std        7.59
    min       17.00
    25%       19.00
    50%       20.00
    75%       25.00
    max       70.00
    Name: Age at enrollment, dtype: float64
    
    Valores únicos: 46
    % de ceros: 0.0%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_13.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_14.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_15.png)
    


    
    ============================================================
    Curricular units 1st sem (credited)
    ============================================================
    count   4424.00
    mean       0.71
    std        2.36
    min        0.00
    25%        0.00
    50%        0.00
    75%        0.00
    max       20.00
    Name: Curricular units 1st sem (credited), dtype: float64
    
    Valores únicos: 21
    % de ceros: 87.0%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_17.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_18.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_19.png)
    


    
    ============================================================
    Curricular units 1st sem (enrolled)
    ============================================================
    count   4424.00
    mean       6.27
    std        2.48
    min        0.00
    25%        5.00
    50%        6.00
    75%        7.00
    max       26.00
    Name: Curricular units 1st sem (enrolled), dtype: float64
    
    Valores únicos: 23
    % de ceros: 4.1%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_21.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_22.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_23.png)
    


    
    ============================================================
    Curricular units 1st sem (evaluations)
    ============================================================
    count   4424.00
    mean       8.30
    std        4.18
    min        0.00
    25%        6.00
    50%        8.00
    75%       10.00
    max       45.00
    Name: Curricular units 1st sem (evaluations), dtype: float64
    
    Valores únicos: 35
    % de ceros: 7.9%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_25.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_26.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_27.png)
    


    
    ============================================================
    Curricular units 1st sem (approved)
    ============================================================
    count   4424.00
    mean       4.71
    std        3.09
    min        0.00
    25%        3.00
    50%        5.00
    75%        6.00
    max       26.00
    Name: Curricular units 1st sem (approved), dtype: float64
    
    Valores únicos: 23
    % de ceros: 16.2%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_29.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_30.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_31.png)
    


    
    ============================================================
    Curricular units 1st sem (grade)
    ============================================================
    count   4424.00
    mean      10.64
    std        4.84
    min        0.00
    25%       11.00
    50%       12.29
    75%       13.40
    max       18.88
    Name: Curricular units 1st sem (grade), dtype: float64
    
    Valores únicos: 805
    % de ceros: 16.2%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_33.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_34.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_35.png)
    


    
    ============================================================
    Curricular units 1st sem (without evaluations)
    ============================================================
    count   4424.00
    mean       0.14
    std        0.69
    min        0.00
    25%        0.00
    50%        0.00
    75%        0.00
    max       12.00
    Name: Curricular units 1st sem (without evaluations), dtype: float64
    
    Valores únicos: 11
    % de ceros: 93.4%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_37.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_38.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_39.png)
    


    
    ============================================================
    Curricular units 2nd sem (credited)
    ============================================================
    count   4424.00
    mean       0.54
    std        1.92
    min        0.00
    25%        0.00
    50%        0.00
    75%        0.00
    max       19.00
    Name: Curricular units 2nd sem (credited), dtype: float64
    
    Valores únicos: 19
    % de ceros: 88.0%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_41.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_42.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_43.png)
    


    
    ============================================================
    Curricular units 2nd sem (enrolled)
    ============================================================
    count   4424.00
    mean       6.23
    std        2.20
    min        0.00
    25%        5.00
    50%        6.00
    75%        7.00
    max       23.00
    Name: Curricular units 2nd sem (enrolled), dtype: float64
    
    Valores únicos: 22
    % de ceros: 4.1%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_45.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_46.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_47.png)
    


    
    ============================================================
    Curricular units 2nd sem (evaluations)
    ============================================================
    count   4424.00
    mean       8.06
    std        3.95
    min        0.00
    25%        6.00
    50%        8.00
    75%       10.00
    max       33.00
    Name: Curricular units 2nd sem (evaluations), dtype: float64
    
    Valores únicos: 30
    % de ceros: 9.1%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_49.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_50.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_51.png)
    


    
    ============================================================
    Curricular units 2nd sem (approved)
    ============================================================
    count   4424.00
    mean       4.44
    std        3.01
    min        0.00
    25%        2.00
    50%        5.00
    75%        6.00
    max       20.00
    Name: Curricular units 2nd sem (approved), dtype: float64
    
    Valores únicos: 20
    % de ceros: 19.7%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_53.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_54.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_55.png)
    


    
    ============================================================
    Curricular units 2nd sem (grade)
    ============================================================
    count   4424.00
    mean      10.23
    std        5.21
    min        0.00
    25%       10.75
    50%       12.20
    75%       13.33
    max       18.57
    Name: Curricular units 2nd sem (grade), dtype: float64
    
    Valores únicos: 786
    % de ceros: 19.7%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_57.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_58.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_59.png)
    


    
    ============================================================
    Curricular units 2nd sem (without evaluations)
    ============================================================
    count   4424.00
    mean       0.15
    std        0.75
    min        0.00
    25%        0.00
    50%        0.00
    75%        0.00
    max       12.00
    Name: Curricular units 2nd sem (without evaluations), dtype: float64
    
    Valores únicos: 10
    % de ceros: 93.6%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_61.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_62.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_63.png)
    


    
    ============================================================
    Unemployment rate
    ============================================================
    count   4424.00
    mean      11.57
    std        2.66
    min        7.60
    25%        9.40
    50%       11.10
    75%       13.90
    max       16.20
    Name: Unemployment rate, dtype: float64
    
    Valores únicos: 10
    % de ceros: 0.0%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_65.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_66.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_67.png)
    


    
    ============================================================
    Inflation rate
    ============================================================
    count   4424.00
    mean       1.23
    std        1.38
    min       -0.80
    25%        0.30
    50%        1.40
    75%        2.60
    max        3.70
    Name: Inflation rate, dtype: float64
    
    Valores únicos: 9
    % de ceros: 0.0%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_69.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_70.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_71.png)
    


    
    ============================================================
    GDP
    ============================================================
    count   4424.00
    mean       0.00
    std        2.27
    min       -4.06
    25%       -1.70
    50%        0.32
    75%        1.79
    max        3.51
    Name: GDP, dtype: float64
    
    Valores únicos: 10
    % de ceros: 0.0%



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_73.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_74.png)
    



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_23_75.png)
    


### Categorical Variables

    19 variables categóricas/booleanas





    ['Marital status',
     'Application mode',
     'Course',
     'Daytime/evening attendance',
     'Previous qualification',
     'Nacionality',
     "Mother's qualification",
     "Father's qualification",
     "Mother's occupation",
     "Father's occupation",
     'Displaced',
     'Educational special needs',
     'Debtor',
     'Tuition fees up to date',
     'Gender',
     'Scholarship holder',
     'International',
     'mothers_qualification_unknown',
     'fathers_qualification_unknown']



    
    ============================================================
    Marital status
    ============================================================
    count     4424
    unique       6
    top          1
    freq      3919
    Name: Marital status, dtype: object
    
    Valores únicos: 6



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_1.png)
    


    
    ============================================================
    Application mode
    ============================================================
    count     4424
    unique      18
    top          1
    freq      1708
    Name: Application mode, dtype: object
    
    Valores únicos: 18



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_3.png)
    


    
    ============================================================
    Course
    ============================================================
    count     4424
    unique      17
    top       9500
    freq       766
    Name: Course, dtype: object
    
    Valores únicos: 17



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_5.png)
    


    
    ============================================================
    Daytime/evening attendance
    ============================================================
    count     4424
    unique       2
    top       True
    freq      3941
    Name: Daytime/evening attendance, dtype: object
    
    Valores únicos: 2



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_7.png)
    


    
    ============================================================
    Previous qualification
    ============================================================
    count     4424
    unique      17
    top          1
    freq      3717
    Name: Previous qualification, dtype: object
    
    Valores únicos: 17



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_9.png)
    


    
    ============================================================
    Nacionality
    ============================================================
    count     4424
    unique      21
    top          1
    freq      4314
    Name: Nacionality, dtype: object
    
    Valores únicos: 21



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_11.png)
    


    
    ============================================================
    Mother's qualification
    ============================================================
    count     4294
    unique      28
    top          1
    freq      1069
    Name: Mother's qualification, dtype: object
    
    Valores únicos: 28



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_13.png)
    


    
    ============================================================
    Father's qualification
    ============================================================
    count     4312
    unique      33
    top         37
    freq      1209
    Name: Father's qualification, dtype: object
    
    Valores únicos: 33



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_15.png)
    


    
    ============================================================
    Mother's occupation
    ============================================================
    count     4424
    unique      32
    top          9
    freq      1577
    Name: Mother's occupation, dtype: object
    
    Valores únicos: 32



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_17.png)
    


    
    ============================================================
    Father's occupation
    ============================================================
    count     4424
    unique      46
    top          9
    freq      1010
    Name: Father's occupation, dtype: object
    
    Valores únicos: 46



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_19.png)
    


    
    ============================================================
    Displaced
    ============================================================
    count     4424
    unique       2
    top       True
    freq      2426
    Name: Displaced, dtype: object
    
    Valores únicos: 2



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_21.png)
    


    
    ============================================================
    Educational special needs
    ============================================================
    count      4424
    unique        2
    top       False
    freq       4373
    Name: Educational special needs, dtype: object
    
    Valores únicos: 2



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_23.png)
    


    
    ============================================================
    Debtor
    ============================================================
    count      4424
    unique        2
    top       False
    freq       3921
    Name: Debtor, dtype: object
    
    Valores únicos: 2



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_25.png)
    


    
    ============================================================
    Tuition fees up to date
    ============================================================
    count     4424
    unique       2
    top       True
    freq      3896
    Name: Tuition fees up to date, dtype: object
    
    Valores únicos: 2



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_27.png)
    


    
    ============================================================
    Gender
    ============================================================
    count     4424
    unique       2
    top          0
    freq      2868
    Name: Gender, dtype: object
    
    Valores únicos: 2



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_29.png)
    


    
    ============================================================
    Scholarship holder
    ============================================================
    count      4424
    unique        2
    top       False
    freq       3325
    Name: Scholarship holder, dtype: object
    
    Valores únicos: 2



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_31.png)
    


    
    ============================================================
    International
    ============================================================
    count      4424
    unique        2
    top       False
    freq       4314
    Name: International, dtype: object
    
    Valores únicos: 2



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_33.png)
    


    
    ============================================================
    mothers_qualification_unknown
    ============================================================
    count      4424
    unique        2
    top       False
    freq       4294
    Name: mothers_qualification_unknown, dtype: object
    
    Valores únicos: 2



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_35.png)
    


    
    ============================================================
    fathers_qualification_unknown
    ============================================================
    count      4424
    unique        2
    top       False
    freq       4312
    Name: fathers_qualification_unknown, dtype: object
    
    Valores únicos: 2



    
![png](3_1_analisis_univariable_files/3_1_analisis_univariable_26_37.png)
    


## 📊 Analysis of Results and Conclusions

### Dataset Overview
4424 estudiantes, 39 columnas (37 originales + 2 indicadoras de "unknown"), sin nulos tradicionales salvo en Mother's/Father's qualification (130/112 casos, código "Unknown" recodificado en el Paso 2). Los tipos de datos quedan correctamente asignados tras la corrección del bug de Parquet/Arrow (Issue #6): 11 categóricas, 9 booleanas, 12 enteras, 7 continuas.

### Target Variable

Desbalance moderado: Graduate 50.0%, Dropout 32.1%, Enrolled 17.9%. La clase de interés (Dropout) representa cerca de un tercio de la muestra — desbalance manejable sin necesidad de técnicas agresivas de remuestreo, aunque sí exige métricas más allá de accuracy (F1, AUC-PR), como ya se definió en el Paso 1.

> **🔄 Actualización (octubre de 2026).** Con la variable objetivo vigente el desbalance es mucho
> mayor: 5,3 % en el segundo semestre. Se mantiene el área bajo la curva de precisión y
> exhaustividad como métrica principal, con intervalos de confianza (decisión 7).

### Numerical Variables

Confirmación cuantitativa de la hipótesis de leakage temporal (Paso 1). El % de estudiantes con cero evaluaciones/aprobadas es sistemáticamente mayor en 2do semestre que en 1ero:

Variable	% ceros 1er sem	% ceros 2do sem
(evaluations)	7.9%	9.1%
(approved)	16.2%	19.7%

Esto es consistente con que parte de la deserción ya ocurrió para cuando se mide el 2do semestre — evidencia adicional a favor de resolver esta variable con cautela en el Paso 3.2, no de excluirla ni incluirla sin más.

Señal de alerta temprana, libre de leakage. Curricular units 1st sem (enrolled) = 0 en el 4.1% de los casos — estudiantes que no se matricularon en ninguna materia desde el primer semestre. A diferencia de las variables de 2do semestre, esta sí está disponible desde el primer momento y es candidata fuerte para un modelo de identificación temprana.

> **🔄 Actualización (octubre de 2026).** Superado: los 180 casos con cero materias inscritas son
> el error de registro del programa 171 (notebook 2, sección C4) y se excluyen (decisión 3). No
> es una señal de alerta temprana.

Age at enrollment — el outlier más claro del dataset. Media 23.27 años, mediana 20 años (gap de 3+ años), rango intercuartílico 19–25, pero máximo de 70 años. Con el límite superior de outliers por IQR en 34 años, hay un subgrupo real de estudiantes "no tradicionales" (adultos que regresan a estudiar) mezclado con la mayoría de ingreso reciente. Vale la pena evaluar en el Paso 3.2 si este subgrupo tiene una tasa de deserción distinta — la relación con el Target podría no ser lineal.

Asimetría inversa en las notas, causada por los ceros. Tanto en 1er como en 2do semestre, la media de (grade) está por debajo de la mediana (10.64 vs. 12.29 en 1er sem; 10.23 vs. 12.20 en 2do) — el 16-20% de estudiantes con nota en cero arrastra el promedio hacia abajo, mientras la mayoría real tiene notas concentradas y razonablemente altas. Estas columnas se comportan como dos poblaciones mezcladas, no como una distribución continua homogénea.

Inflación de ceros en columnas de créditos. Curricular units [1st/2nd] sem (credited) (87.0% / 88.0% ceros) y (without evaluations) (93.4% / 93.6% ceros) son casos extremos: la inmensa mayoría de estudiantes tiene 0, con una minoría rara que llega hasta 19-20. Se comportan más como eventos binarios raros que como variables continuas — candidatas a binarizar en el Paso 4 en vez de tratarse tal cual.

> **🔄 Actualización (octubre de 2026).** Implementado en el notebook 4.2: ambas se binarizan
> (`tiene_materias_homologadas_1er_sem` y `sin_evaluaciones_1er_sem`). Con la variable objetivo
> vigente, tener materias homologadas resulta protector.

Advertencia de interpretación — no es un hallazgo del estudiante, es de la cohorte. Unemployment rate, Inflation rate y GDP tienen solo 9-10 valores únicos entre 4424 estudiantes: son indicadores macro repetidos según el período de ingreso, no mediciones individuales. Cualquier correlación que se encuentre con estas variables en el Paso 3.2 mide en realidad un efecto de cohorte (año de ingreso), no una característica propia del estudiante.

### Categorical Variables

Varias variables están fuertemente concentradas en una sola categoría — bajo poder discriminativo esperado por sí solas, y candidatas a revisión explícita en el Paso 4 (mantener, agrupar categorías raras, o excluir):

Variable	Categoría dominante	%
Nacionality	Portuguesa	97.5%
International	No	97.5%
Educational special needs	No	98.8%
Daytime/evening attendance	Diurno	89.0%
Marital status	Soltero/a	88.6%
Tuition fees up to date	Sí	88.1%
Previous qualification	12° año (bachillerato)	84.0%

Nacionality e International están casi perfectamente correlacionadas en su concentración (97.5% ambas) — es esperable que midan prácticamente lo mismo; vale la pena verificar en el Paso 3.2/3.3 si aportan información redundante entre sí.

Father's/Mother's occupation (46/32 categorías): la categoría más frecuente en ambas es "Trabajadores no cualificados" (código 9), con 22.8% y 35.6% respectivamente.

mothers_qualification_unknown/fathers_qualification_unknown (2.9%/2.5% de los casos): baja frecuencia, pero se mantienen como variables propias para el Paso 3.2, según lo decidido en el Paso 2.

> **🔄 Actualización (octubre de 2026).** Las variables de baja varianza se resolvieron en el
> archivo de configuración (descartadas o agrupadas), y las banderas de dato desconocido se
> reemplazaron por la categoría `no_registrado` del nivel educativo (notebook 4.2).

### Key Takeaways

La hipótesis de leakage temporal sobre Curricular units 2nd sem (*) queda respaldada con evidencia cuantitativa adicional (escalamiento del % de ceros entre semestres) — el Paso 3.2 debe resolverla formalmente con el cruce estadístico contra Target, no basta con lo visto aquí.
Curricular units 1st sem (enrolled) = 0 es la señal de alerta temprana más prometedora identificada en este paso, al estar libre del problema de leakage.
Age at enrollment tiene un subgrupo real de estudiantes "no tradicionales" (outliers por encima de 34 años) que merece análisis diferenciado, no solo tratamiento como ruido a eliminar.
Existen variables categóricas de muy baja varianza (Nacionality, International, Educational special needs) que requieren una decisión explícita en el Paso 4: mantener, agrupar o excluir.
Las variables macroeconómicas (Unemployment rate, Inflation rate, GDP) deben interpretarse como efecto de cohorte, no como característica individual del estudiante, en cualquier análisis posterior.

> **🔄 Actualización (octubre de 2026).** El segundo punto ("cero materias inscritas en el 1er
> semestre es la señal más prometedora") queda superado por el error de registro del programa
> 171. Los demás puntos siguen vigentes.

## 💡 Proposals and Ideas

Los hallazgos de esta sección alimentan directamente el diseño del Paso 3.2 (Análisis Bivariable) — en particular, cualquier variable que muestre aquí una distribución muy distinta a la esperada merece cruce explícito contra Target.
El Paso 3.2 es donde se resuelve definitivamente la hipótesis de leakage temporal sobre Curricular units 2nd sem (*), documentada desde el Paso 1.
Evaluar si Age at enrollment merece un corte/bucketing (tradicional vs. no tradicional) en el Paso 4, en vez de tratarse como continua pura.
Evaluar en el Paso 3.3 (multivariable) si Nacionality e International aportan información redundante entre sí.

> **🔄 Actualización (octubre de 2026).** La fuga temporal se resolvió en el notebook 3.2 y llevó
> al rediseño de la variable objetivo; la redundancia entre `Nacionality` e `International` se
> confirmó en el notebook 3.3. La edad se mantiene como variable continua en el notebook 4.2.

## 📖 References

- Zapata, J. R. (2024). *3.1 Análisis Univariable*. Ciencia de datos en producción. <https://joserzapata.github.io/post/ciencia-datos-proyecto-python/3-analysis/univariate-data-analysis>
- Diccionario de variables completo: `docs/codebook_uci_dropout.md` (este repositorio)

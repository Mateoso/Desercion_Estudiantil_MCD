> Exportación sin código del notebook [`notebooks/3-analysis/uci/3_3_analisis_multivariable.ipynb`](../../notebooks/3-analysis/uci/3_3_analisis_multivariable.ipynb). Ejecutado el 10 de diciembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# Datos UCI — Paso 3.3: Análisis Multivariable

**Tesis:** Predicción de deserción universitaria con ML
**Dataset:** Predict Students' Dropout and Academic Success — UCI ML Repository
**Autor:** Mateo Soto

*Diseño y criterios de decisión fijados antes de ejecutar: [`decisiones_paso_3_3_analisis_multivariable.md`](https://github.com/Mateoso/Desercion_Estudiantil_MCD/blob/respaldo-antes-de-limpieza/docs/decisiones_paso_3_3_analisis_multivariable.md).*

> **Nota (diciembre de 2026).** Este notebook usa la variable objetivo original de la UCI, la misma
> del modelo predictivo (Experimento C). Las notas de octubre de 2026 se refieren a la primera
> versión del estudio, conservada en la etiqueta
> [`respaldo-antes-de-limpieza`](https://github.com/Mateoso/Desercion_Estudiantil_MCD/tree/respaldo-antes-de-limpieza),
> donde están los documentos y notebooks que citan.

> **🔄 Actualización (octubre de 2026).** Este notebook analiza combinaciones de variables con la
> variable objetivo original (deserción en algún momento de la carrera). El diseño actual predice
> si un estudiante dejará de aprobar en el **segundo semestre** (`docs/decisiones_diseno_experimento_a.md`).
>
> - **Sigue vigente:** la matriz de V de Cramér entre categóricas, la redundancia entre numéricas
>   (sección 6) y las correcciones a los pasos 3.1 y 3.2.
> - **Superado o por revisar:** los cruces con la variable objetivo, las reglas heurísticas H1 y H2
>   y varias decisiones de la tabla final. Cada punto tiene una nota; el estado de cada decisión
>   está en `docs/plan_alineacion_exploracion_experimento_a.md` (sección 3.4).

### Description

Último notebook del EDA. No busca explorar más, sino dejar cada decisión de
Feature Engineering (Paso 4) respaldada por evidencia, o marcada como
pendiente de validación con modelo. También cumple el compromiso del Paso 1:
validar y afinar el heurístico inicial con los datos reales.

**Adaptación por escala (misma lógica que 3.2):** con 38 predictoras hay 8436
tripletas posibles, así que no se cruzan todas. Se analizan 6 secciones
dirigidas, cada una asociada a una duda abierta sobre una decisión del Paso 4
(confusión, redundancia, interacción o mecanismo), más una matriz de
Cramér's V que cubre la redundancia entre todas las categóricas.

**Regla de selección:** una variable entra a un cruce dirigido si (1) el Paso 4
tiene una decisión abierta sobre ella, (2) esa decisión no se resuelve con el
bivariable y (3) hay observaciones suficientes por celda (`n >= 30`).

**Definición operativa de "temprano":** final del 1er semestre. Las variables
de 2do semestre no estarían disponibles al momento de predecir.

    Python version:  3.12.13 (main, Jul 23 2026, 14:43:28) [Clang 22.1.3 ]
    Pandas version:  3.0.6


### 💾 Load data




    (4424, 39)



### 📊 Data description


    int8        12
    bool         9
    float64      7
    category     1
    category     1
    category     1
    category     1
    category     1
    category     1
    category     1
    category     1
    category     1
    category     1
    category     1
    Name: count, dtype: int64
    Nulos por columna (solo las que tienen):





    Mother's qualification    130
    Father's qualification    112
    dtype: int64



Los códigos numéricos de las categóricas están guardados como **texto**
(`"0"`, `"1"`, `"39"`...) por el bugfix de Parquet/Arrow. Verificación rápida
de los códigos que se usan más abajo:

    Gender: ['0', '1']
    Marital status: ['1', '2', '3', '4', '5', '6']
    Application mode: ['1', '2', '5', '7', '10', '15', '16', '17', '18', '26', '27', '39', '42', '43', '44', '51', '53', '57']


### Definiciones fijas, constantes y variables derivadas

- **Target binario (opción A):** `Enrolled` + `Graduate` → `False`. Es una
  Serie ad-hoc: no se escribe en el `df` ni en el parquet. Se formaliza con la
  misma expresión en el Paso 4.
- **Constantes de criterio (propuestas):** se fijan antes de ver los
  resultados para no ajustarlas a lo que salga.
- **Variables derivadas:** solo existen en este notebook.

> **🔄 Actualización (octubre de 2026).** La variable objetivo binaria de este notebook (`Dropout`
> frente a `Enrolled` + `Graduate`) fue reemplazada por la nota promedio igual a cero por primera
> vez en el semestre siguiente (decisión 2 del diseño actual).

    Dropout: 1421 de 4424 (32.1%)





    Application mode
    general                     2704
    titulado_o_transferencia     836
    mayor_23                     785
    otras                         99
    Name: count, dtype: int64



### Funciones reutilizables

- `rate_table`: tasa de Dropout y `n` por estrato y nivel del factor. Las
  celdas con `n < 30` quedan como `NaN` en la tasa (no se interpretan).
- `gap_summary` / `describe_gaps`: diferencia de tasa (`True - False`) dentro
  de cada estrato y resumen frente a los criterios.
- `group_rare_categories`: mismo agrupamiento top-10 + "Otros" de 3.1 y 3.2.

## 📈 Multivariate Analysis

### 0. Cobertura de redundancia categórica: matriz de Cramér's V

Con corrección de sesgo (Bergsma, 2013): con categorías de alta cardinalidad y
celdas dispersas, el V sin corrección se infla. Cubre las 19 categóricas y
booleanas, incluidas las que quedan fuera de los cruces dirigidos. Para las
19 numéricas ya existe la matriz de Spearman del Paso 3.2.

    19 variables categóricas/booleanas





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>var_a</th>
      <th>var_b</th>
      <th>cramers_v</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>35</th>
      <td>Course</td>
      <td>Daytime/evening attendance</td>
      <td>0.998</td>
    </tr>
    <tr>
      <th>90</th>
      <td>Nacionality</td>
      <td>International</td>
      <td>0.998</td>
    </tr>
    <tr>
      <th>170</th>
      <td>mothers_qualification_unknown</td>
      <td>fathers_qualification_unknown</td>
      <td>0.824</td>
    </tr>
    <tr>
      <th>134</th>
      <td>Father's occupation</td>
      <td>fathers_qualification_unknown</td>
      <td>0.774</td>
    </tr>
    <tr>
      <th>124</th>
      <td>Mother's occupation</td>
      <td>mothers_qualification_unknown</td>
      <td>0.760</td>
    </tr>
    <tr>
      <th>125</th>
      <td>Mother's occupation</td>
      <td>fathers_qualification_unknown</td>
      <td>0.715</td>
    </tr>
    <tr>
      <th>133</th>
      <td>Father's occupation</td>
      <td>mothers_qualification_unknown</td>
      <td>0.699</td>
    </tr>
    <tr>
      <th>116</th>
      <td>Mother's occupation</td>
      <td>Father's occupation</td>
      <td>0.571</td>
    </tr>
    <tr>
      <th>32</th>
      <td>Application mode</td>
      <td>International</td>
      <td>0.530</td>
    </tr>
    <tr>
      <th>46</th>
      <td>Course</td>
      <td>Gender</td>
      <td>0.424</td>
    </tr>
    <tr>
      <th>93</th>
      <td>Mother's qualification</td>
      <td>Father's qualification</td>
      <td>0.420</td>
    </tr>
    <tr>
      <th>20</th>
      <td>Application mode</td>
      <td>Previous qualification</td>
      <td>0.412</td>
    </tr>
    <tr>
      <th>26</th>
      <td>Application mode</td>
      <td>Displaced</td>
      <td>0.411</td>
    </tr>
    <tr>
      <th>19</th>
      <td>Application mode</td>
      <td>Daytime/evening attendance</td>
      <td>0.410</td>
    </tr>
    <tr>
      <th>150</th>
      <td>Debtor</td>
      <td>Tuition fees up to date</td>
      <td>0.408</td>
    </tr>
  </tbody>
</table>
</div>




    
![png](3_3_analisis_multivariable_files/3_3_analisis_multivariable_19_0.png)
    


### 1. ¿El efecto de género sobrevive al programa? (confusión) — decisión D3

**Evidencia previa:** `Gender` V=0.23 (45.1% vs 25.1% de deserción);
Gender×Course χ²=333.6; Course χ²=435.6. El bivariable no separa género de
programa.

**Cruce:** Dropout% por `Gender` × `Course` (top 10 + Otros), con `n` por celda.
`Otros` es un agregado heterogéneo, no un programa: se muestra pero no cuenta
para el criterio.

**Criterio (propuesto):** el efecto "sobrevive" si en al menos 2/3 de los
programas con `n >= 30` en ambos géneros la diferencia (hombres − mujeres)
mantiene signo positivo.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>n_false</th>
      <th>n_true</th>
      <th>rate_false</th>
      <th>rate_true</th>
      <th>gap_pp</th>
    </tr>
    <tr>
      <th>stratum</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Animación y Multimedia</th>
      <td>98</td>
      <td>117</td>
      <td>36.700</td>
      <td>39.300</td>
      <td>2.600</td>
    </tr>
    <tr>
      <th>Diseño de Comunicación</th>
      <td>130</td>
      <td>96</td>
      <td>16.900</td>
      <td>30.200</td>
      <td>13.300</td>
    </tr>
    <tr>
      <th>Enfermería</th>
      <td>617</td>
      <td>149</td>
      <td>13.100</td>
      <td>24.800</td>
      <td>11.700</td>
    </tr>
    <tr>
      <th>Enfermería Veterinaria</th>
      <td>277</td>
      <td>60</td>
      <td>21.300</td>
      <td>51.700</td>
      <td>30.400</td>
    </tr>
    <tr>
      <th>Gestión</th>
      <td>218</td>
      <td>162</td>
      <td>24.800</td>
      <td>49.400</td>
      <td>24.600</td>
    </tr>
    <tr>
      <th>Gestión (nocturno)</th>
      <td>132</td>
      <td>136</td>
      <td>40.900</td>
      <td>60.300</td>
      <td>19.400</td>
    </tr>
    <tr>
      <th>Otros</th>
      <td>573</td>
      <td>453</td>
      <td>38.000</td>
      <td>51.900</td>
      <td>13.800</td>
    </tr>
    <tr>
      <th>Periodismo y Comunicación</th>
      <td>216</td>
      <td>115</td>
      <td>27.800</td>
      <td>35.700</td>
      <td>7.900</td>
    </tr>
    <tr>
      <th>Publicidad y Marketing</th>
      <td>146</td>
      <td>122</td>
      <td>28.100</td>
      <td>44.300</td>
      <td>16.200</td>
    </tr>
    <tr>
      <th>Servicio Social</th>
      <td>309</td>
      <td>46</td>
      <td>13.900</td>
      <td>47.800</td>
      <td>33.900</td>
    </tr>
    <tr>
      <th>Turismo</th>
      <td>152</td>
      <td>100</td>
      <td>34.200</td>
      <td>44.000</td>
      <td>9.800</td>
    </tr>
  </tbody>
</table>
</div>



    Tasa cruda de Dropout por género (%):
    Gender
    mujeres   25.100
    hombres   45.100
    Name: Target, dtype: float64
    
    --- Gender (hombres - mujeres) dentro de cada programa ---
    Estratos elegibles (n >= 30 en ambos grupos): 10 de 10
    Estratos con diferencia positiva: 100% (umbral: 67%)
    Diferencia media ponderada: 17.3 pp
    Mayor diferencia absoluta: 33.9 pp (umbral: 10 pp)


### 2. Perfil "no tradicional" (redundancia) — decisión D4

**Evidencia previa:** edad H=375.1 (umbral que se satura hacia los 24-30 años);
código 39 con 55.4% de deserción; `applied_as_mature_student` vs edad H=1543;
evening y marital muy ligadas a la edad (H=782 y 1040) pero débiles contra
Target (V≈0.08 y 0.09). **Hipótesis:** la señal de evening y marital es, en
gran parte, edad.

**Cruces:** `age_group` × vía de ingreso; `age_group` × evening; `age_group` ×
no soltero.

**Criterio (propuesto):** si dentro de cada nivel de control la tasa de Dropout
aún varía con la edad, la edad aporta información adicional a la vía. Si
evening o marital ya no muestran diferencia dentro de cada grupo de edad,
son candidatas a excluir.

**Ojo:** dentro de la vía `mayor_23` no hay estudiantes de 17-20 ni 21-23 por
definición, así que esos estratos quedan vacíos.

    n por vía de ingreso (filas) y grupo de edad (columnas):



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>factor</th>
      <th>17-20</th>
      <th>21-23</th>
      <th>24-30</th>
      <th>31+</th>
    </tr>
    <tr>
      <th>stratum</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>general</th>
      <td>2274.000</td>
      <td>339.000</td>
      <td>65.000</td>
      <td>26.000</td>
    </tr>
    <tr>
      <th>mayor_23</th>
      <td>NaN</td>
      <td>NaN</td>
      <td>354.000</td>
      <td>431.000</td>
    </tr>
    <tr>
      <th>otras</th>
      <td>66.000</td>
      <td>21.000</td>
      <td>7.000</td>
      <td>5.000</td>
    </tr>
    <tr>
      <th>titulado_o_transferencia</th>
      <td>211.000</td>
      <td>244.000</td>
      <td>181.000</td>
      <td>200.000</td>
    </tr>
  </tbody>
</table>
</div>


    Dropout % (celdas con n < 30 sin interpretar):



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>factor</th>
      <th>17-20</th>
      <th>21-23</th>
      <th>24-30</th>
      <th>31+</th>
      <th>spread_pp</th>
    </tr>
    <tr>
      <th>stratum</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>general</th>
      <td>21.500</td>
      <td>33.300</td>
      <td>47.700</td>
      <td>NaN</td>
      <td>26.200</td>
    </tr>
    <tr>
      <th>mayor_23</th>
      <td>NaN</td>
      <td>NaN</td>
      <td>57.600</td>
      <td>53.600</td>
      <td>4.000</td>
    </tr>
    <tr>
      <th>otras</th>
      <td>13.600</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>titulado_o_transferencia</th>
      <td>21.300</td>
      <td>31.100</td>
      <td>51.400</td>
      <td>53.500</td>
      <td>32.200</td>
    </tr>
  </tbody>
</table>
</div>



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>n_false</th>
      <th>n_true</th>
      <th>rate_false</th>
      <th>rate_true</th>
      <th>gap_pp</th>
    </tr>
    <tr>
      <th>stratum</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>17-20</th>
      <td>2529</td>
      <td>22</td>
      <td>21.200</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>21-23</th>
      <td>573</td>
      <td>31</td>
      <td>32.100</td>
      <td>25.800</td>
      <td>-6.300</td>
    </tr>
    <tr>
      <th>24-30</th>
      <td>453</td>
      <td>154</td>
      <td>57.000</td>
      <td>48.100</td>
      <td>-8.900</td>
    </tr>
    <tr>
      <th>31+</th>
      <td>386</td>
      <td>276</td>
      <td>60.900</td>
      <td>43.500</td>
      <td>-17.400</td>
    </tr>
  </tbody>
</table>
</div>


    --- Nocturno - diurno dentro de cada grupo de edad ---
    Estratos elegibles (n >= 30 en ambos grupos): 3 de 4
    Estratos con diferencia positiva: 0% (umbral: 67%)
    Diferencia media ponderada: -11.1 pp
    Mayor diferencia absoluta: 17.4 pp (umbral: 10 pp)



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>n_false</th>
      <th>n_true</th>
      <th>rate_false</th>
      <th>rate_true</th>
      <th>gap_pp</th>
    </tr>
    <tr>
      <th>stratum</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>17-20</th>
      <td>2536</td>
      <td>15</td>
      <td>21.300</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>21-23</th>
      <td>593</td>
      <td>11</td>
      <td>31.700</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>24-30</th>
      <td>520</td>
      <td>87</td>
      <td>54.000</td>
      <td>58.600</td>
      <td>4.600</td>
    </tr>
    <tr>
      <th>31+</th>
      <td>270</td>
      <td>392</td>
      <td>64.400</td>
      <td>46.200</td>
      <td>-18.300</td>
    </tr>
  </tbody>
</table>
</div>


    --- No soltero - soltero dentro de cada grupo de edad ---
    Estratos elegibles (n >= 30 en ambos grupos): 2 de 4
    Estratos con diferencia positiva: 50% (umbral: 67%)
    Diferencia media ponderada: -7.3 pp
    Mayor diferencia absoluta: 18.3 pp (umbral: 10 pp)


### 3. Perfil financiero (redundancia e interacción) — decisiones D5 y D6

**Evidencia previa:** Tuition V=0.43 (86.6% de deserción si no está al día);
Debtor V=0.24; beca 12.2% vs 38.7%. Nunca se cruzaron entre sí.

**Cruces:** `Debtor` × `Tuition fees up to date`; `Scholarship holder` ×
`Tuition fees up to date`.

**Criterio (propuesto):** si dentro de cada nivel de Tuition la diferencia de
tasa entre Debtor=True y False es menor a 10 pp, Debtor es redundante. Si el
efecto de la beca es similar en ambos niveles de Tuition, los efectos son
aditivos y no se crea variable de interacción (se usa el mismo umbral de 10 pp
sobre la diferencia de diferencias).

    Solapamiento Debtor (filas) vs Tuition al día (columnas):



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Tuition fees up to date</th>
      <th>False</th>
      <th>True</th>
    </tr>
    <tr>
      <th>Debtor</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>False</th>
      <td>282</td>
      <td>3639</td>
    </tr>
    <tr>
      <th>True</th>
      <td>246</td>
      <td>257</td>
    </tr>
  </tbody>
</table>
</div>



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>n_false</th>
      <th>n_true</th>
      <th>rate_false</th>
      <th>rate_true</th>
      <th>gap_pp</th>
    </tr>
    <tr>
      <th>stratum</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>False</th>
      <td>282</td>
      <td>246</td>
      <td>85.800</td>
      <td>87.400</td>
      <td>1.600</td>
    </tr>
    <tr>
      <th>True</th>
      <td>3639</td>
      <td>257</td>
      <td>23.800</td>
      <td>37.700</td>
      <td>13.900</td>
    </tr>
  </tbody>
</table>
</div>


    --- Debtor (True - False) dentro de cada nivel de Tuition al día ---
    Estratos elegibles (n >= 30 en ambos grupos): 2 de 2
    Estratos con diferencia positiva: 100% (umbral: 67%)
    Diferencia media ponderada: 12.4 pp
    Mayor diferencia absoluta: 13.9 pp (umbral: 10 pp)



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>n_false</th>
      <th>n_true</th>
      <th>rate_false</th>
      <th>rate_true</th>
      <th>gap_pp</th>
    </tr>
    <tr>
      <th>stratum</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>False</th>
      <td>482</td>
      <td>46</td>
      <td>89.000</td>
      <td>60.900</td>
      <td>-28.100</td>
    </tr>
    <tr>
      <th>True</th>
      <td>2843</td>
      <td>1053</td>
      <td>30.200</td>
      <td>10.100</td>
      <td>-20.100</td>
    </tr>
  </tbody>
</table>
</div>


    --- Beca (True - False) dentro de cada nivel de Tuition al día ---
    Estratos elegibles (n >= 30 en ambos grupos): 2 de 2
    Estratos con diferencia positiva: 0% (umbral: 67%)
    Diferencia media ponderada: -21.1 pp
    Mayor diferencia absoluta: 28.1 pp (umbral: 10 pp)
    Diferencia de diferencias (efecto beca con Tuition al día - sin Tuition al día): 8.0 pp
    Interacción por encima del umbral de 10 pp: False


### 4. Académico temprano × financiero (interacción) — decisión D7

**Evidencia previa:** `approved` de 1er semestre es el mejor predictor numérico
disponible en el momento de predicción (H=1561.7); Tuition es el mejor
categórico (V=0.43).

**Cruce:** Dropout% por `zero_approved_1st_sem` × `Tuition fees up to date`.

**Criterio (propuesto):** si la celda "ambos riesgos" tiene una tasa claramente
superior a la de cada riesgo por separado (efecto superaditivo), conviene una
feature de combinación. Si no, una regla con OR captura lo esencial. La medida
de interacción es `r_ambos - (r_solo_cero + r_solo_tuition - r_ninguno)`.

    n (filas: Tuition al día; columnas: cero aprobadas 1er sem):



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>factor</th>
      <th>False</th>
      <th>True</th>
    </tr>
    <tr>
      <th>stratum</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>False</th>
      <td>317</td>
      <td>211</td>
    </tr>
    <tr>
      <th>True</th>
      <td>3389</td>
      <td>507</td>
    </tr>
  </tbody>
</table>
</div>


    Dropout %:



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>factor</th>
      <th>False</th>
      <th>True</th>
    </tr>
    <tr>
      <th>stratum</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>False</th>
      <td>80.100</td>
      <td>96.200</td>
    </tr>
    <tr>
      <th>True</th>
      <td>17.600</td>
      <td>72.400</td>
    </tr>
  </tbody>
</table>
</div>


    Interacción (superaditividad): -38.7 pp


### 5. El cero del 2do semestre (alcance del leakage) — decisión D2

**Evidencia previa:** `zero_approved_2nd_sem` con V=0.55 (83.6% vs 19.5% de
deserción); las 6 variables de 2do semestre superan a su par de 1er semestre.

**Cruce:** Dropout% por `zero_approved_1st_sem` × `zero_approved_2nd_sem`. La
celda clave es "aprobó algo en 1er sem y cero en 2do".

**Alcance de la evidencia:** este cruce no distingue por sí solo "el cero marca
la salida del estudiante" de "el cero es una señal adicional de deterioro". La
exclusión del bloque de 2do semestre se sostiene en el criterio de
disponibilidad temporal (esos valores no existen al final del 1er semestre).
Lo que el cruce aporta es **cuantificar el costo de la exclusión**: cuánta
información sobre Dropout aporta el 2do semestre más allá del 1ro.

    n (filas: cero 1er sem; columnas: cero 2do sem):



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>factor</th>
      <th>False</th>
      <th>True</th>
    </tr>
    <tr>
      <th>stratum</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>False</th>
      <td>3512</td>
      <td>194</td>
    </tr>
    <tr>
      <th>True</th>
      <td>42</td>
      <td>676</td>
    </tr>
  </tbody>
</table>
</div>


    Dropout %:



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>factor</th>
      <th>False</th>
      <th>True</th>
    </tr>
    <tr>
      <th>stratum</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>False</th>
      <td>19.100</td>
      <td>93.300</td>
    </tr>
    <tr>
      <th>True</th>
      <td>57.100</td>
      <td>80.800</td>
    </tr>
  </tbody>
</table>
</div>


    Celda clave (aprobó algo en 1er sem, cero en 2do): n = 194 (cota inferior esperada: 152)
    Filas donde 2nd sem (grade)==0 difiere de 2nd sem (approved)==0: 0


### 6. Redundancia entre numéricas — decisión D8

**Evidencia previa:** la matriz de Spearman del 3.2 mostró una celda naranja
entre las dos notas de ingreso (valor por confirmar) y bloques correlacionados
en 1er semestre.

**Variables:** `Admission grade`, `Previous qualification (grade)`,
`1st sem (enrolled)`, `(evaluations)`, `(approved)`, `(grade)`.

**Criterio (propuesto):** |ρ| ≥ 0.8 entre dos variables disponibles en el mismo
momento indica redundancia. Se conserva la más simple o se deriva una tasa de
aprobación (`approved / enrolled`).


<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Admission grade</th>
      <th>Previous qualification (grade)</th>
      <th>Curricular units 1st sem (enrolled)</th>
      <th>Curricular units 1st sem (evaluations)</th>
      <th>Curricular units 1st sem (approved)</th>
      <th>Curricular units 1st sem (grade)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Admission grade</th>
      <td>1.000</td>
      <td>0.580</td>
      <td>-0.010</td>
      <td>-0.090</td>
      <td>0.100</td>
      <td>0.210</td>
    </tr>
    <tr>
      <th>Previous qualification (grade)</th>
      <td>0.580</td>
      <td>1.000</td>
      <td>0.040</td>
      <td>-0.070</td>
      <td>0.090</td>
      <td>0.180</td>
    </tr>
    <tr>
      <th>Curricular units 1st sem (enrolled)</th>
      <td>-0.010</td>
      <td>0.040</td>
      <td>1.000</td>
      <td>0.420</td>
      <td>0.710</td>
      <td>0.360</td>
    </tr>
    <tr>
      <th>Curricular units 1st sem (evaluations)</th>
      <td>-0.090</td>
      <td>-0.070</td>
      <td>0.420</td>
      <td>1.000</td>
      <td>0.260</td>
      <td>0.110</td>
    </tr>
    <tr>
      <th>Curricular units 1st sem (approved)</th>
      <td>0.100</td>
      <td>0.090</td>
      <td>0.710</td>
      <td>0.260</td>
      <td>1.000</td>
      <td>0.640</td>
    </tr>
    <tr>
      <th>Curricular units 1st sem (grade)</th>
      <td>0.210</td>
      <td>0.180</td>
      <td>0.360</td>
      <td>0.110</td>
      <td>0.640</td>
      <td>1.000</td>
    </tr>
  </tbody>
</table>
</div>


    Casos con approved > enrolled en 1er sem: 0
    Casos con enrolled == 0 en 1er sem: 180
    Tasa de aprobación (approved/enrolled) por Target:



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>count</th>
      <th>mean</th>
      <th>std</th>
      <th>min</th>
      <th>25%</th>
      <th>50%</th>
      <th>75%</th>
      <th>max</th>
    </tr>
    <tr>
      <th>Target</th>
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
      <th>Dropout</th>
      <td>1344.000</td>
      <td>0.410</td>
      <td>0.370</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.400</td>
      <td>0.720</td>
      <td>1.000</td>
    </tr>
    <tr>
      <th>Enrolled</th>
      <td>766.000</td>
      <td>0.710</td>
      <td>0.270</td>
      <td>0.000</td>
      <td>0.600</td>
      <td>0.800</td>
      <td>0.890</td>
      <td>1.000</td>
    </tr>
    <tr>
      <th>Graduate</th>
      <td>2134.000</td>
      <td>0.930</td>
      <td>0.110</td>
      <td>0.000</td>
      <td>0.860</td>
      <td>1.000</td>
      <td>1.000</td>
      <td>1.000</td>
    </tr>
  </tbody>
</table>
</div>



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>approval_rate</th>
      <th>approved</th>
      <th>enrolled</th>
      <th>grade</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>approval_rate</th>
      <td>1.000</td>
      <td>0.800</td>
      <td>0.230</td>
      <td>0.610</td>
    </tr>
    <tr>
      <th>approved</th>
      <td>0.800</td>
      <td>1.000</td>
      <td>0.710</td>
      <td>0.640</td>
    </tr>
    <tr>
      <th>enrolled</th>
      <td>0.230</td>
      <td>0.710</td>
      <td>1.000</td>
      <td>0.360</td>
    </tr>
    <tr>
      <th>grade</th>
      <td>0.610</td>
      <td>0.640</td>
      <td>0.360</td>
      <td>1.000</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](3_3_analisis_multivariable_files/3_3_analisis_multivariable_36_0.png)
    


## 📏 Heuristics baseline model

Cierra el compromiso del Paso 1 ("este heurístico se valida y afina con datos
reales en el Paso 3").

- **H1 (original, Paso 1):** riesgo si `Debtor == True` **o** `approved < enrolled / 2`
  en el 1er semestre.
- **H2 (refinada):** riesgo si `Tuition fees up to date == False` **o**
  `1st sem (approved) == 0`.
- **Referencia trivial:** nadie deserta.

**Limitación que debe quedar explícita:** 
Sirve como referencia mínima a superar, no como estimación del desempeño real.
La línea base formal se evalúa con partición de datos en el Paso 5.

Se reporta sobre la clase Dropout. La accuracy sola engaña: la referencia
trivial acierta ~68% con recall 0.

    Opción A: Enrolled + Graduate = no deserta (definición acordada)





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>accuracy</th>
      <th>precision</th>
      <th>recall</th>
      <th>f1</th>
      <th>señalados_%</th>
      <th>tp</th>
      <th>fp</th>
      <th>fn</th>
      <th>tn</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Trivial (nadie deserta)</th>
      <td>0.679</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>1421.000</td>
      <td>3003.000</td>
    </tr>
    <tr>
      <th>H1 original (Debtor o approved &lt; enrolled/2)</th>
      <td>0.811</td>
      <td>0.747</td>
      <td>0.621</td>
      <td>0.678</td>
      <td>26.673</td>
      <td>882.000</td>
      <td>298.000</td>
      <td>539.000</td>
      <td>2705.000</td>
    </tr>
    <tr>
      <th>H2 refinada (Tuition no al día o cero aprobadas)</th>
      <td>0.817</td>
      <td>0.796</td>
      <td>0.580</td>
      <td>0.671</td>
      <td>23.395</td>
      <td>824.000</td>
      <td>211.000</td>
      <td>597.000</td>
      <td>2792.000</td>
    </tr>
  </tbody>
</table>
</div>



    Opción B (sensibilidad): se excluye Enrolled, n = 3630, Dropout = 39.1%





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>accuracy</th>
      <th>precision</th>
      <th>recall</th>
      <th>f1</th>
      <th>señalados_%</th>
      <th>tp</th>
      <th>fp</th>
      <th>fn</th>
      <th>tn</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Trivial (nadie deserta)</th>
      <td>0.609</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>1421.000</td>
      <td>2209.000</td>
    </tr>
    <tr>
      <th>H1 original (Debtor o approved &lt; enrolled/2)</th>
      <td>0.821</td>
      <td>0.890</td>
      <td>0.621</td>
      <td>0.731</td>
      <td>27.300</td>
      <td>882.000</td>
      <td>109.000</td>
      <td>539.000</td>
      <td>2100.000</td>
    </tr>
    <tr>
      <th>H2 refinada (Tuition no al día o cero aprobadas)</th>
      <td>0.807</td>
      <td>0.889</td>
      <td>0.580</td>
      <td>0.702</td>
      <td>25.537</td>
      <td>824.000</td>
      <td>103.000</td>
      <td>597.000</td>
      <td>2106.000</td>
    </tr>
  </tbody>
</table>
</div>



## 📊 Analysis of Results


### Matriz de Cramér's V

Basado en la ejecución real del notebook 3_3_analisis_multivariable.ipynb. Los criterios y umbrales estaban fijados antes de ejecutar (documento de decisiones del Paso 3.3). El análisis es descriptivo: se reportan tasas y n, y las celdas con n < 30 no se interpretan.

Matriz de Cramér's V

Con corrección de sesgo, sobre las 19 categóricas y booleanas. Los pares más altos:

Par	V	Lectura
Course – Daytime/evening attendance	0.998	Evening es una función exacta de Course: los cursos 8014 y 9991 son 100% nocturnos y los otros 15 son 100% diurnos
Nacionality – International	0.998	Misma variable
mothers_ – fathers_qualification_unknown	0.824	100 estudiantes comparten ambas banderas (30 solo madre, 12 solo padre)
Banderas unknown – ocupación del progenitor	0.70-0.77	Casi todos los estudiantes con bandera tienen ocupación código 0, 90 o 99 (118 de 130 madres y 108 de 112 padres; el código 0 solo suma 97 y 85)
Mother's – Father's occupation	0.571	Ocupaciones relacionadas entre progenitores
Course – Gender	0.424	Asociación moderada, no redundancia
Mother's – Father's qualification	0.420	Homogamia educativa
Debtor – Tuition fees up to date	0.408	Relacionadas, no redundantes

Otros hechos del heatmap:

Application mode se relaciona con International (0.53), Previous qualification (0.41), Displaced (0.41) y Daytime/evening attendance (0.41). La relación con International es coherente con el código 15 ("estudiante internacional").
Educational special needs no se relaciona con ninguna otra variable categórica (todos sus valores están entre 0.00 y 0.07).
Displaced se asocia con Course (0.32), Application mode (0.41) y Marital status (0.27).
Las dos celdas en blanco (Mother's qualification con su bandera, y la del padre) no son un error: cada bandera vale True exactamente donde su qualification es NaN, así que el V no se puede calcular.

### 1. Gender × Course

La tasa cruda de Dropout es 25.1% en mujeres y 45.1% en hombres (20.0 pp). La diferencia hombres − mujeres es positiva en los 10 de 10 programas elegibles (100%, umbral 67%), con una diferencia media ponderada de 17.3 pp (rango por programa: 2.6 a 33.9 pp).

El efecto de género sobrevive al control por programa y solo baja de 20.0 a 17.3 pp. La confusión con Course que se anticipó en el 3.2 existe pero es pequeña.

> **🔄 Actualización (octubre de 2026).** Se revisa con la variable objetivo vigente en el
> notebook 3.4. El efecto de género se mantiene en ambos periodos en una revisión inicial
> (notebook 4.2).

### 2. Perfil no tradicional

Edad frente a vía de ingreso. A igual edad, las vías de ingreso se parecen (17-20 años: 21.5% general vs 21.3% titulado/transferencia; 21-23: 33.3% vs 31.1%). En 24-30 la diferencia es mayor (47.7%, n=65, vs 51.4% vs 57.6% mayor de 23). Dentro de cada vía, la edad sigue moviendo la tasa:

Vía	17-20	21-23	24-30	31+	Rango
general	21.5%	33.3%	47.7%	n < 30	26.2 pp
titulado o transferencia	21.3%	31.1%	51.4%	53.5%	32.2 pp
mayor de 23	—	—	57.6%	53.6%	4.0 pp

La edad es la señal principal y la vía de ingreso aporta poco una vez controlada la edad. En la vía "mayor de 23" no hay estudiantes de 17-23 por definición, así que allí edad y vía son colineales.

Horario. Dentro de cada grupo de edad, los estudiantes nocturnos desertan menos que los diurnos (−6.3, −8.9 y −17.4 pp; media ponderada −11.1 pp, mayor diferencia 17.4 pp). Por el criterio fijado (la diferencia persiste), evening no se descarta por edad. Pero es una función exacta de Course, así que esa diferencia no se puede separar del efecto del programa.

Estado civil. Con solo 2 estratos elegibles y signos opuestos (+4.6 pp en 24-30 y −18.3 pp en 31+), no hay conclusión.

> **🔄 Actualización (octubre de 2026).** La jornada sigue descartada, por ser función exacta del
> programa (no depende de la variable objetivo). Edad, vía de ingreso y estado civil se revisan
> con la variable objetivo vigente en el notebook 3.4.

### 3. Perfil financiero

Debtor frente a Tuition: dentro de quienes no tienen la matrícula al día, Debtor no cambia nada (85.8% vs 87.4%, +1.6 pp). Dentro de quienes sí la tienen, Debtor sube la deserción de 23.8% a 37.7% (+13.9 pp). Por el criterio (< 10 pp en cada nivel), Debtor no es redundante, aunque solo aporta entre quienes ya están al día.
Beca: protege en ambos niveles de Tuition (−28.1 pp sin Tuition al día, −20.1 pp con Tuition al día). La diferencia de diferencias es 8.0 pp, bajo el umbral de 10: los efectos son aditivos. La celda de beca sin Tuition al día tiene solo n=46.

> **🔄 Actualización (octubre de 2026).** Superado por la decisión 6 del diseño actual: las
> variables financieras siguen al resultado final y su momento de registro no está confirmado.
> Se evalúan en dos escenarios con el mismo peso, sin ellas y con ellas.

### 4. Académico temprano × financiero

	Tuition al día	Tuition no al día
Aprobó algo en 1er sem	17.6% (n=3389)	80.1% (n=317)
Cero aprobadas en 1er sem	72.4% (n=507)	96.2% (n=211)

La medida de superaditividad da −38.7 pp. Es un artefacto de techo: las tasas están cerca de 100%, y la escala aditiva pierde sentido allí. Leída directamente, cada riesgo por separado ya produce 72-80% de deserción, y ambos juntos 96.2%. No hay evidencia de una interacción que exija una feature propia; una regla con OR captura lo esencial.

> **🔄 Actualización (octubre de 2026).** Superado: "cero aprobadas en el 1er semestre" es hoy la
> variable objetivo del periodo 1, y las variables financieras pasaron a la decisión 6. No se usa
> como regla en el diseño actual.

### 5. El cero del 2do semestre

	Cero 2do sem: no	Cero 2do sem: sí
Aprobó algo en 1er sem	19.1% (n=3512)	93.3% (n=194)
Cero aprobadas en 1er sem	57.1% (n=42)	80.8% (n=676)

La celda clave (aprobó algo en 1er sem y cero en 2do) tiene n=194 (cota inferior esperada: 152) y una deserción de 93.3%, la más alta de la tabla. El costo de excluir el 2do semestre es grande: entre quienes aprobaron algo en el 1er semestre, el cero en el 2do mueve la deserción de 19.1% a 93.3%.

Este cruce no distingue "el cero marca la salida del estudiante" de "el cero es una señal adicional de deterioro". La exclusión del bloque se sostiene en el criterio de disponibilidad temporal: esos valores no existen al final del 1er semestre. Además, grade == 0 y approved == 0 en 2do semestre coinciden en las 4424 filas, así que ambas variables aportan la misma bandera.

> **🔄 Actualización (octubre de 2026).** La celda clave de este cruce (aprobó algo en el 1er
> semestre y cero en el 2do, n = 194) se convirtió en la definición del evento del segundo
> semestre, el resultado central de la tesis (decisiones 2 y 4; notebook 4.1).

### 6. Redundancia entre numéricas

Ningún par de las seis variables alcanza |ρ| ≥ 0.8 (máximo 0.71, entre enrolled y approved). Por el criterio fijado no hay redundancia.

approved nunca supera a enrolled (0 casos). En el pairplot, los graduados se ubican sobre la diagonal y los desertores por debajo o en cero.
1st sem (grade) no toma valores entre 0 y ~9.8: grade == 0 coincide con approved == 0 en las 4424 filas. La variable mezcla "no aprobó nada" con "promedio de lo aprobado".
La tasa de aprobación (approved / enrolled) separa las clases: media 0.41 (Dropout), 0.71 (Enrolled) y 0.93 (Graduate). Su correlación con approved es 0.80. Tiene 180 valores faltantes (los casos con enrolled == 0).
Las notas de ingreso (Admission grade, Previous qualification (grade)) solapan las tres clases en el pairplot, mientras que approved y grade sí las separan. En Previous qualification (grade), el valor 133.1 aparece 491 veces (11.1%) y coincide con la media y la mediana: probablemente es un valor imputado.

### Heurístico y línea base de referencia

H1 y H2 se evaluaron tal como se fijaron. Ambas son estimaciones in-sample (optimistas): sirven como piso de referencia, no como desempeño real.

Regla	Opción	Accuracy	Precision	Recall	F1	Señalados
Trivial (nadie deserta)	A	0.679	0.000	0.000	0.000	0%
H1 (Debtor o approved < enrolled/2)	A	0.811	0.747	0.621	0.678	26.7%
H2 (Tuition no al día o cero aprobadas)	A	0.817	0.796	0.580	0.671	23.4%
Trivial	B	0.609	0.000	0.000	0.000	0%
H1	B	0.821	0.890	0.621	0.731	27.3%
H2	B	0.807	0.889	0.580	0.702	25.5%
H2 no supera a H1: gana precisión frente a H1 en la opción A (0.796 vs 0.747) y pierde recall (0.580 vs 0.621). En la opción B las precisiones son casi iguales y H1 gana en F1 (0.731 vs 0.702).
La sensibilidad no cambia el orden entre reglas. Al excluir Enrolled, la precisión sube (de 0.75 a 0.89 en H1) porque las falsas alarmas caen de 298 a 109: unos 189 de los falsos positivos de H1 eran estudiantes Enrolled, que siguen en curso y podrían desertar después. Es consistente con la limitación conocida de etiquetarlos como "no deserta".
H2 reemplazó el criterio académico de H1 (approved < enrolled / 2) por uno más estricto (approved == 0) y perdió recall. Por eso la tasa de aprobación queda como feature candidata frente a la bandera de cero (D7 y D8).
H1 y H2 se mantienen como línea base tal como se fijaron. No se definen reglas adicionales.

> **🔄 Actualización (octubre de 2026).** H1 y H2 se definieron con la variable objetivo original,
> y H2 usa "cero aprobadas en el 1er semestre", que hoy es la variable objetivo del periodo 1. Las
> reglas se redefinen por periodo en el notebook 3.4.

### Hallazgos frente a los pasos 3.1 y 3.2 ###

La ejecución multivariable matiza cuatro afirmaciones anteriores:

1. **3.1, Takeaway 2:** `Curricular units 1st sem (enrolled) == 0` no es una señal fuerte. De los 180 estudiantes en ese grupo, 77 desertan (42.8%, frente a 32.1% base), 75 se gradúan y 28 siguen matriculados, y ninguno tiene créditos convalidados. Se trata como una anomalía del dato.
2. **3.2, Takeaway 5:** "no es solo la edad, es la vía de ingreso" no se sostiene. Controlando la edad, las vías de ingreso se parecen (sección 2).
3. **3.2, asimetría madre/padre en ocupación:** es en parte un artefacto del agrupamiento por frecuencia. El código 0 tiene una deserción similar en ambos (68.8% en la madre, n=144; 64.1% en el padre, n=128), pero en la madre queda como categoría propia y en el padre cae dentro de "Otros". Al separarlo, el χ² del padre sube de 75.6 a 113.2, sin llegar al 211.7 de la madre: la asimetría se reduce, no desaparece.
4. **3.2, confusión de `Gender` con `Course`:** existe, pero es pequeña (la brecha baja de 20.0 a 17.3 pp al ajustar). Y casi todos los estudiantes con una bandera `*_qualification_unknown` (118 de 130 madres y 108 de 112 padres) tienen ocupación código 0, 90 o 99, así que esas señales se solapan y no son independientes.

### Decisiones Finales para el Paso 4

| ID | Decisión | Resultado |
| --- | --- | --- |
| D1 | Binarizar `Target` como Dropout vs resto (opción A) | **Confirmada.** 1421 de 4424 (32.1%). La sensibilidad B (n=3630, 39.1%) cambia los niveles de las métricas pero no el orden entre reglas |
| D2 | Excluir el bloque de 2do semestre del modelo de alerta temprana | **Se mantiene por diseño** (disponibilidad temporal al final del 1er semestre). El cruce cuantifica un costo alto (19.1% → 93.3%). Valorar un modelo complementario de etapa tardía |
| D3 | Tratamiento de `Gender` | **Mantener.** El efecto sobrevive al control por programa (10/10; 17.3 pp ajustado frente a 20.0 crudo). Discutir las implicaciones de equidad en la tesis |
| D4 | Representación del perfil no tradicional; destino de evening y marital | **Edad como señal principal**; la vía de ingreso (`Application mode`, `applied_as_mature_student`) aporta poco al controlar la edad y su lugar se valida con modelo. **Evening** es redundante con `Course` (V=0.998): excluir si `Course` entra. **Marital**: sin conclusión, se valida con modelo |
| D5 | Fusionar o mantener `Debtor` y `Tuition fees up to date` | **Mantener ambas.** `Debtor` aporta +13.9 pp entre quienes tienen Tuition al día y nada entre quienes no (+1.6 pp); V entre ellas 0.41 |
| D6 | Crear o no una interacción beca × mora | **No crear.** Efectos aditivos (diferencia de diferencias 8.0 pp < 10) |
| D7 | Forma del heurístico y features académico-financieras | **OR es suficiente** (no hay superaditividad; sección 4). H1 y H2 se mantienen como línea base. Como H2 perdió recall frente a H1, evaluar la tasa de aprobación como feature |
| D8 | Numéricas redundantes de 1er semestre y de ingreso; tasa de aprobación | **Ningún par con \|ρ\| ≥ 0.8** (máximo 0.71): se conservan las seis. La parte en cero de `grade` duplica `zero_approved_1st_sem`. Tasa de aprobación candidata (ρ=0.80 con `approved`, 180 faltantes por manejar). Nota: 133.1 en `Previous qualification (grade)` probablemente es imputación |
| D9 | Excluir `Nacionality`, `International`, `Educational special needs` | **Confirmada.** Nacionality ≡ International (0.998); Educational special needs no se relaciona con ninguna otra categórica ni, según el 3.2, con `Target`. Limitación: no se probó un efecto condicional |
| D10 | Agrupar alta cardinalidad por frecuencia y significado | **Método confirmado con una excepción:** conservar los códigos 0, 90 y 99 de ocupación como categoría propia, porque el agrupamiento por frecuencia esconde la categoría de mayor riesgo |
| D11 | Binarizar o excluir variables con ceros abundantes | **Pendiente de validar con modelo** (Pasos 5-6) |
| D12 | Incluir o no las variables de cohorte | **Pendiente de validar con modelo** (Pasos 5-6) |
| D13 | Mantener las banderas `*_qualification_unknown` | **Mantener la señal, pero probablemente como un único indicador:** las dos banderas comparten 100 casos (V=0.82) y casi todos sus casos tienen ocupación código 0, 90 o 99. Decisión del autor |
| D14 | Mantener `Application order` y `Displaced` tal cual | **Se mantienen.** Nota: `Displaced` se asocia con `Course` (0.32), `Application mode` (0.41) y `Marital status` (0.27); su resultado contraintuitivo podría estar en parte mediado por ellas (hipótesis no probada, para la discusión cualitativa) |


> **🔄 Actualización (octubre de 2026).** El estado actual de cada decisión (vigente, reemplazada
> o por revisar) está en `docs/plan_alineacion_exploracion_experimento_a.md`, sección 3.4, y su
> implementación en `conf/data_preparation/experimento_a_features.json`.

### Key Takeaways

1. **El efecto de género no se explica por el programa.** Sobrevive en los 10 programas elegibles y baja solo de 20.0 a 17.3 pp al ajustar.
2. **La edad es la señal del perfil no tradicional.** A igual edad, la vía de ingreso casi no discrimina, y evening es solo un reflejo de `Course`.
3. **Las variables financieras son aditivas.** `Debtor` aporta poco una vez conocida la situación de matrícula, y la beca protege por igual con y sin matrícula al día.
4. **No hay evidencia de una interacción académico-financiera.** Cada riesgo por separado ya lleva la deserción a 72-80%.
5. **El costo de excluir el 2do semestre es alto, pero la exclusión es una decisión de diseño.** El cruce no distingue leakage de señal de deterioro; la disponibilidad temporal sí.
6. **La línea base es H1/H2, con F1 de 0.67-0.73.** No cambia con la definición del Target, aunque una parte de las falsas alarmas son estudiantes `Enrolled`. Es un piso in-sample.
7. **Varias señales de "familia atípica" se solapan:** casi todos los estudiantes con bandera `unknown` tienen ocupación código 0, 90 o 99, y el agrupamiento por frecuencia puede esconder esos códigos.
8. **Cuatro afirmaciones de los pasos 3.1 y 3.2 quedaron corregidas** (sección "Correcciones").

> **🔄 Actualización (octubre de 2026).** Los puntos 1 a 4 se revisan con la variable objetivo
> vigente en el notebook 3.4. El punto 5 sigue vigente y es el origen del rediseño. El punto 6
> queda superado (las reglas se redefinen). Los puntos 7 y 8 siguen vigentes.

## 💡 Proposals and Ideas

- Paso 4 (Feature Engineering): formalizar la columna `dropout` con la misma
  expresión de este notebook y ejecutar las decisiones D1 a D14.
- Las decisiones D10, D11 y D12 quedan para validar con modelo (Pasos 5-6),
  comparando el set de variables con y sin cada cambio.
- El heurístico H2 pasa a ser la referencia mínima que debe superar el modelo
  de la fase de selección, evaluada con partición de datos.

  > **🔄 Actualización (octubre de 2026).** El Paso 4 se reconstruyó sobre el diseño actual
> (notebooks 4.1 y 4.2). Las decisiones de agrupamiento, ceros y cohorte quedaron resueltas en el
> archivo de configuración o pendientes de ablación en el Paso 5, y las reglas heurísticas se
> redefinen en el notebook 3.4.

## 📖 References

- Zapata, J. R. (2024). *3.3 Análisis Multivariable*. Ciencia de datos en producción. <https://joserzapata.github.io/post/ciencia-datos-proyecto-python/3-analysis/multivariate-data-analysis/>
- Bergsma, W. (2013). A bias-correction for Cramér's V and Tschuprow's T. *Journal of the Korean Statistical Society*, 42(3).
- Diccionario de variables: `docs/codebook_uci_dropout.md` (este repositorio)
- Documento de decisiones previo a la implementación: [`decisiones_paso_3_3_analisis_multivariable.md`](https://github.com/Mateoso/Desercion_Estudiantil_MCD/blob/respaldo-antes-de-limpieza/docs/decisiones_paso_3_3_analisis_multivariable.md)

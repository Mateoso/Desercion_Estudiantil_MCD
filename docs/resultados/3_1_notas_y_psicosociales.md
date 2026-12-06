> Exportación sin código del notebook [`notebooks/3-analysis/experimento_b_pucp/3_1_notas_y_psicosociales.ipynb`](../../notebooks/3-analysis/experimento_b_pucp/3_1_notas_y_psicosociales.ipynb). Ejecutado el 6 de diciembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# Experimento B (PUCP) — 3.1: Notas, variables psicosociales e intención de desertar

**Tesis:** Predicción de deserción universitaria con ML y XAI
**Dataset:** Intención de desertar en universidades peruanas (Herrera y colaboradores, 2025)
**Autor:** Mateo Soto

*Decisiones de la Issue 70 (Experimento B, versión mínima), fijadas antes de correr.*

### Description

**Pregunta.** Las notas son la señal que usan los sistemas de alerta y la que domina el modelo del
Experimento A (archivado; etiqueta `respaldo-antes-de-limpieza`). ¿A cuántos estudiantes que
declaran intención de desertar no los ven las notas, y cuánta información sobre esa intención
aportan las variables psicosociales?

**Qué no es.** No es un modelo predictivo y no pasa de la intención a la deserción real: todo se
reporta como **intención** y como **asociación**. Herrera y colaboradores (2025) ya mostraron con
estos datos que lo psicológico se asocia con la intención de desertar con más fuerza que el promedio
(correlación de −0,12 para el promedio frente a −0,33 para la expectativa), y que en su modelo de
ecuaciones estructurales el promedio y la tutoría no se relacionan con la orientación al futuro.
Este notebook no repite ese resultado: lo mide como lo mediría una oficina de bienestar.

**Decisiones fijadas antes de correr (Issue 70)**

| Decisión | Valor |
| --- | --- |
| Población | Casos completos: promedio, intención y las 11 subescalas |
| Intención alta | 4 o más en la pregunta de intención (escala de 1 a 7) |
| Buen promedio | De la mediana del promedio para arriba, en la población analizada; la mediana se fija una sola vez y se mantiene en los remuestreos |
| Orientación | Puntaje bajo = más riesgo para el promedio y 10 subescalas; en temores, puntaje alto = más riesgo. No se invierte después de ver resultados |
| Incertidumbre | 2.000 remuestreos de estudiantes con reemplazo, semilla 42, intervalo del 95 % por percentiles |
| Comparación con el promedio | Diferencia de área ROC de cada subescala frente al promedio en los mismos remuestreos; valor p por remuestreo y corrección de Benjamini y Hochberg sobre las 11 |
| Captura | Acompañar al 10 %, 20 % y 30 % de promedio más bajo, con desempate al azar con semilla fija, frente a lo esperado al azar |

**Secciones**

1. Control de datos
2. Resultado 1: cuántos se escapan a las notas
3. Resultado 2: cuánto distingue cada variable a la intención alta
4. Resultado 3: lo que las notas no ven. Se agregó después de revisar el resultado 2,
   para probar complementariedad y no solo superioridad frente al promedio.

**Fuera de alcance:** perfil detallado de quienes se escapan, regresión con interacciones, réplica
del modelo del artículo, ingeniería de variables y partición de datos. El notebook solo lee datos:
no escribe en `data/`.

    Pandas version: 3.0.6


### 💾 Load data

Se lee la configuración del Experimento B (rutas y nombres de columnas; no se modifica) y la hoja
`clean_data` del archivo crudo. El archivo no trae identificador de estudiante: cada fila es un
estudiante y se conserva su número de fila.

    (768, 88)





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
  </thead>
  <tbody>
    <tr>
      <th>desercion</th>
      <td>591.0</td>
      <td>2.42</td>
      <td>1.76</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>2.00</td>
      <td>3.00</td>
      <td>7.0</td>
    </tr>
    <tr>
      <th>promedio</th>
      <td>730.0</td>
      <td>14.75</td>
      <td>1.81</td>
      <td>9.86</td>
      <td>13.79</td>
      <td>15.00</td>
      <td>16.00</td>
      <td>20.0</td>
    </tr>
    <tr>
      <th>habilidades_sociales</th>
      <td>691.0</td>
      <td>4.94</td>
      <td>1.43</td>
      <td>1.00</td>
      <td>4.17</td>
      <td>5.17</td>
      <td>6.00</td>
      <td>7.0</td>
    </tr>
    <tr>
      <th>soporte_social</th>
      <td>691.0</td>
      <td>4.78</td>
      <td>1.22</td>
      <td>1.00</td>
      <td>4.17</td>
      <td>5.00</td>
      <td>5.67</td>
      <td>7.0</td>
    </tr>
    <tr>
      <th>planear</th>
      <td>691.0</td>
      <td>5.16</td>
      <td>1.28</td>
      <td>1.00</td>
      <td>4.50</td>
      <td>5.33</td>
      <td>6.08</td>
      <td>7.0</td>
    </tr>
    <tr>
      <th>metas</th>
      <td>691.0</td>
      <td>5.39</td>
      <td>1.36</td>
      <td>1.00</td>
      <td>4.83</td>
      <td>5.67</td>
      <td>6.33</td>
      <td>7.0</td>
    </tr>
    <tr>
      <th>value</th>
      <td>597.0</td>
      <td>4.17</td>
      <td>0.88</td>
      <td>1.20</td>
      <td>3.60</td>
      <td>4.40</td>
      <td>5.00</td>
      <td>5.0</td>
    </tr>
    <tr>
      <th>expectance</th>
      <td>634.0</td>
      <td>3.76</td>
      <td>0.79</td>
      <td>1.00</td>
      <td>3.25</td>
      <td>3.75</td>
      <td>4.38</td>
      <td>5.0</td>
    </tr>
    <tr>
      <th>internal_control</th>
      <td>634.0</td>
      <td>4.27</td>
      <td>0.79</td>
      <td>1.00</td>
      <td>4.00</td>
      <td>4.50</td>
      <td>5.00</td>
      <td>5.0</td>
    </tr>
    <tr>
      <th>hopes</th>
      <td>597.0</td>
      <td>3.90</td>
      <td>0.87</td>
      <td>1.00</td>
      <td>3.33</td>
      <td>4.00</td>
      <td>4.67</td>
      <td>5.0</td>
    </tr>
    <tr>
      <th>fears</th>
      <td>597.0</td>
      <td>3.66</td>
      <td>1.05</td>
      <td>1.00</td>
      <td>3.00</td>
      <td>4.00</td>
      <td>4.33</td>
      <td>5.0</td>
    </tr>
    <tr>
      <th>exploration</th>
      <td>634.0</td>
      <td>3.56</td>
      <td>0.69</td>
      <td>1.00</td>
      <td>3.14</td>
      <td>3.57</td>
      <td>4.00</td>
      <td>5.0</td>
    </tr>
    <tr>
      <th>commitment</th>
      <td>634.0</td>
      <td>4.01</td>
      <td>0.83</td>
      <td>1.00</td>
      <td>3.50</td>
      <td>4.17</td>
      <td>4.67</td>
      <td>5.0</td>
    </tr>
  </tbody>
</table>
</div>



### Constantes de la Issue 70

Se fijan antes de calcular para no ajustarlas a los resultados. Las cifras esperadas del control
son las de la Tabla 1 de Herrera y colaboradores (2025).

### 1. Control de datos

Antes de calcular nada propio se comprueba que el archivo es el del artículo: los tamaños de
muestra de la Tabla 1 y las correlaciones de Pearson con la intención, con los casos disponibles
en cada par (no solo los casos completos). Si alguna correlación se aleja más de 0,02 de la del
artículo, el notebook se detiene (criterio de aceptación de la Issue 70).

    Con resiliencia: 691
    Con expectativa, control interno, exploración y compromiso: 634
    Con valor, esperanzas y temores: 597
    Con intención: 591
    
    Sexo: {'Mujer': 532, 'Hombre': 230, 'Prefiero no decir': 6}





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>n_par</th>
      <th>r</th>
      <th>articulo</th>
      <th>diferencia</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Promedio</th>
      <td>564</td>
      <td>-0.115</td>
      <td>-0.12</td>
      <td>0.005</td>
    </tr>
    <tr>
      <th>Habilidades sociales</th>
      <td>591</td>
      <td>-0.133</td>
      <td>-0.13</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>Soporte social</th>
      <td>591</td>
      <td>-0.158</td>
      <td>-0.16</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>Planear</th>
      <td>591</td>
      <td>-0.196</td>
      <td>-0.20</td>
      <td>0.004</td>
    </tr>
    <tr>
      <th>Metas</th>
      <td>591</td>
      <td>-0.207</td>
      <td>-0.21</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>Control interno</th>
      <td>591</td>
      <td>-0.233</td>
      <td>-0.23</td>
      <td>-0.003</td>
    </tr>
    <tr>
      <th>Expectativa</th>
      <td>591</td>
      <td>-0.329</td>
      <td>-0.33</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>Valor</th>
      <td>591</td>
      <td>-0.254</td>
      <td>-0.25</td>
      <td>-0.004</td>
    </tr>
    <tr>
      <th>Esperanzas</th>
      <td>591</td>
      <td>-0.176</td>
      <td>-0.18</td>
      <td>0.004</td>
    </tr>
  </tbody>
</table>
</div>



**Nota sobre `value` y `expectance`.** Se usan tal como vienen en el archivo. Las dos son el
promedio de sus ítems con algunos ítems invertidos (6 − x): `value`, el de sus 5 ítems con 11a,
11c y 11e invertidos; `expectance`, el de sus 8 ítems con 10c y 10e invertidos. La celda
siguiente lo comprueba. 37 estudiantes tienen `expectance` sin todos sus ítems, y ninguno está
entre los casos completos. El control reproduce sus correlaciones con la intención en el artículo
(valor −0,25 y expectativa −0,33), así que son las subescalas que usaron los autores.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>ítems</th>
      <th>invertidos</th>
      <th>estudiantes con todos los ítems</th>
      <th>con valor y sin todos los ítems</th>
      <th>diferencia máxima</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>value</th>
      <td>5</td>
      <td>11a, 11c, 11e</td>
      <td>597</td>
      <td>0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>expectance</th>
      <td>8</td>
      <td>10c, 10e</td>
      <td>597</td>
      <td>37</td>
      <td>0.0</td>
    </tr>
  </tbody>
</table>
</div>



**Verificación de calidad.** Sin modificar ningún dato: filas repetidas, valores dentro de la
escala de cada columna que se usa, y cuántos estudiantes respondieron la intención sin dar su
promedio (solo como reporte).

    salida omitida: datos de estudiantes individuales





    Estudiantes (casos completos)        564
    Con intención alta (4 o más)         135
    Porcentaje con intención alta       23.9
    Corte de buen promedio (mediana)    15.0
    Name: poblacion, dtype: object



**Lectura del control.**

- El archivo es el del artículo: 768 estudiantes, 730 con promedio y los tamaños por bloque de la
  Tabla 1 (691 con resiliencia; 634 con expectativa, control interno, exploración y compromiso;
  597 con valor, esperanzas y temores; 591 con intención).
- Sexo: 532 mujeres y 230 hombres, que suman los 762 del artículo; otros 6 prefirieron no decirlo.
- Las nueve correlaciones con la intención quedan a 0,005 o menos de las del artículo, dentro de
  la tolerancia de 0,02.
- Población analizada: 564 casos completos. Todos los que respondieron la intención y reportaron
  su promedio tienen las 11 subescalas. De ellos, 135 (23,9 %) tienen intención alta, y el corte
  de buen promedio es 15,0.
- Calidad: no hay filas repetidas y todos los valores están dentro de su escala. 27 estudiantes
  respondieron la intención sin dar su promedio (13 de ellos de la Pontificia Universidad Católica
  del Perú) y quedan fuera de la población.
- No se imputa nada. Los faltantes de las escalas y de la intención vienen de abandonar el
  cuestionario por bloques: cada bloque está completo o vacío, y quien responde un bloque respondió
  los anteriores. El promedio, en cambio, falta en 38 estudiantes que no lo reportaron. Los
  resultados valen para los 564 estudiantes que completaron el cuestionario y reportaron su
  promedio.

### 2. Resultado 1: cuántos se escapan a las notas

Dos preguntas sobre los 564 casos completos:

1. De los estudiantes con intención alta, ¿cuántos tienen buen promedio (15,0 o más)? Una alerta
   basada en las notas no los señalaría.
2. Si se acompaña al 10 %, 20 % y 30 % de promedio más bajo, ¿a cuántos estudiantes con intención
   alta se encuentra, frente a los que se encontrarían eligiendo al azar?

**Incertidumbre.** Se sortean 2.000 muestras de 564 estudiantes con reemplazo (semilla 42), una
sola vez; las mismas muestras se usan en el resultado 2. En cada muestra se repite el cálculo con
el corte de buen promedio fijo en 15,0, y el intervalo del 95 % va del percentil 2,5 al 97,5.

    Remuestreos (muestras, estudiantes): (2000, 564)





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>estimación</th>
      <th>IC 95 %</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Con intención alta y buen promedio (de 135)</th>
      <td>62</td>
      <td>48 a 77</td>
    </tr>
    <tr>
      <th>Porcentaje de la intención alta con buen promedio</th>
      <td>45.9</td>
      <td>37.6 a 54.4</td>
    </tr>
    <tr>
      <th>Porcentaje de los 564 con buen promedio (289)</th>
      <td>51.2</td>
      <td>47.0 a 55.3</td>
    </tr>
    <tr>
      <th>Porcentaje sin intención alta con buen promedio (227 de 429)</th>
      <td>52.9</td>
      <td>48.0 a 57.6</td>
    </tr>
  </tbody>
</table>
</div>






<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>acompañados</th>
      <th>con intención alta encontrados</th>
      <th>IC 95 % encontrados</th>
      <th>esperados al azar</th>
      <th>% de la intención alta encontrada</th>
      <th>IC 95 % del porcentaje</th>
      <th>% esperado al azar</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>10 % de promedio más bajo</th>
      <td>56</td>
      <td>21</td>
      <td>14 a 28</td>
      <td>13.4</td>
      <td>15.6</td>
      <td>10.4 a 20.5</td>
      <td>9.9</td>
    </tr>
    <tr>
      <th>20 % de promedio más bajo</th>
      <td>113</td>
      <td>32</td>
      <td>23 a 42</td>
      <td>27.0</td>
      <td>23.7</td>
      <td>17.7 a 30.2</td>
      <td>20.0</td>
    </tr>
    <tr>
      <th>30 % de promedio más bajo</th>
      <td>169</td>
      <td>47</td>
      <td>36 a 58</td>
      <td>40.5</td>
      <td>34.8</td>
      <td>27.6 a 41.7</td>
      <td>30.0</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura del resultado 1.**

- **Casi la mitad de la intención alta tiene buen promedio.** De los 135 estudiantes con intención
  alta, 62 tienen un promedio de 15,0 o más: el 45,9 % (intervalo del 95 %: 37,6 % a 54,4 %). Una
  alerta basada solo en las notas no los señalaría. Quienes tienen intención alta tienen buen
  promedio casi tan seguido como quienes no la tienen (45,9 % frente a 52,9 %; para estos últimos,
  227 de 429, con un intervalo de 48,0 % a 57,6 %).
- **Una alerta por notas encuentra poco más que el azar.** Al acompañar al 10 % de promedio más
  bajo (56 estudiantes) se encuentra a 21 de los 135 con intención alta (15,6 %; intervalo de
  10,4 % a 20,5 %), frente a 13,4 (9,9 %) que se encontrarían eligiendo al azar. Al 20 % se
  encuentra a 32 (23,7 %; de 17,7 % a 30,2 %) frente a 27,0 (20,0 %), y al 30 %, a 47 (34,8 %; de
  27,6 % a 41,7 %) frente a 40,5 (30,0 %).
- Solo al 10 % el intervalo queda por encima de lo esperado al azar, y por poco; al 20 % y al
  30 % el intervalo incluye lo esperado al azar.

En resumen, la asociación entre el promedio y la intención alta es débil: acompañando al 30 % de
promedio más bajo se encuentra a cerca de un tercio de los estudiantes con intención alta, casi lo
mismo que eligiendo al azar, y quedan fuera dos de cada tres.

### 3. Resultado 2: cuánto distingue cada variable a la intención alta

**Área ROC.** Es la probabilidad de que, al tomar un estudiante con intención alta y otro sin ella,
el primero tenga el puntaje de más riesgo. Vale 0,5 si la variable no distingue (como el azar) y 1
si distingue siempre. La orientación de cada variable se fijó de antemano (celda de constantes) y
no se cambia: si un área ROC queda por debajo de 0,5, se reporta tal cual.

**Comparación con el promedio.** Dentro de cada uno de los 2.000 remuestreos del resultado 1 se
calcula la diferencia entre el área ROC de cada subescala y la del promedio, con los mismos
estudiantes. El intervalo del 95 % es el de esas diferencias, y el valor p (a dos colas, Davison y
Hinkley, 1997) se corrige con Benjamini y Hochberg sobre las 11 subescalas.

    Áreas ROC de 12 variables en 2000 remuestreos


    Superan al promedio: 0 de 11





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>área ROC</th>
      <th>IC 95 %</th>
      <th>diferencia frente al promedio</th>
      <th>IC 95 % de la diferencia</th>
      <th>valor p corregido</th>
    </tr>
    <tr>
      <th>variable</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Promedio</th>
      <td>0.570</td>
      <td>0.516 a 0.626</td>
      <td></td>
      <td></td>
      <td></td>
    </tr>
    <tr>
      <th>Expectativa</th>
      <td>0.672</td>
      <td>0.615 a 0.726</td>
      <td>0.102</td>
      <td>0.028 a 0.174</td>
      <td>0.110</td>
    </tr>
    <tr>
      <th>Compromiso</th>
      <td>0.635</td>
      <td>0.580 a 0.692</td>
      <td>0.066</td>
      <td>-0.008 a 0.140</td>
      <td>0.302</td>
    </tr>
    <tr>
      <th>Valor</th>
      <td>0.631</td>
      <td>0.575 a 0.690</td>
      <td>0.061</td>
      <td>-0.012 a 0.130</td>
      <td>0.302</td>
    </tr>
    <tr>
      <th>Soporte social</th>
      <td>0.623</td>
      <td>0.566 a 0.677</td>
      <td>0.054</td>
      <td>-0.018 a 0.124</td>
      <td>0.319</td>
    </tr>
    <tr>
      <th>Control interno</th>
      <td>0.621</td>
      <td>0.564 a 0.678</td>
      <td>0.051</td>
      <td>-0.024 a 0.123</td>
      <td>0.366</td>
    </tr>
    <tr>
      <th>Esperanzas</th>
      <td>0.603</td>
      <td>0.549 a 0.657</td>
      <td>0.034</td>
      <td>-0.042 a 0.107</td>
      <td>0.552</td>
    </tr>
    <tr>
      <th>Metas</th>
      <td>0.602</td>
      <td>0.544 a 0.658</td>
      <td>0.032</td>
      <td>-0.048 a 0.106</td>
      <td>0.552</td>
    </tr>
    <tr>
      <th>Planear</th>
      <td>0.598</td>
      <td>0.542 a 0.654</td>
      <td>0.029</td>
      <td>-0.047 a 0.103</td>
      <td>0.553</td>
    </tr>
    <tr>
      <th>Habilidades sociales</th>
      <td>0.582</td>
      <td>0.526 a 0.638</td>
      <td>0.013</td>
      <td>-0.066 a 0.090</td>
      <td>0.717</td>
    </tr>
    <tr>
      <th>Temores</th>
      <td>0.545</td>
      <td>0.492 a 0.598</td>
      <td>-0.025</td>
      <td>-0.101 a 0.053</td>
      <td>0.581</td>
    </tr>
    <tr>
      <th>Exploración</th>
      <td>0.507</td>
      <td>0.452 a 0.564</td>
      <td>-0.062</td>
      <td>-0.137 a 0.016</td>
      <td>0.302</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura del resultado 2.**

- **El promedio distingue poco a la intención alta:** su área ROC es 0,570 (intervalo del 95 %:
  0,516 a 0,626), apenas por encima del 0,5 del azar.
- **Ninguna subescala supera al promedio con el criterio fijado** (intervalo de la diferencia que
  excluye el 0 y valor p corregido menor que 0,05): 0 de 11. La más cercana es expectativa: su
  intervalo de la diferencia queda por encima de 0 (0,028 a 0,174), pero su valor p corregido es
  0,110.

  El intervalo de la diferencia se calcula para cada subescala por separado; el valor p se
  corrige por las 11 comparaciones. Por eso, en expectativa el intervalo excluye el 0 pero el
  valor p corregido es 0,110. El criterio fijado exige las dos condiciones.
- **Las tres que más distinguen** son expectativa (0,672; de 0,615 a 0,726), compromiso (0,635; de
  0,580 a 0,692) y valor (0,631; de 0,575 a 0,690). En 9 de las 11 subescalas el intervalo del área
  ROC queda por encima de 0,5; en temores (0,545) y exploración (0,507) incluye el 0,5.

### 4. Resultado 3: lo que las notas no ven

Este resultado se agregó después de revisar el resultado 2. El resultado 2 compara cada subescala
con el promedio en todos los estudiantes: prueba superioridad. La hipótesis de la tesis es de
complementariedad: si las variables psicosociales distinguen la intención alta entre los
estudiantes con buen promedio, a quienes una alerta por notas no señalaría. El criterio se fijó
antes de calcular este resultado.

**Qué se calcula.** Entre los estudiantes con buen promedio (15,0 o más, el corte del resultado 1),
el área ROC de cada una de las 11 subescalas, con la misma orientación fijada y sin
transformaciones ni combinaciones.

**Incertidumbre.** Se sortean 2.000 muestras con reemplazo dentro de este subgrupo (semilla 42);
no son las muestras del resultado 1, porque se sortean solo entre estudiantes con buen promedio.
El intervalo del 95 % va del percentil 2,5 al 97,5, y el valor p frente a 0,5 (a dos colas, Davison
y Hinkley, 1997) se corrige con Benjamini y Hochberg sobre las 11 subescalas.

**Criterio fijado.** Una subescala distingue la intención alta entre quienes tienen buen promedio si
su intervalo del área ROC queda completo por encima de 0,5 y su valor p corregido es menor que 0,05.

    Áreas ROC de 11 subescalas en 289 estudiantes con buen promedio


    Distinguen la intención alta entre quienes tienen buen promedio: 9 de 11 (Soporte social, Control interno, Expectativa, Planear, Esperanzas, Compromiso, Metas, Valor, Habilidades sociales)





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>área ROC</th>
      <th>IC 95 %</th>
      <th>valor p corregido</th>
    </tr>
    <tr>
      <th>variable</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Soporte social</th>
      <td>0.661</td>
      <td>0.582 a 0.739</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>Control interno</th>
      <td>0.648</td>
      <td>0.568 a 0.726</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>Expectativa</th>
      <td>0.646</td>
      <td>0.562 a 0.724</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>Planear</th>
      <td>0.635</td>
      <td>0.553 a 0.715</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>Esperanzas</th>
      <td>0.624</td>
      <td>0.539 a 0.705</td>
      <td>0.009</td>
    </tr>
    <tr>
      <th>Compromiso</th>
      <td>0.619</td>
      <td>0.537 a 0.700</td>
      <td>0.013</td>
    </tr>
    <tr>
      <th>Metas</th>
      <td>0.603</td>
      <td>0.516 a 0.688</td>
      <td>0.028</td>
    </tr>
    <tr>
      <th>Valor</th>
      <td>0.597</td>
      <td>0.511 a 0.681</td>
      <td>0.036</td>
    </tr>
    <tr>
      <th>Habilidades sociales</th>
      <td>0.590</td>
      <td>0.508 a 0.676</td>
      <td>0.038</td>
    </tr>
    <tr>
      <th>Temores</th>
      <td>0.576</td>
      <td>0.490 a 0.655</td>
      <td>0.080</td>
    </tr>
    <tr>
      <th>Exploración</th>
      <td>0.528</td>
      <td>0.451 a 0.606</td>
      <td>0.488</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura del resultado 3.**

- **Entre los 289 estudiantes con buen promedio (62 con intención alta), 9 de las 11 subescalas
  cumplen el criterio fijado:** su intervalo del área ROC queda completo por encima de 0,5 y su
  valor p corregido es menor que 0,05. Son soporte social, control interno, expectativa, planear,
  esperanzas, compromiso, metas, valor y habilidades sociales.
- **Las tres que más distinguen** son soporte social (0,661; de 0,582 a 0,739), control interno
  (0,648; de 0,568 a 0,726) y expectativa (0,646; de 0,562 a 0,724), las tres con valor p corregido
  de 0,003.

  El valor p corregido de 0,003 es el menor posible con 2.000 remuestreos y 11 comparaciones;
  indica que el valor real es igual o menor.
- **Ninguna subescala queda con el intervalo por debajo de 0,5.** En temores (0,576; de 0,490 a
  0,655; valor p corregido de 0,080) y exploración (0,528; de 0,451 a 0,606; 0,488) el intervalo
  incluye el 0,5, así que no cumplen el criterio. En valor (de 0,511 a 0,681) y habilidades sociales
  (de 0,508 a 0,676) el límite inferior queda cerca de 0,5.
- Con 62 estudiantes con intención alta en el subgrupo, los intervalos son más anchos que en el
  resultado 2: las áreas ROC indican una asociación modesta con la intención alta, no una
  distinción precisa.

### Resumen

- Las notas distinguen poco a los estudiantes con intención alta: el área ROC del promedio es 0,570, y 62 de los 135 estudiantes con intención alta (el 45,9 %) tienen buen promedio, de modo que una alerta basada en las notas no los señalaría.
- En todos los estudiantes, ninguna subescala psicosocial supera al promedio con el criterio fijado (resultado 2): no se demuestra superioridad.
- Entre los 289 estudiantes con buen promedio, 9 de las 11 subescalas psicosociales distinguen a quienes tienen intención alta, con áreas ROC de 0,590 a 0,661 (resultado 3). Las de mayor asociación son soporte social, control interno y expectativa.
- Las variables psicosociales son, por tanto, una fuente de información complementaria a las notas: aportan señal justo donde las notas no la tienen. La asociación es modesta y se refiere a la intención declarada en un solo momento, no a la salida real de la universidad.

### Referencias

- Benjamini, Y., y Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. Journal of the Royal Statistical Society: Series B, 57(1), 289-300.
- Davison, A. C., y Hinkley, D. V. (1997). Bootstrap methods and their application. Cambridge University Press.
- Herrera, D., Matos, L., Gargurevich, R., Gómez, M., Lira, B., y Ferreyra, C. (2025). A potential exodus: what is behind dropping out intentions among university students? Frontiers in Education, 9, 1476426. https://doi.org/10.3389/feduc.2024.1476426

## Figuras para el informe

Figuras del Experimento B para el informe final (Issue 74). Usan los valores ya calculados en este notebook; solo se recalculan los intervalos de la F12 en los tres cortes, con los mismos remuestreos y la misma función `top_ranked` del resultado 1. Estas celdas no cambian ningún resultado anterior.

Cada figura se guarda solo si la variable de entorno `FIGURAS_INFORME` indica una carpeta: un PNG a 300 dpi, un SVG y un CSV con los valores exactos que se grafican. El estilo común (colores, tipografía, coma decimal y ancho máximo de 16 cm) está en `desercion.figuras`.

### F10. Lo que las notas no ven

Área ROC (ROC AUC) de cada subescala entre los estudiantes con buen promedio (resultado 3), de mayor a menor, con su intervalo del 95 %.

**Comprobación:** cada área ROC, intervalo y valor p corregido coincide con la tabla del resultado 3, y las 9 subescalas que cumplen el criterio son las de su lista.

    Coinciden con la tabla y la lista del resultado 3





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>subescala</th>
      <th>nombre</th>
      <th>area_roc</th>
      <th>limite_inferior_95</th>
      <th>limite_superior_95</th>
      <th>valor_p_corregido</th>
      <th>cumple_criterio</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>soporte_social</td>
      <td>Soporte social</td>
      <td>0.661</td>
      <td>0.582</td>
      <td>0.739</td>
      <td>0.003</td>
      <td>True</td>
    </tr>
    <tr>
      <th>1</th>
      <td>internal_control</td>
      <td>Control interno</td>
      <td>0.648</td>
      <td>0.568</td>
      <td>0.726</td>
      <td>0.003</td>
      <td>True</td>
    </tr>
    <tr>
      <th>2</th>
      <td>expectance</td>
      <td>Expectativa</td>
      <td>0.646</td>
      <td>0.562</td>
      <td>0.724</td>
      <td>0.003</td>
      <td>True</td>
    </tr>
    <tr>
      <th>3</th>
      <td>planear</td>
      <td>Planear</td>
      <td>0.635</td>
      <td>0.553</td>
      <td>0.715</td>
      <td>0.003</td>
      <td>True</td>
    </tr>
    <tr>
      <th>4</th>
      <td>hopes</td>
      <td>Esperanzas</td>
      <td>0.624</td>
      <td>0.539</td>
      <td>0.705</td>
      <td>0.009</td>
      <td>True</td>
    </tr>
    <tr>
      <th>5</th>
      <td>commitment</td>
      <td>Compromiso</td>
      <td>0.619</td>
      <td>0.537</td>
      <td>0.700</td>
      <td>0.013</td>
      <td>True</td>
    </tr>
    <tr>
      <th>6</th>
      <td>metas</td>
      <td>Metas</td>
      <td>0.603</td>
      <td>0.516</td>
      <td>0.688</td>
      <td>0.028</td>
      <td>True</td>
    </tr>
    <tr>
      <th>7</th>
      <td>value</td>
      <td>Valor</td>
      <td>0.597</td>
      <td>0.511</td>
      <td>0.681</td>
      <td>0.036</td>
      <td>True</td>
    </tr>
    <tr>
      <th>8</th>
      <td>habilidades_sociales</td>
      <td>Habilidades sociales</td>
      <td>0.590</td>
      <td>0.508</td>
      <td>0.676</td>
      <td>0.038</td>
      <td>True</td>
    </tr>
    <tr>
      <th>9</th>
      <td>fears</td>
      <td>Temores</td>
      <td>0.576</td>
      <td>0.490</td>
      <td>0.655</td>
      <td>0.080</td>
      <td>False</td>
    </tr>
    <tr>
      <th>10</th>
      <td>exploration</td>
      <td>Exploración</td>
      <td>0.528</td>
      <td>0.451</td>
      <td>0.606</td>
      <td>0.488</td>
      <td>False</td>
    </tr>
  </tbody>
</table>
</div>



    F10_lo_que_las_notas_no_ven: ancho real 16,0 cm
    FIGURAS_INFORME no está definida: F10_lo_que_las_notas_no_ven se muestra, pero no se guarda



    
![png](3_1_notas_y_psicosociales_files/3_1_notas_y_psicosociales_33_1.png)
    


### F12. Captura de la alerta por notas

Mismo formato de la F4 del Experimento A (archivado; etiqueta `respaldo-antes-de-limpieza`): se acompaña a los estudiantes de menor a mayor promedio y se cuenta qué porcentaje de los estudiantes con intención alta queda dentro (resultado 1), frente a lo esperado al azar. En los cortes del 10 %, 20 % y 30 %, el intervalo del 95 %: se recalcula con los mismos 2.000 remuestreos y la misma función `top_ranked`, porque la tabla lo guarda solo como texto.

**Comprobación:** acompañados, encontrados, porcentaje (15,6 %, 23,7 % y 34,8 %) e intervalo de cada corte coinciden con la tabla de captura del resultado 1.

    Coinciden con la tabla de captura del resultado 1: (np.float64(15.6), np.float64(23.7), np.float64(34.8))





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>serie</th>
      <th>acompanados</th>
      <th>con_intencion_alta_encontrados</th>
      <th>porcentaje_acompanados</th>
      <th>porcentaje_intencion_alta_encontrada</th>
      <th>limite_inferior_95</th>
      <th>limite_superior_95</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>corte_10</td>
      <td>56</td>
      <td>21</td>
      <td>9.9</td>
      <td>15.6</td>
      <td>10.4</td>
      <td>20.5</td>
    </tr>
    <tr>
      <th>1</th>
      <td>corte_20</td>
      <td>113</td>
      <td>32</td>
      <td>20.0</td>
      <td>23.7</td>
      <td>17.7</td>
      <td>30.2</td>
    </tr>
    <tr>
      <th>2</th>
      <td>corte_30</td>
      <td>169</td>
      <td>47</td>
      <td>30.0</td>
      <td>34.8</td>
      <td>27.6</td>
      <td>41.7</td>
    </tr>
  </tbody>
</table>
</div>



    F12_captura_alerta_por_notas: ancho real 16,0 cm
    FIGURAS_INFORME no está definida: F12_captura_alerta_por_notas se muestra, pero no se guarda



    
![png](3_1_notas_y_psicosociales_files/3_1_notas_y_psicosociales_36_1.png)
    


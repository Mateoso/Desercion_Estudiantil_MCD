> Exportación sin código del notebook [`notebooks/3-analysis/experimento_b_pucp/3_2_validez_incremental.ipynb`](../../notebooks/3-analysis/experimento_b_pucp/3_2_validez_incremental.ipynb). Ejecutado el 6 de diciembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# Experimento B (PUCP) — 3.2: Validez incremental de las variables psicosociales sobre las notas

**Tesis:** Predicción de deserción universitaria con ML y XAI
**Dataset:** Intención de desertar en universidades peruanas (Herrera y colaboradores, 2025)
**Autor:** Mateo Soto

*Decisiones de la Issue 72, fijadas antes de correr.*

### Description

**Pregunta.** El notebook 3.1 midió cada subescala por separado. Aquí se pregunta cuánto mejora la
distinción de la intención alta cuando al promedio se le suman las 11 subescalas, medida en
estudiantes no usados para ajustar: la validez incremental de las variables psicosociales sobre las
notas (Hunsley y Meyer, 2003).

**Qué no es.** No es un modelo predictivo de deserción y no pasa de la intención a la deserción
real: todo se reporta como **intención**, **asociación** y **probabilidad estimada**. La regresión
logística solo combina las variables; sus coeficientes no se reportan ni se interpretan, porque las
subescalas están correlacionadas entre sí.

**Decisiones fijadas antes de correr (Issue 72)**

| Decisión | Valor |
| --- | --- |
| Datos y población | Misma carga y mismos casos completos que el notebook 3.1 (configuración en solo lectura y hoja `clean_data`). Se comprueba: 564 estudiantes, 135 con intención alta, corte de buen promedio en la mediana (15,0) y 289 con buen promedio (62 con intención alta y 227 sin ella). El control de datos no se repite: está en el notebook 3.1 |
| Intención alta | 4 o más en la pregunta de intención (escala de 1 a 7) |
| Modelo A | Regresión logística con el promedio solo |
| Modelo B | Regresión logística con el promedio y las 11 subescalas, tal como vienen |
| Ajuste | Sin penalización (`C = np.inf`, el equivalente de `penalty=None`, que está obsoleto desde scikit-learn 1.8), sin ajuste de parámetros, sin selección de variables, sin interacciones, sin variables sociodemográficas, sin transformaciones y sin imputación. Un aviso de convergencia detiene el notebook. Método newton-cholesky; con el método por defecto (lbfgs) el ajuste no convergió en 100 iteraciones. Es el mismo modelo sin penalización, calculado de otra forma |
| Validación | Validación cruzada estratificada repetida: 5 partes, 20 repeticiones, semilla 42. Las particiones se generan una sola vez y son las mismas para A y para B |
| Probabilidad fuera de muestra | En cada repetición, cada estudiante recibe exactamente una probabilidad estimada, de un modelo que no lo usó para ajustar. Después se promedian las 20 repeticiones por estudiante, para A y para B |
| Métrica principal | Área ROC de A, de B y diferencia B − A, sobre las probabilidades promediadas |
| Incertidumbre | 2.000 remuestreos de estudiantes con reemplazo, semilla 42, pareados (los mismos estudiantes para A y B); intervalo del 95 % por percentiles y valor p de la diferencia (Davison y Hinkley, 1997). Es una sola comparación: no hay corrección. El intervalo no incluye la variabilidad del ajuste |
| Estabilidad | Área ROC de A, de B y de la diferencia en cada una de las 20 repeticiones: mínimo, media y máximo |
| Criterio | Las variables psicosociales agregan información sobre las notas si el intervalo de la diferencia queda completo por encima de 0 y el valor p es menor que 0,05 |
| Lectura secundaria | Área ROC de A y de B dentro de los 289 con buen promedio, con las mismas probabilidades promediadas y su intervalo (2.000 remuestreos dentro del subgrupo, semilla 42). Sin criterio |
| Coherencia | El área ROC de A debería quedar a 0,02 o menos de 0,570, la del promedio en el notebook 3.1; si se aleja más, el notebook se detiene. No es una meta |

**Secciones**

1. Modelos y validación cruzada
2. Resultado principal: validez incremental
3. Estabilidad entre repeticiones
4. Lectura secundaria: estudiantes con buen promedio
5. Robustez con el esquema del Experimento A (archivado; etiqueta `respaldo-antes-de-limpieza`).
   Se agregó después de revisar los resultados.

**Fuera de alcance:** coeficientes individuales, otros modelos, ajuste de parámetros, selección o
ingeniería de variables y variables sociodemográficas. El notebook solo lee datos: no escribe en
`data/`.

    Pandas version: 3.0.6


### 💾 Load data

Igual que en el notebook 3.1: se lee la configuración del Experimento B (rutas y nombres de
columnas; no se modifica) y la hoja `clean_data` del archivo crudo. El archivo no trae
identificador de estudiante: cada fila es un estudiante y se conserva su número de fila. El control
de datos (tamaños de la Tabla 1 del artículo, correlaciones con la intención y calidad) está en el
notebook 3.1 y no se repite.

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



### Constantes de la Issue 72

Se fijan antes de calcular para no ajustarlas a los resultados. Las cifras esperadas de la
población y el área ROC del promedio son las del notebook 3.1.

### Población analizada

Los mismos casos completos del notebook 3.1: estudiantes con promedio, intención y las 11
subescalas. El corte de buen promedio es la mediana del promedio en esta población, fijada una sola
vez. Si alguna cifra no coincide con la del notebook 3.1, el notebook se detiene.




    Estudiantes (casos completos)            564
    Con intención alta (4 o más)             135
    Porcentaje con intención alta           23.9
    Corte de buen promedio (mediana)        15.0
    Con buen promedio                        289
    Con buen promedio e intención alta        62
    Con buen promedio sin intención alta     227
    Name: poblacion, dtype: object



### 1. Modelos y validación cruzada

**Modelo A:** regresión logística con el promedio solo. **Modelo B:** el promedio y las 11
subescalas, tal como vienen. Los dos se ajustan sin penalización y sin ningún otro ajuste; un aviso
de convergencia detiene el notebook. Se calculan con el método newton-cholesky (ver la
fila «Ajuste» de la tabla de decisiones).

**Estudiantes no usados para ajustar.** Las particiones de la validación cruzada estratificada
repetida (5 partes, 20 repeticiones, semilla 42) se generan una sola vez y se usan las mismas para A
y para B. En cada repetición, cada estudiante recibe exactamente una probabilidad estimada, la del
modelo ajustado con las otras cuatro partes. Después se promedian sus 20 probabilidades, para A y
para B. Los coeficientes no se reportan.

    Ajustes por modelo: 100; probabilidades (repeticiones, estudiantes): (20, 564)


### 2. Resultado principal: validez incremental

**Área ROC.** Es la probabilidad de que, al tomar un estudiante con intención alta y otro sin ella,
el primero tenga la probabilidad estimada más alta. Vale 0,5 si el modelo no distingue (como el
azar) y 1 si distingue siempre. Se calcula sobre las probabilidades promediadas, en estudiantes no
usados para ajustar. La validez incremental es la diferencia B − A.

**Incertidumbre.** Se sortean 2.000 muestras de 564 estudiantes con reemplazo (semilla 42), y en
cada una se calculan las áreas ROC de A y de B con los mismos estudiantes. El intervalo del 95 % va
del percentil 2,5 al 97,5, y el valor p de la diferencia es a dos colas (Davison y Hinkley, 1997).
Es una sola comparación, así que no hay corrección. El intervalo no incluye la variabilidad del
ajuste: las probabilidades promediadas se mantienen fijas en los remuestreos.

**Criterio fijado.** Las variables psicosociales agregan información sobre las notas si el
intervalo de la diferencia queda completo por encima de 0 y el valor p es menor que 0,05.

**Coherencia (no es una meta).** El área ROC de A debería quedar a 0,02 o menos de 0,570, la del
promedio en el notebook 3.1; si se aleja más, el notebook se detiene.

    Criterio (intervalo de la diferencia sobre 0 y valor p < 0,05): se cumple





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>área ROC</th>
      <th>IC 95 %</th>
      <th>valor p</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Modelo A (promedio)</th>
      <td>0.551</td>
      <td>0.496 a 0.607</td>
      <td></td>
    </tr>
    <tr>
      <th>Modelo B (promedio y 11 subescalas)</th>
      <td>0.670</td>
      <td>0.615 a 0.726</td>
      <td></td>
    </tr>
    <tr>
      <th>Diferencia (B menos A)</th>
      <td>0.119</td>
      <td>0.057 a 0.182</td>
      <td>0.002</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura del resultado principal.**

- **Con el criterio fijado, las variables psicosociales agregan información sobre las notas.** En
  estudiantes no usados para ajustar, el área ROC pasa de 0,551 con el promedio solo (modelo A;
  intervalo del 95 %: 0,496 a 0,607) a 0,670 con el promedio y las 11 subescalas (modelo B; de 0,615
  a 0,726). La validez incremental, B − A, es 0,119 (de 0,057 a 0,182), con valor p de 0,002: el
  intervalo queda completo por encima de 0 y el valor p es menor que 0,05.
- **Coherencia.** El área ROC de A (0,551) queda a 0,019 de la del promedio en el notebook 3.1
  (0,570): dentro de la tolerancia de 0,02, pero cerca del límite. En el notebook 3.1 se ordena a
  todos los estudiantes por su promedio; aquí cada probabilidad estimada viene de un modelo ajustado
  sin ese estudiante, y modelos distintos no ordenan a todos los estudiantes exactamente igual que
  el promedio. Es un fenómeno conocido de la validación cruzada cuando la señal es débil: juntar las
  probabilidades de modelos ajustados en particiones distintas desordena un poco a los estudiantes,
  y eso pesa más en el modelo A que en el B. Por eso la diferencia de 0,119 puede estar algo a favor
  de B. Una lectura conservadora compara el modelo B en estudiantes no usados para ajustar con el
  área ROC del promedio en toda la muestra (0,570, notebook 3.1), que favorece al promedio: la
  diferencia es 0,100. El intervalo de A incluye el 0,5.
- El intervalo no incluye la variabilidad del ajuste, porque las probabilidades promediadas se
  mantienen fijas en los remuestreos. La sección 3 muestra esa variabilidad entre repeticiones.

### 3. Estabilidad entre repeticiones

Cuánto cambian las áreas ROC según cómo caen las particiones: el área ROC de A, de B y de la
diferencia B − A en cada una de las 20 repeticiones, con la probabilidad estimada de esa repetición
(sin promediar). Se reportan el mínimo, la media y el máximo.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Modelo A</th>
      <th>Modelo B</th>
      <th>Diferencia (B menos A)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>mínimo</th>
      <td>0.545</td>
      <td>0.654</td>
      <td>0.090</td>
    </tr>
    <tr>
      <th>media</th>
      <td>0.561</td>
      <td>0.666</td>
      <td>0.105</td>
    </tr>
    <tr>
      <th>máximo</th>
      <td>0.569</td>
      <td>0.682</td>
      <td>0.120</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura de la estabilidad.**

- **La diferencia es estable entre repeticiones.** En las 20 repeticiones, B − A va de 0,090 a
  0,120 (media de 0,105); el área ROC de A va de 0,545 a 0,569 y la de B, de 0,654 a 0,682.
- Lo que cambia la diferencia entre repeticiones (0,030 entre el mínimo y el máximo) es pequeño
  frente al intervalo de los remuestreos (de 0,057 a 0,182).
- La diferencia con las probabilidades promediadas (0,119) queda en el extremo alto de este rango:
  promediar las 20 repeticiones baja un poco el área ROC de A (0,551, frente a una media de 0,561
  por repetición) y sube un poco la de B (0,670, frente a 0,666).

### 4. Lectura secundaria: estudiantes con buen promedio

Área ROC de A y de B dentro de los 289 estudiantes con buen promedio (15,0 o más), con las mismas
probabilidades promediadas de la sección 1: los modelos se ajustaron con todos los estudiantes, y
aquí solo se mide cuánto distinguen dentro de este subgrupo. Es una lectura secundaria, sin
criterio.

**Incertidumbre.** Se sortean 2.000 muestras con reemplazo dentro del subgrupo (semilla 42); el
intervalo del 95 % va del percentil 2,5 al 97,5.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>área ROC</th>
      <th>IC 95 %</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Modelo A (promedio)</th>
      <td>0.535</td>
      <td>0.457 a 0.615</td>
    </tr>
    <tr>
      <th>Modelo B (promedio y 11 subescalas)</th>
      <td>0.656</td>
      <td>0.578 a 0.732</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura secundaria.**

- Entre los 289 estudiantes con buen promedio (62 con intención alta), el área ROC de B es 0,656
  (de 0,578 a 0,732) y la de A, 0,535 (de 0,457 a 0,615). El intervalo de A incluye el 0,5: dentro
  de este subgrupo, el promedio casi no distingue la intención alta. El intervalo de B queda por
  encima de 0,5.
- Es una lectura sin criterio: no se calcula la diferencia entre A y B ni su valor p, así que no
  es una comparación. Va en la misma línea que el resultado 3 del notebook 3.1: entre los
  estudiantes con buen promedio, las variables psicosociales muestran una asociación modesta con la
  intención alta.

### 5. Robustez con el esquema del Experimento A

Esta sección se agregó después de revisar los resultados, para la trazabilidad con el Experimento
A, cuya comparación ampliada (notebook 5.3, en la etiqueta `respaldo-antes-de-limpieza`) usa
10 grupos y 3 repeticiones. No reemplaza el
resultado principal, que se mantiene con el esquema fijado (5 grupos y 20 repeticiones); solo
muestra si la conclusión cambia con el otro esquema.

Se repiten las secciones 1 y 2 con las mismas funciones: los mismos modelos A y B, la validación
cruzada estratificada repetida con 10 partes, 3 repeticiones y semilla 42, la probabilidad estimada
promediada en las 3 repeticiones y los mismos 2.000 remuestreos pareados (semilla 42).

    Criterio con 10 partes y 3 repeticiones: se cumple





<div>
<table border="1" class="dataframe">
  <thead>
    <tr>
      <th></th>
      <th colspan="3" halign="left">10 partes y 3 repeticiones</th>
      <th colspan="3" halign="left">5 partes y 20 repeticiones (principal)</th>
    </tr>
    <tr>
      <th></th>
      <th>área ROC</th>
      <th>IC 95 %</th>
      <th>valor p</th>
      <th>área ROC</th>
      <th>IC 95 %</th>
      <th>valor p</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Modelo A (promedio)</th>
      <td>0.561</td>
      <td>0.506 a 0.617</td>
      <td></td>
      <td>0.551</td>
      <td>0.496 a 0.607</td>
      <td></td>
    </tr>
    <tr>
      <th>Modelo B (promedio y 11 subescalas)</th>
      <td>0.676</td>
      <td>0.620 a 0.731</td>
      <td></td>
      <td>0.670</td>
      <td>0.615 a 0.726</td>
      <td></td>
    </tr>
    <tr>
      <th>Diferencia (B menos A)</th>
      <td>0.115</td>
      <td>0.053 a 0.176</td>
      <td>0.002</td>
      <td>0.119</td>
      <td>0.057 a 0.182</td>
      <td>0.002</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura de la robustez.**

- **La conclusión no cambia con el esquema del Experimento A** (archivado; etiqueta
  `respaldo-antes-de-limpieza`). Con 10 partes y 3 repeticiones, la
  diferencia B − A es 0,115 (de 0,053 a 0,176), con valor p de 0,002: el intervalo sigue completo
  por encima de 0 y se cumple el criterio fijado.
- Frente al esquema principal, el área ROC de A sube 0,010 (de 0,551 a 0,561), la de B sube 0,006
  (de 0,670 a 0,676) y la diferencia baja 0,004 (de 0,119 a 0,115).
- El área ROC de A se acerca a 0,570, la del promedio en el notebook 3.1: queda a 0,009, frente a
  0,019 con el esquema principal. Es coherente con lo descrito en la sección 2: con 10 partes, cada
  modelo se ajusta con el 90 % de los estudiantes en lugar del 80 %, los modelos de las distintas
  particiones se parecen más y desordenan menos a los estudiantes.

### Resumen

- **Validez incremental.** En estudiantes no usados para ajustar, sumar las 11 subescalas psicosociales al promedio lleva el área ROC de 0,551 a 0,670. La diferencia es 0,119 (intervalo del 95 %: 0,057 a 0,182; valor p de 0,002) y cumple el criterio fijado.
- **La cifra es estable.** En las 20 repeticiones de la validación cruzada, la diferencia va de 0,090 a 0,120; con el esquema del Experimento A (archivado; etiqueta `respaldo-antes-de-limpieza`; 10 partes y 3 repeticiones) es 0,115 (de 0,053 a 0,176), y la lectura conservadora, frente al área ROC del promedio en toda la muestra (0,570), da 0,100. Se calcule como se calcule, la validez incremental ronda 0,10.
- **Donde las notas no distinguen.** Entre los 289 estudiantes con buen promedio, el promedio casi no distingue la intención alta (0,535; el intervalo incluye 0,5), mientras que el modelo con las subescalas llega a 0,656 (de 0,578 a 0,732).
- **Junto con el notebook 3.1:** las notas distinguen poco la intención alta y no ven a casi la mitad de quienes la tienen. Las variables psicosociales agregan información sobre las notas, de magnitud modesta (área ROC de 0,670), y la aportan también donde las notas ya no distinguen. Todo se refiere a la intención declarada en un solo momento, no a la salida real de la universidad.

### Referencias

- Davison, A. C., y Hinkley, D. V. (1997). Bootstrap methods and their application. Cambridge University Press.
- Herrera, D., Matos, L., Gargurevich, R., Gómez, M., Lira, B., y Ferreyra, C. (2025). A potential exodus: what is behind dropping out intentions among university students? Frontiers in Education, 9, 1476426. https://doi.org/10.3389/feduc.2024.1476426
- Hunsley, J., y Meyer, G. J. (2003). The incremental validity of psychological testing and assessment: Conceptual, methodological, and statistical issues. Psychological Assessment, 15(4), 446-455.

## Figuras para el informe

Figura del Experimento B para el informe final (Issue 74). Usa los valores ya calculados en este notebook y no cambia ningún resultado anterior. Se guarda solo si la variable de entorno `FIGURAS_INFORME` indica una carpeta: un PNG a 300 dpi, un SVG y un CSV con los valores exactos que se grafican. El estilo común está en `desercion.figuras`.

### F11. Validez incremental

Área ROC (ROC AUC) del modelo A (solo el promedio) y del modelo B (promedio y 11 subescalas), con su intervalo del 95 %, en los 564 estudiantes (resultado principal) y en los 289 con buen promedio (lectura secundaria).

**Comprobación:** las áreas ROC, los intervalos y la diferencia B menos A coinciden con la tabla del resultado principal (0,119; de 0,057 a 0,182), y las del subgrupo, con sus variables.

    Coinciden con la tabla del resultado principal y con las variables del subgrupo
    Diferencia B menos A en los 564 estudiantes: 0,119 (intervalo del 95 %: de 0,057 a 0,182).
    Áreas ROC medidas en estudiantes no usados para ajustar: validación cruzada de
    5 partes × 20 repeticiones. Barras: intervalo del 95 %.





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>grupo</th>
      <th>etiqueta_grupo</th>
      <th>estudiantes</th>
      <th>con_intencion_alta</th>
      <th>modelo</th>
      <th>nombre</th>
      <th>area_roc</th>
      <th>limite_inferior_95</th>
      <th>limite_superior_95</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>todos</td>
      <td>Todos los estudiantes</td>
      <td>564</td>
      <td>135</td>
      <td>A</td>
      <td>Modelo A: solo el promedio</td>
      <td>0.551</td>
      <td>0.496</td>
      <td>0.607</td>
    </tr>
    <tr>
      <th>1</th>
      <td>todos</td>
      <td>Todos los estudiantes</td>
      <td>564</td>
      <td>135</td>
      <td>B</td>
      <td>Modelo B: promedio y 11 subescalas</td>
      <td>0.670</td>
      <td>0.615</td>
      <td>0.726</td>
    </tr>
    <tr>
      <th>2</th>
      <td>buen_promedio</td>
      <td>Con buen promedio</td>
      <td>289</td>
      <td>62</td>
      <td>A</td>
      <td>Modelo A: solo el promedio</td>
      <td>0.535</td>
      <td>0.457</td>
      <td>0.615</td>
    </tr>
    <tr>
      <th>3</th>
      <td>buen_promedio</td>
      <td>Con buen promedio</td>
      <td>289</td>
      <td>62</td>
      <td>B</td>
      <td>Modelo B: promedio y 11 subescalas</td>
      <td>0.656</td>
      <td>0.578</td>
      <td>0.732</td>
    </tr>
    <tr>
      <th>4</th>
      <td>todos</td>
      <td>Todos los estudiantes</td>
      <td>564</td>
      <td>135</td>
      <td>B_menos_A</td>
      <td>Diferencia: modelo B menos modelo A</td>
      <td>0.119</td>
      <td>0.057</td>
      <td>0.182</td>
    </tr>
  </tbody>
</table>
</div>



    F11_validez_incremental: ancho real 16,0 cm
    FIGURAS_INFORME no está definida: F11_validez_incremental se muestra, pero no se guarda



    
![png](3_2_validez_incremental_files/3_2_validez_incremental_28_1.png)
    


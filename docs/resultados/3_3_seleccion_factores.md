> Exportación sin código del notebook [`notebooks/3-analysis/experimento_b_pucp/3_3_seleccion_factores.ipynb`](../../notebooks/3-analysis/experimento_b_pucp/3_3_seleccion_factores.ipynb). Ejecutado el 5 de diciembre de 2026 con el código publicado en este repositorio (las importaciones de la celda 3 se cambiaron después, en la Issue 111, a módulos con las mismas funciones). El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# Experimento B (PUCP) — 3.3: Selección de factores con métodos tradicionales

**Tesis:** Predicción de deserción universitaria con ML y XAI
**Dataset:** Intención de desertar en universidades peruanas (Herrera y colaboradores, 2025)
**Autor:** Mateo Soto
**Issue:** #109

### Description

**Pregunta.** Las mismas del Experimento B, respondidas con métodos estándar de selección de
factores, siguiendo la estructura del notebook guía. Los notebooks 3.1 (área ROC con remuestreo) y
3.2 (validez incremental con validación cruzada) se conservan como análisis de robustez.

1. ¿A cuántos estudiantes con intención alta no los ven las notas?
2. ¿Qué variables se relacionan con la intención alta, y cómo se comparan con el promedio?
3. ¿Las variables psicosociales aportan algo más allá de las notas y de las sociodemográficas?
4. Entre los estudiantes de buen promedio, ¿las variables psicosociales distinguen la intención alta?

**Qué no es.** No es un modelo predictivo y no pasa de la intención a la deserción real: todo se
reporta como **intención** y como **asociación**. No hay partición en entrenamiento y prueba,
porque se trata de describir qué variables se asocian con la intención, no de predecir.

**Decisiones fijadas antes de ejecutar (Issue 109)**

| Decisión | Valor |
| --- | --- |
| Datos | Misma configuración y archivo que los notebooks 3.1 y 3.2 (solo lectura) |
| Población | 564 casos completos (promedio, intención y las 11 subescalas) |
| Intención alta | 4 o más en la escala de 1 a 7 (135 estudiantes). Variable objetivo binaria en todo el notebook |
| Buen promedio | 15,0 o más (la mediana de los casos completos) |
| Sociodemográficas | Sexo (hombre frente a mujer), tipo de universidad (pública frente a privada), nivel socioeconómico (bajo frente a medio o alto) y edad (numérica). Universidad y carrera quedan fuera por su número de categorías frente a 135 casos de intención alta |
| «Prefiero no decir» en sexo | 4 de los 564 (2 con intención alta). Se excluyen **solo en las secciones 2, 3 y 5**, las que usan el sexo: quedan 560 estudiantes, 133 con intención alta |
| Nivel socioeconómico binario | «Alto» tiene 9 estudiantes y ninguno con intención alta, lo que impide estimarlo en la regresión logística. Se agrupa con «Medio» |
| Variables | Tal como vienen. El signo de Pearson y el odds ratio se leen en la dirección de cada variable (en temores, más puntaje = más temor) |
| Métodos | 1: tabla cruzada y chi-cuadrado (corrección de Yates). 2: Pearson con Bonferroni (16 variables) e información mutua. 3: regresión logística en tres bloques sin penalización, con prueba de razón de verosimilitudes; numéricas estandarizadas (odds ratio por desviación estándar). 4: Mann-Whitney con Bonferroni (11 subescalas). 5: árbol de decisión (entropía, profundidad máxima 3, mínimo 20 estudiantes por hoja) |
| Azar | Semilla 42 en la información mutua y en el árbol |

**Secciones**

- Control de datos
1. Tabla cruzada y chi-cuadrado
2. Correlación de Pearson e información mutua
3. Regresión logística en tres bloques
4. Mann-Whitney entre los estudiantes de buen promedio
5. Árbol de decisión
- Resumen

**Fuera de alcance:** universidad y carrera como variables, la intención en la escala de 1 a 7 como
variable objetivo, regresión ordinal e interacciones. La variable `roles` (estudia y trabaja) no se
incluye porque no cumple el criterio fijado (relevancia en el artículo); queda como posible
ampliación. El notebook solo lee datos: no escribe en `data/`.

    Pandas version: 3.0.6


### 💾 Load data

Misma carga que los notebooks 3.1 y 3.2: la configuración del Experimento B (no se modifica) y la
hoja `clean_data` del archivo crudo.

    (768, 88)


### Constantes de la Issue 109

Se fijan antes de calcular. Las cifras esperadas del control son las de los notebooks 3.1 y 3.2 y
las de la Tabla 1 de Herrera y colaboradores (2025).

### Control de datos

Se reutiliza el control del notebook 3.1: el archivo tiene los 768 estudiantes del artículo y las
correlaciones de Pearson con la intención (escala de 1 a 7, casos disponibles en cada par) quedan a
0,02 o menos de las de la Tabla 1. Luego se arma la población de 564 casos completos y se comprueban
las cifras de los notebooks 3.1 y 3.2. Los tamaños por bloque y la calidad del archivo ya se
comprobaron en el 3.1 y no se repiten.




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






    Estudiantes (casos completos)          564
    Con intención alta (4 o más)           135
    Corte de buen promedio (mediana)      15.0
    Con buen promedio                      289
    Con buen promedio e intención alta      62
    Name: poblacion, dtype: object



### Variables para las secciones 2, 3 y 5

Las secciones 2, 3 y 5 usan las cuatro sociodemográficas junto con el promedio y las 11 subescalas
(16 variables). Ahí se excluye a los 4 estudiantes que prefirieron no decir su sexo: quedan 560, 133
con intención alta. Las variables binarias se codifican con 1 = hombre, universidad pública y nivel
socioeconómico bajo. «Alto» se agrupa con «Medio» porque tiene 9 estudiantes y ninguno con intención
alta, lo que impide estimarlo en la regresión logística (la tabla de abajo lo muestra).

    intencion_alta  False  True 
    nse                         
    Alto                9      0
    Bajo              148     61
    Medio             272     74 
    
    560 estudiantes, 133 con intención alta, 16 variables


### 1. Tabla cruzada y chi-cuadrado

**Población: los 564 casos completos.** La tabla cruza la intención alta con el buen promedio (15,0 o
más). La prueba chi-cuadrado pregunta si el porcentaje con buen promedio es distinto entre quienes
tienen intención alta y quienes no; se usa la corrección de Yates, la que aplica por defecto
`chi2_contingency` en una tabla de 2 × 2.

    Chi-cuadrado (corrección de Yates) = 1.74; gl = 1; p = 0.188
    Menor frecuencia esperada: 65.8 (la prueba pide al menos 5)





<div>
<table border="1" class="dataframe">
  <thead>
    <tr>
      <th></th>
      <th colspan="2" halign="left">estudiantes</th>
      <th colspan="2" halign="left">% de la fila</th>
    </tr>
    <tr>
      <th>promedio</th>
      <th>Buen promedio (15,0 o más)</th>
      <th>Promedio menor que 15,0</th>
      <th>Buen promedio (15,0 o más)</th>
      <th>Promedio menor que 15,0</th>
    </tr>
    <tr>
      <th>desercion</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Intención alta</th>
      <td>62</td>
      <td>73</td>
      <td>45.9</td>
      <td>54.1</td>
    </tr>
    <tr>
      <th>Sin intención alta</th>
      <td>227</td>
      <td>202</td>
      <td>52.9</td>
      <td>47.1</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura de la sección 1.** 62 de los 135 estudiantes con intención alta tienen buen promedio
(45,9 %); una alerta basada en las notas no los señalaría. El buen promedio es casi igual de
frecuente con y sin intención alta (45,9 % frente a 52,9 %), y la prueba chi-cuadrado no encuentra
diferencia (p = 0,188): las notas no distinguen a quienes tienen intención alta.

### 2. Correlación de Pearson e información mutua

**Población: 560 estudiantes (133 con intención alta); se excluye a los 4 que prefirieron no decir
su sexo.** La correlación de Pearson mide si una variable sube o baja junto con la intención alta, y
la información mutua mide cuánto ayuda a anticiparla, con cualquier forma de relación. Los valores p
de Pearson se corrigen con Bonferroni (16 variables). No se usa `SelectKBest` con `f_classif`: con
una variable objetivo binaria su F es el cuadrado de la t de Pearson, así que da el mismo orden y el
mismo valor p.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>grupo</th>
      <th>pearson</th>
      <th>p_bonferroni</th>
      <th>informacion_mutua</th>
    </tr>
    <tr>
      <th>nombre</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Expectativa</th>
      <td>psicosocial</td>
      <td>-0.254</td>
      <td>&lt; 0.001</td>
      <td>0.023</td>
    </tr>
    <tr>
      <th>Valor</th>
      <td>psicosocial</td>
      <td>-0.223</td>
      <td>&lt; 0.001</td>
      <td>0.024</td>
    </tr>
    <tr>
      <th>Compromiso</th>
      <td>psicosocial</td>
      <td>-0.207</td>
      <td>&lt; 0.001</td>
      <td>0.062</td>
    </tr>
    <tr>
      <th>Control interno</th>
      <td>psicosocial</td>
      <td>-0.191</td>
      <td>&lt; 0.001</td>
      <td>0.016</td>
    </tr>
    <tr>
      <th>Planear</th>
      <td>psicosocial</td>
      <td>-0.163</td>
      <td>0.002</td>
      <td>0.010</td>
    </tr>
    <tr>
      <th>Metas</th>
      <td>psicosocial</td>
      <td>-0.162</td>
      <td>0.002</td>
      <td>0.018</td>
    </tr>
    <tr>
      <th>Esperanzas</th>
      <td>psicosocial</td>
      <td>-0.156</td>
      <td>0.004</td>
      <td>0.014</td>
    </tr>
    <tr>
      <th>Soporte social</th>
      <td>psicosocial</td>
      <td>-0.155</td>
      <td>0.004</td>
      <td>0.037</td>
    </tr>
    <tr>
      <th>Sexo: hombre</th>
      <td>sociodemográfica</td>
      <td>0.134</td>
      <td>0.023</td>
      <td>0.009</td>
    </tr>
    <tr>
      <th>Habilidades sociales</th>
      <td>psicosocial</td>
      <td>-0.113</td>
      <td>0.122</td>
      <td>0.036</td>
    </tr>
    <tr>
      <th>Promedio</th>
      <td>notas</td>
      <td>-0.111</td>
      <td>0.136</td>
      <td>0.028</td>
    </tr>
    <tr>
      <th>Nivel socioeconómico bajo</th>
      <td>sociodemográfica</td>
      <td>0.099</td>
      <td>0.314</td>
      <td>0.005</td>
    </tr>
    <tr>
      <th>Temores</th>
      <td>psicosocial</td>
      <td>0.061</td>
      <td>1.000</td>
      <td>0.041</td>
    </tr>
    <tr>
      <th>Universidad pública</th>
      <td>sociodemográfica</td>
      <td>0.054</td>
      <td>1.000</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>Edad</th>
      <td>sociodemográfica</td>
      <td>0.029</td>
      <td>1.000</td>
      <td>0.023</td>
    </tr>
    <tr>
      <th>Exploración</th>
      <td>psicosocial</td>
      <td>-0.014</td>
      <td>1.000</td>
      <td>0.000</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura de la sección 2.** Las ocho variables más relacionadas con la intención alta son
psicosociales, con expectativa (r = −0,25), valor (−0,22) y compromiso (−0,21) en cabeza: a mayor
puntaje, menos intención alta. El promedio queda en el puesto 11 de 16 (r = −0,11) y no es
significativo con Bonferroni (p = 0,136); entre las sociodemográficas, solo ser hombre lo es
(r = 0,13; p = 0,023). La información mutua es pequeña en todas (de 0 a 0,06) y con 560 casos su
estimación es ruidosa, así que se usa solo como referencia general: con ella el promedio sube al
quinto lugar (0,028) y temores al segundo (0,041), aunque temores no se relaciona con Pearson, lo
que podría indicar una relación no lineal.

### F14. Asociación de cada variable con la intención alta

Correlación de Pearson e información mutua de las 16 variables, en el orden de la tabla de la
sección 2. Se guarda solo si `FIGURAS_INFORME` indica una carpeta (PNG, SVG y CSV con los valores
de la tabla).

    F14_asociacion_con_intencion_alta: ancho real 16,0 cm
    F14_asociacion_con_intencion_alta: PNG, SVG y CSV guardados en /home/usuariomateosoto/herramientas_revision/issue_97/figuras



    
![png](3_3_seleccion_factores_files/3_3_seleccion_factores_20_1.png)
    


### 3. Regresión logística en tres bloques

**Población: 560 estudiantes (133 con intención alta), los mismos en los tres bloques; se excluye a
los 4 que prefirieron no decir su sexo.** Se ajustan tres modelos, cada uno con las variables del
anterior más un bloque nuevo: (1) sociodemográficas, (2) + promedio y (3) + las 11 subescalas. La
prueba de razón de verosimilitudes dice si el bloque nuevo mejora el modelo más de lo esperable por
azar; el odds ratio de las numéricas es por cada desviación estándar.

    Casos con intención alta por variable en el modelo completo: 133 / 16 = 8.3





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>variables_nuevas</th>
      <th>razon_verosimilitudes</th>
      <th>valor_p</th>
    </tr>
    <tr>
      <th>bloque</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1. Sociodemográficas</th>
      <td>4</td>
      <td>14.98</td>
      <td>0.005</td>
    </tr>
    <tr>
      <th>2. + promedio</th>
      <td>1</td>
      <td>2.63</td>
      <td>0.105</td>
    </tr>
    <tr>
      <th>3. + 11 subescalas</th>
      <td>11</td>
      <td>57.73</td>
      <td>&lt; 0.001</td>
    </tr>
  </tbody>
</table>
</div>






<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>odds_ratio</th>
      <th>valor_p</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Sexo: hombre</th>
      <td>2.10</td>
      <td>0.002</td>
    </tr>
    <tr>
      <th>Universidad pública</th>
      <td>1.06</td>
      <td>0.840</td>
    </tr>
    <tr>
      <th>Nivel socioeconómico bajo</th>
      <td>1.47</td>
      <td>0.088</td>
    </tr>
    <tr>
      <th>Edad</th>
      <td>1.13</td>
      <td>0.272</td>
    </tr>
    <tr>
      <th>Promedio</th>
      <td>0.94</td>
      <td>0.646</td>
    </tr>
    <tr>
      <th>Habilidades sociales</th>
      <td>1.14</td>
      <td>0.415</td>
    </tr>
    <tr>
      <th>Soporte social</th>
      <td>0.90</td>
      <td>0.473</td>
    </tr>
    <tr>
      <th>Planear</th>
      <td>0.95</td>
      <td>0.789</td>
    </tr>
    <tr>
      <th>Metas</th>
      <td>0.85</td>
      <td>0.448</td>
    </tr>
    <tr>
      <th>Valor</th>
      <td>0.77</td>
      <td>0.029</td>
    </tr>
    <tr>
      <th>Expectativa</th>
      <td>0.68</td>
      <td>0.020</td>
    </tr>
    <tr>
      <th>Control interno</th>
      <td>0.83</td>
      <td>0.145</td>
    </tr>
    <tr>
      <th>Esperanzas</th>
      <td>0.97</td>
      <td>0.796</td>
    </tr>
    <tr>
      <th>Temores</th>
      <td>1.04</td>
      <td>0.725</td>
    </tr>
    <tr>
      <th>Exploración</th>
      <td>1.41</td>
      <td>0.007</td>
    </tr>
    <tr>
      <th>Compromiso</th>
      <td>0.87</td>
      <td>0.304</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura de la sección 3.** El resultado central es que las 11 subescalas juntas mejoran el modelo
más allá de las sociodemográficas y del promedio (razón de verosimilitudes = 57,73 con 11 grados de
libertad; p < 0,001). En cambio, el promedio no aporta una vez que están las sociodemográficas
(2,63; p = 0,105). Los odds ratios no se interpretan uno por uno, porque las subescalas están
correlacionadas entre sí y hay unos 8 casos con intención alta por variable, menos de los 10
recomendados. Por ejemplo, exploración no se relaciona con la intención por sí sola (r = −0,01),
pero en el modelo completo aparece con un odds ratio de 1,41, un efecto típico de la colinealidad.
En su resumen, el artículo también reporta la exploración como la excepción entre las subescalas de
orientación al futuro (Herrera y colaboradores, 2025).

### 4. Mann-Whitney entre los estudiantes de buen promedio

**Población: los 289 estudiantes con buen promedio (62 con intención alta), de los 564 casos
completos.** La prueba de Mann-Whitney compara los puntajes de quienes tienen intención alta con los
de quienes no la tienen, sin suponer una distribución normal. Los valores p se corrigen con
Bonferroni (11 subescalas).

    289 estudiantes con buen promedio, 62 con intención alta





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>mediana_intencion_alta</th>
      <th>mediana_sin_intencion_alta</th>
      <th>p_bonferroni</th>
    </tr>
    <tr>
      <th>nombre</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Soporte social</th>
      <td>4.50</td>
      <td>5.17</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>Control interno</th>
      <td>4.00</td>
      <td>4.75</td>
      <td>0.003</td>
    </tr>
    <tr>
      <th>Expectativa</th>
      <td>3.50</td>
      <td>4.00</td>
      <td>0.005</td>
    </tr>
    <tr>
      <th>Planear</th>
      <td>4.92</td>
      <td>5.50</td>
      <td>0.013</td>
    </tr>
    <tr>
      <th>Esperanzas</th>
      <td>3.67</td>
      <td>4.00</td>
      <td>0.028</td>
    </tr>
    <tr>
      <th>Compromiso</th>
      <td>4.00</td>
      <td>4.33</td>
      <td>0.044</td>
    </tr>
    <tr>
      <th>Metas</th>
      <td>5.17</td>
      <td>5.83</td>
      <td>0.143</td>
    </tr>
    <tr>
      <th>Valor</th>
      <td>4.20</td>
      <td>4.80</td>
      <td>0.171</td>
    </tr>
    <tr>
      <th>Habilidades sociales</th>
      <td>4.67</td>
      <td>5.33</td>
      <td>0.323</td>
    </tr>
    <tr>
      <th>Temores</th>
      <td>4.00</td>
      <td>3.67</td>
      <td>0.725</td>
    </tr>
    <tr>
      <th>Exploración</th>
      <td>3.57</td>
      <td>3.71</td>
      <td>1.000</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura de la sección 4.** Entre los 289 estudiantes con buen promedio, 6 de las 11 subescalas
separan a quienes tienen intención alta (valor p corregido menor que 0,05): soporte social, control
interno, expectativa, planear, esperanzas y compromiso. En todas las subescalas, quienes tienen
intención alta tienen la mediana más baja (por ejemplo, soporte social: 4,50 frente a 5,17), salvo
en temores, donde es más alta (4,00 frente a 3,67).

### 5. Árbol de decisión

**Población: 560 estudiantes (133 con intención alta); se excluye a los 4 que prefirieron no decir
su sexo.** El árbol separa a los estudiantes con reglas simples del tipo «puntaje ≤ X» (entropía,
profundidad máxima 3, al menos 20 por hoja, semilla 42). Es una ayuda visual, no un modelo
predictivo. La tabla de abajo resume cada nodo y es la que se guarda en el CSV de la F15.

    F15_arbol_intencion_alta: ancho real 16,0 cm
    F15_arbol_intencion_alta: PNG, SVG y CSV guardados en /home/usuariomateosoto/herramientas_revision/issue_97/figuras



    
![png](3_3_seleccion_factores_files/3_3_seleccion_factores_29_1.png)
    





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>nodo</th>
      <th>variable</th>
      <th>umbral</th>
      <th>estudiantes</th>
      <th>porcentaje_intencion_alta</th>
      <th>hoja</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0</td>
      <td>value</td>
      <td>3.9</td>
      <td>560</td>
      <td>23.8</td>
      <td>False</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>expectance</td>
      <td>3.9</td>
      <td>180</td>
      <td>40.0</td>
      <td>False</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2</td>
      <td>exploration</td>
      <td>3.1</td>
      <td>156</td>
      <td>44.9</td>
      <td>False</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3</td>
      <td></td>
      <td>NaN</td>
      <td>47</td>
      <td>27.7</td>
      <td>True</td>
    </tr>
    <tr>
      <th>4</th>
      <td>4</td>
      <td></td>
      <td>NaN</td>
      <td>109</td>
      <td>52.3</td>
      <td>True</td>
    </tr>
    <tr>
      <th>5</th>
      <td>5</td>
      <td></td>
      <td>NaN</td>
      <td>24</td>
      <td>8.3</td>
      <td>True</td>
    </tr>
    <tr>
      <th>6</th>
      <td>6</td>
      <td>planear</td>
      <td>3.2</td>
      <td>380</td>
      <td>16.1</td>
      <td>False</td>
    </tr>
    <tr>
      <th>7</th>
      <td>7</td>
      <td></td>
      <td>NaN</td>
      <td>20</td>
      <td>45.0</td>
      <td>True</td>
    </tr>
    <tr>
      <th>8</th>
      <td>8</td>
      <td>hombre</td>
      <td>0.5</td>
      <td>360</td>
      <td>14.4</td>
      <td>False</td>
    </tr>
    <tr>
      <th>9</th>
      <td>9</td>
      <td></td>
      <td>NaN</td>
      <td>233</td>
      <td>9.9</td>
      <td>True</td>
    </tr>
    <tr>
      <th>10</th>
      <td>10</td>
      <td></td>
      <td>NaN</td>
      <td>127</td>
      <td>22.8</td>
      <td>True</td>
    </tr>
  </tbody>
</table>
</div>



**Lectura de la sección 5.** La primera división del árbol es por valor (≤ 3,9). La hoja con más
intención alta reúne a quienes tienen valor ≤ 3,9, expectativa ≤ 3,94 y exploración mayor que 3,07:
109 estudiantes, el 52,3 % con intención alta (57 de los 133), frente al 23,8 % del total. El
promedio no aparece en el árbol.

### Resumen

1. **Notas.** 62 de los 135 estudiantes con intención alta (45,9 %) tienen buen promedio y el
   chi-cuadrado no encuentra diferencia entre los grupos (p = 0,188), igual que en el notebook 3.1
   (misma cifra, con un intervalo por remuestreo de 37,6 % a 54,4 %).
2. **Asociación.** Las ocho variables más relacionadas con la intención alta son psicosociales, con
   expectativa, valor y compromiso en cabeza, y el promedio queda en el puesto 11 de 16 sin ser
   significativo; en el notebook 3.1, las mismas tres encabezaban el área ROC.
3. **Más allá de las notas.** Las 11 subescalas mejoran el modelo por encima de las
   sociodemográficas y del promedio (p < 0,001), lo mismo que encontró el notebook 3.2 con
   validación cruzada (área ROC de 0,551 a 0,670 al sumar las subescalas al promedio); el promedio,
   en cambio, no aporta sobre las sociodemográficas (p = 0,105).
4. **Buen promedio.** En el notebook 3.1, con el área ROC y Benjamini y Hochberg, cumplían 9 de 11;
   aquí, con Mann-Whitney y Bonferroni, 6 de 11, todas dentro de esas 9.

El árbol de decisión llega a lo mismo por otro camino: separa con valor y expectativa, y el promedio
no aparece. Todo se refiere a la intención declarada en un solo momento y a asociaciones, no a
predicción ni a la salida real de la universidad.

### Referencias

- Herrera, D., Matos, L., Gargurevich, R., Gómez, M., Lira, B., y Ferreyra, C. (2025). A potential
  exodus: what is behind dropping out intentions among university students? Frontiers in
  Education, 9, 1476426. https://doi.org/10.3389/feduc.2024.1476426

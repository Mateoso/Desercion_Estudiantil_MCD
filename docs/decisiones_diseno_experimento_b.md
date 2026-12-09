# Decisiones de diseño del Experimento B (PUCP)

**Estado:** completo (Issues 70, 72 y 109). Notebooks:
`notebooks/3-analysis/experimento_b_pucp/3_3_seleccion_factores.ipynb` (3.3 B, análisis principal),
`notebooks/3-analysis/experimento_b_pucp/3_1_notas_y_psicosociales.ipynb` (3.1 B) y
`notebooks/3-analysis/experimento_b_pucp/3_2_validez_incremental.ipynb` (3.2 B), estos dos como
análisis de robustez. El plan completo del Experimento B queda como trabajo futuro. Configuración:
`conf/data_preparation/experimento_b_variables.json`.

## Datos

- **Fuente:** Herrera, D., Matos, L., Gargurevich, R., Gómez, M., Lira, B. y Ferreyra, C. (2025).
  A potential exodus: what is behind dropping out intentions among university students?
  *Frontiers in Education, 9*, 1476426. <https://doi.org/10.3389/feduc.2024.1476426>
- **Conjunto de datos:** <https://hdl.handle.net/20.500.12534/WOYYED>, licencia CC BY-NC-ND 4.0:
  no se redistribuye ni se versiona en este repositorio. Se guarda como
  `data/01_raw/pucp_dropout_intentions.xlsx` (hoja `clean_data`).
- **Contenido:** 768 estudiantes. El artículo reporta 9 universidades peruanas; en los datos hay 8
  universidades identificadas y 1 registro sin universidad. El archivo no trae identificador de
  estudiante.
- **Variable de resultado:** la intención de desertar declarada en una sola pregunta, de 1 (casi
  nunca) a 7 (casi siempre). No es la salida real de la universidad.
- **Rendimiento:** promedio del semestre anterior, autorreportado, de 0 a 20.
- **Variables psicosociales:** 11 subescalas: 4 de resiliencia (habilidades sociales, soporte
  social, planear y metas; de 1 a 7) y 7 de orientación al futuro en el dominio de la carrera
  (valor, expectativa, control interno, esperanzas, temores, exploración y compromiso; de 1 a 5).

## Pregunta

Las notas son la señal que usan los sistemas de alerta y la que domina el modelo del Experimento A
(archivado; etiqueta [`respaldo-antes-de-limpieza`][respaldo]). ¿A cuántos estudiantes que
declaran intención de desertar no los ven las notas, y cuánta información sobre esa intención
agregan las variables psicosociales? Todo se reporta como **intención** y como **asociación**, no
como deserción real.

## Decisiones fijadas antes de correr el notebook 3.1 B (Issue 70)

| Decisión | Valor |
| --- | --- |
| Población | Casos completos: promedio, intención y las 11 subescalas |
| Intención alta | 4 o más en la pregunta de intención (escala de 1 a 7) |
| Buen promedio | De la mediana del promedio para arriba, en la población analizada; la mediana se fija una sola vez y se mantiene en los remuestreos |
| Orientación | Puntaje bajo = más riesgo para el promedio y 10 subescalas; en temores, puntaje alto = más riesgo. No se invierte después de ver resultados |
| Incertidumbre | 2.000 remuestreos de estudiantes con reemplazo, semilla 42, intervalo del 95 % por percentiles |
| Comparación con el promedio | Diferencia de área ROC de cada subescala frente al promedio en los mismos remuestreos; valor p por remuestreo y corrección de Benjamini y Hochberg sobre las 11 |
| Captura | Acompañar al 10 %, 20 % y 30 % de promedio más bajo, con desempate al azar con semilla fija, frente a lo esperado al azar |

**Agregado después de ver resultados:** el resultado 3 (lo que las notas no ven, dentro de los
estudiantes con buen promedio) se agregó después de revisar el resultado 2, para probar
complementariedad y no solo superioridad frente al promedio.

## Decisiones fijadas antes de correr el notebook 3.2 B (Issue 72)

| Decisión | Valor |
| --- | --- |
| Datos y población | Misma carga y mismos casos completos que el notebook 3.1 (configuración en solo lectura y hoja `clean_data`). Se comprueba: 564 estudiantes, 135 con intención alta, corte de buen promedio en la mediana (15,0) y 289 con buen promedio (62 con intención alta y 227 sin ella). El control de datos no se repite: está en el notebook 3.1 |
| Intención alta | 4 o más en la pregunta de intención (escala de 1 a 7) |
| Modelo A | Regresión logística con el promedio solo |
| Modelo B | Regresión logística con el promedio y las 11 subescalas, tal como vienen |
| Ajuste | Sin penalización (`C = np.inf`, el equivalente de `penalty=None`, que está obsoleto desde scikit-learn 1.8), sin ajuste de parámetros, sin selección de variables, sin interacciones, sin variables sociodemográficas, sin transformaciones y sin imputación. Un aviso de convergencia detiene el notebook. Método newton-cholesky; con el método predeterminado (lbfgs) el ajuste no convergió en 100 iteraciones. Es el mismo modelo sin penalización, calculado de otra forma |
| Validación | Validación cruzada estratificada repetida: 5 partes, 20 repeticiones, semilla 42. Las particiones se generan una sola vez y son las mismas para A y para B |
| Probabilidad fuera de muestra | En cada repetición, cada estudiante recibe exactamente una probabilidad estimada, de un modelo que no lo usó para ajustar. Después se promedian las 20 repeticiones por estudiante, para A y para B |
| Métrica principal | Área ROC de A, de B y diferencia B − A, sobre las probabilidades promediadas |
| Incertidumbre | 2.000 remuestreos de estudiantes con reemplazo, semilla 42, pareados (los mismos estudiantes para A y B); intervalo del 95 % por percentiles y valor p de la diferencia (Davison y Hinkley, 1997). Es una sola comparación: no hay corrección. El intervalo no incluye la variabilidad del ajuste |
| Estabilidad | Área ROC de A, de B y de la diferencia en cada una de las 20 repeticiones: mínimo, media y máximo |
| Criterio | Las variables psicosociales agregan información sobre las notas si el intervalo de la diferencia queda completo por encima de 0 y el valor p es menor que 0,05 |
| Lectura secundaria | Área ROC de A y de B dentro de los 289 con buen promedio, con las mismas probabilidades promediadas y su intervalo (2.000 remuestreos dentro del subgrupo, semilla 42). Sin criterio |
| Coherencia | El área ROC de A debería quedar a 0,02 o menos de 0,570, la del promedio en el notebook 3.1; si se aleja más, el notebook se detiene. No es una meta |

Los coeficientes de la regresión no se reportan ni se interpretan, porque las subescalas están
correlacionadas entre sí.

**Agregado después de ver resultados:** la sección 5 del notebook 3.2 B (robustez con el esquema
del Experimento A, archivado en la etiqueta [`respaldo-antes-de-limpieza`][respaldo]: 10 partes y
3 repeticiones).

## Decisiones fijadas antes de correr el notebook 3.3 B (Issue 109)

El 3.3 B es el análisis principal del B: responde las mismas preguntas con métodos estándar de
selección de factores. Los notebooks 3.1 B y 3.2 B se conservan como análisis de robustez. Las
decisiones están en la celda 2 del notebook.

| Decisión | Valor |
| --- | --- |
| Datos y población | Misma configuración y archivo que el 3.1 B y el 3.2 B (solo lectura): 564 casos completos (promedio, intención y las 11 subescalas) |
| Intención alta | 4 o más en la escala de 1 a 7 (135 estudiantes); variable objetivo binaria en todo el notebook |
| Buen promedio | 15,0 o más (la mediana de los casos completos) |
| Sociodemográficas | Un conjunto mínimo, con pocas categorías y relevancia en el artículo: sexo (hombre frente a mujer), tipo de universidad (pública frente a privada), nivel socioeconómico (bajo frente a medio o alto) y edad (numérica). Universidad y carrera quedan fuera por su número de categorías frente a 135 casos de intención alta. `roles` (estudia y trabaja) queda fuera porque no cumple el criterio fijado (relevancia en el artículo) |
| «Prefiero no decir» en sexo | 4 de los 564 (2 con intención alta). Se excluyen solo en las secciones que usan el sexo (2, 3 y 5): quedan 560 estudiantes, 133 con intención alta |
| Nivel socioeconómico binario | «Alto» tiene 9 estudiantes y ninguno con intención alta, lo que impide estimarlo en la Logistic Regression: se agrupa con «Medio» (celda 12) |
| Variables | Tal como vienen; el signo de Pearson y el odds ratio se leen en la dirección de cada variable (en temores, más puntaje = más temor) |
| Métodos | 1: tabla cruzada y chi-cuadrado (corrección de Yates). 2: Pearson con Bonferroni (16 variables) e información mutua. 3: Logistic Regression en tres bloques, sin penalización, con prueba de razón de verosimilitudes; numéricas estandarizadas (odds ratio por desviación estándar). 4: Mann-Whitney con Bonferroni (11 subescalas). 5: Decision Tree (entropía, profundidad máxima 3, mínimo 20 estudiantes por hoja) |
| Azar | Semilla 42 en la información mutua y en el Decision Tree |
| Sin partición | Es selección de factores, no predicción: no hay entrenamiento ni prueba |

La Issue 109 planeaba además Spearman y una revisión de colinealidad (VIF); el notebook no los
incluye, para mantener métodos simples. Por la colinealidad, los odds ratios de la Logistic
Regression no se interpretan uno por uno.

## Resultados

Las cifras salen de los notebooks, con intervalos del 95 % de 2.000 remuestreos de estudiantes.

**Análisis principal: selección de factores (3.3 B).** Con los 564 casos completos (secciones 1 y
4) o con los 560 que no prefirieron no decir su sexo (secciones 2, 3 y 5):

1. **Notas (celdas 14 y 15).** 62 de los 135 estudiantes con intención alta (45,9 %) tienen buen
   promedio, frente al 52,9 % de quienes no tienen intención alta. La prueba chi-cuadrado no
   encuentra diferencia (1,74; gl = 1; p = 0,188).
2. **Asociación (celdas 17 y 18).** Las ocho variables más relacionadas con la intención alta son
   psicosociales, encabezadas por expectativa (r = −0,25), valor (−0,22) y compromiso (−0,21). El
   promedio queda en el puesto 11 de 16 (r = −0,11; valor p corregido de 0,136); entre las
   sociodemográficas, solo ser hombre es significativo (r = 0,13; valor p corregido de 0,023). La
   información mutua es pequeña en todas (de 0 a 0,06).
3. **Más allá de las notas (celdas 22 a 24).** Las sociodemográficas se asocian con la intención
   alta (razón de verosimilitudes de 14,98 con 4 grados de libertad; p = 0,005). El promedio no
   aporta sobre ellas (2,63; p = 0,105), y las 11 subescalas sí aportan sobre las sociodemográficas
   y el promedio (57,73 con 11 grados de libertad; p < 0,001). Los odds ratios no se interpretan uno
   por uno: las subescalas están correlacionadas entre sí y hay unos 8 casos con intención alta por
   variable (133 / 16 = 8,3).
4. **Con buen promedio (celdas 26 y 27).** Entre los 289 estudiantes con buen promedio (62 con
   intención alta), 6 de las 11 subescalas separan a quienes tienen intención alta (Mann-Whitney con
   Bonferroni): soporte social, control interno, expectativa, planear, esperanzas y compromiso.
   Las 6 están entre las 9 que cumplen el criterio del resultado 3 del 3.1 B.
5. **Decision Tree (celdas 29 y 30).** La primera división es por valor (≤ 3,9). La hoja con más
   intención alta reúne a quienes tienen valor ≤ 3,9, expectativa ≤ 3,94 y exploración mayor que
   3,07: 109 estudiantes, el 52,3 % con intención alta, frente al 23,8 % del total. El promedio no
   aparece en el árbol.

Los resultados del 3.1 B y del 3.2 B que siguen son análisis de robustez.

**Control de datos (3.1 B).** 768 estudiantes y 730 con promedio, como en el artículo. Las
correlaciones de Pearson con la intención quedan a 0,005 o menos de las de su Tabla 1 (por ejemplo,
−0,115 para el promedio y −0,329 para la expectativa). Población analizada: 564 casos completos,
135 con intención alta (23,9 %), corte de buen promedio en 15,0 y 289 con buen promedio.

**Resultado 1: cuántos se escapan a las notas (3.1 B).** 62 de los 135 estudiantes con intención
alta (45,9 %, de 37,6 % a 54,4 %) tienen buen promedio: una alerta basada en las notas no los
señalaría. Acompañando al grupo de promedio más bajo:

| Se acompaña al | Estudiantes | Con intención alta encontrados | % de la intención alta (IC 95 %) | % esperado al azar |
| --- | --- | --- | --- | --- |
| 10 % | 56 | 21 | 15,6 (10,4 a 20,5) | 9,9 |
| 20 % | 113 | 32 | 23,7 (17,7 a 30,2) | 20,0 |
| 30 % | 169 | 47 | 34,8 (27,6 a 41,7) | 30,0 |

**Resultado 2: cuánto distingue cada variable la intención alta (3.1 B).** El área ROC del promedio
es 0,570 (de 0,516 a 0,626). Las subescalas van de 0,507 (exploración) a 0,672 (expectativa). Con
la corrección de Benjamini y Hochberg, ninguna supera al promedio con el criterio fijado (la
expectativa, con +0,102, tiene un valor p corregido de 0,110): no se demuestra superioridad.

**Resultado 3: lo que las notas no ven (3.1 B).** Entre los 289 estudiantes con buen promedio, 9
de las 11 subescalas distinguen a quienes tienen intención alta (valor p corregido menor que 0,05),
con áreas ROC de 0,590 a 0,661. Las de mayor asociación son soporte social (0,661), control interno
(0,648) y expectativa (0,646); temores (0,576) y exploración (0,528) no distinguen.

**Validez incremental (3.2 B).** En estudiantes no usados para ajustar, sumar las 11 subescalas al
promedio lleva el área ROC de 0,551 (de 0,496 a 0,607) a 0,670 (de 0,615 a 0,726). La diferencia
es 0,119 (de 0,057 a 0,182; valor p de 0,002) y cumple el criterio fijado.

- **Estabilidad:** en las 20 repeticiones, la diferencia va de 0,090 a 0,120.
- **Robustez:** con el esquema del Experimento A (archivado; etiqueta
  [`respaldo-antes-de-limpieza`][respaldo]; 10 partes y 3 repeticiones), la diferencia es
  0,115 (de 0,053 a 0,176; valor p de 0,002).
- **Con buen promedio (lectura secundaria):** el promedio casi no distingue la intención alta
  (0,535, de 0,457 a 0,615; el intervalo incluye 0,5), mientras que el modelo con las subescalas
  llega a 0,656 (de 0,578 a 0,732).

**Lectura conjunta.** El 3.3 B y los análisis de robustez llegan a lo mismo. Las notas distinguen
poco la intención alta y no ven a casi la mitad de quienes la declaran. Las variables psicosociales agregan información sobre las notas, de magnitud
modesta (área ROC de 0,670), y la aportan también donde las notas ya no distinguen.

## Limitaciones

1. **Intención declarada, no salida real.** La variable de resultado es una respuesta a una
   pregunta sobre la intención de desertar; no se sabe quién dejó la universidad. Los resultados
   no se trasladan a la deserción observada del Experimento A (archivado; etiqueta
   [`respaldo-antes-de-limpieza`][respaldo]).
2. **Un solo momento.** Todas las variables se midieron en la misma encuesta: no hay orden temporal
   entre las subescalas, el promedio y la intención, y los resultados son asociaciones.
3. **Promedio autorreportado.** El promedio lo declara el estudiante y no viene de los registros de
   la universidad; puede tener errores de memoria o de redondeo.
4. **"Buen promedio" con una sola mediana para todas las universidades.** El corte es la mediana
   global de los 564 casos completos (15,0), pero las medianas por universidad van de 13,0 a 16,0.
   Un mismo promedio puede quedar arriba de la mediana en una universidad y abajo en otra, de modo
   que el grupo con buen promedio no es igual de exigente en todas. Se declara como limitación y
   como trabajo futuro (ver abajo).
5. **Casos completos.** Se analizan 564 de los 768 estudiantes; no se imputan datos faltantes.
   En las secciones 2, 3 y 5 del 3.3 B se analizan 560, sin los 4 que prefirieron no decir su sexo.
6. **Pocos casos por variable en la Logistic Regression del 3.3 B.** Hay unos 8 casos con intención
   alta por variable (133 / 16), menos de los 10 recomendados; por eso los odds ratios no se
   interpretan uno por uno (3.3 B, celda 24).

## Trabajo futuro

- Repetir los resultados 1 y 3 con el corte de buen promedio en la mediana de cada universidad, como
  análisis de sensibilidad a la limitación 4.
- El plan completo del Experimento B (perfil de quienes se escapan a las notas y controles por
  universidad y por carrera, que el 3.3 B deja fuera por su número de categorías) y el paso de la
  intención a la salida real con datos longitudinales.

## Configuración

`conf/data_preparation/experimento_b_variables.json` guarda el archivo, la hoja, las columnas de la
intención y del promedio, y las columnas de las 11 subescalas, que leen los tres notebooks. Las
constantes de las tablas de arriba (corte de intención, mediana, remuestreos, semillas y validación)
están en las celdas de constantes de cada notebook. Los campos `cortes`, `controles` y
`comparacion_perfil` del archivo no los lee ningún notebook (el 3.3 B define sus cuatro
sociodemográficas en su celda 12); el corte alternativo de buen promedio (16) no se usó.

## Referencias

- Davison, A. C. y Hinkley, D. V. (1997). *Bootstrap methods and their application*. Cambridge
  University Press.
- Herrera, D., Matos, L., Gargurevich, R., Gómez, M., Lira, B. y Ferreyra, C. (2025). A potential
  exodus: what is behind dropping out intentions among university students? *Frontiers in
  Education, 9*, 1476426. <https://doi.org/10.3389/feduc.2024.1476426>
- Hunsley, J. y Meyer, G. J. (2003). The incremental validity of psychological testing and
  assessment: Conceptual, methodological, and statistical issues. *Psychological Assessment,
  15*(4), 446–455.
- Issues 70, 72 y 109 del repositorio: decisiones originales.

[respaldo]: https://github.com/Mateoso/Desercion_Estudiantil_MCD/tree/respaldo-antes-de-limpieza

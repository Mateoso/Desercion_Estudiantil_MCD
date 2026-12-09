> Exportación sin código del notebook [`notebooks/7-deploy/experimento_c_uci/c_2_despliegue.ipynb`](../../notebooks/7-deploy/experimento_c_uci/c_2_despliegue.ipynb). Ejecutado el 4 de diciembre de 2026 con el código publicado en este repositorio. El código y el detalle están en el notebook. Las salidas con datos de estudiantes individuales se omiten.

# Experimento C · Despliegue: predicción y factores de riesgo

**Tesis:** Predicción del abandono académico con inteligencia artificial explicable
**Dataset:** Predict Students' Dropout and Academic Success — UCI ML Repository
**Autor:** Mateo Soto
**Issue:** #101 · **Decisiones:** `docs/decisiones_diseno_experimento_c.md`

### Qué hace

Simula cómo un equipo de bienestar universitario usaría el modelo del Experimento C (notebook
`c_1_clasificacion_target_original.ipynb`):

1. Lee el modelo guardado y los 842 estudiantes reservados para el despliegue (`test_entradas.csv`).
2. Ordena a los estudiantes de mayor a menor riesgo y **resalta al 10 % de mayor riesgo** (cupo de
   atención).
3. Muestra, para cada estudiante, las **3 variables que más elevan su riesgo** según SHAP.

### Lo que no hace

- **No muestra porcentajes de riesgo:** el modelo aprendió con SMOTENC (50 % de desertores en lugar del
  32 % real), así que sus probabilidades están infladas. El orden no se ve afectado.
- **Las etiquetas** (`test_salidas.csv`) **solo se leen en la sección 7**, después de fijar las predicciones,
  el orden y el umbral de riesgo alto, para medir el desempeño con estudiantes que el modelo nunca vio.
  Este 20 % se reservó para el despliegue (decisión del 3 de diciembre de 2026, Issue 99; ver
  `docs/decisiones_diseno_experimento_c.md`); lo que salga no cambia el modelo.
- **No reentrena ni balancea:** al predecir, el pipeline no aplica SMOTENC.

    pandas: 3.0.6
    scikit-learn: 1.9.1
    imbalanced-learn: 0.14.2
    xgboost: 3.4.1
    shap: 0.54.1


### Rutas y cifras esperadas

    Estudiantes a resaltar: 84


# 1. Carga del modelo y de los estudiantes

    Pasos del modelo: ['normalizacion', 'balanceo', 'dummies', 'modelo']


    salida omitida: datos de estudiantes individuales


# 2. Tipos de datos

Al leer el CSV, los códigos llegan como números y los booleanos como `True`/`False`, pero el modelo
aprendió los códigos como texto y los booleanos como 0,0 y 1,0 (SMOTENC los devolvió como números
antes del one-hot). Si un valor llega con otro tipo, el one-hot no lo reconoce y lo manda **en
silencio** a la columna de «poco frecuentes»: la predicción saldría mal sin ningún error.

Por eso los tipos no se escriben a mano: se toman de las categorías que aprendió el one-hot del
propio modelo. Después se cuentan los valores que el modelo no reconoce. Unos pocos son legítimos
(códigos raros que no aparecieron en el entrenamiento); muchos indicarían un error de tipos.

    Tipo por columna: {'Marital status': 'str', 'Application mode': 'str', 'Application order': 'int8', 'Course': 'str', 'Daytime/evening attendance': 'float64', 'Previous qualification': 'str', 'Nacionality': 'str', "Mother's qualification": 'str', "Father's qualification": 'str', "Mother's occupation": 'str', "Father's occupation": 'str', 'Displaced': 'float64', 'Educational special needs': 'float64', 'Debtor': 'float64', 'Tuition fees up to date': 'float64', 'Gender': 'str', 'Scholarship holder': 'float64', 'International': 'float64'}
    
    Valores que el modelo no reconoce (11 en total):
    Application mode       1
    Nacionality            2
    Mother's occupation    3
    Father's occupation    5


### Verificación de equivalencia

Las mismas 842 filas se reconstruyen desde el parquet tipado, procesadas exactamente como en el
notebook c_1 (código 34 restituido, mismas 30 columnas, mismas conversiones a categoría). Si las
predicciones con esa reconstrucción y con el CSV de tipos restituidos son idénticas, la lectura del
CSV no cambió nada de lo que ve el modelo. El parquet solo se usa aquí, para verificar.

    Equivalencia: las 842 predicciones coinciden exactamente (diferencia 0.0)


# 3. Orden de riesgo y cupo de atención

Los estudiantes se ordenan de mayor a menor puntaje del modelo. Los empates se resuelven de forma
fija, por `fila_original` de menor a mayor, para que el orden sea siempre el mismo. Se resalta a los
84 primeros: el 10 % de mayor riesgo, que es el cupo de atención de bienestar.

El puntaje **no se muestra ni se exporta**: con SMOTENC está inflado y solo sirve para ordenar.

    Resaltados: 84 de 842
    Empate en el límite del cupo: no


    salida omitida: datos de estudiantes individuales


# 4. Factores que más elevan el riesgo (SHAP)

SHAP reparte el puntaje de cada estudiante entre las variables: una pieza positiva sube el riesgo y
una negativa lo baja. Se calcula sobre XGBoost con el preprocesamiento del pipeline **sin SMOTENC**
(normalización y one-hot), que da exactamente las mismas predicciones que el pipeline completo. Las
columnas del one-hot, incluidas las de «poco frecuentes», se suman en su variable original, así que
cada estudiante tiene 30 piezas.

Para cada estudiante se reportan las **3 variables con la pieza positiva más grande**, con su valor tal
como viene en el archivo.

**Cómo leerlo:** SHAP muestra lo que pesó el modelo, no las causas del abandono. Como el modelo aprendió
con SMOTENC, su punto de partida está inflado: «eleva el riesgo» significa «sube el puntaje frente al
punto de partida del modelo», y por eso sirve para comparar factores, no para leer un porcentaje.

    Piezas: (842, 111) | base + piezas = puntaje (diferencia máxima 5.7e-06)


    Variables originales: 30


    Estudiantes con menos de 3 factores que elevan el riesgo: 0
    
    Factor principal entre los resaltados (variable y número de estudiantes):
    factor_1
    Curricular units 1st sem (approved)       38
    Tuition fees up to date                   26
    Curricular units 1st sem (evaluations)    20


    salida omitida: datos de estudiantes individuales


# 5. Resultados para el equipo de bienestar

Un Excel con un estudiante por fila, ordenado por puesto: `fila_original` (identificador), puesto,
si está entre el 10 % de mayor riesgo y sus 3 factores. Sin puntajes ni porcentajes.

    Guardado y verificado: data/07_model_output/experimento_c/resultados_despliegue.xlsx (842, 5)


# 7. Evaluación con el resultado real (20 % reservado)

Con el modelo ya elegido y congelado, las etiquetas de estos 842 estudiantes permiten medir su
desempeño con datos que nunca vio. Estas cifras alimentan el recuadro «Posibilidad de error» de la
aplicación.

**Reglas fijadas antes de mirar:**

1. **Umbral de riesgo alto para la aplicación:** el puntaje del estudiante en el puesto 84 (el último del
   cupo del 10 %). Se calcula sin las etiquetas.
2. **Decisión del modelo** (`predict`, umbral de 0,5, igual que en la validación cruzada del c_1):
   matriz de confusión, Precision, Recall, F1 de deserción y área ROC, junto a las de la validación cruzada.
3. **Cupo de atención:** el principal es el 10 %. Como sensibilidad, 20 % y 30 %, porque la capacidad
   real del equipo de bienestar no se conoce. Para cada cupo: de los contactados, cuántos desertaron, y de
   todos los desertores, cuántos quedan alcanzados, frente al máximo posible con ese cupo.

Lo que salga se reporta tal cual y no cambia el modelo.

    Cupo de 10%: 84 estudiantes; umbral 0.958482 (escala inflada; no se muestra)
    Cupo de 20%: 168 estudiantes; umbral 0.778407 (escala inflada; no se muestra)
    Cupo de 30%: 253 estudiantes; umbral 0.497575 (escala inflada; no se muestra)


    Desertores en el 20 %: 268 de 842 (31.8%)


               Validación cruzada (c_1)  Prueba (20 %)  Diferencia
    Precision                     0.823          0.794      -0.029
    Recall                        0.763          0.746      -0.017
    F1                            0.792          0.769      -0.023
    Área ROC                      0.910          0.904      -0.006
    
    Matriz de confusión:
                      Modelo: no deserta  Modelo: deserta
    Real: no deserta                 522               52
    Real: deserta                     68              200


          contactados  desertaron  desertaron_de_los_contactados_%  desertores_alcanzados_%  maximo_posible_%
    cupo                                                                                                     
    10%            84          83                             98.8                     31.0              31.3
    20%           168         148                             88.1                     55.2              62.7
    30%           253         200                             79.1                     74.6              94.4


**Lectura.**

- **El modelo generaliza.** Con estudiantes que nunca vio, rinde algo por debajo de la validación
  cruzada, como se esperaba porque esas cifras se usaron para elegirlo: Precision 0,794 (−0,029),
  Recall 0,746 (−0,017), F1 0,769 (−0,023) y área ROC 0,904 (−0,006).
- **Decisión del modelo:** de los 268 desertores, detecta 200 y no ve 68; de sus 252 alertas, 52 son
  falsas alarmas.
- **Cupos de atención:**

  | Cupo | Contactados | Desertaron | Desertores alcanzados | Máximo posible |
  |---|---|---|---|---|
  | 10 % (principal) | 84 | 83 (98,8 %) | 31,0 % | 31,3 % |
  | 20 % | 168 | 148 (88,1 %) | 55,2 % | 62,7 % |
  | 30 % | 253 | 200 (79,1 %) | 74,6 % | 94,4 % |

  Con el 10 %, la limitación es el tamaño del cupo, no el orden del modelo. Cada ampliación sigue
  rindiendo, aunque menos: del 10 % al 20 %, 65 de los 84 contactos nuevos son desertores (77 %); del 20 %
  al 30 %, 52 de 85 (61 %). El umbral del 30 % (0,498) coincide en la práctica con la decisión del modelo
  (0,5): contactar al 30 % equivale a contactar a todos los que el modelo marca como desertores.
- **Matiz:** los de mayor riesgo son, en su mayoría, estudiantes sin evaluaciones ni materias aprobadas
  en el primer semestre (sección 4). El modelo los identifica con mucha seguridad, pero muchos
  probablemente ya se desconectaron: los detecta más que anticiparlos.
- **Los umbrales** (0,958, 0,778 y 0,498 en la escala del modelo) confirman la inflación de SMOTENC: por
  eso la aplicación no muestra porcentajes.

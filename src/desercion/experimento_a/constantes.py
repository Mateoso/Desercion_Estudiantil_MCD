"""Constantes de diseño del Experimento A, compartidas por los notebooks 3.4 a 6.1.

Cada valor cita la decisión que lo fija. Las secciones se refieren a
``docs/plan_accion_experimento_a.md``. ``N_FOLDS`` y ``N_REPEATS`` no están aquí porque
cada notebook usa los suyos: 5 grupos y 10 repeticiones en 5.1 (sección 5.2) y 10 grupos y
3 repeticiones en 5.3 (sección 5.7).
"""

from typing import Final

# Semilla fija de todo el experimento (desempates, remuestreos, grupos y modelos).
RANDOM_STATE: Final = 42

# Momentos de la predicción (sección 4, decisión 2): al ingresar y al cerrar el primer semestre.
PERIOD_1: Final = 1
PERIOD_2: Final = 2
PERIOD_FLAG: Final = "es_periodo_2"  # columna que distingue los registros del periodo 2

# Métrica de selección del modelo: Average Precision en el segundo semestre ("Métricas acordadas").
# Desde la asesoría del 7 de noviembre, Recall al 10 % es la métrica principal de presentación
# (Issue F); la selección no cambia.
MAIN_METRIC: Final = "area_precision_exhaustividad"

# Sección 5.2, decisión 5: llamar al 5 % y al 10 % de estudiantes con mayor riesgo.
TOP_FRACTIONS: Final = (0.05, 0.10)

# Sección 5.8 (Issue 62): Recall al llamar al 20 % y al 30 %, análisis de sensibilidad solo en
# la prueba (notebook 5.2). Aparte de TOP_FRACTIONS para no cambiar las columnas ya guardadas.
SENSITIVITY_FRACTIONS: Final = (0.20, 0.30)

# Sección 5.7, decisión 3: métricas por clase llamando al 10 % de mayor riesgo
# (también la lista de bienestar de la equidad, sección 5.4, decisión 4).
CLASS_FRACTION: Final = 0.10
CLASSES: Final = {1: "desertores", 0: "no_desertores"}

# Sección 5.2, decisión 6: programas con menos de 30 registros se agrupan en el codificador.
MIN_CATEGORY_N: Final = 30

# Sección 5.2, decisión 4: validación interna de 3 grupos para elegir las perillas.
N_INNER_FOLDS: Final = 3

# Sección 5.3, decisión 2: 2.000 remuestreos de estudiantes e intervalo del 95 %.
N_BOOTSTRAP: Final = 2000
CONFIDENCE: Final = 0.95

# Regla de referencia "aprobó menos de la mitad de sus materias" (notebook 3.4; sección 5.2).
APPROVAL_THRESHOLD: Final = 0.5

# Límite para no tomar logaritmos de 0 al pasar probabilidades a escala logit.
LOGIT_CLIP: Final = 1e-6

# Diferencia máxima aceptada al reproducir predicciones guardadas.
REPRODUCTION_TOLERANCE: Final = 1e-9

# Variables de contexto económico de la cohorte (notebook 3.4).
MACRO: Final = ["Unemployment rate", "Inflation rate", "GDP"]

# Sección 5.5, decisiones 2 y 9: algoritmos en orden de simplicidad (árbol de decisión,
# regresión logística, Random Forest, Gradient Boosting, XGBoost y red neuronal).
ALGORITHMS: Final = (
    "arbol_decision",
    "regresion_logistica",
    "bosque_aleatorio",
    "aumento_gradiente",
    "xgboost",
    "red_neuronal",
)

# Sección 5.5, decisiones 2 y 9: primero los seis sin balanceo y luego los seis con balanceo.
BALANCING: Final = ("sin_balanceo", "con_balanceo")
CANDIDATES: Final = [f"{balance}__{algorithm}" for balance in BALANCING for algorithm in ALGORITHMS]

# Sección 5.5, decisión 3: SMOTENC con un desertor por cada cuatro no desertores.
BALANCE_RATIO: Final = 0.25
SMOTE_NEIGHBORS: Final = 5

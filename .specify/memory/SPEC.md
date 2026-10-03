# SPEC — Modelo predictivo de deserción universitaria con variables psicosociales e IA explicable

> **Estado:** Vigente · **Versión:** 1.0.0 · **Fecha:** 2026-10-03
> **Constitución:** [`constitution.md`](./constitution.md) v1.2.0
> Las marcas `[NEEDS CLARIFICATION]` señalan decisiones abiertas que bloquean o condicionan Work Items.

---

## 1. Identificación

| Campo | Valor |
|---|---|
| Título | *Más allá del rendimiento académico: un modelo predictivo de deserción universitaria con variables psicosociales e inteligencia artificial explicable para la toma de decisiones en bienestar universitario* |
| Programa | Maestría en Ciencia de Datos — Facultad de Ingeniería en TIC, UPB Medellín |
| Estudiante | Mateo Soto Londoño |
| Asesora | Ana Isabel Oviedo Carrascal |
| Experto de dominio | Juan Carlos Ramírez — Desarrollo Estudiantil, UPB |
| Duración | ~6 meses |
| Repositorio | `Mateoso/Desercion_Estudiantil_MCD` |

## 2. Problema

Los sistemas de permanencia y bienestar actúan cuando el estudiante ya acumula rezago académico visible,
mientras los factores de riesgo psicosocial llevan semestres deteriorando su trayectoria. El problema no es
falta de información, sino que **llega tarde y fragmentada** y no se traduce en intervenciones preventivas.

**Causas que el proyecto ataca**
1. **Fragmentación de la información:** registros académicos y de bienestar desconectados. Solo el 22.4 %
   de los modelos de la literatura integra variables psicosociales (Parra-Sánchez et al., 2023).
2. **Opacidad de los modelos:** sin XAI, las predicciones no se traducen en acciones para equipos no
   técnicos (48/230 estudios lo reportan como desafío — Córdova-Esparza et al., 2025).

**Evidencia de contexto:** deserción universitaria en Colombia 23.15 % (SPADIES 3.0, 2023); ~60 % del
abandono ocurre en los primeros 3 semestres.

## 3. Objetivos

**General.** Desarrollar un modelo predictivo de deserción universitaria que integre variables psicosociales
del sistema de bienestar con variables académicas y demográficas, mediante machine learning con técnicas de
IA explicable, que aporte a la identificación temprana de estudiantes en riesgo.

| OE | Enunciado | Producto |
|---|---|---|
| OE1 | Analizar los datos académicos, demográficos y psicosociales disponibles, evaluando calidad, completitud y pertinencia | Matriz de variables candidatas + reporte de viabilidad |
| OE2 | Preparar los datos mediante integración, depuración, transformación y selección de variables | Dataset integrado + reporte de decisiones metodológicas |
| OE3 | Desplegar un modelo predictivo que integre variables psicosociales con académicas y demográficas | Modelo entrenado + tablero SHAP/LIME |
| OE4 | Evaluar el desempeño (AUC, precisión, recall, F1) y comparar con/sin variables psicosociales | Reporte comparativo + plan de implementación |

## 4. Usuarios y partes interesadas

| Actor | Necesidad |
|---|---|
| Equipos de bienestar / Desarrollo Estudiantil (usuario final) | Identificar a tiempo quién está en riesgo **y por qué**, en lenguaje no técnico |
| Asesora de tesis | Revisar y aprobar decisiones metodológicas; aprobar PRs |
| Comité de tesis | Evidencia rigurosa del aporte diferencial de lo psicosocial |
| Estudiantes | Intervención oportuna antes de que el abandono se concrete |

## 5. Situación de datos y diseño adaptado

### 5.1 Restricción principal

El acceso formal a los datos institucionales de la UPB **está pendiente** y el proceso interno se ha
vuelto muy difícil. Por recomendación de la asesora, mientras se negocia un **ajuste de alcance** con la
universidad, el proyecto avanza con **datasets abiertos** y **datos sintéticos**.

### 5.2 Diseño de dos estudios (marco unificador)

Los experimentos A y B se enmarcan como **dos estudios complementarios bajo el modelo de deserción de
Bean & Metzner (1985)**. `[NEEDS CLARIFICATION: validar este encuadre con la asesora]`

| | **Experimento A** | **Experimento B** |
|---|---|---|
| Fuente | UCI — *Predict Students' Dropout and Academic Success* (Realinho et al., 2022; Portugal) | PUCP — *Dropout intentions data* (Herrera et al., 2025; Perú) |
| Archivo | `data.csv` (separador `;`) | `Dropout_intentions_data_2.xlsx` (hoja `clean_data`) |
| Tamaño | 4 424 registros × 37 columnas | 768 registros × 88 columnas |
| Target | `Target`: Graduate 2 209 · Dropout 1 421 · Enrolled 794 | `desercion`: **intención** de abandono, escala 1–7 (591 respuestas, 177 nulos) |
| Variables psicosociales | No tiene | Sí: factores protectores (habilidades sociales, soporte social, planear, metas) y orientación al futuro (commitment, exploration, expectance, internal control, value, hopes, fears), a nivel ítem y escala |
| Pregunta | ¿Qué tan bien se predice la deserción **real observada** con variables académicas, demográficas y socioeconómicas? | ¿Cuánto **aporta incrementalmente** el bloque psicosocial a la predicción de la **intención** de deserción? |
| Diseño | Clasificador supervisado | Línea base vs. línea base + bloque psicosocial (mismo protocolo) |
| Aporta a la tesis | Capacidad predictiva sobre el fenómeno real | Valor diferencial de lo psicosocial (aporte central) |

**Decisiones abiertas de target**
- Exp. A: tratamiento de la clase `Enrolled` (¿excluir, agrupar con no-desertores, multiclase?).
  `[NEEDS CLARIFICATION]`
- Exp. B: umbral de binarización de `desercion` (1–7) o tratamiento ordinal, y manejo de los 177 nulos
  en el target. `[NEEDS CLARIFICATION]`

### 5.3 Track institucional UPB (cuando se apruebe el acceso)

- Población: Escuela de Ingenierías.
- Fuentes: Banner (académico), ADVISER 2016 (psicosocial, al ingreso), Encuesta de Competencias Genéricas,
  datos demográficos. Diccionario NRC controlado por Registro Universitario (no accesible para Desarrollo
  Estudiantil).
- Diseño de target acordado: una fila por estudiante-semestre; reintegrados = no desertores; solo
  estudiantes con ADVISER al ingreso (ver constitución, AI behavior #3).
- Artefactos ya producidos: mapa de ~257 variables en 18 tablas relacionales, diagrama entidad-relación,
  documento de reglas de negocio, datos sintéticos limpio/sucio calibrados con SPADIES-MEN 2024
  (D(t) = 0.2315·(1 − e^(−0.365·t))).
- Selección de cohorte (p. ej. 2020–2025) y tratamiento de la cohorte de ingreso en pandemia.
  `[NEEDS CLARIFICATION]`

## 6. Requerimientos

### 6.1 Funcionales

- **RF-01** Entendimiento de negocio y de datos documentado por experimento (CRISP-DM fases 1–2).
- **RF-02** EDA univariado, bivariado y multivariado por experimento.
- **RF-03** Pipeline de preparación modular (limpieza estructural → reglas de negocio → ingeniería de
  variables) configurable por archivo, reutilizable para los datos reales.
- **RF-04** Entrenamiento de modelos candidatos (Random Forest, XGBoost, CatBoost, más línea base) con
  validación cruzada.
- **RF-05** Comparación línea base vs. línea base + psicosocial bajo el mismo protocolo (Exp. B y track
  institucional).
- **RF-06** Explicaciones globales e individuales con SHAP (LIME complementario) orientadas a usuarios no
  técnicos.
- **RF-07** Demo en Streamlit como parte del entregable.
- **RF-08** Informe final según la plantilla de la maestría.

### 6.2 No funcionales

- **RNF-01** Reproducibilidad total con `uv` (constitución, Technological stack #1 y Executable cmds).
- **RNF-02** Calidad de código con Ruff, mypy, pre-commit y pytest (constitución, Code & Git #1).
- **RNF-03** Trazabilidad: cada cambio de contenido pasa por Issue → rama → PR (constitución, Code & Git #3–#7).
- **RNF-04** Sin fuga de información; particiones y validación coherentes con el diseño (constitución, AI behavior #2).
- **RNF-05** Privacidad: Ley 1581/2012, seudonimización, sin datos personales en git (constitución, AI behavior #7 y Code & Git #9).
- **RNF-06** Ejecutable en el hardware local de referencia.

## 7. Criterios de éxito

- **CE-01** Métricas reportadas: AUC, precisión, **recall (prioritaria)**, F1.
- **CE-02** Cuantificación del aporte diferencial del bloque psicosocial (Δ de métricas entre modelos),
  con una prueba que permita afirmar si la diferencia es significativa. `[NEEDS CLARIFICATION: prueba estadística]`
- **CE-03** Explicaciones SHAP interpretables por un equipo de bienestar.
- **CE-04** Pipeline ejecutable de punta a punta sobre el dataset sintético sucio, resolviendo los 53
  problemas catalogados.

## 8. Fuera de alcance (por ahora)

- Despliegue productivo en infraestructura de la UPB.
- Integración en tiempo real con ADVISER o Banner.
- Comunicación directa de probabilidades de riesgo a estudiantes.

## 9. Riesgos

| Riesgo | Mitigación |
|---|---|
| El acceso a datos reales no se aprueba | Diseño de dos estudios con datasets abiertos; ajuste de alcance negociado por la asesora |
| Intención de deserción (B) ≠ deserción real (A) | Explicitar la diferencia de constructos en el marco de Bean & Metzner |
| Desbalance de clases | Métricas centradas en recall; remuestreo solo dentro de folds (propuesta P-01 de la constitución, Governance) |
| Caja negra de alertas ADVISER | Abordar explícitamente la tensión con XAI en la tesis |

## 10. Preguntas abiertas (resumen)

1. Validación del encuadre de dos estudios con Bean & Metzner (asesora).
2. Tratamiento de `Enrolled` en Exp. A.
3. Binarización / tratamiento ordinal del target de Exp. B y nulos.
4. Prueba estadística para el aporte diferencial.
5. Cohorte y tratamiento de la pandemia (track institucional).
6. Resultado de la negociación de alcance con la universidad.
7. ¿"Momento óptimo de intervención" como objetivo explícito del modelo?

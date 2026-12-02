# Resultados sin ejecutar

Exportaciones en Markdown de los notebooks de resultados, con sus salidas y sin el código. Cada una
dice al principio de qué notebook sale y cuándo se ejecutó. Las salidas con datos de estudiantes
individuales se omiten.

## Experimento A (UCI): abandono académico temprano en el segundo semestre

| Notebook | Pregunta | Resultados |
| --- | --- | --- |
| [5.1](../../notebooks/5-models/experimento_a_uci/5_1_seleccion_modelos.ipynb) | ¿Qué configuración gana en la validación cruzada? | [5.1](5_1_seleccion_modelos.md) |
| [5.2](../../notebooks/5-models/experimento_a_uci/5_2_evaluacion_final.ipynb) | ¿Se sostiene el modelo elegido en el conjunto de prueba? | [5.2](5_2_evaluacion_final.md) |
| [5.3](../../notebooks/5-models/experimento_a_uci/5_3_comparacion_ampliada.ipynb) | ¿Otro algoritmo, el balanceo o un stacking mejoran al elegido? | [5.3](5_3_comparacion_ampliada.md) |
| [5.4](../../notebooks/5-models/experimento_a_uci/5_4_evaluacion_finalistas.ipynb) | ¿Cómo rinden los 13 candidatos en el conjunto de prueba? | [5.4](5_4_evaluacion_finalistas.md) |
| [5.5](../../notebooks/5-models/experimento_a_uci/5_5_significancia_finalistas.ipynb) | ¿Hay diferencia real entre los cinco finalistas? | [5.5](5_5_significancia_finalistas.md) |
| [5.6](../../notebooks/5-models/experimento_a_uci/5_6_sensibilidad.ipynb) | ¿Cuánto pesan los empates de la regla de aprobación en la comparación con el modelo? | [5.6](5_6_sensibilidad.md) |
| [5.7](../../notebooks/5-models/experimento_a_uci/5_7_sensibilidad_balanceo.ipynb) | ¿Cambia algo si SMOTENC crea más desertores (0,50 frente a 0,25)? | [5.7](5_7_sensibilidad_balanceo.md) |
| [5.8](../../notebooks/5-models/experimento_a_uci/5_8_verificacion_orden_directora.ipynb) | ¿Cambia algo con el orden de la directora (escalar → SMOTENC → dummies → modelo)? | [5.8](5_8_verificacion_orden_directora.md) |
| [6.1](../../notebooks/6-interpretation/experimento_a_uci/6_1_interpretacion.ipynb) | ¿Qué aprendió el modelo (SHAP) y rinde igual con hombres y mujeres? | [6.1](6_1_interpretacion.md) |
| [8.1](../../notebooks/8-reports/experimento_a_uci/8_1_figuras_informe.ipynb) | Figuras F1 a F9 y F13 del informe final | [8.1](8_1_figuras_informe.md) |

## Experimento B (PUCP): intención de desertar, notas y variables psicosociales

| Notebook | Pregunta | Resultados |
| --- | --- | --- |
| [3.1 B](../../notebooks/3-analysis/experimento_b_pucp/3_1_notas_y_psicosociales.ipynb) | ¿A cuántos estudiantes con intención alta de desertar no los ven las notas? | [3.1 B](3_1_notas_y_psicosociales.md) |
| [3.2 B](../../notebooks/3-analysis/experimento_b_pucp/3_2_validez_incremental.ipynb) | ¿Cuánta información agregan las variables psicosociales a las notas? | [3.2 B](3_2_validez_incremental.md) |

Las decisiones del Experimento B están en [`docs/decisiones_diseno_experimento_b.md`](../decisiones_diseno_experimento_b.md).

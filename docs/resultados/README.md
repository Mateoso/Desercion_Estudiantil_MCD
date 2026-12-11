# Resultados sin ejecutar

Exportaciones en Markdown de los notebooks de resultados, con sus salidas y sin el código. Cada una
dice al principio de qué notebook sale y cuándo se ejecutó. Las salidas con datos de estudiantes
individuales se omiten.

## Experimento B (PUCP): intención de desertar, notas y variables psicosociales

| Notebook | Pregunta | Resultados |
| --- | --- | --- |
| [3.3 B](../../notebooks/3-analysis/experimento_b_pucp/3_3_seleccion_factores.ipynb) (análisis principal) | ¿Qué variables se asocian con la intención alta de desertar y aportan las psicosociales algo más allá de las notas? | [3.3 B](3_3_seleccion_factores.md) |
| [3.1 B](../../notebooks/3-analysis/experimento_b_pucp/3_1_notas_y_psicosociales.ipynb) (robustez) | ¿A cuántos estudiantes con intención alta de desertar no los ven las notas? | [3.1 B](3_1_notas_y_psicosociales.md) |
| [3.2 B](../../notebooks/3-analysis/experimento_b_pucp/3_2_validez_incremental.ipynb) (robustez) | ¿Cuánta información agregan las variables psicosociales a las notas? | [3.2 B](3_2_validez_incremental.md) |

Las decisiones del Experimento B están en [`docs/decisiones_diseno_experimento_b.md`](../decisiones_diseno_experimento_b.md).

## Datos UCI: análisis univariable, bivariable y multivariable con la variable objetivo original

| Notebook | Pregunta | Resultados |
| --- | --- | --- |
| [3.1](../../notebooks/3-analysis/uci/3_1_analisis_univariable.ipynb) | ¿Cómo se distribuye cada variable? | [3.1](3_1_analisis_univariable.md) |
| [3.2](../../notebooks/3-analysis/uci/3_2_analisis_bivariable.ipynb) | ¿Qué variables se relacionan con la variable objetivo original? | [3.2](3_2_analisis_bivariable.md) |
| [3.3](../../notebooks/3-analysis/uci/3_3_analisis_multivariable.ipynb) | ¿Qué relaciones se mantienen al combinar variables? | [3.3](3_3_analisis_multivariable.md) |

## Experimento C (UCI): deserción con la variable objetivo original

| Notebook | Pregunta | Resultados |
| --- | --- | --- |
| [c_1](../../notebooks/5-models/experimento_c_uci/c_1_clasificacion_target_original.ipynb) | ¿Qué modelo clasifica mejor con la variable objetivo original? | [c_1](c_1_clasificacion_target_original.md) |
| [c_2](../../notebooks/7-deploy/experimento_c_uci/c_2_despliegue.ipynb) | ¿Cómo rinde el modelo con los 842 reservados y cupos de atención del 10, 20 y 30 %? | [c_2](c_2_despliegue.md) |
| [c_3](../../notebooks/8-reports/experimento_c_uci/c_3_figuras_informe.ipynb) | ¿Cómo se ven los resultados del Experimento C en las figuras del informe? | [c_3](c_3_figuras_informe.md) |
| [c_4](../../notebooks/5-models/experimento_c_uci/c_4_regla_referencia.ipynb) | ¿Cuánto mejor que una regla simple, sin entrenamiento, es el modelo elegido? | [c_4](c_4_regla_referencia.md) |

Las decisiones del Experimento C están en [`docs/decisiones_diseno_experimento_c.md`](../decisiones_diseno_experimento_c.md).

## Experimento A (archivado)

Las exportaciones del Experimento A (5.1 a 5.8, 6.1 y 8.1) están en la etiqueta
[`respaldo-antes-de-limpieza`](https://github.com/Mateoso/Desercion_Estudiantil_MCD/tree/respaldo-antes-de-limpieza/docs/resultados).

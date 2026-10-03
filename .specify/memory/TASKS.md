# TASKS — Tareas abiertas

> **Fecha:** 2026-10-03 · **Basado en:** [`PLAN.md`](./PLAN.md)
> Este archivo contiene **solo tareas abiertas**. Al cerrar una tarea, **moverla** a
> [`CHANGELOG.md`](./CHANGELOG.md) con fecha y referencia de Issue/PR (constitución, AI behavior #20).

**Formato:** `- [ ] T-<WI>.<n> [P] Descripción — Issue: #—`
- `[P]` = puede ejecutarse en paralelo con otras tareas del mismo WI.
- `⚑` = requiere decisión o aprobación de la asesora.
- **Arranque obligatorio de toda tarea (constitución, Code & Git #4):** Issue creado desde la pestaña Issues →
  `git checkout main && git pull` → rama fresca auto-vinculada → recién entonces se empieza a trabajar.
- **Definición de "hecho" para tareas de código:** doble pasada limpia de
  `uv run pre-commit run --all-files`, pruebas en verde, PR con plantilla completa y auditoría contra el
  enunciado de la tarea.

---

## WI-19 — Adopción de SDD 🔄
- [ ] T-19.2 Crear Issue "docs: adopción de SDD", rama fresca desde `main` actualizado y PR con `.specify/memory/` (revisión de la asesora) — Issue: #—
- [ ] T-19.3 Verificar los `[VERIFICAR]` de la constitución contra el repositorio real: versión de Python (`pyproject.toml` / `.python-version`), reglas de Ruff y configuración de mypy (`pyproject.toml`), lista completa de hooks (`.pre-commit-config.yaml`) y reglas de `/data` (`.gitignore`). Actualizar la constitución como enmienda PATCH (Governance #3). Incluye los `[VERIFICAR]` de *Executable cmds* (flags `--config`, workflow de CI, `jupyter lab`) y de *Project structure* (árbol real, convención de notebooks, ubicación de configs), y la existencia de `CLAUDE.md` — Issue: #—
- [ ] T-19.4 ⚑ Decidir qué propuestas de la constitución, Governance (P-01 a P-05) se ratifican — Issue: #—
- [ ] T-19.5 Crear Issues en GitHub para las tareas de este archivo y completar los números `#—` — Issue: #—
- [ ] T-19.6 Completar en `CHANGELOG.md` las fechas de cierre y números de Issue/PR marcados "por confirmar", a partir del historial de GitHub — Issue: #—

## WI-06 — Exp. A: Documento metodológico CRISP-DM 🔄
- [ ] T-06.1 Redactar sección Business Understanding (objetivo, criterios de éxito, contexto del dataset UCI) — Issue: #—
- [ ] T-06.2 [P] Redactar sección Data Understanding (calidad, distribución del target, hallazgos del EDA) — Issue: #—
- [ ] T-06.3 [P] Redactar sección Data Preparation (decisiones derivadas del EDA y de la propuesta de FE) — Issue: #—
- [ ] T-06.4 Alinear la estructura con la plantilla de informe final — Issue: #—
- [ ] T-06.5 ⚑ Revisión de la asesora — Issue: #—

## WI-07 — Exp. A: Propuesta de ingeniería de variables 👀
- [ ] T-07.1 ⚑ Recibir retroalimentación de la asesora sobre EDA (punto 3) y propuesta de FE (punto 4) — Issue: #—
- [ ] T-07.2 Incorporar ajustes y cerrar el PR — Issue: #—

## WI-08 — Exp. A: Preparación, modelado, evaluación y XAI ⏳
- [ ] T-08.1 ⚑ Decidir tratamiento de la clase `Enrolled` (excluir / agrupar / multiclase) y documentar alternativas descartadas — Issue: #—
- [ ] T-08.2 Definir esquema de partición y validación cruzada estratificada; verificar ausencia de leakage (p. ej. variables de 2.º semestre si el objetivo es alerta temprana) — Issue: #—
- [ ] T-08.3 Notebook de modelo línea base — Issue: #—
- [ ] T-08.4 Notebook de selección de modelo (RF, XGBoost, CatBoost) con recall como métrica prioritaria — Issue: #—
- [ ] T-08.5 Notebook de interpretación con SHAP (global e individual) — Issue: #—
- [ ] T-08.6 Reporte de resultados del Exp. A — Issue: #—

## WI-09 — Exp. B: Entendimiento de variables y datos 🔄
- [ ] T-09.1 Leer metodología e instrumentos de Herrera et al. (2025) — Issue: #—
- [ ] T-09.2 [P] Construir diccionario de variables (sociodemográficas, `fp_*`, `fo_*`, escalas agregadas, `tutoria`) — Issue: #—
- [ ] T-09.3 [P] Mapear ítems a escalas y verificar cómo se calcularon las escalas agregadas — Issue: #—
- [ ] T-09.4 ⚑ Decidir el target: umbral de binarización de `desercion` (1–7) o enfoque ordinal; manejo de los 177 nulos — Issue: #—
- [ ] T-09.5 ⚑ Definir la composición de los bloques "línea base" y "psicosocial" — Issue: #—

## WI-10 — Exp. B: EDA ⏳
- [ ] T-10.1 Notebook de carga y validación estructural — Issue: #—
- [ ] T-10.2 Análisis univariado — Issue: #—
- [ ] T-10.3 Análisis bivariado contra el target — Issue: #—
- [ ] T-10.4 Análisis multivariado (correlaciones ítem/escala, multicolinealidad) — Issue: #—
- [ ] T-10.5 Diagnóstico de nulos y patrón de faltantes — Issue: #—

## WI-11 — Exp. B: Preparación y modelos ⏳
- [ ] T-11.1 Pipeline de preparación para B reutilizando WI-14 vía archivo de configuración — Issue: #—
- [ ] T-11.2 Entrenar modelos con bloque línea base — Issue: #—
- [ ] T-11.3 Entrenar modelos con bloque línea base + psicosocial (mismo protocolo, mismas particiones y semillas) — Issue: #—

## WI-12 — Exp. B: Evaluación diferencial y XAI ⏳
- [ ] T-12.1 ⚑ Definir prueba estadística para comparar modelos — Issue: #—
- [ ] T-12.2 Reporte comparativo de métricas (AUC, precisión, recall, F1) y Δ entre bloques — Issue: #—
- [ ] T-12.3 Explicaciones SHAP del aporte psicosocial — Issue: #—

## WI-13 — Marco narrativo de dos estudios ⏳
- [ ] T-13.1 ⚑ Discutir con la asesora el encuadre bajo Bean & Metzner (1985) — Issue: #—
- [ ] T-13.2 Redactar el marco: mapeo de variables de A y B a las dimensiones del modelo — Issue: #—
- [ ] T-13.3 Explicitar la diferencia de constructos (deserción real vs. intención) y sus implicaciones — Issue: #—

## WI-14 — Pipeline modular reutilizable ⏳
- [ ] T-14.1 Diseñar el archivo de configuración de mapeos de columnas — Issue: #—
- [ ] T-14.2 Módulo de limpieza estructural + pruebas — Issue: #—
- [ ] T-14.3 Módulo de validación de reglas de negocio + pruebas — Issue: #—
- [ ] T-14.4 Módulo de ingeniería de variables + pruebas — Issue: #—
- [ ] T-14.5 Validar el pipeline contra el dataset sintético sucio (53 problemas catalogados) — Issue: #—
- [ ] T-14.6 Retomar o descartar formalmente los Pasos 1–3 de notebooks sobre el sintético sucio — Issue: #—

## WI-15 — Track institucional UPB ⛔
- [ ] T-15.1 ⚑ Decidir cohorte (p. ej. 2020–2025) y tratamiento de la cohorte de ingreso en pandemia — Issue: #—
- [ ] T-15.2 Proceso de seudonimización conforme a Ley 1581/2012 — Issue: #—
- [ ] T-15.3 Integración de fuentes por ID institucional (Banner, ADVISER, Competencias Genéricas) — Issue: #—
- [ ] T-15.4 Construcción del panel estudiante-semestre con particiones temporales y CV agrupada por estudiante — Issue: #—

## WI-16 — Ajuste de alcance y acceso a datos 🔄
- [ ] T-16.1 ⚑ Seguimiento a la negociación de alcance liderada por la asesora — Issue: —
- [ ] T-16.2 Formalizar por escrito el alcance ajustado y actualizar `SPEC.md` — Issue: #—

## WI-17 — Demo Streamlit ⏳
- [ ] T-17.1 Definir qué modelo(s) se exponen y para qué usuario — Issue: #—
- [ ] T-17.2 Implementar la demo con vista de explicaciones SHAP — Issue: #—

## WI-18 — Informe final ⏳
- [ ] T-18.1 Estructurar el informe según la plantilla de la maestría — Issue: #—
- [ ] T-18.2 Integrar resultados de A, B y marco narrativo — Issue: #—

## Por confirmar (estado desconocido)
- [ ] T-01.x Verificar si se resolvieron los 7 pendientes críticos del anteproyecto (cita Juárez-Santiago et al. 2026, Abraham et al. 2019 *forthcoming*, numeración 5.1.1 duplicada, rótulo Tabla 4, presupuesto 6.5, redundancia CRISP-DM, OE1/OE4 truncados). Si ya se resolvieron, mover a `CHANGELOG.md` bajo WI-01.
- [ ] T-00.x ¿Se mantiene "momento óptimo de intervención" como objetivo explícito del modelo? Si sí, crear WI nuevo.

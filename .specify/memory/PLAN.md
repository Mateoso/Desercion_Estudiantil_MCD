# PLAN — Work Items

> **Fecha:** 2026-10-03 · **Basado en:** [`SPEC.md`](./SPEC.md) v1.0.0 · [`constitution.md`](./constitution.md) v1.2.0
> Las tareas abiertas de cada WI están en [`TASKS.md`](./TASKS.md); los WI cerrados, en [`CHANGELOG.md`](./CHANGELOG.md).

**Estados:** ✅ Cerrado · 🔄 En curso · 👀 En revisión (asesora) · ⏳ Pendiente · ⛔ Bloqueado
**GitFlow:** `main` = directo a main (setup/herramientas) · `PR` = Issue → rama fresca → PR (constitución, Code & Git #3–#4)

---

## 1. Chequeo de conformidad con la constitución

| Principio | Cómo lo cumple el plan |
|---|---|
| Technological stack / Executable cmds | WI-04 cerrado; todo WI de código corre con `uv run` y los comandos canónicos |
| Code & Git #1, #7 | Todo WI de código incluye tareas de pruebas y doble pasada de pre-commit |
| Code & Git #3–#6 | Cada WI declara su modo (`main` / `PR`); todo `PR` parte de rama fresca (#4) |
| AI behavior #2–#4, #8 | Los WI de modelado incluyen tareas explícitas de anti-leakage y comparación diferencial |
| AI behavior #7 | WI-15 no inicia sin aprobación formal de acceso |
| Project structure #4 | WI-14 define el pipeline modular reutilizado por WI-08, WI-11 y WI-15 |

## 2. Resumen de Work Items

| WI | Nombre | OE / Fase CRISP-DM | Estado | GitFlow | Depende de |
|---|---|---|---|---|---|
| WI-01 | Formulación del anteproyecto | — | ✅ | — | — |
| WI-02 | Entendimiento institucional UPB (variables, ER, reglas de negocio) | OE1 · BU+DU | ✅ | — | WI-01 |
| WI-03 | Datos sintéticos (limpio y sucio) | OE1–OE2 | ✅ | — | WI-02 |
| WI-04 | Repositorio y entorno de desarrollo | Transversal | ✅ | `main` | — |
| WI-05 | Exp. A — Entendimiento y EDA | OE1 · BU+DU | ✅ | `PR` | WI-04 |
| WI-06 | Exp. A — Documento metodológico CRISP-DM (BU, DU, DP) | OE1–OE2 | 🔄 | `PR` | WI-05 |
| WI-07 | Exp. A — Propuesta de ingeniería de variables | OE2 · DP | 👀 | `PR` | WI-05 |
| WI-08 | Exp. A — Preparación, modelado, evaluación y XAI | OE2–OE4 | ⏳ | `PR` | WI-07, WI-14 |
| WI-09 | Exp. B — Entendimiento de variables y datos | OE1 · BU+DU | 🔄 | `PR` | WI-04 |
| WI-10 | Exp. B — EDA | OE1 · DU | ⏳ | `PR` | WI-09 |
| WI-11 | Exp. B — Preparación y modelos línea base vs. +psicosocial | OE2–OE3 | ⏳ | `PR` | WI-10, WI-14 |
| WI-12 | Exp. B — Evaluación diferencial y XAI | OE3–OE4 | ⏳ | `PR` | WI-11 |
| WI-13 | Marco narrativo de dos estudios (Bean & Metzner) | Transversal | ⏳ | `PR` (docs) | WI-05, WI-09 |
| WI-14 | Pipeline modular reutilizable de preparación | OE2 · DP | ⏳ | `PR` | WI-03, WI-04 |
| WI-15 | Track institucional UPB con datos reales | OE1–OE4 | ⛔ | `PR` | WI-14, WI-16 |
| WI-16 | Ajuste de alcance y acceso a datos con la universidad | Gestión | 🔄 | — | — |
| WI-17 | Demo Streamlit | OE4 · Deployment | ⏳ | `PR` | WI-08 y/o WI-12 |
| WI-18 | Informe final de tesis | OE1–OE4 | ⏳ | `PR` (docs) | WI-06, WI-12, WI-13 |
| WI-19 | Adopción de SDD (`.specify/memory`) | Transversal | 🔄 | `PR` | — |

> **Regla transversal (constitución, Code & Git #4):** todo WI con modo `PR` arranca con el checklist de rama
> fresca — Issue creado, `main` actualizado y rama nueva auto-vinculada — **antes** de tocar archivos.

## 3. Grafo de dependencias

```mermaid
graph LR
  WI01[WI-01 Anteproyecto] --> WI02[WI-02 Entend. UPB]
  WI02 --> WI03[WI-03 Sintéticos]
  WI04[WI-04 Repo/entorno] --> WI05[WI-05 A: EDA]
  WI04 --> WI09[WI-09 B: Entend.]
  WI05 --> WI06[WI-06 A: Doc CRISP-DM]
  WI05 --> WI07[WI-07 A: Propuesta FE]
  WI03 --> WI14[WI-14 Pipeline modular]
  WI04 --> WI14
  WI07 --> WI08[WI-08 A: Modelado]
  WI14 --> WI08
  WI09 --> WI10[WI-10 B: EDA]
  WI10 --> WI11[WI-11 B: Modelos]
  WI14 --> WI11
  WI11 --> WI12[WI-12 B: Eval. diferencial]
  WI05 --> WI13[WI-13 Marco 2 estudios]
  WI09 --> WI13
  WI16[WI-16 Alcance/acceso] --> WI15[WI-15 Track UPB]
  WI14 --> WI15
  WI08 --> WI17[WI-17 Streamlit]
  WI12 --> WI17
  WI06 --> WI18[WI-18 Informe final]
  WI12 --> WI18
  WI13 --> WI18
```

## 4. Detalle de Work Items abiertos

### WI-06 — Exp. A: Documento metodológico CRISP-DM 🔄
- **Objetivo:** formalizar el EDA de A en un documento que cubra solo Business Understanding, Data
  Understanding y Data Preparation.
- **Entregable:** documento Markdown en `docs/` (convertible a Word).
- **Criterio de cierre:** documento revisado por la asesora y alineado con la estructura del informe final.

### WI-07 — Exp. A: Propuesta de ingeniería de variables 👀
- **Objetivo:** proponer transformaciones y variables derivadas a partir del EDA (punto 4).
- **Estado:** en revisión por la asesora junto con el EDA (punto 3).
- **Criterio de cierre:** aprobación o ajustes incorporados.

### WI-08 — Exp. A: Preparación, modelado, evaluación y XAI ⏳
- **Objetivo:** recorrer los pasos restantes del POC (línea base → selección de modelo → interpretación).
- **Decisión previa requerida:** tratamiento de `Enrolled` (SPEC §5.2).
- **Criterio de cierre:** modelo seleccionado con métricas (recall prioritaria) y explicaciones SHAP
  documentadas en notebook y PR.

### WI-09 — Exp. B: Entendimiento de variables y datos 🔄
- **Objetivo:** comprender el instrumento (factores protectores, orientación al futuro), las variables
  sociodemográficas y el target de intención **antes** de cualquier notebook.
- **Insumo:** Herrera et al. (2025), *Frontiers in Education*, 9:1476426.
- **Criterio de cierre:** diccionario de variables de B y decisión documentada sobre el target.

### WI-10 — Exp. B: EDA ⏳
- **Objetivo:** EDA univariado, bivariado y multivariado de B con el mismo estándar de A.
- **Foco particular:** nulos (8 915 celdas vacías en total; 177 en el target), coherencia entre ítems y
  escalas agregadas (evitar duplicar información ítem + escala en el modelo).

### WI-11 — Exp. B: Preparación y modelos ⏳
- **Objetivo:** construir los dos bloques de variables (línea base sociodemográfica/académica vs.
  línea base + psicosocial) y entrenar candidatos bajo el mismo protocolo.

### WI-12 — Exp. B: Evaluación diferencial y XAI ⏳
- **Objetivo:** cuantificar Δ de métricas entre bloques y explicar el aporte psicosocial con SHAP.
- **Decisión previa requerida:** prueba estadística para el aporte diferencial (SPEC CE-02).

### WI-13 — Marco narrativo de dos estudios ⏳
- **Objetivo:** articular A y B como dos estudios bajo Bean & Metzner (1985).
- **Pendiente:** discutirlo con la asesora.

### WI-14 — Pipeline modular reutilizable ⏳
- **Objetivo:** módulos de limpieza estructural, reglas de negocio e ingeniería de variables, con archivo
  de configuración de mapeos de columnas (constitución, Project structure #4).
- **Banco de prueba:** dataset sintético sucio (53 problemas catalogados).
- **Nota:** la ejecución de los Pasos 1–3 de notebooks sobre el sintético sucio quedó en pausa al priorizar
  los datasets abiertos; retomar aquí.

### WI-15 — Track institucional UPB ⛔
- **Bloqueado por:** aprobación formal de acceso (WI-16).
- **Decisión previa requerida:** cohorte y tratamiento de la cohorte de pandemia.

### WI-16 — Ajuste de alcance y acceso a datos 🔄
- **Responsable principal:** asesora (negociación con la universidad).
- **Criterio de cierre:** alcance ajustado formalizado por escrito.

### WI-17 — Demo Streamlit ⏳
- **Objetivo:** demo del modelo y sus explicaciones orientada a equipos de bienestar.

### WI-18 — Informe final ⏳
- **Insumo:** `PLANTILLA_INFORME_FINAL - Maestría Ciencia de Datos`.

### WI-19 — Adopción de SDD 🔄
- **Objetivo:** crear y mantener los artefactos de `.specify/memory/`.
- **Modo:** Issue → rama fresca → PR (constitución, Code & Git #3).
- **Estructura:** centralizada en `.specify/memory/` (decisión tomada, constitución, Project structure #8).
- **Criterio de cierre:** artefactos fusionados a `main` vía PR, `[VERIFICAR]` de la constitución resueltos
  y fechas/Issues del CHANGELOG completados.

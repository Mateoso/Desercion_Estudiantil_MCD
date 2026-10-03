# CHANGELOG — Work Items y tareas cerradas

> Registro de control de cambios. Las tareas llegan aquí **migradas desde [`TASKS.md`](./TASKS.md)** al
> cerrarse (constitución, AI behavior #20). Entradas más recientes arriba.
>
> **Formato de entrada:**
> `- [x] T-<WI>.<n> Descripción — cerrada: AAAA-MM-DD — Issue/PR: #— — Nota (opcional)`
>
> **Nota de migración inicial (2026-10-03):** las entradas siguientes se reconstruyeron a partir del
> historial de trabajo previo a la adopción de SDD. Las fechas y números de Issue/PR exactos no estaban
> registrados; completarlos desde el historial de GitHub donde aplique (`por confirmar`).

---

## [Sin publicar]

### WI-19 — Adopción de SDD
- [x] T-19.1 Decidir modo GitFlow para los artefactos SDD — cerrada: 2026-10-03 — Issue/PR: n/a — Decisión: Issue → rama fresca → PR; nunca directo a `main`. Se agrega la regla de rama fresca (constitución, Code & Git #4)
- [x] T-19.0 Decidir estructura de artefactos SDD — cerrada: 2026-10-03 — Issue/PR: n/a — Decisión: centralizados en `.specify/memory/` (constitución, Project structure #8); alternativa descartada: `specs/<NNN-feature>/` de Spec Kit

---

## WI-05 — Exp. A: Entendimiento y EDA ✅
**Cerrado:** por confirmar (≤ 2026-10-02) · **Modo:** PR fusionado a `main`
- [x] T-05.1 Business Understanding del dataset UCI (Portugal) — Issue/PR: por confirmar
- [x] T-05.2 Data Understanding: estructura, tipos y calidad (4 424 × 37; target Graduate/Dropout/Enrolled) — Issue/PR: por confirmar
- [x] T-05.3 Análisis univariado — Issue/PR: por confirmar
- [x] T-05.4 Análisis bivariado — Issue/PR: por confirmar
- [x] T-05.5 Análisis multivariado — Issue/PR: por confirmar
- [x] T-05.6 Merge a `main` — Issue/PR: por confirmar

## WI-04 — Repositorio y entorno de desarrollo ✅
**Cerrado:** por confirmar (septiembre 2026) · **Modo:** directo a `main` (regla Code & Git #3)
- [x] T-04.1 Crear repositorio privado `Mateoso/Desercion_Estudiantil_MCD` desde `JoseRZapata/template-data-science-container`
- [x] T-04.2 Configurar entorno con `uv` (dependencias y lock file)
- [x] T-04.3 Configurar pre-commit con Ruff, mypy y commitizen
- [x] T-04.4 Configurar CI/CD (pre-commit + pruebas) como requisito de merge
- [x] T-04.5 Definir plantilla de PR y flujo de Issues → rama auto-vinculada
- [x] T-04.6 Acordar regla de alcance de GitFlow (setup a `main`; contenido vía PR desde el primer notebook real)
- [x] T-04.7 Entorno local WSL2 + Ubuntu + VS Code + integración de Claude Code

## WI-03 — Datos sintéticos ✅
**Cerrado:** por confirmar (≤ 2026-09-10)
- [x] T-03.1 Dataset sintético limpio (100 registros) calibrado con SPADIES-MEN 2024, D(t) = 0.2315·(1 − e^(−0.365·t))
- [x] T-03.2 Dataset sintético sucio (100 registros) con 53 problemas de calidad en todas las tablas
- [x] T-03.3 Catálogo de problemas por tipo, sin revelar ubicación exacta de filas

## WI-02 — Entendimiento institucional UPB ✅
**Cerrado:** por confirmar (≤ 2026-09-10)
- [x] T-02.1 Mapa de ~257 variables en 18 tablas relacionales (`Mapa_Variables_Deserción_UPB.xlsx`)
- [x] T-02.2 Diagrama entidad-relación (PDF/SVG con Graphviz)
- [x] T-02.3 Documento de reglas de negocio (`Reglas_de_Negocio_Desercion_UPB.md`) con convención ✅/🔶/🟡, actualizado con respuestas confirmadas de Juan Carlos Ramírez e implicaciones para la tesis
- [x] T-02.4 Diseño del target acordado con la asesora (estudiante-semestre; reintegrados = no desertores; solo con ADVISER al ingreso)
- [x] T-02.5 Borrador de reporte metodológico, incluida la sección 6.3 "Diseño temporal y construcción del target"
- [x] T-02.6 Identificación de la Encuesta de Competencias Genéricas como fuente adicional

## WI-01 — Formulación del anteproyecto ✅
**Cerrado:** por confirmar
- [x] T-01.1 Árbol de problemas, planteamiento, causas y evidencias
- [x] T-01.2 Objetivos general y específicos mapeados a CRISP-DM (reformulados sin comprometer algoritmo prematuramente)
- [x] T-01.3 Marco conceptual (ciencia de datos → ML → XAI → CRISP-DM → deserción → variables psicosociales)
- [x] T-01.4 Estado del arte con seis estudios comparativos y cuatro limitaciones documentadas
- [x] T-01.5 Arquitectura técnica de punta a punta (ingesta, seudonimización, FE, modelado, SHAP/LIME, tablero)
- [x] T-01.6 Sección de gobernanza de datos (Finalidad/Alcance/Responsables/Custodia) bajo Ley 1581/2012
- [x] T-01.7 Presupuesto, cronograma y documentación legal (borrador de acuerdo de confidencialidad)
- [x] T-01.8 Bibliografía verificada contra PDFs originales
- [x] T-01.9 Decisión de diseño: dos experimentos de prueba de concepto con datasets abiertos (A: UCI; B: PUCP) mientras se aprueba el acceso institucional

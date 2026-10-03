# Project Constitution — Deserción Estudiantil MCD

Principios rectores de `Mateoso/Desercion_Estudiantil_MCD` (tesis de Maestría en Ciencia de Datos, UPB)
bajo un flujo *spec-driven*: las especificaciones y los planes se escriben antes de implementar, y este
documento es la referencia fija que no pueden contradecir. Si un `SPEC.md`, `PLAN.md` o `TASKS.md` choca
con una regla de aquí, **primero se enmienda la regla** (ver Governance); nunca se la ignora en silencio.

**Convenciones de este documento**

- `[VERIFICAR]` → el principio está acordado, pero el valor concreto (versión, ruta, regla de
  configuración) debe confirmarse contra el repositorio real. Ver T-19.3.
- `†` → principio **incorporado en v1.2.0** a partir del referente de otro repositorio de la tesis,
  adaptado a este proyecto. Entra en vigor cuando el PR de esta enmienda sea aprobado.
- Las referencias cruzadas usan el nombre de la sección y el número: p. ej. *Code & Git #4*.

---

## Technological stack

Este repositorio es un **proyecto analítico de machine learning supervisado sobre datos tabulares**:
notebooks de prueba de concepto que evolucionan hacia un pipeline modular en `src/`, más una demo en
Streamlit. No tiene servicio web propio ni base de datos.

1. **Runtime**: Python `[VERIFICAR versión en pyproject.toml / .python-version]`, gestionado
   exclusivamente con **`uv`** (lockfile `uv.lock`, versionado). No se agrega un segundo gestor
   (pip / poetry / conda): todo pasa por `uv add` / `uv add --dev` / `uv sync`.
2. **Núcleo analítico**: pandas / numpy para manipulación; scikit-learn como marco de modelado y
   pipelines; **Random Forest, XGBoost y CatBoost** como algoritmos candidatos; **SHAP** como técnica
   principal de explicabilidad y **LIME** como complemento; matplotlib / seaborn para visualización;
   Jupyter para la fase de notebooks. `[VERIFICAR cuáles ya están declarados en pyproject.toml]`
3. **El modelo no es un LLM.** El componente de IA de la tesis es un clasificador supervisado entrenado
   con datos tabulares. Ningún LLM participa en el cálculo de predicciones, variables o métricas.
   Claude (chat y Claude Code) es una herramienta de desarrollo, no parte del sistema.
4. **Fuentes y almacenamiento**: basado en archivos, sin base de datos.
   - Experimento A: UCI *Predict Students' Dropout and Academic Success* — CSV separado por `;`.
   - Experimento B: PUCP *Dropout intentions* (Herrera et al., 2025) — XLSX, hoja `clean_data`.
   - Datos sintéticos (limpio y sucio) del modelo relacional UPB.
   - Datos institucionales UPB: **solo cuando exista aprobación formal**, y nunca dentro del repositorio
     (ver AI behavior #7 y Code & Git #9).
5. **Capa de presentación**: Streamlit para la demo del entregable (planificada, WI-17).
6. **Toolchain de calidad**: Ruff (lint + formato), mypy, pytest, pre-commit y commitizen. No se
   introducen herramientas paralelas para la misma función (black, isort, flake8, poetry).
7. **Compatibilidad**: los conflictos entre librerías (antecedentes: deepchecks, MLflow, scikit-learn,
   numpy) se resuelven fijando versiones en `pyproject.toml` con la razón documentada en el PR, nunca con
   parches locales no versionados. Todo debe ser ejecutable en el hardware de referencia
   (16 GB RAM, Ryzen 5) sobre WSL2 + Ubuntu + VS Code.
8. **Licencias** †: toda dependencia y **todo dataset** debe tener licencia compatible con su uso en la
   tesis. El dataset UCI se distribuye bajo CC BY 4.0 y debe citarse. `[VERIFICAR licencia y condiciones
   de uso del dataset PUCP]`. Cualquier licencia restrictiva o copyleft se señala en el PR que la introduce.
9. **Adoptar una librería o framework nuevo es un cambio de nivel constitucional** †: se agrega con
   `uv add` y una justificación en el PR (alternativas consideradas incluidas); si altera una regla de esta
   sección, se enmienda aquí.

## Project structure

1. **Base de la plantilla**: el repositorio parte de `JoseRZapata/template-data-science-container` y
   conserva su estructura. `[VERIFICAR árbol real]` — estructura esperada:
   `data/` (`raw/`, `interim/`, `processed/`), `notebooks/`, `src/`, `tests/`, `docs/`, `.specify/`.
   No se inventa una segunda convención de carpetas (`scripts/`, `apps/`, etc.) sin enmienda.
2. **Los datos crudos son inmutables** †: nada escribe sobre `data/raw/`; toda transformación produce
   archivos nuevos en `interim/` o `processed/`, reproducibles desde el código.
3. **Notebooks numerados** que siguen la secuencia de prueba de concepto heredada del proyecto Boston
   Housing (descarga → EDA → ingeniería de variables → línea base → selección de modelo → interpretación
   → demo), separados por experimento. `[VERIFICAR convención de nombres vigente para A y B]`
4. **Pipeline modular en `src/`** con tres módulos separados: **limpieza estructural**, **validación de
   reglas de negocio** e **ingeniería de variables**. Los nombres y mapeos de columnas viven en un
   **archivo de configuración**, nunca codificados en duro, para que el mismo pipeline sirva para A, B y
   los datos reales.
5. **Pruebas planas en `tests/`** (`test_<modulo>.py`), con la configuración de pytest en
   `pyproject.toml`. `[VERIFICAR]` No se agregan hacks de `sys.path` en los archivos de prueba.
6. **Cada herramienta tiene un único archivo de configuración, donde la herramienta lo espera**; no se
   duplica. `[VERIFICAR ubicación de la configuración de Ruff y mypy: pyproject.toml o .code_quality/]`
7. **`docs/`** contiene la documentación de trabajo en **Markdown** (convertible a Word para la entrega):
   documento metodológico CRISP-DM por experimento, reglas de negocio, decisiones metodológicas, y
   artefactos derivados (mapa de variables en Excel, diagramas PDF/SVG con Graphviz).
   - Convención de confianza en reglas de negocio: ✅ confirmado · 🔶 parcial · 🟡 supuesto.
   - Los catálogos de problemas de calidad de datos se documentan **por tipo**, sin revelar ubicaciones
     de filas, para preservar su valor como banco de prueba.
8. **Artefactos SDD centralizados en `.specify/memory/`** (decisión deliberada: se aparta de la
   convención de Spec Kit de un `specs/<NNN-feature>/` por feature, por tratarse de un único proyecto de
   tesis). `.specify/` **se versiona**.

   | Artefacto | Rol |
   |---|---|
   | `constitution.md` | Principios no negociables (este archivo) |
   | `SPEC.md` | Qué se construye y por qué |
   | `PLAN.md` | Work Items (WI) en que se divide el trabajo |
   | `TASKS.md` | Solo tareas **abiertas** |
   | `CHANGELOG.md` | WI y tareas **cerradas** (registro histórico) |

## AI behavior

*Comportamiento del modelo predictivo de la tesis:*

1. **El modelo es apoyo a la decisión para equipos de bienestar, no un diagnóstico.** Sus salidas
   priorizan acompañamiento; no etiquetan estudiantes. Las probabilidades de riesgo **no se comunican de
   forma cruda a estudiantes** (riesgo de profecía autocumplida, Nagy y Molontay, 2024), y las
   explicaciones se diseñan para usuarios no técnicos.
2. **Sin fuga de información, nunca.** Las variables de t+1 / t+2 no se usan como predictores; en
   diseños de panel se usan **particiones temporales** y **validación cruzada agrupada por ID de
   estudiante**. Una variable que no estaría disponible en el momento de la predicción es un defecto, no
   un caso borde.
3. **Diseño del target (track institucional UPB, acordado con la asesora)**: una fila por
   estudiante-semestre con datos solo de ese semestre; los estudiantes que se reintegran son **no
   desertores**; solo se incluyen quienes respondieron **ADVISER al ingreso**.
4. **Comparación diferencial bajo el mismo protocolo.** Todo experimento que evalúe lo psicosocial
   compara **línea base** contra **línea base + bloque psicosocial** con las mismas particiones, semillas
   y métricas. Métricas: AUC, precisión, **recall (prioritaria, por el costo de los falsos negativos)** y F1.
5. **Explicabilidad**: SHAP para explicaciones globales e individuales, LIME como complemento. La fórmula
   de alertas de ADVISER es una **caja negra del proveedor**; esa tensión con el enfoque XAI se aborda
   explícitamente en la tesis.
6. **Las reglas institucionales confirmadas son verdad de negocio**, no artefactos de datos (p. ej. el
   umbral de "Advertencia" de 3.2 es intencional; el código de cancelación CDC es mayoritariamente
   administrativo y se pondera distinto).
7. **Privacidad y gobernanza de datos**: cumplimiento de la **Ley 1581 de 2012** y de la sección de
   gobernanza del anteproyecto (Finalidad / Alcance / Responsables / Custodia); **seudonimización** antes
   de cualquier análisis; la llave de integración es el **ID institucional**, no el documento de
   identidad. Hasta la aprobación formal de acceso, solo se usan datos sintéticos o abiertos.
8. **Toda decisión metodológica se entiende antes de adoptarse y se registra con evidencia** †. Un
   cambio en el target, un umbral, la imputación, el remuestreo, la selección de variables o el algoritmo
   se documenta en `docs/` (reporte de decisiones metodológicas — producto de OE2) con: el problema
   observado (con números reales, no supuestos), las alternativas consideradas y por qué se descartaron,
   la referencia teórica o técnica que justifica la elección, y el resultado después del cambio. Las
   decisiones relevantes las aprueba la asesora antes de consolidarse.
9. **CRISP-DM es el marco interno** de organización del trabajo; ante el comité la tesis se comunica en
   términos de sus objetivos específicos (OE1 BU+DU · OE2 DP · OE3 Modeling · OE4 Evaluation+Deployment).

*Conducta del asistente (Claude en chat y Claude Code) en este repositorio:*

10. **Esta constitución y `SPEC.md` son la referencia vinculante** para planear y revisar: se leen antes
    de redactar un plan o tarea, y cualquier conflicto entre una solicitud y un principio se **señala** o
    se propone como enmienda, nunca se resuelve en silencio.
11. **Verificación de arranque**: antes de editar cualquier archivo, el asistente confirma que existe el
    Issue y que se trabaja en una rama fresca (Code & Git #4); si no, lo señala antes de proponer cambios.
12. **Trabajo paso a paso con checkpoints**: se comparte la salida real de cada celda o comando antes de
    avanzar; no se asumen resultados.
13. **Evidencia antes que suposición**: los diagnósticos se hacen ejecutando código y leyendo errores
    reales. El mecanismo que propone una fuente externa (un tutorial, otro modelo, un reporte) se
    re-verifica contra el código y los datos, no se toma literal.
14. **Explicar el porqué**: toda decisión técnica va acompañada de su razón, sus matices de diseño y las
    alternativas descartadas.
15. **Alerta de desviación**: el asistente advierte explícitamente cuando una acción se aparte de un plan
    o regla acordada, en lugar de proceder en silencio.
16. **El cambio más pequeño coherente con el patrón existente** †: antes de crear estructura nueva, se
    revisa dónde viven los archivos hermanos y se sigue esa convención; sin refactors, renombres ni
    abstracciones oportunistas fuera de lo que pide la tarea.
17. **Preguntar antes de ampliar el alcance** †: una dependencia nueva, una fuente de datos nueva, un
    cambio en el diseño del target o de la cohorte, o cualquier cosa que toque datos institucionales
    reales requiere confirmación explícita.
18. **Auditoría contra el enunciado oficial**: antes de dar una tarea por cerrada, se contrasta con el
    Issue, el objetivo específico o el requerimiento de la asesora — no con el recuerdo de lo pedido.
19. **`CLAUDE.md` local** †: si se usa, permanece **sin versionar**, debe referenciar
    `.specify/memory/constitution.md` y `.specify/memory/SPEC.md`, y nunca es fuente autoritativa sobre
    algo que esos documentos ya establecen. Si falta o perdió las referencias al iniciar una sesión de
    Claude Code, se regenera (`/init`) y se agregan antes de continuar. `[VERIFICAR si ya existe]`
20. **Cierre de tareas y Work Items**: al cerrar una tarea, se **mueve** (no se copia) de `TASKS.md` a
    `CHANGELOG.md` con fecha y referencia de Issue/PR. Cuando se cierran todas las tareas de un WI, su
    bloque completo pasa al `CHANGELOG.md` **textual, con los IDs intactos**, en el mismo cambio que lo
    cierra; en ese mismo cambio, las demás menciones del WI en `TASKS.md` se reducen a un puntero al
    CHANGELOG y el WI se marca ✅ en `PLAN.md` †.

## Executable cmds

Comandos canónicos. Un plan o tarea referencia estos; no inventa invocaciones ad hoc.

```bash
# --- Entorno ---
uv sync                                     # [VERIFICAR si se usa --group dev]
uv run pre-commit install --install-hooks   # instalar hooks

# --- Arranque de cualquier desarrollo (Code & Git #4) ---
git checkout main
git pull                                    # main local = origin/main
git status                                  # árbol de trabajo limpio
# crear la rama desde el Issue ("Create a branch" en la pestaña Issues), luego:
git fetch origin
git checkout <rama-del-issue>

# --- Calidad (antes de cada commit: dos pasadas) ---
uv run pre-commit run --all-files           # 1.ª: aplica correcciones
uv run pre-commit run --all-files           # 2.ª: debe quedar 100 % limpia

uv run ruff check .                         # lint      [VERIFICAR --config]
uv run ruff format .                        # formato   [VERIFICAR --config]
uv run mypy src                             # tipos     [VERIFICAR alcance y --config-file]
uv run pytest                               # pruebas

# --- Trabajo analítico ---
uv run jupyter lab                          # notebooks [VERIFICAR]
uv run streamlit run <app>.py               # demo (WI-17, cuando exista)

# --- Después del merge ---
git checkout main
git pull
git branch -d <rama>
git fetch --prune
```

1. **El workflow de CI es la fuente de verdad del orden de las puertas de calidad**
   (pre-commit + pruebas). `[VERIFICAR nombre del workflow y jobs en .github/workflows/]` Las mismas
   verificaciones se corren localmente antes de abrir el PR; no se espera a que CI las detecte.
2. **Nunca se invoca Python, pip ni pytest fuera de `uv run`** en scripts, documentación o CI.
3. **Cuando el pipeline de `src/` exponga un punto de entrada** (WI-14), su comando se agrega a esta
   sección como enmienda PATCH; hasta entonces no se documentan comandos que no existen.

## Code & Git

1. **Formato, lint y tipos son obligatorios, no orientativos**: Ruff y mypy corren vía pre-commit y de
   nuevo en CI. Un `# noqa` o `# type: ignore` lleva un comentario que explique por qué el hallazgo no
   aplica a ese código.
2. **Conventional Commits**, validados por **commitizen** (`feat:`, `fix:`, `docs:`, `refactor:`,
   `test:`, `chore:`; con *scope* cuando aporte, p. ej. `docs(constitution): …`).
3. **Alcance de GitFlow**:
   - Configuración de entorno y herramientas → puede ir directo a `main`.
   - Desde el primer notebook de contenido real (Experimento A o B) → Issue → rama → PR.
   - Documentación de proceso y metodología (artefactos SDD, enmiendas a esta constitución) →
     **siempre** Issue → rama → PR.
4. **Rama fresca, verificada antes de editar un solo archivo.** Cada PR nace de una rama nueva creada
   desde `main` actualizado, y se crea **antes** de empezar. Al arrancar se verifica el estado real de la
   rama actual: si es una rama sobrante cuyo PR ya se fusionó, o quedó atrás de `origin/main`, se crea una
   rama nueva antes de tocar nada †. Nunca se reutilizan ramas anteriores ni se desarrolla sobre `main`
   para "mover después" los cambios. Si hay cambios sin commitear al iniciar, el trabajo se detiene y se
   corrige primero.
5. **Cada tarea es un GitHub Issue creado desde la pestaña Issues** (nunca desde el tablero del
   Project), con su rama **auto-vinculada**.
6. **Plantilla obligatoria de PR**: Título · Contexto · Razón del cambio · Tipo de cambios (checklist) ·
   Qué implementa · Qué falta · Cómo probarlo. El PR documenta **las alternativas consideradas y por qué
   se descartaron**. Revisora aprobadora propuesta: **Ana Isabel Oviedo Carrascal** (asesora).
7. **CI en verde antes del merge**: un PR que deja CI en rojo no se fusiona hasta corregirse; no se
   suprime la falla.
8. **Ciclo de ramas**: después de abrir el PR, la copia local **permanece en esa rama** para revisión †;
   después del merge, limpieza con los comandos de *Executable cmds*.
9. **Nada de datos personales ni secretos en git.** Los datos institucionales nunca se versionan; los
   archivos de datos siguen las reglas de `.gitignore` de la plantilla `[VERIFICAR reglas para data/]`;
   ninguna credencial se pega en commits, Issues o PRs. `[VERIFICAR hooks de higiene activos, p. ej.
   detect-private-key, check-added-large-files]`
10. **Los artefactos de agentes no se versionan** †: `CLAUDE.md`, `.claude/` y cualquier directorio de
    trabajo local de herramientas de IA quedan en `.gitignore`. `.specify/` es la excepción deliberada:
    es fuente de verdad del proyecto y se versiona.
11. **Todo desarrollo termina con el enlace completo del PR** †, para abrirlo directamente a revisión
    (no "PR abierto" ni solo el número).

## Governance

Esta constitución prevalece sobre la convención informal cuando ambas chocan. Un spec o plan no puede
contradecirla en silencio; en su lugar:

1. Se propone la enmienda como cambio propio (qué sección, qué cambia y por qué), por **Issue → rama
   fresca → PR** con commit `docs(constitution): …`.
2. Se revisa igual que un PR de código antes de apoyarse en ella.
3. Se versiona con semver: **MAJOR** = principio eliminado o redefinido de forma incompatible;
   **MINOR** = principio nuevo, propuesta ratificada o guía ampliada sustancialmente; **PATCH** =
   redacción, `[VERIFICAR]` resueltos, correcciones factuales.
4. Se registra en el historial de enmiendas con la fecha.

El cumplimiento se revisa igual que las puertas de lint, tipos y pruebas: quien rechace un PR por violar
un principio cita la sección por nombre y número.

**Propuestas pendientes de ratificar (no vinculantes)** — ver T-19.4:

- **P-01** — Remuestreo (SMOTE u otro) **solo dentro de los folds de entrenamiento**
  (p. ej. `imblearn.pipeline.Pipeline`), nunca antes de la partición. Deriva de AI behavior #2.
- **P-02** — Semilla aleatoria global única definida en configuración.
- **P-03** — Validación de esquemas con **Pandera** en el módulo de limpieza estructural.
- **P-04** — Cobertura mínima de pruebas para `src/` (umbral a definir).
- **P-05** — Limpieza de salidas de notebooks antes del commit (p. ej. `nbstripout`), si la plantilla no
  lo trae ya.

**Version**: 1.2.0 | **Ratified**: 2026-10-03 | **Last Amended**: 2026-10-03

**Amendment log**:
- 1.2.0 (2026-10-03) — MINOR: reestructuración en seis secciones (Technological stack, Project
  structure, AI behavior, Executable cmds, Code & Git, Governance) tomando como referente la constitución
  de otro repositorio de la tesis. Ningún principio previo se eliminó ni se redefinió. Principios nuevos
  (†): licencias de dependencias y datasets; librería nueva como cambio constitucional; inmutabilidad de
  `data/raw/`; registro de decisiones metodológicas con evidencia y referencia; cambio mínimo coherente
  con el patrón; preguntar antes de ampliar alcance; `CLAUDE.md` local con referencias; movimiento textual
  de WI cerrados con limpieza de menciones; verificación de ramas sobrantes; permanecer en la rama tras
  abrir el PR; artefactos de agentes sin versionar; enlace del PR al cierre. Se agrega la sección
  *Executable cmds* con los comandos canónicos.
- 1.1.0 (2026-10-03) — MINOR: documentación de proceso siempre vía Issue → PR; regla de rama fresca y
  verificación de arranque del asistente; artefactos SDD centralizados en `.specify/memory/`.
- 1.0.0 (2026-10-03) — Ratificación inicial.

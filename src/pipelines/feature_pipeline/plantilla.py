"""Columnas, códigos, etiquetas en español y validación de estudiantes nuevos del C (Issue 105).

Simula lo que llenaría un equipo de bienestar: ``student_id`` y las 30 columnas originales de la
UCI que usa el modelo del Experimento C (notebook c_1). ``validate`` separa las filas aceptadas
de las rechazadas, con un motivo por fila, y ``model_input`` deja las aceptadas listas para
``despliegue.restore_types``. ``write_template`` escribe la plantilla de Excel (instrucciones,
estudiantes y códigos) y ``read_template`` la lee.

La nota 0 en el primer semestre se acepta, porque en el C esos estudiantes son parte de la
población.
"""

import json
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any, BinaryIO, Final

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter, quote_sheetname
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.worksheet import Worksheet

from pipelines.inference_pipeline.despliegue import DATA_DIR, PROJECT_DIR, load_deployment_students

ID: Final = "student_id"

# Las 30 columnas de entrada del modelo, en su orden (notebook c_1, celda 16; test_entradas.csv).
COLUMNS: Final = [
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Previous qualification (grade)",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Admission grade",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "Age at enrollment",
    "International",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]
REQUIRED_COLUMNS: Final = [ID, *COLUMNS]

GRADE_1ST: Final = "Curricular units 1st sem (grade)"
ENROLLED_1ST: Final = "Curricular units 1st sem (enrolled)"
EVALUATIONS_1ST: Final = "Curricular units 1st sem (evaluations)"
APPROVED_1ST: Final = "Curricular units 1st sem (approved)"
COURSE: Final = "Course"
DAYTIME: Final = "Daytime/evening attendance"
APPLICATION_ORDER: Final = "Application order"

# Notebook c_1, celda 16: las 12 numéricas, en el orden del modelo.
NUMERIC_COLUMNS: Final = [
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    ENROLLED_1ST,
    EVALUATIONS_1ST,
    APPROVED_1ST,
    GRADE_1ST,
    "Curricular units 1st sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]
# Las otras 18 son categóricas. Application order se valida como entero (codebook, línea 28);
# las 17 restantes, con su lista de códigos.
APPLICATION_ORDER_RANGE: Final = (0, 9)
CODED_COLUMNS: Final = [c for c in COLUMNS if c not in NUMERIC_COLUMNS and c != APPLICATION_ORDER]
WHOLE_NUMBER_COLUMNS: Final = [  # conteos y edad: enteros de 0 o más
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    ENROLLED_1ST,
    EVALUATIONS_1ST,
    APPROVED_1ST,
    "Curricular units 1st sem (without evaluations)",
]
YES_NO_COLUMNS: Final = (  # booleanas que se muestran como "Sí" o "No"
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Scholarship holder",
    "International",
)

# Copiado de pipelines/feature_pipeline/preparacion.py en respaldo-antes-de-limpieza
# (líneas 71 a 75): notebook 2, sección C5.
GRADE_RANGES: Final = {
    GRADE_1ST: (0, 20),
    "Admission grade": (0, 200),
    "Previous qualification (grade)": (0, 200),
}
# Notebook 2, sección C5: la jornada nocturna (código 0) solo existe en los programas 8014 y 9991.
EVENING_CODE: Final = "0"
EVENING_COURSES: Final = ("8014", "9991")

# Notebook 4.1 del A (respaldo-antes-de-limpieza), celda 8: sin el programa 171, todos los
# estudiantes inscribieron materias.
NO_ENROLLMENT_REASON: Final = "0 materias inscritas en el primer semestre"
# Codebook, línea 54: la nota es 0 si y solo si no aprobó ninguna materia (se cumple en los
# 4.209 estudiantes de la UCI sin el programa 171).
ZERO_GRADE_REASON: Final = f"{GRADE_1ST} es 0 pero {APPROVED_1ST} es mayor que 0"
ZERO_APPROVED_REASON: Final = f"{APPROVED_1ST} es 0 pero {GRADE_1ST} es mayor que 0"
EVENING_REASON: Final = (
    "jornada nocturna en un programa que no es nocturno (solo lo son el 8014 y el 9991)"
)

# Códigos: los 10 de codigos_uci.json y los 7 de codigos_uci_experimento_c.json.
UCI_CODES_FILE: Final = PROJECT_DIR / "conf/data_preparation/codigos_uci.json"
C_CODES_FILE: Final = PROJECT_DIR / "conf/data_preparation/codigos_uci_experimento_c.json"


@cache
def read_codes() -> dict[str, dict[str, str]]:
    """Por columna codificada, sus códigos válidos con su significado en español."""
    codes: dict[str, dict[str, str]] = {}
    for path in (UCI_CODES_FILE, C_CODES_FILE):
        columns = json.loads(path.read_text(encoding="utf-8"))["columnas"]
        for column, entries in columns.items():
            assert column not in codes, f"{column} está en los dos archivos de códigos"
            codes[column] = {entry["codigo"]: entry["significado"] for entry in entries}
    assert set(codes) == set(CODED_COLUMNS), "Los archivos de códigos no cubren las 17 columnas"
    return codes


def as_code(values: pd.Series) -> pd.Series:
    """Código de texto de un número entero (1, 1.0 o "1" dan "1"); lo demás queda vacío.

    Copiada de pipelines/feature_pipeline/preparacion.py (línea 125) en respaldo-antes-de-limpieza.
    """
    numbers = pd.to_numeric(values, errors="coerce")
    whole = numbers.where(numbers == numbers.round())
    return whole.astype("Int64").astype("string")


def check_ids(ids: pd.Series) -> None:
    """Se detiene si algún ``student_id`` está vacío, no es un número entero o se repite."""
    numbers = pd.to_numeric(ids, errors="coerce")
    invalid = ids[numbers.isna() | (numbers % 1 != 0)]
    if len(invalid):
        raise ValueError(
            f"student_id vacío o que no es un número entero en {len(invalid)} filas: "
            f"{invalid.tolist()}"
        )
    repeated = numbers[numbers.duplicated()].astype(int).unique().tolist()
    if repeated:
        raise ValueError(f"student_id repetidos: {repeated}")


def validate(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa las filas aceptadas de las rechazadas, con un motivo por fila.

    Se detiene con ``ValueError`` si falta una columna o si un ``student_id`` está vacío, no es
    entero o se repite. Una fila se rechaza con el primer motivo que encuentre, en este orden:
    celda vacía, valor no numérico, código fuera de su lista, Application order fuera de 0 a 9,
    conteo o edad que no es un entero de 0 o más, una regla del notebook 2, sección C5
    (aprobadas no mayor que inscritas ni que evaluaciones; notas en su rango), 0 materias
    inscritas, nota 0 sin que las aprobadas sean 0 o al revés (codebook, línea 54) y jornada
    nocturna fuera de los programas nocturnos (C5). La nota 0 con 0 aprobadas se acepta.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"Faltan columnas: {missing}")
    data = raw[REQUIRED_COLUMNS].reset_index(drop=True)
    check_ids(data[ID])
    reasons = pd.Series("", index=data.index)

    def reject(problem: pd.Series, reason: str) -> None:
        reasons[problem.fillna(False).astype(bool) & (reasons == "")] = reason

    for column in COLUMNS:
        empty = data[column].isna() | (data[column].astype(str).str.strip() == "")
        reject(empty, f"celda vacía en {column}")
    number = data[COLUMNS].apply(pd.to_numeric, errors="coerce")
    for column in COLUMNS:  # en la plantilla, todas las columnas son números
        reject(number[column].isna(), f"valor no numérico en {column}")
    for column, codes in read_codes().items():
        reject(~as_code(data[column]).isin(list(codes)), f"código fuera de la lista en {column}")
    low, high = APPLICATION_ORDER_RANGE
    order = number[APPLICATION_ORDER]
    reject(
        (order % 1 != 0) | ~order.between(low, high),
        f"{APPLICATION_ORDER} debe ser un número entero de {low} a {high}",
    )
    for column in WHOLE_NUMBER_COLUMNS:
        values = number[column]
        reject((values % 1 != 0) | (values < 0), f"{column} debe ser un número entero de 0 o más")
    approved = number[APPROVED_1ST]
    reject(approved > number[ENROLLED_1ST], f"{APPROVED_1ST} mayor que {ENROLLED_1ST}")
    reject(approved > number[EVALUATIONS_1ST], f"{APPROVED_1ST} mayor que {EVALUATIONS_1ST}")
    for column, (low_grade, high_grade) in GRADE_RANGES.items():
        reject(
            ~number[column].between(low_grade, high_grade),
            f"{column} fuera del rango de {low_grade} a {high_grade}",
        )
    reject(number[ENROLLED_1ST] <= 0, NO_ENROLLMENT_REASON)
    grade = number[GRADE_1ST]
    reject((grade == 0) & (approved > 0), ZERO_GRADE_REASON)
    reject((approved == 0) & (grade > 0), ZERO_APPROVED_REASON)
    evening = as_code(data[DAYTIME]) == EVENING_CODE
    reject(evening & ~as_code(data[COURSE]).isin(EVENING_COURSES), EVENING_REASON)

    accepted = data.loc[reasons == ""].reset_index(drop=True)
    rejected = pd.DataFrame({ID: data[ID], "motivo": reasons}).loc[reasons != ""]
    return accepted, rejected.reset_index(drop=True)


def model_input(accepted: pd.DataFrame) -> pd.DataFrame:
    """Filas aceptadas como las recibe el modelo: ``student_id`` de índice y las 30 columnas.

    Los códigos y Application order pasan a enteros, para que ``despliegue.restore_types`` los
    convierta bien aunque Excel los haya leído como decimales: 9500,0 daría el texto "9500.0",
    que el modelo no reconoce y mandaría en silencio a «poco frecuentes».
    """
    ids = pd.to_numeric(accepted[ID]).astype("int64").rename(ID)
    table = accepted.set_index(ids)[COLUMNS].apply(pd.to_numeric)
    return table.astype(dict.fromkeys([*CODED_COLUMNS, APPLICATION_ORDER], "int64"))


# Nombres en español de las 30 variables. Los marcados con [A] son los de VARIABLE_LABELS de
# desercion/experimento_a/demostracion.py (línea 71) en respaldo-antes-de-limpieza; los demás, del
# codebook.
VARIABLE_LABELS: Final[dict[str, str]] = {
    "Marital status": "Estado civil",
    "Application mode": "Vía de ingreso",
    "Application order": "Orden de preferencia del programa al postular",  # [A]
    "Course": "Programa académico",  # [A]
    "Daytime/evening attendance": "Jornada",
    "Previous qualification": "Formación previa",
    "Previous qualification (grade)": "Nota de la formación previa (escala de 0 a 200)",  # [A]
    "Nacionality": "Nacionalidad",
    "Mother's qualification": "Nivel educativo de la madre",
    "Father's qualification": "Nivel educativo del padre",
    "Mother's occupation": "Ocupación de la madre",
    "Father's occupation": "Ocupación del padre",
    "Admission grade": "Nota de admisión (escala de 0 a 200)",  # [A]
    "Displaced": "Estudia lejos de su hogar familiar*",  # [A]; ver DISPLACED_NOTE
    "Educational special needs": "Necesidades educativas especiales",
    "Debtor": "Deudor",
    "Tuition fees up to date": "Pago de la matrícula al día",
    "Gender": "Sexo",
    "Scholarship holder": "Becado",
    "Age at enrollment": "Edad al ingresar",  # [A]
    "International": "Estudiante internacional",
    "Curricular units 1st sem (credited)": "Materias homologadas en el primer semestre",
    "Curricular units 1st sem (enrolled)": "Materias inscritas en el primer semestre",  # [A]
    "Curricular units 1st sem (evaluations)": "Evaluaciones presentadas en el primer semestre",  # [A]
    "Curricular units 1st sem (approved)": "Materias aprobadas en el primer semestre",
    "Curricular units 1st sem (grade)": "Nota promedio del primer semestre (escala de 0 a 20)",  # [A]
    "Curricular units 1st sem (without evaluations)": (
        "Materias sin evaluación en el primer semestre"
    ),
    # Indicadores anuales de Portugal (notebook 2, C8); el año de cada cohorte no está
    # documentado (codebook, línea 65).
    "Unemployment rate": "Tasa de desempleo del país en el año de su cohorte (%)",  # [A]
    "Inflation rate": "Tasa de inflación del país en el año de su cohorte (%)",  # [A]
    "GDP": "Variación del PIB del país en el año de su cohorte",  # [A]
}

# Copiada de desercion/experimento_a/demostracion.py (línea 104) en respaldo-antes-de-limpieza.
DISPLACED_NOTE: Final = (
    "*Traducción de «displaced». El estudio original no lo define. En Portugal, «estudante "
    "deslocado» es el término habitual para quien vive fuera de su residencia familiar para "
    "estudiar."
)
# Codebook, línea 54: el 0 no es una calificación, coincide con no aprobar ninguna materia.
NO_GRADE: Final = "sin nota (no aprobó ninguna materia)"


def format_number(value: float, decimals: int) -> str:
    """Número con coma decimal.

    Copiada de desercion/experimento_a/demostracion.py (línea 198) en respaldo-antes-de-limpieza.
    """
    return f"{value:.{decimals}f}".replace(".", ",")


def format_value(variable: str, value: Any) -> str:
    """Valor de una variable en texto legible: significado del código, sí o no, o número.

    Recibe el valor como lo deja ``despliegue.restore_types`` (texto, entero o 0,0 y 1,0) o
    como número. El programa se muestra como "Nombre (código)".
    """
    if variable in YES_NO_COLUMNS:
        return "Sí" if float(value) == 1 else "No"
    if variable in CODED_COLUMNS:
        code = str(int(float(value)))
        meaning = read_codes()[variable].get(code, code)
        return f"{meaning} ({code})" if variable == COURSE else meaning
    number = float(value)
    if variable == GRADE_1ST and number == 0:
        return NO_GRADE
    decimals = 1
    if variable in WHOLE_NUMBER_COLUMNS or variable == APPLICATION_ORDER:
        decimals = 0
    elif variable == "GDP":  # como vienen en los datos
        decimals = 2
    return format_number(number, decimals)


# Estudiante inventado de base; cada fila con errores cambia algunos valores. Mismos valores que
# BASE_EXAMPLE de pipelines/feature_pipeline/plantilla.py (respaldo-antes-de-limpieza), más las 7
# columnas del C.
BASE_EXAMPLE: Final[dict[str, Any]] = {
    "Marital status": 1,
    "Application mode": 1,
    "Application order": 1,
    "Course": 9500,
    "Daytime/evening attendance": 1,
    "Previous qualification": 1,
    "Previous qualification (grade)": 140.0,
    "Nacionality": 1,
    "Mother's qualification": 19,
    "Father's qualification": 19,
    "Mother's occupation": 5,
    "Father's occupation": 7,
    "Admission grade": 135.0,
    "Displaced": 1,
    "Educational special needs": 0,
    "Debtor": 0,
    "Tuition fees up to date": 1,
    "Gender": 0,
    "Scholarship holder": 0,
    "Age at enrollment": 19,
    "International": 0,
    "Curricular units 1st sem (credited)": 0,
    ENROLLED_1ST: 6,
    EVALUATIONS_1ST: 7,
    APPROVED_1ST: 6,
    GRADE_1ST: 13.5,
    "Curricular units 1st sem (without evaluations)": 0,
    "Unemployment rate": 10.8,
    "Inflation rate": 1.4,
    "GDP": 1.74,
}
# Ocho filas inválidas, una por cada motivo que más se espera al llenar la plantilla.
# Solo son casos de prueba de ``validate``: no van en la plantilla de ejemplo.
_ERROR_CHANGES: Final[dict[int, dict[str, Any]]] = {
    900001: {"Admission grade": None},  # celda vacía
    900002: {"Age at enrollment": "diecinueve"},  # valor no numérico
    900003: {COURSE: 171},  # código fuera de la lista (programa excluido)
    900004: {APPROVED_1ST: 7, EVALUATIONS_1ST: 8},  # C5: aprobadas mayor que inscritas
    900005: {ENROLLED_1ST: 0, EVALUATIONS_1ST: 0, APPROVED_1ST: 0},  # 0 materias inscritas
    900006: {DAYTIME: 0},  # C5: jornada nocturna en un programa diurno
    900007: {GRADE_1ST: 0.0},  # nota 0 con 6 materias aprobadas
    900008: {APPROVED_1ST: 0},  # 0 materias aprobadas con nota 13,5
}
ERROR_EXAMPLE_ROWS: Final = [
    {ID: sid, **BASE_EXAMPLE, **changes} for sid, changes in _ERROR_CHANGES.items()
]


# --- Plantilla de Excel (parada B3) -----------------------------------------------------------
# Misma estructura que pipelines/feature_pipeline/plantilla.py (respaldo-antes-de-limpieza): hoja
# de instrucciones, hoja «estudiantes» y hoja «códigos». Los menús y las reglas de Excel solo
# ayudan a llenar la hoja (se saltan pegando valores); el chequeo que cuenta es ``validate``.

# 100 perfiles de los 842 (parada B3, perfiles_ejemplo.py). La plantilla ya no los usa; se
# conservan con sus pruebas.
EXAMPLE_PROFILES_FILE: Final = (
    PROJECT_DIR / "conf/data_preparation/perfiles_ejemplo_uci_experimento_c.csv"
)
DATA_SHEET: Final = "estudiantes"
INSTRUCTIONS_SHEET: Final = "instrucciones"
CODES_SHEET: Final = "códigos"
MAX_ROWS: Final = 1000  # filas de la hoja de datos con menús y reglas numéricas

INSTRUCTIONS: Final = [
    "Plantilla para cargar estudiantes nuevos (simulación con datos públicos de la UCI)",
    "",
    "Para qué sirve: ordenar a los estudiantes de mayor a menor riesgo de deserción, con los "
    "datos que hay al cerrar el primer semestre. Deserción: el estudiante había abandonado el "
    "programa al terminar su duración normal (no estaba matriculado ni se había graduado).",
    "",
    "Cómo llenarla",
    "1. Escriba un estudiante por fila en la hoja «estudiantes». No cambie los nombres ni el "
    "orden de las columnas.",
    "2. student_id: un número entero que identifique al estudiante. No lo repita.",
    "3. Columnas con lista desplegable: elija el código. Qué significa cada código está en la "
    "hoja «códigos». Los niveles educativos y las ocupaciones siguen los sistemas de Portugal "
    "(fuente: UCI); por ejemplo, allí la secundaria termina en el 12.º año. Elija la opción "
    "más cercana.",
    "4. Columnas de sí o no (por ejemplo, Debtor o Scholarship holder): 1 es sí y 0 es no. "
    "Daytime/evening attendance: 1 es jornada diurna y 0 nocturna; solo los programas 8014 y "
    "9991 son nocturnos.",
    "5. Solo se pueden calificar estudiantes de los 16 programas de la hoja «códigos» (columna "
    "Course): el modelo solo aprendió de ellos.",
    "6. Application order (orden de preferencia del programa al postular): número entero de 0 a 9.",
    "7. Conteos de materias y edad: números enteros, 0 o más. Materias inscritas en el primer "
    "semestre: al menos 1.",
    "8. Nota del primer semestre: de 0 a 20. Es 0 si y solo si el estudiante no aprobó ninguna "
    "materia. Nota de admisión y nota previa: de 0 a 200.",
    "9. Desempleo, inflación y PIB: los indicadores del país en el año de su cohorte (el año "
    "exacto no está documentado).",
    "10. No deje celdas vacías.",
    "",
    "Qué pasa después",
    "- El programa vuelve a revisar todo, porque al pegar valores Excel no revisa las listas.",
    "- Las filas con problemas no se califican: se devuelven con el motivo, para corregirlas.",
    "- Los estudiantes con nota 0 en el primer semestre sí se califican.",
    "- El resultado es una lista de mayor a menor riesgo, sin porcentajes: una guía para "
    "priorizar el contacto, no un diagnóstico.",
    "",
    "Filas de ejemplo: son los 842 estudiantes reservados para evaluar el modelo (el 20 % del "
    "conjunto público de la UCI; Realinho y colaboradores, 2022), que el modelo no vio al "
    "entrenar. Su student_id es su número de fila en ese archivo, contando desde 0. Para ver "
    "cómo se rechaza una fila, cambie un valor (por ejemplo, deje una celda vacía). Bórrelas "
    "antes de cargar estudiantes reales.",
]


def example_rows() -> list[dict[str, Any]]:
    """Filas de ejemplo de la plantilla: los 842 estudiantes reservados (``test_entradas.csv``).

    Ninguno es de los 3.367 de entrenamiento. Van con 0 y 1 en lugar de True y False, como en la
    plantilla, y con ``student_id`` igual a ``fila_original``. Lee ``data/`` y no escribe en ella.
    """
    students = load_deployment_students()
    booleans = students.select_dtypes(bool).columns
    table = students.astype(dict.fromkeys(booleans, int)).rename_axis(ID).reset_index()
    return [
        {str(column): value for column, value in row.items()}
        for row in table[REQUIRED_COLUMNS].to_dict("records")
    ]


def write_template(
    target: str | Path | BinaryIO, rows: Sequence[Mapping[str, Any]] | None = None
) -> None:
    """Escribe la plantilla en una ruta o en memoria; nunca dentro de ``data/``.

    Sin ``rows``, lleva los 842 reservados (``example_rows``), que se leen de ``data/``.
    """
    if isinstance(target, str | Path) and Path(target).resolve().is_relative_to(DATA_DIR.resolve()):
        raise ValueError(f"La plantilla no se escribe dentro de data/: {target}")
    rows = example_rows() if rows is None else rows
    book = Workbook()
    instructions = book.active
    instructions.title = INSTRUCTIONS_SHEET
    instructions.column_dimensions["A"].width = 110
    for line in INSTRUCTIONS:
        instructions.append([line])
        instructions.cell(instructions.max_row, 1).alignment = Alignment(wrap_text=True)
    instructions["A1"].font = Font(bold=True)

    sheet = book.create_sheet(DATA_SHEET)
    sheet.append(REQUIRED_COLUMNS)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    sheet.freeze_panes = "B2"
    for position in range(1, len(REQUIRED_COLUMNS) + 1):
        sheet.column_dimensions[get_column_letter(position)].width = 18
    for row in rows:
        sheet.append([row.get(column) for column in REQUIRED_COLUMNS])

    add_codes_sheet(book, sheet)
    add_number_rules(sheet)
    book.save(target)


def add_rule(sheet: Worksheet, rule: DataValidation, column: str) -> None:
    """Aplica una regla de Excel a una columna de la hoja de datos, sin el encabezado."""
    letter = get_column_letter(REQUIRED_COLUMNS.index(column) + 1)
    rule.add(f"{letter}2:{letter}{MAX_ROWS + 1}")
    sheet.add_data_validation(rule)


def add_codes_sheet(book: Workbook, sheet: Worksheet) -> None:
    """Hoja «códigos» (Columna | Código | Significado) y un menú por columna que toma su bloque."""
    codes_sheet = book.create_sheet(CODES_SHEET)
    codes_sheet.append(["Columna", "Código", "Significado"])
    for cell in codes_sheet[1]:
        cell.font = Font(bold=True)
    for letter, width in (("A", 26), ("B", 10), ("C", 100)):
        codes_sheet.column_dimensions[letter].width = width
    for column, meanings in read_codes().items():
        first = codes_sheet.max_row + 1
        for code, meaning in meanings.items():
            codes_sheet.append([column, int(code), meaning])
        source = f"{quote_sheetname(CODES_SHEET)}!$B${first}:$B${codes_sheet.max_row}"
        menu = DataValidation(type="list", formula1=source, allow_blank=True)
        menu.error = "Elija un código de la lista (ver la hoja «códigos»)."
        menu.showErrorMessage = True
        add_rule(sheet, menu, column)
    codes_sheet.protection.sheet = True  # sin contraseña: los menús toman de aquí sus opciones


def add_number_rules(sheet: Worksheet) -> None:
    """Enteros de 0 o más en los conteos y la edad (1 o más en las inscritas), Application order
    de 0 a 9 y notas en su rango (C5)."""
    for column in WHOLE_NUMBER_COLUMNS:
        minimum = 1 if column == ENROLLED_1ST else 0
        rule = DataValidation(type="whole", operator="greaterThanOrEqual", formula1=str(minimum))
        rule.error = f"Escriba un número entero, {minimum} o más."
        rule.showErrorMessage = True
        add_rule(sheet, rule, column)
    low, high = APPLICATION_ORDER_RANGE
    order = DataValidation(type="whole", operator="between", formula1=str(low), formula2=str(high))
    order.error = f"Escriba un número entero de {low} a {high}."
    order.showErrorMessage = True
    add_rule(sheet, order, APPLICATION_ORDER)
    for column, (low_grade, high_grade) in GRADE_RANGES.items():
        rule = DataValidation(
            type="decimal", operator="between", formula1=str(low_grade), formula2=str(high_grade)
        )
        rule.error = f"Escriba una nota de {low_grade} a {high_grade}."
        rule.showErrorMessage = True
        add_rule(sheet, rule, column)


def read_template(source: str | Path | BinaryIO) -> pd.DataFrame:
    """Lee la hoja de estudiantes, sin filas vacías, lista para ``validate``.

    Copiada de pipelines/feature_pipeline/plantilla.py (línea 221) en respaldo-antes-de-limpieza.
    """
    table = pd.read_excel(source, sheet_name=DATA_SHEET)
    return table.dropna(how="all").reset_index(drop=True)

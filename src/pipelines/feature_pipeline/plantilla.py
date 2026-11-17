"""Plantilla de Excel para cargar estudiantes nuevos (Issue 64, fase 2).

Simula el archivo que llenaría una oficina de bienestar: una hoja de instrucciones, una hoja
``estudiantes`` con ``student_id`` y las 23 columnas originales de la UCI, y una hoja
``códigos`` con el significado de cada código (``conf/data_preparation/codigos_uci.json``).
Los menús y las reglas numéricas de Excel solo ayudan a llenar la
hoja (se saltan pegando valores); el chequeo que cuenta es ``preparacion.validate``.

Las filas de ejemplo son inventadas y sirven de archivo sintético para las pruebas y la demo.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO, Final

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter, quote_sheetname
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.worksheet import Worksheet

from desercion.experimento_a.datos import DATA_DIR
from pipelines.feature_pipeline.preparacion import (
    APPROVED_1ST,
    ENROLLED_1ST,
    EVALUATIONS_1ST,
    GRADE_1ST,
    GRADE_RANGES,
    ID,
    REQUIRED_COLUMNS,
    code_lists,
    read_official_codes,
)

DATA_SHEET: Final = "estudiantes"
INSTRUCTIONS_SHEET: Final = "instrucciones"
CODES_SHEET: Final = "códigos"
MAX_ROWS: Final = 1000  # filas de la hoja de datos con menús y reglas numéricas

# Conteos y otras columnas de números enteros: en Excel, enteros mayores o iguales a 0.
WHOLE_NUMBER_COLUMNS: Final = [
    "Application order",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    ENROLLED_1ST,
    EVALUATIONS_1ST,
    APPROVED_1ST,
    "Curricular units 1st sem (without evaluations)",
]

# Estudiante inventado de base; cada fila de ejemplo cambia algunos valores.
BASE_EXAMPLE: Final[dict[str, Any]] = {
    "Marital status": 1,
    "Application mode": 1,
    "Application order": 1,
    "Course": 9500,
    "Previous qualification": 1,
    "Previous qualification (grade)": 140.0,
    "Mother's qualification": 19,
    "Father's qualification": 19,
    "Mother's occupation": 5,
    "Father's occupation": 7,
    "Admission grade": 135.0,
    "Displaced": 1,
    "Gender": 0,
    "Age at enrollment": 19,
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
_CHANGES: Final[dict[int, dict[str, Any]]] = {
    # Válidas
    900001: {},
    900002: {
        "Gender": 1,
        "Course": 9119,
        "Age at enrollment": 24,
        "Application mode": 39,
        "Marital status": 2,
        APPROVED_1ST: 3,
        GRADE_1ST: 11.2,
    },
    900003: {
        "Course": 9147,
        "Previous qualification (grade)": 133.1,
        "Mother's qualification": 34,
        APPROVED_1ST: 5,
        GRADE_1ST: 12.0,
    },
    900004: {
        "Course": 9254,
        "Application mode": 2,
        "Curricular units 1st sem (credited)": 2,
        "Curricular units 1st sem (without evaluations)": 1,
        EVALUATIONS_1ST: 8,
        APPROVED_1ST: 2,
        GRADE_1ST: 10.5,
    },
    900005: {
        "Course": 9991,
        "Age at enrollment": 32,
        "Marital status": 4,
        "Application mode": 39,
        "Father's occupation": 0,
        ENROLLED_1ST: 5,
        EVALUATIONS_1ST: 5,
        APPROVED_1ST: 1,
        GRADE_1ST: 10.0,
    },
    900006: {
        "Course": 9853,
        "Gender": 1,
        "Displaced": 0,
        "Admission grade": 160.0,
        GRADE_1ST: 14.8,
    },
    900007: {"Course": 33, APPROVED_1ST: 4, GRADE_1ST: 12.4},
    900008: {
        "Course": 9773,
        "Application mode": 17,
        "Mother's occupation": 122,
        EVALUATIONS_1ST: 6,
        GRADE_1ST: 15.6,
    },
    # Inválidas: una por cada tipo de motivo de preparacion.validate
    900009: {"Admission grade": None},  # celda vacía
    900010: {"Age at enrollment": "diecinueve"},  # valor no numérico
    900011: {"Course": 171},  # código fuera de la lista (programa excluido)
    900012: {APPROVED_1ST: 7, EVALUATIONS_1ST: 8},  # regla C5: aprobadas mayor que inscritas
    900013: {APPROVED_1ST: 0, GRADE_1ST: 0.0},  # nota 0 en el primer semestre
    900014: {ENROLLED_1ST: 0, EVALUATIONS_1ST: 0, APPROVED_1ST: 0},  # 0 materias inscritas
}
EXAMPLE_ROWS: Final = [{ID: sid, **BASE_EXAMPLE, **changes} for sid, changes in _CHANGES.items()]

INSTRUCTIONS: Final = [
    "Plantilla para cargar estudiantes nuevos (simulación con datos públicos de la UCI)",
    "",
    "Para qué sirve: calcular el riesgo de que cada estudiante deserte en el segundo "
    "semestre, con los datos que hay al cerrar el primer semestre.",
    "",
    "Cómo llenarla",
    "1. Escriba un estudiante por fila en la hoja «estudiantes». No cambie los nombres ni el "
    "orden de las columnas.",
    "2. student_id: un número que identifique al estudiante. No lo repita.",
    "3. Columnas con lista desplegable: elija el código. Qué significa cada código está en la "
    "hoja «códigos». Los niveles educativos y las ocupaciones siguen los sistemas de Portugal "
    "(fuente: UCI); por ejemplo, allí la secundaria termina en el 12.º año. Elija la opción "
    "más cercana.",
    "4. Solo se pueden calificar estudiantes de los 16 programas de la hoja «códigos» (columna "
    "Course): el modelo solo aprendió de ellos.",
    "5. Conteos de materias, edad y orden de preferencia: números enteros, 0 o más. Materias "
    "inscritas en el primer semestre: al menos 1.",
    "6. Nota del primer semestre: de 0 a 20. Nota de admisión y nota previa: de 0 a 200.",
    "7. Desempleo, inflación y PIB: los indicadores del país en el año de ingreso.",
    "8. No deje celdas vacías.",
    "",
    "Qué pasa después",
    "- El programa vuelve a revisar todo, porque al pegar valores Excel no revisa las listas.",
    "- Las filas con problemas no se califican: se devuelven con el motivo, para corregirlas.",
    "- Un estudiante con nota 0 en el primer semestre no se califica: el modelo lo considera "
    "desertor del primer semestre.",
    "- El riesgo es una guía para priorizar llamadas, no un diagnóstico.",
    "",
    "Filas de ejemplo: los student_id 900001 a 900014 son inventados, y los seis últimos "
    "tienen errores a propósito. Bórrelos antes de cargar estudiantes reales.",
]


def write_template(
    target: str | Path | BinaryIO, rows: Sequence[Mapping[str, Any]] = EXAMPLE_ROWS
) -> None:
    """Escribe la plantilla en una ruta o en un buffer en memoria; nunca dentro de ``data/``."""
    if isinstance(target, str | Path) and Path(target).resolve().is_relative_to(DATA_DIR.resolve()):
        raise ValueError(f"La plantilla no se escribe dentro de data/: {target}")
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
    official = read_official_codes()
    for column, codes in code_lists().items():
        meaning = {entry["codigo"]: entry["significado"] for entry in official[column]}
        first = codes_sheet.max_row + 1
        for code in codes:
            codes_sheet.append([column, int(code), meaning[code]])
        source = f"{quote_sheetname(CODES_SHEET)}!$B${first}:$B${codes_sheet.max_row}"
        menu = DataValidation(type="list", formula1=source, allow_blank=True)
        menu.error = "Elija un código de la lista (ver la hoja «códigos»)."
        menu.showErrorMessage = True
        add_rule(sheet, menu, column)
    codes_sheet.protection.sheet = True  # sin contraseña: los menús toman de aquí sus opciones


def add_number_rules(sheet: Worksheet) -> None:
    """Enteros de 0 o más en los conteos (1 o más en las inscritas) y notas en su rango (C5)."""
    for column in WHOLE_NUMBER_COLUMNS:
        minimum = 1 if column == ENROLLED_1ST else 0
        rule = DataValidation(type="whole", operator="greaterThanOrEqual", formula1=str(minimum))
        rule.error = f"Escriba un número entero, {minimum} o más."
        rule.showErrorMessage = True
        add_rule(sheet, rule, column)
    for column, (low, high) in GRADE_RANGES.items():
        rule = DataValidation(
            type="decimal", operator="between", formula1=str(low), formula2=str(high)
        )
        rule.error = f"Escriba una nota de {low} a {high}."
        rule.showErrorMessage = True
        add_rule(sheet, rule, column)


def read_template(source: str | Path | BinaryIO) -> pd.DataFrame:
    """Lee la hoja de estudiantes, sin filas vacías, lista para ``preparacion.validate``."""
    table = pd.read_excel(source, sheet_name=DATA_SHEET)
    return table.dropna(how="all").reset_index(drop=True)

"""Rutas, grupos de variables y carga de datos del Experimento A.

Los grupos de variables salen de ``conf/data_preparation/experimento_a_features.json``.
Las secciones y decisiones citadas se refieren a ``docs/plan_accion_experimento_a.md``.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import pandas as pd

PROJECT_DIR: Final = Path(__file__).resolve().parents[3]
DATA_DIR: Final = PROJECT_DIR / "data"
FEATURES_FILE: Final = PROJECT_DIR / "conf/data_preparation/experimento_a_features.json"

# Sección 4, decisiones 2 y 3: variables de sí o no del primer semestre, vacías por diseño en
# el periodo 1. Van en el mismo orden que en la sección "booleanas" de la configuración.
BOOLEAN_FIRST_SEMESTER: Final = ["sin_evaluaciones_1er_sem", "tiene_materias_homologadas_1er_sem"]


def read_features_config() -> dict[str, Any]:
    """Lee la configuración de variables (conf/data_preparation/experimento_a_features.json)."""
    config: dict[str, Any] = json.loads(FEATURES_FILE.read_text(encoding="utf-8"))
    return config


def names_in(section: str) -> list[str]:
    """Nombres de las variables de una sección de la configuración, en su orden."""
    return [variable["nombre"] for variable in read_features_config()[section]]


@dataclass(frozen=True)
class FeatureSets:
    """Grupos de variables del modelo, en el orden de la configuración.

    Sección 4, decisión 1: las financieras solo entran al escenario B.
    Sección 4, decisiones 2 y 3: las del primer semestre quedan vacías en el periodo 1.
    """

    numeric_entry: list[str]
    numeric_first_semester: list[str]
    boolean: list[str]
    boolean_first_semester: list[str]
    categorical: list[str]
    financial: list[str]

    @property
    def first_semester(self) -> list[str]:
        """Variables del primer semestre (numéricas y de sí o no), vacías en el periodo 1."""
        return self.numeric_first_semester + self.boolean_first_semester


def load_feature_sets() -> FeatureSets:
    """Arma los grupos de variables y comprueba la lista de booleanas del primer semestre."""
    boolean = names_in("booleanas")
    found = [name for name in boolean if name in BOOLEAN_FIRST_SEMESTER]
    if found != BOOLEAN_FIRST_SEMESTER:
        raise ValueError(
            f"BOOLEAN_FIRST_SEMESTER no coincide con 'booleanas' de la configuración: {found}"
        )
    return FeatureSets(
        numeric_entry=names_in("numericas_ingreso"),
        numeric_first_semester=names_in("numericas_primer_semestre"),
        boolean=boolean,
        boolean_first_semester=list(BOOLEAN_FIRST_SEMESTER),
        categorical=names_in("categoricas"),
        financial=names_in("financieras_solo_sensibilidad"),
    )


def load_features(split: Literal["train", "test"]) -> pd.DataFrame:
    """Lee la base de variables del notebook 4.2 y pasa las financieras de sí o no a 0 y 1."""
    data = pd.read_parquet(DATA_DIR / f"04_feature/uci_features_{split}.parquet")
    financial = names_in("financieras_solo_sensibilidad")
    data[financial] = data[financial].astype(float)
    return data

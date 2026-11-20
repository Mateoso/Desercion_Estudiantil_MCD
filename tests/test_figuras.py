"""Pruebas mínimas del estilo común de las figuras del informe (Issue 74)."""

from pathlib import Path

import pandas as pd
import pytest
from matplotlib.figure import Figure

from desercion.figuras import OUTPUT_VARIABLE, format_decimal, save_figure

DATA = pd.DataFrame({"candidato": ["a", "b"], "valor": [0.1 + 0.2, 1 / 3]})


def small_figure() -> Figure:
    """Figura pequeña sin pyplot, para no depender de una pantalla."""
    figure = Figure(figsize=(2, 2))
    figure.add_subplot().plot([0, 1], [0, 1])
    return figure


def test_format_decimal() -> None:
    assert format_decimal(0.5, 1) == "0,5"
    assert format_decimal(-0.016, 3) == chr(0x2212) + "0,016"  # signo menos U+2212
    assert format_decimal(-0.0004, 3) == "0,000"


def test_save_figure_without_variable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(OUTPUT_VARIABLE, raising=False)
    monkeypatch.chdir(tmp_path)
    assert save_figure(small_figure(), "prueba", DATA) is None
    assert list(tmp_path.iterdir()) == []


def test_save_figure_with_variable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "figuras"
    monkeypatch.setenv(OUTPUT_VARIABLE, str(folder))
    assert save_figure(small_figure(), "prueba", DATA) == folder
    assert sorted(p.name for p in folder.iterdir()) == ["prueba.csv", "prueba.png", "prueba.svg"]
    # round_trip: el lector por defecto de pandas pierde el último dígito de algunos valores
    saved = pd.read_csv(folder / "prueba.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(saved, DATA, check_dtype=False, check_exact=True)


def test_save_figure_rejects_too_wide(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "figuras"
    monkeypatch.setenv(OUTPUT_VARIABLE, str(folder))
    wide = Figure(figsize=(20 / 2.54, 2))  # 20 cm, más que FULL_WIDTH_CM
    wide.add_subplot().plot([0, 1], [0, 1])
    with pytest.raises(ValueError, match="como máximo 16 cm"):
        save_figure(wide, "ancha", DATA)
    assert not folder.exists()


def test_save_figure_rejects_named_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(OUTPUT_VARIABLE, str(tmp_path))
    with pytest.raises(TypeError, match="reset_index"):
        save_figure(small_figure(), "prueba", DATA.set_index("candidato"))

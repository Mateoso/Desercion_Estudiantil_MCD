"""Estilo común de las figuras del informe final (Issue 74), para los Experimentos A y B.

Paleta Okabe-Ito (Okabe e Ito, 2008) con un color fijo por concepto, una sola tipografía sin
serifa (DejaVu Sans, que viene con matplotlib), coma decimal en las figuras y guardado opcional:
las figuras solo se guardan si la variable de entorno ``FIGURAS_INFORME`` indica una carpeta.
Todas se crean con uno de los dos anchos del informe, para que la letra de 9 puntos se mantenga.
"""

import io
import os
from pathlib import Path
from typing import Final

import matplotlib as mpl
import pandas as pd
from matplotlib import image
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

OUTPUT_VARIABLE: Final = "FIGURAS_INFORME"  # carpeta de destino; sin ella no se guarda nada
DPI: Final = 300
FONT: Final = "DejaVu Sans"
FULL_WIDTH_CM: Final = 16  # ancho de texto del informe
HALF_WIDTH_CM: Final = 8  # media columna
CM_PER_INCH: Final = 2.54
WIDTH_TOLERANCE: Final = 0.02  # el PNG puede medir hasta 2 % más que FULL_WIDTH_CM
# Signo menos tipográfico (U+2212). Con chr y no como texto: ruff --fix convierte el escape en
# el carácter y RUF001 lo rechaza.
MINUS_SIGN: Final = chr(0x2212)

# Un color fijo por concepto en todas las figuras (Parada A de la Issue 74)
COLORS: Final = {
    "modelo_elegido": "#0072B2",  # azul
    "sin_balanceo": "#56B4E9",  # azul cielo
    "con_balanceo": "#E69F00",  # naranja
    "regla_simple": "#009E73",  # verde azulado: alerta solo con notas o tasa de aprobación
    "azar": "#000000",  # negro, línea discontinua
    "psicosociales": "#CC79A7",  # púrpura rojizo
    "referencia": "#999999",  # gris neutro: diagonal, 0,5, cero, stacking
    "dropout": "#D55E00",  # bermellón (auditoría de la etiqueta)
    "enrolled": "#F0E442",  # amarillo, con borde fino
    "graduate": "#999999",  # gris
    "anotacion": "#444444",  # gris oscuro: textos y líneas de apoyo (umbral, rótulos)
    "relleno_neutro": "#E8E8E8",  # gris claro: cajas resaltadas de los diagramas
}

# La rejilla global queda activa; cada figura deja solo la del eje de valores y los diagramas
# la quitan.
STYLE: Final = {
    "font.family": "sans-serif",
    "font.sans-serif": [FONT],
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#555555",
    "axes.linewidth": 0.6,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#E3E3E3",
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.5,
    "legend.frameon": False,
    "figure.constrained_layout.use": True,  # todo cabe dentro del tamaño pedido
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "svg.fonttype": "path",  # texto como trazos: se ve igual sin la tipografía instalada
    "svg.hashsalt": "issue-74",  # identificadores fijos: el mismo SVG en cada corrida
}


def apply_style() -> None:
    """Aplica el estilo común a todas las figuras que se creen después."""
    mpl.rcParams.update(STYLE)


def figure_size(width_cm: float, height_cm: float) -> tuple[float, float]:
    """Tamaño en pulgadas para plt.subplots; el ancho es FULL_WIDTH_CM o HALF_WIDTH_CM."""
    return width_cm / CM_PER_INCH, height_cm / CM_PER_INCH


def format_decimal(value: float, decimals: int) -> str:
    """Número con coma decimal y signo menos tipográfico (U+2212).

    Si el valor redondeado es cero, va sin signo: -0.0004 con 3 decimales da "0,000".
    """
    text = f"{value:.{decimals}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text.replace("-", MINUS_SIGN).replace(".", ",")


def comma_formatter(decimals: int, suffix: str = "") -> FuncFormatter:
    """Formato de los ejes con coma decimal y una unidad opcional (por ejemplo " %")."""
    return FuncFormatter(lambda value, _: f"{format_decimal(value, decimals)}{suffix}")


def save_figure(figure: Figure, name: str, data: pd.DataFrame) -> Path | None:
    """Guarda la figura en PNG (300 dpi) y SVG, y en CSV los valores exactos que grafica.

    Antes de escribir nada, mide el ancho real del PNG y se detiene si pasa de FULL_WIDTH_CM
    (con WIDTH_TOLERANCE), para que la letra no se achique al insertarla en el informe; la
    medición se hace aunque ``FIGURAS_INFORME`` no esté definida.
    Solo guarda si ``FIGURAS_INFORME`` está definida; sin ella, la figura solo se muestra.
    El CSV usa punto decimal y precisión completa, para compararlo con el notebook de origen,
    y no guarda el índice: los nombres deben ir en columnas. Los metadatos no llevan fecha,
    para que dos corridas den los mismos archivos.
    """
    if not isinstance(data.index, pd.RangeIndex):
        raise TypeError(
            f"{name}: el índice de los datos no se guarda en el CSV; los nombres deben ir en "
            "columnas (usar reset_index)"
        )
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=DPI)
    png = buffer.getvalue()
    width_cm = image.imread(io.BytesIO(png)).shape[1] / DPI * CM_PER_INCH
    print(f"{name}: ancho real {format_decimal(width_cm, 1)} cm")
    if width_cm > FULL_WIDTH_CM * (1 + WIDTH_TOLERANCE):
        raise ValueError(
            f"{name} mide {width_cm:.1f} cm de ancho y debería medir como máximo "
            f"{FULL_WIDTH_CM} cm (más {WIDTH_TOLERANCE:.0%} de tolerancia)"
        )
    folder = os.environ.get(OUTPUT_VARIABLE)
    if not folder:
        print(f"{OUTPUT_VARIABLE} no está definida: {name} se muestra, pero no se guarda")
        return None
    destination = Path(folder).expanduser()
    destination.mkdir(parents=True, exist_ok=True)
    (destination / f"{name}.png").write_bytes(png)
    figure.savefig(destination / f"{name}.svg", metadata={"Date": None})
    data.to_csv(destination / f"{name}.csv", index=False, encoding="utf-8")
    print(f"{name}: PNG, SVG y CSV guardados en {destination}")
    return destination

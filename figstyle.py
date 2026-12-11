"""Shared plotting style for every figure in this project.

One place for colours, fonts and saving, so the whole figure set reads as one
system and nothing drifts between figures.

Colour convention, used consistently across all figures:

    blue   #257de0  - the AMP class, and the sequence models (CNN)
    orange #f47230  - the non-AMP class, and the composition-feature models
    grey   #666666  - a superseded or reference quantity (e.g. greedy clustering)

The two hues were checked for colour-vision safety rather than picked by eye:
worst-pair separation is dE 26.6 under protanopia and 35.2 for normal vision
(OKLab x100, target >= 8 and >= 15). Orange sits below 3:1 contrast on white,
so every orange mark also carries a text label and colour is never the only
channel.
"""

import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")

BLUE = "#257de0"
ORANGE = "#f47230"
GREY = "#666666"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

AMP = BLUE
NONAMP = ORANGE
SEQ = BLUE          # sequence models
COMP = ORANGE       # composition-feature models

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.9,
    "axes.titlecolor": INK,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": False,
    "legend.fontsize": 10,
    "lines.linewidth": 2.0,
    "axes.axisbelow": True,
})


def clean(ax, left=True, bottom=True, grid="y"):
    """Hairline, recessive chrome: no box, grid on one axis only."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    ax.grid(False)
    if grid in ("y", "both"):
        ax.grid(True, axis="y")
    if grid in ("x", "both"):
        ax.grid(True, axis="x")
    return ax


def save(fig, name):
    """Save as 200 dpi PNG (slides, README) and SVG (scalable)."""
    os.makedirs(FIGDIR, exist_ok=True)
    png = os.path.join(FIGDIR, name + ".png")
    svg = os.path.join(FIGDIR, name + ".svg")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {png}")
    print(f"  wrote {svg}")

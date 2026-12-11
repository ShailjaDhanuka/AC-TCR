"""
actcr.style -- one matplotlib style for every figure in the project.

Publication defaults: Arial, no bold, no figure-level titles, no explanatory
sub-captions. What is left on the axes is the data, the scale and the numbers
a reader needs to interpret them; everything else belongs in the caption.

Import and call apply_style() once, before any figure is built:

    from actcr.style import apply_style, COLORS, tidy, save
    apply_style()

Arial is the journal default and is present on Windows and macOS. On a Linux
box without it matplotlib falls back through the list and the figure still
renders -- it just renders in DejaVu Sans, so check before submitting.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

__all__ = ["apply_style", "COLORS", "INK", "MUTED", "GRID", "TR_C", "NTR_C",
           "SHIP_C", "tidy", "save", "DPI"]

# Okabe-Ito, safe for every common form of colour-vision deficiency and
# distinguishable in greyscale.
NTR_C = "#0072B2"      # bystander / non-tumour-reactive
TR_C = "#D55E00"       # reactive
SHIP_C = "#009E73"     # the shipped setting, in sweeps
INK = "#1f1f1f"
MUTED = "#5f5f5f"
GRID = "#ececec"

COLORS = {"reactive": TR_C, "bystander": NTR_C, "shipped": SHIP_C,
          "ink": INK, "muted": MUTED, "grid": GRID}

DPI = 300

# Point sizes. Journals typically want 5-7pt at final printed size; these are
# set for a figure placed at roughly its drawn width, and they are the only
# place to change type scale for the whole project.
FONT_SIZES = {
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "figure.titlesize": 9.5,
}


def apply_style() -> None:
    """Set the project-wide rcParams. Safe to call more than once."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans",
                            "Liberation Sans", "DejaVu Sans"],
        # Weight is never overridden per-call, so nothing comes out bold.
        "font.weight": "normal",
        "axes.titleweight": "normal",
        "axes.labelweight": "normal",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.dpi": DPI,
        # Keep text as text in vector output so a typesetter can restyle it.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        **FONT_SIZES,
    })


def tidy(ax, title=None, xlab=None, ylab=None) -> None:
    """Axis furniture. `title` is a short noun phrase or nothing at all.

    There is deliberately no `sub` argument: the explanatory line that used to
    sit under each panel title is caption material, not figure material.
    """
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, pad=6)
    if xlab:
        ax.set_xlabel(xlab)
    if ylab:
        ax.set_ylabel(ylab)


def save(fig, out, name: str) -> Path:
    """Write a figure at publication resolution and close it."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {name}")
    return path

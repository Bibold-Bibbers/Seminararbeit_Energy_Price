"""Shared look of the thesis figures (2026-12-10).

Figures are drawn at their printed size (TEXT_WIDTH = the LaTeX text width, A4 with 2.5 cm margins), so 8-9 pt in
matplotlib is 8-9 pt in the thesis. They carry no title and no source notes: the LaTeX caption holds both. The font
is Latin Modern Sans from the TeX installation (the thesis font family); without it matplotlib keeps its default.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

TEXT_WIDTH = 6.3  # inches (16 cm)
FONT_DIRS = [Path("/usr/local/texlive/2026basic/texmf-dist/fonts/opentype/public/lm")]


def use() -> None:
    """Set the thesis style for every figure drawn after this call."""
    found = False
    for d in FONT_DIRS:
        for name in ("lmsans10-regular.otf", "lmsans10-bold.otf", "lmsans10-oblique.otf"):
            if (d / name).exists():
                font_manager.fontManager.addfont(str(d / name))
                found = True
    if found:
        plt.rcParams.update({"font.family": "Latin Modern Sans", "mathtext.fontset": "custom",
                             "mathtext.rm": "Latin Modern Sans", "mathtext.it": "Latin Modern Sans:italic"})
    plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 8, "pdf.fonttype": 42, "axes.unicode_minus": False})

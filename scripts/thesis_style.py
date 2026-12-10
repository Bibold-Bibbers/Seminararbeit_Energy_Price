"""Shared look of the thesis figures (2026-12-10; one text size since the second pass of that day, Lukas).

Every figure is drawn at its printed size (TEXT_WIDTH = the LaTeX text width, A4 with 2.5 cm margins) and included
without scaling, so SIZE pt in matplotlib is SIZE pt in the thesis. Every text in every figure has the same size
(ticks, axis labels, legends, panel titles, value labels, map labels): scripts must not pass their own fontsize.
No title and no source notes in the image: the LaTeX caption holds both. Font: Latin Modern Sans from the TeX
installation (the thesis font family); without it matplotlib keeps its default.

The common grammar:
- text: INK for titles, legends and the values that matter, MUTED for axes, ticks and secondary labels
- axes: no frame, hairline grid on the value axis only, a baseline at zero, no tick marks
- legend: frameless, above the plot, flush with its left edge (legend_above)
- panel titles: bold, left, "(a) ..." when the caption refers to panels
- one colour per meaning in every figure (Lukas: "the colors should match everywhere"), the constants below: the
  electricity price is always PRICE (black), Germany and the model GERMANY / MODEL (blue), official figures REFERENCE,
  other countries CONTEXT, a technology always its FUEL colour (merit order and the redispatch maps alike, gas = the
  gas plant's cost), a price component always its COMPONENT colour, the grid (lines, network costs) teal
- maps: land LAND with white state borders (basemap), nothing outside Germany unless it carries data
"""
from pathlib import Path

import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib import font_manager

TEXT_WIDTH = 6.3  # inches (16 cm)
SIZE = 8  # pt, every text in every figure
FONT_DIRS = [Path("/usr/local/texlive/2026basic/texmf-dist/fonts/opentype/public/lm")]

INK, MUTED, FAINT, GRID = "#1d1d1b", "#5f5e59", "#a3a29c", "#e4e3df"
# Reference palette (dataviz skill, light mode), fixed order; the first three validate as all pairs
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", \
    "#6250d6"
RED = "#e34948"
REFERENCE = "#52514e"  # official / measured values (BNetzA)
CONTEXT = "#c9c8c0"  # bars and lines that are only context (other countries)
LAND, WATER = "#f1f0ec", "#ffffff"

# One colour per meaning (checked with the dataviz palette validator, light mode)
PRICE = INK  # the electricity price (day-ahead / wholesale): lines, markers, reference lines
GERMANY = MODEL = BLUE  # Germany among countries; the model against official figures
# Technologies in merit order position. Lignite, hard coal and gas interleave on the curve and pass as all pairs
# (CVD ΔE ≥ 11, normal ≥ 16.7); hard coal is the conventional dark (anthracite), "other" the conventional grey.
FUEL = {"Renewables": "#4a9b3f", "Waste": "#d55181", "Lignite": "#8f4c2a", "Hard coal": "#3b4250", "Gas": "#e0702f",
        "Oil & other": "#9a9993"}
GAS_LIGHT, CO2_LIGHT = "#f4b48a", "#fadcc8"  # the gas plant's cost split into fuel and CO2: tints of the gas colour
# Price components from the market to the state (adjacent pairs pass: CVD ΔE ≥ 14, normal ≥ 20)
COMPONENT = {"Energy & supply": "#e3a21a", "Network costs": "#1f9e89", "Taxes and levies (excl. VAT)": "#6a51b5",
             "VAT": "#a493e0"}
GRID_380, GRID_220 = "#13756a", "#86c9bd"  # the grid is teal, as the network costs


FONTS = {  # family -> (folder under FONT_DIRS[0].parent, files)
    "Latin Modern Sans": ("lm", ("lmsans10-regular.otf", "lmsans10-bold.otf", "lmsans10-oblique.otf")),
    "TeX Gyre Heros": ("tex-gyre", ("texgyreheros-regular.otf", "texgyreheros-bold.otf", "texgyreheros-italic.otf")),
}


def use(font: str = "Latin Modern Sans") -> None:
    """Set the thesis style for every figure drawn after this call. font: a key of FONTS (TeX Gyre Heros =
    Helvetica style, tried 2026-12-10 for the redesigned figures)."""
    folder, files = FONTS[font]
    found = False
    for name in files:
        f = FONT_DIRS[0].parent / folder / name
        if f.exists():
            font_manager.fontManager.addfont(str(f))
            found = True
    if found:
        plt.rcParams.update({"font.family": font, "mathtext.fontset": "custom", "mathtext.rm": font,
                             "mathtext.it": f"{font}:italic", "mathtext.bf": f"{font}:bold"})
    plt.rcParams.update({
        "font.size": SIZE, "axes.titlesize": SIZE, "axes.labelsize": SIZE, "xtick.labelsize": SIZE,
        "ytick.labelsize": SIZE, "legend.fontsize": SIZE, "legend.title_fontsize": SIZE, "figure.titlesize": SIZE,
        "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.titlepad": 5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": FAINT, "axes.linewidth": 0.6, "axes.labelpad": 4,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 3, "ytick.major.pad": 3,
        "legend.frameon": False, "legend.handlelength": 1.0, "legend.handleheight": 0.8, "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.5, "legend.borderaxespad": 0, "legend.borderpad": 0, "legend.labelspacing": 0.4,
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "patch.linewidth": 0,
        "axes.prop_cycle": cycler(color=[BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET]),
        "hatch.color": REFERENCE, "hatch.linewidth": 0.6,
        "pdf.fonttype": 42, "savefig.dpi": 300, "axes.unicode_minus": False,
    })


def legend_above(ax, handles, labels=None, ncol=None, pad: float = 0.08, **kw):
    """Legend above the axes, flush with its left edge; pad in inches between the legend and the axes top."""
    fig = ax.figure
    pos = ax.get_position()
    y = pos.y1 + pad / fig.get_figheight()
    if labels is not None:
        kw["labels"] = labels
    return fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(pos.x0, y), ncol=ncol or len(handles), **kw)


def hbar_axes(ax) -> None:
    """Horizontal bars: the grid on the x axis instead of y."""
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)


def baseline(ax) -> None:
    """A thin line at zero on the value axis (the bars stand on it)."""
    ax.axhline(0, color=FAINT, linewidth=0.6, zorder=1.5)


def basemap(ax, states) -> None:
    """German states as the map background: land LAND, white state borders (states: GeoDataFrame, map CRS)."""
    states.plot(ax=ax, color=LAND, edgecolor="none", rasterized=True)
    states.boundary.plot(ax=ax, color="white", linewidth=0.7, rasterized=True)
    ax.set_axis_off()

"""Annual day-ahead prices of Germany and its electrical neighbours, 2021-2025.

Source
- data/raw/Grosshandelspreise_Strom_2021_2026.csv: SMARD.de export "Großhandelspreise", resolution year
  (Bundesnetzagentur | SMARD.de, CC BY 4.0). Unweighted annual mean of the day-ahead prices per bidding zone.
  Dropped: the DE/AT/LU column (zone split in Oct 2018, empty here) and the year 2026 (not yet published).
  Some columns are single bidding zones, not countries: DK1/DK2, NO2, SE4, IT-North. CH and NO are not in the EU.

Output
- data/processed/wholesale_annual_neighbours.csv
- figures/wholesale_neighbours_ranking_2025.pdf   zones ranked by 2025 price, DE highlighted
- figures/wholesale_neighbours_trend.pdf          2021-2025 lines, DE and four contrasting markets highlighted
- figures/wholesale_neighbours_heatmap.pdf        zone x year table, coloured by price

Run:  .venv/bin/python scripts/plot_wholesale_comparison.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import thesis_style
from fetch_prices import FIG, GRID, OUT, RAW, TEXT, TEXT_2, style_axes
from thesis_style import TEXT_WIDTH

SRC = RAW / "Grosshandelspreise_Strom_2021_2026.csv"
MUTED, CONTEXT = "#898781", "#c3c2b7"
SOURCE_NOTE = ("Quelle: Bundesnetzagentur | SMARD.de (CC BY 4.0); ungewichteter Jahresmittelwert der "
               "Day-Ahead-Preise je Gebotszone.")

# SMARD column -> short display name
ZONES = {
    "Deutschland/Luxemburg": "DE-LU",
    "Belgien": "Belgium",
    "Dänemark 1": "Denmark (DK1)",
    "Dänemark 2": "Denmark (DK2)",
    "Frankreich": "France",
    "Niederlande": "Netherlands",
    "Norwegen 2": "Norway (NO2)",
    "Österreich": "Austria",
    "Polen": "Poland",
    "Schweden 4": "Sweden (SE4)",
    "Schweiz": "Switzerland",
    "Tschechien": "Czechia",
    "Italien (Nord)": "Italy (North)",
    "Slowenien": "Slovenia",
    "Ungarn": "Hungary",
}
NEIGHBOURS = "∅ Anrainer DE/LU"

# Highlighted markets: reference palette slots 1-5 in fixed order (validated, adjacent pairs pass; the lighter
# slots are below 3:1 on white, so every highlighted line carries a direct label).
HIGHLIGHT = {
    "DE-LU": "#2a78d6",
    "France": "#eb6834",       # nuclear
    "Sweden (SE4)": "#1baf7a",   # hydro / nuclear, Nordic market
    "Poland": "#eda100",            # coal
    "Italy (North)": "#e87ba4",   # gas, highest prices
}
DE_BLUE = HIGHLIGHT["DE-LU"]


def de(v: float, digits: int = 0) -> str:
    return f"{v:,.{digits}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def fmt(v: float, digits: int = 0) -> str:
    return f"{v:,.{digits}f}"


def load() -> pd.DataFrame:
    """Annual prices in €/MWh, index = year, columns = display names + neighbour average."""
    df = pd.read_csv(SRC, sep=";", decimal=",", na_values="-", encoding="utf-8-sig")
    df.columns = [c.replace(" [€/MWh] Berechnete Auflösungen", "") for c in df.columns]
    df.index = pd.to_datetime(df["Datum von"], format="%d.%m.%Y").dt.year
    df = df.rename(columns=ZONES)[list(ZONES.values()) + [NEIGHBOURS]]
    return df.dropna(how="all").astype(float)


def title(fig, height: float, head: str, sub: str):
    fig.suptitle(head, x=0.03, y=1 - 0.2 / height, ha="left", color=TEXT, fontsize=14, fontweight="bold")
    fig.text(0.03, 1 - 0.52 / height, sub, fontsize=10, color=TEXT_2)
    fig.text(0.03, 0.12 / height, SOURCE_NOTE, fontsize=7.5, color=MUTED, va="bottom")


def save(fig, name: str):
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def plot_ranking(df: pd.DataFrame, year: int = 2025, font: str = "TeX Gyre Heros", name: str | None = None):
    """Germany among its neighbours (Lukas 2026-12-10, redesigned like the gas figure). The 11 bordering zones and
    DE-LU ranked by price, with their mean; the three comparison zones apart below, so the mean line only covers the
    zones it is the mean of. Brackets: the neighbours above Germany all lie south or east, those below north or west."""
    thesis_style.use(font)
    ink, muted = thesis_style.INK, thesis_style.MUTED
    nb = df.loc[year, NEIGHBOURS]
    s = df.loc[year].drop(NEIGHBOURS)
    comparison = ["Italy (North)", "Hungary", "Slovenia"]  # not bordering DE-LU
    main = s.drop(comparison).sort_values(ascending=False)
    comp = s[comparison].sort_values(ascending=False)
    south_east = {"Poland", "Switzerland", "Austria", "Czechia"}
    above = list(main.index[: list(main.index).index("DE-LU")])
    below = list(main.index[list(main.index).index("DE-LU") + 1:])
    assert set(above) == south_east and len(main) == 12, (above, below)  # the split the brackets claim

    W, L, R, T, B = TEXT_WIDTH, 1.12, 1.22, 0.24, 0.04  # inches
    pitch, gap = 0.175, 0.36  # row pitch, extra space before the comparison group (holds the mean's label)
    rows = len(main) + len(comp)
    P = rows * pitch + gap
    H = T + P + B
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((L / W, B / H, 1 - (L + R) / W, P / H))
    y_main = -np.arange(len(main)) * pitch
    y_comp = y_main[-1] - gap - pitch * (1 + np.arange(len(comp)))
    ax.set_ylim(y_comp[-1] - pitch / 2, pitch / 2)
    xmax = 128.0
    ax.set_xlim(0, xmax)
    bh = pitch * 0.68
    label = {"DE-LU": "Germany (DE-LU)"}

    for ys, ser, group in ((y_main, main, "main"), (y_comp, comp, "comp")):
        for y, (z, v) in zip(ys, ser.items()):
            de = z == "DE-LU"
            colour = thesis_style.GERMANY if de else (thesis_style.CONTEXT if group == "main" else "#e6e5e0")
            ax.barh(y, v, height=bh, color=colour, linewidth=0, zorder=2)
            ax.text(v + 1.2, y, f"{v:.1f}", va="center", ha="left", zorder=4, color=thesis_style.GERMANY if de else
                    (ink if group == "main" else muted), fontweight="bold" if de else "normal",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4))  # readable where the mean line crosses
            ax.text(-2.0, y, label.get(z, z), va="center", ha="right", color=thesis_style.GERMANY if de else
                    (ink if group == "main" else muted), fontweight="bold" if de else "normal")

    # mean of the 11 neighbours, drawn over their rows only
    top, bot = y_main[0] + bh / 2, y_main[-1] - pitch * 0.55
    ax.plot([nb, nb], [bot, top], color=ink, lw=0.8, ls=(0, (3, 2)), zorder=3)
    ax.text(nb, bot - pitch * 0.05, f"Mean of the 11 neighbours: {nb:.1f}", ha="center", va="top")

    # the comparison group: separator and its name
    ysep = y_comp[0] + bh / 2 + 0.07
    ax.plot([-0.30 * xmax / (W - L - R) * (L - 0.05), xmax + 1.1 * xmax / (W - L - R) * 1.0], [ysep, ysep],
            color=thesis_style.GRID, lw=0.6, clip_on=False)

    # brackets on the right: where the neighbours above and below Germany lie
    x_br = xmax + 0.12 * xmax / (W - L - R)  # 0.12 in right of the plot
    tick = 0.05 * xmax / (W - L - R)
    def bracket(y0, y1, text, colour=muted):
        ax.plot([x_br - tick, x_br, x_br, x_br - tick], [y0, y0, y1, y1], color=colour, lw=0.6, clip_on=False)
        ax.text(x_br + 1.6 * tick, (y0 + y1) / 2, text, ha="left", va="center", color=colour, clip_on=False,
                linespacing=1.15)
    n_above = len(above)
    bracket(y_main[0] + bh / 2, y_main[n_above - 1] - bh / 2, "South and east\nneighbours")
    bracket(y_main[n_above + 1] + bh / 2, y_main[-1] - bh / 2, "North and west\nneighbours")
    bracket(y_comp[0] + bh / 2, y_comp[-1] - bh / 2, "For comparison,\nnot bordering\nGermany")

    fig.text(L / W, 1 - 0.06 / H, f"Mean day-ahead price {year}, €/MWh", ha="left", va="top", color=muted)
    ax.axis("off")
    for ys in (y_main, y_comp):  # baseline per group
        ax.plot([0, 0], [ys[-1] - bh / 2 - 0.02, ys[0] + bh / 2 + 0.02], color=thesis_style.FAINT, lw=0.6, zorder=3)

    fig.savefig(FIG / f"{name or f'wholesale_neighbours_ranking_{year}'}.pdf")
    plt.close(fig)


def plot_trend(df: pd.DataFrame):
    height = 6.2
    fig, ax = plt.subplots(figsize=(9, height))
    fig.subplots_adjust(left=0.08, right=0.8, top=1 - 1.05 / height, bottom=0.75 / height)
    years = df.index

    for z in df.columns.drop(NEIGHBOURS):
        if z not in HIGHLIGHT:
            ax.plot(years, df[z], color=CONTEXT, linewidth=1, zorder=1, solid_capstyle="round")
    # draw DE last so it sits on top
    for z in list(HIGHLIGHT)[::-1]:
        c = HIGHLIGHT[z]
        lw = 2.6 if z == "DE-LU" else 2
        ax.plot(years, df[z], color=c, linewidth=lw, zorder=3, solid_capstyle="round")
        ax.scatter(years, df[z], s=28, color=c, edgecolor="white", linewidth=1.5, zorder=4)

    # end labels, nudged apart so they don't collide
    end = {z: df[z].iloc[-1] for z in HIGHLIGHT}
    pos, min_gap, last = {}, 12, -np.inf
    for z in sorted(end, key=end.get):
        pos[z] = last = max(end[z], last + min_gap)
    for z in HIGHLIGHT:
        ax.annotate(f"{z}  {de(end[z])}", (years[-1], end[z]), xytext=(years[-1] + 0.18, pos[z]),
                    va="center", fontsize=9.5, color=TEXT, annotation_clip=False,
                    fontweight="bold" if z == "DE-LU" else "normal")
        ax.plot([years[-1] + 0.03, years[-1] + 0.15], [end[z], pos[z]], color=HIGHLIGHT[z], linewidth=1,
                clip_on=False)

    peak = df.loc[2022, "DE-LU"]
    ax.annotate(f"Energiekrise 2022\nDE-LU {de(peak)} €/MWh", (2022, peak), xytext=(2020.95, 290),
                fontsize=9, color=TEXT_2, va="bottom",
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))

    style_axes(ax)
    ax.set_xticks(years)
    ax.set_xlim(years[0] - 0.15, years[-1] + 0.05)
    ax.set_ylim(0, df.max().max() * 1.12)
    ax.set_ylabel("€/MWh", color=TEXT_2, fontsize=9.5)
    title(fig, height, "Day-Ahead-Preise 2021–2025: Deutschland und Nachbarmärkte",
          "Jahresmittel je Gebotszone; farbig: DE-LU und vier Märkte mit unterschiedlichem Erzeugungsmix; grau: übrige Zonen")
    save(fig, "wholesale_neighbours_trend")


def plot_heatmap(df: pd.DataFrame):
    t = df.T
    t = t.loc[t[t.columns[-1]].sort_values(ascending=False).index]  # sorted by latest year
    t = pd.concat([t.drop(NEIGHBOURS), t.loc[[NEIGHBOURS]]])
    height = 7.0
    fig, ax = plt.subplots(figsize=(8, height))
    fig.subplots_adjust(left=0.2, right=0.97, top=1 - 1.05 / height, bottom=0.55 / height)

    # sequential blue ramp (reference palette steps 100 -> 650)
    cmap = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#104281"])
    vals = t.values
    ax.imshow(vals, cmap=cmap, aspect="auto", vmin=40, vmax=310)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            ink = "white" if v > 150 else TEXT
            bold = t.index[i] == "DE-LU"
            ax.text(j, i, de(v), ha="center", va="center", fontsize=9.5, color=ink,
                    fontweight="bold" if bold else "normal")
    # white gaps between cells
    ax.set_xticks(np.arange(vals.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(vals.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.axhline(vals.shape[0] - 1.5, color=TEXT_2, linewidth=1.2)  # separates neighbour average
    ax.tick_params(which="both", length=0)
    ax.set_xticks(range(vals.shape[1]), t.columns, color=TEXT_2, fontsize=9.5)
    ax.set_yticks(range(vals.shape[0]), t.index, fontsize=9.5, color=TEXT)
    ax.xaxis.tick_top()
    for lbl in ax.get_yticklabels():
        if lbl.get_text() == "DE-LU":
            lbl.set_fontweight("bold")
    for s in ax.spines.values():
        s.set_visible(False)
    title(fig, height, "Day-Ahead-Jahresmittel je Gebotszone (€/MWh)",
          f"Sortiert nach {t.columns[-1]}; letzte Zeile: Ø der Anrainer von DE-LU laut SMARD")
    save(fig, "wholesale_neighbours_heatmap")


def summary(df: pd.DataFrame):
    zones = df.drop(columns=NEIGHBOURS)
    rows = []
    for y in df.index:
        s = zones.loc[y].sort_values(ascending=False)
        rows.append({"year": y, "DE-LU": s["DE-LU"], "neighbour_avg": df.loc[y, NEIGHBOURS],
                     "DE_minus_neighbours": s["DE-LU"] - df.loc[y, NEIGHBOURS],
                     "DE_rank_of": f"{list(s.index).index('DE-LU') + 1}/{len(s)}",
                     "min": f"{s.index[-1]} {s.iloc[-1]:.2f}", "max": f"{s.index[0]} {s.iloc[0]:.2f}",
                     "spread_max_min": s.iloc[0] - s.iloc[-1]})
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print("\nChange 2025 vs 2021 (€/MWh):")
    print((df.loc[2025] - df.loc[2021]).sort_values().round(2).to_string())


def main():
    df = load()
    df.rename_axis("year").to_csv(OUT / "wholesale_annual_neighbours.csv", float_format="%.2f")
    summary(df)
    plot_ranking(df)
    plot_trend(df)
    plot_heatmap(df)


if __name__ == "__main__":
    main()

"""Table figures: what the German household electricity price consists of, compared with the exchange price.

Input:  data/processed/household_price_breakdown_DE{_halfyear,}.csv (from scripts/household_price_breakdown.py)
Output: figures/household_price_table_DE.{png,pdf}          last 4 half-years, energy + network combined
        figures/household_price_table_DE_annual.{png,pdf}   last 4 years with Eurostat components,
                                                            energy & supply and network fees separate

Run:  .venv/bin/python scripts/plot_price_table.py
"""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

from fetch_prices import C_BLUE, C_ORANGE, FIG, GRID, OUT, TEXT, TEXT_2

MUTED, TINT = "#898781", "#f4f3ef"
N_PERIODS = 4  # most recent periods shown
GAP_COL = "Differenz Verbraucherpreis - Großhandel"


def rows(energy: list, levies: list) -> list:
    """(kind, label, CSV column). Kinds: group header, item, total, gap (spacer), bench (exchange price), ratio."""
    return [
        ("group", "Energie und Netz", None),
        *[("item", label, col) for label, col in energy],
        ("group", "Umlagen", None),
        *[("item", label, col) for label, col in levies],
        ("group", "Abgaben und Steuern", None),
        ("item", "Konzessionsabgabe", "Konzessionsabgabe"),
        ("item", "Stromsteuer", "Stromsteuer"),
        ("item", "Mehrwertsteuer (19 %)²", "Mehrwertsteuer (19 %)"),
        ("total", "Verbraucherpreis", "Verbraucherpreis"),
        ("gap", None, None),
        ("group", "Vergleich mit der Strombörse", None),
        ("bench", "Börsenstrompreis (Day-Ahead)³", "Großhandelspreis (Day-Ahead)"),
        ("item", "Differenz Verbraucherpreis − Börse", GAP_COL),
        ("ratio", "Verbraucherpreis ÷ Börsenpreis", None),
    ]


LEVIES = [("KWKG-Umlage", "KWKG-Umlage"), ("Offshore-Netzumlage", "Offshore-Netzumlage"),
          ("§19 StromNEV-Umlage", "§19 StromNEV-Umlage")]
NOTE_VAT = "² Berechnet als 19 % der Summe aller übrigen Bestandteile."
NOTE_EXCHANGE = [
    "³ Ungewichteter Mittelwert der stündlichen Day-Ahead-Preise (Gebotszone DE-LU). Kein Bestandteil des "
    "Verbraucherpreises, sondern Vergleichsgröße:",
    "   Versorger beschaffen den Großteil ihres Stroms vorab am Terminmarkt.",
]

TABLES = [
    {
        "csv": "household_price_breakdown_DE_halfyear.csv",
        "stem": "household_price_table_DE",
        "rows": rows([("Beschaffung, Vertrieb & Netzentgelte¹", "Energie + Netz")], LEVIES),
        "omitted": ["EEG-Umlage", "Umlage abschaltbare Lasten"],  # zero since 2023, listed in a footnote instead
        "label": lambda p, sep: f"{p[-1]}. Halbjahr{sep}{p[:4]}",
        "subtitle": "Deutschland, Haushalte mit 2.500–4.999 kWh/Jahr (Eurostat-Band DC), Preise je Halbjahr",
        "notes": [
            "¹ Eurostat weist Energie und Netz halbjährlich nur gemeinsam aus (Preis ohne Steuern und Abgaben): "
            "Strombeschaffung, Vertrieb, Marge und Netzentgelte.",
            NOTE_VAT, *NOTE_EXCHANGE,
            "EEG-Umlage seit 1. 7. 2022 abgeschafft und Umlage für abschaltbare Lasten ausgelaufen (beide 0 ct/kWh), "
            "daher nicht aufgeführt.",
            "Quellen: Eurostat (nrg_pc_204), Bundesnetzagentur | SMARD.de; eigene Berechnung.",
        ],
    },
    {
        "csv": "household_price_breakdown_DE.csv",
        "stem": "household_price_table_DE_annual",
        "rows": rows([("Energiebeschaffung & Vertrieb¹", "Energiebeschaffung & Vertrieb"),
                      ("Netzentgelte¹", "Netzentgelte")],
                     [("EEG-Umlage⁴", "EEG-Umlage"), *LEVIES]),
        "omitted": ["Umlage abschaltbare Lasten"],  # 0.003 ct in 2022, zero since 2023
        "label": lambda p, sep: str(p),
        "subtitle": "Deutschland, Haushalte mit 2.500–4.999 kWh/Jahr (Eurostat-Band DC), Jahreswerte",
        "notes": [
            "¹ Eurostat-Jahreskomponenten ohne Steuern und Abgaben: Energie und Versorgung (Strombeschaffung, "
            "Vertrieb, Marge) sowie Netzkosten.",
            NOTE_VAT, *NOTE_EXCHANGE,
            "⁴ Jahresmittel: zum 1. 7. 2022 abgeschafft (1. Halbjahr 2022: 3,72 ct/kWh). Umlage für abschaltbare "
            "Lasten (2022: 0,003 ct/kWh, seit 2023 ausgelaufen) nicht aufgeführt.",
            "Quellen: Eurostat (nrg_pc_204_c), Bundesnetzagentur | SMARD.de; eigene Berechnung.",
        ],
    },
]
HEIGHT = {"group": 0.8, "item": 1.0, "total": 1.15, "gap": 0.45, "bench": 1.0, "ratio": 1.0}
UNIT_IN, HEADER_IN, NOTE_LINE_IN = 0.314, 0.79, 0.16  # inches per row unit, above the table, per footnote line

VALUE_X = [0.48, 0.575, 0.67, 0.765]  # right edge of each period column
SHARE_X, BAR_X, BAR_W = 0.87, 0.88, 0.115


def de(v: float, digits: int = 2) -> str:
    return f"{v:.{digits}f}".replace(".", ",")


def draw(table: dict) -> None:
    df = pd.read_csv(OUT / table["csv"], index_col=0)
    df = df.dropna(subset=[c for k, _, c in table["rows"] if k == "item"]).tail(N_PERIODS)
    assert (df[table["omitted"]].abs() < 0.005).all().all(), "a levy left out of the table is not zero"
    parts = [c for kind, _, c in table["rows"] if kind == "item" and c != GAP_COL]
    assert ((df[parts].sum(axis=1) - df["Verbraucherpreis"]).abs() < 0.01).all(), "components do not add up"

    label = table["label"]
    latest = df.index[-1]
    consumer = df.at[latest, "Verbraucherpreis"]

    # Row centres from the row heights; y grows downwards
    table_rows = table["rows"]
    tops = pd.Series([HEIGHT[k] for k, _, _ in table_rows]).cumsum().shift(fill_value=0).tolist()
    centres = [t + HEIGHT[k] / 2 for t, (k, _, _) in zip(tops, table_rows)]
    bottom = tops[-1] + HEIGHT[table_rows[-1][0]]

    # Figure height from the number of rows and footnote lines, so row spacing is the same in every table
    n_note_lines = sum(n.count("\n") + 1 for n in table["notes"])
    footer_in = 0.3 + NOTE_LINE_IN * n_note_lines
    height_in = HEADER_IN + (bottom + 1.7) * UNIT_IN + footer_in
    fig, ax = plt.subplots(figsize=(10, height_in))
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom + 0.1, -1.6)
    ax.axis("off")

    # Highlight the most recent period and its share column
    left = VALUE_X[len(df) - 1] - 0.082
    ax.add_patch(Rectangle((left, -1.6), 1 - left, bottom + 1.6, color=TINT, zorder=0, linewidth=0))

    # Column headers
    for x, p in zip(VALUE_X, df.index):
        ax.text(x, -0.75, label(p, "\n"), ha="right", va="center", fontsize=9, fontweight="bold",
                color=TEXT if p == latest else TEXT_2, linespacing=1.3)
    ax.text(0, -0.5, "ct/kWh", ha="left", va="center", fontsize=9, color=TEXT_2)
    ax.text(BAR_X + BAR_W, -0.75, f"Anteil am Verbraucher-\npreis, {label(latest, ' ')}", ha="right",
            va="center", fontsize=8.5, color=TEXT_2, linespacing=1.3)
    ax.plot([0, 1], [-0.05, -0.05], color=TEXT_2, lw=0.8)

    for y, (kind, text, col) in zip(centres, table_rows):
        if kind == "gap":
            continue
        if kind == "group":
            ax.text(0, y + 0.12, text, ha="left", va="center", fontsize=9, fontweight="bold", color=TEXT_2)
            continue

        bold = kind == "total"
        size = 10.5 if bold else 10
        if bold:
            ax.plot([0, 1], [y - HEIGHT[kind] / 2, y - HEIGHT[kind] / 2], color=TEXT, lw=1.1)
        else:
            ax.plot([0.012, 1], [y + 0.5, y + 0.5], color=GRID, lw=0.7)
        ax.text(0 if bold else 0.012, y, text, ha="left", va="center", fontsize=size,
                fontweight="bold" if bold else "normal", color=TEXT)

        values = (df["Verbraucherpreis"] / df["Großhandelspreis (Day-Ahead)"]) if kind == "ratio" else df[col]
        for x, v in zip(VALUE_X, values):
            ax.text(x, y, f"{de(v, 1)}×" if kind == "ratio" else de(v), ha="right", va="center", fontsize=size,
                    fontweight="bold" if bold else "normal", color=TEXT)

        if kind in ("item", "total", "bench") and col != GAP_COL:
            share = df.at[latest, col] / consumer
            ax.text(SHARE_X, y, f"{de(share * 100, 1)} %", ha="right", va="center", fontsize=9, color=TEXT_2)
            ax.add_patch(Rectangle((BAR_X, y - 0.17), BAR_W, 0.34, color=GRID, linewidth=0))
            ax.add_patch(Rectangle((BAR_X, y - 0.17), BAR_W * share, 0.34, linewidth=0,
                                   color=C_BLUE if kind == "bench" else C_ORANGE))

    fig.suptitle("Was steckt im Strompreis der Haushalte?", x=0.03, y=1 - 0.18 / height_in, ha="left",
                 color=TEXT, fontsize=14, fontweight="bold")
    fig.text(0.03, 1 - 0.54 / height_in, table["subtitle"], fontsize=9.5, color=TEXT_2)
    fig.text(0.03, 0.15 / height_in, "\n".join(table["notes"]), fontsize=7.5, color=MUTED, va="bottom",
             linespacing=1.5)

    fig.subplots_adjust(left=0.03, right=0.97, top=1 - HEADER_IN / height_in, bottom=footer_in / height_in)
    FIG.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{table['stem']}.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    for table in TABLES:
        draw(table)


if __name__ == "__main__":
    main()

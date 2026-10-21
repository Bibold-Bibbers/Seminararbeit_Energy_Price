"""Stacked bar chart of taxes and levies in the German household electricity price (ct/kWh).

Usage: .venv/bin/python scripts/plot_levies.py [path/to/data.csv]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data-tOB6u.csv"

TEXT, TEXT_2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e4e3df"

# Bottom -> top of the stack. Categorical slots in fixed order.
PARTS = [
    ("EEG-Umlage", "EEG-Umlage", "#2a78d6"),
    ("KWKG", "KWKG-Umlage¹", "#eb6834"),
    ("Offshore-Netzumlage", "Offshore-Netzumlage", "#1baf7a"),
    ("§19 StromNEV-Umlage", "§19 StromNEV-Umlage", "#eda100"),
    ("Konzessionsabgabe", "Konzessionsabgabe", "#e87ba4"),
    ("Stromsteuer", "Stromsteuer", "#008300"),
    ("Mehrwertsteuer", "Mehrwertsteuer (VAT)", "#6250d6"),
]


def main():
    df = pd.read_csv(SRC).set_index("Berechnungsstichtag")
    # Umlage abschaltbare Lasten is ≤ 0.011 ct/kWh and ended 2022 – too thin to show on its own
    df["KWKG"] = df["KWKG-Umlage"] + df["Umlage abschaltbare Lasten"]
    years = df.index.tolist()

    fig, ax = plt.subplots(figsize=(10, 5.6))
    pos = pd.Series(0.0, index=df.index)
    neg = pd.Series(0.0, index=df.index)
    for col, label, color in PARTS:
        v = df[col]
        bottom = pos.where(v >= 0, neg)
        ax.bar(years, v, 0.72, bottom=bottom, color=color, edgecolor="white", linewidth=1.2, label=label)
        pos += v.clip(lower=0)
        neg += v.clip(upper=0)

    for year, total in df["Summe"].items():
        ax.text(year, pos[year] + 0.25, f"{total:.1f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold", color=TEXT)

    ax.text(2024.5, 15.4, "EEG-Umlage cut to 0 from 1 Jul 2022\n(financed from the federal budget since)",
            fontsize=8.5, color=TEXT_2, ha="center", va="bottom")

    ax.axhline(0, color=TEXT_2, lw=0.8)
    ax.set_xticks(years)
    ax.set_xlim(years[0] - 0.6, years[-1] + 0.6)
    ax.set_ylim(-0.4, 18.5)
    ax.set_ylabel("ct/kWh", color=TEXT_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)

    # legend reads top -> bottom like the stack
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False,
              fontsize=9, labelcolor=TEXT_2, handlelength=1.2, handleheight=1.2)

    fig.suptitle("Taxes and levies in the German household electricity price", x=0.01, ha="left",
                 color=TEXT, fontsize=13, fontweight="bold")
    ax.set_title("ct/kWh by year; number above bar = total", loc="left", color=TEXT_2, fontsize=9.5)
    fig.text(0.01, 0.01, "¹ incl. Umlage für abschaltbare Lasten (≤ 0.011 ct/kWh, ended 2022).",
             fontsize=7.5, color=MUTED)

    fig.tight_layout(rect=(0, 0.03, 1, 1))
    FIG.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"taxes_levies_DE.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()

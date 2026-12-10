"""German household price components 2022-2025 as a LaTeX table (booktabs) for the thesis.

Replaces the table image of plot_price_table.py in the thesis (2026-12-10): a real table is searchable, matches
the other tables and is in English. Same numbers: data/processed/household_price_breakdown_DE.csv
(household_price_breakdown.py). The caption and notes stay in the thesis.

Output: figures/household_price_table_DE_annual.tex (the tabular only; \\input it inside a table environment)
Run:    .venv/bin/python scripts/household_price_table_tex.py
"""
import pandas as pd

from fetch_prices import FIG, OUT

YEARS = [2022, 2023, 2024, 2025]
ROWS = [  # (kind, English label, CSV column)
    ("group", "Energy and network", None),
    ("item", "Energy procurement and supply", "Energiebeschaffung & Vertrieb"),
    ("item", "Network charges", "Netzentgelte"),
    ("group", "Levies", None),
    ("item", "EEG levy\\textsuperscript{a}", "EEG-Umlage"),
    ("item", "CHP levy (KWKG)", "KWKG-Umlage"),
    ("item", "Offshore grid levy", "Offshore-Netzumlage"),
    ("item", "§19 StromNEV levy", "§19 StromNEV-Umlage"),
    ("group", "Charges and taxes", None),
    ("item", "Concession fee", "Konzessionsabgabe"),
    ("item", "Electricity tax", "Stromsteuer"),
    ("item", "VAT (19\\,\\%)", "Mehrwertsteuer (19 %)"),
    ("total", "Household price", "Verbraucherpreis"),
    ("group", "Comparison with the wholesale market", None),
    ("item", "Day-ahead price\\textsuperscript{b}", "Großhandelspreis (Day-Ahead)"),
    ("item", "Household price minus day-ahead price", "Differenz Verbraucherpreis - Großhandel"),
    ("ratio", "Household price / day-ahead price", None),
]


def main() -> None:
    df = pd.read_csv(OUT / "household_price_breakdown_DE.csv", index_col="year").loc[YEARS]
    total = df["Verbraucherpreis"]
    lines = ["\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule",
             "ct/kWh & " + " & ".join(map(str, YEARS)) + " & Share 2025 \\\\", "\\midrule"]
    for kind, label, col in ROWS:
        if kind == "group":
            if lines[-1] != "\\midrule":
                lines.append("\\addlinespace")
            lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{label}}}}} \\\\")
            continue
        if kind == "ratio":
            vals = [f"{total[y] / df.loc[y, 'Großhandelspreis (Day-Ahead)']:.1f}$\\times$" for y in YEARS]
            lines.append(f"\\quad {label} & " + " & ".join(vals) + " & \\\\")
            continue
        vals = [f"{df.loc[y, col]:.2f}" for y in YEARS]
        share = "" if col.startswith("Differenz") else f"{df.loc[2025, col] / total[2025] * 100:.1f}\\,\\%"
        if kind == "total":
            lines += ["\\midrule", f"\\textbf{{{label}}} & " + " & ".join(f"\\textbf{{{v}}}" for v in vals)
                      + f" & \\textbf{{{share}}} \\\\", "\\midrule"]
        else:
            lines.append(f"\\quad {label} & " + " & ".join(vals) + f" & {share} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    lines = [l for i, l in enumerate(lines) if not (l == "\\addlinespace" and lines[i - 1] == "\\midrule")]
    (FIG / "household_price_table_DE_annual.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

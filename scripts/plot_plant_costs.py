"""German day-ahead price vs. the fuel and CO2 cost of 1 MWh of electricity from gas, hard coal and lignite plants,
2015-2025.

Per technology, with all quantities per MWh of electricity:
  fuel cost = fuel price (€/MWh_th, net calorific value Hi) / EFFICIENCY
  CO2 cost  = EUA price (€/t) * EMISSION_FACTOR (t CO2/MWh_th) / EFFICIENCY
Their sum is the short-run marginal cost without transport and other variable costs (EWI: 1.3-1.7 €/MWh_el and
0.5-1.25 €/MWh_th transport); the day-ahead price minus this sum is the clean spark (gas) or clean dark (coal) spread.

Assumptions (EWI Merit-Order Tool 2025)
- Gas (CCGT): TTF × 1.11 (Hs -> Hi), efficiency 50 %, 0.201 t CO2/MWh_th, as in plot_gas_plant_cost.py.
- Hard coal: World Bank "Coal, South African" (6,000 kcal/kg NAR, already Hi), efficiency 44 % = capacity-weighted
  mean of the hard coal units in the EWI merit order (43.9 %), 0.337 t CO2/MWh_th.
- Lignite: not traded, mined by the plant operators themselves, so there is no market price. Constant 3.10 €/MWh_th
  (EWI 2019; other studies 1.5-6.1), efficiency 40 % (EWI fleet mean 40.1 %), 0.404 t CO2/MWh_th.

Sources
- data/processed/fuel_co2_prices_annual.csv (fetch_fuel_co2_prices.py): TTF = IMF via FRED, coal = World Bank Pink
  Sheet, EUA = EEX German auctions, all converted with ECB reference rates
- Day-ahead DE: data/raw/wholesale_DE_long.csv (household_price_breakdown.py), unweighted annual mean, DE-AT-LU until
  30 Sep 2018. Bundesnetzagentur | SMARD.de via Energy-Charts.

Output
- data/processed/fuel_plant_costs_DE.csv: raw fuel and CO2 prices plus cost per MWh_el for each technology
- figures/plant_costs_vs_price_DE.pdf: three panels, fuel + CO2 cost bars vs. the day-ahead price
- figures/plant_costs_lines_DE.pdf: marginal cost of the three technologies and the day-ahead price in one chart

Run:  .venv/bin/python scripts/plot_plant_costs.py   (after fetch_fuel_co2_prices.py)
"""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from fetch_prices import FIG, OUT, TEXT, TEXT_2, style_axes
from household_price_breakdown import fetch_wholesale_de
from plot_gas_plant_cost import HS_PER_HI, YEARS

# colour, muted text and German number format of this figure (kept here since plot_gas_plant_cost.py was redesigned in
# English on 2026-12-10; this figure is not in the thesis)
C_CO2, MUTED = "#1baf7a", "#898781"


def de(v: float, digits: int = 0) -> str:
    return f"{v:,.{digits}f}".replace(",", " ").replace(".", ",").replace(" ", ".")

LIGNITE_FUEL = 3.10  # €/MWh_th, EWI (2019)

# key: (label, fuel column in €/MWh_th (Hi), efficiency, t CO2/MWh_th, colour, spread name)
# Colours as in the merit-order figure; gas/hard coal/lignite pass the palette validator as all pairs, each one
# also passes against the CO2 aqua. The electricity price is drawn in ink so it never competes with a fuel hue.
TECH = {
    "gas": ("Erdgas (GuD)", "gas_eur_mwh_th", 0.50, 0.201, "#eb6834", "clean_spark_spread"),
    "hard_coal": ("Steinkohle", "coal_eur_mwh_th", 0.44, 0.337, "#2a78d6", "clean_dark_spread"),
    "lignite": ("Braunkohle", "lignite_eur_mwh_th", 0.40, 0.404, "#8f4c2a", "clean_dark_spread"),
}


def build() -> pd.DataFrame:
    fc = pd.read_csv(OUT / "fuel_co2_prices_annual.csv", index_col="year")
    hourly = fetch_wholesale_de(refresh=False) * 10  # ct/kWh -> €/MWh
    df = pd.DataFrame({
        "day_ahead_eur_mwh": hourly.groupby(hourly.index.year).mean(),
        # raw prices as published, then converted to €/MWh_th
        "gas_ttf_usd_mmbtu": fc["gas_ttf_usd_mmbtu"],
        "gas_ttf_eur_mwh_hs": fc["gas_ttf_eur_mwh"],
        "coal_sa_usd_t": fc["coal_sa_usd_t"],
        "coal_sa_eur_t": fc["coal_sa_eur_t"],
        "eua_eur_t": fc["eua_de_eur_t"],
    }).loc[list(YEARS)]
    df["gas_eur_mwh_th"] = df["gas_ttf_eur_mwh_hs"] * HS_PER_HI
    df["coal_eur_mwh_th"] = fc["coal_sa_eur_mwh"]
    df["lignite_eur_mwh_th"] = LIGNITE_FUEL
    for key, (_, fuel, eta, ef, _, spread) in TECH.items():
        df[f"{key}_fuel_cost"] = df[fuel] / eta
        df[f"{key}_co2_cost"] = df["eua_eur_t"] * ef / eta
        df[f"{key}_marginal_cost"] = df[f"{key}_fuel_cost"] + df[f"{key}_co2_cost"]
        df[f"{key}_{spread}"] = df["day_ahead_eur_mwh"] - df[f"{key}_marginal_cost"]
    return df.rename_axis("year")


SOURCES = ("Quellen: Strom: Bundesnetzagentur | SMARD.de (bis 09/2018 Zone DE-AT-LU), ungewichtetes Jahresmittel; "
           "Gas: IMF (TTF) via FRED; Steinkohle: Weltbank\n(Pink Sheet, Südafrika FOB, 6.000 kcal/kg); "
           "Braunkohle: EWI (2019), konstant 3,10 €/MWh_th; CO₂: EEX, deutsche EUA-Primärauktionen; "
           "Umrechnung mit EZB-Referenzkursen.")


def assumptions() -> str:
    parts = [f"{label} {eta:.0%} / {de(ef, 3)} t CO₂".replace("%", " %")
             for label, _, eta, ef, _, _ in TECH.values()]
    return ("Kosten je MWh Strom = Brennstoffpreis (Heizwert) ÷ Wirkungsgrad + EUA-Preis × Emissionsfaktor ÷ "
            "Wirkungsgrad; ohne Transport- und sonstige variable Kosten.\nWirkungsgrad / Emissionsfaktor je MWh "
            "Brennstoff: " + ", ".join(parts) + " (EWI Merit-Order-Tool 2025).\n")


def plot_panels(df: pd.DataFrame):
    height = 6.6
    fig, axes = plt.subplots(1, 3, figsize=(13, height), sharey=True)
    fig.subplots_adjust(left=0.055, right=0.985, top=1 - 1.45 / height, bottom=1.3 / height, wspace=0.08)
    x = df.index.to_numpy()
    ymax = df[[f"{k}_marginal_cost" for k in TECH] + ["day_ahead_eur_mwh"]].max().max() * 1.1

    for ax, (key, (label, _, eta, _, color, _)) in zip(axes, TECH.items()):
        fuel, co2, total = df[f"{key}_fuel_cost"], df[f"{key}_co2_cost"], df[f"{key}_marginal_cost"]
        ax.bar(x, fuel, width=0.66, color=color, zorder=2)
        ax.bar(x, co2, width=0.66, bottom=fuel, color=C_CO2, zorder=2, edgecolor="white", linewidth=1.5)
        ax.plot(x, df["day_ahead_eur_mwh"], color=TEXT, linewidth=2, zorder=3)
        ax.scatter(x, df["day_ahead_eur_mwh"], s=34, color=TEXT, edgecolor="white", linewidth=1.5, zorder=4)
        for yr in (2022, 2025):  # above the price marker where the price is higher, so the two never touch
            p = df.loc[yr, "day_ahead_eur_mwh"]
            ax.text(yr, total[yr] + 4 if total[yr] > p + 8 or p > total[yr] + 40 else p + 9, de(total[yr]),
                    ha="center", va="bottom", fontsize=8.5, color=TEXT_2)
        style_axes(ax)
        ax.set_xticks(x[::2])
        ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
        ax.set_ylim(0, ymax)
        ax.set_title(f"{label}, Wirkungsgrad {eta:.0%}".replace("%", " %"), loc="left", fontsize=11,
                     color=TEXT, fontweight="bold")
    axes[0].set_ylabel("€ je MWh Strom", color=TEXT_2, fontsize=9.5)

    handles = [Line2D([], [], color=TEXT, linewidth=2, marker="o", markersize=6, markeredgecolor="white",
                      label="Day-Ahead-Strompreis DE (Jahresmittel)")]
    handles += [Patch(color=c, label=f"Brennstoff {lbl}") for lbl, _, _, _, c, _ in TECH.values()]
    handles += [Patch(color=C_CO2, label="CO₂-Kosten")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.045, 1 - 0.78 / height), ncol=5, frameon=False,
               fontsize=9.5, labelcolor=TEXT_2, handlelength=1.6, columnspacing=1.8)
    fig.suptitle("Strompreis vs. Brennstoff- und CO₂-Kosten von Gas-, Steinkohle- und Braunkohlekraftwerken",
                 x=0.022, y=1 - 0.2 / height, ha="left", color=TEXT, fontsize=14, fontweight="bold")
    fig.text(0.022, 1 - 0.55 / height, "Kosten für 1 MWh Strom in €/MWh, 2015–2025; Zahl über dem Balken = Summe "
             "2022 und 2025", fontsize=10, color=TEXT_2)
    fig.text(0.022, 0.12 / height, assumptions() + SOURCES, fontsize=7.3, color=MUTED, va="bottom", linespacing=1.5)
    fig.savefig(FIG / "plant_costs_vs_price_DE.pdf")
    plt.close(fig)


def plot_lines(df: pd.DataFrame):
    height = 6.4
    fig, ax = plt.subplots(figsize=(9, height))
    fig.subplots_adjust(left=0.08, right=0.83, top=1 - 1.25 / height, bottom=1.3 / height)
    x = df.index.to_numpy()

    series = [(df[f"{k}_marginal_cost"], c, lbl) for k, (lbl, _, _, _, c, _) in TECH.items()]
    series.append((df["day_ahead_eur_mwh"], TEXT, "Strompreis"))
    for y, color, _ in series:
        ax.plot(x, y, color=color, linewidth=2, zorder=3)
        ax.scatter(x, y, s=34, color=color, edgecolor="white", linewidth=1.5, zorder=4)

    # direct labels at the line ends, nudged apart where 2025 values sit close together
    ends = sorted(((y.iloc[-1], color, lbl) for y, color, lbl in series), key=lambda t: t[0])
    placed = []
    for v, color, lbl in ends:
        pos = max(v, placed[-1] + 12) if placed else v
        placed.append(pos)
        ax.annotate(f"{lbl} {de(v)}", (x[-1], v), xytext=(x[-1] + 0.3, pos), va="center", fontsize=9.5,
                    color=TEXT, annotation_clip=False)

    style_axes(ax)
    ax.set_xticks(x)
    ax.set_xlim(x[0] - 0.4, x[-1] + 0.2)
    ax.set_ylim(0, max(y.max() for y, _, _ in series) * 1.08)
    ax.set_ylabel("€ je MWh Strom", color=TEXT_2, fontsize=9.5)

    handles = [Line2D([], [], color=c, linewidth=2, marker="o", markersize=6, markeredgecolor="white",
                      label=f"Grenzkosten {lbl}" if c != TEXT else "Day-Ahead-Strompreis DE")
               for _, c, lbl in series]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, fontsize=9,
              labelcolor=TEXT_2, handlelength=1.6, columnspacing=1.4, borderaxespad=0.4)
    fig.suptitle("Grenzkosten fossiler Kraftwerke vs. Strompreis", x=0.03,
                 y=1 - 0.2 / height, ha="left", color=TEXT, fontsize=14, fontweight="bold")
    fig.text(0.03, 1 - 0.52 / height, "Brennstoff- + CO₂-Kosten für 1 MWh Strom und Day-Ahead-Jahresmittel "
             "in €/MWh", fontsize=10, color=TEXT_2)
    fig.text(0.03, 0.12 / height, assumptions() + SOURCES, fontsize=6.3, color=MUTED, va="bottom", linespacing=1.5)
    fig.savefig(FIG / "plant_costs_lines_DE.pdf")
    plt.close(fig)


def main():
    df = build()
    df.to_csv(OUT / "fuel_plant_costs_DE.csv", float_format="%.2f")
    cols = ["day_ahead_eur_mwh"] + [f"{k}_{p}" for k in TECH for p in ("fuel_cost", "co2_cost", "marginal_cost")]
    print(df[cols].round(1).to_string())
    plot_panels(df)
    plot_lines(df)


if __name__ == "__main__":
    main()

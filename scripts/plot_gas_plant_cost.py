"""German day-ahead price vs. the gas and CO2 cost of producing 1 MWh of electricity in a gas power plant, 2015-2025.

Fuel cost  = TTF gas price (€/MWh, gross calorific value Hs) * HS_PER_HI / EFFICIENCY
CO2 cost   = EUA price (€/t) * EMISSION_FACTOR / EFFICIENCY
Both are per MWh of electricity. Their sum is the short-run marginal cost of the plant without transport and other
variable costs (~2 €/MWh); the electricity price minus this sum is the clean spark spread.

Assumptions (EWI Merit-Order Tool 2025, see TASK.md)
- EFFICIENCY 50 % (net calorific value): combined-cycle gas plant; the capacity-weighted mean of German CCGT units
  in the EWI plant list is 48.7 %.
- EMISSION_FACTOR 0.201 t CO2 per MWh gas (net calorific value).
- HS_PER_HI 1.11: TTF is quoted per MWh gross calorific value, efficiency and emission factor refer to net.

Sources
- data/processed/fuel_co2_prices_annual.csv (fetch_fuel_co2_prices.py): TTF = IMF via FRED, EUA = EEX German auctions
- Day-ahead DE: data/raw/wholesale_DE_long.csv (household_price_breakdown.py), unweighted annual mean, DE-AT-LU until
  30 Sep 2018. Bundesnetzagentur | SMARD.de via Energy-Charts.

Output
- data/processed/gas_plant_cost_vs_price_DE.csv
- figures/gas_plant_cost_vs_price_DE.pdf

Run:  .venv/bin/python scripts/plot_gas_plant_cost.py
"""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from fetch_prices import FIG, OUT, TEXT, TEXT_2, style_axes
from household_price_breakdown import fetch_wholesale_de
import thesis_style
from thesis_style import TEXT_WIDTH

EFFICIENCY = 0.50
EMISSION_FACTOR = 0.201
HS_PER_HI = 1.11
YEARS = range(2015, 2026)  # 2026 not complete

# Reference palette slots 1-3 (validated as all pairs); CO2 aqua is below 3:1 on white, so the legend names it
C_POWER, C_GAS, C_CO2 = "#2a78d6", "#eb6834", "#1baf7a"
def fmt(v: float, digits: int = 0) -> str:
    return f"{v:,.{digits}f}"


def build() -> pd.DataFrame:
    fc = pd.read_csv(OUT / "fuel_co2_prices_annual.csv", index_col="year")
    hourly = fetch_wholesale_de(refresh=False) * 10  # ct/kWh -> €/MWh
    df = pd.DataFrame({
        "ttf_eur_mwh_hs": fc["gas_ttf_eur_mwh"],
        "eua_eur_t": fc["eua_de_eur_t"],
        "day_ahead_eur_mwh": hourly.groupby(hourly.index.year).mean(),
    }).loc[list(YEARS)]
    df["gas_cost"] = df["ttf_eur_mwh_hs"] * HS_PER_HI / EFFICIENCY
    df["co2_cost"] = df["eua_eur_t"] * EMISSION_FACTOR / EFFICIENCY
    df["marginal_cost"] = df["gas_cost"] + df["co2_cost"]
    df["clean_spark_spread"] = df["day_ahead_eur_mwh"] - df["marginal_cost"]
    return df.rename_axis("year")


def plot(df: pd.DataFrame):
    thesis_style.use()
    height = 3.4
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, height))
    fig.subplots_adjust(left=0.09, right=0.98, top=1 - 0.4 / height, bottom=0.35 / height)
    x = df.index.to_numpy()

    ax.bar(x, df["gas_cost"], width=0.62, color=C_GAS, zorder=2)
    ax.bar(x, df["co2_cost"], width=0.62, bottom=df["gas_cost"], color=C_CO2, zorder=2,
           edgecolor="white", linewidth=1.5)  # 2px surface gap between the stacked segments
    ax.plot(x, df["day_ahead_eur_mwh"], color=C_POWER, linewidth=2, zorder=3)
    ax.scatter(x, df["day_ahead_eur_mwh"], s=40, color=C_POWER, edgecolor="white", linewidth=1.5, zorder=4)

    # selective labels: bar totals above the bars, the electricity price only where it is the story
    for yr, r in df.iterrows():
        top = max(r["marginal_cost"], r["day_ahead_eur_mwh"])
        ax.text(yr, r["marginal_cost"] + 4 if r["marginal_cost"] >= r["day_ahead_eur_mwh"] else top + 9,
                fmt(r["marginal_cost"]), ha="center", va="bottom", fontsize=7.5, color=TEXT_2)
    for yr in (2022, 2025):
        p = df.loc[yr, "day_ahead_eur_mwh"]
        ax.annotate(fmt(p), (yr, p), xytext=(yr + 0.16, p), va="center", fontsize=8.5, color=TEXT,
                    fontweight="bold")

    style_axes(ax)
    ax.set_xticks(x)
    ax.set_xlim(x[0] - 0.6, x[-1] + 0.9)
    ax.set_ylim(0, df[["marginal_cost", "day_ahead_eur_mwh"]].max().max() * 1.12)
    ax.set_ylabel("€ per MWh of electricity", color=TEXT_2, fontsize=8.5)

    handles = [Line2D([], [], color=C_POWER, linewidth=2, marker="o", markersize=6, markeredgecolor="white",
                      label="Day-ahead price DE (annual mean)"),
               Patch(color=C_GAS, label="Gas cost"), Patch(color=C_CO2, label="CO$_2$ cost")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8.5,
              labelcolor=TEXT_2, handlelength=1.6, columnspacing=1.8, borderaxespad=0.4)

    fig.savefig(FIG / "gas_plant_cost_vs_price_DE.pdf")
    plt.close(fig)


def main():
    df = build()
    df.to_csv(OUT / "gas_plant_cost_vs_price_DE.csv", float_format="%.2f")
    print(df.round(1).to_string())
    plot(df)


if __name__ == "__main__":
    main()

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
- data/processed/fuel_co2_prices_annual.csv and _monthly.csv (fetch_fuel_co2_prices.py): TTF = IMF via FRED, EUA = EEX
  auctions (annual: German auctions; monthly: all EEX auctions, within 0.75 €/t of the German annual means)
- Day-ahead DE: data/raw/wholesale_DE_long.csv (household_price_breakdown.py), unweighted annual / monthly mean, DE-AT-LU until
  30 Sep 2018. Bundesnetzagentur | SMARD.de via Energy-Charts.

Output
- data/processed/gas_plant_cost_vs_price_DE.csv          annual (the numbers in the thesis text)
- data/processed/gas_plant_cost_vs_price_DE_monthly.csv  monthly, 2015-01 to 2025-12 (the figure)
- figures/gas_plant_cost_vs_price_DE.pdf                 monthly lines (since 2026-12-10, Lukas; before: annual bars)

Run:  .venv/bin/python scripts/plot_gas_plant_cost.py
"""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from fetch_prices import FIG, OUT
from household_price_breakdown import fetch_wholesale_de
import thesis_style
from thesis_style import MUTED, TEXT_WIDTH

EFFICIENCY = 0.50
EMISSION_FACTOR = 0.201
HS_PER_HI = 1.11
YEARS = range(2015, 2026)  # 2026 not complete

C_GAS = thesis_style.FUEL["Gas"]  # the gas colour of every thesis figure; the price is thesis_style.PRICE
CO2_BAND = "#f6c4a2"  # tint of the gas colour: the CO2 part of the gas plant's cost
GAS_FILL = "#fdf0e7"  # very light tint under the cost line (approved version of 2026-12-10)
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


def build_monthly() -> pd.DataFrame:
    """The same quantities per month, 2015-01 to 2025-12 (day-ahead: mean of the hours of the month, local time)."""
    fc = pd.read_csv(OUT / "fuel_co2_prices_monthly.csv", index_col="month")
    fc.index = pd.PeriodIndex(fc.index, freq="M")
    hourly = fetch_wholesale_de(refresh=False) * 10  # ct/kWh -> €/MWh
    hourly.index = hourly.index.tz_convert("Europe/Berlin")
    df = pd.DataFrame({
        "ttf_eur_mwh_hs": fc["gas_ttf_eur_mwh"],
        "eua_eur_t": fc["eua_eur_t"],
        "day_ahead_eur_mwh": hourly.groupby(hourly.index.to_period("M")).mean(),
    }).loc[f"{YEARS[0]}-01":f"{YEARS[-1]}-12"]
    assert len(df) == 12 * len(YEARS) and df.notna().all().all(), "a month is missing"
    df["gas_cost"] = df["ttf_eur_mwh_hs"] * HS_PER_HI / EFFICIENCY
    df["co2_cost"] = df["eua_eur_t"] * EMISSION_FACTOR / EFFICIENCY
    df["marginal_cost"] = df["gas_cost"] + df["co2_cost"]
    df["clean_spark_spread"] = df["day_ahead_eur_mwh"] - df["marginal_cost"]
    return df.rename_axis("month")


def plot(df: pd.DataFrame, font: str = "TeX Gyre Heros", name: str = "gas_plant_cost_vs_price_DE",
         gas_fill: str | None = GAS_FILL):
    """Monthly lines, 2015-2025 (Lukas 2026-12-10: "crazy good", for the paper): the day-ahead price (black, as every
    price in the thesis) and the gas plant's variable cost (gas orange), the cost split into fuel and CO2 as light
    areas beneath it. Lines named where they peak (no legend), the few values the text uses, one event."""
    thesis_style.use(font)
    ink, muted = thesis_style.INK, thesis_style.MUTED
    W, H = TEXT_WIDTH, 3.0
    L, R, T, B = 0.36, 0.06, 0.26, 0.26  # inches
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((L / W, B / H, 1 - (L + R) / W, 1 - (T + B) / H))

    t = df.index.year + (df.index.month - 0.5) / 12  # month midpoints in years
    gas, cost, price = df["gas_cost"].to_numpy(), df["marginal_cost"].to_numpy(), df["day_ahead_eur_mwh"].to_numpy()
    if gas_fill:
        ax.fill_between(t, 0, gas, color=gas_fill, linewidth=0, zorder=1)
    ax.fill_between(t, gas, cost, color=CO2_BAND, linewidth=0, zorder=1)  # the CO2 part of the cost: a band
    ax.plot(t, cost, color=C_GAS, lw=1.3, zorder=3, solid_joinstyle="round")
    ax.plot(t, price, color=ink, lw=1.3, zorder=4, solid_joinstyle="round")

    # axes: years labelled in the middle of each year, ticks at the year boundaries; unit above the value axis
    ax.set_xlim(YEARS[0], YEARS[-1] + 1)
    ax.set_xticks(range(YEARS[0], YEARS[-1] + 2), [])
    ax.set_xticks([y + 0.5 for y in YEARS], [str(y) for y in YEARS], minor=True)
    ax.tick_params(axis="x", which="major", length=3, width=0.6, color=thesis_style.FAINT)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_ylim(0, 600)
    ax.set_yticks(range(0, 601, 100))
    fig.text(L / W, 1 - 0.1 / H, "€ per MWh of electricity", ha="left", va="top", color=muted)
    thesis_style.baseline(ax)

    def at(year: int, month: int) -> tuple[float, pd.Series]:
        r = df.loc[pd.Period(f"{year}-{month:02d}", freq="M")]
        return year + (month - 0.5) / 12, r

    def dot(x, y, c):
        ax.scatter([x], [y], s=14, color=c, edgecolor="white", linewidth=0.9, zorder=6)

    # the lines, named at their peak (August 2022)
    peak = df["marginal_cost"].idxmax()
    x_pk, r_pk = at(peak.year, peak.month)
    dot(x_pk, r_pk["marginal_cost"], C_GAS)
    ax.text(x_pk + 0.16, r_pk["marginal_cost"], f"Variable cost of a gas plant", color=C_GAS, fontweight="bold",
            va="center")
    ax.text(x_pk + 0.16, r_pk["marginal_cost"] - 26, f"{fmt(r_pk['marginal_cost'])} €/MWh in {peak.strftime('%B %Y')}",
            color=C_GAS, va="center")
    p_pk = df["day_ahead_eur_mwh"].idxmax()
    x_pp, r_pp = at(p_pk.year, p_pk.month)
    dot(x_pp, r_pp["day_ahead_eur_mwh"], ink)
    ax.text(x_pp + 0.16, r_pp["day_ahead_eur_mwh"] - 12, "Day-ahead price", color=ink, fontweight="bold",
            va="center")
    ax.text(x_pp + 0.16, r_pp["day_ahead_eur_mwh"] - 38, f"{fmt(r_pp['day_ahead_eur_mwh'])} €/MWh in {p_pk.strftime('%B %Y')}",
            color=ink, va="center")

    # the CO2 band, named once where it is widest, with a short leader from above
    xs, rs = at(2023, 9)
    ax.annotate("of which CO$_2$", (xs, rs["gas_cost"] + rs["co2_cost"] * 0.5), xytext=(xs - 0.05, 215), ha="center",
                va="bottom", color=C_GAS, arrowprops=dict(arrowstyle="-", color=C_GAS, lw=0.6, shrinkA=1, shrinkB=0))

    # the low of the pandemic spring and one event
    low = df.loc[:"2020-12", "day_ahead_eur_mwh"].idxmin()
    x_lo, r_lo = at(low.year, low.month)
    dot(x_lo, r_lo["day_ahead_eur_mwh"], ink)
    ax.annotate(f"{fmt(r_lo['day_ahead_eur_mwh'])} €/MWh in {low.strftime('%B %Y')}", (x_lo, r_lo["day_ahead_eur_mwh"]),
                xytext=(x_lo, 118), ha="center", va="bottom", color=ink,
                arrowprops=dict(arrowstyle="-", color=muted, lw=0.6, shrinkA=1, shrinkB=3))
    x_inv = 2022 + (31 + 23.5) / 365
    ax.plot([x_inv, x_inv], [0, 560], color=muted, lw=0.6, ls=(0, (2, 2)), zorder=2)
    ax.text(x_inv - 0.08, 560, "Russia invades\nUkraine", ha="right", va="top", color=muted, linespacing=1.1)

    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def main():
    df = build()
    df.to_csv(OUT / "gas_plant_cost_vs_price_DE.csv", float_format="%.2f")
    print(df.round(1).to_string())
    m = build_monthly()
    m.to_csv(OUT / "gas_plant_cost_vs_price_DE_monthly.csv", float_format="%.2f")
    plot(m)


if __name__ == "__main__":
    main()

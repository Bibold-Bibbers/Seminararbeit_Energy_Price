"""Merit order of the German power plant fleet 2025: marginal cost per block, sorted, with renewables and load.

Sources
- Conventional plants: EWI Merit-Order Tool 2025 (Institute of Energy Economics at the University of Cologne,
  version 2025.0, Oct 2025) with its default assumptions. Plant fleet from the BNetzA Marktstammdatenregister as of
  1 Jul 2025, without grid/capacity reserve and storage; capacity reduced by average non-availability.
  data/raw/ewi_merit_order_tool_2025/ holds the original .xlsm and documentation plus two tables copied from it:
    merit_order_2025.csv  sheet "Merit Order" (648 blocks incl. the aggregated units < 10 MW without MaStR number)
    plant_list_2025.csv   sheet "Power Plant List" (691 units incl. 43 reserve units, with efficiencies)
- Renewables and load: mean 2025 feed-in (wind, solar, biomass, hydro, geothermal) and grid load, Energy-Charts API
  (Fraunhofer ISE), public net generation, 15-min.
- Day-ahead prices 2025: data/raw/wholesale_DE-LU.csv (Bundesnetzagentur | SMARD.de, via Energy-Charts).

Checks run every time
- The EWI marginal costs and available capacities are recomputed from the plant list with the documented formula
  MC = (fuel + transport) / efficiency + CO2 price * emission factor / efficiency + other variable costs
  and must match the merit-order table. The emission factors are stored more precisely in the tool than the
  documentation shows (0.201 gas, 0.337 hard coal, 0.404 lignite, 0.214 other).
- Plausibility: every hour of 2025 is valued on the curve at the actual conventional generation; the mean of these
  model prices is compared with the actual day-ahead average.

Output: figures/merit_order_DE_2025.pdf

Run:  .venv/bin/python scripts/plot_merit_order.py   (use --refresh to re-download the Energy-Charts data)
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory

import thesis_style
from fetch_prices import FIG, GRID, RAW, TEXT, TEXT_2, get_json
from thesis_style import TEXT_WIDTH

EWI_DIR = RAW / "ewi_merit_order_tool_2025"
POWER_API = "https://api.energy-charts.info/public_power"
RENEWABLES = ["Wind onshore", "Wind offshore", "Solar", "Biomass", "Hydro Run-of-River", "Hydro water reservoir",
              "Geothermal"]
CONVENTIONAL = ["Fossil brown coal / lignite", "Fossil hard coal", "Fossil gas", "Fossil coal-derived gas",
                "Fossil oil", "Waste", "Others"]
MIN_HEIGHT = 6  # €/MWh; renewables and waste (0-1 €/MWh) are drawn this high so they stay visible
TOP_IN, PLOT_IN, AXIS_IN = 0.4, 2.9, 1.0  # inches: legend, plot, axis + brackets (drawn at printed size)

# EWI default assumptions (tool sheet "Start", documentation tables 1-6)
EUA = 69.35  # €/t CO2
FUEL = {"Lignite": 3.10, "Coal": 14.30 + 1.25, "Natural Gas": 40.19 + 0.50, "Oil": 95.59 + 0.30,
        "Other": 95.59, "Waste": 0.0}  # €/MWh_th incl. transport, by primary energy carrier
EMISSION = {"Lignite": 0.404, "Coal": 0.337, "Natural Gas": 0.201, "Oil": 0.28, "Other": 0.214, "Waste": 0.0}
OTHER_VAR = {"Lignite": 1.7, "Coal": 1.3, "CCGT": 1.5, "OCGT": 1.0, "Oil": 1.0, "Other": 1.0, "Waste": 1.0}
UNAVAILABLE = {"Lignite": 0.13, "Coal": 0.20, "CCGT": 0.13, "OCGT": 0.13, "Oil": 0.15, "Other": 0.15, "Waste": 0.15}

# Display group per EWI plant type, in merit-order position. Colours follow energy conventions and were checked with
# the dataviz palette validator: every neighbouring pair passes, and lignite, hard coal and gas (which interleave)
# pass as all pairs; all colours >= 3:1 against white.
GROUPS = {
    "Renewables": "#008300",
    "Waste": "#d55181",
    "Lignite": "#8f4c2a",
    "Hard coal": "#2a78d6",
    "Gas": "#eb6834",
    "Oil & other": "#6250d6",
}
EWI_TYPE = {"Waste": "Waste", "Lignite": "Lignite", "Coal": "Hard coal", "CCGT": "Gas", "OCGT": "Gas",
            "Oil": "Oil & other", "Other": "Oil & other"}

CAP, CUM, MC = ("Mean Available Net Nominal Capacity [MW]", "Cumulated Available Net Nominal Capacity [MW]",
                "Marginal Costs [EUR/MWhel]")


def fmt(v: float, digits: int = 1) -> str:
    return f"{v:,.{digits}f}"


def load_ewi() -> tuple[pd.DataFrame, float]:
    """Merit-order table (GW, €/MWh), checked against a recomputation from the plant list; also reserve GW."""
    mo = pd.read_csv(EWI_DIR / "merit_order_2025.csv")
    plants = pd.read_csv(EWI_DIR / "plant_list_2025.csv")
    used = plants[plants["Included in the Merit Order?"] == "Yes"]
    reserve = plants.loc[plants["Included in the Merit Order?"] == "No", "Net Nominal Capacity (Active Electrical Power) [MW]"]

    carrier, kind, eta = used["Assumed Primary Energy Carrier"], used["Assigned Power Plant Type"], used["Efficiency"]
    mc = carrier.map(FUEL) / eta + EUA * carrier.map(EMISSION) / eta + kind.map(OTHER_VAR)
    cap = used["Net Nominal Capacity (Active Electrical Power) [MW]"] * (1 - kind.map(UNAVAILABLE))
    recomputed = pd.DataFrame({"type": kind, "cap": cap, "mc": mc}).round(6).sort_values(["type", "mc", "cap"])
    table = pd.DataFrame({"type": mo["Power Plant Type"], "cap": mo[CAP], "mc": mo[MC]}).round(6).sort_values(["type", "mc", "cap"])
    assert np.allclose(recomputed[["cap", "mc"]], table[["cap", "mc"]]) and (recomputed["type"].values == table["type"].values).all(), \
        "EWI merit order does not match the recomputation from the plant list"
    assert mo[MC].is_monotonic_increasing, "EWI merit order not sorted"
    assert np.allclose(mo[CAP].cumsum(), mo[CUM]), "EWI cumulative capacity inconsistent"

    blocks = pd.DataFrame({"group": mo["Power Plant Type"].map(EWI_TYPE), "width": mo[CAP] / 1000, "cost": mo[MC]})
    assert blocks["group"].notna().all(), "unknown EWI plant type"
    return blocks, reserve.sum() / 1000


def fetch_power_2025(refresh: bool) -> pd.DataFrame:
    """Public net generation per source and load in GW, hourly means, 2025 (local time)."""
    cache = RAW / "public_power_DE_2025.json"
    if cache.exists() and not refresh:
        d = json.loads(cache.read_text())
    else:
        d = get_json(POWER_API, {"country": "de", "start": "2025-01-01T00:00+01:00", "end": "2025-12-31T23:45+01:00"})
        cache.write_text(json.dumps(d))
    idx = pd.to_datetime(d["unix_seconds"], unit="s", utc=True)
    df = pd.DataFrame({p["name"]: p["data"] for p in d["production_types"]}, index=idx).astype(float) / 1000
    assert len(df) == 365 * 96, "expected one year of 15-min values"
    return df.resample("h").mean()


def day_ahead_2025() -> pd.Series:
    s = pd.read_csv(RAW / "wholesale_DE-LU.csv", index_col=0).iloc[:, 0]
    s.index = pd.to_datetime(s.index, utc=True)
    s = s.resample("h").mean()  # 15-min products since Oct 2025
    return s[s.index.tz_convert("Europe/Berlin").year == 2025].dropna()


def main() -> None:
    thesis_style.use()
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", action="store_true")
    power = fetch_power_2025(p.parse_args().refresh)
    blocks, reserve_gw = load_ewi()
    res_hourly = power[RENEWABLES].sum(axis=1)
    res, load = res_hourly.mean(), power["Load"].mean()
    price = day_ahead_2025()
    assert len(price) == 8760, "expected 8760 hourly day-ahead prices for 2025"

    # Plausibility: value each hour on the conventional curve at the actual conventional generation
    cum = blocks["width"].cumsum().to_numpy()
    conv = power[CONVENTIONAL].sum(axis=1).reindex(price.index)
    model = blocks["cost"].to_numpy()[np.searchsorted(cum, conv.clip(upper=cum[-1] - 1e-9))]
    backtest = model.mean()

    blocks["x0"] = res + cum - blocks["width"]
    conv_total = cum[-1]
    end = res + conv_total
    at_load = blocks[blocks["x0"] + blocks["width"] >= load].iloc[0]  # block serving the mean load

    edges = np.append(blocks["x0"].to_numpy(), end)
    heights = blocks["cost"].clip(lower=MIN_HEIGHT).to_numpy()
    height = TOP_IN + PLOT_IN + AXIS_IN
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, height))
    fig.subplots_adjust(left=0.11, right=0.98, top=1 - TOP_IN / height, bottom=AXIS_IN / height)

    ax.add_patch(Rectangle((0, 0), res, MIN_HEIGHT, color=GROUPS["Renewables"], linewidth=0, antialiased=False,
                           rasterized=True))
    for group, color in GROUPS.items():
        if group != "Renewables":
            ax.stairs(np.where(blocks["group"] == group, heights, 0), edges, fill=True, color=color, linewidth=0,
                      antialiased=False, rasterized=True)
    ax.set_xlim(0, end + 0.8)
    ax.set_ylim(0, 540)
    ax.set_xticks(range(0, 90, 10))
    ax.set_yticks(range(0, 600, 100))

    # Actual average day-ahead price, mean load and the point where they meet the curve
    ax.axhline(price.mean(), color=TEXT_2, lw=1, ls=(0, (1, 2)), zorder=3)
    ax.text(0.8, price.mean() + 7, f"Mean day-ahead price 2025: {fmt(price.mean())} €/MWh", ha="left", va="bottom",
            fontsize=9.5, color=TEXT_2)
    ax.axvline(load, color=TEXT, lw=1.1, ls=(0, (4, 3)), zorder=3)
    ax.text(load - 0.8, 530, f"Mean load 2025\n{fmt(load)} GW", ha="right", va="top", fontsize=9.5, color=TEXT,
            linespacing=1.35)
    ax.plot(load, at_load.cost, marker="o", ms=8, color=TEXT, markeredgecolor="white", markeredgewidth=2, zorder=4)
    ax.annotate(f"At mean load:\n{fmt(at_load.cost, 0)} €/MWh", xy=(load, at_load.cost),
                xytext=(load - 5, 200), ha="right", va="center", fontsize=9.5, color=TEXT, linespacing=1.35,
                arrowprops={"arrowstyle": "-", "color": TEXT_2, "lw": 0.8, "shrinkB": 6})

    # Brackets under the axis: what the x axis is made of (y positions in points below the axis)
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    pt = 1 / (PLOT_IN * 72)  # one point in axes fraction
    for x0, x1, text in [(0, res, f"Renewables (mean feed-in 2025): {fmt(res)} GW"),
                         (res, end, f"Conventional plants (available capacity): {fmt(conv_total)} GW")]:
        ax.plot([x0 + 0.25, x0 + 0.25, x1 - 0.25, x1 - 0.25], [-21 * pt, -26 * pt, -26 * pt, -21 * pt], color=TEXT_2,
                lw=0.8, transform=tr, clip_on=False)
        ax.text((x0 + x1) / 2, -30 * pt, text, ha="center", va="top", fontsize=9, color=TEXT_2, transform=tr)

    ax.set_xlabel("Cumulative capacity (GW)", color=TEXT_2, fontsize=9.5, labelpad=36)
    ax.set_ylabel("Marginal cost (€/MWh)", color=TEXT_2, fontsize=9.5)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9.5, length=0, pad=6)

    handles = [Rectangle((0, 0), 1, 1, color=c) for c in GROUPS.values()]
    ax.legend(handles, GROUPS.keys(), loc="lower left", bbox_to_anchor=(-0.01, 1.01), ncol=6, frameon=False,
              fontsize=9.5, labelcolor=TEXT_2, handlelength=1.1, handleheight=1.1, columnspacing=1.0)

    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "merit_order_DE_2025.pdf", dpi=300)  # dpi applies to the rasterized fills only
    plt.close(fig)

    print(f"EWI table verified ({len(blocks)} blocks, {conv_total:.2f} GW available, {reserve_gw:.2f} GW reserve excluded)")
    print(f"Renewables mean {res:.2f} GW (hourly {res_hourly.min():.1f}-{res_hourly.max():.1f}), load mean {load:.2f} GW")
    print(f"Curve at mean load: {at_load.group} {at_load.cost:.1f} EUR/MWh; day-ahead mean {price.mean():.2f}; "
          f"hourly backtest mean {backtest:.2f} (corr {np.corrcoef(model, price)[0, 1]:.2f})")


if __name__ == "__main__":
    main()

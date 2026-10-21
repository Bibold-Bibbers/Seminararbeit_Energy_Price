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

Output: figures/merit_order_DE_2025.{png,pdf}

Run:  .venv/bin/python scripts/plot_merit_order.py   (use --refresh to re-download the Energy-Charts data)
"""

import argparse
import json
import re
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory

from fetch_prices import FIG, GRID, RAW, TEXT, TEXT_2, get_json

MUTED = "#898781"
EWI_DIR = RAW / "ewi_merit_order_tool_2025"
POWER_API = "https://api.energy-charts.info/public_power"
RENEWABLES = ["Wind onshore", "Wind offshore", "Solar", "Biomass", "Hydro Run-of-River", "Hydro water reservoir",
              "Geothermal"]
CONVENTIONAL = ["Fossil brown coal / lignite", "Fossil hard coal", "Fossil gas", "Fossil coal-derived gas",
                "Fossil oil", "Waste", "Others"]
MIN_HEIGHT = 6  # €/MWh; renewables and waste (0-1 €/MWh) are drawn this high so they stay visible
NOTE_WIDTH = 168  # characters per footnote line
TOP_IN, PLOT_IN, AXIS_IN, NOTE_LINE_IN = 1.15, 4.6, 1.0, 0.157  # inches: header, plot, axis + brackets, per note line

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
    "Erneuerbare": "#008300",
    "Abfall": "#d55181",
    "Braunkohle": "#8f4c2a",
    "Steinkohle": "#2a78d6",
    "Erdgas": "#eb6834",
    "Öl & Sonstige": "#6250d6",
}
EWI_TYPE = {"Waste": "Abfall", "Lignite": "Braunkohle", "Coal": "Steinkohle", "CCGT": "Erdgas", "OCGT": "Erdgas",
            "Oil": "Öl & Sonstige", "Other": "Öl & Sonstige"}

CAP, CUM, MC = ("Mean Available Net Nominal Capacity [MW]", "Cumulated Available Net Nominal Capacity [MW]",
                "Marginal Costs [EUR/MWhel]")


def de(v: float, digits: int = 1) -> str:
    return f"{v:,.{digits}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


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
    notes = [
        f"Konventionelle Kraftwerke: {len(blocks)} Blöcke laut Marktstammdatenregister (Stand 1. 7. 2025), ohne "
        f"{de(reserve_gw)} GW Netz- und Kapazitätsreserve und ohne Speicher; Leistung um mittlere Nichtverfügbarkeit "
        "gemindert. Kernkraftwerke sind seit dem 15. 4. 2023 nicht mehr am Netz.",
        "Grenzkosten = (Brennstoff + Transport + CO₂-Preis × Emissionsfaktor) ÷ Wirkungsgrad + sonstige variable "
        f"Kosten. Annahmen EWI: Erdgas 40,19 und Steinkohle 14,30 €/MWh_th sowie CO₂ {de(EUA, 2)} €/t "
        "(Mittel 2. Hj. 2024 – 1. Hj. 2025), Braunkohle 3,10 €/MWh_th.",
        f"Erneuerbare (Wind, Solar, Biomasse, Wasserkraft): Einspeisung stündlich {de(res_hourly.min(), 0)}–"
        f"{de(res_hourly.max(), 0)} GW. Grenzkosten von Erneuerbaren (≈ 0) und Abfall (1 €/MWh) zur Sichtbarkeit "
        "überhöht. Vereinfacht: ohne Importe/Exporte, Wärmebindung von KWK-Anlagen und Mindestlast.",
        "Plausibilisierung: Jede Stunde 2025 bei der tatsächlichen konventionellen Erzeugung bewertet, ergibt die "
        f"Kurve im Mittel {de(backtest)} €/MWh (tatsächlicher Day-Ahead-Preis: {de(price.mean())} €/MWh).",
        "Quellen: EWI Merit-Order Tool 2025; Bundesnetzagentur (Marktstammdatenregister) | SMARD.de; Energy-Charts "
        "(Fraunhofer ISE); eigene Berechnung und Darstellung.",
    ]
    # Keep numbers with their units and dates together when wrapping (non-breaking spaces)
    notes = [re.sub(r"(\d+)\. (\d+)\. (\d{4})", "\\1.\u00a0\\2.\u00a0\\3", re.sub(r"(\d) (€|GW)", "\\1\u00a0\\2", n))
             for n in notes]
    notes = "\n".join(textwrap.fill(n, NOTE_WIDTH) for n in notes)
    note_in = 0.15 + NOTE_LINE_IN * (notes.count("\n") + 1)
    height = TOP_IN + PLOT_IN + AXIS_IN + note_in
    fig, ax = plt.subplots(figsize=(10, height))
    fig.subplots_adjust(left=0.08, right=0.97, top=1 - TOP_IN / height, bottom=(AXIS_IN + note_in) / height)

    ax.add_patch(Rectangle((0, 0), res, MIN_HEIGHT, color=GROUPS["Erneuerbare"], linewidth=0, antialiased=False,
                           rasterized=True))
    for group, color in GROUPS.items():
        if group != "Erneuerbare":
            ax.stairs(np.where(blocks["group"] == group, heights, 0), edges, fill=True, color=color, linewidth=0,
                      antialiased=False, rasterized=True)
    ax.set_xlim(0, end + 0.8)
    ax.set_ylim(0, 540)
    ax.set_xticks(range(0, 90, 10))
    ax.set_yticks(range(0, 600, 100))

    # Actual average day-ahead price, mean load and the point where they meet the curve
    ax.axhline(price.mean(), color=TEXT_2, lw=1, ls=(0, (1, 2)), zorder=3)
    ax.text(0.8, price.mean() + 7, f"Ø Day-Ahead-Preis 2025: {de(price.mean())} €/MWh", ha="left", va="bottom",
            fontsize=9.5, color=TEXT_2)
    ax.axvline(load, color=TEXT, lw=1.1, ls=(0, (4, 3)), zorder=3)
    ax.text(load - 0.8, 530, f"Ø Last 2025\n{de(load)} GW", ha="right", va="top", fontsize=9.5, color=TEXT,
            linespacing=1.35)
    ax.plot(load, at_load.cost, marker="o", ms=8, color=TEXT, markeredgecolor="white", markeredgewidth=2, zorder=4)
    ax.annotate(f"Schnittpunkt mit Ø Last:\n{de(at_load.cost, 0)} €/MWh", xy=(load, at_load.cost),
                xytext=(load - 4, 175), ha="right", va="center", fontsize=9.5, color=TEXT, linespacing=1.35,
                arrowprops={"arrowstyle": "-", "color": TEXT_2, "lw": 0.8, "shrinkB": 6})

    # Brackets under the axis: what the x axis is made of (y positions in points below the axis)
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    pt = 1 / (PLOT_IN * 72)  # one point in axes fraction
    for x0, x1, text in [(0, res, f"Erneuerbare (Ø Einspeisung 2025): {de(res)} GW"),
                         (res, end, f"Konventionelle Kraftwerke (verfügbare Leistung): {de(conv_total)} GW")]:
        ax.plot([x0 + 0.25, x0 + 0.25, x1 - 0.25, x1 - 0.25], [-21 * pt, -26 * pt, -26 * pt, -21 * pt], color=TEXT_2,
                lw=0.8, transform=tr, clip_on=False)
        ax.text((x0 + x1) / 2, -30 * pt, text, ha="center", va="top", fontsize=9, color=TEXT_2, transform=tr)

    ax.set_xlabel("Kumulierte Leistung (GW)", color=TEXT_2, fontsize=9.5, labelpad=36)
    ax.set_ylabel("Grenzkosten (€/MWh)", color=TEXT_2, fontsize=9.5)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9.5, length=0, pad=6)

    handles = [Rectangle((0, 0), 1, 1, color=c) for c in GROUPS.values()]
    ax.legend(handles, GROUPS.keys(), loc="lower left", bbox_to_anchor=(-0.01, 1.01), ncol=6, frameon=False,
              fontsize=9.5, labelcolor=TEXT_2, handlelength=1.1, handleheight=1.1, columnspacing=1.6)

    fig.suptitle("Merit-Order des deutschen Kraftwerksparks 2025", x=0.03, y=1 - 0.2 / height, ha="left",
                 color=TEXT, fontsize=14, fontweight="bold")
    fig.text(0.03, 1 - 0.52 / height, "Grenzkosten der Kraftwerksblöcke, aufsteigend sortiert; Erneuerbare mit ihrer "
             "mittleren Einspeisung", fontsize=10, color=TEXT_2)
    fig.text(0.03, 0.15 / height, notes, fontsize=7.5, color=MUTED, va="bottom", linespacing=1.5)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "merit_order_DE_2025.png", dpi=200)
    fig.savefig(FIG / "merit_order_DE_2025.pdf", dpi=300)  # dpi applies to the rasterized fills only
    plt.close(fig)

    print(f"EWI table verified ({len(blocks)} blocks, {conv_total:.2f} GW available, {reserve_gw:.2f} GW reserve excluded)")
    print(f"Renewables mean {res:.2f} GW (hourly {res_hourly.min():.1f}-{res_hourly.max():.1f}), load mean {load:.2f} GW")
    print(f"Curve at mean load: {at_load.group} {at_load.cost:.1f} EUR/MWh; day-ahead mean {price.mean():.2f}; "
          f"hourly backtest mean {backtest:.2f} (corr {np.corrcoef(model, price)[0, 1]:.2f})")


if __name__ == "__main__":
    main()

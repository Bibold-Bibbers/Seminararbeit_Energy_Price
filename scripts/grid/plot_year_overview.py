"""Grid model: one-page overview of the year 2025 for one setup (default z1 = one zone, today).

Figure figures/grid_year_overview_2025_<setup>.pdf
- a) bottlenecks: every monitored real line coloured by its hours above 100 % of the rating (the larger of n-0 and
  after the worst outage) in the market, i.e. before redispatch; the five lines with the most hours numbered
- b) redispatch locations: per node, plants up (incl. grid reserve) and plants down / wind and solar curtailed [TWh]
- c) generation mix of Germany, market and after redispatch [TWh, %]
- d) redispatch costs by region at fuel + CO2 prices (plants up, grid reserve, curtailment compensation at
  CURTAIL_COST); savings of the plants going down noted in the title. Model costs are below the TSOs' (their
  calculatory prices include start-ups, wear and lost revenue), see validate_bnetza.py
Table data/processed/grid/grid_year_overview_2025_<setup>.csv: redispatch volume and costs per node.

Run:  .venv/bin/python scripts/grid/plot_year_overview.py [--setup z3_entsoe]   (~1 min, after the n-1 run of that
      setup and dashboard_data.py's inputs)
"""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parent))
from border_capacities import CRS  # noqa: E402
from check_bottlenecks import FIG, INK, MUTED  # noqa: E402
from city_zones import REGIONS, STATES  # noqa: E402
from dashboard_data import GROUPS, SFX, generation_mix  # noqa: E402
from network import GRID, build_network, conventional_blocks, monthly_costs, monthly_fuel_prices, read_inputs  # noqa: E402
from redispatch import CURTAIL_COST  # noqa: E402

RAMP = ["#f19a8f", "#ea6b5f", "#d93f3a", "#a92a28", "#6e1a19"]  # ordinal red, validated (light end ≥ 2:1)
BINS = [1, 50, 200, 500, 1000]  # hours above 100 %
BIN_LABELS = ["1–49 h", "50–199 h", "200–499 h", "500–999 h", "≥ 1,000 h"]
UP, DOWN = "#e34948", "#2a78d6"
MIX = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]  # = dashboard
QUIET, LAND, GRIDLINE = "#c9c8c2", "#f1f0ec", "#e4e3dd"
SETUP_TITLE = {"z1": "1 zone (today)", "z2": "2 zones (DE2)", "z3_entsoe": "3 zones (DE3)", "z3_tso": "3 zones (TSO)",
               "z4_entsoe": "4 zones (DE4)", "z4_tso": "4 zones (TSO)"}


def tail(setup: str) -> str:
    return SFX + ("" if setup == "z1" else "_" + setup)


def costs_by_cluster(plants: dict, pieces: pd.DataFrame) -> pd.DataFrame:
    """Volumes [TWh] and costs [m€] per cluster: up, down (saving), grid reserve, curtailment."""
    n = build_network(level="clusters")
    m = pieces[pieces["role"] == "market"].set_index("piece")
    mc = n.get_switchable_as_dense("Generator", "marginal_cost")[m["block"].unique()]
    blk = m.loc[plants["piece"], "block"].values
    cost = mc.values[plants["hour"], mc.columns.get_indexer(blk)]
    series, units, _ = read_inputs("clusters")
    load = series["load"].sum()
    reserve = conventional_blocks(units, "grid_reserve", load / load.sum())
    r_month = monthly_costs(reserve, monthly_fuel_prices())
    r = pieces[pieces["role"] == "grid_reserve"].set_index("piece")
    months = n.snapshots.month.values
    r_cost = r_month.loc[months[plants["r_hour"]]].values[np.arange(len(plants["r_hour"])),
                                                         r_month.columns.get_indexer(r.loc[plants["r_piece"], "block"])]
    cluster_of = pd.read_csv(GRID / "buses_clusters.csv").set_index("bus_id")["cluster"]
    rows = [pd.DataFrame({"cluster": m.loc[plants["piece"], "cluster"].values, "up_TWh": plants["up"] / 1e6,
                          "down_TWh": plants["down"] / 1e6, "up_mEUR": plants["up"] * cost / 1e6,
                          "down_saving_mEUR": plants["down"] * cost / 1e6}),
            pd.DataFrame({"cluster": r.loc[plants["r_piece"], "cluster"].values, "reserve_TWh": plants["r_mw"] / 1e6,
                          "reserve_mEUR": plants["r_mw"] * r_cost / 1e6}),
            pd.DataFrame({"cluster": [cluster_of[str(plants["bus"][b])] for b in plants["c_bus"]],
                          "curtail_TWh": plants["c_mw"] / 1e6, "curtail_mEUR": plants["c_mw"] * CURTAIL_COST / 1e6})]
    out = pd.concat(rows).groupby("cluster").sum().fillna(0)
    out["net_mEUR"] = out["up_mEUR"] + out["reserve_mEUR"] + out["curtail_mEUR"] - out["down_saving_mEUR"]
    out.insert(0, "region", out.index.map(REGIONS))
    return out


def style(ax, title: str, sub: str = "") -> None:
    ax.set_title(title + (f"\n{sub}" if sub else ""), loc="left", fontsize=11.5, color=INK, linespacing=1.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRIDLINE)
    ax.tick_params(colors=MUTED, labelsize=9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", default="z1", choices=list(SETUP_TITLE))
    setup = ap.parse_args().setup
    sfx = tail(setup)

    # inputs
    lines = pd.read_csv(GRID / f"n1_redispatch_lines_2025{sfx}.csv")
    ld = np.load(GRID / f"n1_line_loading_2025{sfx}.npz")
    assert (ld["line_id"] == lines["line_id"].values).all()
    hours = (np.maximum(np.abs(ld["market_n0"]), ld["market_n1"]) > 100).sum(axis=0)
    after = (np.maximum(np.abs(ld["after_n0"]), ld["after_n1"]) > 101).sum(axis=0)
    buses = pd.read_csv(GRID / "buses_nodes.csv").set_index("bus_id")
    geom = [LineString([(buses.at[a, "x"], buses.at[a, "y"]), (buses.at[b, "x"], buses.at[b, "y"])])
            for a, b in zip(lines["bus0"], lines["bus1"])]
    lg = gpd.GeoDataFrame(lines.assign(hours=hours), geometry=geom, crs=4326).to_crs(CRS)
    states = gpd.read_file(STATES / "vg250_lan.gpkg").to_crs(CRS)
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)
    clusters = pd.read_csv(GRID / "clusters.csv")
    nodes = gpd.GeoDataFrame(clusters, geometry=gpd.points_from_xy(clusters["lon"], clusters["lat"]), crs=4326).to_crs(CRS)
    pieces = pd.read_csv(GRID / f"n1_plant_pieces_2025{SFX}.csv")  # the run's own table (2026-11-05)
    plants = dict(np.load(GRID / f"n1_redispatch_plants_2025{sfx}.npz"))
    cost = costs_by_cluster(plants, pieces)
    cost.round(4).to_csv(GRID / f"grid_year_overview_2025_{setup}.csv")
    summary = pd.read_csv(GRID / f"n1_redispatch_summary_2025{sfx}.csv", header=[0, 1], index_col=0)
    net_check = summary.loc["Germany", "mEUR_per_year"].drop("shed").sum()
    assert abs(cost["net_mEUR"].sum() - net_check) < 0.02 * abs(net_check) + 5, (cost["net_mEUR"].sum(), net_check)

    zc = pd.read_csv(GRID / "zone_configs.csv").groupby("cluster")[list(SETUP_TITLE)].first()
    series = read_inputs("clusters")[0]
    cluster_of = pd.read_csv(GRID / "buses_clusters.csv").set_index("bus_id")["cluster"]
    mix = generation_mix(setup, series, clusters["cluster"].tolist(), zc, pieces, plants, cluster_of)
    mix_twh = mix.sum(axis=(1, 2)) / 1e6  # [before/after, group]

    fig = plt.figure(figsize=(15, 14.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1], hspace=0.16, wspace=0.42)

    # a) bottlenecks
    ax = fig.add_subplot(gs[0, 0])
    areas.plot(ax=ax, color=LAND, edgecolor="white", linewidth=0.6)
    states.boundary.plot(ax=ax, color=MUTED, linewidth=0.4, linestyle=(0, (3, 2)))
    lg[lg["hours"] == 0].plot(ax=ax, color=QUIET, linewidth=0.5)
    cls = np.digitize(lg["hours"], BINS) - 1
    for k in range(len(BINS)):
        sel = lg[cls == k]
        if len(sel):
            sel.plot(ax=ax, color=RAMP[k], linewidth=1.2 + 0.8 * k, zorder=3 + k, capstyle="round")
    top = lg.sort_values("hours", ascending=False).head(5)
    names = []
    for i, (_, r) in enumerate(top.iterrows(), 1):
        c = r.geometry.interpolate(0.5, normalized=True)
        ax.annotate(str(i), (c.x, c.y), fontsize=9, fontweight="bold", color="white", ha="center", va="center",
                    zorder=10, bbox=dict(boxstyle="circle,pad=0.25", fc=INK, ec="none"))
        a, b = REGIONS.get(r["cluster0"], r["cluster0"]), REGIONS.get(r["cluster1"], r["cluster1"])
        names.append(f"{i}  {a if a == b else a + ' – ' + b}, {r['voltage']} kV: {r['hours']:,} h")
    ax.text(0.01, 0.01, "Most hours above 100 %:\n" + "\n".join(names), transform=ax.transAxes, fontsize=8.3,
            color=INK, va="bottom", bbox=dict(fc="white", ec=GRIDLINE, alpha=0.9, boxstyle="round,pad=0.4"))
    handles = [Line2D([], [], color=c, lw=1.2 + 0.8 * k, label=l) for k, (c, l) in enumerate(zip(RAMP, BIN_LABELS))]
    handles.insert(0, Line2D([], [], color=QUIET, lw=0.8, label="never above 100 %"))
    ax.legend(handles=handles, loc="upper left", fontsize=8.5, frameon=False, title="hours above 100 % of the rating",
              title_fontsize=8.5)
    ax.set_axis_off()
    style(ax, "a) Bottlenecks before redispatch",
          f"{(hours > 0).sum()} of {len(lg)} lines above 100 % at least once, {(hours >= 500).sum()} in ≥ 500 h")

    # b) redispatch locations
    ax = fig.add_subplot(gs[0, 1])
    areas.plot(ax=ax, color=LAND, edgecolor="white", linewidth=0.6)
    states.boundary.plot(ax=ax, color=MUTED, linewidth=0.4, linestyle=(0, (3, 2)))
    lg.plot(ax=ax, color=QUIET, linewidth=0.4)
    v = cost.reindex(clusters["cluster"]).fillna(0)
    up = (v["up_TWh"] + v["reserve_TWh"]).values
    down = (v["down_TWh"] + v["curtail_TWh"]).values
    size = lambda twh: 420 * twh  # noqa: E731  marker area per TWh
    off = 11000  # m, up left / down right of the node
    ax.scatter(nodes.geometry.x - off, nodes.geometry.y, s=size(up), color=UP, alpha=0.85, edgecolor="white", lw=0.8,
               zorder=4)
    ax.scatter(nodes.geometry.x + off, nodes.geometry.y, s=size(down), color=DOWN, alpha=0.85, edgecolor="white",
               lw=0.8, zorder=4)
    for i in np.argsort(-(up + down))[:8]:
        ax.annotate(REGIONS[clusters["cluster"].iat[i]], (nodes.geometry.x.iat[i], nodes.geometry.y.iat[i]),
                    xytext=(0, -12 - 5 * np.sqrt(max(up[i], down[i]))), textcoords="offset points", ha="center",
                    fontsize=8, color=INK, zorder=6)
    leg = [plt.scatter([], [], s=size(t), color=c, alpha=0.85, edgecolor="white", label=l) for t, c, l in
           ((2, UP, "plants up, 2 TWh"), (2, DOWN, "plants down / curtailed, 2 TWh"), (0.5, MUTED, "0.5 TWh"))]
    ax.legend(handles=leg, loc="upper left", fontsize=8.5, frameon=False, labelspacing=1.4, borderpad=1)
    ax.set_axis_off()
    style(ax, "b) Redispatch by node", f"plants up {up.sum():.1f} TWh, plants down {v['down_TWh'].sum():.1f} TWh, "
          f"wind/solar curtailed {v['curtail_TWh'].sum():.1f} TWh")

    # c) generation mix
    ax = fig.add_subplot(gs[1, 0])
    for row, (label, x) in enumerate((("Market", mix_twh[0]), ("After redispatch", mix_twh[1]))):
        left = 0.0
        tot = x.sum()
        for k, twh in enumerate(x):
            if twh <= 0:
                continue
            ax.barh(row, twh / tot * 100, left=left, color=MIX[k], height=0.55, edgecolor="white", linewidth=2)
            if twh / tot >= 0.05:
                ax.text(left + twh / tot * 50, row, f"{twh / tot:.0%}\n{twh:.0f} TWh", ha="center", va="center",
                        fontsize=8.5, color="white", fontweight="bold")
            left += twh / tot * 100
        ax.text(101.5, row, f"{tot:.0f}\nTWh", va="center", fontsize=9, color=INK)
    ax.set_yticks([0, 1], ["Market", "After\nredispatch"], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xticks([0, 25, 50, 75, 100], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in MIX], labels=GROUPS, ncol=4, fontsize=8.5,
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    style(ax, "c) Generation mix in Germany", "model 2025, market and after redispatch")

    # d) costs by region
    ax = fig.add_subplot(gs[1, 1])
    c = cost.assign(gross=cost["up_mEUR"] + cost["reserve_mEUR"] + cost["curtail_mEUR"]).sort_values("gross").tail(12)
    y = np.arange(len(c))
    left = np.zeros(len(c))
    for col, colr, lab in (("up_mEUR", UP, "plants up"), ("reserve_mEUR", "#a92a28", "grid reserve"),
                           ("curtail_mEUR", DOWN, "curtailment compensation")):
        ax.barh(y, c[col], left=left, color=colr, height=0.62, label=lab, edgecolor="white", linewidth=1)
        left += c[col].values
    for yi, g in zip(y, left):
        ax.text(g + 3, yi, f"{g:,.0f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, c["region"], fontsize=8.8)
    ax.set_xlabel("m€ per year (fuel + CO₂ prices)", fontsize=9, color=MUTED)
    ax.grid(axis="x", color=GRIDLINE, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    gross = cost["up_mEUR"].sum() + cost["reserve_mEUR"].sum() + cost["curtail_mEUR"].sum()
    style(ax, "d) Redispatch costs, 12 most expensive regions", f"{gross:,.0f} m€ spent, "
          f"{cost['down_saving_mEUR'].sum():,.0f} m€ saved by plants going down, net {cost['net_mEUR'].sum():,.0f} m€")

    fig.suptitle(f"German transmission grid 2025, {SETUP_TITLE[setup]}: bottlenecks, redispatch and generation "
                 f"(PyPSA model, n-1 on 380 kV)", x=0.01, ha="left", fontsize=14, color=INK, y=0.995)
    fig.text(0.01, 0.005, "Lines: hours in which the market flow is above 100 % of the rating without an outage or after "
             "the worst outage (n-1). Costs at fuel + CO₂ prices; the TSOs' own costs are higher (start-ups, wear, "
             f"lost revenue). Lines still above 101 % after redispatch: {(after > 0).sum()} (no dispatch can relieve "
             "them).", fontsize=8.5, color=MUTED)
    out = FIG / f"grid_year_overview_2025_{setup}"
    for ext in ("pdf",):
        fig.savefig(f"{out}.{ext}", dpi=None, bbox_inches="tight")
    print(f"lines above 100 %: {(hours > 0).sum()} (≥ 500 h: {(hours >= 500).sum()}); redispatch up {up.sum():.1f} "
          f"TWh, gross cost {gross:,.0f} m€, net {cost['net_mEUR'].sum():,.0f} m€ (summary {net_check:,.0f}); "
          f"mix market {mix_twh[0].sum():.0f} TWh")
    print("\n".join(names))


if __name__ == "__main__":
    main()

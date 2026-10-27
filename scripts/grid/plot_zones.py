"""Grid model step 5: figure of the bidding-zone results (status quo, two zones DE2, nodal benchmark).

Left: map of the nodal benchmark, load-weighted mean price 2025 per cluster as the difference to the status-quo
(one-zone) price, with the north/south border of the two-zone case. Right: change against the status quo per case
[m€/year] for consumers north and south (Σ price × load), the congestion rent (collected by the TSOs), redispatch
at the TSOs' calculatory prices and the total cost at fuel + CO₂ prices (the efficiency effect). Bars = 80 % of
the critical lines' rating (default), dots = 70 %.

Outputs: figures/grid_zones_2025.{png,pdf}

Run:  .venv/bin/python scripts/grid/plot_zones.py   (after compare_zones.py at 80 % and 70 %)
"""

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from border_capacities import CRS  # noqa: E402
from check_bottlenecks import INK, MUTED, cluster_names  # noqa: E402
from network import GRID, read_inputs  # noqa: E402
from zones import NORTH  # noqa: E402

FIG = Path(__file__).resolve().parents[2] / "figures"
CASES = {"two zones (DE2)": ("Two zones (DE2)", "#2a78d6"), "nodal (benchmark)": ("Nodal benchmark", "#eb6834")}
# diverging blue (cheaper) <-> red (dearer), neutral grey midpoint = status-quo price
DIVERGING = LinearSegmentedColormap.from_list(
    "price", ["#104281", "#3987e5", "#b7d3f6", "#f0efec", "#f4b8ae", "#e34948", "#8e1d1d"])
LABELLED = 6  # cheapest and dearest clusters named on the map
FLAGGED = ("TenneT_South_5",)  # Munich area: cheap in the nodal run, probably an artefact (see RESULTS.md)


def nodal_price_per_cluster(sfx: str = "") -> pd.Series:
    """Load-weighted mean nodal price 2025 per cluster [€/MWh]."""
    price = pd.read_csv(GRID / f"nodal_prices_2025{sfx}.csv", index_col=0, parse_dates=True)
    load = read_inputs("clusters")[0]["load"]
    return (price[load.columns] * load.values).sum() / load.sum().values


def changes(t: pd.DataFrame) -> pd.DataFrame:
    """Change against the status quo [m€/year] per metric (rows) and case (columns)."""
    sq = "status quo (one zone)"
    d = t.sub(t[sq], axis=0)
    out = pd.DataFrame({
        "Consumers north\n(energy cost)": d.loc["consumer_cost_north_mEUR"],
        "Consumers south\n(energy cost)": d.loc["consumer_cost_south_mEUR"],
        "Congestion rent\n(to the TSOs)": t.loc["congestion_rent_mEUR"],  # not computed for the nodal case
        "Redispatch\n(TSO prices)": d.loc["redispatch_plants_tso_prices_mEUR"] + d.loc["redispatch_curtail_mEUR"],
        "Total cost\n(fuel + CO₂)": t.loc["total_cost_vs_status_quo_mEUR"],
    }).T
    return out[list(CASES)]


def main() -> None:
    t80 = pd.read_csv(GRID / "zones_comparison_2025.csv", index_col=0)
    t70 = pd.read_csv(GRID / "zones_comparison_2025_margin70.csv", index_col=0)
    sq_price = (t80.at["consumer_cost_total_mEUR", "status quo (one zone)"] * 1e6
                / (read_inputs("clusters")[0]["load"].sum().sum()))
    lw = nodal_price_per_cluster()
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)
    areas["diff"] = areas["cluster"].map(lw) - sq_price
    names = cluster_names()

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 7.6), gridspec_kw={"width_ratios": [1, 1.25]})

    # left: nodal price map
    lim = np.ceil(areas["diff"].abs().max() / 5) * 5
    norm = TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim)
    areas.plot(ax=ax, column="diff", cmap=DIVERGING, norm=norm, edgecolor="white", linewidth=0.6)
    areas.dissolve("node").boundary.plot(ax=ax, color="#8f8e88", linewidth=0.7)
    z = areas.assign(zone=np.where(areas["node"].isin(NORTH), "n", "s")).dissolve("zone")
    b = z.loc["n"].geometry.intersection(z.loc["s"].geometry.buffer(1500))
    gpd.GeoSeries([b], crs=CRS).plot(ax=ax, color=INK, linewidth=2.2, linestyle=(0, (4, 2)), zorder=4)
    order = lw.sort_values().index
    for c in dict.fromkeys(list(order[:LABELLED // 2]) + list(order[-LABELLED // 2:]) + list(FLAGGED)):
        p = areas.loc[areas["cluster"] == c].geometry.iloc[0].representative_point()
        ax.annotate(f"{names.get(c, c)}\n{lw[c]:.0f}", (p.x, p.y), ha="center", va="center", fontsize=7, color=INK,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85), zorder=5)
    sm = plt.cm.ScalarMappable(cmap=DIVERGING, norm=norm)
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02, shrink=0.8)
    cb.set_label(f"Nodal price minus status-quo price ({sq_price:.1f} €/MWh) [€/MWh]", fontsize=8, color=INK)
    cb.ax.tick_params(labelsize=7.5, colors=INK)
    cb.outline.set_visible(False)
    ax.set_axis_off()
    ax.set_title("Nodal benchmark: load-weighted mean price 2025 per cluster\n(labels: €/MWh; grey: TSO areas; dashed: "
                 "border of the two zones)", loc="left", fontsize=10.5, color=INK)

    # right: who wins, who loses
    c80, c70 = changes(t80), changes(t70)
    y = np.arange(len(c80))
    h = 0.36
    for i, (case, (label, color)) in enumerate(CASES.items()):
        yy = y - h / 2 + i * h
        bx.barh(yy, c80[case], height=h - 0.04, color=color, label=f"{label}, lines at 80 %")
        bx.scatter(c70[case], yy, s=34, color="white", edgecolor=color, linewidth=1.6, zorder=3)
        for v, yv in zip(c80[case], yy):
            if np.isnan(v):
                bx.annotate("not computed", (0, yv), xytext=(4, 0), textcoords="offset points", ha="left",
                            va="center", fontsize=7.5, color=MUTED)
                continue
            # value of the bar (80 %) on the other side of the zero line, so it is never read as the dot's (70 %)
            bx.annotate(f"{v:+,.0f}", (0, yv), xytext=(-5 if v >= 0 else 5, 0), textcoords="offset points",
                        ha="right" if v >= 0 else "left", va="center", fontsize=7.5, color=INK)
    bx.axvline(0, color=INK, linewidth=0.8)
    bx.set_yticks(y, c80.index, fontsize=8.5, color=INK)
    bx.invert_yaxis()
    bx.grid(axis="x", color="#e4e3df", linewidth=0.6)
    bx.set_axisbelow(True)
    for s in ("top", "right", "left"):
        bx.spines[s].set_visible(False)
    bx.spines["bottom"].set_color(MUTED)
    bx.tick_params(axis="x", labelsize=8, colors=INK)
    bx.tick_params(axis="y", length=0)
    bx.set_xlabel("Change against the status quo (one zone) [m€ per year]", fontsize=8.5, color=INK)
    lo, hi = min(c80.min().min(), c70.min().min()), max(c80.max().max(), c70.max().max())
    bx.set_xlim(lo * 1.3, hi * 1.3)
    bx.set_title("Who wins, who loses: change against one zone\n(negative = cheaper for that group; "
                 "numbers = bars at 80 %)",
                 loc="left", fontsize=10.5, color=INK)
    handles = [Patch(color=c, label=f"{lab}, critical lines at 80 %") for lab, c in CASES.values()]
    handles.append(Line2D([], [], marker="o", color="w", markerfacecolor="white", markeredgecolor=MUTED,
                          markeredgewidth=1.6, markersize=7, label="same at 70 %"))
    bx.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.09), ncol=3, frameon=False, fontsize=8)

    fig.text(0.01, -0.01,
             "Model 2025, 34 clusters, 106 critical real lines; cross-border flows fixed at their measured values. "
             "Consumers: Σ price × load per zone (energy only; redispatch reaches them via grid fees). Congestion rent "
             "= transfer × price difference.\nRedispatch: plants up/down at the TSOs' calculatory prices 2026/27 + "
             "wind/solar compensation (46 €/MWh). Total cost = generation + curtailment + redispatch at fuel + CO₂ "
             "prices; the nodal market has no redispatch. Sources: own model; PyPSA-Eur OSM network v0.7 (ODbL); "
             "BKG VG250 (dl-de/by-2-0).",
             fontsize=7, color=MUTED, va="top")
    FIG.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"grid_zones_2025.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"status-quo price {sq_price:.1f} €/MWh; nodal per cluster {lw.min():.1f}–{lw.max():.1f}\n"
          + c80.round(0).to_string())


if __name__ == "__main__":
    main()

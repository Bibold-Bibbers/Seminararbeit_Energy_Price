"""Grid model: maps of the transmission grid as modelled and of the current model's bottlenecks.

Figure 1, figures/grid_network_model.{png,pdf}
- left: the real 220/380 kV grid in the data (PyPSA-Eur OSM network v0.7): AC lines by voltage, HVDC links to
  neighbours, cross-border AC lines, offshore grid-connection landing points, TSO areas
- right: what the model works with: 34 clusters (copper plate inside), the equivalent lines between them (width =
  summed rating) and the 106 critical real lines whose flows are limited individually (critical_lines.py)

Figure 2, figures/grid_bottlenecks_critical_vs_bnetza.{png,pdf}
- left: the critical real lines, coloured by the hours in 2025 in which the one-zone market flow is above the limit
  (80 % of rating, the default), i.e. hours that need redispatch; this is closest to BNetzA's overload duration in
  operational planning
- right: BNetzA 2023, most overloaded elements (as in check_bottlenecks.py), with a verdict per element: an element
  counts as found when a critical line on the path between its substations is above the limit in ≥ 100 h

Outputs also data/processed/grid/critical_vs_bnetza_2023.csv (element, BNetzA hours, model hours, verdict).

Run:  .venv/bin/python scripts/grid/plot_grid_network.py   (after redispatch.py --level clusters --critical-lines)
"""

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from shapely import wkt
from shapely.geometry import LineString, Point

sys.path.insert(0, str(Path(__file__).resolve().parent))
from border_capacities import CRS, read_net  # noqa: E402
from check_bottlenecks import (FIG, GREY, INK, MUTED, RAMP, WIDTHS, background, buses, cluster_names,  # noqa: E402
                               draw_bnetza, klass, legend, locate, read_elements)
from full_grid_flows import grid  # noqa: E402
from network import GRID  # noqa: E402

V380, V220, DC, ORANGE = "#1c5cab", "#86b6ef", "#6250d6", "#eb6834"
CLUSTER_FILLS = ["#f1f0ec", "#e4e3dd"]
LABELLED = 8  # most overloaded critical lines numbered on the map
LABEL_SPACING = 40_000  # m; at most one numbered line per location


def geoms(df: pd.DataFrame) -> gpd.GeoSeries:
    return gpd.GeoSeries(df["geometry"].map(wkt.loads).values, index=df.index, crs="EPSG:4326").to_crs(CRS)


def real_grid() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """German AC lines, cross-border AC lines and HVDC links touching Germany."""
    b = read_net("buses.csv").set_index("bus_id")
    lines = read_net("lines.csv")
    lines["c0"], lines["c1"] = lines["bus0"].map(b["country"]), lines["bus1"].map(b["country"])
    de = lines[(lines["c0"] == "DE") & (lines["c1"] == "DE")]
    cross = lines[(lines["c0"] == "DE") ^ (lines["c1"] == "DE")]
    links = read_net("links.csv")
    touch = (links["bus0"].map(b["country"]) == "DE") | (links["bus1"].map(b["country"]) == "DE")
    out = []
    for df in (de, cross, links[touch]):
        out.append(gpd.GeoDataFrame(df.reset_index(drop=True), geometry=geoms(df.reset_index(drop=True)).values,
                                    crs=CRS))
    return tuple(out)


def figure_network(areas: gpd.GeoDataFrame, crit: pd.DataFrame) -> None:
    de, cross, dc = real_grid()
    fig, axes = plt.subplots(1, 2, figsize=(13, 9.2))

    # left: the real grid
    ax = axes[0]
    areas.plot(ax=ax, color="#f1f0ec", edgecolor="none")
    areas.dissolve("node").boundary.plot(ax=ax, color="#b3b2ab", linewidth=0.8)
    de[de["voltage"] == 220].plot(ax=ax, color=V220, linewidth=0.8)
    de[de["voltage"] == 380].plot(ax=ax, color=V380, linewidth=1.3)
    xmin, ymin, xmax, ymax = areas.total_bounds
    pad = 60_000
    cross.clip((xmin - pad, ymin - pad, xmax + pad, ymax + pad)).plot(ax=ax, color=V380, linewidth=1.3, alpha=0.45)
    dc.clip((xmin - pad, ymin - pad, xmax + pad, ymax + pad)).plot(ax=ax, color=DC, linewidth=1.6,
                                                                  linestyle=(0, (3, 1.5)))
    off = pd.read_csv(Path(__file__).resolve().parents[2] / "data" / "raw" / "grid" / "offshore_connections.csv")
    land = off.drop_duplicates("landing")
    pts = gpd.GeoSeries([Point(x, y) for x, y in zip(land["lon"], land["lat"])], crs="EPSG:4326").to_crs(CRS)
    ax.scatter(pts.x, pts.y, s=34, marker="D", color="white", edgecolor=INK, linewidth=0.9, zorder=4)
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_axis_off()
    km = (de.geometry.length.sum() / 1e3)
    ax.set_title("The real transmission grid in the data (2025)\n"
                 f"{len(de):,} AC lines in Germany, {km:,.0f} km of route, no HVDC line inside Germany",
                 loc="left", fontsize=10.5, color=INK)

    # right: what the model sees
    ax = axes[1]
    order = areas.sort_values("cluster").reset_index(drop=True)
    order.plot(ax=ax, color=[CLUSTER_FILLS[i % 2] for i in range(len(order))], edgecolor="white", linewidth=0.8)
    order.dissolve("node").boundary.plot(ax=ax, color="#b3b2ab", linewidth=0.8)
    cl = pd.read_csv(GRID / "clusters.csv").set_index("cluster")
    cpts = gpd.GeoSeries([Point(x, y) for x, y in zip(cl["lon"], cl["lat"])], index=cl.index,
                         crs="EPSG:4326").to_crs(CRS)
    eq = pd.read_csv(GRID / "border_capacities_clusters.csv")
    for _, r in eq.iterrows():
        seg = LineString([cpts[r["from"]], cpts[r["to"]]])
        ax.plot(*seg.xy, color="#8f8e88", linewidth=0.4 + r["s_nom_MVA"] / 2500, solid_capstyle="round", zorder=2)
    crit.plot(ax=ax, color=ORANGE, linewidth=1.6, zorder=3)
    ax.scatter(cpts.x, cpts.y, s=16, color=INK, zorder=4)
    ax.set_axis_off()
    ax.set_title("What the model works with\n34 clusters (copper plate inside), equivalent lines between them, "
                 f"{len(crit)} monitored real lines", loc="left", fontsize=10.5, color=INK)

    handles = [Line2D([], [], color=V380, lw=1.3, label="380 kV line"),
               Line2D([], [], color=V220, lw=0.8, label="220 kV line"),
               Line2D([], [], color=DC, lw=1.6, ls=(0, (3, 1.5)), label="HVDC link to a neighbour"),
               Line2D([], [], marker="D", color="w", markerfacecolor="white", markeredgecolor=INK, markersize=6,
                      label="offshore wind landing point"),
               Line2D([], [], color="#b3b2ab", lw=0.8, label="TSO area"),
               Line2D([], [], marker="o", color="w", markerfacecolor=INK, markersize=5, label="cluster (model node)"),
               Line2D([], [], color="#8f8e88", lw=2.0, label="equivalent line (width = summed rating)"),
               Line2D([], [], color=ORANGE, lw=1.6, label="critical real line (limited individually)")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.02,
             "Left: 220/380 kV AC lines and HVDC links of the PyPSA-Eur OSM network v0.7 (lines in operation; no 110 kV "
             "distribution grid, no lines under construction such as SuedLink or SuedOstLink). Cross-border lines faded."
             "\nRight: 781 substations grouped into 34 clusters; equivalent lines = all real lines between two clusters "
             "with summed rating; critical lines = real lines above 70 % of rating in ≥ 100 h of the market on the full "
             "grid (critical_lines.py).\nSources: PyPSA-Eur OSM network v0.7 (ODbL); BKG VG250 (dl-de/by-2-0); "
             "offshore connections from the TSOs / Wikipedia; own model.", fontsize=7, color=MUTED, va="top")
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"grid_network_model.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def compare(crit_stats: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per BNetzA element: highest market-overload hours of a critical line on the path between its substations."""
    b = buses()
    branches, _, merged = grid(b)
    subs = locate(b)
    subs["bus"] = subs["bus_id"].map(lambda x: merged.get(x, x))
    g = nx.Graph()
    for _, r in branches.iterrows():
        g.add_edge(r["bus0"], r["bus1"], line=r["line_id"], weight=max(r["length"], 1.0))
    elements = read_elements()
    rows = []
    for _, e in elements.iterrows():
        chain = [s.strip() for s in e["substations"].replace(";", ">").split(">")]
        if pd.notna(e["abroad"]) or len(chain) == 1:
            rows.append({"element": e["element"], "bnetza_h_2023": e["total_h"], "critical_lines": 0,
                         "model_market_overload_h": np.nan, "verdict": "cross-border (not modelled)"})
            continue
        on_path = []
        for a, c in zip(chain, chain[1:]):
            path = nx.shortest_path(g, subs.at[a, "bus"], subs.at[c, "bus"], weight="weight")
            on_path += [g.edges[u, v]["line"] for u, v in zip(path, path[1:])]
        hit = crit_stats.reindex([x for x in on_path if x in crit_stats.index])
        h = int(hit["market_overload_h"].max()) if len(hit) else 0
        verdict = ("found (≥ 100 h)" if h >= 100 else "rarely (< 100 h)" if h > 0 else
                   "not a critical line")
        rows.append({"element": e["element"], "bnetza_h_2023": e["total_h"], "critical_lines": len(hit),
                     "model_market_overload_h": h, "verdict": verdict})
    cmp = pd.DataFrame(rows).sort_values("bnetza_h_2023", ascending=False)
    return cmp, elements, subs


def figure_bottlenecks(areas: gpd.GeoDataFrame, crit: gpd.GeoDataFrame) -> pd.DataFrame:
    cmp, elements, subs = compare(crit.set_index("line_id"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 9.2))
    others = real_grid()[0]
    others = others[~others["line_id"].isin(crit["line_id"])]
    for ax in axes:
        background(ax, areas, others.geometry)
    ax = axes[0]
    for k in range(len(RAMP)):
        part = crit[crit["market_overload_h"].map(klass) == k]
        if len(part):
            part.plot(ax=ax, color=RAMP[k], linewidth=WIDTHS[k], capstyle="round", zorder=3)
    never = crit[crit["market_overload_h"] < 1]
    if len(never):
        never.plot(ax=ax, color=GREY, linewidth=0.8)
    ax.set_title("Model 2025, 106 critical real lines: hours in which the market\nflow exceeds the limit "
                 "(80 % of rating), i.e. redispatch is needed\n(numbered: worst line per location)", loc="left", fontsize=10.5, color=INK)
    town = cluster_names()
    top, used = [], []
    for _, r in crit.sort_values("market_overload_h", ascending=False).iterrows():
        q = r.geometry.interpolate(0.5, normalized=True)
        if r["market_overload_h"] < 100 or len(top) == LABELLED:
            break
        if all(q.distance(u) > LABEL_SPACING for u in used):  # one label per location
            top.append(r)
            used.append(q)
    names = []
    for i, r in enumerate(top, start=1):
        q = r.geometry.interpolate(0.5, normalized=True)
        ax.annotate(str(i), (q.x, q.y), xytext=(7, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=7.5, fontweight="bold", color=INK,
                    bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec=INK, lw=0.6), zorder=5)
        where = town.get(r["cluster0"], r["cluster0"])
        if r["cluster1"] != r["cluster0"]:
            where += f" – {town.get(r['cluster1'], r['cluster1'])}"
        names.append(f"{i}  {where} area, {int(r['voltage'])} kV: {int(r['market_overload_h']):,} h")
    ax.text(0.0, -0.005, "\n".join(names), transform=ax.transAxes, va="top", fontsize=7.2, color=INK,
            linespacing=1.35)
    draw_bnetza(axes[1], elements, subs, cmp.set_index("element")["verdict"].astype(str), "model: ")
    legend(fig, "critical line, never above limit; other real lines light grey")
    found = cmp.groupby("verdict")["bnetza_h_2023"].sum()
    dom = found.drop("cross-border (not modelled)", errors="ignore")
    fig.text(0.01, -0.03,
             f"Of the BNetzA hours on domestic elements, {found.get('found (≥ 100 h)', 0) / dom.sum():.0%} lie on "
             "elements the model finds congested (a critical line on the path between the substations above the limit "
             "in ≥ 100 h).\nLeft: one-zone market dispatch 2025 of the 34-cluster model, flows on the critical lines "
             "from full-grid sensitivities; before redispatch. Right: as in grid_bottlenecks_model_vs_bnetza; the "
             "reference year is 2023, the model 2025.\nSources: Bundesnetzagentur, Quartalsberichte "
             "Netzengpassmanagement Q1–Q4 2023; PyPSA-Eur OSM network v0.7 (ODbL); BKG VG250 (dl-de/by-2-0); own model.",
             fontsize=7, color=MUTED, va="top")
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"grid_bottlenecks_critical_vs_bnetza.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return cmp


def main() -> None:
    pd.set_option("display.width", 220)
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)
    stats = pd.read_csv(GRID / "redispatch_critical_lines_2025_clusters_critical.csv")
    info = pd.read_csv(GRID / "critical_lines_2025.csv")[["line_id", "voltage", "cluster0", "cluster1"]]
    lines = read_net("lines.csv").set_index("line_id")
    crit = stats.merge(info, on="line_id")
    crit = gpd.GeoDataFrame(crit, geometry=geoms(lines.loc[crit["line_id"]].reset_index()).values, crs=CRS)
    figure_network(areas, crit)
    cmp = figure_bottlenecks(areas, crit)
    cmp.to_csv(GRID / "critical_vs_bnetza_2023.csv", index=False)
    print(cmp.to_string(index=False))
    print("\nBNetzA hours by verdict:")
    print(cmp.groupby("verdict")["bnetza_h_2023"].agg(["size", "sum"]).assign(
        share=lambda d: (d["sum"] / d["sum"].sum() * 100).round(0)).to_string())


if __name__ == "__main__":
    main()

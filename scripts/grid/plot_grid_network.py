"""Grid model: map of the transmission grid as modelled.

Figure figures/grid_network_model.pdf
- left: the real 220/380 kV grid in the data (PyPSA-Eur OSM network v0.7): AC lines by voltage, HVDC links to
  neighbours, cross-border AC lines, offshore grid-connection landing points, TSO areas
- right: how the main model uses it: load, wind/solar and plants enter on 34 clusters (the market sees no grid inside
  Germany, zones only through the flow-based limits); the redispatch computes the flows on the real substations and
  lines (n-1 on 380 kV, n1_redispatch.py)

Until 2026-11-23 the right panel showed the old 34-cluster model (equivalent lines between clusters and 106 critical
real lines) and a second figure compared those critical lines with BNetzA; both are archived with that model in
archive/cluster_model/ (Lukas 2026-11-23; deleted 2026-12-01, in git at 75f9781b).

Run:  .venv/bin/python scripts/grid/plot_grid_network.py   (~5 s)
"""

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from shapely import wkt
from shapely.geometry import Point

sys.path.insert(0, str(Path(__file__).resolve().parent))
from border_capacities import CRS, read_net  # noqa: E402
from check_bottlenecks import FIG, INK, MUTED  # noqa: E402
from network import GRID  # noqa: E402

V380, V220, DC = "#1c5cab", "#86b6ef", "#6250d6"
CLUSTER_FILLS = ["#f1f0ec", "#e4e3dd"]
MODEL_LINE = "#8f8e88"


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


def figure_network(areas: gpd.GeoDataFrame) -> None:
    de, cross, dc = real_grid()
    n_subs = len(pd.read_csv(GRID / "buses_clusters.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 9.2))
    xmin, ymin, xmax, ymax = areas.total_bounds
    pad = 60_000
    box = (xmin - pad, ymin - pad, xmax + pad, ymax + pad)

    # left: the real grid
    ax = axes[0]
    areas.plot(ax=ax, color="#f1f0ec", edgecolor="none", rasterized=True)
    areas.dissolve("node").boundary.plot(ax=ax, color="#b3b2ab", linewidth=0.8, rasterized=True)
    de[de["voltage"] == 220].plot(ax=ax, color=V220, linewidth=0.8, rasterized=True)
    de[de["voltage"] == 380].plot(ax=ax, color=V380, linewidth=1.3, rasterized=True)
    cross.clip(box).plot(ax=ax, color=V380, linewidth=1.3, alpha=0.45, rasterized=True)
    dc.clip(box).plot(ax=ax, color=DC, linewidth=1.6, linestyle=(0, (3, 1.5)))
    off = pd.read_csv(Path(__file__).resolve().parents[2] / "data" / "raw" / "grid" / "offshore_connections.csv")
    land = off.drop_duplicates("landing")
    pts = gpd.GeoSeries([Point(x, y) for x, y in zip(land["lon"], land["lat"])], crs="EPSG:4326").to_crs(CRS)
    ax.scatter(pts.x, pts.y, s=34, marker="D", color="white", edgecolor=INK, linewidth=0.9, zorder=4)
    ax.set_xlim(box[0], box[2])
    ax.set_ylim(box[1], box[3])
    ax.set_axis_off()
    km = (de.geometry.length.sum() / 1e3)
    ax.set_title("The real transmission grid in the data (2025)\n"
                 f"{len(de):,} AC lines in Germany, {km:,.0f} km of route,\nno HVDC line inside Germany",
                 loc="left", fontsize=10.5, color=INK)

    # right: what the main model works with
    ax = axes[1]
    order = areas.sort_values("cluster").reset_index(drop=True)
    order.plot(ax=ax, color=[CLUSTER_FILLS[i % 2] for i in range(len(order))], edgecolor="white", linewidth=0.8, rasterized=True)
    order.dissolve("node").boundary.plot(ax=ax, color="#b3b2ab", linewidth=0.8, rasterized=True)
    de.plot(ax=ax, color=MODEL_LINE, linewidth=0.5, zorder=2, rasterized=True)
    cl = pd.read_csv(GRID / "clusters.csv").set_index("cluster")
    cpts = gpd.GeoSeries([Point(x, y) for x, y in zip(cl["lon"], cl["lat"])], index=cl.index,
                         crs="EPSG:4326").to_crs(CRS)
    ax.scatter(cpts.x, cpts.y, s=16, color=INK, zorder=4)
    ax.set_xlim(box[0], box[2])
    ax.set_ylim(box[1], box[3])
    ax.set_axis_off()
    ax.set_title(f"What the model works with\n{len(cl)} clusters (inputs, market), redispatch on "
                 f"{n_subs} substations", loc="left", fontsize=10.5, color=INK)

    handles = [Line2D([], [], color=V380, lw=1.3, label="380 kV line"),
               Line2D([], [], color=V220, lw=0.8, label="220 kV line"),
               Line2D([], [], color=DC, lw=1.6, ls=(0, (3, 1.5)), label="HVDC link to a neighbour"),
               Line2D([], [], marker="D", color="w", markerfacecolor="white", markeredgecolor=INK, markersize=6,
                      label="offshore wind landing point"),
               Line2D([], [], color="#b3b2ab", lw=0.8, label="TSO area"),
               Line2D([], [], marker="o", color="w", markerfacecolor=INK, markersize=5,
                      label="cluster (inputs and market)"),
               Line2D([], [], color=MODEL_LINE, lw=1.2, label="real line in the redispatch")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.15,
             "Left: 220/380 kV AC lines and HVDC links of the PyPSA-Eur OSM network v0.7 (lines in operation; no 110 kV "
             "distribution grid, no lines under construction such as SuedLink or SuedOstLink). Cross-border lines faded."
             f"\nRight: load, wind/solar and plants are placed on {len(cl)} clusters (shaded areas); the market has no "
             "grid limits inside Germany (zones only through flow-based limits); the redispatch places the cluster "
             f"values on the {n_subs} substations and\nkeeps every real line within its limit (n-1 on 380 kV, 120 % "
             "after an outage). Sources: PyPSA-Eur OSM network v0.7 (ODbL); BKG VG250 (dl-de/by-2-0); offshore "
             "connections from the TSOs / Wikipedia; own model.", fontsize=7, color=MUTED, va="top")
    # dense layers (areas, borders, lines) are rasterised at 300 dpi, text and markers stay vector:
    # the all-vector map had ~325,000 path segments and froze PDF viewers on zoom
    for ext in ("pdf",):
        fig.savefig(FIG / f"grid_network_model.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)
    figure_network(areas)


if __name__ == "__main__":
    main()

"""Grid model: map of the transmission grid as modelled.

Figure figures/grid_network_model.pdf
- the real 220/380 kV grid in the data (PyPSA-Eur OSM network v0.7) as the redispatch uses it: AC lines by voltage,
  the 781 substations, HVDC links to neighbours, cross-border AC lines (faded), offshore landing points, TSO areas.
  Since 2026-12-10 one map at printed size for the thesis (Lukas: the 34-cluster panel was dropped); caption and
  sources are in the thesis.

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
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from border_capacities import CRS, read_net  # noqa: E402
from check_bottlenecks import FIG, INK  # noqa: E402
from network import GRID  # noqa: E402

V380, V220, DC = "#1c5cab", "#86b6ef", "#6250d6"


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
    """One map of the grid as the redispatch uses it (thesis Figure, printed size, caption in LaTeX)."""
    import thesis_style
    thesis_style.use()
    de, cross, dc = real_grid()
    b = read_net("buses.csv").set_index("bus_id")
    subs = b.loc[pd.read_csv(GRID / "buses_clusters.csv")["bus_id"]]
    spts = gpd.GeoSeries([Point(x, y) for x, y in zip(subs["x"], subs["y"])], crs="EPSG:4326").to_crs(CRS)
    fig, ax = plt.subplots(figsize=(4.4, 5.3))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0.12)
    xmin, ymin, xmax, ymax = areas.total_bounds
    pad = 45_000
    box = (xmin - pad, ymin - pad, xmax + pad, ymax + pad)

    tso = areas.dissolve("node")
    tso.plot(ax=ax, color="#f1f0ec", edgecolor="none", rasterized=True)
    tso.boundary.plot(ax=ax, color="#c9c8c1", linewidth=0.6, rasterized=True)
    de[de["voltage"] == 220].plot(ax=ax, color=V220, linewidth=0.7, rasterized=True)
    de[de["voltage"] == 380].plot(ax=ax, color=V380, linewidth=1.0, rasterized=True)
    cross.clip(box).plot(ax=ax, color=V380, linewidth=1.0, alpha=0.4, rasterized=True)
    dc.clip(box).plot(ax=ax, color=DC, linewidth=1.3, linestyle=(0, (3, 1.5)))
    ax.scatter(spts.x, spts.y, s=3.5, color=INK, linewidths=0, zorder=3, rasterized=True)
    off = pd.read_csv(Path(__file__).resolve().parents[2] / "data" / "raw" / "grid" / "offshore_connections.csv")
    land = off.drop_duplicates("landing")
    pts = gpd.GeoSeries([Point(x, y) for x, y in zip(land["lon"], land["lat"])], crs="EPSG:4326").to_crs(CRS)
    ax.scatter(pts.x, pts.y, s=22, marker="D", color="white", edgecolor=INK, linewidth=0.8, zorder=4)
    ax.set_xlim(box[0], box[2])
    ax.set_ylim(box[1], box[3])
    ax.set_axis_off()

    handles = [Line2D([], [], color=V380, lw=1.2, label="380 kV line"),
               Line2D([], [], color=V220, lw=0.9, label="220 kV line"),
               Line2D([], [], color=DC, lw=1.3, ls=(0, (3, 1.5)), label="HVDC link to a neighbour"),
               Line2D([], [], marker="o", color="w", markerfacecolor=INK, markersize=3,
                      label=f"substation ({len(subs)})"),
               Line2D([], [], marker="D", color="w", markerfacecolor="white", markeredgecolor=INK, markersize=5,
                      label="offshore wind landing point"),
               Line2D([], [], color="#c9c8c1", lw=0.8, label="TSO control area")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.8, columnspacing=1.2)
    # dense layers (areas, borders, lines) are rasterised at 300 dpi, text and markers stay vector:
    # the all-vector map had ~325,000 path segments and froze PDF viewers on zoom
    fig.savefig(FIG / "grid_network_model.pdf", dpi=300)
    plt.close(fig)
    print(f"{len(de)} AC lines in Germany, {de.geometry.length.sum() / 1e3:,.0f} km, {len(subs)} substations")


def main() -> None:
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)
    figure_network(areas)


if __name__ == "__main__":
    main()

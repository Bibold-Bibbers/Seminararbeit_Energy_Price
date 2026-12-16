"""Grid model, dashboard draft: city nodes and bidding-zone configurations (1 / 2 / 3 / 4 / 5 zones).

Robin (2026-10-28) asked for a dashboard with a choice of the number of German bidding zones and nodes at the big
cities. Decided by Lukas 2026-10-28: flows stay on the real grid (780 substations); the cities are the nodes shown in
the dashboard and the building blocks of the zone borders. This script is the draft for choosing cities and borders.

Nodes (Lukas 2026-10-28: the 34 clusters of the cluster network, preferred over a city list with minimum spacing):
each cluster at its model position (clusters.csv), named by region (REGIONS; the largest town alone misled, e.g.
"Hamburg" for the West Mecklenburg cluster because Hamburg's grid is 50Hertz), tied to the nearest 380 kV
substation of the cluster (its main supply point in the transmission grid).

Zone configurations, one zone per substation (since 2026-11-23, Lukas: option C; before, every cluster took the
majority zone of its substations; a cluster cut by a zone border is now split into zone pieces, zone_pieces.py):
- 1 zone: status quo
- ENTSO-E splits DE2 / DE3 / DE4 / DE5 (z2, z3_entsoe, z4_entsoe, z5_entsoe) = the configurations ENTSO-E assessed,
  ACER IDs 2 / 12 / 13 / 14 (since 2026-12-15, Lukas: "I want them to be the same as ENTSO-E splits ids"). DE2 and
  DE5 are read from the maps of the Bidding Zone Review 2025, Annex I pp. 132 and 134, by the nearest map dot
  (zones_from_maps.py -> zone_map_reading.csv). The annex prints ACER's default configurations 3 / 4 for DE3 / DE4,
  which cut the Ruhr; ENTSO-E assessed their fallbacks 12 / 13, "modified version of configuration 3 [4] to align with
  Amprion's control area borders" (Annex I p. 133; pp. 98-99 and Figure 63). So DE3 (ID 12) = the map of
  configuration 3 with every Amprion substation in the South zone, and DE4 (ID 13) = DE5 with Schleswig-Holstein back
  in the East zone (ID 14 is "configuration 13 including a new bidding zone in Schleswig-Holstein", p. 134). Before
  2026-12-15 DE3 / DE4 were configurations 3 / 4 as read from the maps
- 3 / 4 zones, TSO alternative (z3_tso, z4_tso), by rule from the TSO area: north (50Hertz + TenneT North) / west
  (Amprion) / south (TenneT South + TransnetBW); 4 zones = north split into 50Hertz (East) and TenneT North
  (North-West). Amprion's substations in Bavaria and Baden-Württemberg (Augsburg, Mannheim) count as "South", so the
  West zone has no exclaves (Lukas 2026-11-23); Hamburg (50Hertz) stays East in 4 TSO, an exclave (Lukas 2026-11-23)

Outputs: data/processed/grid/city_nodes.csv, zone_configs.csv (zone per substation and configuration),
figures/grid_bidding_zones.pdf (the six splits for the thesis; the draft with the 34 nodes was dropped 2026-12-10)

Run:  .venv/bin/python scripts/grid/city_zones.py   (~5 s)
"""

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from shapely.geometry import MultiPoint
from shapely.ops import voronoi_diagram

sys.path.insert(0, str(Path(__file__).resolve().parent))
from border_capacities import CRS  # noqa: E402
from check_bottlenecks import FIG, INK, MUTED, cluster_names  # noqa: E402
from network import GRID  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STATES = ROOT / "data" / "raw" / "grid" / "states"
SH_HH = ("Schleswig-Holstein", "Hamburg")  # moved to the eastern zone in DE4
AMPRION_SOUTH = ("Bayern", "Baden-Württemberg")  # Amprion's pockets in the south (Augsburg, Mannheim) join "South"

CONFIGS = {  # name -> (title, zone per node; "TenneT_North_SH" = TenneT North inside SH/HH)
    "z1": ("1 zone (status quo)", {}),
    "z2": ("2 zones: DE2 (ENTSO-E)", None),
    "z3_entsoe": ("3 zones: DE3 (ENTSO-E)", None),  # None = read from the ENTSO-E map (zones_from_maps.py)
    "z3_tso": ("3 zones: TSO alternative", {"50Hertz": "North", "TenneT_North": "North", "TenneT_North_SH": "North",
                                            "Amprion": "West"}),
    "z4_entsoe": ("4 zones: DE4 (ENTSO-E)", None),
    "z4_tso": ("4 zones: TSO alternative", {"TenneT_North": "North-West", "TenneT_North_SH": "North-West",
                                            "50Hertz": "East", "Amprion": "West"}),
    "z5_entsoe": ("5 zones: DE5 (ENTSO-E)", None),
}
REGIONS = {  # cluster -> region name for the dashboard (from its area, towns and state; Lukas 2026-10-28)
    "50Hertz_1": "Western Pomerania", "50Hertz_2": "West Mecklenburg", "50Hertz_3": "Berlin/Brandenburg",
    "50Hertz_4": "Saxony-Anhalt", "50Hertz_5": "Lusatia/Dresden", "50Hertz_6": "Leipzig/Chemnitz",
    "50Hertz_7": "Thuringia",
    "Amprion_1": "Emsland/Osnabrück", "Amprion_2": "Münsterland/East Ruhr", "Amprion_3": "Ruhr/Düsseldorf",
    "Amprion_4": "Rhineland (Cologne/Aachen)", "Amprion_5": "Siegerland", "Amprion_6": "Middle Rhine (Koblenz)",
    "Amprion_7": "Rhine-Main West (Mainz/Darmstadt)", "Amprion_8": "Eifel/Trier", "Amprion_9": "Rhine-Neckar",
    "Amprion_10": "Saarland/Palatinate", "Amprion_11": "Bavarian Swabia",
    "TenneT_North_1": "SH West Coast", "TenneT_North_2": "SH North (Kiel/Flensburg)",
    "TenneT_North_3": "Lower Elbe/Lübeck", "TenneT_North_4": "East Frisia/Ems Coast", "TenneT_North_5": "Lüneburg Heath",
    "TenneT_North_6": "Bremen/Oldenburg", "TenneT_North_7": "Hanover/Brunswick", "TenneT_North_8": "East Westphalia",
    "TenneT_South_1": "North Hesse", "TenneT_South_2": "Frankfurt/Lower Franconia",
    "TenneT_South_3": "Franconia/Upper Palatinate", "TenneT_South_4": "Lower Bavaria",
    "TenneT_South_5": "Munich/Upper Bavaria",
    "TransnetBW_1": "North Baden (Karlsruhe)", "TransnetBW_2": "Württemberg (Stuttgart)",
    "TransnetBW_3": "South Baden/Lake Constance",
}
DEFAULT = "South"  # every node not listed
ZONE_COLOURS = {"Germany": "#e4e3dd", "North": "#86b6ef", "North-West": "#86b6ef", "East": "#c5b8f0",
                "West": "#f2c38a", "South": "#b9dcb0", "Schleswig-Holstein": "#f4a7b9"}


def sub_node(node: str, state: str) -> str:
    if node == "TenneT_North" and state in SH_HH:
        return "TenneT_North_SH"
    return "Amprion_South" if node == "Amprion" and state in AMPRION_SOUTH else node


def zone(config: str, node: str) -> str:
    """Zone of a TSO sub-node in a rule-based configuration (z1, z3_tso, z4_tso)."""
    assert config == "z1" or CONFIGS[config][1] is not None, f"{config} is read from the ENTSO-E map"
    return "Germany" if config == "z1" else CONFIGS[config][1].get(node, DEFAULT)


def substations() -> gpd.GeoDataFrame:
    b = pd.read_csv(GRID / "buses_nodes.csv")
    b["kv"] = b["bus_id"].str.rsplit("-", n=1).str[-1].astype(int)
    b["sub_node"] = [sub_node(n, s) for n, s in zip(b["node"], b["state"])]
    b["cluster"] = b["bus_id"].map(pd.read_csv(GRID / "buses_clusters.csv").set_index("bus_id")["cluster"])
    maps = pd.read_csv(GRID / "zone_map_reading.csv").pivot(index="bus_id", columns="config", values="zone")
    for c in CONFIGS:  # one zone per substation: ENTSO-E splits from the map, the others by rule from the TSO node
        if CONFIGS[c][1] is None:
            b[c] = b["bus_id"].map(maps[c])
            assert b[c].notna().all(), f"{c}: substation without a map zone"
        else:
            b[c] = b["sub_node"].map(lambda n, c=c: zone(c, n))
    # DE3 / DE4 = ENTSO-E's fallback configurations 12 / 13 (see the docstring; Lukas 2026-12-15)
    b.loc[b["node"] == "Amprion", "z3_entsoe"] = "South"  # ID 12: configuration 3 aligned with Amprion's area
    b["z4_entsoe"] = b["z5_entsoe"].replace({"Schleswig-Holstein": "East"})  # ID 13 = ID 14 without the SH zone
    return gpd.GeoDataFrame(b, geometry=gpd.points_from_xy(b["x"], b["y"]), crs="EPSG:4326").to_crs(CRS)


def cities(subs: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """The 34 clusters at their model position, named by region (REGIONS) and tied to the nearest
    380 kV substation of the cluster."""
    cl = pd.read_csv(GRID / "clusters.csv")
    cl["region"] = cl["cluster"].map(REGIONS)
    cl["municipality"] = cl["cluster"].map(cluster_names())  # largest town
    pts = gpd.GeoDataFrame(cl[["cluster", "region", "municipality"]], geometry=gpd.points_from_xy(cl["lon"], cl["lat"]),
                           crs="EPSG:4326").to_crs(CRS)
    member = pd.read_csv(GRID / "buses_clusters.csv").set_index("bus_id")["cluster"]
    ehv = subs[subs["kv"] >= 380].assign(cluster=lambda d: d["bus_id"].map(member))
    rows = []
    for _, r in pts.iterrows():
        own = ehv[ehv["cluster"] == r["cluster"]]
        own = own if len(own) else ehv  # cluster with 220 kV only: nearest 380 kV anywhere
        s = own.loc[own.distance(r.geometry).idxmin()]
        rows.append({**r.to_dict(), "bus_id": s["bus_id"], "node": s["node"],
                     **{c: s[c] for c in CONFIGS}, "dist_km": round(s.geometry.distance(r.geometry) / 1000, 1)})
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=CRS)


def substation_cells(subs: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Voronoi cell of every substation site, clipped to Germany (used to draw zones per substation)."""
    states = gpd.read_file(STATES / "vg250_lan.gpkg").to_crs(CRS)
    de = states.union_all()
    pts = subs.drop_duplicates(subset="geometry")
    cells = gpd.GeoSeries(list(voronoi_diagram(MultiPoint(list(pts.geometry)),
                                               envelope=de.envelope.buffer(50_000)).geoms), crs=CRS)
    out = gpd.sjoin(gpd.GeoDataFrame(geometry=cells), pts[["bus_id", "geometry"]], predicate="contains")
    out["geometry"] = out.geometry.intersection(de)
    return out[["bus_id", "geometry"]].reset_index(drop=True)


def zone_areas(config: str, subs: gpd.GeoDataFrame, cells: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Zones as the union of their substations' cells."""
    return cells.assign(zone=cells["bus_id"].map(subs.set_index("bus_id")[config])).dissolve("zone").reset_index()


def plot(subs: gpd.GeoDataFrame, city: gpd.GeoDataFrame) -> None:
    states = gpd.read_file(STATES / "vg250_lan.gpkg").to_crs(CRS)
    cells = substation_cells(subs)
    fig, axes = plt.subplots(2, 4, figsize=(18, 12.5))
    axes.flat[-1].set_axis_off()
    for ax, c in zip(axes.flat, CONFIGS):
        z = zone_areas(c, subs, cells)
        z.plot(ax=ax, color=z["zone"].map(ZONE_COLOURS), edgecolor="white", linewidth=1.5, rasterized=True)
        states.boundary.plot(ax=ax, color=MUTED, linewidth=0.5, linestyle=(0, (3, 2)), rasterized=True)
        subs.plot(ax=ax, color=MUTED, markersize=1.5, alpha=0.5, rasterized=True)
        for p, q in zip(city.geometry, subs.set_index("bus_id").loc[city["bus_id"]].geometry):
            ax.plot([p.x, q.x], [p.y, q.y], color=INK, lw=0.6)
        city.plot(ax=ax, color=INK, markersize=14, zorder=3)
        if c == "z1":
            for _, r in city.iterrows():
                ax.annotate(r["region"], (r.geometry.x, r.geometry.y), xytext=(3, 2),
                            textcoords="offset points", fontsize=5.5, color=INK)
        for _, r in z.iterrows():
            if r["zone"] != "Germany":
                n = int((city[c] == r["zone"]).sum())
                ax.annotate(f"{r['zone']}\n{n} nodes", (r.geometry.representative_point().x,
                            r.geometry.representative_point().y), ha="center", fontsize=8, weight="bold",
                            color=INK, alpha=0.8)
        ax.set_title(CONFIGS[c][0], fontsize=10.5, loc="left", color=INK)
        ax.set_axis_off()
    handles = [Patch(color=ZONE_COLOURS["North"], label="North / North-West"), Patch(color=ZONE_COLOURS["East"],
               label="East"), Patch(color=ZONE_COLOURS["West"], label="West"), Patch(color=ZONE_COLOURS["South"],
               label="South"), Patch(color=ZONE_COLOURS["Schleswig-Holstein"], label="Schleswig-Holstein")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"Draft: {len(city)} nodes = the clusters of the cluster network, named by region, tied to their nearest 380 kV substation (line), and zone "
                 "configurations\nzone per substation; ENTSO-E splits read from the Bidding Zone Review 2025 maps (Annex I pp. "
                 "132-134, nearest dot); grey dots = 781 substations, dashed = federal states", fontsize=10.5, color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    # dense layers (zone areas, state borders, substations) are rasterised at 300 dpi, text stays vector:
    # the all-vector map had ~700,000 path segments and froze PDF viewers on zoom
    for ext in ("pdf",):
        fig.savefig(FIG / f"grid_city_zones_draft.{ext}", dpi=300)


def plot_splits(subs: gpd.GeoDataFrame) -> None:
    """Thesis figure (2026-12-10, Lukas: without the 34 nodes): the six splits, zone per substation, at printed
    size; caption and sources in the thesis."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import thesis_style
    from matplotlib import patheffects
    thesis_style.use()
    states = gpd.read_file(STATES / "vg250_lan.gpkg").to_crs(CRS)
    cells = substation_cells(subs)
    splits = ["z2", "z3_entsoe", "z4_entsoe", "z5_entsoe", "z3_tso", "z4_tso"]  # ENTSO-E first, then the TSO areas
    fig, axes = plt.subplots(2, 3, figsize=(thesis_style.TEXT_WIDTH, 5.9))
    fig.subplots_adjust(left=0.0, right=1.0, top=0.95, bottom=0.07, wspace=0.02, hspace=0.1)
    for ax, c in zip(axes.flat, splits):
        z = zone_areas(c, subs, cells)
        z.plot(ax=ax, color=z["zone"].map(ZONE_COLOURS), edgecolor="white", linewidth=1.0, rasterized=True)
        states.boundary.plot(ax=ax, color="#9a9993", linewidth=0.3, rasterized=True)
        subs.plot(ax=ax, color="#5f5e59", markersize=0.25, alpha=0.3, rasterized=True)
        for _, r in z.iterrows():
            pt = r.geometry.representative_point()
            ax.annotate(r["zone"].replace("Schleswig-Holstein", "Schleswig-\nHolstein"), (pt.x, pt.y), ha="center",
                        va="center", fontsize=6.5, color=INK, linespacing=1.0,
                        path_effects=[patheffects.withStroke(linewidth=1.8, foreground="white", alpha=0.8)])
        ax.set_title(CONFIGS[c][0].replace(" alternative", " areas"), fontsize=8.5, loc="left", color=INK, pad=2)
        ax.set_axis_off()
    handles = [Patch(color=ZONE_COLOURS["North"], label="North / North-West"),
               Patch(color=ZONE_COLOURS["East"], label="East"), Patch(color=ZONE_COLOURS["West"], label="West"),
               Patch(color=ZONE_COLOURS["South"], label="South"),
               Patch(color=ZONE_COLOURS["Schleswig-Holstein"], label="Schleswig-Holstein")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, handlelength=1.2, columnspacing=1.2)
    # dense layers rasterised at 300 dpi, text vector (the all-vector map froze PDF viewers on zoom)
    fig.savefig(FIG / "grid_bidding_zones.pdf", dpi=300)
    plt.close(fig)


def main() -> None:
    subs = substations()
    city = cities(subs)
    subs[["bus_id", "kv", "node", "state", "cluster", *CONFIGS]].to_csv(GRID / "zone_configs.csv", index=False)
    city.drop(columns="geometry").to_csv(GRID / "city_nodes.csv", index=False)
    print(city[["cluster", "region", "municipality", "dist_km", "node", "z3_entsoe", "z4_entsoe"]]
          .to_string(index=False))
    print("\nsubstations per zone:")
    for c in CONFIGS:
        print(f"  {c:10s}", subs[c].value_counts().to_dict())
    plot_splits(subs)


if __name__ == "__main__":
    main()

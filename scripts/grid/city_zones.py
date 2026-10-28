"""Grid model, dashboard draft: city nodes and bidding-zone configurations (1 / 2 / 3 / 4 zones).

Robin (2026-10-28) asked for a dashboard with a choice of the number of German bidding zones and nodes at the big
cities. Decided by Lukas 2026-10-28: flows stay on the real grid (780 substations); the cities are the nodes shown in
the dashboard and the building blocks of the zone borders. This script is the draft for choosing cities and borders.

Nodes (Lukas 2026-10-28: the 34 clusters of the cluster network, preferred over a city list with minimum spacing):
each cluster at its model position (clusters.csv), named by region (REGIONS; the largest town alone misled, e.g.
"Hamburg" for the West Mecklenburg cluster because Hamburg's grid is 50Hertz), tied to the nearest 380 kV
substation of the cluster (its main supply point in the transmission grid).

Zone configurations, every substation assigned through its TSO node (and state where needed):
- 1 zone: status quo
- DE2: ENTSO-E Bidding Zone Review 2025, ACER ID 2 (north = 50Hertz + TenneT North), as in step 5
- DE3 (ENTSO-E, ACER ID 12): J1 = TenneT North, J2 = 50Hertz, J3 = Amprion + TenneT South + TransnetBW
- DE4 (ENTSO-E, ACER ID 13): J1 = TenneT North without Schleswig-Holstein, J2 = Amprion, J3 = 50Hertz +
  Schleswig-Holstein + Hamburg, J4 = TenneT South + TransnetBW
- Amprion's substations in Bavaria and Baden-Württemberg (Augsburg, Mannheim) count as "South" in every split, so
  that the West zone is contiguous (the DE4 map also puts them in the south)
- 3 / 4 zones, TSO alternative: north (50Hertz + TenneT North) / west (Amprion) / south (TenneT South + TransnetBW);
  4 zones = the same with north split into 50Hertz and TenneT North (= DE4 without moving Schleswig-Holstein)
The ENTSO-E borders are read from the substation maps in Annex I of the report (pp. 132-133), so they are
approximate: https://eepublicdownloads.blob.core.windows.net/public-cdn-container/clean-documents/Network%20codes%20documents/NC%20CACM/BZR/2025/Bidding_Zone_Review_of_the_2025_Target_Year.pdf

Outputs: data/processed/grid/city_nodes.csv, zone_configs.csv (zone per substation and configuration),
figures/grid_city_zones_draft.{png,pdf}

Run:  .venv/bin/python scripts/grid/city_zones.py   (~5 s)
"""

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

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
    "z2": ("2 zones: DE2 (ENTSO-E = TSO)", {"50Hertz": "North", "TenneT_North": "North", "TenneT_North_SH": "North"}),
    "z3_entsoe": ("3 zones: DE3 (ENTSO-E)", {"TenneT_North": "North-West", "TenneT_North_SH": "North-West",
                                             "50Hertz": "East"}),
    "z3_tso": ("3 zones: TSO alternative", {"50Hertz": "North", "TenneT_North": "North", "TenneT_North_SH": "North",
                                            "Amprion": "West"}),
    "z4_entsoe": ("4 zones: DE4 (ENTSO-E)", {"TenneT_North": "North-West", "TenneT_North_SH": "East",
                                             "50Hertz": "East", "Amprion": "West"}),
    "z4_tso": ("4 zones: TSO alternative", {"TenneT_North": "North-West", "TenneT_North_SH": "North-West",
                                            "50Hertz": "East", "Amprion": "West"}),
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
                "West": "#f2c38a", "South": "#b9dcb0"}


def sub_node(node: str, state: str) -> str:
    if node == "TenneT_North" and state in SH_HH:
        return "TenneT_North_SH"
    return "Amprion_South" if node == "Amprion" and state in AMPRION_SOUTH else node


def zone(config: str, node: str) -> str:
    return "Germany" if config == "z1" else CONFIGS[config][1].get(node, DEFAULT)


def substations() -> gpd.GeoDataFrame:
    b = pd.read_csv(GRID / "buses_nodes.csv")
    b["kv"] = b["bus_id"].str.rsplit("-", n=1).str[-1].astype(int)
    b["sub_node"] = [sub_node(n, s) for n, s in zip(b["node"], b["state"])]
    for c in CONFIGS:
        b[c] = b["sub_node"].map(lambda n, c=c: zone(c, n))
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


def zone_areas(config: str) -> gpd.GeoDataFrame:
    areas = gpd.read_file(GRID / "node_areas.gpkg").to_crs(CRS)
    states = gpd.read_file(STATES / "vg250_lan.gpkg").to_crs(CRS)
    sh = states[states["state"].isin(SH_HH)].union_all()
    south = states[states["state"].isin(AMPRION_SOUTH)].union_all()
    tn, am = areas[areas["node"] == "TenneT_North"], areas[areas["node"] == "Amprion"]
    parts = [areas[~areas["node"].isin(["TenneT_North", "Amprion"])],
             tn.assign(geometry=tn.difference(sh)), tn.assign(node="TenneT_North_SH", geometry=tn.intersection(sh)),
             am.assign(geometry=am.difference(south)), am.assign(node="Amprion_South", geometry=am.intersection(south))]
    a = pd.concat(parts, ignore_index=True)
    a["zone"] = a["node"].map(lambda n: zone(config, n))
    return a.dissolve("zone").reset_index()


def plot(subs: gpd.GeoDataFrame, city: gpd.GeoDataFrame) -> None:
    states = gpd.read_file(STATES / "vg250_lan.gpkg").to_crs(CRS)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 12.5))
    for ax, c in zip(axes.flat, CONFIGS):
        z = zone_areas(c)
        z.plot(ax=ax, color=z["zone"].map(ZONE_COLOURS), edgecolor="white", linewidth=1.5)
        states.boundary.plot(ax=ax, color=MUTED, linewidth=0.5, linestyle=(0, (3, 2)))
        subs.plot(ax=ax, color=MUTED, markersize=1.5, alpha=0.5)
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
               label="South")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"Draft: {len(city)} nodes = the clusters of the cluster network, named by region, tied to their nearest 380 kV substation (line), and zone "
                 "configurations\nENTSO-E borders read from the Bidding Zone Review 2025 maps (approximate); "
                 "grey dots = 780 substations, dashed = federal states", fontsize=10.5, color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"grid_city_zones_draft.{ext}", dpi=200 if ext == "png" else None)


def main() -> None:
    subs = substations()
    city = cities(subs)
    subs[["bus_id", "kv", "node", "state", *CONFIGS]].to_csv(GRID / "zone_configs.csv", index=False)
    city.drop(columns="geometry").to_csv(GRID / "city_nodes.csv", index=False)
    print(city[["cluster", "region", "municipality", "dist_km", "node", "z3_entsoe", "z4_entsoe"]]
          .to_string(index=False))
    print("\nsubstations per zone:")
    for c in CONFIGS:
        print(f"  {c:10s}", subs[c].value_counts().to_dict())
    plot(subs, city)


if __name__ == "__main__":
    main()

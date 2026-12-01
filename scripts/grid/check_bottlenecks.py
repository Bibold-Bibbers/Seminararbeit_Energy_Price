"""Grid model: helpers for comparing the model's bottlenecks with the overloaded grid elements reported by the
Bundesnetzagentur (used by full_grid_flows.py, n1_screening.py, n1_redispatch.py, plot_n1_redispatch.py, the
dashboard and others).

Reference: Bundesnetzagentur, Quartalsberichte Netzengpassmanagement, Q1-Q4 2023, table "Überlastete Netzelemente
der ÜNB" (most overloaded elements per quarter from the TSOs' PRD1 operational planning process, duration in hours;
the duration is summed over the circuits of an element, so it can exceed the hours of a quarter). Transcribed in
data/raw/grid/bnetza_overloaded_elements_2023.csv. These are the newest reports with an element list: from 2024 the
Bundesnetzagentur publishes congestion figures on SMARD.de without it. So the reference is 2023 and the model 2025;
the structural bottlenecks are compared, not the hours.

Helpers
- SUBSTATIONS / locate(): each named substation matched to a model bus by its OpenStreetMap id (the PyPSA-Eur OSM
  buses carry the ids of their substations; found by name in data/raw/grid/osm_substations_DE.json), else by
  coordinates to the nearest bus
- read_elements(): the BNetzA elements with their total hours; buses(), cluster_names()
- map styling shared by the bottleneck maps: hour classes (BINS, RAMP, WIDTHS, klass), background(), draw_bnetza(),
  legend()

The old 34-cluster check that ran here (equivalent lines between clusters vs. BNetzA, figure
grid_bottlenecks_model_vs_bnetza) is archived with the 34-cluster model in archive/cluster_model/ (2026-11-23, Lukas; deleted 2026-12-01, in git at 75f9781b).
"""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from shapely.geometry import LineString, Point

sys.path.insert(0, str(Path(__file__).resolve().parent))
from border_capacities import CRS  # noqa: E402
from split_tennet import load_population  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GRID = ROOT / "data" / "processed" / "grid"
RAW = ROOT / "data" / "raw" / "grid" / "bnetza_overloaded_elements_2023.csv"
FIG = ROOT / "figures"
NORTH = ("50Hertz", "TenneT_North")  # northern zone of the DE2 split (ENTSO-E Bidding Zone Review 2025)

# substation -> OSM id of the substation (way/<id>), optionally with the TSO node where two TSOs share a site;
# or (lon, lat) where no model bus carries the substation's id (nearest bus is used)
SUBSTATIONS = {
    "Dörpen": "way/1280843651", "Diele": "way/1280840212", "Niederlangen": "way/797009308", "Meppen": "way/206289192",
    "Hanekenfähr": "way/61918154", "Rhede": "way/32042992", "Gronau": "way/952346322",
    "Ovenstädt": "way/24604789", "Eickum": "way/24230738", "Bechterdissen": "way/957746797",
    "Gütersloh": "way/1457148205", "Landesbergen": "way/27739871", "Wechold": "way/28812249",
    "Sottrum": "way/955268863", "Dollern": "way/24502420", "Elsfleth": "way/829116805",
    "Sankt Hülfe": "way/32904794", "Ganderkesee": "way/24493551", "Wilster": "way/525964629",
    "Audorf": "way/35176751", "Stadorf": "way/28343121", "Lüneburg": "way/28327356", "Krümmel": "way/1089911133",
    "Wahle": "way/24262656", "Helmstedt": "way/26474759", "Wolmirstedt": "way/26472665", "Grohnde": "way/24413992",
    "Vörden": "way/42681484", "Würgassen": (9.390, 51.637), "Sandershausen": "way/172997498",
    "Bergshausen": "way/156960655", "Borken": "way/156673636", "Gießen": "way/1464561951",
    "Mecklar": "way/29309786", "Dipperz": "way/148446247", "Vieselbach": "way/947801636",
    "Eisenach": "way/948341123", "Großkrotzenburg": "way/42410916", "Dettingen": "way/42372159",
    "Urberach": "way/23284340", "Bischofsheim": "way/24685992", "Pfungstadt": "way/147521567",
    "Bürstadt": "way/149987048", "Hoheneck": ("way/25786404", "Amprion"), "Lambsheim": "way/600395952",
    "Weingarten": "way/259561755", "Daxlanden": "way/152261133", "Maximiliansau": "way/1467276102",
    "Grafenrheinfeld": "way/108797675", "Stalldorf": "way/31653753", "Oberbachern": "way/18629425",
    "Ottenhofen": "way/26245195", "Sittling": "way/24759324", "Altheim": (12.196, 48.583), "Simbach": (13.024, 48.265),
    "Emscherbruch": "way/1076001174", "Mengede": "way/32472806", "Ensdorf": "way/82773910",
    "Oberzier": "way/26593929", "Tiengen": ("way/31367940", "Amprion"), "Hagenwerder": "way/59026005",
    "Vierraden": "way/170123812", "Neuenhagen": "way/942448206", "Pasewalk": "way/943444232",
}
BINS = [1, 100, 500, 1000, 2000, np.inf]  # hours, same classes in both panels
BIN_LABELS = ["1–100 h", "100–500 h", "500–1,000 h", "1,000–2,000 h", "> 2,000 h"]
RAMP = ["#9ec5f4", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]  # sequential blue, light -> dark
WIDTHS = [0.9, 1.4, 2.0, 2.8, 3.8]
GREY, INK, MUTED = "#c9c8c2", "#1d1d1b", "#6b6a65"


def buses() -> pd.DataFrame:
    b = pd.read_csv(GRID / "buses_nodes.csv").merge(pd.read_csv(GRID / "buses_clusters.csv")[["bus_id", "cluster"]],
                                                    on="bus_id")
    b["key"] = b["bus_id"].str.replace("virtual_", "").str.split(r"[-:]", regex=True).str[0]
    return b


def locate(b: pd.DataFrame) -> pd.DataFrame:
    """Substation -> lon, lat, cluster, node, model bus."""
    rows = {}
    for name, ref in SUBSTATIONS.items():
        node = None
        if isinstance(ref, tuple) and isinstance(ref[0], str):
            ref, node = ref
        if isinstance(ref, str):
            hit = b[b["key"] == ref]
            if node:
                hit = hit[hit["node"] == node]
            assert len(hit), f"{name}: no model bus with OSM id {ref}"
            r = hit.iloc[0]
        else:  # coordinates: nearest bus
            d = np.hypot((b["x"] - ref[0]) * np.cos(np.radians(ref[1])), b["y"] - ref[1])
            r = b.loc[d.idxmin()]
            assert d.min() * 111 < 15, f"{name}: nearest bus {d.min() * 111:.0f} km away"
        rows[name] = {"lon": r["x"], "lat": r["y"], "cluster": r["cluster"], "node": r["node"], "bus_id": r["bus_id"]}
    return pd.DataFrame(rows).T


def cluster_names() -> pd.Series:
    """Cluster -> its most populous municipality, as a readable label."""
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)
    gem = load_population(False)
    pts = gem.set_geometry(gem.representative_point()).to_crs(CRS)
    hit = gpd.sjoin(pts[["municipality", "population", "geometry"]], areas[["cluster", "geometry"]], predicate="within")
    return hit.sort_values("population", ascending=False).drop_duplicates("cluster").set_index("cluster")["municipality"]


def klass(h: float) -> int:
    return int(np.digitize(h, BINS)) - 1  # -1 = below 1 h


def background(ax, areas: gpd.GeoDataFrame, inside: gpd.GeoSeries | None = None) -> None:
    """Cluster areas, TSO node borders, other lines and the DE2-like north/south border."""
    zones = areas.assign(zone=np.where(areas["node"].isin(NORTH), "north", "south")).dissolve("zone")
    areas.plot(ax=ax, color="#f1f0ec", edgecolor="white", linewidth=0.8)
    areas.dissolve("node").boundary.plot(ax=ax, color="#b3b2ab", linewidth=0.8)
    if inside is not None:
        inside.plot(ax=ax, color="#dddcd6", linewidth=0.35)
    b = zones.loc["north"].geometry.intersection(zones.loc["south"].geometry.buffer(1500))
    gpd.GeoSeries([b], crs=CRS).plot(ax=ax, color="#b4462c", linewidth=1.6, linestyle=(0, (4, 2)))
    ax.set_axis_off()


def draw_bnetza(ax, elements: pd.DataFrame, subs: pd.DataFrame, verdict: pd.Series, verdict_label: str = "") -> None:
    """BNetzA 2023 elements as straight segments between their substations, numbered top 10 with a key below."""
    pts = gpd.GeoSeries([Point(lon, lat) for lon, lat in zip(subs["lon"], subs["lat"])], index=subs.index,
                        crs="EPSG:4326").to_crs(CRS)
    order = elements.sort_values("total_h", ascending=False).reset_index(drop=True)
    for _, e in order[::-1].iterrows():  # strongest last, on top
        chain = [s.strip() for s in e["substations"].replace(";", ">").split(">")]
        k = klass(e["total_h"])
        if pd.notna(e["abroad"]) or len(chain) == 1:
            for s in chain:
                ax.scatter(pts[s].x, pts[s].y, s=28 + 10 * k, marker="o", color=RAMP[k], edgecolor="white",
                           linewidth=0.8, zorder=4)
            continue
        line = LineString([(pts[s].x, pts[s].y) for s in chain])
        gpd.GeoSeries([line], crs=CRS).plot(ax=ax, color=RAMP[k], linewidth=WIDTHS[k], capstyle="round", zorder=3)
    for i, e in order.head(10).iterrows():
        chain = [s.strip() for s in e["substations"].replace(";", ">").split(">")]
        p = pts[chain[len(chain) // 2]] if len(chain) > 1 else pts[chain[0]]
        ax.annotate(str(i + 1), (p.x, p.y), xytext=(6, 4), textcoords="offset points", fontsize=7.5,
                    fontweight="bold", color=INK, bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec=INK, lw=0.6),
                    zorder=5)
    ax.set_title("Bundesnetzagentur 2023: most overloaded grid elements\n(duration summed over Q1–Q4, circuits added up)",
                 loc="left", fontsize=10.5, color=INK)
    key = "\n".join(f"{i + 1}  {e['element'].split(' (')[0]}: {int(e['total_h']):,} h  –  {verdict_label}"
                    f"{verdict[e['element']]}" for i, e in order.head(10).iterrows())
    ax.text(0.0, -0.005, key, transform=ax.transAxes, va="top", fontsize=7.2, color=INK, linespacing=1.35)


def legend(fig, grey_label: str) -> None:
    handles = [Line2D([], [], color=c, lw=w, label=lab) for c, w, lab in zip(RAMP, WIDTHS, BIN_LABELS)]
    handles += [Line2D([], [], color=GREY, lw=0.8, label=grey_label),
                Line2D([], [], color="#b4462c", lw=1.6, ls=(0, (4, 2)), label="north/south border (DE2-like)"),
                Line2D([], [], marker="o", color="w", markerfacecolor=RAMP[2], markersize=7,
                       label="cross-border element (German end)")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.995))


def read_elements() -> pd.DataFrame:
    elements = pd.read_csv(RAW)
    q = ["q1_h", "q2_h", "q3_h", "q4_h"]
    elements["total_h"] = elements[q].sum(axis=1)
    elements["quarters"] = elements[q].notna().sum(axis=1)
    return elements

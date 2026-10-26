"""Grid model: compare the simulated bottlenecks with the overloaded grid elements reported by the Bundesnetzagentur.

Reference: Bundesnetzagentur, Quartalsberichte Netzengpassmanagement, Q1-Q4 2023, table "Überlastete Netzelemente
der ÜNB" (most overloaded elements per quarter from the TSOs' PRD1 operational planning process, duration in hours;
the duration is summed over the circuits of an element, so it can exceed the hours of a quarter). Transcribed in
data/raw/grid/bnetza_overloaded_elements_2023.csv. These are the newest reports with an element list: from 2024 the
Bundesnetzagentur publishes congestion figures on SMARD.de without it. So the reference is 2023 and the model 2025;
the structural bottlenecks are compared, not the hours.

Method
- Each named substation is matched to a model bus by its OpenStreetMap id (the PyPSA-Eur OSM buses carry the ids of
  their substations; SUBSTATIONS below, found by name in data/raw/grid/osm_substations_DE.json), else by coordinates
  to the nearest bus. The bus gives the cluster.
- An element is a chain of substations (e.g. Dörpen > Niederlangen > Meppen > Hanekenfähr). If all lie in one
  cluster, the model cannot see it (no line limit inside a cluster). If they lie in different clusters, the
  equivalent lines between consecutive clusters are the model's version of the element. Cross-border elements are
  not modelled (flows fixed at their measured values).
- Model metric: hours in 2025 in which the market flow exceeds the line limit (70 % of rating), i.e. hours that need
  redispatch, which is closest to BNetzA's overload duration in operational planning. Also hours binding after
  redispatch.

Outputs
- data/processed/grid/bottleneck_check_2023_vs_model.csv  element, BNetzA hours 2023, clusters, model hours, verdict
- figures/grid_bottlenecks_model_vs_bnetza.{png,pdf}       map: model 2025 (left) and BNetzA 2023 (right)

Run:  .venv/bin/python scripts/grid/check_bottlenecks.py   (after redispatch.py --level clusters)
"""

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from shapely import wkt
from shapely.geometry import LineString, Point

sys.path.insert(0, str(Path(__file__).resolve().parent))
from border_capacities import CRS, read_net  # noqa: E402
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


def model_lines() -> pd.DataFrame:
    """Per equivalent line: market overload hours, binding hours after redispatch, limit."""
    lines = pd.read_csv(GRID / "redispatch_lines_2025_clusters.csv")
    lines["over"] = lines["market_flow_MW"].abs() > lines["limit_MW"] + 1
    lines["binding"] = lines["redispatch_flow_MW"].abs() >= lines["limit_MW"] - 1
    s = lines.groupby("line").agg(limit_MW=("limit_MW", "first"), market_overload_h=("over", "sum"),
                                  binding_h=("binding", "sum"))
    s.index = [frozenset(name.split("-", 1)) for name in s.index]
    return s


def compare(elements: pd.DataFrame, subs: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    out = []
    for _, e in elements.iterrows():
        chain = [s.strip() for s in e["substations"].replace(";", ">").split(">")]
        clusters = list(dict.fromkeys(subs.loc[chain, "cluster"]))  # in order, without repeats
        pairs = [frozenset(p) for p in zip(clusters, clusters[1:])]
        found = [stats.loc[[p]].iloc[0] for p in pairs if p in stats.index]
        over = max((f["market_overload_h"] for f in found), default=0)
        binding = max((f["binding_h"] for f in found), default=0)
        if pd.notna(e["abroad"]):
            verdict = "cross-border (not modelled)"
        elif len(clusters) == 1:
            verdict = "inside one cluster (not visible)"
        elif over >= 100:
            verdict = "congested in model"
        elif over > 0:
            verdict = "rarely congested in model (< 100 h)"
        else:
            verdict = "not congested in model"
        out.append({"element": e["element"], "bnetza_h_2023": e["total_h"], "quarters_listed": e["quarters"],
                    "tso": e["tso"], "clusters": " > ".join(clusters),
                    "model_lines": "; ".join("–".join(sorted(p)) for p in pairs),
                    "model_market_overload_h": int(over), "model_binding_h": int(binding), "verdict": verdict})
    return pd.DataFrame(out)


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


def plot(subs, stats, elements, result, names) -> None:
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)

    # model: the real lines between two clusters, coloured by the hours of their equivalent line
    real = read_net("lines.csv").set_index("line_id")
    between = pd.read_csv(GRID / "border_lines_clusters.csv")
    between = between[between["kind"] == "line"]
    between["pair"] = [frozenset((a, b)) for a, b in zip(between["from"], between["to"])]
    between["hours"] = between["pair"].map(stats["market_overload_h"]).fillna(0)
    geom = gpd.GeoSeries(real.loc[between["line_id"], "geometry"].map(wkt.loads).values, crs="EPSG:4326").to_crs(CRS)
    between = gpd.GeoDataFrame(between.reset_index(drop=True), geometry=geom.values, crs=CRS)
    other = real[~real.index.isin(between["line_id"])]  # all other lines (inside clusters or abroad), clipped
    inside = gpd.GeoSeries(other["geometry"].map(wkt.loads).values, crs="EPSG:4326").to_crs(CRS)
    inside = inside.clip(areas.union_all().buffer(2000))

    fig, axes = plt.subplots(1, 2, figsize=(13, 9.2))
    for ax in axes:
        background(ax, areas, inside)

    # left: model 2025
    ax = axes[0]
    between[between["hours"] < 1].plot(ax=ax, color=GREY, linewidth=0.8)
    for k in range(len(RAMP)):
        part = between[between["hours"].map(klass) == k]
        if len(part):
            part.plot(ax=ax, color=RAMP[k], linewidth=WIDTHS[k], capstyle="round")
    top = stats[stats["market_overload_h"] >= 100].sort_values("market_overload_h", ascending=False)
    for i, (pair, r) in enumerate(top.iterrows(), start=1):
        longest = between[between["pair"] == pair].geometry.length.idxmax()  # label on the pair's longest real line
        q = between.geometry[longest].interpolate(0.5, normalized=True)
        ax.annotate(str(i), (q.x, q.y), xytext=(7, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=7.5, fontweight="bold", color=INK, bbox=dict(boxstyle="circle,pad=0.18", fc="white",
                                                                         ec=INK, lw=0.6))
    ax.set_title("Model 2025 (34 clusters): hours in which the market flow\nexceeds the line limit (70 % of rating)",
                 loc="left", fontsize=10.5, color=INK)
    key = "\n".join(f"{i}  {names.get(sorted(p)[0], sorted(p)[0])} – {names.get(sorted(p)[1], sorted(p)[1])}: "
                    f"{int(r['market_overload_h']):,} h" for i, (p, r) in enumerate(top.iterrows(), start=1))
    ax.text(0.0, -0.005, key, transform=ax.transAxes, va="top", fontsize=7.2, color=INK, linespacing=1.35)

    # right: BNetzA 2023
    draw_bnetza(axes[1], elements, subs, result.set_index("element")["verdict"])
    legend(fig, "model line, never above limit")
    fig.text(0.01, -0.03,
             "Model: lines between two clusters, coloured by the hours their equivalent line is above its limit in the "
             "one-zone market (before redispatch); lines inside a cluster have no limit (light grey). Cluster names = "
             "most populous municipality.\nBNetzA: elements drawn as straight segments between their substations. "
             "Sources: Bundesnetzagentur, Quartalsberichte Netzengpassmanagement Q1–Q4 2023; PyPSA-Eur OSM network "
             "v0.7 (ODbL); BKG VG250 (dl-de/by-2-0); own model.",
             fontsize=7, color=MUTED, va="top")
    FIG.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"grid_bottlenecks_model_vs_bnetza.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def read_elements() -> pd.DataFrame:
    elements = pd.read_csv(RAW)
    q = ["q1_h", "q2_h", "q3_h", "q4_h"]
    elements["total_h"] = elements[q].sum(axis=1)
    elements["quarters"] = elements[q].notna().sum(axis=1)
    return elements


def main() -> None:
    elements = read_elements()
    b = buses()
    subs = locate(b)
    stats = model_lines()
    result = compare(elements, subs, stats).sort_values("bnetza_h_2023", ascending=False)
    result.to_csv(GRID / "bottleneck_check_2023_vs_model.csv", index=False)
    pd.set_option("display.width", 250)
    print(result[["element", "bnetza_h_2023", "clusters", "model_market_overload_h", "model_binding_h",
                  "verdict"]].to_string(index=False))
    print("\nverdicts (number of elements / BNetzA hours):")
    print(result.groupby("verdict")["bnetza_h_2023"].agg(["size", "sum"]).to_string())

    names = cluster_names()
    covered = set()
    for m in result["model_lines"]:
        covered |= {frozenset(x.split("–")) for x in m.split("; ") if x}
    model_only = stats[(stats["market_overload_h"] >= 100) & ~stats.index.isin(covered)]
    print("\nmodel lines >= 100 h that no BNetzA element maps to:")
    for p, r in model_only.sort_values("market_overload_h", ascending=False).iterrows():
        a, c = sorted(p)
        print(f"  {a} ({names.get(a)}) – {c} ({names.get(c)}): {int(r['market_overload_h'])} h")
    plot(subs, stats, elements, result, names)


if __name__ == "__main__":
    main()

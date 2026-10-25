"""Transfer capacity between the five grid-model nodes, from the real 220/380 kV lines that cross the node borders.

No official capacities between German control areas exist, so each border gets the summed thermal rating of the
AC lines that connect a substation on one side with one on the other, times a security margin (n-1 proxy, 70 %
default; 60 and 80 % for the sensitivity runs). Each substation's node is its TSO control area from tso_areas.py
(run that first). Summing ratings overstates what can really flow, because power does not split evenly over
parallel lines.

Sources
- Transmission grid: Xiong, Fioriti, Neumann, Riepin, Brown, "Prebuilt Electricity Network for PyPSA-Eur based on
  OpenStreetMap Data", v0.7 (2026-02-12), Zenodo record 18619025, ODbL 1.0; method in Sci Data 12, 277 (2025),
  doi 10.1038/s41597-025-04550-7. Line rating s_nom = sqrt(3) * voltage * i_nom * circuits (MVA).
- Federal states: BKG Verwaltungsgebiete 1:250 000 (VG250, as of 1 Jan), layer vg250_lan, land areas (GF 4),
  dl-de/by-2-0; loaded by tso_areas.py.
- Substation -> node: data/processed/grid/buses_nodes.csv, node areas data/processed/grid/node_areas.gpkg

Output
- data/processed/grid/border_capacities_5node.csv   per border: lines, circuits, summed s_nom, capacity at 60/70/80 %
- data/processed/grid/border_lines_5node.csv        every line crossing a node border
- figures/grid_border_lines_5node.{png,pdf}          map of the node areas, all lines and the crossing lines

Run:  .venv/bin/python scripts/grid/border_capacities.py [--refresh]
"""

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from shapely import wkt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assign_plants import NODES  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RAW_NET = ROOT / "data" / "raw" / "grid" / "osm_network_v0.7"
RAW_STATES = ROOT / "data" / "raw" / "grid" / "states"
OUT = ROOT / "data" / "processed" / "grid"
FIG = ROOT / "figures"

ZENODO = "https://zenodo.org/api/records/18619025/files/{}/content"
NET_FILES = ["buses.csv", "lines.csv", "links.csv", "transformers.csv", "converters.csv"]
BKG_ZIP = "vg250_01-01.utm32s.gpkg.ebenen.zip"
BKG_URL = "https://daten.gdz.bkg.bund.de/produkte/vg/vg250_ebenen_0101/aktuell/" + BKG_ZIP
STATES_FILE = RAW_STATES / "vg250_lan.gpkg"
MUNICIPALITIES_FILE = RAW_STATES / "vg250_gem.gpkg"
CRS = "EPSG:25832"  # UTM 32N, metres
MARGINS = [0.6, 0.7, 0.8]

# Validated categorical palette (dataviz reference, light mode), one hue per node
NODE_COLOR = dict(zip(NODES, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))


def download(url, path, refresh):
    if refresh or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"download {path.name}")
        urllib.request.urlretrieve(url, path)


def extract_bkg(refresh):
    """Keep only the state and municipality layers (land areas, GF 4) of BKG VG250 on disk."""
    if not refresh and STATES_FILE.exists() and MUNICIPALITIES_FILE.exists():
        return
    zip_path = RAW_STATES / BKG_ZIP
    download(BKG_URL, zip_path, refresh)
    with zipfile.ZipFile(zip_path) as z:
        member = next(n for n in z.namelist() if n.endswith("DE_VG250.gpkg"))
        z.extract(member, RAW_STATES)
    gpkg = RAW_STATES / member
    states = gpd.read_file(gpkg, layer="vg250_lan")
    states = states[states["GF"] == 4][["GEN", "geometry"]].rename(columns={"GEN": "state"})
    states.to_file(STATES_FILE, driver="GPKG")
    gem = gpd.read_file(gpkg, layer="vg250_gem")
    gem = gem[gem["GF"] == 4][["AGS", "GEN", "geometry"]].rename(columns={"GEN": "municipality"})
    gem.to_file(MUNICIPALITIES_FILE, driver="GPKG")
    gpkg.unlink()
    gpkg.parent.rmdir()
    zip_path.unlink()


def load_states(refresh):
    """Federal-state polygons (land areas) from BKG VG250."""
    extract_bkg(refresh)
    return gpd.read_file(STATES_FILE).to_crs(CRS)


def load_municipalities(refresh):
    """Municipality polygons (land areas) from BKG VG250, key AGS (8 digits, = MaStR Gemeindeschluessel)."""
    extract_bkg(refresh)
    return gpd.read_file(MUNICIPALITIES_FILE).to_crs(CRS)


def read_net(name):
    return pd.read_csv(RAW_NET / name, quotechar="'")  # the geometry column is quoted with single quotes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    for name in NET_FILES:
        download(ZENODO.format(name), RAW_NET / name, args.refresh)

    # German AC substations -> TSO node (tso_areas.py)
    bus_node = pd.read_csv(OUT / "buses_nodes.csv").set_index("bus_id")["node"]
    print(f"{len(bus_node)} German substations")

    # AC lines with both ends in Germany, in operation
    lines = read_net("lines.csv")
    lines = lines[lines["bus0"].isin(bus_node.index) & lines["bus1"].isin(bus_node.index)]
    lines = lines[lines["under_construction"] == "f"].copy()
    lines["node0"] = lines["bus0"].map(bus_node)
    lines["node1"] = lines["bus1"].map(bus_node)
    circuit_km = (lines["length"] * lines["circuits"]).sum() / 1000
    print(f"{len(lines)} German AC lines in operation, {circuit_km:,.0f} circuit-km")

    # DC links: the four in the data set are all cross-border interconnectors (not part of the internal borders)
    links = read_net("links.csv")
    internal_dc = links[links["bus0"].isin(bus_node.index) & links["bus1"].isin(bus_node.index)]
    print(f"internal German DC links in operation: {int((internal_dc['under_construction'] == 'f').sum())}")

    cross = lines[lines["node0"] != lines["node1"]].copy()
    order = {n: i for i, n in enumerate(NODES)}
    swap = cross["node0"].map(order) > cross["node1"].map(order)
    cross["from"] = cross["node0"].where(~swap, cross["node1"])
    cross["to"] = cross["node1"].where(~swap, cross["node0"])

    table = (cross.groupby(["from", "to"])
             .agg(lines=("line_id", "size"), circuits=("circuits", "sum"),
                  lines_380kV=("voltage", lambda v: int((v >= 380).sum())),
                  lines_220kV=("voltage", lambda v: int((v < 380).sum())),
                  s_nom_MVA=("s_nom", "sum"))
             .reset_index())
    for m in MARGINS:
        table[f"capacity_{round(m * 100)}pct_MW"] = (table["s_nom_MVA"] * m).round(0)
    table["s_nom_MVA"] = table["s_nom_MVA"].round(0)
    table = table.sort_values("s_nom_MVA", ascending=False)

    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "border_capacities_5node.csv", index=False)
    cross[["line_id", "from", "to", "voltage", "circuits", "s_nom", "length", "bus0", "bus1", "tags"]].to_csv(
        OUT / "border_lines_5node.csv", index=False)
    print(table.to_string(index=False))

    plot_map(lines, cross, table)


def plot_map(lines, cross, table):
    lines = gpd.GeoDataFrame(lines, geometry=lines["geometry"].map(wkt.loads), crs="EPSG:4326").to_crs(CRS)
    cross = lines.loc[cross.index]
    areas = gpd.read_file(OUT / "node_areas.gpkg")

    fig, ax = plt.subplots(figsize=(7, 9))
    for _, row in areas.iterrows():
        gpd.GeoSeries([row.geometry], crs=CRS).plot(ax=ax, color=NODE_COLOR[row["node"]], alpha=0.22,
                                                    edgecolor="white", linewidth=1.5)
    lines.drop(cross.index).plot(ax=ax, color="#a8a8a2", linewidth=0.6)
    cross.plot(ax=ax, color="#1d1d1b", linewidth=1.6)

    for _, row in areas.iterrows():
        p = row.geometry.representative_point()
        ax.annotate(row["node"].replace("_", " "), (p.x, p.y), ha="center", va="center", fontsize=10,
                    fontweight="bold", color="#1d1d1b")

    ax.set_axis_off()
    ax.set_title("Transmission lines crossing the borders of the five grid-model nodes",
                 fontsize=11, loc="left", color="#1d1d1b")
    lines70 = "\n".join(f"{r['from'].replace('_', ' ')} – {r['to'].replace('_', ' ')}: "
                        f"{r['lines']} lines, {r['capacity_70pct_MW'] / 1000:.1f} GW"
                        for _, r in table.iterrows())
    ax.text(0.0, -0.01, "Capacity at 70 % of thermal rating\n" + lines70, transform=ax.transAxes, va="top",
            fontsize=8, color="#52524e")
    ax.text(0.0, -0.01 - 0.0185 * (len(table) + 2.5),
            "Black: 220/380 kV AC lines crossing a node border; grey: other German lines. Areas: TSO of the nearest\n"
            "substation (OpenStreetMap operator tags). Sources: PyPSA-Eur OSM network v0.7 (Xiong et al., ODbL);\n"
            "OpenStreetMap contributors (ODbL); BKG VG250 (dl-de/by-2-0).",
            transform=ax.transAxes, va="top", fontsize=7, color="#7a7a74")

    FIG.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"grid_border_lines_5node.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

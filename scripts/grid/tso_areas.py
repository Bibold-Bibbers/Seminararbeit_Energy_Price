"""Assign every German substation of the transmission grid to its TSO control area, and draw the five node areas.

SMARD reports load and generation per TSO control area, so the nodes must be those areas, not federal states
(states cut through them: Würgassen in NRW is TenneT, Biblis in Hesse is Amprion).

Method
1. Operator of each 220/380 kV substation, or of the line a junction bus sits on, from OpenStreetMap (tag
   `operator`), matched to the PyPSA-Eur buses by their OSM ids. Only TSO names and their predecessors count: RWE -> Amprion, EnBW -> TransnetBW,
   E.ON Netz -> TenneT, Vattenfall/VEAG -> 50Hertz. Distribution-grid operators, plant operators and rail are ignored.
2. Substations without a TSO operator take the TSO of the nearest substation that has one.
3. TenneT is split into TenneT_North and TenneT_South by federal state (South = Hesse, Bavaria and the states
   south of them; North = all others).
4. Node areas = Voronoi cells of the substations, clipped to Germany and merged per node. A TSO area may only
   reach into the states that TSO operates in (TSO_STATES); elsewhere the state's default node applies, so a
   TransnetBW line end just inside Bavaria does not pull Würzburg into TransnetBW. The areas are used to place
   plants and renewable units.

Sources
- OpenStreetMap contributors (ODbL), Overpass API; cached in data/raw/grid/osm_substations_DE.json
- Buses: PyPSA-Eur OSM network v0.7 (see border_capacities.py); states: BKG VG250 (dl-de/by-2-0)

Output
- data/processed/grid/buses_nodes.csv   bus_id, x, y, state, osm_operator, tso, source (osm / nearest), node
- data/processed/grid/node_areas.gpkg   one polygon per node (EPSG:25832)

Run:  .venv/bin/python scripts/grid/tso_areas.py [--refresh]
"""

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assign_plants import STATE_TO_NODE  # noqa: E402
from border_capacities import CRS, NET_FILES, RAW_NET, ZENODO, download, load_states, read_net  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RAW_OSM = ROOT / "data" / "raw" / "grid" / "osm_substations_DE.json"
OUT = ROOT / "data" / "processed" / "grid"

OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]
# PyPSA-Eur buses carry the OSM ids of substations or, for junctions and line ends, of the lines (way power=line,
# relation route=power); both have an operator tag
QUERY = ('[out:json][timeout:270];area["ISO3166-1"="DE"][admin_level=2]->.de;'
         '(nwr["power"="substation"]["voltage"~"220000|380000"](area.de);'
         'way["power"="line"]["voltage"~"220000|380000"](area.de);'
         'relation["route"="power"]["voltage"~"220000|380000"](area.de););out tags;')

# lower-case name fragment -> TSO (current names and predecessor companies)
TSO_NAMES = {
    "amprion": "Amprion", "rwe": "Amprion",
    "50hertz": "50Hertz", "vattenfall": "50Hertz", "veag": "50Hertz",
    "tennet": "TenneT", "e.on netz": "TenneT", "eon_netz": "TenneT",
    "transnet": "TransnetBW", "enbw": "TransnetBW",
}
SOUTH_STATES = {"Hessen", "Bayern", "Baden-Württemberg", "Rheinland-Pfalz", "Saarland", "Thüringen"}
# states each TSO's control area reaches into (TSO self-descriptions)
TSO_STATES = {
    "50Hertz": {"Berlin", "Brandenburg", "Mecklenburg-Vorpommern", "Sachsen", "Sachsen-Anhalt", "Thüringen",
                "Hamburg"},
    "TenneT": {"Schleswig-Holstein", "Niedersachsen", "Bremen", "Hessen", "Bayern", "Nordrhein-Westfalen"},
    "Amprion": {"Nordrhein-Westfalen", "Rheinland-Pfalz", "Saarland", "Niedersachsen", "Hessen", "Bayern",
                "Baden-Württemberg"},
    "TransnetBW": {"Baden-Württemberg"},
}
# Known substations as a check: (name, lon, lat, expected node)
LANDMARKS = [
    ("Würgassen (NRW, TenneT)", 9.39, 51.64, "TenneT_North"),
    ("Biblis (Hesse, Amprion)", 8.42, 49.63, "Amprion"),
    ("Grafenrheinfeld (Bavaria)", 10.20, 50.00, "TenneT_South"),
    ("Brunsbüttel (Schleswig-Holstein)", 9.15, 53.90, "TenneT_North"),
    ("Philippsburg (Baden-Württemberg)", 8.44, 49.25, "TransnetBW"),
    ("Hamburg Ost (50Hertz)", 10.13, 53.56, "50Hertz"),
]


def fetch_osm(refresh):
    if RAW_OSM.exists() and not refresh:
        return json.loads(RAW_OSM.read_text())["elements"]
    data = urllib.parse.urlencode({"data": QUERY}).encode()
    for url in OVERPASS:
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": "seminararbeit-grid-model"})
            text = urllib.request.urlopen(req, timeout=300).read().decode()
            elements = json.loads(text)["elements"]
            RAW_OSM.write_text(text)
            return elements
        except Exception as err:  # try the next mirror
            print(f"{url}: {err}")
    raise RuntimeError("Overpass not reachable")


def tso_of(operator):
    if not isinstance(operator, str):
        return None
    found = {tso for key, tso in TSO_NAMES.items() if key in operator.lower()}
    return found.pop() if len(found) == 1 else None  # none or several TSOs -> undecided


def node_of(tso, state):
    if tso != "TenneT":
        return tso
    return "TenneT_South" if state in SOUTH_STATES else "TenneT_North"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    for name in NET_FILES:
        download(ZENODO.format(name), RAW_NET / name, args.refresh)
    osm = pd.DataFrame([{"osm_id": f"{e['type']}/{e['id']}", "osm_operator": e["tags"].get("operator")}
                        for e in fetch_osm(args.refresh)])
    osm["tso"] = osm["osm_operator"].map(tso_of)
    osm = osm.set_index("osm_id")

    buses = read_net("buses.csv")
    buses = buses[(buses["country"] == "DE") & (buses["dc"] == "f") & (buses["under_construction"] == "f")]
    buses = gpd.GeoDataFrame(buses[["bus_id", "x", "y", "tags"]],
                             geometry=gpd.points_from_xy(buses["x"], buses["y"]), crs="EPSG:4326").to_crs(CRS)

    # a bus can stand for several merged OSM substations: take the TSO if they agree
    def bus_tso(tags):
        ids = str(tags).split(";")
        ops = [osm.at[i, "osm_operator"] for i in ids if i in osm.index and pd.notna(osm.at[i, "osm_operator"])]
        tsos = {osm.at[i, "tso"] for i in ids if i in osm.index and pd.notna(osm.at[i, "tso"])}
        return pd.Series({"osm_operator": "; ".join(ops) or None, "tso": tsos.pop() if len(tsos) == 1 else None})

    buses = buses.join(buses["tags"].apply(bus_tso))
    buses["source"] = buses["tso"].notna().map({True: "osm", False: "nearest"})
    known = buses[buses["tso"].notna()]
    unknown = buses[buses["tso"].isna()]
    nearest = gpd.sjoin_nearest(unknown[["bus_id", "geometry"]], known[["tso", "geometry"]], how="left")
    nearest = nearest[~nearest.index.duplicated()]  # ties: keep the first
    buses.loc[unknown.index, "tso"] = nearest["tso"]

    states = load_states(args.refresh)
    in_state = gpd.sjoin_nearest(buses[["geometry"]], states[["state", "geometry"]], how="left")
    buses["state"] = in_state.loc[~in_state.index.duplicated(), "state"]
    buses["node"] = [node_of(t, s) for t, s in zip(buses["tso"], buses["state"])]

    print(f"{len(buses)} German substations: {int((buses['source'] == 'osm').sum())} with a TSO operator in OSM, "
          f"{int((buses['source'] == 'nearest').sum())} from the nearest neighbour")
    print(buses.groupby(["node", "source"]).size().unstack(fill_value=0).to_string())

    # Voronoi cells of the substations, clipped to Germany, merged per node
    germany = states.union_all()
    cells = shapely.voronoi_polygons(shapely.MultiPoint(buses.geometry.tolist()), extend_to=germany)
    cells = gpd.GeoDataFrame(geometry=list(cells.geoms), crs=CRS)
    cells = gpd.sjoin(cells, buses[["tso", "node", "geometry"]], how="left", predicate="contains")
    cells = cells[~cells.index.duplicated()].drop(columns="index_right")
    pieces = gpd.overlay(cells, states[["state", "geometry"]], how="intersection", keep_geom_type=True)
    allowed = [s in TSO_STATES[t] for t, s in zip(pieces["tso"], pieces["state"])]
    fallback = pieces["state"].map(STATE_TO_NODE)
    print(f"Voronoi pieces outside their TSO's states -> state default: {len(pieces) - sum(allowed)} "
          f"({pieces.loc[[not a for a in allowed]].area.sum() / 1e6:,.0f} km²)")
    pieces["node"] = pieces["node"].where(allowed, fallback)
    areas = pieces.dissolve("node").reset_index()[["node", "geometry"]]

    print("\nlandmark check:")
    for name, lon, lat, expected in LANDMARKS:
        p = gpd.GeoSeries([shapely.Point(lon, lat)], crs="EPSG:4326").to_crs(CRS).iloc[0]
        got = areas.loc[areas.contains(p), "node"].tolist()
        print(f"  {name:36s} -> {got[0] if got else '-':13s} {'ok' if got == [expected] else 'CHECK, expected ' + expected}")

    OUT.mkdir(parents=True, exist_ok=True)
    buses.drop(columns=["geometry", "tags"]).to_csv(OUT / "buses_nodes.csv", index=False)
    areas.to_file(OUT / "node_areas.gpkg", driver="GPKG")


if __name__ == "__main__":
    main()

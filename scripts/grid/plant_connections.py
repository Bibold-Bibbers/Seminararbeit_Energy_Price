"""Grid model, full-grid upgrade phase B: the real grid connection of each conventional plant.

Why: plants were placed at the median location of the MaStR units in their postcode (our MaStR export had no
combustion units), and sites of at least 300 MW on the nearest 380 kV substation of their cluster. MaStR does not
publish the coordinates of large units, but it does publish their grid connection point: the voltage level, the
control area and the name of the point, which is usually the substation (2026-10-27, fetch_mastr_plants.py).

Method, per EWI unit (market and grid reserve):
- MaStR unit (by MaStR number) -> its location -> its grid connection points (voltage level, control area, name).
- Name match: the names of the connection points are cleaned (lower case, umlauts, words such as "Umspannwerk",
  "Station", "Kraftwerk", voltages and numbers removed) and compared word by word with the OSM names of the 781 model
  substations. A candidate must lie in the TSO area that MaStR states and within MAX_KM of the plant's postcode
  location. The longest common word (at least MIN_WORD letters) wins, ties by distance.
- Otherwise, extra-high-voltage connections go to the nearest model substation of the stated TSO area; plants on
  110 kV or lower keep the current method (spread over the nearest substations, the 110 kV grid lies in between).

Output: data/processed/grid/plant_connections_2025.csv  one row per unit: MaStR voltage level, control area, connection
names, the model substation chosen, its OSM name, node and cluster, distance to the postcode location, method.

Run:  .venv/bin/python scripts/grid/plant_connections.py   (after fetch_mastr_plants.py; needs MaStR, ~1 min)
"""

import json
import re
import sqlite3
import sys
import unicodedata
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assign_clusters import place_units  # noqa: E402
from border_capacities import CRS  # noqa: E402
from check_bottlenecks import buses  # noqa: E402
from network import GRID  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MASTR = ROOT / "data" / "raw" / "grid" / "mastr"
OSM = ROOT / "data" / "raw" / "grid" / "osm_substations_DE.json"
OUT = GRID / "plant_connections_2025.csv"
TSO_CODE = {1000001: "50Hertz", 1000010: "Amprion", 1001564: "TenneT", 1001572: "TransnetBW"}  # MaStR control areas
MAX_KM = 40  # a named substation farther from the plant's postcode than this is a different place with the same name
MIN_WORD = 4
# Manual placements, checked by hand (MaStR number -> model substation, reason). Applied after the automatic method.
MANUAL = {
    # 2026-11-04 (Lukas, digital twin volume-gap analysis): Niederaußem K (BoA 1) was matched by name to the 220 kV side
    # ("220 kV Niederaußem 1a|2b|3c; Rommerskirchen Ost"); the Amprion grid map and OSM (380 kV circuits "Niederaußem
    # 6f/7g/8h") show 380 kV at Niederaußem, whose 380 kV switchyard is not a model bus, so the MaStR connection point
    # Rommerskirchen 380 kV (4 km, 10 × 380 kV circuits in JAO SGM 8th) is used. G and H stay (block assignment unknown).
    "SEE983252937631": ("way/24839976-380", "Niederaußem K on 380 kV via Rommerskirchen (grid map, OSM, MaStR point)"),
}
STOP = {"uw", "umspannwerk", "umspannanlage", "station", "schaltwerk", "schaltanlage", "kraftwerk", "kw", "hkw", "gkw",
        "ikw", "block", "kv", "netzanschlusspunkt", "anlage", "werk", "gmbh", "und", "der", "die", "das", "von", "am",
        "an", "bei", "im", "in", "zum", "nord", "sued", "ost", "west", "mitte", "neu", "alt", "trafo", "feld", "abzweig",
        "einspeisung", "netz", "strom", "energie", "stadtwerke", "heizkraftwerk", "gas", "dampf", "turbine"}


def words(name: str) -> set[str]:
    """Cleaned words of a substation name, without generic words and numbers."""
    s = unicodedata.normalize("NFKD", str(name).lower().replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
                              .replace("ß", "ss"))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return {w for w in re.split(r"[^a-z]+", s) if len(w) >= MIN_WORD and w not in STOP}


def model_substations() -> pd.DataFrame:
    """The 781 model substations with their OSM name, node, cluster and projected coordinates."""
    b = buses()
    tags = {f"{e['type']}/{e['id']}": e.get("tags", {}) for e in json.loads(OSM.read_text())["elements"]}
    b["osm_name"] = b["key"].map(lambda k: tags.get(k, {}).get("name"))
    b["words"] = b["osm_name"].map(lambda n: words(n) if isinstance(n, str) else set())
    xy = gpd.GeoSeries(gpd.points_from_xy(b["x"], b["y"]), crs="EPSG:4326").to_crs(CRS)
    b["X"], b["Y"] = xy.x.values, xy.y.values
    b["tso_area"] = b["node"].str.replace("_North", "").str.replace("_South", "")
    return b


def connections(units: pd.DataFrame) -> pd.DataFrame:
    """Per MaStR location: voltage levels, control areas and names of its grid connection points."""
    c = sqlite3.connect(MASTR / "data" / "sqlite" / "open-mastr.db")
    loc = units["LokationMaStRNummer"].dropna().unique().tolist()
    q = pd.read_sql(f"select LokationMastrNummer, Spannungsebene, RegelzoneNetzanschlusspunkt, "
                    f"NetzanschlusspunktBezeichnung from grid_connections where LokationMastrNummer in "
                    f"({','.join('?' * len(loc))})", c, params=loc)
    q["tso"] = pd.to_numeric(q["RegelzoneNetzanschlusspunkt"], errors="coerce").map(TSO_CODE)
    join = lambda s: "; ".join(sorted(set(s.dropna())))  # noqa: E731
    return q.groupby("LokationMastrNummer").agg(voltage=("Spannungsebene", join), tso_mastr=("tso", join),
                                                connection=("NetzanschlusspunktBezeichnung", join))


def main() -> None:
    pd.set_option("display.width", 250)
    plants = pd.read_csv(GRID / "plants_clusters_2025.csv", dtype={"plz": str})
    p = plants[plants["role"].isin(["market", "grid_reserve"]) & plants["mastr_id"].notna()].copy()
    u = pd.read_csv(MASTR / "combustion_units.csv", dtype=str)
    p = p.merge(u[["EinheitMastrNummer", "LokationMaStRNummer"]], left_on="mastr_id", right_on="EinheitMastrNummer",
                how="left")
    p = p.join(connections(p), on="LokationMaStRNummer")

    # postcode location of each plant, as in full_grid_flows.py: median of the located MaStR units of the postcode
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)
    units, _ = place_units(areas)
    xy = gpd.GeoSeries(gpd.points_from_xy(units["Laengengrad"], units["Breitengrad"]), crs="EPSG:4326").to_crs(CRS)
    units["X"], units["Y"] = xy.x.values, xy.y.values
    plz_xy = units[units["X"].notna()].groupby("Postleitzahl")[["X", "Y"]].median()
    p = p.join(plz_xy, on=p["plz"].astype("string").str.zfill(5))

    b = model_substations()
    ehv = p["voltage"].fillna("").str.contains("Höchstspannung")
    rows = []
    for i, r in p.iterrows():
        areas_ok = set(r["tso_mastr"].split("; ")) if isinstance(r["tso_mastr"], str) and r["tso_mastr"] else None
        cand = b if areas_ok is None else b[b["tso_area"].isin(areas_ok)]
        d = np.hypot(cand["X"] - r["X"], cand["Y"] - r["Y"]) / 1e3 if pd.notna(r["X"]) else pd.Series(0.0, cand.index)
        want = words(r["connection"]) if isinstance(r["connection"], str) else set()
        best = None
        if want:
            common = cand["words"].map(lambda w: max((len(x) for x in w & want), default=0))
            ok = (common >= MIN_WORD) & (d <= MAX_KM)
            if ok.any():
                k = (-common[ok]).to_frame("c").assign(d=d[ok]).sort_values(["c", "d"]).index[0]
                best = (k, "name")
        if best is None and ehv[i] and pd.notna(r["X"]):
            best = (d.idxmin(), "nearest EHV substation of the stated TSO area")
        if best is None:
            rows.append({"method": "unchanged (110 kV or lower, or no location)"})
            continue
        s = b.loc[best[0]]
        rows.append({"method": best[1], "bus": s["bus_id"], "bus_name": s["osm_name"], "bus_node": s["node"],
                     "bus_cluster": s["cluster"], "distance_km": round(float(d[best[0]]), 1)})
    res = pd.concat([p.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    cols = ["mastr_id", "unit", "operator", "type", "role", "p_nom_MW", "plz", "node", "cluster", "voltage", "tso_mastr",
            "connection", "method", "bus", "bus_name", "bus_node", "bus_cluster", "distance_km"]
    bb = b.set_index("bus_id")
    for mid, (bus, why) in MANUAL.items():
        i = res.index[res["mastr_id"] == mid]
        assert len(i) == 1 and bus in bb.index, f"manual placement {mid} -> {bus}: unit or substation not found"
        res.loc[i, ["method", "bus", "bus_name", "bus_node", "bus_cluster", "distance_km"]] = \
            [f"manual: {why}", bus, bb.at[bus, "osm_name"], bb.at[bus, "node"], bb.at[bus, "cluster"], np.nan]
    res[cols].to_csv(OUT, index=False)

    gw = res["p_nom_MW"].sum() / 1e3
    print(f"{len(res)} units, {gw:.1f} GW -> {OUT}\nby method (GW):")
    print((res.groupby("method")["p_nom_MW"].sum() / 1e3).round(1).to_string())
    moved = res["bus_cluster"].notna() & (res["bus_cluster"] != res["cluster"])
    print(f"cluster changes: {moved.sum()} units, {res.loc[moved, 'p_nom_MW'].sum() / 1e3:.1f} GW; node changes: "
          f"{(res['bus_node'].notna() & (res['bus_node'] != res['node'])).sum()} units, "
          f"{res.loc[res['bus_node'].notna() & (res['bus_node'] != res['node']), 'p_nom_MW'].sum() / 1e3:.1f} GW")
    big = res[res["p_nom_MW"] >= 300].sort_values("p_nom_MW", ascending=False)
    print(f"\nunits >= 300 MW ({len(big)}, {big['p_nom_MW'].sum() / 1e3:.1f} GW):")
    print(big[["unit", "p_nom_MW", "node", "voltage", "connection", "method", "bus_name", "bus_cluster", "distance_km"]]
          .to_string(index=False, max_colwidth=34))


if __name__ == "__main__":
    main()

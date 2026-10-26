"""Place the MaStR renewable units in the five TSO node areas and build a postcode -> node table for the plants.

Units count if they were in operation on the reference date 1 Jul 2025 (same MaStR date as the EWI plant list):
commissioned on or before it, not finally decommissioned before it, and not still in planning.
Capacity: solar = gross module power (Bruttoleistung, kWp, as in the official statistics; the net value is the
inverter power, ~11 % lower); hydro = German share of border plants (NettonennleistungDeutschland); others = net.

Location of a unit, in this order
1. coordinates (wind 97 % of capacity, solar 4 %) -> node area from tso_areas.py; points outside every area
   (offshore, a few metres across the border) take the nearest area, so Baltic parks go to 50Hertz
2. municipality key (Gemeindeschluessel) -> node of the municipality (BKG VG250, representative point)
3. postcode -> postcode table below
The postcode table gives each postcode and state the node most of its MaStR units are in; assign_plants.py uses
it for the EWI plants, which only have a postcode and state.

Sources
- data/raw/grid/mastr/ (fetch_mastr.py), node areas data/processed/grid/node_areas.gpkg (tso_areas.py),
  municipalities BKG VG250 (dl-de/by-2-0)

Output
- data/processed/grid/re_capacity_nodes_2025.csv   technology x node, installed net capacity [MW] and units
- data/processed/grid/plz_nodes.csv                postcode, state, node, share of those units in that node

Check: full-load hours per TSO area = SMARD 2025 generation / capacity; the TSO areas should look alike.

Run:  .venv/bin/python scripts/grid/assign_units.py
"""

import sqlite3
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assign_plants import NODES  # noqa: E402
from border_capacities import CRS, load_municipalities  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "raw" / "grid" / "mastr" / "data" / "sqlite" / "open-mastr.db"
OUT = ROOT / "data" / "processed" / "grid"
REF_DATE = "2025-07-01"

TABLES = {"wind": "wind_extended", "solar": "solar_extended", "biomass": "biomass_extended", "hydro": "hydro_extended"}
COLUMNS = ("Laengengrad, Breitengrad, Gemeindeschluessel, Postleitzahl, Bundesland, Inbetriebnahmedatum, "
           "DatumEndgueltigeStilllegung, EinheitBetriebsstatus")
CAPACITY = {"wind": "Nettonennleistung", "solar": "Bruttoleistung", "biomass": "Nettonennleistung",
            "hydro": "coalesce(NettonennleistungDeutschland, Nettonennleistung)"}
# SMARD series per technology, for the full-load-hour check
SMARD_SERIES = {"wind_onshore": "wind_onshore", "wind_offshore": "wind_offshore", "solar": "solar",
                "biomass": "biomass", "hydro": "hydro"}


def read_units():
    con = sqlite3.connect(DB)
    frames = []
    for name, table in TABLES.items():
        extra = ", WindAnLandOderAufSee, NameWindpark" if name == "wind" else ""
        df = pd.read_sql(f"select {CAPACITY[name]} as kW, {COLUMNS}{extra} from {table}", con)
        if name == "wind":
            df["technology"] = df.pop("WindAnLandOderAufSee").map(
                {"Windenergie an Land": "wind_onshore", "Windenergie auf See": "wind_offshore"})
        else:
            df["technology"] = name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    start = pd.to_datetime(df["Inbetriebnahmedatum"], errors="coerce")
    end = pd.to_datetime(df["DatumEndgueltigeStilllegung"], errors="coerce")
    ref = pd.Timestamp(REF_DATE)
    active = (start <= ref) & (end.isna() | (end > ref)) & (df["EinheitBetriebsstatus"] != "In Planung")
    df = df[active].copy()
    df["MW"] = df.pop("kW") / 1000
    df["Postleitzahl"] = df["Postleitzahl"].astype("string").str.zfill(5)
    df["Gemeindeschluessel"] = df["Gemeindeschluessel"].astype("string")
    return df


def main():
    areas = gpd.read_file(OUT / "node_areas.gpkg").to_crs(CRS)
    units = read_units()
    units["node"] = pd.NA
    units["located_by"] = "unlocated"

    # 1. coordinates
    has_xy = units["Laengengrad"].notna() & units["Breitengrad"].notna()
    pts = gpd.GeoDataFrame(units.loc[has_xy, []], crs="EPSG:4326",
                           geometry=gpd.points_from_xy(units.loc[has_xy, "Laengengrad"],
                                                       units.loc[has_xy, "Breitengrad"])).to_crs(CRS)
    hit = gpd.sjoin_nearest(pts, areas[["node", "geometry"]], how="left")
    hit = hit[~hit.index.duplicated()]
    units.loc[hit.index, "node"] = hit["node"]
    units.loc[hit.index, "located_by"] = "coordinates"

    # 2. municipality
    gem = load_municipalities(False)
    gem_pts = gem.set_geometry(gem.representative_point())
    gem_node = gpd.sjoin_nearest(gem_pts[["AGS", "geometry"]], areas[["node", "geometry"]], how="left")
    gem_node = gem_node[~gem_node["AGS"].duplicated()].set_index("AGS")["node"]
    todo = units["node"].isna()
    units.loc[todo, "node"] = units.loc[todo, "Gemeindeschluessel"].map(gem_node)
    units.loc[todo & units["node"].notna(), "located_by"] = "municipality"

    # postcode table from every unit located so far, per postcode and state (some postcodes cross a state border,
    # e.g. 22113 = Hamburg-Billbrook and Oststeinbek in Schleswig-Holstein)
    keys = ["Postleitzahl", "Bundesland"]
    located = units[units["node"].notna() & units["Postleitzahl"].notna()]
    counts = located.groupby(keys + ["node"]).size().rename("units").reset_index()
    counts["share"] = counts["units"] / counts.groupby(keys)["units"].transform("sum")
    plz = (counts.sort_values("units", ascending=False).drop_duplicates(keys)
           .rename(columns={"Postleitzahl": "plz", "Bundesland": "state"})[["plz", "state", "node", "share"]]
           .sort_values(["plz", "state"]))

    # 3. postcode
    todo = units["node"].isna()
    lookup = plz.set_index(["plz", "state"])["node"]
    units.loc[todo, "node"] = pd.MultiIndex.from_frame(units.loc[todo, keys]).map(lookup.to_dict().get)
    units.loc[todo & units["node"].notna(), "located_by"] = "postcode"

    summary = units.groupby(["technology", "located_by"])["MW"].sum().unstack(fill_value=0)
    print("capacity by location method [GW]\n" + (summary / 1000).round(2).to_string())

    cap = units[units["node"].notna()].pivot_table(index="technology", columns="node", values="MW",
                                                   aggfunc="sum", fill_value=0)[NODES]
    n_units = units[units["node"].notna()].pivot_table(index="technology", columns="node", values="MW",
                                                       aggfunc="size", fill_value=0)[NODES]
    print(f"\ninstalled capacity on {REF_DATE} [GW]\n" + (cap / 1000).round(2).to_string())

    table = cap.stack().rename("MW").to_frame().join(n_units.stack().rename("units")).reset_index()
    table["MW"] = table["MW"].round(1)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "re_capacity_nodes_2025.csv", index=False)
    plz.assign(share=plz["share"].round(3)).to_csv(OUT / "plz_nodes.csv", index=False)
    print(f"\npostcode table: {len(plz)} postcodes, {(plz['share'] < 0.9).sum()} with < 90 % of units in one node")

    check_full_load_hours(cap)


def check_full_load_hours(cap):
    smard = pd.read_csv(OUT / "smard_regions_hourly_2025.csv")
    twh = smard.groupby(["series", "region"])["MW"].sum() / 1e6  # hourly MW -> TWh
    tso = cap.rename(columns={"TenneT_North": "TenneT", "TenneT_South": "TenneT"}).T.groupby(level=0).sum().T
    rows = []
    for tech, series in SMARD_SERIES.items():
        for region in tso.columns:
            gw = tso.at[tech, region] / 1000
            gen = twh.get((series, region), float("nan"))
            rows.append({"technology": tech, "region": region, "GW": gw, "TWh": gen,
                         "full_load_h": gen / gw * 1000 if gw > 0.05 else float("nan")})
    flh = pd.DataFrame(rows).pivot(index="technology", columns="region", values="full_load_h").round(0)
    print("\nfull-load hours 2025 = SMARD generation / MaStR capacity (TenneT = North + South)\n" + flh.to_string())


if __name__ == "__main__":
    main()

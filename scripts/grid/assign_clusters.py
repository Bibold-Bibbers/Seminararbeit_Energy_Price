"""Place load, renewables, plants, pumped storage and interconnectors in the ~30 grid clusters (cluster_network.py).

The clusters lie inside the five TSO nodes, so every SMARD node series is shared out over the node's clusters with
one fixed share per series, as split_tennet.py does for TenneT North/South (the clusters of a node then add up to
the node in every hour and keep its hourly profile):
- load: population × state consumption per head of the municipalities (municipality_load_weights.csv), placed by
  their representative point
- wind onshore, solar, biomass, hydro: MaStR capacity on 1 Jul 2025, placed as in assign_units.py
  (coordinates, else municipality, else postcode); other_renewable follows biomass
- wind offshore: at the onshore substation where the park's grid connection lands (data/raw/grid/
  offshore_connections.csv: park name in MaStR -> connection, e.g. SylWin1 -> Büttel, DolWin2 -> Dörpen/West), not
  at the park's own location (changed 2026-10-26: by location 87 % of North Sea capacity went to the Ems area,
  although the HelWin and SylWin parks land at Büttel). Every offshore unit must match one pattern
- lignite, hard coal, gas, other conventional: EWI market + grid-reserve capacity
- pumped storage: MaStR pumped-storage units by coordinates
A series a node has but none of its clusters has capacity for (rare, tiny) is shared by load.

Plants: the EWI plants keep their node (assign_plants.py) and get the cluster most MaStR units with the same
postcode and state are in, among that node's clusters; postcodes without a match take the node's cluster with the
most load. Interconnectors: the cluster of their German substation (DC converters: nearest AC substation of the
same node).

Outputs
- data/processed/grid/cluster_shares.csv           cluster, node, series, share (shares of a node sum to 1)
- data/processed/grid/re_capacity_clusters_2025.csv technology, cluster, node, MW
- data/processed/grid/plants_clusters_2025.csv      plants_nodes_2025.csv + cluster (+ cluster_by)
- data/processed/grid/interconnectors_clusters.csv  interconnectors_DE.csv + cluster

Check: renewable capacity per node summed over its clusters = re_capacity_nodes_2025.csv.

Run:  .venv/bin/python scripts/grid/assign_clusters.py   (after cluster_network.py, border_flows.py; needs MaStR)
"""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assign_units import read_units  # noqa: E402
from border_capacities import CRS, load_municipalities, read_net  # noqa: E402
from split_tennet import PLANT_TYPES, RE_SERIES, load_population  # noqa: E402
from split_tennet import pumped_storage_by_node as _ps  # noqa: E402,F401  (same MaStR query, see below)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "processed" / "grid"
OFFSHORE = ROOT / "data" / "raw" / "grid" / "offshore_connections.csv"
SERIES = ["load", "wind_onshore", "wind_offshore", "solar", "biomass", "hydro", "other_renewable", "lignite",
          "hard_coal", "gas", "other_conventional", "pumped_storage"]


def nearest_cluster(points: gpd.GeoDataFrame, areas: gpd.GeoDataFrame) -> pd.Series:
    hit = gpd.sjoin_nearest(points[["geometry"]], areas[["cluster", "geometry"]], how="left")
    return hit[~hit.index.duplicated()]["cluster"]


def place_units(areas: gpd.GeoDataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    units = read_units()
    units["cluster"] = pd.Series(pd.NA, index=units.index, dtype="object")
    units["located_by"] = "unlocated"
    has_xy = units["Laengengrad"].notna() & units["Breitengrad"].notna()
    pts = gpd.GeoDataFrame(units.loc[has_xy, []], crs="EPSG:4326", geometry=gpd.points_from_xy(
        units.loc[has_xy, "Laengengrad"], units.loc[has_xy, "Breitengrad"])).to_crs(CRS)
    units.loc[has_xy, "cluster"] = nearest_cluster(pts, areas)
    units.loc[has_xy, "located_by"] = "coordinates"

    gem = load_municipalities(False)
    gem_cluster = nearest_cluster(gem.set_geometry(gem.representative_point()), areas)
    gem_cluster.index = gem["AGS"].values
    gem_cluster = gem_cluster[~gem_cluster.index.duplicated()]
    todo = units["cluster"].isna()
    units.loc[todo, "cluster"] = units.loc[todo, "Gemeindeschluessel"].map(gem_cluster)
    units.loc[todo & units["cluster"].notna(), "located_by"] = "municipality"

    keys = ["Postleitzahl", "Bundesland"]
    located = units[units["cluster"].notna() & units["Postleitzahl"].notna()]
    counts = located.groupby(keys + ["cluster"]).size().rename("units").reset_index()
    best = counts.sort_values("units", ascending=False).drop_duplicates(keys).set_index(keys)["cluster"]
    todo = units["cluster"].isna()
    units.loc[todo, "cluster"] = pd.MultiIndex.from_frame(units.loc[todo, keys]).map(best.to_dict().get)
    units.loc[todo & units["cluster"].notna(), "located_by"] = "postcode"
    counts = counts.rename(columns={"Postleitzahl": "plz", "Bundesland": "state"})

    # offshore wind: cluster of the landing substation instead of the park location
    off = units["technology"] == "wind_offshore"
    conn = pd.read_csv(OFFSHORE)
    pts = gpd.GeoDataFrame(conn[["landing"]], crs="EPSG:4326",
                           geometry=gpd.points_from_xy(conn["lon"], conn["lat"])).to_crs(CRS)
    conn["cluster"] = nearest_cluster(pts, areas).values
    match = pd.Series(pd.NA, index=units.index[off], dtype="object")
    for pattern, cluster in zip(conn["park_pattern"], conn["cluster"]):
        hit = units.loc[off, "NameWindpark"].str.contains(pattern, case=False, regex=False, na=False)
        assert not (hit & match.notna()).any(), f"offshore park matched twice: {pattern}"
        match[hit] = cluster
    missing = units.loc[off & match.reindex(units.index).isna(), "NameWindpark"].unique()
    assert len(missing) == 0, f"offshore parks without a grid connection in {OFFSHORE.name}: {missing}"
    moved = (units.loc[off, "cluster"] != match).groupby(match).sum()
    units.loc[off, "cluster"] = match
    units.loc[off, "located_by"] = "landing point"
    print(f"offshore wind placed at its landing substation ({moved.sum()} of {off.sum()} units moved cluster):\n"
          + (units[off].groupby("cluster")["MW"].sum() / 1e3).round(2).to_string())
    return units, counts


def pumped_storage(areas: gpd.GeoDataFrame) -> pd.Series:
    import sqlite3

    from assign_units import DB, REF_DATE
    con = sqlite3.connect(DB)
    df = pd.read_sql("select coalesce(NettonennleistungDeutschland, Nettonennleistung) as kW, Laengengrad, "
                     "Breitengrad, Inbetriebnahmedatum, DatumEndgueltigeStilllegung, EinheitBetriebsstatus "
                     "from storage_extended where Technologie = 'Pumpspeicher'", con)
    start = pd.to_datetime(df["Inbetriebnahmedatum"], errors="coerce")
    end = pd.to_datetime(df["DatumEndgueltigeStilllegung"], errors="coerce")
    ref = pd.Timestamp(REF_DATE)
    df = df[(start <= ref) & (end.isna() | (end > ref)) & (df["EinheitBetriebsstatus"] != "In Planung")]
    df = df.dropna(subset=["Laengengrad", "Breitengrad"])
    pts = gpd.GeoDataFrame({"MW": df["kW"].values / 1000}, crs="EPSG:4326",
                           geometry=gpd.points_from_xy(df["Laengengrad"], df["Breitengrad"])).to_crs(CRS)
    pts["cluster"] = nearest_cluster(pts, areas)
    return pts.groupby("cluster")["MW"].sum()


def main() -> None:
    clusters = pd.read_csv(OUT / "clusters.csv")
    node_of = clusters.set_index("cluster")["node"]
    areas = gpd.read_file(OUT / "cluster_areas.gpkg").to_crs(CRS)

    # renewables
    units, plz_counts = place_units(areas)
    units = units[units["cluster"].notna()]
    re = units.groupby(["technology", "cluster"])["MW"].sum().rename("MW").reset_index()
    re["node"] = re["cluster"].map(node_of)
    check = re.groupby(["technology", "node"])["MW"].sum().unstack()
    ref = pd.read_csv(OUT / "re_capacity_nodes_2025.csv").pivot(index="technology", columns="node", values="MW")
    diff = (check.reindex_like(ref).fillna(0) - ref).abs().max().max()
    print(f"renewable capacity per node, clusters vs. re_capacity_nodes_2025.csv: max difference {diff:.1f} MW")
    print("capacity by location method [GW]\n"
          + (units.groupby(["technology", "located_by"])["MW"].sum().unstack(fill_value=0) / 1e3).round(2).to_string())

    # load per cluster from the municipality weights
    gem = load_population(False)
    w = pd.read_csv(OUT / "municipality_load_weights.csv", dtype={"AGS": str}).set_index("AGS")
    gem = gem[gem["AGS"].isin(w.index)].copy()
    gem["cluster"] = nearest_cluster(gem.set_geometry(gem.representative_point()), areas).values
    gem["node"] = gem["AGS"].map(w["node"])
    gem["load_weight"] = gem["AGS"].map(w["load_weight"])
    wrong = gem["cluster"].map(node_of) != gem["node"]
    print(f"municipalities whose cluster lies in another node than their node: {wrong.sum()} "
          f"({gem.loc[wrong, 'load_weight'].sum() / gem['load_weight'].sum() * 100:.2f} % of load)")
    load = gem.groupby("cluster")["load_weight"].sum()

    # plants: cluster within the plant's node
    plants = pd.read_csv(OUT / "plants_nodes_2025.csv", dtype={"plz": str})
    plz_counts["node"] = plz_counts["cluster"].map(node_of)
    best = (plz_counts.sort_values("units", ascending=False).drop_duplicates(["plz", "state", "node"])
            .set_index(["plz", "state", "node"])["cluster"].to_dict())
    main_cluster = load.groupby(node_of).idxmax()  # node -> its cluster with the most load
    cl, by = [], []
    for p, s, nd in zip(plants["plz"], plants["state"], plants["node"]):
        if nd == "unlocated":
            cl.append("unlocated"), by.append("unlocated")
        elif (p, s, nd) in best:
            cl.append(best[(p, s, nd)]), by.append("postcode")
        else:
            cl.append(main_cluster[nd]), by.append("node_main_cluster")
    plants["cluster"], plants["cluster_by"] = cl, by
    print("plants by cluster method [GW]:", (plants.groupby("cluster_by")["p_nom_MW"].sum() / 1e3).round(2).to_dict())

    # shares of every series per cluster within its node
    basis = {"load": load}
    re_w = re.pivot_table(index="cluster", columns="technology", values="MW", aggfunc="sum")
    for series, tech in RE_SERIES.items():
        basis[series] = re_w[tech] if tech in re_w else pd.Series(dtype=float)
    pl = plants[plants["role"].isin(["market", "grid_reserve"]) & (plants["cluster"] != "unlocated")]
    for series, types in PLANT_TYPES.items():
        basis[series] = pl[pl["type"].isin(types)].groupby("cluster")["p_nom_MW"].sum()
    basis["pumped_storage"] = pumped_storage(areas)
    rows = []
    for series in SERIES:
        b = basis[series].reindex(clusters["cluster"]).fillna(0)
        for node, cl_node in clusters.groupby("node")["cluster"]:
            v = b[cl_node.values]
            used = "capacity" if series != "load" else "load"
            if v.sum() <= 0:
                v, used = load.reindex(cl_node.values).fillna(0), "load (no capacity in node)"
            for c, share in (v / v.sum()).items():
                rows.append({"cluster": c, "node": node, "series": series, "share": share, "basis": used})
    shares = pd.DataFrame(rows)
    assert np.allclose(shares.groupby(["node", "series"])["share"].sum(), 1)

    # interconnectors
    ic = pd.read_csv(OUT / "interconnectors_DE.csv")
    bc = pd.read_csv(OUT / "buses_clusters.csv").set_index("bus_id")
    ic["cluster"] = ic["de_bus"].map(bc["cluster"])
    if ic["cluster"].isna().any():  # DC converter stations: nearest AC substation of the same node
        buses = read_net("buses.csv").set_index("bus_id")
        ac = buses.loc[bc.index, ["x", "y"]].join(bc)
        for i in ic.index[ic["cluster"].isna()]:
            x, y = buses.loc[ic.at[i, "de_bus"], ["x", "y"]]
            cand = ac[ac["node"] == ic.at[i, "node"]]
            d = (cand["x"] - x) ** 2 * np.cos(np.radians(y)) ** 2 + (cand["y"] - y) ** 2
            ic.at[i, "cluster"] = cand.loc[d.idxmin(), "cluster"]
    assert (ic["cluster"].map(node_of) == ic["node"]).all()

    shares.round(6).to_csv(OUT / "cluster_shares.csv", index=False)
    re.round(1).to_csv(OUT / "re_capacity_clusters_2025.csv", index=False)
    plants.to_csv(OUT / "plants_clusters_2025.csv", index=False)
    ic.to_csv(OUT / "interconnectors_clusters.csv", index=False)

    table = shares.pivot_table(index="cluster", columns="series", values="share").reindex(clusters["cluster"])
    print("\nshare of its node per cluster [%]\n" + (table[["load", "wind_onshore", "wind_offshore", "solar", "lignite",
                                                          "gas", "hard_coal"]] * 100).round(1).to_string())
    print("\ninterconnectors per cluster [MW]:",
          ic.groupby(["cluster", "country"])["capacity_MW"].sum().round(0).to_dict())


if __name__ == "__main__":
    main()

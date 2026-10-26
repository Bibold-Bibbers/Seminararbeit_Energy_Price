"""Cluster the German transmission grid into 34 nodes, each inside one of the five TSO nodes (grid model, refinement).

Five nodes hide the bottlenecks inside the control areas (step 3 found almost no congestion). This script groups the
781 German 220/380 kV substations of the PyPSA-Eur OSM network into N_CLUSTERS + EXTRA = 30 + 4 contiguous clusters:

1. Clusters per TSO node in proportion to what the grid there has to carry: the mean of the node's share of German
   load, of renewable capacity and of conventional capacity (largest-remainder rounding). Each cluster stays inside
   one node, so SMARD's control-area series and the 5-node results remain comparable.
2. Within a node: agglomerative Ward clustering on the substations' coordinates with a connectivity constraint, i.e.
   only two clusters joined by a line or transformer may merge (each step merges the adjacent pair whose merge
   raises the within-cluster spread least; scikit-learn AgglomerativeClustering, linkage="ward", connectivity =
   the line/transformer graph). Clusters therefore follow the grid, not just the map. Substations
   without a line inside their node (and pieces that only connect through another node) are first linked to their
   nearest substation in the node, otherwise they would end up as one-substation clusters.
3. Equivalent line per cluster pair: all lines between them, thermal ratings summed, reactances in parallel at a
   380 kV base (x × (380/U)²), as in network.py for the five nodes. Lines inside a cluster disappear (copper plate).
   A transformer between two clusters (220 and 380 kV of one site in different clusters) gets x = 0.1 p.u. on its
   rating.
4. Cluster areas: Voronoi cells of each node's substations, clipped to the node's area (node_areas.gpkg) and merged
   per cluster. They are used to place municipalities, renewable units and plants.

Clusters are named <node>_<k>, numbered north to south within the node.

Outputs
- data/processed/grid/buses_clusters.csv               bus_id, node, cluster
- data/processed/grid/clusters.csv                     cluster, node, lon, lat (mean of its substations), substations
- data/processed/grid/cluster_areas.gpkg               cluster, node, geometry (EPSG:25832)
- data/processed/grid/border_capacities_clusters.csv   from, to, lines, circuits, s_nom_MVA, x_ohm (380 kV base)
- data/processed/grid/border_lines_clusters.csv        every line or transformer between two clusters

Check: the lines between clusters of different nodes add up to border_capacities_5node.csv.

EXTRA adds clusters to single nodes on top of their proportional count, without changing the other nodes'
clusters (Ward runs per node). Default since 2026-10-26: TenneT_North 4 + 4 = 8, for a finer grid at the coast,
where wind is curtailed but 4 clusters hid the bottlenecks (Schleswig-Holstein was one cluster); wind curtailment
went from 1.4 to 2.5 TWh. --extra NODE=K replaces the default (--extra TenneT_North=0 gives the old 30 clusters).

Run:  .venv/bin/python scripts/grid/cluster_network.py [--clusters 30] [--extra TenneT_North=4]   (after
      tso_areas.py, assign_units.py, assign_plants.py, split_tennet.py)
"""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering

sys.path.insert(0, str(Path(__file__).resolve().parent))
from border_capacities import CRS, read_net  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "processed" / "grid"
NODES = ["50Hertz", "TenneT_North", "TenneT_South", "Amprion", "TransnetBW"]
N_CLUSTERS = 30  # shared out over the nodes in proportion (cluster_counts)
EXTRA = {"TenneT_North": 4}  # clusters on top, see docstring
TRAFO_X_PU = 0.1  # transformer reactance on its own rating, only for transformers between clusters


def load_grid():
    buses = pd.read_csv(OUT / "buses_nodes.csv")
    xy = gpd.GeoSeries(gpd.points_from_xy(buses["x"], buses["y"]), crs="EPSG:4326").to_crs(CRS)
    buses["X"], buses["Y"] = xy.x.values, xy.y.values
    buses = buses.set_index("bus_id")
    lines = read_net("lines.csv")
    lines = lines[lines["under_construction"].eq("f") & lines["bus0"].isin(buses.index)
                  & lines["bus1"].isin(buses.index)]
    trafos = read_net("transformers.csv")
    trafos = trafos[trafos["bus0"].isin(buses.index) & trafos["bus1"].isin(buses.index)]
    return buses, lines, trafos


def cluster_counts(n: int) -> pd.Series:
    """Clusters per node, proportional to the mean share of load, renewable and conventional capacity."""
    smard = pd.read_csv(OUT / "smard_nodes_hourly_2025.csv")
    load = smard[smard["series"] == "load"].groupby("node")["MW"].sum()
    re = pd.read_csv(OUT / "re_capacity_nodes_2025.csv").groupby("node")["MW"].sum()
    plants = pd.read_csv(OUT / "plants_nodes_2025.csv")
    conv = plants[plants["node"] != "unlocated"].groupby("node")["p_nom_MW"].sum()
    share = pd.concat([s / s.sum() for s in (load, re, conv)], axis=1).reindex(NODES).mean(axis=1)
    raw = share * n
    counts = np.floor(raw).astype(int)
    for node in (raw - counts).sort_values(ascending=False).index[: n - counts.sum()]:
        counts[node] += 1
    return counts


def connect_islands(points: pd.DataFrame, edges: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Extra edges so the node's substations form one connected graph: substations without a line inside the node
    (and pieces that only connect through another node) are linked to their nearest substation elsewhere in it."""
    parent = {b: b for b in points.index}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in edges:
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    extra = []
    while True:
        comp = pd.Series({b: find(b) for b in points.index})
        sizes = comp.value_counts()
        if len(sizes) == 1:
            return extra
        small = comp.index[comp == sizes.index[-1]]
        rest = comp.index[comp != sizes.index[-1]]
        d = ((points.loc[small, "X"].values[:, None] - points.loc[rest, "X"].values[None, :]) ** 2
             + (points.loc[small, "Y"].values[:, None] - points.loc[rest, "Y"].values[None, :]) ** 2)
        i, j = np.unravel_index(d.argmin(), d.shape)
        extra.append((small[i], rest[j]))
        parent[find(small[i])] = find(rest[j])


def ward(points: pd.DataFrame, edges: list[tuple[str, str]], k: int) -> pd.Series:
    """Agglomerative Ward clustering of points (X, Y) into k clusters; only clusters linked by an edge may merge
    (scikit-learn AgglomerativeClustering with a connectivity matrix)."""
    pos = {b: i for i, b in enumerate(points.index)}
    pairs = [(pos[a], pos[b]) for a, b in edges + connect_islands(points, edges)
             if a in pos and b in pos and a != b]
    i, j = np.array(pairs).T
    connectivity = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(len(pos), len(pos)))
    connectivity = ((connectivity + connectivity.T) > 0).astype(int)  # symmetric
    model = AgglomerativeClustering(n_clusters=k, linkage="ward", connectivity=connectivity)
    return pd.Series(model.fit_predict(points[["X", "Y"]].values), index=points.index)


def cluster_areas(buses: pd.DataFrame) -> gpd.GeoDataFrame:
    nodes = gpd.read_file(OUT / "node_areas.gpkg").to_crs(CRS).set_index("node")
    pieces = []
    for node, b in buses.groupby("node"):
        pts = gpd.GeoDataFrame(b[["cluster"]], geometry=gpd.points_from_xy(b["X"], b["Y"]), crs=CRS)
        pts = pts[~pts.geometry.duplicated()]
        area = nodes.at[node, "geometry"]
        cells = shapely.voronoi_polygons(shapely.MultiPoint(pts.geometry.tolist()), extend_to=area)
        cells = gpd.GeoDataFrame(geometry=list(cells.geoms), crs=CRS)
        cells = gpd.sjoin(cells, pts, how="inner", predicate="contains")
        cells["geometry"] = cells.geometry.intersection(area)
        pieces.append(cells[["cluster", "geometry"]].assign(node=node))
    areas = pd.concat(pieces).dissolve("cluster").reset_index()
    total, covered = nodes.area.sum(), areas.area.sum()
    assert abs(covered / total - 1) < 1e-3, f"cluster areas cover {covered / total:.4f} of the node areas"
    return areas[["cluster", "node", "geometry"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clusters", type=int, default=N_CLUSTERS)
    parser.add_argument("--extra", action="append", metavar="NODE=K",
                        help=f"K more clusters for NODE on top of the proportional count (replaces the default {EXTRA})")
    args = parser.parse_args()

    buses, lines, trafos = load_grid()
    counts = cluster_counts(args.clusters)
    extra = EXTRA if args.extra is None else {n: int(k) for n, k in (item.split("=") for item in args.extra)}
    for node, k in extra.items():
        assert node in NODES, node
        counts[node] += k
    edges = list(zip(lines["bus0"], lines["bus1"])) + list(zip(trafos["bus0"], trafos["bus1"]))

    buses["cluster"] = ""
    for node in NODES:
        b = buses[buses["node"] == node]
        lab = ward(b[["X", "Y"]], edges, counts[node])
        # number north to south
        order = b.groupby(lab)["Y"].mean().sort_values(ascending=False).index
        names = {old: f"{node}_{i + 1}" for i, old in enumerate(order)}
        buses.loc[b.index, "cluster"] = lab.map(names)

    cl = buses.groupby("cluster").agg(node=("node", "first"), lon=("x", "mean"), lat=("y", "mean"),
                                      substations=("x", "size")).reset_index()

    # equivalent lines between clusters
    c = buses["cluster"]
    ln = lines.assign(c0=lines["bus0"].map(c), c1=lines["bus1"].map(c))
    ln["x_ohm"] = ln["x"] * (380 / ln["voltage"]) ** 2
    ln["kind"] = "line"
    tr = trafos.assign(c0=trafos["bus0"].map(c), c1=trafos["bus1"].map(c), circuits=1, length=0.0, kind="transformer",
                       line_id=trafos["transformer_id"], voltage=trafos[["voltage_bus0", "voltage_bus1"]].max(axis=1))
    tr["x_ohm"] = TRAFO_X_PU * 380 ** 2 / tr["s_nom"]
    cols = ["line_id", "kind", "c0", "c1", "voltage", "circuits", "s_nom", "x_ohm", "length"]
    allc = pd.concat([ln[cols], tr[cols]], ignore_index=True)
    between = allc[allc["c0"] != allc["c1"]].copy()
    swap = between["c0"] > between["c1"]
    between.loc[swap, ["c0", "c1"]] = between.loc[swap, ["c1", "c0"]].values
    between = between.rename(columns={"c0": "from", "c1": "to"})
    between["b"] = 1 / between["x_ohm"]
    borders = between.groupby(["from", "to"]).agg(lines=("line_id", "size"), circuits=("circuits", "sum"),
                                                   s_nom_MVA=("s_nom", "sum"), b=("b", "sum")).reset_index()
    borders["x_ohm"] = 1 / borders.pop("b")
    for m in (60, 70, 80):
        borders[f"capacity_{m}pct_MW"] = (borders["s_nom_MVA"] * m / 100).round(0)

    areas = cluster_areas(buses)

    # check: lines between clusters of different nodes = the 5-node borders
    node_of = cl.set_index("cluster")["node"]
    nb = between[between["kind"] == "line"].assign(n0=lambda d: d["from"].map(node_of), n1=lambda d: d["to"].map(node_of))
    nb = nb[nb["n0"] != nb["n1"]]
    five = pd.read_csv(OUT / "border_capacities_5node.csv")["s_nom_MVA"].sum()
    print(f"lines between clusters of different nodes: {nb['s_nom'].sum():,.0f} MVA vs. 5-node borders {five:,.0f} MVA")
    inside = allc[(allc["c0"] == allc["c1"]) & (allc["kind"] == "line")]
    km = (lambda d: (d["length"] * d["circuits"]).sum() / 1000)
    print(f"{len(lines)} lines: {len(between[between['kind'] == 'line'])} between clusters ({km(between[between['kind'] == 'line']):,.0f} "
          f"circuit-km), {len(inside)} inside clusters ({km(inside):,.0f} circuit-km); "
          f"{(between['kind'] == 'transformer').sum()} transformers between clusters")
    print("clusters per node:", counts.to_dict())
    print(cl.groupby("node")["substations"].describe()[["min", "50%", "max"]].to_string())
    print(f"{len(borders)} cluster pairs with a connection; components:",
          _components(cl["cluster"], borders))

    buses.reset_index()[["bus_id", "node", "cluster"]].to_csv(OUT / "buses_clusters.csv", index=False)
    cl.round(4).to_csv(OUT / "clusters.csv", index=False)
    areas.to_file(OUT / "cluster_areas.gpkg", driver="GPKG")
    borders.round({"s_nom_MVA": 1, "x_ohm": 4}).to_csv(OUT / "border_capacities_clusters.csv", index=False)
    between.drop(columns="b").round(4).to_csv(OUT / "border_lines_clusters.csv", index=False)


def _components(names: pd.Series, borders: pd.DataFrame) -> int:
    parent = {n: n for n in names}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in zip(borders["from"], borders["to"]):
        parent[find(a)] = find(b)
    return len({find(n) for n in names})


if __name__ == "__main__":
    main()

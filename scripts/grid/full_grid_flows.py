"""Grid model, diagnosis A: the 2025 market dispatch on the full German transmission grid (781 substations).

Why: the 34-cluster model merges all lines between two clusters into one equivalent line (ratings summed, flow spread
evenly). In the real meshed grid the flow follows the impedances, and the first circuit that reaches its limit limits
the whole corridor. The bottleneck check (check_bottlenecks.py) showed that the model misses TenneT's north-south axis
into Hesse and the Elbe-Weser area, which BNetzA reports as heavily overloaded. This script tests whether that is
caused by the aggregation: it puts the model's own market dispatch on the full grid and computes the flow on every
real line.

Method
- Grid: the 781 German 220/380 kV substations, 1,019 lines and 153 transformers of the PyPSA-Eur OSM network v0.7
  (reactances at a 380 kV base, transformers x = 0.1 p.u. on their rating, as in cluster_network.py). One substation
  without a line is merged into its nearest neighbour. Cross-border lines are cut: their flows are fixed injections
  at the German substation (as in the model; loop flows through neighbouring countries are ignored).
- Injections per substation and hour = the model's injections per cluster (one-zone market run 2025: SMARD-based
  load, renewables and pumped storage per cluster, market dispatch per cluster and plant type) shared out over the
  cluster's substations:
  load by municipality (population × consumption per head) to its nearest substation; wind, solar, biomass, hydro by
  MaStR units (coordinates, else municipality) to the nearest substation; offshore wind at its landing substation;
  plants at the median location of the MaStR units in their postcode (no plant coordinates in our export), sites
  of at least EHV_SITE_MW on the nearest 380 kV substation (large plants connect to the 380 kV grid); pumped storage by MaStR coordinates; units without a location by load.
  Cross-border flows at the interconnectors' German substations, shared by capacity per country; the residual
  (losses, unmetered generation) by load within each TSO node.
- DC power flow for all 8,760 hours with the PTDF matrix (flow = PTDF × injections); the slack substation only
  absorbs rounding imbalances (< 50 MW, checked).
- Overload = flow above 70 % of the line's thermal rating (the same limit as the cluster model).

Outputs
- data/processed/grid/full_grid_lines_2025.csv     per real line: clusters, voltage, rating, overload hours at
                                                   70 % / 100 %, max loading, mean |flow|
- data/processed/grid/full_grid_vs_bnetza_2023.csv per BNetzA element: hours in which a line on its path is overloaded
- figures/grid_full_network_vs_bnetza.pdf    map: full-grid overload hours (left), BNetzA 2023 (right)

Run:  .venv/bin/python scripts/grid/full_grid_flows.py   (after market_run.py --level clusters; needs MaStR, ~2 min)
"""

import sqlite3
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely import wkt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assign_clusters import OFFSHORE, place_units  # noqa: E402
from assign_units import DB, REF_DATE  # noqa: E402
from border_capacities import CRS, load_municipalities, read_net  # noqa: E402
from check_bottlenecks import (FIG, GREY, INK, MUTED, RAMP, WIDTHS, background, buses, draw_bnetza,  # noqa: E402
                               klass, legend, locate, read_elements)
from cluster_network import TRAFO_X_PU  # noqa: E402
from network import FIXED, GRID, NB_ZONE_OF, measured_by_zone, read_inputs  # noqa: E402
from split_tennet import load_population  # noqa: E402

MARGIN = 0.7
EHV_SITE_MW = 300  # plant sites (postcode) of at least this size connect to the nearest 380 kV substation
LINE_CORRECTIONS = Path(__file__).resolve().parents[2] / "data" / "raw" / "grid" / "line_corrections.csv"  # JAO
PLANT_CONNECTIONS = GRID / "plant_connections_2025.csv"  # real grid connection per unit, if built (phase B)
K_SPREAD = 3  # load, renewables and small plants: spread over the k nearest substations (110 kV grid in between)
# Injection sites (A1, decided by Lukas 2026-11-01): spread() only uses real substations. Real = the bus's OSM id is a
# power=substation in our own OSM download (tso_areas.py), or a bus classified "working" by hand in
# substation_overrides.csv (OSM ids missing from the download: redrawn, retagged or shut down since PyPSA-Eur's
# snapshot). Converter stations get no load (the AC substation next to them takes it). Virtual buses (line junctions
# and line ends) stay in the grid but get no injection. A site with two voltage levels is one candidate, its share
# split 50/50 over its buses (the 110 kV connection belongs to the site; which level feeds it is unknown).
OSM_SUBSTATIONS = Path(__file__).resolve().parents[2] / "data" / "raw" / "grid" / "osm_substations_DE.json"
SUBSTATION_OVERRIDES = Path(__file__).resolve().parents[2] / "data" / "raw" / "grid" / "substation_overrides.csv"
# OSM substation=* types that get no load / onshore wind / solar: converters (Lukas 2026-11-01) and cable transitions
# (overhead line → cable, no transformer, no 110 kV connection: they act like junctions; Lukas 2026-11-01)
NO_INJECTION_TYPES = {"converter", "transition"}
RE_TECH = {"wind_onshore": "wind_onshore", "solar": "solar", "biomass": "biomass", "hydro": "hydro",
           "other_renewable": "biomass"}  # model series -> MaStR technology whose units place it


def grid(b: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    """Branches (lines + transformers) with x [Ω at 380 kV] and rating; connected buses; merged bus -> bus."""
    ids = set(b["bus_id"])
    lines = read_net("lines.csv")
    lines = lines[lines["bus0"].isin(ids) & lines["bus1"].isin(ids) & (lines["under_construction"] == "f")].copy()
    if LINE_CORRECTIONS.exists():  # since 2026-10-27: circuits, rating and reactance from the TSOs (JAO), clear 1:1 cases
        corr = pd.read_csv(LINE_CORRECTIONS).set_index("line_id")
        hit = lines["line_id"].isin(corr.index)
        for col, src in (("circuits", "circuits"), ("s_nom", "s_nom_MVA"), ("x", "x_ohm")):
            lines.loc[hit, col] = lines.loc[hit, "line_id"].map(corr[src]).values
        print(f"line data corrected from the TSOs' static grid model: {hit.sum()} lines")
    lines = lines.assign(kind="line", x_ohm=lines["x"] * (380 / lines["voltage"]) ** 2)
    trafos = read_net("transformers.csv")
    trafos = trafos[trafos["bus0"].isin(ids) & trafos["bus1"].isin(ids)]
    trafos = trafos.assign(kind="transformer", line_id=trafos["transformer_id"], x_ohm=TRAFO_X_PU * 380 ** 2 / trafos["s_nom"],
                           voltage=trafos[["voltage_bus0", "voltage_bus1"]].max(axis=1), length=0.0)
    cols = ["line_id", "kind", "bus0", "bus1", "voltage", "s_nom", "x_ohm", "length", "geometry"]
    branches = pd.concat([lines[cols], trafos[cols]], ignore_index=True)
    g = nx.Graph(list(zip(branches["bus0"], branches["bus1"])))
    g.add_nodes_from(ids)
    main = max(nx.connected_components(g), key=len)
    connected = b[b["bus_id"].isin(main)]
    tree = cKDTree(connected[["x", "y"]].values)
    merged = {}
    for _, r in b[~b["bus_id"].isin(main)].iterrows():  # buses without a line: to the nearest connected bus
        merged[r["bus_id"]] = connected["bus_id"].iloc[tree.query([r["x"], r["y"]])[1]]
    print(f"{len(lines)} lines, {len(trafos)} transformers, {len(main)} connected substations, merged: {merged}")
    return branches, sorted(main), merged


def ptdf(branches: pd.DataFrame, bus_list: list[str]) -> np.ndarray:
    """Branch × bus PTDF of the DC power flow; slack = first bus in bus_list (its column is 0)."""
    idx = {bus: i for i, bus in enumerate(bus_list)}
    n_b, n_l = len(bus_list), len(branches)
    a = np.zeros((n_l, n_b))
    a[np.arange(n_l), branches["bus0"].map(idx).values] = 1
    a[np.arange(n_l), branches["bus1"].map(idx).values] = -1
    bl = 1 / branches["x_ohm"].values
    bbus = a.T @ (bl[:, None] * a)
    out = np.zeros((n_l, n_b))
    out[:, 1:] = (bl[:, None] * a[:, 1:]) @ np.linalg.inv(bbus[1:, 1:])
    return out


def injection_sites(b: pd.DataFrame) -> pd.Series:
    """bus_id -> site (OSM id of the real substation) for buses that may receive spread injections, else NaN."""
    import json
    tags = {f"{e['type']}/{e['id']}": e.get("tags", {}) for e in json.loads(OSM_SUBSTATIONS.read_text())["elements"]
            if e.get("tags", {}).get("power") == "substation"}
    ok = {k for k, t in tags.items() if t.get("substation") not in NO_INJECTION_TYPES}
    if SUBSTATION_OVERRIDES.exists():
        ov = pd.read_csv(SUBSTATION_OVERRIDES)
        ok |= set(ov.loc[ov["status"] == "working", "osm_id"])
        ok -= set(ov.loc[ov["status"] != "working", "osm_id"])
    real = ~b["bus_id"].str.startswith("virtual") & b["key"].isin(ok)
    return b["key"].where(real).set_axis(b["bus_id"].values)


class Placer:
    """Points -> nearest connected substation of a given cluster."""

    def __init__(self, b: pd.DataFrame, connected: list[str], merged: dict[str, str], all_buses: bool = False):
        self.b = b.assign(bus=b["bus_id"].map(lambda x: merged.get(x, x)))
        xy = gpd.GeoSeries(gpd.points_from_xy(self.b["x"], self.b["y"]), crs="EPSG:4326").to_crs(CRS)
        self.b["X"], self.b["Y"] = xy.x.values, xy.y.values
        self.trees = {c: (cKDTree(g[["X", "Y"]].values), g["bus"].values) for c, g in self.b.groupby("cluster")}
        ehv = self.b[self.b["bus_id"].str.endswith("-380")]
        self.trees380 = {c: (cKDTree(g[["X", "Y"]].values), g["bus"].values) for c, g in ehv.groupby("cluster")}
        # spread(): candidates = sites (all_buses: every bus is its own site, the old placement before 2026-11-01)
        s = self.b.assign(site=self.b["bus_id"] if all_buses else self.b["bus_id"].map(injection_sites(b)))
        s = s[s["site"].notna()]
        self.sites = {}  # cluster -> (tree over site centres, list of bus arrays per site)
        for c in self.b["cluster"].unique():
            g = s[s["cluster"] == c]
            if g.empty:  # no real substation in the cluster: fall back to all its buses
                print(f"Placer: cluster {c} has no real substation, spread over all its buses")
                g = self.b[self.b["cluster"] == c].assign(site=lambda d: d["bus_id"])
            sg = g.groupby("site")
            self.sites[c] = (cKDTree(sg[["X", "Y"]].mean().values), [np.unique(v) for v in sg["bus"].apply(list)])
        n_sites = sum(len(v[1]) for v in self.sites.values())
        print(f"Placer: spread over {n_sites} sites ({'all buses' if all_buses else 'real substations only'})")

    def nearest(self, cluster: pd.Series, x: np.ndarray, y: np.ndarray, ehv: bool = False) -> np.ndarray:
        out = np.empty(len(cluster), dtype=object)
        for c in pd.unique(cluster):
            m = (cluster == c).values
            tree, names = (self.trees380 if ehv and c in self.trees380 else self.trees)[c]
            out[m] = names[tree.query(np.c_[x[m], y[m]])[1]]
        return out

    def spread(self, cluster: pd.Series, x: np.ndarray, y: np.ndarray, w: np.ndarray,
               k: int = K_SPREAD) -> pd.DataFrame:
        """Rows cluster, bus, w, point: each point's weight over its k nearest substations of its cluster, ∝ 1 /
        distance (point = position of the point in the input). The 110 kV distribution grid connects an area to
        several extra-high-voltage substations; with only the nearest one, whole regions ended up on dead-end
        substations (e.g. Maximiliansau, one 220 kV line)."""
        parts = []
        for c in pd.unique(cluster):
            m = (cluster == c).values
            tree, site_buses = self.sites[c]
            kk = min(k, len(site_buses))
            d, i = tree.query(np.c_[x[m], y[m]], k=kk)
            d, i = d.reshape(-1, kk), i.reshape(-1, kk)
            inv = 1 / np.maximum(d, 1000.0)  # metres; within 1 km counts as on site
            share = inv / inv.sum(axis=1, keepdims=True)
            n_bus = np.array([len(v) for v in site_buses])[i.ravel()]  # a site's share split equally over its buses
            parts.append(pd.DataFrame({"cluster": c, "bus": [site_buses[j] for j in i.ravel()],
                                       "w": (share * w[m][:, None]).ravel() / n_bus,
                                       "point": np.repeat(np.flatnonzero(m), kk)}).explode("bus"))
        return pd.concat(parts, ignore_index=True).astype({"w": float})


def shares(df: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    """Rows (key..., bus, w) -> share of w per bus within key."""
    g = df.groupby(key + ["bus"])["w"].sum().reset_index()
    g["share"] = g["w"] / g.groupby(key)["w"].transform("sum")
    return g.drop(columns="w")


def bus_weights(placer: Placer, areas: gpd.GeoDataFrame, plants: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per category: rows cluster, bus, share (shares of a cluster sum to 1)."""
    out = {}
    # load: municipalities to their nearest substation within their cluster
    gem = load_population(False)
    w = pd.read_csv(GRID / "municipality_load_weights.csv", dtype={"AGS": str}).set_index("AGS")
    gem = gem[gem["AGS"].isin(w.index)].copy()
    pts = gem.representative_point().to_crs(CRS)
    gem["cluster"] = gpd.sjoin_nearest(gpd.GeoDataFrame(geometry=pts), areas[["cluster", "geometry"]])["cluster"]\
        .groupby(level=0).first()
    gem["w"] = gem["AGS"].map(w["load_weight"])
    out["load"] = shares(placer.spread(gem["cluster"], pts.x.values, pts.y.values, gem["w"].values), ["cluster"])
    load = out["load"]

    # renewables: MaStR units with coordinates or a municipality; the rest follows load
    units, _ = place_units(areas)
    units = units[units["cluster"].notna()]
    mun = load_municipalities(False)
    mun_xy = mun.set_index("AGS").representative_point().to_crs(CRS)
    mun_xy = mun_xy[~mun_xy.index.duplicated()]
    xy = gpd.GeoSeries(gpd.points_from_xy(units["Laengengrad"], units["Breitengrad"]), crs="EPSG:4326").to_crs(CRS)
    units["X"], units["Y"] = xy.x.values, xy.y.values
    by_mun = units["X"].isna() & units["Gemeindeschluessel"].isin(mun_xy.index)
    units.loc[by_mun, "X"] = units.loc[by_mun, "Gemeindeschluessel"].map(mun_xy.x).values
    units.loc[by_mun, "Y"] = units.loc[by_mun, "Gemeindeschluessel"].map(mun_xy.y).values
    for series, tech in RE_TECH.items():
        u = units[(units["technology"] == tech)]
        located = u[u["X"].notna()]
        located = placer.spread(located["cluster"], located["X"].values, located["Y"].values, located["MW"].values)
        rest = u[u["X"].isna()].groupby("cluster")["MW"].sum()  # postcode only: spread like load
        spread = load[load["cluster"].isin(rest.index)].assign(w=lambda d: d["share"] * d["cluster"].map(rest))
        out[series] = shares(pd.concat([located, spread[["cluster", "bus", "w"]]]), ["cluster"])
        print(f"{series}: {located['w'].sum() / 1e3:.1f} GW located, {rest.sum() / 1e3:.1f} GW by load")

    # offshore wind at its landing substation
    off = units[units["technology"] == "wind_offshore"].copy()
    conn = pd.read_csv(OFFSHORE)
    lxy = gpd.GeoSeries(gpd.points_from_xy(conn["lon"], conn["lat"]), crs="EPSG:4326").to_crs(CRS)
    conn["X"], conn["Y"] = lxy.x.values, lxy.y.values
    for _, c in conn.iterrows():
        hit = off["NameWindpark"].str.contains(c["park_pattern"], case=False, regex=False, na=False)
        off.loc[hit, "X"], off.loc[hit, "Y"] = c["X"], c["Y"]
    off["bus"] = placer.nearest(off["cluster"], off["X"].values, off["Y"].values)
    out["wind_offshore"] = shares(off.assign(w=off["MW"]), ["cluster"])

    # plants by postcode (our MaStR export has no combustion units, so no plant coordinates): the median location
    # of all located MaStR units with the same postcode, then the nearest substation of the plant's cluster;
    # unlocated (aggregated < 10 MW units) or unknown postcode: like load
    plz_xy = units[units["X"].notna()].groupby("Postleitzahl")[["X", "Y"]].median()
    p = plants[plants["role"].isin(["market", "grid_reserve"])].copy()
    p["type"] = p["type"].where(p["role"] == "market", "reserve")  # grid reserve: one category of its own
    p = p.join(plz_xy, on=p["plz"].astype("string").str.zfill(5))
    ok = p["X"].notna() & p["cluster"].notna()
    site = p.groupby(["plz", "cluster"])["p_nom_MW"].transform("sum") >= EHV_SITE_MW
    m = ok & site
    p.loc[m, "bus"] = placer.nearest(p.loc[m, "cluster"], p.loc[m, "X"].values, p.loc[m, "Y"].values, ehv=True)
    # since 2026-10-27: units with a known grid connection (MaStR connection point, plant_connections.py) sit on it
    if PLANT_CONNECTIONS.exists():
        conn = pd.read_csv(PLANT_CONNECTIONS).dropna(subset=["bus"]).set_index("mastr_id")["bus"]
        merged_bus = placer.b.set_index("bus_id")["bus"]
        hit = p["mastr_id"].isin(conn.index)
        p.loc[hit, "bus"] = p.loc[hit, "mastr_id"].map(conn).map(merged_bus).values
        ok, site = ok | hit, site | hit
        print(f"plants at their MaStR grid connection: {p.loc[hit, 'p_nom_MW'].sum() / 1e3:.1f} GW")
    print(f"plants: {p.loc[ok, 'p_nom_MW'].sum() / 1e3:.1f} GW by postcode location "
          f"({p.loc[ok & site, 'p_nom_MW'].sum() / 1e3:.1f} GW at sites >= {EHV_SITE_MW} MW on 380 kV), "
          f"{p.loc[~ok, 'p_nom_MW'].sum() / 1e3:.1f} GW by load (incl. aggregated < 10 MW units)")
    # one row per unit and substation (unit = row label in plants); unlocated units have no row
    big = p[ok & site].assign(w=lambda d: d["p_nom_MW"], unit=lambda d: d.index)[["unit", "cluster", "bus", "w"]]
    small = p[ok & ~site]
    small = placer.spread(small["cluster"], small["X"].values, small["Y"].values, small["p_nom_MW"].values)\
        .assign(unit=lambda d: p[ok & ~site].index[d["point"]])
    rows = pd.concat([big, small[["unit", "cluster", "bus", "w"]]], ignore_index=True)
    rows["type"] = rows["unit"].map(p["type"])
    out["unit_rows"] = rows  # used by n1_redispatch.py (each block on its own units' substations)
    for typ in sorted(p["type"].unique()):
        located = rows[rows["type"] == typ]
        out[f"plant_{typ}"] = shares(located, ["cluster"]) if len(located) else load.iloc[:0]

    # pumped storage by MaStR coordinates
    con = sqlite3.connect(DB)
    st = pd.read_sql("select coalesce(NettonennleistungDeutschland, Nettonennleistung) as kW, Laengengrad, Breitengrad, "
                     "Inbetriebnahmedatum, DatumEndgueltigeStilllegung from storage_extended "
                     "where Technologie = 'Pumpspeicher' and Laengengrad is not null", con)
    start = pd.to_datetime(st["Inbetriebnahmedatum"], errors="coerce")
    end = pd.to_datetime(st["DatumEndgueltigeStilllegung"], errors="coerce")
    st = st[(start <= pd.Timestamp(REF_DATE)) & (end.isna() | (end > pd.Timestamp(REF_DATE)))]
    sxy = gpd.GeoDataFrame(st, geometry=gpd.points_from_xy(st["Laengengrad"], st["Breitengrad"]), crs="EPSG:4326")\
        .to_crs(CRS)
    st["cluster"] = gpd.sjoin_nearest(sxy, areas[["cluster", "geometry"]])["cluster"].groupby(level=0).first()
    st["bus"] = placer.nearest(st["cluster"], sxy.geometry.x.values, sxy.geometry.y.values)
    out["pumped_storage"] = shares(st.assign(w=st["kW"]), ["cluster"])
    return out


def to_matrix(w: pd.DataFrame, fallback: pd.DataFrame, clusters: list[str], bus_list: list[str]) -> np.ndarray:
    """Cluster × bus share matrix; clusters without own weights use the fallback (load)."""
    have = set(w["cluster"])
    w = pd.concat([w, fallback[~fallback["cluster"].isin(have)]])
    m = np.zeros((len(clusters), len(bus_list)))
    ci, bi = {c: i for i, c in enumerate(clusters)}, {b: i for i, b in enumerate(bus_list)}
    np.add.at(m, (w["cluster"].map(ci).values, w["bus"].map(bi).values), w["share"].values)
    return m


def interconnector_buses(b: pd.DataFrame, merged: dict, bus_list: list[str]) -> pd.DataFrame:
    """The interconnectors (interconnectors_DE.csv) with the model bus that takes their flow ("bus": the German
    substation after merging; DC converters, which are no AC substations, on the nearest AC substation of the same
    node) and their share of the country's measured flow ("share", by capacity). Used by injections() and the
    dashboard (dashboard_data.py), so both place the flows the same way."""
    bi = set(bus_list)
    ic = pd.read_csv(GRID / "interconnectors_DE.csv")
    ic["bus"] = ic["de_bus"].map(lambda x: merged.get(x, x))
    if not ic["bus"].isin(bi).all():
        bb = b.set_index("bus_id")
        for i in ic.index[~ic["bus"].isin(bi)]:
            cand = b[b["node"] == ic.at[i, "node"]]
            ref = bb.loc[ic.at[i, "de_bus"]] if ic.at[i, "de_bus"] in bb.index else cand.iloc[0]
            ic.at[i, "bus"] = cand.iloc[np.argmin(np.hypot(cand["x"] - ref["x"], cand["y"] - ref["y"]))]["bus_id"]
    ic["share"] = ic["capacity_MW"] / ic.groupby("country")["capacity_MW"].transform("sum")
    # cluster of the line's German end (interconnectors_clusters.csv, same ids) and the neighbour price zone it belongs
    # to (DK1 / DK2 by AC / DC, as network.neighbour_zones): for the zone runs' dynamic split (zonal_uc.py)
    cl = pd.read_csv(GRID / "interconnectors_clusters.csv").set_index("id")["cluster"]
    ic["cluster"] = ic["id"].map(cl)
    ic["nb_zone"] = [NB_ZONE_OF.get((c, k), c) for c, k in zip(ic["country"], ic["kind"])]
    return ic


def zone_flow_placement(ic: pd.DataFrame, zone_flows: pd.DataFrame, zone_of: pd.Series) -> pd.DataFrame:
    """Dynamic zone split (zonal_uc.py, 2026-11-10): the market's exchange per neighbour price zone and German zone
    (columns "<neighbour zone>|<German zone>", MW, + = import) placed on the cross-border lines of that pair, by their
    capacity share within the pair. Returns MW per hour × interconnector (columns = ic.index); interconnectors of
    countries without a zone flow get 0 (they keep their own placement)."""
    # zone_of per model bus (zones per substation, since 2026-11-23) or per cluster (one zone per cluster, before)
    key = next(k for k in ("bus", "de_bus", "cluster") if k in ic and ic[k].isin(pd.Index(zone_of.index)).all())
    ic = ic.assign(zone=ic[key].map(zone_of))
    assert ic["zone"].notna().all(), f"an interconnector {key} without a zone"
    pair = ic["nb_zone"] + "|" + ic["zone"]
    out = pd.DataFrame(0.0, index=zone_flows.index, columns=ic.index)
    for col in zone_flows.columns:
        rows = ic.index[pair == col]
        assert len(rows), f"zone flow {col}: no interconnector of that pair"
        w = ic.loc[rows, "capacity_MW"] / ic.loc[rows, "capacity_MW"].sum()
        out[rows] = np.outer(zone_flows[col].values, w.values)
    return out


def injections(weights, bus_list, b, merged, flows: pd.DataFrame | None = None,
               zone_flows: pd.DataFrame | None = None, zone_of: pd.Series | None = None,
               flows_zone: pd.DataFrame | None = None
               ) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Hourly net injection per substation [MW]: the fixed part (− load, renewables and pumped storage at their actual
    feed-in, cross-border flows) and the market dispatch of the conventional plants. flows: exchange per country
    [MW, + = import] that replaces the measured flow of these countries (neighbour price curves, 2026-11-08), placed
    on the same substations with the same capacity shares; the balance check runs on the measured flows first.
    zone_flows (+ zone_of, cluster -> German zone): zone runs with the dynamic split (zonal_uc.py, 2026-11-10), the
    exchange per neighbour price zone and German zone, placed on that pair's substations (zone_flow_placement); it
    replaces the country placement of flows for these countries and must add up to them."""
    series, _, _ = read_inputs("clusters")
    clusters = sorted(series["load"].columns)
    load_w = weights["load"]
    p = -series["load"][clusters].values @ to_matrix(load_w, load_w, clusters, bus_list)
    for s in FIXED:
        if s in series:
            x = series[s].reindex(columns=clusters, fill_value=0).values
            p += x @ to_matrix(weights[s], load_w, clusters, bus_list)
    disp = pd.read_csv(GRID / "market_run_dispatch_2025_clusters.csv", parse_dates=["time_utc"])
    p_disp = np.zeros_like(p)
    for typ, g in disp.groupby("type"):
        x = g.pivot_table(index="time_utc", columns="node", values="MW").reindex(columns=clusters, fill_value=0)
        p_disp += x.values @ to_matrix(weights.get(f"plant_{typ}", load_w.iloc[:0]), load_w, clusters, bus_list)

    # cross-border flows at the interconnectors' German substations, residual by load within the TSO node
    bi = {bus: i for i, bus in enumerate(bus_list)}
    measured = pd.read_csv(GRID / "border_flows_country_hourly_2025.csv", index_col="time", parse_dates=["time"])
    ic = interconnector_buses(b, merged, bus_list)
    # per neighbour price zone (2026-11-23, Lukas: DK1 and DK2 as two countries): each zone's measured flow on its own
    # ties by capacity share within the zone; for every country with one zone this is the same as per country
    ic["zone_share"] = ic["capacity_MW"] / ic.groupby("nb_zone")["capacity_MW"].transform("sum")
    mz = measured_by_zone(series.index)
    meas_ic = {i: (mz[r["nb_zone"]].values * r["zone_share"] if r["nb_zone"] in mz else
                   measured[r["country"]].reindex(series.index).values * r["share"]) for i, r in ic.iterrows()}
    for i, r in ic.iterrows():
        p[:, bi[r["bus"]]] += meas_ic[i]
    res = pd.read_csv(GRID / "border_flows_nodes_hourly_2025.csv", parse_dates=["time"])
    res = res.pivot_table(index="time", columns="node", values="residual_MW")
    node_of = b.assign(bus=b["bus_id"].map(lambda x: merged.get(x, x))).groupby("bus")["node"].first()
    cl_load = series["load"].sum()  # load share of each bus within its TSO node
    lw = load_w.assign(node=load_w["bus"].map(node_of), w=load_w["share"] * load_w["cluster"].map(cl_load))
    lw["share"] = lw["w"] / lw.groupby("node")["w"].transform("sum")
    for node, g in lw.groupby("node"):
        cols = g["bus"].map(bi).values
        p[:, cols] += res[node].values[:, None] * g["share"].values[None, :]
    gap = (p + p_disp).sum(axis=1)
    print(f"balance check: |sum of injections| mean {np.abs(gap).mean():.1f} MW, max {np.abs(gap).max():.1f} MW")
    assert np.abs(gap).max() < 50, "injections do not balance"
    if flows is not None:  # the market's exchange instead of the measured flow (p_disp then no longer balances it)
        delta = flows.reindex(series.index) - measured[flows.columns].reindex(series.index)
        assert delta.notna().all().all(), "exchange missing for some hours"
        dyn = set()
        if zone_flows is not None:
            zf = zone_flows.reindex(series.index)
            assert zf.notna().all().all(), "zone exchange missing for some hours"
            dyn = set(ic.loc[ic["nb_zone"].isin({c.split("|")[0] for c in zf.columns}), "country"])
            for c in dyn:  # the zone pairs of a country add up to the country's exchange
                cols = [col for col in zf.columns if col.split("|")[0] in set(ic.loc[ic["country"] == c, "nb_zone"])]
                assert np.allclose(zf[cols].sum(axis=1), flows[c].reindex(series.index), atol=1.0), \
                    f"{c}: zone exchange does not add up to the country exchange"
            placed = zone_flow_placement(ic, zf, zone_of)
            for i, r in ic[ic["country"].isin(dyn)].iterrows():
                p[:, bi[r["bus"]]] += placed[i].values - meas_ic[i]
        if flows_zone is not None:  # one zone: the market's exchange per neighbour price zone on that zone's ties
            fz = flows_zone.reindex(series.index)
            assert fz.notna().all().all(), "exchange per neighbour zone missing for some hours"
        multi = set(ic.groupby("country")["nb_zone"].nunique().loc[lambda s: s > 1].index)  # DK
        for i, r in ic[ic["country"].isin(flows.columns) & ~ic["country"].isin(dyn)].iterrows():
            if flows_zone is not None and r["nb_zone"] in fz:
                p[:, bi[r["bus"]]] += fz[r["nb_zone"]].values * r["zone_share"] - meas_ic[i]
            else:
                assert r["country"] not in multi, f"{r['country']}: exchange per zone needed (flows_zone)"
                p[:, bi[r["bus"]]] += delta[r["country"]].values * r["share"]
    return p, p_disp, series.index


def main() -> None:
    pd.set_option("display.width", 250)
    b = buses()
    branches, connected, merged = grid(b)
    bus_list = connected  # the first one is the slack
    placer = Placer(b, connected, merged)
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)
    plants = pd.read_csv(GRID / "plants_clusters_2025.csv", dtype={"plz": str})
    weights = bus_weights(placer, areas, plants)
    p_fixed, p_disp, times = injections(weights, bus_list, b, merged)
    p = p_fixed + p_disp

    h = ptdf(branches, bus_list)
    flow = p @ h.T  # hours × branches
    flow -= np.outer(p.sum(axis=1), h[:, 0])  # slack column is 0: imbalance is absorbed at the slack
    limit = MARGIN * branches["s_nom"].values
    loading = np.abs(flow) / limit
    cl = b.set_index("bus_id")["cluster"]
    res = branches[["line_id", "kind", "bus0", "bus1", "voltage", "s_nom", "length"]].copy()
    res["cluster0"], res["cluster1"] = res["bus0"].map(cl), res["bus1"].map(cl)
    res["overload_h_70"] = (loading > 1).sum(axis=0)
    res["overload_h_100"] = (loading > 1 / MARGIN).sum(axis=0)
    res["max_loading_70"] = loading.max(axis=0).round(3)
    res["mean_abs_flow_MW"] = np.abs(flow).mean(axis=0).round(1)
    res.to_csv(GRID / "full_grid_lines_2025.csv", index=False)
    lines_only = res[res["kind"] == "line"]
    print(f"\nreal lines overloaded (> 70 % of rating) in at least 100 h: {(lines_only['overload_h_70'] >= 100).sum()} "
          f"of {len(lines_only)}; inside one cluster: "
          f"{((lines_only['overload_h_70'] >= 100) & (lines_only['cluster0'] == lines_only['cluster1'])).sum()}")
    print(res.sort_values("overload_h_70", ascending=False).head(25)[
        ["line_id", "voltage", "s_nom", "cluster0", "cluster1", "overload_h_70", "overload_h_100", "max_loading_70"]]
        .to_string(index=False))

    # BNetzA elements: hours in which any line on the path between consecutive substations is overloaded
    elements = read_elements()
    subs = locate(b)
    subs["bus"] = subs["bus_id"].map(lambda x: merged.get(x, x))
    g = nx.Graph()
    for i, r in branches.iterrows():
        g.add_edge(r["bus0"], r["bus1"], idx=i, weight=max(r["length"], 1.0))
    rows = []
    for _, e in elements.iterrows():
        chain = [s.strip() for s in e["substations"].replace(";", ">").split(">")]
        if pd.notna(e["abroad"]) or len(chain) == 1:
            rows.append({"element": e["element"], "bnetza_h_2023": e["total_h"], "full_grid_overload_h": np.nan,
                         "max_loading_70": np.nan, "verdict": "cross-border (not modelled)"})
            continue
        idx = []
        for a, c in zip(chain, chain[1:]):
            path = nx.shortest_path(g, subs.at[a, "bus"], subs.at[c, "bus"], weight="weight")
            idx += [g.edges[u, v]["idx"] for u, v in zip(path, path[1:])]
        over = (loading[:, idx] > 1).any(axis=1).sum()
        verdict = ("congested on the full grid" if over >= 100 else
                   "rarely (< 100 h)" if over > 0 else "not congested on the full grid")
        rows.append({"element": e["element"], "bnetza_h_2023": e["total_h"], "full_grid_overload_h": int(over),
                     "max_loading_70": round(float(loading[:, idx].max()), 2), "verdict": verdict})
    cmp = pd.DataFrame(rows).sort_values("bnetza_h_2023", ascending=False)
    old = pd.read_csv(GRID / "bottleneck_check_2023_vs_model.csv").set_index("element")
    cmp["cluster_model_h"] = cmp["element"].map(old["model_market_overload_h"])
    cmp.to_csv(GRID / "full_grid_vs_bnetza_2023.csv", index=False)
    print("\n" + cmp.to_string(index=False))
    print("\nBNetzA hours by verdict (full grid):")
    print(cmp.groupby("verdict")["bnetza_h_2023"].agg(["size", "sum"]).assign(
        share=lambda d: (d["sum"] / d["sum"].sum() * 100).round(0)).to_string())
    plot(res, branches, elements, subs, cmp, areas)


def plot(res, branches, elements, subs, cmp, areas) -> None:
    geom = gpd.GeoSeries(branches["geometry"].map(wkt.loads).values, crs="EPSG:4326").to_crs(CRS)
    lines = gpd.GeoDataFrame(res.reset_index(drop=True), geometry=geom.values, crs=CRS)
    lines = lines[lines["kind"] == "line"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 9.2))
    for ax in axes:
        background(ax, areas)
    ax = axes[0]
    lines[lines["overload_h_70"] < 1].plot(ax=ax, color=GREY, linewidth=0.6)
    for k in range(len(RAMP)):
        part = lines[lines["overload_h_70"].map(klass) == k]
        if len(part):
            part.plot(ax=ax, color=RAMP[k], linewidth=WIDTHS[k], capstyle="round")
    ax.set_title("Model dispatch 2025 on the full grid (781 substations):\nhours above 70 % of rating, per real line",
                 loc="left", fontsize=10.5, color=INK)
    n_over = int((lines["overload_h_70"] >= 100).sum())
    ax.text(0.0, -0.005, f"{n_over} of {len(lines)} real lines above the limit in ≥ 100 h", transform=ax.transAxes,
            va="top", fontsize=7.2, color=INK)
    draw_bnetza(axes[1], elements, subs, cmp.set_index("element")["verdict"].astype(str))
    legend(fig, "real line, never above limit")
    fig.text(0.01, -0.03,
             "Left: the one-zone market dispatch 2025 of the 34-cluster model, shared out over the real substations "
             "(load by municipality, renewables by MaStR location, plants by postcode, cross-border flows "
             "at the interconnectors),\nDC power flow on all 1,019 real lines; no redispatch. Right: BNetzA elements drawn as "
             "straight segments between their substations. Sources: Bundesnetzagentur Q1–Q4 2023; PyPSA-Eur OSM network v0.7 "
             "(ODbL); MaStR; BKG VG250 (dl-de/by-2-0); own model.", fontsize=7, color=MUTED, va="top")
    for ext in ("pdf",):
        fig.savefig(FIG / f"grid_full_network_vs_bnetza.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

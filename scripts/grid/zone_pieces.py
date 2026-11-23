"""Grid model, zones per substation (option C, Lukas 2026-11-23): clusters cut by a zone border are split into pieces.

Every substation has its own zone (zone_configs.csv, city_zones.py). A cluster whose substations lie in several zones
of a configuration becomes one piece per zone, named "<cluster>|<zone>" (e.g. "Amprion_3|North-West"); clusters in
one zone keep their name. The pieces exist only in the zone runs of that configuration; the one-zone model and every
uncut cluster are unchanged.

A cluster's inputs are divided over its pieces with the substation weights the redispatch already uses to place the
cluster values on the substations (full_grid_flows.bus_weights; decided by Lukas 2026-11-23), with the same rule as
full_grid_flows.injections / to_matrix: a series uses its own weights (load by municipality, wind / solar / biomass /
hydro by MaStR unit, offshore wind at its landing substation, ...) and the load weights where it has none. A piece's
share of a series = the sum of the weights of the cluster's substations in that zone. Each plant (EWI unit) goes to
the zone of its substations (unit_rows); a unit spread over substations of two zones is split by their weights; a unit
in a cluster without a position is split like load. The hourly wind / solar shape of a cluster is the same in all its
pieces (ERA5 per cluster); only the amounts differ.

The market (zonal_uc.py, via network.read_inputs(zones=...)) reads the shares from the files below; the redispatch
(n1_redispatch.py --zones) builds the same pieces from its own bus_weights and checks that the shares are identical,
so market and redispatch divide every cluster in the same way.

Outputs (per zone configuration):
- data/processed/grid/zone_piece_shares.csv   config, key, cluster, piece, share (key = weights key: load,
  wind_onshore, ..., plant_<type>; shares of a cluster sum to 1 per key)
- data/processed/grid/zone_piece_units.csv    config, unit, piece, share (plant row of plants_clusters_2025.csv)
Run:  .venv/bin/python scripts/grid/zone_pieces.py   (~2 min, needs MaStR, after city_zones.py)
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from network import GRID  # noqa: E402

SEP = "|"
SHARES = GRID / "zone_piece_shares.csv"
UNITS = GRID / "zone_piece_units.csv"
ZONE_CONFIGS = GRID / "zone_configs.csv"


def configs() -> list[str]:
    """The zone configurations (every column of zone_configs.csv except the one-zone status quo)."""
    cols = pd.read_csv(ZONE_CONFIGS, nrows=0).columns
    return [c for c in cols if c.startswith("z") and c != "z1"]


def cluster_of(names) -> pd.Index:
    """Cluster of a piece or cluster name ("Amprion_3|North-West" -> "Amprion_3")."""
    return pd.Index(names).str.split(SEP, regex=False).str[0]


def bus_piece(config: str) -> pd.Series:
    """Substation (bus_id) -> piece: its cluster, or "<cluster>|<zone>" where the cluster is cut by a zone border."""
    z = pd.read_csv(ZONE_CONFIGS)[["bus_id", "cluster", config]]
    cut = z.groupby("cluster")[config].transform("nunique") > 1
    return pd.Series(np.where(cut, z["cluster"] + SEP + z[config], z["cluster"]), index=z["bus_id"])


def piece_zone(config: str) -> pd.Series:
    """Piece (or uncut cluster) -> zone."""
    z = pd.read_csv(ZONE_CONFIGS)
    return pd.Series(z[config].values, index=bus_piece(config).loc[z["bus_id"]].values).groupby(level=0).first()


def cut_clusters(config: str) -> list[str]:
    z = pd.read_csv(ZONE_CONFIGS)
    n = z.groupby("cluster")[config].nunique()
    return sorted(n.index[n > 1])


def merged_zone(config: str, merged: dict, buses) -> pd.Series:
    """Model bus (after full_grid_flows.grid merges substations) -> zone; substations merged into one bus must lie in
    the same zone."""
    z = pd.read_csv(ZONE_CONFIGS).set_index("bus_id")[config]
    rep = pd.Series({b: merged.get(b, b) for b in z.index})
    by_bus = z.groupby(rep.values).agg(lambda s: sorted(set(s)))
    bad = by_bus[by_bus.str.len() > 1]
    assert bad.empty, f"{config}: merged substations in different zones: {bad.to_dict()}"
    return by_bus.str[0].reindex(list(buses))


def row_piece(clusters, zones, config: str) -> np.ndarray:
    """Piece of a weights row: its own cluster, with the zone of its substation where the cluster is cut. A row on a
    substation of another cluster (only GKM Mannheim's reserve blocks: cluster Amprion_9, connected to TransnetBW)
    takes that substation's zone if its cluster has a piece there, else the cluster's largest piece."""
    bp = bus_piece(config)
    cut = set(cut_clusters(config))
    pieces = set(bp.values)
    largest = bp[bp.str.contains(SEP, regex=False)].value_counts()
    largest = {c: largest[largest.index.str.startswith(c + SEP)].idxmax() for c in cut}
    out = []
    for c, z in zip(clusters, zones):
        if c not in cut:
            out.append(c)
        else:
            p = f"{c}{SEP}{z}"
            out.append(p if p in pieces else largest[c])
    return np.array(out, dtype=object)


def piece_weights(weights: dict, config: str, merged: dict) -> dict:
    """bus_weights (rows cluster, bus, share; unit_rows: unit, cluster, bus, w) per piece instead of per cluster:
    the cluster column becomes the piece of the bus, shares are renormalised within the piece, and a unit spread over
    two pieces becomes one unit part per piece ("<unit>|<zone>"; units in one piece keep their label)."""
    load = weights["load"]
    buses = pd.unique(pd.concat([w["bus"] for w in weights.values()]))
    mz = merged_zone(config, merged, buses)
    out = {}
    for key, w in weights.items():
        w = w.copy()
        if key == "unit_rows":
            w["cluster"] = row_piece(w["cluster"], w["bus"].map(mz), config)
            parts = w.groupby("unit")["cluster"].transform("nunique")
            zone = w["cluster"].str.split(SEP, regex=False).str[1]
            w["unit"] = np.where(parts > 1, w["unit"].astype(str) + SEP + zone, w["unit"].astype(str))
            out[key] = w
            continue
        w["cluster"] = row_piece(w["cluster"], w["bus"].map(mz), config)
        w["share"] = w["share"] / w.groupby("cluster")["share"].transform("sum")
        out[key] = w[w["share"] > 0].reset_index(drop=True)
    out["load"] = out["load"] if "load" in out else load
    return out


def shares_from_weights(weights: dict, config: str, merged: dict, keys) -> pd.DataFrame:
    """Per key and cluster: each piece's share, with the fallback rule of full_grid_flows.to_matrix (a cluster
    without own weights for a key uses the load weights)."""
    buses = pd.unique(pd.concat([w["bus"] for k, w in weights.items() if k != "unit_rows"]))
    mz = merged_zone(config, merged, buses)
    load = weights["load"]
    rows = []
    for key in keys:
        w = weights[key]
        have = set(w["cluster"])
        w = pd.concat([w, load[~load["cluster"].isin(have)]])
        g = w.assign(piece=row_piece(w["cluster"], w["bus"].map(mz), config))\
            .groupby(["cluster", "piece"])["share"].sum().reset_index()
        rows.append(g.assign(config=config, key=key))
    t = pd.concat(rows, ignore_index=True)[["config", "key", "cluster", "piece", "share"]]
    assert np.allclose(t.groupby(["key", "cluster"])["share"].sum(), 1.0, atol=1e-9), "piece shares do not sum to 1"
    return t


def unit_shares(weights: dict, plants: pd.DataFrame, config: str, merged: dict) -> pd.DataFrame:
    """Per plant row: its piece(s) and share. Units with substation rows follow them; units located in a cluster
    without rows are split like load; unlocated units (spread over all clusters by load) are not listed."""
    rows = weights["unit_rows"]
    mz = merged_zone(config, merged, pd.unique(rows["bus"]))
    r = rows.assign(piece=row_piece(rows["cluster"], rows["bus"].map(mz), config)).groupby(["unit", "piece"])["w"].sum().reset_index()
    r["share"] = r["w"] / r.groupby("unit")["w"].transform("sum")
    out = [r[["unit", "piece", "share"]]]
    load = shares_from_weights(weights, config, merged, ["load"])
    located = plants[(plants["cluster"].notna()) & (plants["cluster"] != "unlocated")]
    nobus = located[~located.index.isin(rows["unit"])]
    for i, u in nobus.iterrows():
        ls = load[load["cluster"] == u["cluster"]]
        out.append(pd.DataFrame({"unit": i, "piece": ls["piece"].values, "share": ls["share"].values}))
    t = pd.concat(out, ignore_index=True).assign(config=config)
    return t[["config", "unit", "piece", "share"]]


def split_series(series: pd.DataFrame, config: str, shares: pd.DataFrame | None = None) -> pd.DataFrame:
    """Cluster series (columns series, node) -> piece series: a cut cluster's column × each piece's share of the
    matching key (the series itself if it has weights, else load). Uncut clusters keep their column."""
    sh = pd.read_csv(SHARES) if shares is None else shares
    sh = sh[sh["config"] == config]
    keys = set(sh["key"])
    cut = set(cut_clusters(config))
    cols, data = [], []
    for s, node in series.columns:
        if node not in cut:
            cols.append((s, node))
            data.append(series[(s, node)].values)
            continue
        g = sh[(sh["key"] == (s if s in keys else "load")) & (sh["cluster"] == node)]
        for p, f in zip(g["piece"], g["share"]):
            if f > 0:
                cols.append((s, p))
                data.append(series[(s, node)].values * f)
    out = pd.DataFrame(np.column_stack(data), index=series.index,
                       columns=pd.MultiIndex.from_tuples(cols, names=series.columns.names))
    return out


def split_plants(plants: pd.DataFrame, config: str, units: pd.DataFrame | None = None) -> pd.DataFrame:
    """Plant rows -> rows per piece: units in a cut cluster get node = their piece; a unit in two pieces becomes one
    row per piece with its capacity times the share, labelled "<row>|<zone>" (the same labels as piece_weights gives
    the unit rows). The index becomes a string label."""
    u = pd.read_csv(UNITS) if units is None else units
    u = u[u["config"] == config]
    cut = set(cut_clusters(config))
    p = plants.copy()
    p.index = p.index.astype(str)
    out = [p[~p["node"].isin(cut)]]
    inside = p[p["node"].isin(cut)]
    u = u.assign(unit=u["unit"].astype(str))
    for i, row in inside.iterrows():
        g = u[u["unit"] == i]
        assert len(g), f"{config}: plant {i} in a cut cluster without a piece"
        if len(g) == 1:
            out.append(row.to_frame().T.assign(node=g["piece"].iloc[0]))
            continue
        for p_, f in zip(g["piece"], g["share"]):
            out.append(row.to_frame().T.assign(node=p_, p_nom_MW=row["p_nom_MW"] * f)
                       .rename(index={i: i + SEP + p_.split(SEP, 1)[1]}))
    res = pd.concat(out)
    res = res.astype(plants.dtypes.to_dict())
    assert np.isclose(res["p_nom_MW"].sum(), plants["p_nom_MW"].sum()), "plant capacity not kept"
    return res


def interconnectors(config: str | None = None) -> pd.DataFrame:
    """interconnectors_clusters.csv; with a zone configuration the column "cluster" is the piece of the line's German
    substation (de_bus), so imports and neighbour links attach to the right side of a cut cluster."""
    ic = pd.read_csv(GRID / "interconnectors_clusters.csv")
    if config is not None:
        bp = bus_piece(config)
        assert ic["de_bus"].isin(bp.index).all(), "interconnector substation without a zone"
        ic["cluster"] = ic["de_bus"].map(bp).values
    return ic


def split_borders(borders: pd.DataFrame, config: str, load: pd.DataFrame) -> pd.DataFrame:
    """Equivalent lines between clusters -> between pieces: a cut cluster's lines end at its piece with the most load,
    and its pieces are joined by unlimited lines (inside a cluster there is no line limit; the zone market has no
    line limits at all, the zones act through the net positions and the flow-based rows)."""
    cut = cut_clusters(config)
    biggest = {c: load.sum()[[p for p in load.columns if p.startswith(c + SEP)]].idxmax() for c in cut}
    b = borders.copy()
    b["from"] = b["from"].map(lambda c: biggest.get(c, c))
    b["to"] = b["to"].map(lambda c: biggest.get(c, c))
    extra = [{"from": biggest[c], "to": p, "lines": 0, "circuits": 0, "s_nom_MVA": 1e6, "x_ohm": 0.01}
             for c in cut for p in load.columns if p.startswith(c + SEP) and p != biggest[c]]
    return pd.concat([b, pd.DataFrame(extra)], ignore_index=True)


def main() -> None:
    from border_capacities import CRS
    from check_bottlenecks import buses
    from full_grid_flows import Placer, bus_weights, grid

    b = buses()
    _, bus_list, merged = grid(b)
    placer = Placer(b, bus_list, merged)
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)
    plants = pd.read_csv(GRID / "plants_clusters_2025.csv", dtype={"plz": str})
    weights = bus_weights(placer, areas, plants)
    keys = [k for k in weights if k != "unit_rows"]
    sh, un = [], []
    for c in configs():
        cut = cut_clusters(c)
        s = shares_from_weights(weights, c, merged, keys)
        sh.append(s[s["cluster"].isin(cut)])
        un.append(unit_shares(weights, plants, c, merged).query("piece.str.contains('|', regex=False)"))
        print(f"{c:10s} cut clusters {len(cut):2d}: {', '.join(cut)}")
    pd.concat(sh).to_csv(SHARES, index=False)
    pd.concat(un).to_csv(UNITS, index=False)
    print(f"written {SHARES.name}, {UNITS.name}")


if __name__ == "__main__":
    main()

"""Zones per substation (option C, Lukas 2026-11-23): zone table from the ENTSO-E maps / TSO rules, zone pieces of the
clusters cut by a zone border (zone_pieces.py), and that splitting the inputs keeps every total."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import read

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "grid"))
ENTSOE = ["z2", "z3_entsoe", "z4_entsoe", "z5_entsoe"]
ZONES = {"z2": {"North", "South"}, "z3_entsoe": {"North-West", "East", "South"},
         "z3_tso": {"North", "West", "South"}, "z4_entsoe": {"North-West", "West", "East", "South"},
         "z4_tso": {"North-West", "West", "East", "South"},
         "z5_entsoe": {"North-West", "West", "East", "South", "Schleswig-Holstein"}}


@pytest.fixture(scope="module")
def zc():
    return read("zone_configs.csv")


def test_every_substation_has_a_zone(zc):
    assert len(zc) == 781
    for c, zones in ZONES.items():
        assert zc[c].notna().all(), c
        assert set(zc[c]) == zones, c


def test_map_reading_and_correction(zc):
    """DE2 / DE5 as read from the maps; DE3 / DE4 = ENTSO-E's fallbacks ID 12 / 13 (Lukas 2026-12-15): the map of
    configuration 3 with every Amprion substation in South, and DE5 with Schleswig-Holstein back in East."""
    m = read("zone_map_reading.csv")
    assert set(m["config"]) == set(ENTSOE)
    z = zc.set_index("bus_id")
    mp = {c: m[m["config"] == c].set_index("bus_id")["zone"].reindex(z.index) for c in ENTSOE}
    for c in ("z2", "z5_entsoe"):
        assert (z[c] == mp[c]).all(), c
    amprion = z["node"] == "Amprion"
    assert (z.loc[amprion, "z3_entsoe"] == "South").all()
    assert (z.loc[~amprion, "z3_entsoe"] == mp["z3_entsoe"][~amprion]).all()
    assert (mp["z3_entsoe"][amprion] == "North-West").sum() == 171  # moved to South (BZR 2025 Figure 63, ID 12)
    assert (z["z4_entsoe"] == z["z5_entsoe"].replace({"Schleswig-Holstein": "East"})).all()
    fix = m[(m["config"] == "z4_entsoe") & (m["bus_id"] == "way/4826893-220")]  # reading of the configuration-4 map
    assert fix["corrected"].item() and fix["zone"].item() == "South"  # north of Frankfurt (Lukas 2026-11-23)


def test_tso_split_rules(zc):
    """3 / 4 TSO: Amprion's substations in Bavaria / Baden-Württemberg in the South (no exclaves); Hamburg (50Hertz)
    East in 4 TSO (an exclave, Lukas 2026-11-23)."""
    amp_south = (zc["node"] == "Amprion") & zc["state"].isin(["Bayern", "Baden-Württemberg"])
    assert amp_south.sum() > 0
    for c in ("z3_tso", "z4_tso"):
        assert (zc.loc[amp_south, c] == "South").all(), c
    assert (zc.loc[zc["state"] == "Hamburg", "z4_tso"] == "East").all()
    assert (zc.loc[zc["state"] == "Hamburg", "z3_entsoe"] == "North-West").all()  # the DE3 map (fixed 2026-11-23)


def test_piece_shares():
    from zone_pieces import SEP, bus_piece, cut_clusters
    sh = read("zone_piece_shares.csv")
    for c, g in sh.groupby("config"):
        cut = set(cut_clusters(c))
        assert set(g["cluster"]) == cut, c
        assert np.allclose(g.groupby(["key", "cluster"])["share"].sum(), 1.0, atol=1e-9), c
        assert g["piece"].str.split(SEP, regex=False).str[0].eq(g["cluster"]).all(), c
        pieces = set(bus_piece(c))
        assert set(g["piece"]) <= pieces, c  # every piece has substations of its own


@pytest.mark.parametrize("config", ["z3_entsoe", "z5_entsoe"])
def test_split_keeps_totals(config):
    """Series per piece add up to the cluster series every hour; plant capacity is kept per cluster and type."""
    from network import read_inputs
    from zone_pieces import cluster_of
    s, p, _ = read_inputs()
    sp, pp, bp = read_inputs(zones=config)
    back = sp.T.groupby([sp.columns.get_level_values(0), cluster_of(sp.columns.get_level_values(1))]).sum().T
    assert np.allclose(back[s.columns].values, s.values, atol=1e-6)
    cap = p.groupby(["node", "type", "role"])["p_nom_MW"].sum()
    cap_p = pp.assign(node=cluster_of(pp["node"])).groupby(["node", "type", "role"])["p_nom_MW"].sum()
    assert np.allclose(cap_p.reindex(cap.index).values, cap.values)
    assert set(cluster_of(bp["from"])) | set(cluster_of(bp["to"])) <= set(s["load"].columns)


@pytest.mark.slow
@pytest.mark.slow
def test_redispatch_pieces_equal_market_pieces():
    """The redispatch builds the pieces from its own substation weights; they must equal the market's file."""
    db = Path(__file__).resolve().parents[1] / "data/raw/grid/mastr/data/sqlite/open-mastr.db"
    if not db.exists() or db.stat().st_size == 0:  # else sqlite creates an empty file
        pytest.skip("MaStR database packed (unpack open-mastr.db.zst, see README.md)")
    import geopandas as gpd
    from border_capacities import CRS
    from check_bottlenecks import buses
    from full_grid_flows import Placer, bus_weights, grid
    from network import GRID
    from zone_pieces import SHARES, configs, cut_clusters, piece_weights, shares_from_weights
    b = buses()
    _, bl, merged = grid(b)
    w = bus_weights(Placer(b, bl, merged), gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS),
                    pd.read_csv(GRID / "plants_clusters_2025.csv", dtype={"plz": str}))
    keys = [k for k in w if k != "unit_rows"]
    file = pd.read_csv(SHARES)
    for c in configs():
        mine = shares_from_weights(w, c, merged, keys)
        mine = mine[mine["cluster"].isin(cut_clusters(c))].sort_values(["key", "cluster", "piece"])
        theirs = file[file["config"] == c].sort_values(["key", "cluster", "piece"])
        assert np.allclose(mine["share"].values, theirs["share"].values, atol=1e-9), c
        pw = piece_weights(w, c, merged)
        for k in keys:
            assert np.allclose(pw[k].groupby("cluster")["share"].sum(), 1.0), (c, k)

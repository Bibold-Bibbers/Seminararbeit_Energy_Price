"""Tests for the 34-cluster grid (cluster_network.py, assign_clusters.py) and the runs on it (--level clusters).

Reference values as of 2026-10-26 (34 clusters: 30 proportional + 4 extra in TenneT North, 70 % line limits, curtailment cost 46 €/MWh, offshore at landing points, CHP floor gas + hard coal 24 h, monthly lignite availability, minimum stable output
lignite 40 % / hard coal 30 %); update together with
RESULTS.md when the clusters are deliberately rebuilt.
"""

import numpy as np
import pytest
from conftest import read

NODES = ["50Hertz", "TenneT_North", "TenneT_South", "Amprion", "TransnetBW"]
REFERENCE = {
    "clusters": {"50Hertz": 7, "TenneT_North": 8, "TenneT_South": 5, "Amprion": 11, "TransnetBW": 3},
    "cluster_pairs": 63,
    "redispatch_up_TWh": (11.44, 0.05),
    "curtail_TWh": (3.06, 0.05),
}


@pytest.fixture(scope="module")
def clusters():
    return read("clusters.csv")


@pytest.fixture(scope="module")
def cluster_lines():
    return read("border_capacities_clusters.csv")


def test_every_substation_in_one_cluster_of_its_node(buses, clusters):
    bc = read("buses_clusters.csv").set_index("bus_id")
    assert bc.index.is_unique and set(bc.index) == set(buses["bus_id"])
    assert (bc["cluster"].map(clusters.set_index("cluster")["node"]) == bc["node"]).all()


def test_cluster_counts(clusters):
    assert clusters.groupby("node").size().to_dict() == REFERENCE["clusters"]
    # no one-substation islands; the smallest are corridors: TenneT_North_1 = the Schleswig-Holstein west-coast line
    # (Niebüll/Klixbüll - Husum - Heide, 4 substations), TenneT_North_5 = Krümmel - Lüneburg - Uelzen area (3)
    assert clusters["substations"].min() >= 3


def test_network_connected(clusters, cluster_lines):
    parent = {c: c for c in clusters["cluster"]}

    def find(a):
        while parent[a] != a:
            a = parent[a]
        return a

    for a, b in zip(cluster_lines["from"], cluster_lines["to"]):
        parent[find(a)] = find(b)
    assert len({find(c) for c in parent}) == 1
    assert len(cluster_lines) == REFERENCE["cluster_pairs"]


def test_lines_between_nodes_match_5node_borders(cluster_lines, clusters, borders):
    node = clusters.set_index("cluster")["node"]
    between = cluster_lines[cluster_lines["from"].map(node) != cluster_lines["to"].map(node)]
    lines = read("border_lines_clusters.csv")
    lines = lines[(lines["kind"] == "line") & (lines["from"].map(node) != lines["to"].map(node))]
    assert abs(lines["s_nom"].sum() - borders["s_nom_MVA"].sum()) < 5
    assert len(between) > 0


def test_shares_sum_to_one():
    s = read("cluster_shares.csv")
    assert np.allclose(s.groupby(["node", "series"])["share"].sum(), 1)
    assert (s["share"] >= 0).all()


def test_re_capacity_matches_nodes(re_capacity):
    c = read("re_capacity_clusters_2025.csv").groupby(["technology", "node"])["MW"].sum().unstack()
    assert (c.reindex_like(re_capacity).fillna(0) - re_capacity).abs().max().max() < 1


def test_offshore_at_landing_points():
    """Offshore wind sits at the substation its connection lands at: HelWin1/2 and SylWin1 at Büttel (TenneT_North_3),
    BorWin/DolWin and the AC cables at the Ems/East Frisian coast (TenneT_North_4), Baltic 1/2 at Bentwisch, the rest at Lubmin."""
    c = read("re_capacity_clusters_2025.csv")
    off = c[c["technology"] == "wind_offshore"].set_index("cluster")["MW"]
    assert set(off.index) == {"TenneT_North_3", "TenneT_North_4", "50Hertz_1", "50Hertz_2"}
    assert abs(off["TenneT_North_3"] - 2135) < 5  # 9 parks on HelWin1, HelWin2, SylWin1
    assert abs(off["50Hertz_2"] - 351) < 5  # Baltic 1 + Baltic 2
    assert abs(off.sum() - 9215) < 5  # total unchanged


def test_plants_keep_their_node(clusters):
    p = read("plants_clusters_2025.csv")
    located = p[p["node"] != "unlocated"]
    assert (located["cluster"].map(clusters.set_index("cluster")["node"]) == located["node"]).all()
    assert abs(p.loc[p["role"] == "market", "p_nom_MW"].sum() / 1e3 - 57.76) < 0.01


def test_interconnectors_keep_their_node(clusters):
    ic = read("interconnectors_clusters.csv")
    assert (ic["cluster"].map(clusters.set_index("cluster")["node"]) == ic["node"]).all()


def test_market_price_same_as_nodes():
    """One bidding zone: the cluster network gave exactly the 5-node price until 2026-10-28 (except 3 hours with a
    tie at the margin, ≤ 0.6 €/MWh). Since then the cluster input adds the real renewable curtailment back
    (re_curtailment_ntp.py, 5.6 TWh), the 5-node prototype does not: more fixed supply may only lower the price."""
    a = read("market_run_hourly_2025.csv", index_col=0)["price_model"]
    b = read("market_run_hourly_2025_clusters.csv", index_col=0)["price_model"]
    assert (b - a).max() < 1  # never higher (ties at the margin aside)
    assert 0 < a.mean() - b.mean() < 3  # 2026-10-28: 89.2 -> 87.8 €/MWh


def test_redispatch_clusters():
    s = read("redispatch_summary_2025_clusters.csv", header=[0, 1], index_col=0)
    lines = read("redispatch_lines_2025_clusters.csv")
    assert (lines["redispatch_flow_MW"].abs() <= lines["limit_MW"] + 1).all()
    assert s.loc["Germany", ("TWh", "shed")] == 0
    assert s.loc["Germany", "EUR"].sum() >= 0
    for key, col in [("redispatch_up_TWh", "up"), ("curtail_TWh", "curtail")]:
        ref, tol = REFERENCE[key]
        assert abs(s.loc["Germany", ("TWh", col)] - ref) <= tol, (key, s.loc["Germany", ("TWh", col)])

"""Tests for the measured cross-border flows per TSO node (border_flows.py), which every market run uses
(network.node_imports: the residual per node and the country flows).

Reference values as of 2026-10-26; update together with RESULTS.md when the flows are deliberately rebuilt. The tests
of the 5-node redispatch run (step 3) were deleted with that run on 2026-12-01 (last commit with them: 75f9781b).
"""

import pytest
from conftest import read

REFERENCE = {
    "measured_import_TWh": (18.2, 0.1),
    "residual_TWh": (9.7, 0.1),
}


@pytest.fixture(scope="module")
def flows():
    return read("border_flows_nodes_hourly_2025.csv")


def test_border_flows_reference(flows):
    for key, col in [("measured_import_TWh", "import_MW"), ("residual_TWh", "residual_MW")]:
        ref, tol = REFERENCE[key]
        assert abs(flows[col].sum() / 1e6 - ref) <= tol, (key, flows[col].sum() / 1e6)


def test_border_flows_add_up_to_net_import(flows, smard_nodes):
    """Measured flows + residual summed over the nodes = SMARD load − generation, every hour."""
    total = flows.assign(x=flows["import_MW"] + flows["residual_MW"]).groupby("time")["x"].sum()
    s = smard_nodes.pivot_table(index="time", columns="series", values="MW", aggfunc="sum")
    net = s["load"] - s.drop(columns="load").sum(axis=1)
    assert (total.values - net.loc[total.index].values).__abs__().max() < 1

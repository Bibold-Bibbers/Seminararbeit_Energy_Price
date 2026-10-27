"""Tests for the redispatch run (step 3, redispatch.py) and the border flows it uses (border_flows.py).

Reference values as of 2026-10-26 (5-node prototype, 70 % line limits, curtailment cost 46 €/MWh, CHP floor gas
+ hard coal 24 h, monthly lignite availability); update together
with RESULTS.md when the run is deliberately changed.
"""

import pytest
from conftest import read

REFERENCE = {
    "up_TWh": (0.25, 0.02),
    "measured_import_TWh": (18.2, 0.1),
    "residual_TWh": (9.7, 0.1),
}


@pytest.fixture(scope="module")
def summary():
    return read("redispatch_summary_2025.csv", header=[0, 1], index_col=0)


@pytest.fixture(scope="module")
def lines():
    return read("redispatch_lines_2025.csv")


@pytest.fixture(scope="module")
def hourly():
    return read("redispatch_hourly_2025.csv")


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


def test_lines_within_limits(lines):
    assert (lines["redispatch_flow_MW"].abs() <= lines["limit_MW"] + 1).all()


def test_no_load_shedding(summary):
    assert summary.loc["Germany", ("TWh", "shed")] == 0


def test_redispatch_balanced_every_hour(hourly):
    """Load and imports are fixed, so every MW up is matched by a MW down or curtailed."""
    h = hourly.groupby("time_utc")[["up", "down", "grid_reserve", "curtail", "shed"]].sum()
    gap = h["up"] + h["grid_reserve"] + h["shed"] - h["down"] - h["curtail"]
    assert gap.abs().max() < 1


def test_redispatch_costs_money(summary):
    """The market dispatch is already the cheapest without grid limits, so redispatch cannot save money."""
    assert summary.loc["Germany", "EUR"].sum() >= 0


def test_no_redispatch_without_congestion(lines, hourly):
    """Hours in which no market flow exceeds a limit need no redispatch (the grid reserve is not used to save money)."""
    over = lines.assign(o=lines["market_flow_MW"].abs() > lines["limit_MW"] + 1).groupby("time_utc")["o"].any()
    h = hourly.groupby("time_utc")[["up", "grid_reserve", "curtail"]].sum().sum(axis=1)
    # the solver may swap blocks of identical cost (net cost ~0, within its optimality tolerance): at most 1 GWh
    # in total, e.g. 68 MW between two OCGT blocks at 118.1 €/MWh on 7 Feb 2025 (checked 2026-10-26)
    assert h[~over.loc[h.index]].sum() < 1000


def test_redispatch_reference(summary):
    ref, tol = REFERENCE["up_TWh"]
    value = summary.loc["Germany", ("TWh", "up")]
    assert abs(value - ref) <= tol, value

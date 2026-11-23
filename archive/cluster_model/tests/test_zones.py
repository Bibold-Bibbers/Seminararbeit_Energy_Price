"""Tests for step 5, the bidding-zone split (zones.py, compare_zones.py): exchange capacity, zonal market, nodal
benchmark and the comparison table.

Reference values as of 2026-10-27 (34 clusters, 106 critical real lines at 80 % of rating, zones = DE2 along the TSO
areas, flow-based capacity with minRAM 70 %, curtailment 46 €/MWh); update together with RESULTS.md when the step-5
runs are deliberately changed.
"""

import numpy as np
import pytest
from conftest import read

SQ, ZONAL, NODAL = "status quo (one zone)", "two zones (DE2)", "nodal (benchmark)"
REFERENCE = {  # (value, tolerance), 80 % of rating
    ("price_north_EUR_MWh", ZONAL): (85.98, 0.05),
    ("price_south_EUR_MWh", ZONAL): (91.76, 0.05),
    ("hours_split", ZONAL): (1245, 5),
    ("congestion_rent_mEUR", ZONAL): (546.3, 1.0),
    ("redispatch_up_TWh", ZONAL): (10.08, 0.05),
    ("total_cost_vs_status_quo_mEUR", ZONAL): (20.3, 2.0),
    ("price_north_EUR_MWh", NODAL): (80.78, 0.05),
    ("price_south_EUR_MWh", NODAL): (91.14, 0.05),
    ("total_cost_vs_status_quo_mEUR", NODAL): (-14.2, 2.0),
}
SUFFIXES = ["", "_margin70"]


@pytest.fixture(scope="module", params=SUFFIXES)
def sfx(request):
    return request.param


def hourly(name, sfx):
    return read(f"{name}_2025{sfx}.csv", index_col=0, parse_dates=True)


def test_capacity_non_negative_and_status_quo_inside_minram(sfx):
    cap = hourly("zonal_capacity", sfx)
    assert len(cap) == 8760
    assert (cap[["cap_north_to_south_MW", "cap_south_to_north_MW"]] >= 0).all().all()
    # minRAM 70 % keeps the capacity well above zero in every hour (without it: 0 in 97 % of hours)
    assert cap["cap_north_to_south_MW"].min() > 1000


def test_zonal_transfer_within_capacity(sfx):
    z = hourly("zonal_market_hourly", sfx)
    t = z["transfer_north_to_south_MW"]
    assert (t <= z["cap_north_to_south_MW"] + 1).all()
    assert (t >= -z["cap_south_to_north_MW"] - 1).all()


def test_zonal_prices_split_only_at_the_capacity_limit(sfx):
    """Different zone prices mean the link is full in the direction of the dearer zone; equal prices otherwise."""
    z = hourly("zonal_market_hourly", sfx)
    gap = z["price_south"] - z["price_north"]
    t = z["transfer_north_to_south_MW"]
    south_dearer, north_dearer = gap > 0.01, gap < -0.01
    assert ((t - z["cap_north_to_south_MW"]).abs()[south_dearer] < 1).all()
    assert ((t + z["cap_south_to_north_MW"]).abs()[north_dearer] < 1).all()
    assert (t * gap >= -1e-3).all(), "congestion rent is never negative"


def test_nodal_consumer_cost_matches_prices(sfx):
    """Consumer cost per zone in the nodal hourly file = Σ nodal price × cluster load."""
    from network import read_inputs
    from zones import zones

    price = hourly("nodal_prices", sfx)
    nh = hourly("nodal_market_hourly", sfx)
    load = read_inputs("clusters")[0]["load"]
    cost = price[load.columns].values * load.values
    z = zones()[load.columns]
    for zone in ("north", "south"):
        model = cost[:, (z == zone).values].sum(axis=1)
        assert np.allclose(model, nh[f"consumer_cost_{zone}_EUR"].values, rtol=1e-4, atol=50)


def test_comparison_adds_up(sfx):
    t = read(f"zones_comparison_2025{sfx}.csv", index_col=0)
    parts = ["generation_cost_mEUR", "market_curtail_mEUR", "redispatch_plants_fuel_mEUR", "redispatch_curtail_mEUR"]
    assert (t.loc[parts].sum() - t.loc["total_cost_fuel_mEUR"]).abs().max() < 0.05
    total = t.loc["consumer_cost_north_mEUR"] + t.loc["consumer_cost_south_mEUR"]
    assert (total - t.loc["consumer_cost_total_mEUR"]).abs().max() < 0.05
    assert abs(t.at["price_north_EUR_MWh", SQ] - t.at["price_south_EUR_MWh", SQ]) < 0.5  # one zone, one price
    assert t.loc[[c for c in t.index if c.startswith("redispatch")], NODAL].abs().max() == 0  # nodal: no redispatch
    # the split makes the north cheaper and the south dearer, at both line limits
    assert t.at["price_north_EUR_MWh", ZONAL] < t.at["price_north_EUR_MWh", SQ]
    assert t.at["price_south_EUR_MWh", ZONAL] > t.at["price_south_EUR_MWh", SQ]
    assert t.at["redispatch_up_TWh", ZONAL] < t.at["redispatch_up_TWh", SQ]


def test_comparison_reference():
    t = read("zones_comparison_2025.csv", index_col=0)
    for (metric, case), (ref, tol) in REFERENCE.items():
        assert t.at[metric, case] == pytest.approx(ref, abs=tol), (metric, case)

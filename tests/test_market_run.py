"""Tests for the one-zone market run (step 2, market_run.py): balance, capacity limits and the backtest.

Reference values as of 2026-10-25 (with the CHP must-run floor, option B); update together with TASK.md when the
market run is deliberately changed.
"""

import pytest
from conftest import GRID, read

REFERENCE = {
    "price_model_mean": (88.3, 0.1),
    "price_actual_mean": (89.3, 0.05),  # SMARD / Energy-Charts day-ahead DE-LU 2025
}


@pytest.fixture(scope="module")
def hourly():
    return read("market_run_hourly_2025.csv", index_col=0, parse_dates=True)


@pytest.fixture(scope="module")
def dispatch():
    return read("market_run_dispatch_2025.csv")


@pytest.fixture(scope="module")
def node_check():
    return read("market_run_node_check_2025.csv")


def test_one_year_of_hours(hourly):
    assert len(hourly) == 8760
    assert hourly.notna().all().all()


def test_conventional_matches_actual_every_hour(hourly):
    """Feed-in and net import are fixed, so the model must produce exactly the actual conventional generation."""
    gap = (hourly["conventional_model_MW"] - hourly["conventional_actual_MW"]).abs()
    assert gap.max() < 1, gap.idxmax()


def test_prices_within_merit_order(hourly, plants):
    """Every hourly price is the marginal cost of some market block (no scarcity, no slack)."""
    costs = plants.loc[plants["role"] == "market", "marginal_cost_EUR_MWh"]
    assert hourly["price_model"].between(costs.min() - 1e-6, costs.max() + 1e-6).all()


def test_dispatch_within_capacity(dispatch, plants):
    market = plants[plants["role"] == "market"]
    total_cap = market["p_nom_MW"].sum()
    hourly_total = dispatch.groupby("time_utc")["MW"].sum()
    assert (hourly_total <= total_cap + 1).all()
    assert (dispatch["MW"] >= -1e-3).all()


def test_node_check_totals(node_check, smard_nodes):
    assert abs(node_check["model_TWh"].sum() - node_check["smard_TWh"].sum()) < 0.1


@pytest.mark.parametrize("key, column", [("price_model_mean", "price_model"),
                                         ("price_actual_mean", "price_actual")])
def test_backtest_reference(hourly, key, column):
    ref, tol = REFERENCE[key]
    assert abs(hourly[column].mean() - ref) <= tol, hourly[column].mean()


def test_backtest_plausible(hourly):
    """Independent of the reference: model within 5 €/MWh of the actual mean and clearly correlated."""
    assert abs(hourly["price_model"].mean() - hourly["price_actual"].mean()) < 5
    assert hourly["price_model"].corr(hourly["price_actual"]) > 0.6


def test_chp_must_run_respected(dispatch):
    """Gas generation per node never falls below the CHP floor (rolling weekly minimum of actual gas)."""
    from network import GAS_TYPES, chp_floor, read_inputs
    series, _, _ = read_inputs()
    floor = chp_floor(series)
    gas = dispatch[dispatch["type"].isin(GAS_TYPES)].pivot_table(index="time_utc", columns="node", values="MW",
                                                                   aggfunc="sum")
    gas.index = floor.index
    assert (gas[floor.columns] >= floor - 1).all().all()
    assert abs(floor.sum().sum() / 1e6 - 23.9) < 0.1  # TWh, TASK.md

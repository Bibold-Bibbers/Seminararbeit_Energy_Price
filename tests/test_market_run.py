"""Tests for the one-zone market run (step 2, market_run.py): balance, capacity limits and the backtest.

Reference values as of 2026-10-26 (CHP must-run floor for gas and hard coal, 24 h window; monthly lignite
availability; monthly fuel and CO2 prices); update together with RESULTS.md when the
market run is deliberately changed.
"""

import pandas as pd
import pytest
from conftest import GRID, read

REFERENCE = {
    "price_model_mean": (89.2, 0.1),
    "lignite_TWh": (68.5, 0.1),
    "gas_TWh": (57.1, 0.1),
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
    """Every hourly price lies within the range of that month's block costs (no scarcity, no slack)."""
    from network import monthly_costs, monthly_fuel_prices
    blocks = plants[plants["role"] == "market"].reset_index(drop=True)
    costs = monthly_costs(blocks, monthly_fuel_prices())
    month = hourly.index.month
    assert (hourly["price_model"] >= costs.min(axis=1).loc[month].values - 1e-6).all()
    assert (hourly["price_model"] <= costs.max(axis=1).loc[month].values + 1e-6).all()


def test_monthly_costs_reproduce_ewi(plants):
    """At EWI's own fuel and CO2 prices, the monthly cost formula gives back every block's EWI cost."""
    from network import EWI_EUA, EWI_FUEL, monthly_costs
    blocks = plants[plants["role"] == "market"].reset_index(drop=True)
    ewi = pd.DataFrame({"gas": [EWI_FUEL["CCGT"]], "coal": [EWI_FUEL["Coal"]], "eua": [EWI_EUA]}, index=[1])
    assert (monthly_costs(blocks, ewi).iloc[0] - blocks["marginal_cost_EUR_MWh"]).abs().max() < 1e-9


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
    """Independent of the reference: model within 5 €/MWh of the actual mean, and hours clearly correlated within
    each month (the pooled correlation is lower because the model's spread sits mostly in the gas-expensive winter)."""
    m, a = hourly["price_model"], hourly["price_actual"]
    assert abs(m.mean() - a.mean()) < 5
    assert m.corr(a) > 0.6
    by_month = [m[m.index.month == k].corr(a[a.index.month == k]) for k in range(1, 13)]
    assert min(by_month) > 0.7, by_month
    monthly = m.groupby(m.index.month).mean().corr(a.groupby(a.index.month).mean())
    assert monthly > 0.9, monthly


@pytest.mark.parametrize("key, series", [("lignite_TWh", "lignite"), ("gas_TWh", "gas")])
def test_fuel_mix_reference(node_check, key, series):
    ref, tol = REFERENCE[key]
    value = node_check.loc[node_check["series"] == series, "model_TWh"].sum()
    assert abs(value - ref) <= tol, value


@pytest.mark.parametrize("fuel,twh", [("gas", 38.4), ("hard_coal", 16.8)])
def test_chp_must_run_respected(dispatch, fuel, twh):
    """Gas and hard-coal generation per node never fall below the CHP floor (rolling daily minimum of SMARD)."""
    from network import MUSTRUN_TYPES, chp_floor, read_inputs
    series, plants, _ = read_inputs()
    floor = chp_floor(series, fuel=fuel)
    assert abs(floor.sum().sum() / 1e6 - twh) < 0.1  # TWh, RESULTS.md (before clipping to market capacity)
    cap = plants[(plants["role"] == "market") & plants["type"].isin(MUSTRUN_TYPES[fuel])].groupby("node")["p_nom_MW"].sum()
    floor = floor.clip(upper=cap.reindex(floor.columns).fillna(0), axis=1)  # hard coal: SMARD includes reserve plants
    out = dispatch[dispatch["type"].isin(MUSTRUN_TYPES[fuel])].pivot_table(index="time_utc", columns="node",
                                                                           values="MW", aggfunc="sum")
    out.index = floor.index
    assert (out[floor.columns] >= floor - 1).all().all()


def test_lignite_within_monthly_availability(dispatch):
    """Lignite per node never exceeds the node's highest hourly SMARD lignite output of that month."""
    from network import read_inputs
    series, _, _ = read_inputs()
    top = series["lignite"].groupby(series.index.month).transform("max")
    lig = dispatch[dispatch["type"] == "Lignite"].pivot_table(index="time_utc", columns="node", values="MW",
                                                             aggfunc="sum")
    lig.index = top.index
    assert (lig[top.columns] <= top + 1).all().all()

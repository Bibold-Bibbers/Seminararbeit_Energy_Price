"""Zones on the main model's market (scripts/grid/zonal_uc.py, 2026-11-09): German bidding zones in the
unit-commitment market with the price-gap neighbours and flow-based zone exchange. Checked on every full-year zone
market found on disk (zonal_uc_market_2025_<config>.csv and its cache):
- the zone net positions add up to zero every hour (all trade with neighbours is inside them)
- the flow-based limits hold (use <= 1), and zone prices differ only in hours at a limit
- with two zones, the exporting zone at the limit is the cheaper one
- the price-gap rule holds for each neighbour (never more than the measured flow in the direction of the real gap)
- the cache matches the CSV (same prices) and covers the whole year

Run:  .venv/bin/python -m pytest tests/test_zonal_uc.py
"""
import numpy as np
import pandas as pd
import pytest

from conftest import GRID
from network import NB_PRICES, NB_SPREAD_TOL, neighbour_zones

CONFIGS = sorted(p.name.removeprefix("zonal_uc_market_2025_").removesuffix(".csv")
                 for p in GRID.glob("zonal_uc_market_2025_*.csv") if not p.name.endswith("_test.csv"))


@pytest.fixture(scope="module", params=CONFIGS or [None])
def run(request):
    if request.param is None:
        pytest.skip("no full-year zone market on disk (scripts/grid/zonal_uc.py --config <config>)")
    d = pd.read_csv(GRID / f"zonal_uc_market_2025_{request.param}.csv", index_col="time_utc", parse_dates=True)
    zones = [c.removeprefix("price_") for c in d.columns if c.startswith("price_") and c != "price_real"]
    return request.param, d, zones


def test_net_positions_add_up(run):
    _, d, zones = run
    assert len(d) == 8760
    assert d[[f"net_position_{z}" for z in zones]].sum(axis=1).abs().max() < 1.0


def test_price_gap_only_at_a_limit(run):
    _, d, zones = run
    p = d[[f"price_{z}" for z in zones]]
    gap = p.max(axis=1) - p.min(axis=1)
    assert d["fb_use"].max() <= 1.0 + 1e-6, "flow beyond the remaining margin"
    assert (d.loc[gap > 0.5, "fb_use"] >= 0.99).all(), "zone prices differ although no limit is reached"


def test_exporting_zone_is_cheaper(run):
    config, d, zones = run
    if len(zones) != 2:
        pytest.skip("checked for two zones")
    a, b = zones
    at = d["fb_use"] >= 0.999
    exp = d[f"net_position_{a}"] > 0
    diff = d[f"price_{a}"] - d[f"price_{b}"]
    assert (diff[at & exp] <= 0.01).all() and (diff[at & ~exp] >= -0.01).all()


def test_price_gap_rule_for_neighbours(run):
    _, d, _ = run
    nbz = neighbour_zones()
    flows = pd.read_csv(GRID / "border_flows_country_hourly_2025.csv", index_col="time", parse_dates=["time"])
    prices = pd.read_csv(NB_PRICES, index_col="time_utc", parse_dates=True).loc[d.index]
    for z in nbz.index:
        model = d[f"exchange_{z}"].values
        meas = (flows[nbz.at[z, "country"]] * nbz.at[z, "share"]).reindex(d.index).values
        gap = prices[z].values - prices["DE_LU"].values
        tol = 0.1  # CSV rounded to 0.01 MW
        assert (model[gap > NB_SPREAD_TOL] >= meas[gap > NB_SPREAD_TOL] - tol).all(), f"{z}: exported more"
        assert (model[gap < -NB_SPREAD_TOL] <= meas[gap < -NB_SPREAD_TOL] + tol).all(), f"{z}: imported more"


def test_cache_matches(run):
    config, d, zones = run
    path = GRID / f"market_uc_nbspread_{config}_2025.npz"
    if not path.exists():
        pytest.skip("cache not on disk (git-ignored)")
    z = np.load(path, allow_pickle=True)
    assert list(z["zones"]) == zones and z["p"].shape[0] == 8760
    assert np.allclose(z["price"], d[[f"price_{q}" for q in zones]].values, atol=0.01)

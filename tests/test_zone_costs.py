"""Checks of the consumer side in zone_costs.py: PUN (one consumer price, zone prices for producers) and the
congestion rent between the German zones. Reads the outputs of `scripts/grid/zone_costs.py`."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

GRID = Path(__file__).resolve().parents[1] / "data" / "processed" / "grid"
SETUPS = ["one zone", "DE2", "DE3", "3 TSO", "DE4", "4 TSO"]  # DE5 joins after the batch rerun (zone_costs.py)


@pytest.fixture(scope="module")
def tables():
    if not (GRID / "pun_2025.csv").exists():
        pytest.skip("run scripts/grid/zone_costs.py first")
    costs = pd.read_csv(GRID / "zone_costs_2025.csv", index_col="setup")
    by_zone = pd.read_csv(GRID / "zone_costs_by_zone_2025.csv")
    hourly = pd.read_csv(GRID / "pun_2025.csv", index_col="time_utc")
    return costs, by_zone, hourly


def zone_cols(hourly, setup):
    return [c for c in hourly if c.startswith(f"{setup}|") and c.split("|")[1] not in ("PUN", "congestion_rent_EUR")]


def test_pun_within_zone_prices(tables):
    """A load-weighted mean lies between the lowest and the highest zone price in every hour."""
    _, _, hourly = tables
    for s in SETUPS:
        z = hourly[zone_cols(hourly, s)]
        pun = hourly[f"{s}|PUN"]
        assert (pun >= z.min(axis=1) - 0.01).all() and (pun <= z.max(axis=1) + 0.01).all(), s


def test_one_zone_pun_is_the_price(tables):
    _, _, hourly = tables
    assert np.allclose(hourly["one zone|PUN"], hourly["one zone|Germany"], atol=0.01)


def test_pun_moves_the_bill_only_between_zones(tables):
    """Load is fixed: under PUN all consumers together pay exactly the zonal energy bill."""
    costs, by_zone, _ = tables
    g = by_zone.groupby("setup")[["bill_zone_price", "bill_pun", "bill_one_zone"]].sum()
    for s in SETUPS:
        assert g.loc[s, "bill_pun"] == pytest.approx(g.loc[s, "bill_zone_price"], abs=0.1), s
        assert g.loc[s, "bill_zone_price"] == pytest.approx(costs.loc[s, "consumer_energy_bill"], abs=0.5), s
        assert g.loc[s, "bill_one_zone"] == pytest.approx(costs.loc["one zone", "consumer_energy_bill"], abs=0.5), s
        assert by_zone.loc[by_zone.setup == s, "pun_minus_zone_price"].sum() == pytest.approx(0, abs=0.1), s


def test_congestion_rent(tables):
    """Never negative in any hour, 0 in one zone, the annual column = the sum of the hours."""
    costs, _, hourly = tables
    for s in SETUPS:
        r = hourly[f"{s}|congestion_rent_EUR"]
        assert r.min() > -1.0, s
        assert r.sum() / 1e6 == pytest.approx(costs.loc[s, "congestion_rent"], abs=0.5), s
    assert costs.loc["one zone", "congestion_rent"] == 0
    assert (costs.loc[SETUPS[1:], "congestion_rent"] > 0).all()


def test_consumer_totals_add_up(tables):
    costs, _, _ = tables
    assert np.allclose(costs["consumer_total"], costs["consumer_energy_bill"] + costs["redispatch_net"], atol=0.2)
    assert np.allclose(costs["consumer_total_rent_returned"], costs["consumer_total"] - costs["congestion_rent"],
                       atol=0.2)

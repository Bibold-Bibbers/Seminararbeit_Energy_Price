"""Tests for the market's cost inputs (network.monthly_costs). The tests of the 5-node market run (step 2) were deleted
with that run on 2026-12-01 (last commit with them: 75f9781b); the unit-commitment market is tested in
test_market_uc.py, the zone markets in test_zonal_uc.py.
"""

import pandas as pd


def test_monthly_costs_reproduce_ewi(plants):
    """At EWI's own fuel and CO2 prices, the monthly cost formula gives back every block's EWI cost."""
    from network import EWI_EUA, EWI_FUEL, monthly_costs
    blocks = plants[plants["role"] == "market"].reset_index(drop=True)
    ewi = pd.DataFrame({"gas": [EWI_FUEL["CCGT"]], "coal": [EWI_FUEL["Coal"]], "eua": [EWI_EUA]}, index=[1])
    assert (monthly_costs(blocks, ewi).iloc[0] - blocks["marginal_cost_EUR_MWh"]).abs().max() < 1e-9

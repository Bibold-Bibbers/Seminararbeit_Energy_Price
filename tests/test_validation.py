"""Tests for the BNetzA reference figures and the model comparison (step 4a, validate_bnetza.py)."""

import pandas as pd
from conftest import ROOT, read

REF = ROOT / "data" / "raw" / "grid" / "bnetza_congestion_management_2025.csv"


def test_reference_adds_up():
    """The SMARD figures are consistent with each other (GWh, 2025)."""
    r = pd.read_csv(REF).set_index("metric")["y2025"]
    assert r["down_renewables"] + r["down_conventional"] == r["down_total"]
    # wind and solar are 9,280 of 9,379 GWh; the rest is other renewables (biomass, hydro)
    wind_solar = r["down_wind_offshore"] + r["down_wind_onshore"] + r["down_solar"]
    assert 0.98 * r["down_renewables"] < wind_solar <= r["down_renewables"]
    assert r["down_total"] + r["up_market"] + r["up_grid_reserve"] + r["countertrading"] < r["total_volume"] + 1100


def test_validation_table():
    t = read("validation_bnetza_2025.csv", index_col=0)
    main = "n-1, 120 % after outage (main)"
    assert "BNetzA 2025" in t and main in t
    assert abs(t.at["down_renewables", "BNetzA 2025"] - 9.379) < 0.01  # saved to 2 decimals
    # up + reserve + countertrading - distribution share of RE curtailment = 7.73 + 1.30 + 5.21 - 3.28
    assert abs(t.at["up_incl_countertrading", "BNetzA 2025"] - 10.96) < 0.01
    # the curtailment cost used in the model is the real compensation per MWh (433 m€ / 9.379 TWh)
    assert abs(t.at["price_re_compensation", "BNetzA 2025"] - 46.2) < 0.1
    assert abs(t.at["price_re_compensation", main] - 46.0) < 0.1


def test_calculatory_prices():
    """TSO calculatory prices (netztransparenz.de): positive redispatch costs money, negative saves less than that."""
    c = pd.read_csv(ROOT / "data" / "raw" / "grid" / "redispatch_calculatory_prices.csv")
    assert (c["redispatch_cost_positive"] > 0).all() and (c["redispatch_cost_negative"] < 0).all()
    assert (c["redispatch_cost_positive"] > -c["redispatch_cost_negative"]).all()
    assert c["valid_from"].is_monotonic_increasing

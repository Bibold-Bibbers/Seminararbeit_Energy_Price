"""Redispatch cost analysis (scripts/grid/redispatch_costs.py): the hourly rebuild adds up to the run's own summary,
the quarters add up to the year, and the BNetzA quarterly figures are consistent where they must be.

Run:  .venv/bin/python -m pytest tests/test_redispatch_costs.py
"""
import pandas as pd
import pytest

from conftest import GRID, ROOT, read

SFX = "_n1lim120_n1v380"  # main model (as dashboard_data.SFX)


@pytest.fixture(scope="module")
def hourly():
    return read("redispatch_costs_hourly_2025.csv")  # git-ignored: skipped when missing


@pytest.fixture(scope="module")
def quarterly():
    return read("redispatch_costs_quarterly_2025.csv", index_col="period")


def test_hourly_equals_run_summary(hourly):
    s = pd.read_csv(GRID / f"n1_redispatch_summary_2025{SFX}.csv", header=[0, 1], index_col=0).loc["Germany", "mEUR_per_year"]
    assert len(hourly) == 8760
    for col, key, sign in (("up_EUR", "up", 1), ("down_EUR", "down", -1), ("reserve_EUR", "grid_reserve", 1),
                           ("curtail_EUR", "curtail", 1)):
        assert sign * hourly[col].sum() / 1e6 == pytest.approx(s[key], rel=2e-3, abs=.5), col
    net = hourly["up_EUR"] - hourly["down_EUR"] + hourly["reserve_EUR"] + hourly["curtail_EUR"]
    assert (net - hourly["net_EUR"]).abs().max() < 1


def test_quarters_add_up_to_the_year(quarterly):
    model = [c for c in quarterly.columns if c.startswith("model_")]
    q = quarterly.loc[["Q1", "Q2", "Q3", "Q4"], model].sum()
    assert (q - quarterly.loc["FY", model]).abs().max() < .1
    # BNetzA categories: Q4 is derived as year − Q1–Q3, so they add up by construction
    c = "bnetza_cost_conventional_redispatch_mEUR"
    assert quarterly.loc[["Q1", "Q2", "Q3", "Q4"], c].sum() == pytest.approx(quarterly.at["FY", c])


def test_bnetza_quarterly_volumes_match_the_year():
    o = pd.read_csv(ROOT / "data" / "raw" / "grid" / "bnetza_congestion_management_2025_quarterly.csv")
    o["value"] = o["revised"].fillna(o["original"])
    t = o.pivot(index="metric", columns="period", values="value")
    assert t.loc["up_market", ["Q1", "Q2", "Q3", "Q4"]].sum() == t.at["up_market", "FY"]  # 7,732 GWh exactly
    assert t.loc["down_renewables", ["Q1", "Q2", "Q3", "Q4"]].sum() == pytest.approx(t.at["down_renewables", "FY"], rel=.01)
    # the published totals do not add up exactly (revisions); keep the gap small and known
    assert abs(t.loc["cost_total", ["Q1", "Q2", "Q3", "Q4"]].sum() - t.at["cost_total", "FY"]) < 50

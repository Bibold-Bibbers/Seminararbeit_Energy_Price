"""Day-ahead price inputs: the ENTSO-E neighbour prices (dashboard, digital twin) against the SMARD price of DE-LU.

pypsa_twin/fetch_neighbour_prices.py fetches DE-LU from ENTSO-E only as a check. It must equal the SMARD / Energy-Charts
price (data/raw/wholesale_DE-LU.csv, the price the market run and the dashboard use for Germany) in every hour. Until
2026-11-06 the parser took ENTSO-E's second auction of DE-LU and AT (classification sequence 2) instead of SDAC
(sequence 1), and the two series were 7.6 €/MWh apart per hour on average.

Run:  .venv/bin/python -m pytest tests/test_prices.py
"""
import pandas as pd
import pytest

from conftest import ROOT

NEIGHBOURS = ROOT / "pypsa_twin" / "data" / "neighbour_prices_2025.csv"  # git-ignored, made by the fetch script
SMARD = ROOT / "data" / "raw" / "wholesale_DE-LU.csv"


@pytest.fixture(scope="module")
def prices():
    if not NEIGHBOURS.exists() or not SMARD.exists():
        pytest.skip("price files missing (pypsa_twin/fetch_neighbour_prices.py, scripts/fetch_prices.py)")
    nb = pd.read_csv(NEIGHBOURS, index_col="time_utc", parse_dates=True)
    smard = pd.read_csv(SMARD, index_col=0).iloc[:, 0]
    smard.index = pd.to_datetime(smard.index, utc=True).tz_localize(None)
    smard = smard.resample("h").mean()  # 15-minute products since 1 Oct 2025
    return nb, smard.reindex(nb.index)


def test_one_row_per_hour(prices):
    nb, _ = prices
    assert len(nb) == 8760 and nb.index.is_unique and nb.notna().all().all()


def test_de_lu_equals_smard_every_hour(prices):
    nb, smard = prices
    diff = (nb["DE_LU"] - smard).abs()
    assert smard.notna().all()
    assert diff.max() < 0.01, f"ENTSO-E DE-LU differs from SMARD in {(diff >= 0.01).sum()} hours (max {diff.max():.2f})"

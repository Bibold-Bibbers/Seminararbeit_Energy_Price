"""Neighbour price curves (network.build_network(neighbours="curve"), market_run.py --neighbours curve, 2026-11-08):
every neighbour price zone except LU trades at its real day-ahead price with a price curve around the measured flow.
Checks the zone table, that the curve network carries exactly the measured imports when every neighbour sits at its
measured flow (slow: builds the network twice), and on every curve market run found on disk: the exchange stays within
its limit and the step range, and the German price fits the step the exchange ends on (price anchored at the real
neighbour price; KKT of the market LP).

Run:  .venv/bin/python -m pytest tests/test_neighbour_curves.py
"""
import numpy as np
import pandas as pd
import pytest

from conftest import GRID
from network import NB_FIXED, NB_PRICES, NB_SLOPE, NB_STEP_MW, NB_STEPS, build_network, neighbour_zones

RUNS = sorted(p.name.removeprefix("market_run_exchange_2025").removesuffix(".csv")
              for p in GRID.glob("market_run_exchange_2025*_nbcurve*.csv"))
STEP_PRICE = NB_SLOPE * (np.arange(1, NB_STEPS + 1) - 0.5) * NB_STEP_MW / 1000  # €/MWh above / below the real price


@pytest.fixture(scope="module")
def zones():
    return neighbour_zones()


@pytest.fixture(scope="module")
def flows():
    return pd.read_csv(GRID / "border_flows_country_hourly_2025.csv", index_col="time", parse_dates=["time"])


def test_zone_table(zones, flows):
    """Every neighbour country of the flow table except LU has a price zone with a real price; the zones of a country
    share its flow completely; the limit is never above the tie rating; HVDC-only zones keep their full rating."""
    assert set(zones["country"]) == set(flows.columns) - set(NB_FIXED)
    assert set(zones.index) <= set(pd.read_csv(NB_PRICES, nrows=1).columns)
    assert np.allclose(zones.groupby("country")["share"].sum(), 1.0)
    assert (zones["limit_MW"] <= zones["capacity_MW"] + 1e-6).all()
    for z in ["BE", "DK2", "NO2", "SE4"]:  # HVDC only
        assert zones.at[z, "limit_MW"] == pytest.approx(zones.at[z, "capacity_MW"])


@pytest.mark.slow
def test_curve_network_keeps_the_measured_imports():
    """With every neighbour at its measured flow, the fixed imports of the curve network plus the measured flows
    injected at the neighbour buses equal the fixed imports of the default network, in every hour; each link can
    always carry the measured flow."""
    a = build_network(level="clusters")
    b = build_network(level="clusters", neighbours="curve")

    def fixed_imports(n):
        g = n.generators.index[n.generators["carrier"] == "net_import"]
        return (n.generators_t.p_max_pu[g] * n.generators.loc[g, "p_nom"]).sum(axis=1)

    measured_at_neighbours = -b.loads_t.p_set.filter(like="NB ").sum(axis=1)
    assert np.allclose(fixed_imports(a), fixed_imports(b) + measured_at_neighbours, atol=1e-6)
    lk = b.links.index[b.links["carrier"] == "nb_exchange"]
    cap = b.links_t.p_max_pu[lk] * b.links.loc[lk, "p_nom"]
    meas = -b.loads_t.p_set[[f"{name[:-len(' exchange')]} measured" for name in lk]].values
    assert (cap.values >= np.abs(meas) - 1e-6).all()


@pytest.fixture(scope="module", params=RUNS or [None])
def run(request, zones, flows):
    if request.param is None:
        pytest.skip("no curve market run on disk (market_run.py --level clusters --unit-commitment --neighbours curve)")
    sfx = request.param
    ex = pd.read_csv(GRID / f"market_run_exchange_2025{sfx}.csv", index_col="time_utc", parse_dates=True)
    hourly = pd.read_csv(GRID / f"market_run_hourly_2025{sfx}.csv", index_col="time_utc", parse_dates=True)
    prices = pd.read_csv(NB_PRICES, index_col="time_utc", parse_dates=True).loc[ex.index]
    return ex, hourly.loc[ex.index, "price_model"], prices


def test_exchange_within_limit_and_step_range(run, zones):
    ex, _, _ = run
    for z in zones.index:
        model, meas = ex[f"{z}_model_MW"], ex[f"{z}_measured_MW"]
        limit = np.maximum(zones.at[z, "limit_MW"], meas.abs())
        assert (model.abs() <= limit + 1e-3).all(), f"{z}: exchange above its limit"
        assert ((model - meas).abs() <= NB_STEPS * NB_STEP_MW + 1e-3).all(), f"{z}: beyond the price steps"


def test_price_fits_the_step(run, zones):
    """Where the link is not at its limit, the German price equals the price of the step the exchange ends on (inside
    a step), or lies between the two neighbouring steps (on a step edge; at the measured flow between real price −
    and + the first step's markup). So at the measured flow the neighbour's price is its real price."""
    ex, p_de, prices = run
    tol_mw, tol_eur = 0.5, 0.05
    for z in zones.index:
        model, meas = ex[f"{z}_model_MW"].values, ex[f"{z}_measured_MW"].values
        limit = np.maximum(zones.at[z, "limit_MW"], np.abs(meas))
        free = (np.abs(model) < limit - tol_mw) & (np.abs(model - meas) < NB_STEPS * NB_STEP_MW - tol_mw)
        dev = np.abs(model - meas)[free]
        sign = np.sign(model - meas)[free]
        rel = (p_de.values - prices[z].values)[free] * np.where(sign < 0, -1, 1)  # price above the real one, mirrored
        steps = dev / NB_STEP_MW
        edge = np.abs(steps - np.round(steps)) * NB_STEP_MW < tol_mw
        k = np.round(steps).astype(int)
        lo = np.where(k == 0, -STEP_PRICE[0], STEP_PRICE[np.clip(k - 1, 0, NB_STEPS - 1)])
        hi = STEP_PRICE[np.clip(k, 0, NB_STEPS - 1)]
        inside = STEP_PRICE[np.clip(np.ceil(steps).astype(int) - 1, 0, NB_STEPS - 1)]
        ok = np.where(edge, (rel >= lo - tol_eur) & (rel <= hi + tol_eur), np.abs(rel - inside) <= tol_eur)
        assert ok.all(), f"{z}: {(~ok).sum()} of {free.sum()} hours where the price does not fit the step"

"""Neighbour price curves (network.build_network(neighbours="curve"), market_run.py --neighbours curve, 2026-11-08):
every neighbour price zone except LU trades at its real day-ahead price with a price curve around the measured flow.
Checks the zone table, that the curve network carries exactly the measured imports when every neighbour sits at its
measured flow (slow: builds the network twice), and on every curve market run found on disk: the exchange stays within
its limit and the step range, and the German price fits the step the exchange ends on (price anchored at the real
neighbour price; KKT of the market LP). Price-gap rule (neighbours="spread", 2026-11-09; caps only since 2026-11-20):
the bound in the gap's direction is the measured flow, or 0 where the measured flow ran against the gap, no bound
forces a flow, and the market runs keep it. Lukas's rule (2026-11-20): no import from a neighbour whose curve price is
above the German price, no export to one whose curve price is below it (runs and the main market cache).

Run:  .venv/bin/python -m pytest tests/test_neighbour_curves.py
"""
import numpy as np
import pandas as pd
import pytest

from conftest import GRID
from network import (NB_FIXED, NB_PRICES, NB_SLOPE, NB_SPREAD_TOL, NB_STEP_MW, NB_STEPS, build_network,
                     neighbour_zones)

RUNS = sorted(p.name.removeprefix("market_run_exchange_2025").removesuffix(".csv")
              for pattern in ["*_nbcurve*", "*_nbspread*"] for p in GRID.glob(f"market_run_exchange_2025{pattern}.csv"))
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
    # 0.15 MW: DK1 / DK2 come from border_flows_zone_hourly_2025.csv (since 2026-11-24), stored at 0.1 MW, so
    # DK1 + DK2 can differ from the Danish total by 0.1 MW (51 hours in 2025)
    assert np.allclose(fixed_imports(a), fixed_imports(b) + measured_at_neighbours, atol=0.15)
    lk = b.links.index[b.links["carrier"] == "nb_exchange"]
    cap = b.links_t.p_max_pu[lk] * b.links.loc[lk, "p_nom"]
    meas = -b.loads_t.p_set[[f"{name[:-len(' exchange')]} measured" for name in lk]].values
    assert (cap.values >= np.abs(meas) - 1e-6).all()


@pytest.mark.slow
def test_spread_network_bounds():
    """Price-gap rule (caps only, 2026-11-20): where the neighbour was dearer the lower bound (export) is the measured
    export, or 0 where the measured flow was an import; where cheaper the upper bound (import) is the measured import,
    or 0 where it was an export; so a bound never forces a flow (0 always lies within the bounds); the measured flow
    lies within the bounds wherever it ran in the gap's direction; equal prices keep the curve's limits."""
    c = build_network(level="clusters", neighbours="curve")
    s = build_network(level="clusters", neighbours="spread")
    lk = s.links.index[s.links["carrier"] == "nb_exchange"]
    prices = pd.read_csv(NB_PRICES, index_col="time_utc", parse_dates=True).reindex(s.snapshots)
    for name in lk:
        zone = name[len("NB "):-len(" exchange")]
        meas = -s.loads_t.p_set[f"NB {zone} measured"]
        lo = s.links_t.p_min_pu[name] * s.links.at[name, "p_nom"]
        hi = s.links_t.p_max_pu[name] * s.links.at[name, "p_nom"]
        gap = prices[zone] - prices["DE_LU"]
        dear, cheap = gap > NB_SPREAD_TOL, gap < -NB_SPREAD_TOL
        assert ((lo <= 1e-6) & (hi >= -1e-6)).all(), f"{zone}: a bound forces a flow"
        assert np.allclose(lo[dear], np.minimum(meas[dear], 0)), zone
        assert np.allclose(hi[cheap], np.maximum(meas[cheap], 0)), zone
        along = ~((dear & (meas > 0)) | (cheap & (meas < 0)))  # measured flow in the gap's direction (or equal prices)
        assert ((lo <= meas + 1e-6) & (meas <= hi + 1e-6))[along].all(), f"{zone}: measured flow outside the bounds"
        equal = ~(dear | cheap)
        c_lo = c.links_t.p_min_pu[name] * c.links.at[name, "p_nom"]
        c_hi = c.links_t.p_max_pu[name] * c.links.at[name, "p_nom"]
        assert np.allclose(lo[equal], c_lo[equal]) and np.allclose(hi[equal], c_hi[equal]), zone


def link_bounds(sfx, zones, z, meas, prices):
    """Exchange bounds of zone z per hour as network.add_neighbour_curves sets them [MW, + = import]."""
    limit = np.maximum(zones.at[z, "limit_MW"], np.abs(meas))
    lo, hi = -limit, limit
    if "_nbspread" in sfx:
        gap = prices[z].values - prices["DE_LU"].values
        lo = np.where(gap > NB_SPREAD_TOL, np.minimum(meas, 0), lo)
        hi = np.where(gap < -NB_SPREAD_TOL, np.maximum(meas, 0), hi)
    return lo, hi


@pytest.fixture(scope="module", params=RUNS or [None])
def run(request, zones, flows):
    if request.param is None:
        pytest.skip("no curve market run on disk (market_run.py --level clusters --unit-commitment --neighbours curve)")
    sfx = request.param
    ex = pd.read_csv(GRID / f"market_run_exchange_2025{sfx}.csv", index_col="time_utc", parse_dates=True)
    hourly = pd.read_csv(GRID / f"market_run_hourly_2025{sfx}.csv", index_col="time_utc", parse_dates=True)
    prices = pd.read_csv(NB_PRICES, index_col="time_utc", parse_dates=True).loc[ex.index]
    return ex, hourly.loc[ex.index, "price_model"], prices, sfx


def test_exchange_within_limit_and_step_range(run, zones):
    """Also the price-gap rule on _nbspread runs: never more than the measured flow in the gap's direction."""
    ex, _, prices, sfx = run
    for z in zones.index:
        model, meas = ex[f"{z}_model_MW"].values, ex[f"{z}_measured_MW"].values
        lo, hi = link_bounds(sfx, zones, z, meas, prices)
        tol = 1e-3 + 0.1  # the exchange file is rounded to 0.1 MW
        assert ((model >= lo - tol) & (model <= hi + tol)).all(), f"{z}: exchange outside its bounds"
        assert (np.abs(model - meas) <= NB_STEPS * NB_STEP_MW + tol).all(), f"{z}: beyond the price steps"


def test_price_fits_the_step(run, zones):
    """Where the link is not at its limit, the German price equals the price of the step the exchange ends on (inside
    a step), or lies between the two neighbouring steps (on a step edge; at the measured flow between real price −
    and + the first step's markup). So at the measured flow the neighbour's price is its real price."""
    ex, p_de, prices, sfx = run
    tol_mw, tol_eur = 0.5, 0.05
    for z in zones.index:
        model, meas = ex[f"{z}_model_MW"].values, ex[f"{z}_measured_MW"].values
        lo, hi = link_bounds(sfx, zones, z, meas, prices)
        free = (model > lo + tol_mw) & (model < hi - tol_mw) & (np.abs(model - meas) < NB_STEPS * NB_STEP_MW - tol_mw)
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


TRADE_TOL_MW, TRADE_TOL_EUR = 1.0, 0.06  # €/MWh: the exchange file rounds the curve price to 0.1


def against_price(x, curve, p_de):
    """Lukas's rule (2026-11-20): hours that import from a neighbour whose curve price is above the German price or
    export to one whose curve price is below it."""
    return ((x > TRADE_TOL_MW) & (curve > p_de + TRADE_TOL_EUR)) | ((x < -TRADE_TOL_MW) & (curve < p_de - TRADE_TOL_EUR))


def test_trade_follows_the_curve_price(run, zones):
    """No import from a neighbour dearer than Germany, no export to a cheaper one, at the neighbour's curve price
    (runs from 2026-11-20 on, which store it)."""
    ex, p_de, _, sfx = run
    if f"{zones.index[0]}_curve_EUR" not in ex.columns:
        pytest.skip(f"{sfx}: run from before 2026-11-20 (no curve price stored)")
    for z in zones.index:
        bad = against_price(ex[f"{z}_model_MW"].values, ex[f"{z}_curve_EUR"].values, p_de.values)
        assert not bad.any(), f"{z}: {bad.sum()} hours trade against the price"


def test_main_market_trade_follows_the_curve_price():
    """The same rule on the main model's market cache (n1_redispatch.uc_market, market_uc_nbspread_2025.npz)."""
    path = GRID / "market_uc_nbspread_2025.npz"
    if not path.exists():
        pytest.skip("main market cache not on disk (git-ignored)")
    d = np.load(path, allow_pickle=True)
    if "nb_price" not in d:
        pytest.skip("cache from before 2026-11-20 (no curve price stored)")
    x, curve, p_de = d["nb_exchange"], d["nb_price"], d["price"][:, None]
    bad = against_price(x, curve, p_de)
    assert not bad.any(), f"{bad.sum()} neighbour-hours trade against the price: " + ", ".join(
        f"{z} {k}" for z, k in zip(d["nb_zones"], bad.sum(axis=0)) if k)

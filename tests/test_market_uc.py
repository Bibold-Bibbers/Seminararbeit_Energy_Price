"""Unit-commitment market (market_run.py --level clusters --unit-commitment [--months M]): solved one day at a time
with look-ahead, wind/solar may stop at -1 €/MWh, price by fix-and-resolve. Checks every run found on disk (full year
first, else the test months): start/stop rules hold also across midnight, the market balances in every hour, the
price sits at the wind/solar bid exactly when wind/solar is curtailed, curtailment never exceeds the offer, the extra
offer (what stopped in reality) appears only at real prices <= 0.

Run:  .venv/bin/python -m pytest tests/test_market_uc.py
"""
import re

import numpy as np
import pandas as pd
import pytest

from conftest import GRID

BID = -1.0  # network.UC_CURTAIL_BID
RUNS = sorted(p.name.removeprefix("market_uc_run_2025").removesuffix(".npz")
              for p in GRID.glob("market_uc_run_2025_uc_clusters*.npz"))


@pytest.fixture(scope="module", params=RUNS or [None])
def run(request):
    if request.param is None:
        pytest.skip("no unit-commitment market run on disk (market_run.py --level clusters --unit-commitment)")
    sfx = request.param
    hourly = pd.read_csv(GRID / f"market_run_hourly_2025{sfx}.csv", index_col=0, parse_dates=True)
    return hourly, np.load(GRID / f"market_uc_run_2025{sfx}.npz")


def runs_of(status: np.ndarray) -> list[tuple[int, int]]:
    """(value, length) of each run of equal status; the first and last run are cut by the period's edges."""
    edges = np.flatnonzero(np.diff(status)) + 1
    bounds = np.concatenate([[0], edges, [len(status)]])
    return [(int(status[a]), int(b - a)) for a, b in zip(bounds[:-1], bounds[1:])]


def test_start_stop_rules_hold_across_days(run):
    """Every on-spell lasts at least the minimum up time and every off-spell the minimum down time, also where a
    spell crosses midnight (the next day starts from the history of the day before). Edge spells are skipped."""
    _, z = run
    contiguous = np.diff(z["hour"]) == 1
    assert contiguous.all(), "test months must be consecutive"
    bad = []
    for j, name in enumerate(z["name"]):
        spells = runs_of(z["status"][:, j])
        for on, length in spells[1:-1]:
            need = z["min_up"][j] if on else z["min_down"][j]
            if length < need:
                bad.append((name, "on" if on else "off", length, need))
    assert not bad, bad[:10]


def test_plants_respect_on_off_status(run):
    """A plant that is off produces nothing; one that is on produces at least its minimum load."""
    _, z = run
    on = z["status"] == 1
    assert np.abs(np.where(on, 0.0, z["p"])).max() < 1e-3
    floor = z["min_load"] * z["p_nom"]
    assert (np.where(on, z["p"] - floor, 0.0) >= -1e-2).all()


def test_balance_every_hour(run):
    """Same inputs as the market without unit commitment except the extra wind/solar offer, so conventional output =
    that market's conventional output - the extra offer + what the unit-commitment market curtailed of wind/solar.
    Not the SMARD conventional output: the cluster inputs add the TSOs' real wind/solar curtailment back."""
    h, _ = run
    base = pd.read_csv(GRID / "market_run_hourly_2025_clusters.csv", index_col=0, parse_dates=True).loc[h.index]
    gap = (h["conventional_model_MW"] + h["offer_extra_MW"] - h["market_curtailment_MW"]
           - base["conventional_model_MW"])
    assert gap.abs().max() < 1, gap.abs().idxmax()


def test_extra_offer_only_at_low_real_prices(run):
    """Wind/solar that stopped in reality is added only in hours with a real price <= 0 (network.OFFER_PRICE_MAX)."""
    h, _ = run
    assert (h["offer_extra_MW"] >= 0).all()
    assert (h.loc[h["offer_extra_MW"] > 0, "price_actual"] <= 0).all()


def test_curtailment_within_feed_in(run):
    h, _ = run
    assert (h["market_curtailment_MW"] >= 0).all()
    assert (h["market_curtailment_MW"] <= h["wind_solar_MW"] + 1e-3).all()


def test_price_at_the_bid_exactly_when_curtailed(run):
    """Wind/solar between 0 and its feed-in is the unit that moves, so the price is its bid; and the price falls
    below 0 only when wind/solar is curtailed (no other negative bids in the market)."""
    h, _ = run
    c, price = h["market_curtailment_MW"], h["price_model"]
    partly = (c > 1) & (c < h["wind_solar_MW"] - 1)
    if partly.any():
        assert (price[partly] - BID).abs().max() < 0.01
    assert (c[price < 0] > 0).all()


def _uc_run(path):
    """Redispatch run on the unit-commitment market (flag written by n1_redispatch.report since 2026-11-06)."""
    z = np.load(path)
    return "unit_commitment" in z.files and bool(z["unit_commitment"])


N1_RUNS = sorted(p.name.removeprefix("n1_market_dispatch_2025").removesuffix(".npz")
                 for p in GRID.glob("n1_market_dispatch_2025*.npz") if _uc_run(p))


_FLOORS = {}


def _floors(zones=None):
    """Heat-floor groups of the network a run used: a zone run (zones per substation since 2026-11-23) names the blocks
    of a cut cluster per piece ("cluster|zone"), so its groups come from the piece network (2026-11-24: with the
    one-zone groups the DE2 check missed 30 TenneT_North blocks of cut clusters and failed spuriously)."""
    if zones not in _FLOORS:
        from network import build_network
        _FLOORS[zones] = build_network(level="clusters", unit_commitment=True, zones=zones).meta["chp_floor"]
    return _FLOORS[zones]


@pytest.fixture(scope="module")
def floors():
    return _floors()


@pytest.mark.slow
def test_uc_market_keeps_the_heat_floor(floors):
    """The unit-commitment market that the redispatch starts from (n1_redispatch.uc_market cache) meets every heat-floor
    group in every hour, also after its equal-cost blocks are shared out (market_run.share_equal_cost, fixed
    2026-11-06: sharing across TSO nodes had left 50Hertz gas up to 374 MW below its floor)."""
    path = GRID / "market_uc_nbspread_2025.npz"  # the main model's market since 2026-11-09 (price-gap rule)
    if not path.exists():
        pytest.skip("no unit-commitment market cache on disk")
    z = np.load(path, allow_pickle=True)
    p = pd.DataFrame(z["p"], columns=z["blocks"].astype(str))
    worst = max(float((floor.values - p[gens].sum(axis=1).values).max()) for _, gens, floor in floors)
    assert worst < 1.0, f"a heat-floor group is {worst:.0f} MW below its floor in the market"


@pytest.mark.slow
@pytest.mark.parametrize("sfx", N1_RUNS or [None])
def test_redispatch_keeps_the_heat_floor(sfx):
    """After the redispatch every heat-floor group (CHP sum rule per TSO node and fuel) still produces at least its
    floor in every hour, as in the market (redispatch.block_bounds, fixed 2026-11-06)."""
    if sfx is None:
        pytest.skip("no redispatch run with the unit-commitment market on disk")
    zone = re.search(r"_(z\d(?:_[a-z]+)?)$", sfx)
    floors = _floors(zone.group(1) if zone else None)
    mk = np.load(GRID / f"n1_market_dispatch_2025{sfx}.npz")
    pl = np.load(GRID / f"n1_redispatch_plants_2025{sfx}.npz")
    pieces = pd.read_csv(GRID / f"n1_plant_pieces_2025{sfx}.csv")
    block = pieces.loc[pieces["role"] == "market", "block"].reset_index(drop=True)
    net = pd.DataFrame({"hour": pl["hour"], "block": block.loc[pl["piece"]].values, "mw": pl["up"] - pl["down"]})\
        .groupby(["hour", "block"])["mw"].sum().unstack(fill_value=0.0)
    market = pd.DataFrame(mk["p"], index=mk["hour"], columns=mk["block"].astype(str))
    hours = market.index
    worst = 0.0
    for name, gens, floor in floors:
        assert set(gens) <= set(market.columns), f"{name}: blocks missing in the run"
        after = market[gens].sum(axis=1) + net.reindex(index=hours, columns=gens, fill_value=0.0).sum(axis=1)
        worst = max(worst, float((floor.values[hours] - after.values).max()))
    assert worst < 1.0, f"a heat-floor group ends {worst:.0f} MW below its floor"

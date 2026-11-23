"""Zones on the main model's market (scripts/grid/zonal_uc.py, 2026-11-09): German bidding zones in the
unit-commitment market with the price-gap neighbours and flow-based zone exchange. Checked on every full-year zone
market found on disk (zonal_uc_market_2025_<config>.csv and its cache):
- the zone net positions add up to zero every hour (all trade with neighbours is inside them)
- the flow-based limits hold (use <= 1), and zone prices differ only in hours at a limit
- with two zones, the exporting zone at the limit is the cheaper one
- the price-gap rule holds for each neighbour (never more than the measured flow in the direction of the real gap,
  0 where the measured flow ran against it; 2026-11-20)
- no zone imports from a neighbour dearer than the zone or exports to a cheaper one (curve price, 2026-11-20)
- the cache matches the CSV (same prices) and covers the whole year
- dynamic split (2026-11-10): per-zone limits add up to the neighbour's limit, each pair's flow lands only on its own
  lines, and in full-year runs the parts add up, stay within their limits and never transit through a neighbour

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
        dear, cheap = gap > NB_SPREAD_TOL, gap < -NB_SPREAD_TOL  # caps only (2026-11-20): 0 where measured ran against
        assert (model[dear] >= np.minimum(meas[dear], 0) - tol).all(), f"{z}: exported more"
        assert (model[cheap] <= np.maximum(meas[cheap], 0) + tol).all(), f"{z}: imported more"


def test_trade_follows_the_curve_price(run):
    """Lukas's rule (2026-11-20): no zone imports from a neighbour whose curve price is above the zone's price, none
    exports to one whose curve price is below it (per neighbour × German zone link; tolerance = the 0.01 €/MWh split
    tie-breaker + CSV rounding)."""
    _, d, _ = run
    curves = [c for c in d.columns if c.startswith("curve_")]
    zx = [c for c in d.columns if c.startswith("zx_")]
    if not curves or not zx:
        pytest.skip("market from before 2026-11-20 (no curve price stored) or --fixed-shares")
    tol_mw, tol_eur = 1.0, 0.03
    for c in zx:
        nb, zone = c.removeprefix("zx_").split("|")
        x, curve, pz = d[c].values, d[f"curve_{nb}"].values, d[f"price_{zone}"].values
        bad = ((x > tol_mw) & (curve > pz + tol_eur)) | ((x < -tol_mw) & (curve < pz - tol_eur))
        assert not bad.any(), f"{c}: {bad.sum()} hours trade against the price"


def test_cache_matches(run):
    config, d, zones = run
    path = GRID / f"market_uc_nbspread_{config}_2025.npz"
    if not path.exists():
        pytest.skip("cache not on disk (git-ignored)")
    z = np.load(path, allow_pickle=True)
    assert list(z["zones"]) == zones and z["p"].shape[0] == 8760
    assert np.allclose(z["price"], d[[f"price_{q}" for q in zones]].values, atol=0.01)


# dynamic split (2026-11-10): neighbour exchange per German zone chosen by the market
SPLITS = ["z2", "z3_entsoe", "z3_tso", "z4_entsoe", "z4_tso", "z5_entsoe"]


def bus_zones(config: str) -> pd.Series:
    """Zone of every substation (zones per substation, 2026-11-23)."""
    return pd.read_csv(GRID / "zone_configs.csv").set_index("bus_id")[config]


@pytest.mark.parametrize("config", SPLITS)
def test_zone_pairs_add_up(config):
    from zonal_uc import zone_pairs
    from zone_pieces import piece_zone
    nbz = neighbour_zones()
    pr = zone_pairs(piece_zone(config), config)
    assert np.allclose(pr.groupby("nb")["limit_MW"].sum().reindex(nbz.index), nbz["limit_MW"]), \
        "the zone links' limits must add up to the neighbour's exchange limit"
    assert np.allclose(pr.groupby("nb")["share"].sum(), 1.0)
    assert (piece_zone(config).reindex(pr["cluster"]).values == pr["zone"].values).all()


@pytest.mark.parametrize("config", SPLITS)
def test_zone_flow_placement(config):
    """Each pair's flow lands only on that pair's lines and adds up there."""
    from full_grid_flows import zone_flow_placement
    from network import NB_ZONE_OF
    from zonal_uc import zone_pairs
    from zone_pieces import piece_zone
    zone_of = bus_zones(config)  # placement by the zone of each tie's German substation
    ic = pd.read_csv(GRID / "interconnectors_clusters.csv")
    ic["nb_zone"] = [NB_ZONE_OF.get((c, k), c) for c, k in zip(ic["country"], ic["kind"])]
    cols = [x.removeprefix("NB ").replace(" > ", "|") for x in zone_pairs(piece_zone(config), config).index]
    rng = np.random.default_rng(0)
    zf = pd.DataFrame(rng.normal(0, 1000, (5, len(cols))), columns=cols)
    placed = zone_flow_placement(ic, zf, zone_of)
    pair = ic["nb_zone"] + "|" + ic["de_bus"].map(zone_of)
    for c in cols:
        assert np.allclose(placed.loc[:, pair == c].sum(axis=1), zf[c])
    assert (placed.loc[:, ~pair.isin(cols)] == 0).all().all(), "lines of a fixed country got a zone flow"


def test_dynamic_split_adds_up(run):
    """Full-year markets with the dynamic split: per neighbour zone the German zones' parts add up to its exchange,
    and every part stays within its pair's limit (or the measured share where that is larger)."""
    config, d, _ = run
    zx = [c for c in d.columns if c.startswith("zx_")]
    if not zx:
        pytest.skip("market from before the dynamic split (2026-11-10) or --fixed-shares")
    from zonal_uc import cache_key, cache_path, zone_pairs
    from zone_pieces import piece_zone
    if str(np.load(cache_path(config), allow_pickle=True)["key"]) != cache_key(config):
        pytest.skip(f"{config}: market from before the current inputs (zones per substation): rerun zonal_uc.py")
    pr = zone_pairs(piece_zone(config), config)
    nbz = neighbour_zones()
    flows = pd.read_csv(GRID / "border_flows_country_hourly_2025.csv", index_col="time", parse_dates=["time"])
    for nb in nbz.index:
        parts = [c for c in zx if c.removeprefix("zx_").split("|")[0] == nb]
        assert np.allclose(d[parts].sum(axis=1), d[f"exchange_{nb}"], atol=0.1), f"{nb}: parts do not add up"
        meas = (flows[nbz.at[nb, "country"]] * nbz.at[nb, "share"]).reindex(d.index).abs()
        for c in parts:
            r = pr.loc["NB " + c.removeprefix("zx_").replace("|", " > ")]
            lim = np.maximum(r["limit_MW"], meas * r["share"])
            assert (d[c].abs() <= lim + 0.1).all(), f"{c}: beyond the pair's limit"
        if len(parts) > 1:  # no transit through the neighbour: one direction per hour (transit_rules)
            imp, exp = d[parts].clip(lower=0).sum(axis=1), (-d[parts]).clip(lower=0).sum(axis=1)
            assert (np.minimum(imp, exp) <= 1.0).all(), f"{nb}: transit between German zones"

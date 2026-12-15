"""Grid model, main model: cost-based redispatch 2025 on the real substations after the day-ahead market, n-1 on 380 kV
with 120 % after an outage (since 2026-11-05, Lukas).

The day-ahead market ignores the grid. Where its flows exceed what a line may carry, the TSOs change the dispatch:
plants behind the bottleneck go up, plants before it go down or wind and solar are curtailed, at cost (redispatch.py).

Model (per day; days of a block are linked by the change cost, see below)
- Grid: the full grid of full_grid_flows.py (781 substations, 1,019 lines, 153 transformers, DC power flow,
  JAO line corrections). Flow change per branch from voltage angles: Δf = (Δθ_0 − Δθ_1) / x, Kirchhoff's current law
  at every substation.
- Start: the one-zone day-ahead market (network.py: one German node, unit commitment, neighbours at their real price
  with the price-gap rule; uc_market, cached), fixed, and its flows on the full grid: each plant block on its own
  units' substations, the inputs of a cluster on its substations (full_grid_flows.bus_weights).
- Moves: every market block up to its available capacity at its monthly cost, down to its must-run floor or minimum
  load (redispatch.block_bounds); blocks the market kept off may start at their start-up cost per MW (test B, Lukas
  2026-11-06); grid reserve only up (priority markup in the objective); wind on/offshore and solar curtailed at
  CURTAIL_COST (the compensation paid, 46 €/MWh); load shedding at SHED_COST. A block is split over the substations of
  its units by capacity (MaStR grid connection where known, plant_connections.py), and each piece moves on its own.
  Curtailment and shedding per substation by the shares of full_grid_flows.py.
- Change cost CHANGE_COST = 20 €/MW on every hour-to-hour change of a piece's redispatch (Lukas 2026-11-05, calibrated
  on the persistence of the real TSO measures; a solver penalty, not in the reported cost); days are solved in
  contiguous blocks and linked across midnight. Final model, full year (2026-12-15): upward measures at the 49 matched
  sites last 7.2 h on average (c = 0: 4.6 h; real 12.4 h), downward 5.4 h (2.5 h; 9.0 h).
- Limits: every monitored line (lines, not transformers; 220 kV loops unmonitored) ≤ 100 % of its rating without an
  outage (n-0) and, on 380 kV, ≤ N1_LIMIT = 120 % after each screened line outage (n-1: f_l + LODF[l, k] f_k;
  temporary overload until curative measures act), with the curative rule of n1_screening.py (220 kV line, 380 kV
  outage, |LODF| ≥ 0.5 not checked). Constraints are generated iteratively: first the line-outage-hours above the limit
  in the market (worst outage per line and hour), then after each solve the new ones, until none is left. A line the
  redispatch cannot relieve (flow driven by fixed injections) may stay above its limit at SHED_COST per MW (slack);
  such line-hours are reported. BNetzA is only used for validation (validate_bnetza.py).
- With --zones <config> (zone splits, dashboard): the market is the zone market of zonal_uc.py (cache
  market_uc_nbspread_<config>_2025.npz). A plain cost-minimising redispatch would buy back the zonal price difference
  (north up, south down in the hours with a price split), which TSOs do not do, so shifts between zones count as
  countertrading valued at the zonal prices (a MW more in zone z earns −price_z; Lukas 2026-10-28).

Comparisons kept (Lukas 2026-12-01; the others were deleted, in git at 75f9781b: strict n-1, LP market, dynamic line
rating, corridor rules, start-cost and change-cost variants, curtailment ranking, old placement, fixed lignite):
- --flat-limit 0.7 (suffix _flat70): no n-1, every monitored line ≤ 70 % of its rating (the rule of thumb of
  PyPSA-Eur / PyPSA-DE, s_max_pu = 0.7); main model 2026-11-02 to 11-05, the bridge to the PyPSA-DE comparison.
  Loadings in the outputs stay in % of the real rating; "overloaded" means above 70 % × rating.
- --neighbours measured (suffix _nbfixed): every cross-border flow fixed at its measured value instead of trading at
  the neighbours' price (main model until 2026-11-09; own market cache market_uc_2025.npz).
Tests for the thesis text (Lukas 2026-12-15: the thesis quotes these tests, so they run on the final model; both start
from the main market cache and change only the redispatch):
- --n1-voltages 220,380 (suffix _n1v220-380): n-1 with 120 % after an outage also on the 220 kV lines.
- --change-cost 0 (suffix _cc0): no cost on hour-to-hour changes of the redispatch (main model CHANGE_COST = 20).
- --curtail-rank tso (suffix _ranktso): curtailment ranked in the objective at the TSOs' calculatory price for
  renewables valid in each hour (re_rank_price; Redispatch 2.0 minimum factor); the report still values it at
  CURTAIL_COST.
Solver: Gurobi, HiGHS without a licence (lp_solver.py).

Outputs (suffix _every<k> for a sample of every k-th day, _days<list> for test days; times UTC)
- data/processed/grid/n1_redispatch_hourly_2025{sfx}.csv    per cluster and hour: up, down, grid reserve,
                                                             curtailment, shedding [MW]
- data/processed/grid/n1_redispatch_summary_2025{sfx}.csv   totals [TWh, m€] by kind and node, sample and per year
- data/processed/grid/n1_redispatch_by_type_2025{sfx}.csv   volumes [TWh] by kind and plant type / technology
- data/processed/grid/n1_redispatch_lines_2025{sfx}.csv     per monitored line: market n-0 / n-1 overload hours,
                                                             hours at the limit after redispatch, slack hours, mean
                                                             shadow price, most frequent outage
- data/processed/grid/n1_redispatch_vs_bnetza_2023{sfx}.csv per BNetzA 2023 element: hours per year in which a line
                                                             on its path is overloaded in the market under the same
                                                             n-0 / n-1 rule (as n1_screening.py), found when ≥ 100 h
- data/processed/grid/n1_redispatch_constraints_2025{sfx}.npz  (git-ignored) every active constraint: hour, line,
                                                             outage, shadow price, slack (for nodal prices later)
- data/processed/grid/n1_plant_pieces_2025.csv              every block piece (a block's units at one substation)
                                                             and grid-reserve piece: cluster, type, substation and its
                                                             position, capacity, unit names ("" = units spread like
                                                             load, no exact location); index = piece number
- data/processed/grid/n1_nodal_prices_2025{sfx}.csv         per hour and cluster: nodal price (dual of the substation
                                                             balance, load-weighted over the cluster) and the same
                                                             without the shadow prices of slack line-hours; for the
                                                             one-zone run this is the nodal market (dashboard)
- data/processed/grid/n1_line_loading_2025{sfx}.npz       (git-ignored) per hour and monitored line, for the dashboard:
                                                             loading in % of the rating before (market) and after the
                                                             redispatch, n-0 (signed = flow direction bus0 -> bus1) and
                                                             after the worst outage (n-1)
- data/processed/grid/n1_market_dispatch_2025{sfx}.npz    (git-ignored) market dispatch per block and hour (before the
                                                             redispatch) and market curtailment per cluster ×
                                                             technology, for the generation mix per zone (dashboard)
- data/processed/grid/n1_redispatch_plants_2025{sfx}.npz    (git-ignored) per hour and plant, for the dashboard
                                                             (2026-10-28): up / down per market piece, call-off per
                                                             reserve piece, curtailment per substation × technology
                                                             (only moves ≥ MIN_MOVE MW)

Run:  .venv/bin/python scripts/grid/n1_redispatch.py --every 1 --workers 4   (main model, full year ~55 min on
      KiRegio; the one-zone market first with --market-only, Gurobi ~50 min; needs MaStR and plant_connections.py)
      [--every 4] = sample of every 4th day, [--days 0,1] = test days
"""

import argparse
import hashlib
import logging
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import geopandas as gpd
from lp_solver import LP, SOLVER
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from border_capacities import CRS  # noqa: E402
from check_bottlenecks import buses  # noqa: E402
from full_grid_flows import Placer, bus_weights, grid, injections, ptdf, to_matrix  # noqa: E402
from n1_screening import FOUND_H, compare, contingencies, loop_lines, screen  # noqa: E402
from network import (GERMAN_BUS, GRID, NB_PRICES, RE_ERA5, block_label, build_network, conventional_blocks,  # noqa: E402
                     curve_prices, market_exchange, monthly_costs, monthly_fuel_prices, re_offer_extra, read_inputs,
                     uc_params)
from zone_pieces import cluster_of as cluster_of_piece  # noqa: E402
from zone_pieces import merged_zone, piece_weights, piece_zone, shares_from_weights  # noqa: E402
from redispatch import (CURTAIL_COST, CURTAILABLE, EPS, MIN_STABLE, RESERVE_MARKUP, SHED_COST, block_bounds,  # noqa: E402
                        market)
from market_run import market_curtailment  # noqa: E402

TOL = 1.0  # MW above the limit before a line-hour counts as violated
FLAT_LIMIT = 0.7  # comparison --flat-limit (main model 2026-11-02 to 11-05): every monitored line ≤ 70 %, no n-1
# €/MW per hour-to-hour change of a plant piece's redispatch (Lukas 2026-11-05), calibrated so that the model's
# redispatch persistence matches the real TSO measures (every 4th day: up spell 8.1 vs. 9.5 h, turnover 0.21 vs. 0.17;
# down 7.0 vs. 7.0 h, 0.26 vs. 0.26; tested 0 / 5 / 20 / 50)
CHANGE_COST = 20.0
# main model since 2026-11-05 (Lukas): n-1 on 380 kV, lines ≤ 100 % in normal operation and ≤ 120 % after an outage
N1_LIMIT = 1.2
N1_VOLTAGES = "380"
MAX_ROUNDS = 20
HOURS = 24  # one LP per day
MIN_MOVE = 0.1  # MW; smaller moves of a plant piece are not saved for the dashboard

CTX: dict = {}  # model data, set once per worker process


def block_shares(blocks: pd.DataFrame, plants: pd.DataFrame, role: str, rows: pd.DataFrame, load_w: pd.DataFrame,
                 load_share: pd.Series, split_lignite: bool = False) -> pd.DataFrame:
    """Rows block, bus, share: each block of conventional_blocks() over the substations of its own units."""
    units = plants[plants["role"] == role]
    name = block_label(units, split_lignite)  # same names as network.conventional_blocks
    parts = []
    located = units[units["node"] != "unlocated"]
    r = rows[rows["unit"].isin(located.index)]
    parts.append(pd.DataFrame({"block": located.loc[r["unit"], "node"].values + " " + name[r["unit"]].values,
                               "bus": r["bus"].values, "w": r["w"].values}))
    nobus = located[~located.index.isin(rows["unit"])]  # located in a cluster, but no postcode position: like load
    for i, u in nobus.iterrows():
        lw = load_w[load_w["cluster"] == u["node"]]
        parts.append(pd.DataFrame({"block": u["node"] + " " + name[i], "bus": lw["bus"].values,
                                   "w": lw["share"].values * u["p_nom_MW"]}))
    for i, u in units[units["node"] == "unlocated"].iterrows():  # aggregated < 10 MW units: by load everywhere
        lw = load_w.assign(w=load_w["share"] * load_w["cluster"].map(load_share) * u["p_nom_MW"])
        parts.append(pd.DataFrame({"block": lw["cluster"] + " " + name[i], "bus": lw["bus"], "w": lw["w"]}))
    w = pd.concat(parts).groupby(["block", "bus"], as_index=False)["w"].sum()
    cap = w.groupby("block")["w"].sum()
    assert set(cap.index) == set(blocks.index), "blocks and units do not match"
    assert np.allclose(cap[blocks.index], blocks["p_nom_MW"], rtol=1e-6), "block capacity not kept"
    w["share"] = w["w"] / w["block"].map(cap)
    return w.drop(columns="w")


def piece_table(w: pd.DataFrame, blocks: pd.DataFrame, plants: pd.DataFrame, role: str, rows: pd.DataFrame,
                b: pd.DataFrame, split_lignite: bool = False) -> pd.DataFrame:
    """One row per piece (block, bus) of block_shares(): cluster, type, substation, capacity and the names of the
    block's units connected there ("" where the block's units are spread like load, i.e. no exact location)."""
    units = plants[plants["role"] == role]
    located = units[units["node"] != "unlocated"]
    r = rows[rows["unit"].isin(located.index)]
    name = block_label(located, split_lignite)
    at = pd.DataFrame({"block": located.loc[r["unit"], "node"].values + " " + name[r["unit"]].values,
                       "bus": r["bus"].values, "unit": located.loc[r["unit"], "unit"].values})
    names = at.groupby(["block", "bus"])["unit"].agg(lambda u: "; ".join(sorted(set(u))))
    pos = b.set_index("bus_id")[["x", "y"]]
    t = w.reset_index(drop=True).copy()
    t["role"] = role
    t["cluster"] = t["block"].map(blocks["node"])
    t["type"] = t["block"].map(blocks["type"])
    t["p_nom_MW"] = t["share"] * t["block"].map(blocks["p_nom_MW"])
    t["units"] = [names.get((blk, bus), "") for blk, bus in zip(t["block"], t["bus"])]
    t["lon"], t["lat"] = t["bus"].map(pos["x"]), t["bus"].map(pos["y"])
    return t.drop(columns="share")


def uc_market(n, neighbours: str = "measured") -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame | None]:
    """The one-zone market (market_run.solve_uc: one day at a time with look-ahead, Gurobi), cached with its on/off
    status, the wind/solar it curtailed (MW per hour, Germany), its price (fix-and-resolve) and, with the neighbours at
    their price, the exchange per country (else None) in data/processed/grid/market_uc_nbspread_2025.npz
    (neighbours="measured": market_uc_2025.npz; git-ignored). The cache key hashes the UC parameters, the plant table and the market
    code (network.py, market_run.py), with the neighbours at their price also the neighbour prices and flows; delete the file to force a new
    solve."""
    src = [GRID.parents[2] / "data" / "raw" / "grid" / "unit_commitment_params.csv", GRID / "plants_clusters_2025.csv",
           GRID / "entsoe_re_forecast_2025.csv", GRID.parents[2] / "data" / "raw" / "wholesale_DE-LU.csv",
           Path(__file__).with_name("network.py"), Path(__file__).with_name("market_run.py"),
           RE_ERA5]  # regional wind/solar split (2026-11-10: was missing, so a new split would not trigger a re-solve)
    if neighbours != "measured":
        src += [NB_PRICES, GRID / "border_flows_country_hourly_2025.csv", GRID / "interconnectors_clusters.csv"]
    key = hashlib.sha1(b"".join(p.read_bytes() for p in src)).hexdigest()
    path = GRID / ("market_uc_2025.npz" if neighbours == "measured" else f"market_uc_nb{neighbours}_2025.npz")
    if path.exists():
        z = np.load(path, allow_pickle=True)
        if str(z["key"]) == key:
            dispatch = pd.DataFrame(z["p"], index=n.snapshots, columns=z["blocks"])
            n.generators_t.status = pd.DataFrame(z["status"], index=n.snapshots, columns=z["uc"])
            exchange = (pd.DataFrame(z["exchange"], index=n.snapshots, columns=z["countries"])
                        if "exchange" in z else None)
            print(f"unit-commitment market read from {path.name}")
            return (dispatch, pd.Series(z["curt"], index=n.snapshots), pd.Series(z["price"], index=n.snapshots),
                    exchange)
        print(f"{path.name} is out of date (inputs changed): solving again")
    dispatch = market(n)
    status = n.generators_t.status
    curt = market_curtailment(n)["market_curtailment_MW"]
    price = n.buses_t.marginal_price[GERMAN_BUS]
    extra = {}
    exchange = None
    if neighbours != "measured":
        exchange = market_exchange(n)
        nbp = curve_prices(n)  # each neighbour's curve price (its market bus), Lukas 2026-11-20
        extra = dict(exchange=exchange.values, countries=exchange.columns.values, nb_price=nbp.values,
                     nb_exchange=market_exchange(n, by="zone")[nbp.columns].values, nb_zones=nbp.columns.values)
    np.savez_compressed(path, key=key, p=dispatch.values, blocks=dispatch.columns.values, status=status.values,
                        uc=status.columns.values, curt=curt.values, price=price.values, **extra)
    return dispatch, curt, price, exchange


def uc_zone_market(n, config: str) -> tuple:
    """Zone runs on the main model's market (since 2026-11-09, Lukas): the zone market of zonal_uc.py (unit commitment,
    neighbours with the price-gap rule, flow-based zone exchange), read from its cache market_uc_nbspread_<config>_2025.npz
    (solved on the Mac with Gurobi). Sets the on/off status on n; returns dispatch per block, the wind/solar the market
    curtailed per zone, zone prices, net positions, the exchange per country, the number of CNECs and (dynamic split,
    2026-11-10; None for caches before it) the exchange per neighbour zone × German zone."""
    from zonal_uc import cache_key, cache_path  # zonal_uc imports this module
    path = cache_path(config)
    if not path.exists():
        raise SystemExit(f"{path.name} missing: run scripts/grid/zonal_uc.py --config {config} on the Mac (Gurobi)")
    z = np.load(path, allow_pickle=True)
    if str(z["key"]) != cache_key(config):
        raise SystemExit(f"{path.name} is out of date (inputs changed): rerun zonal_uc.py --config {config}")
    idx = n.snapshots
    n.generators_t.status = pd.DataFrame(z["status"], index=idx, columns=z["uc"])
    zones = list(z["zones"])
    print(f"zone market ({config}) read from {path.name}")
    return (pd.DataFrame(z["p"], index=idx, columns=z["blocks"]),
            pd.DataFrame(z["curt_zone"], index=idx, columns=zones), pd.DataFrame(z["price"], index=idx, columns=zones),
            pd.DataFrame(z["net_position"], index=idx, columns=zones),
            pd.DataFrame(z["exchange"], index=idx, columns=z["countries"]), int(z["n_cnec"]),
            pd.DataFrame(z["exchange_zone"], index=idx, columns=z["zone_links"]) if "exchange_zone" in z else None)


def build_context(min_stable: dict, n1_limit: float = N1_LIMIT, n1_voltages: tuple | None = (380,),
                  zones: str | None = None, flat_limit: float | None = None, neighbours: str = "spread") -> dict:
    """All inputs of the daily LPs as numpy arrays (hours × ...). zones: start from the zone market of zonal_uc.py
    (zone per substation, clusters cut by a zone border split into zone pieces, zone_pieces.py)."""
    t0 = time.time()
    assert not zones or neighbours == "spread", "zone runs: neighbours at their real price (zonal_uc.py)"
    n = build_network(neighbours=neighbours, zones=zones)
    uc_zone, exchange_zone, exchange_nb = None, None, None
    if zones:
        dispatch, uc_curt, zprice, znp, exchange, n_cnec, exchange_zone = uc_zone_market(n, zones)
        uc_zone = dict(price=zprice, net_position=znp, n_cnec=n_cnec)
    else:
        dispatch, uc_curt, _, exchange = uc_market(n, neighbours)
        if exchange is not None:  # per neighbour price zone (DK1 / DK2 on their own ties, 2026-11-23)
            zc = np.load(GRID / f"market_uc_nb{neighbours}_2025.npz", allow_pickle=True)
            exchange_nb = pd.DataFrame(zc["nb_exchange"], index=n.snapshots, columns=zc["nb_zones"])
    p_set, p_min, p_max, cost = block_bounds(n, dispatch, min_stable)
    print(f"market run done after {time.time() - t0:.0f} s")
    # test B (Lukas 2026-11-06): a block the market kept off pays its start-up cost per MW started (PyPSA-Eur values,
    # unit_commitment_params.csv) on every increase of its redispatch, on top of the change cost
    on = n.generators_t.status.reindex(index=dispatch.index, columns=dispatch.columns).fillna(1.0) > 0.5
    per_mw = n.generators.loc[dispatch.columns, "carrier"].map(uc_params()["start_up_cost_EUR_per_MW"]).fillna(0.0)
    start_cost = (~on).values * per_mw.values[None, :]

    series, plants, _ = read_inputs()
    clusters = sorted(series["load"].columns)
    load = series["load"][clusters]
    load_share = load.sum() / load.sum().sum()
    b = buses()
    branches, bus_list, merged = grid(b)
    placer = Placer(b, bus_list, merged)
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)
    weights = bus_weights(placer, areas, pd.read_csv(GRID / "plants_clusters_2025.csv", dtype={"plz": str}))
    bus_zone_s = merged_zone(zones, merged, bus_list) if zones else None  # zone per model bus (substation)
    # fixed inputs (load, wind / solar feed-in, imports) are placed per cluster: the same as per piece, since a piece's
    # series is the cluster series times its share and its weights are the cluster's weights renormalised
    p_fixed, _, times = injections(weights, bus_list, b, merged, flows=exchange, zone_flows=exchange_zone,
                                   flows_zone=exchange_nb if exchange_zone is None else None,
                                   zone_of=bus_zone_s if exchange_zone is not None else None)
    # what the market decides per piece (plant blocks, curtailment per zone) is placed with the piece weights
    if zones:
        from zone_pieces import SHARES, cut_clusters
        keys = [k for k in weights if k != "unit_rows"]
        mine = shares_from_weights(weights, zones, merged, keys)
        mine = mine[mine["cluster"].isin(cut_clusters(zones))].sort_values(["key", "cluster", "piece"])
        theirs = pd.read_csv(SHARES).query("config == @zones").sort_values(["key", "cluster", "piece"])
        assert (mine[["key", "cluster", "piece"]].values == theirs[["key", "cluster", "piece"]].values).all() and \
            np.allclose(mine["share"].values, theirs["share"].values, atol=1e-9), \
            "zone pieces of the redispatch differ from the market's (rerun zone_pieces.py, then zonal_uc.py)"
        series_p, plants, _ = read_inputs(zones=zones)
        weights_p = piece_weights(weights, zones, merged)
        pieces_l = sorted(series_p["load"].columns)
        load_share_p = series_p["load"][pieces_l].sum() / series_p["load"][pieces_l].sum().sum()
        print(f"zone pieces ({zones}): {len(cut_clusters(zones))} clusters cut, {len(pieces_l)} pieces; shares match "
              f"the market's")
    else:
        series_p, weights_p, pieces_l, load_share_p = series, weights, clusters, load_share
    assert (times == p_set.index).all()
    load_w = weights["load"]
    bi = {bus: j for j, bus in enumerate(bus_list)}

    pieces = []

    def piece_matrix(blocks, role, split=False):
        w = block_shares(blocks, plants, role, weights_p["unit_rows"], weights_p["load"], load_share_p, split)
        w = w[w["share"] > 1e-9]
        pieces.append(piece_table(w, blocks, plants, role, weights_p["unit_rows"], b, split))
        bk = {blk: i for i, blk in enumerate(blocks.index)}
        return w["block"].map(bk).values, w["bus"].map(bi).values, w["share"].values

    market_blocks = conventional_blocks(plants, "market", load_share_p, split_lignite=True)
    conv = list(dispatch.columns)
    assert set(conv) == set(market_blocks.index)
    market_blocks = market_blocks.loc[conv]
    pb, pj, ps = piece_matrix(market_blocks, "market", True)
    reserve = conventional_blocks(plants, "grid_reserve", load_share_p)
    rb, rj, rs = piece_matrix(reserve, "grid_reserve")
    r_cost = monthly_costs(reserve, monthly_fuel_prices()).loc[times.month].values  # hours × reserve blocks

    # wind/solar the market curtailed (stopped at the bid), per cluster and technology; one total per hour (per zone
    # in zone runs) from the market, shared out in proportion to the feed-in (all bid the same, so the solver's choice
    # of place is arbitrary). It leaves the injections, and the redispatch cannot switch it back on. Wind/solar offer =
    # feed-in + what stopped in reality at low prices (network.re_offer_extra); the market curtailment is taken from it
    curt_mkt = np.zeros((len(times), len(pieces_l), len(CURTAILABLE)))  # per piece (= per cluster in one zone)
    ex = re_offer_extra(series)
    extra = np.stack([ex[t].reindex(columns=clusters, fill_value=0).values for t in CURTAILABLE], axis=2)
    ex_p = re_offer_extra(series_p)
    feed = np.stack([series_p[t].reindex(columns=pieces_l, fill_value=0).values.clip(min=0) + ex_p[t].reindex(
        columns=pieces_l, fill_value=0).values for t in CURTAILABLE], axis=2)
    if uc_zone is None:  # one zone: one total per hour
        tot = feed.sum(axis=(1, 2))[:, None, None]
        curt_mkt = feed * np.divide(uc_curt.values[:, None, None], tot, out=np.zeros_like(tot), where=tot > 0)
    else:  # zone runs: each zone's curtailment shared over its own pieces
        zone_of_c = piece_zone(zones).reindex(pieces_l).values
        for zname in uc_curt.columns:
            inz = zone_of_c == zname
            tot = feed[:, inz].sum(axis=(1, 2))[:, None, None]
            curt_mkt[:, inz] = feed[:, inz] * np.divide(uc_curt[zname].values[:, None, None], tot,
                                                       out=np.zeros_like(tot), where=tot > 0)
        uc_curt = uc_curt.sum(axis=1)
    assert np.allclose(curt_mkt.sum(axis=(1, 2)), uc_curt.values, atol=1e-3), "market curtailment above the offer"
    print(f"wind/solar offered beyond the feed-in {extra.sum() / 1e6:.2f} TWh, market curtailment "
          f"{curt_mkt.sum() / 1e6:.2f} TWh in {(uc_curt > 1).sum()} hours")
    extra_bus = [extra[:, :, k] @ to_matrix(weights[t], load_w, clusters, bus_list) for k, t in enumerate(CURTAILABLE)]
    curt_bus = [curt_mkt[:, :, k] @ to_matrix(weights_p[t], weights_p["load"], pieces_l, bus_list)
                for k, t in enumerate(CURTAILABLE)]
    curt_mkt_piece = curt_mkt  # per piece (the dashboard's generation mix per zone)
    if zones:  # outputs per cluster: pieces summed back to their cluster
        agg = np.zeros((len(pieces_l), len(clusters)))
        agg[np.arange(len(pieces_l)), [clusters.index(c) for c in cluster_of_piece(pieces_l)]] = 1.0
        curt_mkt = np.einsum("hpk,pc->hck", curt_mkt, agg)
    p_fixed = p_fixed + sum(extra_bus) - sum(curt_bus)

    # market dispatch on the substations and its flows (as n1_screening.py)
    W = sp.csr_matrix((ps, (pb, pj)), shape=(len(conv), len(bus_list)))
    p0 = p_fixed + (W.T @ p_set.values.T).T
    gap = p0.sum(axis=1)
    print(f"balance of the market injections: mean |sum| {np.abs(gap).mean():.1f} MW, max {np.abs(gap).max():.1f} MW")
    h = ptdf(branches, bus_list)
    f0 = p0 @ h.T - np.outer(gap, h[:, 0])
    mon, outages, m = contingencies(branches, bus_list, h, loop_lines())
    if n1_voltages:  # n-1 only on these voltages: the other lines keep their n-0 flow after any outage
        m[~np.isin(branches["voltage"].values[mon], n1_voltages)] = 0.0
    n0_limit = np.full(len(branches), 1.0 if flat_limit is None else flat_limit)
    if flat_limit is not None:  # flat rule instead of n-1: no outage moves flow, every line ≤ flat_limit × rating
        m[:] = 0.0
    n1_lim = np.full(len(branches), n1_limit)  # after an outage, per branch

    curt = np.stack([series[t].reindex(columns=clusters, fill_value=0).values.clip(min=0)
                     @ to_matrix(weights[t], load_w, clusters, bus_list) + extra_bus[k] - curt_bus[k]
                     for k, t in enumerate(CURTAILABLE)], axis=2).clip(min=0)
    shed = load.values @ to_matrix(load_w, load_w, clusters, bus_list)
    rating_t = branches["s_nom"].values[None, :].astype(np.float32) * np.ones((len(times), 1), dtype=np.float32)
    cluster_of = b.assign(bus=b["bus_id"].map(lambda x: merged.get(x, x))).groupby("bus")["cluster"].first()\
        .reindex(bus_list).values

    zonal = None
    if uc_zone is not None:  # zone market of zonal_uc.py (already the starting dispatch above)
        assert n1_voltages == (380,), "zone runs use the CNECs of the one-zone n-1 run on 380 kV"
        zl = list(uc_zone["price"].columns)
        zi = {z: i for i, z in enumerate(zl)}
        nh = len(times)
        zonal = dict(zones=zl, parts=[dict(hours=np.arange(nh), price=uc_zone["price"].values,
                                           net_position=uc_zone["net_position"].values, scarcity=np.zeros((nh, len(zl))))],
                     curt_mkt=curt_mkt, n_cnec=uc_zone["n_cnec"], price=uc_zone["price"].values,
                     bus_zone=np.array([zi[z] for z in bus_zone_s]))
    print(f"{len(conv)} market blocks in {len(pb)} pieces, {len(reserve)} reserve blocks in {len(rb)} pieces, "
          f"{len(bus_list)} substations, {len(branches)} branches, {len(mon)} monitored lines, {len(outages)} "
          f"outages; context ready after {time.time() - t0:.0f} s")
    return dict(
        times=times, bus_list=bus_list, b=b, merged=merged, n1_limit=n1_lim,  # per branch
        n0_limit=n0_limit,  # per branch
        branches=branches[["line_id", "kind", "bus0", "bus1", "voltage", "s_nom", "length"]],
        x=branches["x_ohm"].values, b0=branches["bus0"].map(bi).values, b1=branches["bus1"].map(bi).values,
        f0=f0, p0=p0, mon=mon, outages=outages, m=m.astype(np.float32), rating=branches["s_nom"].values,
        rating_t=rating_t, zonal=zonal, curt_mkt=curt_mkt, start_cost=start_cost, h=h.astype(np.float32),
        curt_mkt_piece=curt_mkt_piece, pieces_list=pieces_l,
        market_p=p_set.values.astype(np.float32),
        load_m=to_matrix(load_w, load_w, clusters, bus_list), clusters=clusters,
        blocks=market_blocks[["node", "type", "p_nom_MW"]], pb=pb, pj=pj, ps=ps,
        up_room=(p_max - p_set).clip(lower=0).values, down_room=(p_set - p_min).clip(lower=0).values,
        cost=cost.values, reserve=reserve[["node", "type", "p_nom_MW"]], rb=rb, rj=rj, rs=rs, r_cost=r_cost,
        curt=curt, shed=shed, pieces=pd.concat(pieces, ignore_index=True), cluster_of=cluster_of,
        change_cost=CHANGE_COST)


def init_worker(ctx: dict) -> None:
    CTX.update(ctx)
    logging.getLogger("highspy").setLevel(logging.WARNING)


def re_rank_price(times: pd.DatetimeIndex) -> np.ndarray:
    """TSOs' calculatory price for curtailing renewables [€/MWh] valid in each hour (test --curtail-rank tso; restored
    from af32196c on 2026-12-15). netztransparenz.de, Redispatch 2.0: derived from the minimum factor, so renewables
    are curtailed only when that is several times more effective than conventional redispatch
    (data/raw/grid/redispatch_calculatory_prices.csv, column price_re: 325.8 €/MWh until Sep 2025, 942.8 from Oct)."""
    cp = pd.read_csv(GRID.parents[2] / "data" / "raw" / "grid" / "redispatch_calculatory_prices.csv",
                     parse_dates=["valid_from", "valid_to"])
    t = pd.DatetimeIndex(times)
    t = t.tz_localize(None) if t.tz is not None else t
    out = np.full(len(t), np.nan)
    for _, r in cp.iterrows():
        out[(t >= r["valid_from"]) & (t < r["valid_to"] + pd.Timedelta(days=1))] = r["price_re"]
    assert not np.isnan(out).any(), "no calculatory price for some hours"
    return out


class DayLP:
    """Redispatch LP of one day: column blocks per hour, rows = KCL per substation + flow definition per branch."""

    def __init__(self, hours: np.ndarray, curtail_cost: float, prev: np.ndarray | None = None):
        c = CTX
        self.hours = hours
        nT, nJ, nL = len(hours), len(c["bus_list"]), len(c["x"])
        nP, nR, nK = len(c["pb"]), len(c["rb"]), len(CURTAILABLE)
        # columns per hour: up (P), down (P), reserve (R), curtailment (J × K), shedding (J), angle (J), flow (L)
        self.off = dict(up=0, down=nP, res=2 * nP, curt=2 * nP + nR, shed=2 * nP + nR + nJ * nK)
        self.off["theta"] = self.off["shed"] + nJ
        self.off["flow"] = self.off["theta"] + nJ
        self.nc = self.off["flow"] + nL
        self.nT, self.nJ, self.nL, self.nP, self.nR, self.nK = nT, nJ, nL, nP, nR, nK

        # one hour: KCL rows (J): Σ_l A[l, j] Δf_l − Δp_j = 0; flow rows (L): Δf_l − (θ_0 − θ_1) / x = 0
        o = self.off
        r, cl, v = [], [], []

        def add(rows, cols, vals):
            r.append(np.asarray(rows)), cl.append(np.asarray(cols)), v.append(np.broadcast_to(vals, len(rows)))
        L = np.arange(nL)
        add(c["b0"], o["flow"] + L, 1.0)
        add(c["b1"], o["flow"] + L, -1.0)
        P = np.arange(nP)
        add(c["pj"], o["up"] + P, -1.0)
        add(c["pj"], o["down"] + P, 1.0)
        add(c["rj"], o["res"] + np.arange(nR), -1.0)
        J = np.arange(nJ)
        for k in range(nK):
            add(J, o["curt"] + J * nK + k, 1.0)
        add(J, o["shed"] + J, -1.0)
        bl = 1 / c["x"]
        add(nJ + L, o["flow"] + L, 1.0)
        add(nJ + L, o["theta"] + c["b0"], -bl)
        add(nJ + L, o["theta"] + c["b1"], bl)
        one = sp.csc_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(cl))), shape=(nJ + nL, self.nc))
        a = sp.block_diag([one] * nT, format="csc")

        # test B: start cost per MW of blocks off in the market; in the first hour of a day without a previous day it
        # sits on the up column (no change variable there), else on the change variables below
        sc0 = c["start_cost"][hours[0], c["pb"]]
        lo, hi, cost = [], [], []
        for i, t in enumerate(hours):
            col_lo = np.zeros(self.nc)
            col_hi = np.zeros(self.nc)
            cc = np.zeros(self.nc)
            col_hi[o["up"]:o["up"] + nP] = c["up_room"][t, c["pb"]] * c["ps"]
            col_hi[o["down"]:o["down"] + nP] = c["down_room"][t, c["pb"]] * c["ps"]
            col_hi[o["res"]:o["res"] + nR] = c["reserve"]["p_nom_MW"].values[c["rb"]] * c["rs"]
            col_hi[o["curt"]:o["shed"]] = c["curt"][t].ravel()
            col_hi[o["shed"]:o["theta"]] = c["shed"][t].clip(min=0)
            col_lo[o["theta"]:] = -np.inf
            col_hi[o["theta"]:] = np.inf
            col_lo[o["theta"]] = col_hi[o["theta"]] = 0.0  # reference angle (PTDF slack bus)
            cc[o["up"]:o["up"] + nP] = c["cost"][t, c["pb"]] + EPS + (sc0 if i == 0 and prev is None else 0.0)
            cc[o["down"]:o["down"] + nP] = -(c["cost"][t, c["pb"]] - EPS)
            cc[o["res"]:o["res"] + nR] = c["r_cost"][t, c["rb"]] + RESERVE_MARKUP
            rank = c.get("curt_rank")  # test --curtail-rank tso: objective only, the report values it at curtail_cost
            cc[o["curt"]:o["shed"]] = (curtail_cost if rank is None else rank[t]) + EPS
            cc[o["shed"]:o["theta"]] = SHED_COST
            if c.get("zonal"):
                # shifts between zones allowed, valued at the zonal prices (countertrading): a MW more in zone z
                # earns −price_z, so buying back the zonal price difference no longer pays
                pz = c["zonal"]["price"][t][c["zonal"]["bus_zone"]]  # per substation
                cc[o["up"]:o["up"] + nP] -= pz[c["pj"]]
                cc[o["down"]:o["down"] + nP] += pz[c["pj"]]
                cc[o["res"]:o["res"] + nR] -= pz[c["rj"]]
                cc[o["curt"]:o["shed"]] += np.repeat(pz, nK)
                cc[o["shed"]:o["theta"]] -= pz
            lo.append(col_lo), hi.append(col_hi), cost.append(cc)

        self.lp = LP(a, np.concatenate(cost), np.concatenate(lo), np.concatenate(hi), np.zeros(a.shape[0]),
                     np.zeros(a.shape[0]))  # Gurobi, or HiGHS without a licence (lp_solver.py)
        self.n_base_cols, self.n_base_rows = a.shape[1], a.shape[0]
        # change cost (CHANGE_COST, Lukas 2026-11-05): c €/MW on every change of a plant piece's redispatch
        # (up − down) from one hour to the next, against plants taking turns hour by hour; a solver penalty only,
        # not part of the reported redispatch cost. Columns and rows sit between the base model and the line rows.
        self.n_extra_cols = self.n_extra_rows = 0
        ccost = c["change_cost"]
        assert ccost >= 0  # c = 0 keeps the change columns: the start cost (test B) sits on the increase columns
        if nT > 1:
            n = (nT - 1) * nP
            t, i, q = np.repeat(np.arange(1, nT), nP), np.tile(P, nT - 1), np.arange(n)
            inc = ccost + c["start_cost"][hours[t], c["pb"][i]]  # test B: + start cost per MW of blocks off
            first = self.lp.add_cols(2 * n, np.concatenate([inc, np.full(n, ccost)]), np.zeros(2 * n),
                                     np.full(2 * n, np.inf))
            nc = self.nc
            cols = np.stack([t * nc + o["up"] + i, t * nc + o["down"] + i, (t - 1) * nc + o["up"] + i,
                             (t - 1) * nc + o["down"] + i, first + q, first + n + q], axis=1)
            # r_t − r_{t−1} − increase + decrease = 0, with r = up − down
            self.lp.add_rows(np.zeros(n), np.zeros(n), np.arange(n) * 6, cols.ravel(),
                             np.tile([1.0, -1.0, -1.0, 1.0, -1.0, 1.0], n))
            self.n_extra_cols, self.n_extra_rows = 2 * n, n
        if prev is not None:  # link to the previous day: r_0 − r_prev − increase + decrease = 0
            first = self.lp.add_cols(2 * nP, np.concatenate([ccost + sc0, np.full(nP, ccost)]), np.zeros(2 * nP),
                                     np.full(2 * nP, np.inf))
            cols = np.stack([o["up"] + P, o["down"] + P, first + P, first + nP + P], axis=1)
            self.lp.add_rows(prev, prev, np.arange(nP) * 4, cols.ravel(), np.tile([1.0, -1.0, -1.0, 1.0], nP))
            self.n_extra_cols += 2 * nP
            self.n_extra_rows += nP
        self.cons: list[tuple] = []  # (hour index, line, outage or -1), in the order of their rows and slacks

    def add(self, cons: list[tuple]) -> None:
        """Add constraints (hour index, monitored line, outage or -1): |f0 + Δf_l + LODF Δf_k| ≤ rating + slack."""
        c, o = CTX, self.off
        n = len(cons)
        first_slack = self.lp.add_cols(n, np.full(n, SHED_COST), np.zeros(n), np.full(n, np.inf))
        lo, hi, starts, idx, val = [], [], [], [], []
        mi = {l: i for i, l in enumerate(c["mon"])}
        ki = {k: i for i, k in enumerate(c["outages"])}
        for q, (ti, l, k) in enumerate(cons):
            t = self.hours[ti]
            base = ti * self.nc + o["flow"]
            const = c["f0"][t, l]
            cols, vals = [base + l], [1.0]
            if k >= 0:
                lodf = float(c["m"][mi[l], ki[k]])
                const += lodf * c["f0"][t, k]
                cols.append(base + k), vals.append(lodf)
            r = float(c["rating_t"][t, l]) * (c["n1_limit"][l] if k >= 0 else c["n0_limit"][l])
            for sign in (1.0, -1.0):  # sign × flow − slack ≤ rating − sign × const
                starts.append(len(idx))
                idx += cols + [first_slack + q]
                val += [sign * x for x in vals] + [-1.0]
                lo.append(-np.inf), hi.append(r - sign * const)
        self.lp.add_rows(lo, hi, starts, idx, val)
        self.cons += cons

    def flows(self, x: np.ndarray) -> np.ndarray:
        o = self.off
        df = x[:self.nT * self.nc].reshape(self.nT, self.nc)[:, o["flow"]:o["flow"] + self.nL]
        return CTX["f0"][self.hours] + df

    def solve(self) -> np.ndarray:
        # warm start from the previous basis; on numerical trouble solved again from scratch (lp_solver.py)
        return self.lp.solve(f"day starting {CTX['times'][self.hours[0]]}")


def violations(f: np.ndarray, known: set, hours: np.ndarray) -> list[tuple]:
    """New (hour index, line, outage) above the limit: n-0, then per line and hour the worst n-1 outage."""
    c = CTX
    mon = c["mon"]
    rating = c["rating_t"][hours][:, mon]
    out = []
    n0 = np.abs(f[:, mon]) > c["n0_limit"][mon] * rating + TOL
    for ti, j in zip(*np.nonzero(n0)):
        if (ti, mon[j], -1) not in known:
            out.append((ti, int(mon[j]), -1))
    post, worst = screen(f[:, mon].astype(np.float32), f[:, c["outages"]].astype(np.float32),
                         np.ones(len(mon), dtype=np.float32), c["m"])  # flow after the worst outage [MW]
    for ti, j in zip(*np.nonzero(post > c["n1_limit"][mon] * rating + TOL)):
        key = (ti, int(mon[j]), int(c["outages"][worst[ti, j]]))
        if key not in known and not n0[ti, j]:
            out.append(key)
    return out


def solve_block(args: tuple) -> list[dict]:
    """Days of one contiguous block in order, each linked to the previous day's last hour by the change cost
    (2026-11-05: before, every day started free, so plants took turns at midnight). warm: days solved only to start
    the link (the previous block's last day), their results are dropped."""
    days, curtail_cost, warm = args
    out, prev, last = [], None, None
    for d in days:
        part = solve_day((d, curtail_cost, prev if last == d - 1 else None))
        prev, last = part.pop("r_last"), d
        if d not in warm:
            out.append(part)
    return out


def blocks_of(days: list, n_blocks: int) -> list[tuple]:
    """Split days into contiguous blocks; each block after the first starts with its previous day as warm-up when
    that day is in the run (consecutive days only, so samples such as every 4th day stay unlinked)."""
    chunks = [list(a) for a in np.array_split(days, min(n_blocks, len(days))) if len(a)]
    out = []
    for ch in chunks:
        warm = [ch[0] - 1] if ch[0] - 1 in days else []
        out.append((warm + ch, set(warm)))
    return out


def solve_day(args: tuple) -> dict:
    day, curtail_cost = args[:2]
    prev = args[2] if len(args) > 2 else None
    c = CTX
    t0 = time.time()
    hours = np.arange(day * HOURS, min((day + 1) * HOURS, len(c["times"])))
    lp = DayLP(hours, curtail_cost, prev)
    f_market = c["f0"][hours]
    first = violations(f_market, set(), hours)
    market_n0 = int(sum(1 for _, _, k in first if k < 0))
    if first:
        lp.add(first)
    rounds = 0
    while True:
        x = lp.solve()
        rounds += 1
        new = violations(lp.flows(x), set(lp.cons), hours)
        if not new:
            break
        assert rounds < MAX_ROUNDS, f"day {day}: still {len(new)} new violations after {MAX_ROUNDS} rounds"
        lp.add(new)
    o, nT, nc = lp.off, lp.nT, lp.nc
    xs = x[:nT * nc].reshape(nT, nc)
    all_dual = lp.lp.row_dual()
    row_dual = all_dual[lp.n_base_rows + lp.n_extra_rows:]  # line rows (after the change-cost rows)
    slack = x[nT * nc + lp.n_extra_cols:]
    cons = np.array(lp.cons, dtype=np.int64).reshape(-1, 3) if lp.cons else np.zeros((0, 3), dtype=np.int64)
    dual = row_dual[0::2] - row_dual[1::2] if len(row_dual) else row_dual  # upper minus lower direction
    f_after = lp.flows(x)
    # nodal prices: dual of the KCL row of every substation (= marginal cost of 1 MW more load there); then the same
    # without the shadow prices of line-hours held over their limit by the slack (lines no dispatch can relieve;
    # their penalty would enter the prices as spikes of ±1,000 €/MWh, e.g. Munich)
    base = all_dual[:lp.n_base_rows].reshape(nT, -1)
    lmp = -base[:, :lp.nJ]
    mi, ki = {l: i for i, l in enumerate(c["mon"])}, {k: i for i, k in enumerate(c["outages"])}
    sens = np.zeros((len(cons), lp.nJ))  # constraint × substation: change of the constrained flow per MW injected
    for q, (ti, l, k) in enumerate(cons):
        sens[q] = c["h"][l] + (c["m"][mi[l], ki[k]] * c["h"][k] if k >= 0 else 0.0)
    contrib = np.zeros((nT, lp.nJ))
    np.add.at(contrib, cons[:, 0], dual[:, None] * sens) if len(cons) else None
    slack_q = slack > TOL
    contrib_slack = np.zeros((nT, lp.nJ))
    np.add.at(contrib_slack, cons[slack_q, 0], dual[slack_q, None] * sens[slack_q]) if slack_q.any() else None
    lam = lmp[:, 0]  # reference substation (PTDF column 0)
    resid = np.abs(lmp - (lam[:, None] + contrib)).max() if len(cons) else 0.0
    lmp_clean = lmp - contrib_slack
    up = np.zeros((nT, len(c["blocks"])))
    down = np.zeros_like(up)
    np.add.at(up.T, c["pb"], xs[:, o["up"]:o["up"] + lp.nP].T)
    np.add.at(down.T, c["pb"], xs[:, o["down"]:o["down"] + lp.nP].T)
    res = np.zeros((nT, len(c["reserve"])))
    np.add.at(res.T, c["rb"], xs[:, o["res"]:o["res"] + lp.nR].T)
    bus = {k: np.zeros((nT, lp.nJ)) for k in ("up", "down", "grid_reserve")}
    np.add.at(bus["up"].T, c["pj"], xs[:, o["up"]:o["up"] + lp.nP].T)
    np.add.at(bus["down"].T, c["pj"], xs[:, o["down"]:o["down"] + lp.nP].T)
    np.add.at(bus["grid_reserve"].T, c["rj"], xs[:, o["res"]:o["res"] + lp.nR].T)
    bus["curtail"] = xs[:, o["curt"]:o["shed"]].reshape(nT, lp.nJ, lp.nK)
    bus["shed"] = xs[:, o["shed"]:o["theta"]]
    pu, pd_ = xs[:, o["up"]:o["up"] + lp.nP], xs[:, o["down"]:o["down"] + lp.nP]
    th, tp = np.nonzero((pu >= MIN_MOVE) | (pd_ >= MIN_MOVE))
    rh, rp = np.nonzero(xs[:, o["res"]:o["res"] + lp.nR] >= MIN_MOVE)
    ch, cj, ck = np.nonzero(bus["curtail"] >= MIN_MOVE)
    plant = dict(hour=th + hours[0], piece=tp, up=pu[th, tp], down=pd_[th, tp],
                 r_hour=rh + hours[0], r_piece=rp, r_mw=xs[:, o["res"]:o["res"] + lp.nR][rh, rp],
                 c_hour=ch + hours[0], c_bus=cj, c_tech=ck, c_mw=bus["curtail"][ch, cj, ck])
    print(f"day {day:3d} ({c['times'][hours[0]]:%Y-%m-%d}): price check {resid:.3f} €/MWh, {len(first):5d} market "
          f"violations ({market_n0} n-0), "
          f"{rounds} rounds, {len(lp.cons):5d} constraints, slack {slack.sum():8.1f} MW, {time.time() - t0:5.1f} s",
          flush=True)
    return dict(hours=hours, up=up, down=down, res=res, bus=bus, cons=np.column_stack([cons[:, 0] + hours[0],
                cons[:, 1:]]) if len(cons) else cons, dual=dual, slack=slack, f_after=f_after, rounds=rounds,
                market_cons=len(first), plant=plant,
                price=lmp @ c["load_m"].T, price_clean=lmp_clean @ c["load_m"].T, lmp_resid=resid,
                r_last=xs[-1, o["up"]:o["up"] + lp.nP] - xs[-1, o["down"]:o["down"] + lp.nP])


def report(ctx: dict, parts: list[dict], curtail_cost: float, sfx: str) -> None:
    c = ctx
    hours = np.concatenate([p["hours"] for p in parts])
    scale = len(c["times"]) / len(hours)
    times = c["times"][hours]
    cost = c["cost"][hours]
    up = np.concatenate([p["up"] for p in parts])
    down = np.concatenate([p["down"] for p in parts])
    res = np.concatenate([p["res"] for p in parts])
    bus = {k: np.concatenate([p["bus"][k] for p in parts]) for k in parts[0]["bus"]}
    blocks, reserve = c["blocks"], c["reserve"]

    # per cluster and hour
    cl = pd.Series(c["cluster_of"])
    hourly = {k: pd.DataFrame(v.sum(axis=2) if v.ndim == 3 else v, index=times).T.groupby(cl.values).sum().T
              for k, v in bus.items()}
    h = pd.concat(hourly, axis=1).stack(future_stack=True).rename_axis(["time_utc", "cluster"]).reset_index()
    h.set_index(["time_utc", "cluster"]).round(1).to_csv(GRID / f"n1_redispatch_hourly_2025{sfx}.csv")

    # totals by node (TSO area) and kind
    node = blocks["node"].str.rsplit("_", n=1).str[0]
    rnode = reserve["node"].str.rsplit("_", n=1).str[0]
    bnode = cl.str.rsplit("_", n=1).str[0].values
    curt_total = bus["curtail"].sum(axis=(0, 2))
    twh = pd.DataFrame({
        "up": pd.Series(up.sum(axis=0)).groupby(node.values).sum(),
        "down": pd.Series(down.sum(axis=0)).groupby(node.values).sum(),
        "grid_reserve": pd.Series(res.sum(axis=0)).groupby(rnode.values).sum(),
        "curtail": pd.Series(curt_total).groupby(bnode).sum(),
        "shed": pd.Series(bus["shed"].sum(axis=0)).groupby(bnode).sum()}).fillna(0) / 1e6
    eur = pd.DataFrame({
        "up": pd.Series((up * cost).sum(axis=0)).groupby(node.values).sum(),
        "down": -pd.Series((down * cost).sum(axis=0)).groupby(node.values).sum(),
        "grid_reserve": pd.Series((res * c["r_cost"][hours]).sum(axis=0)).groupby(rnode.values).sum(),
        "curtail": pd.Series(curt_total * curtail_cost).groupby(bnode).sum(),
        "shed": pd.Series(bus["shed"].sum(axis=0) * SHED_COST).groupby(bnode).sum()}).fillna(0) / 1e6
    summary = pd.concat({"TWh_sample": twh, "TWh_per_year": twh * scale, "mEUR_sample": eur,
                         "mEUR_per_year": eur * scale}, axis=1)
    summary.loc["Germany"] = summary.sum()
    summary.round(3).to_csv(GRID / f"n1_redispatch_summary_2025{sfx}.csv")

    by_type = []
    for kind, v, typ in (("up", up, blocks["type"]), ("down", down, blocks["type"]),
                         ("grid_reserve", res, reserve["type"])):
        for t, x in pd.Series(v.sum(axis=0)).groupby(typ.values).sum().items():
            by_type.append({"kind": kind, "type": t, "TWh_per_year": x / 1e6 * scale})
    for k, t in enumerate(CURTAILABLE):
        by_type.append({"kind": "curtail", "type": t, "TWh_per_year": bus["curtail"][:, :, k].sum() / 1e6 * scale})
    by_type = pd.DataFrame(by_type)
    by_type.round(3).to_csv(GRID / f"n1_redispatch_by_type_2025{sfx}.csv", index=False)

    if c.get("zonal"):  # zonal market per hour and zone
        z = c["zonal"]
        rows = []
        for zp in z["parts"]:
            for i, hr in enumerate(zp["hours"]):
                for j, zone in enumerate(z["zones"]):
                    rows.append((c["times"][hr], zone, zp["price"][i, j], zp["net_position"][i, j], zp["scarcity"][i, j]))
        zm = pd.DataFrame(rows, columns=["time_utc", "zone", "price_EUR_MWh", "net_position_MW", "scarcity_MW"])
        zm.round({"price_EUR_MWh": 2, "net_position_MW": 1, "scarcity_MW": 1}).to_csv(GRID / f"zonal_fb_market_2025{sfx}.csv", index=False)
        print(f"zonal market: {z['n_cnec']} CNECs; mean price per zone: "
              + ", ".join(f"{k} {v:.1f}" for k, v in zm.groupby("zone")["price_EUR_MWh"].mean().items()) + " €/MWh")

    # nodal prices per cluster (load-weighted over its substations); meaningful for the one-zone run = nodal market
    price = np.concatenate([p["price"] for p in parts])
    clean = np.concatenate([p["price_clean"] for p in parts])
    npr = pd.concat({"price_EUR_MWh": pd.DataFrame(price, index=times, columns=c["clusters"]),
                     "price_no_slack_EUR_MWh": pd.DataFrame(clean, index=times, columns=c["clusters"])}, axis=1)\
        .stack(future_stack=True).rename_axis(["time_utc", "cluster"]).reset_index()
    npr.round(2).to_csv(GRID / f"n1_nodal_prices_2025{sfx}.csv", index=False)
    print(f"  nodal price check (KCL duals vs. system price + line shadow prices): max error "
          f"{max(p['lmp_resid'] for p in parts):.3f} €/MWh")

    # market dispatch per block and market curtailment, for the generation mix per zone in the dashboard
    np.savez_compressed(GRID / f"n1_market_dispatch_2025{sfx}.npz", hour=hours.astype(np.int32),
                        p=c["market_p"][hours], block=np.asarray(blocks.index, dtype=str),
                        block_node=np.asarray(blocks["node"].values, dtype=str),
                        block_type=np.asarray(blocks["type"].values, dtype=str),
                        curt=c["curt_mkt"][hours].astype(np.float32),
                        clusters=np.asarray(c["clusters"], dtype=str), tech=np.asarray(CURTAILABLE, dtype=str),
                        curt_piece=c["curt_mkt_piece"][hours].astype(np.float32),
                        pieces=np.asarray(c["pieces_list"], dtype=str),
                        unit_commitment=True, uc_starts="cost")

    # per plant and hour, for the dashboard
    pieces = c["pieces"]
    n_market = int((pieces["role"] == "market").sum())
    pieces.assign(piece=np.where(pieces["role"] == "market", np.arange(len(pieces)), np.arange(len(pieces)) - n_market))\
        .round({"p_nom_MW": 2, "lon": 5, "lat": 5}).to_csv(GRID / f"n1_plant_pieces_2025{sfx}.csv", index=False)
    # per run since 2026-11-02: the pieces depend on the placement (A1), so one shared file no longer fits every run;
    # n1_plant_pieces_2025.csv (no suffix) stays as the table of the runs before 2026-11-01 (old placement)
    pl = {k: np.concatenate([p["plant"][k] for p in parts]) for k in parts[0]["plant"]}
    np.savez_compressed(GRID / f"n1_redispatch_plants_2025{sfx}.npz", **{k: v.astype(np.float32) if v.dtype.kind == "f"
                        else v.astype(np.int32) for k, v in pl.items()}, bus=np.asarray(c["bus_list"], dtype=str),
                        tech=np.asarray(CURTAILABLE, dtype=str), times=c["times"].values.astype("datetime64[s]")
                        .astype(str))
    assert np.isclose(pl["up"].sum(), up.sum(), rtol=1e-3, atol=len(pl["up"]) * MIN_MOVE + 1), "plant up ≠ block up"
    assert np.isclose(pl["down"].sum(), down.sum(), rtol=1e-3, atol=len(pl["down"]) * MIN_MOVE + 1)

    # lines
    br = c["branches"]
    mon = c["mon"]
    cons = np.concatenate([p["cons"] for p in parts])
    dual = np.concatenate([p["dual"] for p in parts])
    slack = np.concatenate([p["slack"] for p in parts])
    f_after = np.concatenate([p["f_after"] for p in parts])
    np.savez_compressed(GRID / f"n1_redispatch_constraints_2025{sfx}.npz", hour=cons[:, 0], line=cons[:, 1],
                        outage=cons[:, 2], dual=dual, slack=slack, times=c["times"].values.astype("datetime64[s]")
                        .astype(str), line_id=np.asarray(br["line_id"], dtype=str))
    f_market = c["f0"][hours]
    rating = c["rating_t"][hours][:, mon]  # hours × monitored lines
    ones = np.ones(len(mon), dtype=np.float32)
    m_load, _ = screen(f_market[:, mon].astype(np.float32), f_market[:, c["outages"]].astype(np.float32), ones,
                       c["m"])
    a_load, _ = screen(f_after[:, mon].astype(np.float32), f_after[:, c["outages"]].astype(np.float32), ones, c["m"])
    m_load, a_load = m_load / rating, a_load / rating  # loading after the worst outage
    pct = lambda a, t: np.clip(np.round(a * 100), -32000, 32000).astype(t)  # noqa: E731
    np.savez_compressed(GRID / f"n1_line_loading_2025{sfx}.npz", line=mon.astype(np.int32),
                        line_id=np.asarray(br["line_id"].values[mon], dtype=str), hour=hours.astype(np.int32),
                        market_n0=pct(f_market[:, mon] / rating, np.int16), after_n0=pct(f_after[:, mon] / rating, np.int16),
                        market_n1=pct(m_load, np.int16), after_n1=pct(a_load, np.int16))
    a_n0 = np.abs(f_after[:, mon]) / rating
    d = pd.DataFrame({"hour": cons[:, 0], "line": cons[:, 1], "outage": cons[:, 2], "dual": np.abs(dual),
                      "slack": slack})
    lines = br.iloc[mon][["line_id", "bus0", "bus1", "voltage", "s_nom"]].reset_index(drop=True)
    lines["cluster0"] = lines["bus0"].map(dict(zip(c["bus_list"], c["cluster_of"])))
    lines["cluster1"] = lines["bus1"].map(dict(zip(c["bus_list"], c["cluster_of"])))
    lim, lim0 = c["n1_limit"][mon], c["n0_limit"][mon]  # per line (n-1: strict corridors; n-0: flat limit)
    lines["market_n0_h"] = (np.abs(f_market[:, mon]) > lim0 * rating + TOL).sum(axis=0)
    market_over = (np.abs(f_market[:, mon]) > lim0 * rating + TOL) | (m_load * rating > lim * rating + TOL)
    lines["market_n1_h"] = (m_load * rating > lim * rating + TOL).sum(axis=0)
    lines["after_at_limit_h"] = ((a_load * rating >= lim * rating - TOL)
                                 | (a_n0 * rating >= lim0 * rating - TOL)).sum(axis=0)
    branch = pd.Series(mon)
    lines["slack_h"] = branch.map(d[d["slack"] > TOL].groupby("line")["hour"].nunique()).fillna(0).astype(int)
    lines["mean_shadow_price"] = branch.map(d.groupby("line")["dual"].sum() / len(hours)).fillna(0.0)
    top = d[d["dual"] > 1e-6].groupby("line")["outage"].agg(lambda s: s.value_counts().index[0])
    lines["main_outage"] = branch.map(top).map(lambda k: "" if pd.isna(k) else "n-0" if k < 0
                                               else br["line_id"].iat[int(k)])
    lines.to_csv(GRID / f"n1_redispatch_lines_2025{sfx}.csv", index=False)

    # BNetzA 2023 elements: overloaded in the market under the same rule (sample hours scaled to a year)
    over = np.zeros((len(hours), len(br)), dtype=bool)
    over[:, mon] = market_over
    cmp, _, _ = compare(br, over, c["merged"], c["b"])
    cmp["n1_overload_h"] = cmp["n1_overload_h"] * scale
    cmp["verdict"] = np.where(cmp["verdict"].str.startswith("cross"), cmp["verdict"],
                              np.where(cmp["n1_overload_h"] >= FOUND_H, f"found (≥ {FOUND_H} h)",
                                       np.where(cmp["n1_overload_h"] > 0, "rarely", "not overloaded")))
    cmp.drop(columns="full_grid_70pct_h").to_csv(GRID / f"n1_redispatch_vs_bnetza_2023{sfx}.csv", index=False)
    dom = cmp[~cmp["verdict"].str.startswith("cross")]
    found = dom.loc[dom["verdict"].str.startswith("found"), "bnetza_h_2023"].sum() / dom["bnetza_h_2023"].sum()

    g = summary.loc["Germany"]
    print(f"\n{len(hours) // HOURS} days ({len(hours)} h), scaled × {scale:.2f} to a year:")
    print(f"  up {g['TWh_per_year', 'up']:.1f} TWh + grid reserve {g['TWh_per_year', 'grid_reserve']:.2f}, down "
          f"{g['TWh_per_year', 'down']:.1f}, wind/solar curtailment {g['TWh_per_year', 'curtail']:.1f}, shedding "
          f"{g['TWh_per_year', 'shed']:.3f} TWh")
    print(f"  cost at fuel + CO2 prices: net {g['mEUR_per_year'].drop('shed').sum():,.0f} m€ "
          f"(up {g['mEUR_per_year', 'up']:,.0f}, down {g['mEUR_per_year', 'down']:,.0f}, reserve "
          f"{g['mEUR_per_year', 'grid_reserve']:,.0f}, curtailment {g['mEUR_per_year', 'curtail']:,.0f})")
    print(by_type.pivot_table(index="type", columns="kind", values="TWh_per_year").round(2).fillna(0).to_string())
    print(f"  lines overloaded in the market: n-0 {(lines['market_n0_h'] > 0).sum()}, n-1 "
          f"{(lines['market_n1_h'] > 0).sum()}; at the limit after redispatch {(lines['after_at_limit_h'] > 0).sum()};"
          f" with slack {(lines['slack_h'] > 0).sum()} (slack {slack.sum() / 1e3 * scale:,.0f} GWh per year)")
    print(f"  BNetzA 2023 hours on domestic elements found in the market under this rule: {found:.0%}")
    print(lines.sort_values("mean_shadow_price", ascending=False).head(15)[
        ["line_id", "voltage", "cluster0", "cluster1", "market_n1_h", "after_at_limit_h", "slack_h",
         "mean_shadow_price"]].round(1).to_string(index=False))


def main() -> None:
    logging.getLogger("pypsa").setLevel(logging.WARNING)
    logging.getLogger("linopy").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("--every", type=int, default=4, help="every k-th day (1 = full year)")
    parser.add_argument("--days", default=None, help="comma-separated day numbers (0 = 1 Jan), for tests")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--market-only", action="store_true",
                        help="only solve and cache the one-zone market (market_uc_nb<neighbours>_2025.npz), then stop: a "
                             "lean job before the redispatch and the zone markets (2026-11-24)")
    parser.add_argument("--zones", default=None, help="zone configuration of zone_configs.csv, e.g. z2, z4_entsoe "
                        "(starts from the zone market of zonal_uc.py)")
    parser.add_argument("--flat-limit", type=float, default=None, help="comparison: no n-1, every monitored line ≤ "
                        f"this share of its rating (e.g. {FLAT_LIMIT}, as in PyPSA-DE); suffix _flat70")
    parser.add_argument("--n1-voltages", default=N1_VOLTAGES, help="test: comma-separated voltages checked after an "
                        f"outage (main model {N1_VOLTAGES}; 220,380 = n-1 on all lines, suffix _n1v220-380)")
    parser.add_argument("--change-cost", type=float, default=CHANGE_COST, help="test: €/MW per hour-to-hour change of "
                        f"a piece's redispatch (main model {CHANGE_COST:g}; 0 = without, suffix _cc0)")
    parser.add_argument("--curtail-rank", choices=["comp", "tso"], default="comp",
                        help="test: price of curtailment in the objective: comp = the compensation (main model), tso = "
                        "the TSOs' calculatory price for renewables (suffix _ranktso); reported at the compensation")
    parser.add_argument("--neighbours", choices=["spread", "measured"], default="spread",
                        help="spread (main model): the market trades with the neighbours at their real price with the "
                        "price-gap rule (network.NB_SPREAD_TOL), the redispatch keeps that exchange; measured: fixed "
                        "measured flows (comparison, suffix _nbfixed). Zone runs: always spread")
    args = parser.parse_args()
    t0 = time.time()
    print(f"LP solver: {SOLVER}")
    if args.flat_limit is not None:
        assert not args.zones, "the zone runs keep the n-1 rule of the main model"
        n1_limit, voltages = 1.0, None
    else:
        n1_limit, voltages = N1_LIMIT, tuple(int(v) for v in args.n1_voltages.split(","))
    tests = args.n1_voltages != N1_VOLTAGES or args.curtail_rank != "comp" or args.change_cost != CHANGE_COST
    assert not (tests and (args.zones or args.flat_limit is not None or args.market_only)), \
        "--n1-voltages / --curtail-rank / --change-cost: tests on the one-zone main model only"
    assert not args.zones or args.neighbours == "spread", "zone runs: neighbours at their real price (spread)"
    n_days = 365
    if args.days:
        days = [int(d) for d in args.days.split(",")]
        sfx = "_days" + "-".join(str(d) for d in days)
    else:
        days = list(range(0, n_days, args.every))
        sfx = "" if args.every == 1 else f"_every{args.every}"
    sfx += "" if n1_limit == 1.0 else f"_n1lim{n1_limit * 100:.0f}"
    sfx += "" if not voltages else "_n1v" + "-".join(str(v) for v in voltages)
    sfx += f"_{args.zones}" if args.zones else ""
    sfx += f"_flat{args.flat_limit * 100:.0f}" if args.flat_limit is not None else ""
    sfx += "_nbfixed" if args.neighbours == "measured" else ""
    sfx += "_ranktso" if args.curtail_rank == "tso" else ""
    sfx += f"_cc{args.change_cost:g}" if args.change_cost != CHANGE_COST else ""
    if args.market_only:
        assert not args.zones, "--market-only: the one-zone market"
        uc_market(build_network(neighbours=args.neighbours), args.neighbours)
        print(f"one-zone market cached after {time.time() - t0:.0f} s")
        return
    if args.workers > 1:  # each worker process solves with its share of the job's CPUs (lp_solver.threads)
        os.environ["GRID_THREADS"] = str(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", args.workers))
                                             // args.workers))
    ctx = build_context(MIN_STABLE, n1_limit, voltages, args.zones, flat_limit=args.flat_limit,
                        neighbours=args.neighbours)
    assert len(ctx["times"]) // HOURS == n_days
    ctx["change_cost"] = args.change_cost
    ctx["curt_rank"] = re_rank_price(ctx["times"]) if args.curtail_rank == "tso" else None
    if ctx["curt_rank"] is not None:
        print("curtailment ranked at the TSO calculatory price for renewables: " + ", ".join(
            f"{v:.1f} €/MWh in {k} h" for v, k in zip(*np.unique(ctx["curt_rank"], return_counts=True))))
    # contiguous blocks of days, solved in order (change cost linked across midnight); 4 blocks per worker
    jobs = [(blk, CURTAIL_COST, warm) for blk, warm in blocks_of(days, 4 * args.workers)]
    if args.workers > 1:
        with mp.get_context("spawn").Pool(args.workers, initializer=init_worker, initargs=(ctx,)) as pool:
            parts = [p for out in pool.map(solve_block, jobs, chunksize=1) for p in out]
    else:
        init_worker(ctx)
        parts = [p for j in jobs for p in solve_block(j)]
    assert [int(p["hours"][0]) // HOURS for p in parts] == list(days), "days lost or doubled in the blocks"
    report(ctx, parts, CURTAIL_COST, sfx)
    print(f"done after {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

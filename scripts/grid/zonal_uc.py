"""Grid model, zones on the main model's market (Lukas 2026-11-09): German bidding zones inside the unit-commitment
market with the neighbours at their real price and the price-gap rule, exchange between the zones flow-based. The
redispatch of a zone run (n1_redispatch.py --zones <config>) starts from this market (cache below).

How:
- Market = the main model's market (network.build_network(unit_commitment=True, neighbours="spread")): unit
  commitment day by day with 24 h look-ahead (Gurobi, 1 % gap), CHP heat floor, wind/solar curtailable at -1 €/MWh,
  neighbours on their price curves with the price-gap rule. Inside a zone no grid limits (copper plate)
- Zones: zone_configs.csv (city_zones.py). Net position of a zone = its generators (incl. fixed imports at its
  clusters) - its load + its share of each neighbour's exchange (share = the neighbour's tie capacity in the zone,
  interconnectors_clusters.csv, as the redispatch places the exchange)
- Flow-based rows from zonal_fb.ZonalMarket (the zone runs' own domain): critical line + outage pairs of the main
  one-zone run with a zone-to-zone sensitivity >= 5 %, zonal PTDF with GSK by conventional capacity + mean wind/solar,
  remaining margin RAM = limit - flow without exchange, at least 70 % of the limit; the base flow comes from the main
  model's one-zone market (n1_redispatch.build_context). Per hour: -RAM- <= zonal PTDF x net positions <= RAM+
- Price: fix-and-resolve month by month (on/off status fixed, LP) with the same rows. A load in zone z enters its bus
  balance and, with -1, the right-hand side of the zone's net-position row, so price_z = bus dual - dual of that row
  (0 while no limit binds). Blocks with equal cost share their output only within a zone (share_equal_cost)
Limitation: a neighbour's exchange enters the rows through its zone's GSK, not at its own border substations

May test 2026-11-09 (RESULTS): one zone ~140 s, DE2 160 s, DE4 189 s per month (Mac, Gurobi).

Output: full year (default): cache data/processed/grid/market_uc_nbspread_<config>_2025.npz (git-ignored; dispatch
per block, on/off status, wind/solar the market curtailed per zone, zone prices, net positions, exchange per country,
flow-based use) and zonal_uc_market_2025_<config>.csv (hourly zone prices, net positions, exchange per neighbour zone);
--month M: zonal_uc_test_2025_<config>_m<M>.csv only.
Run:  .venv/bin/python scripts/grid/zonal_uc.py --config z2 [--month 5]   (Mac, Gurobi; full year ~35-40 min)
"""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lp_solver import PYPSA_KW, SOLVER  # noqa: E402
from market_run import LOOKAHEAD, MIP_GAP, chp_floor_rules, real_day_ahead, share_equal_cost  # noqa: E402
from n1_redispatch import MIN_STABLE, N1_LIMIT, build_context  # noqa: E402
from network import (CURTAILABLE, FIXED, GRID, NB_CARRIERS, NB_PRICES, NB_ZONE_OF, build_network,  # noqa: E402
                     german_buses, market_exchange, neighbour_zones)
from zonal_fb import ZonalMarket, cluster_zones  # noqa: E402

ROOT = GRID.parents[2]
CNEC_FILE = GRID / f"n1_redispatch_constraints_2025_n1lim{N1_LIMIT * 100:.0f}_n1v380.npz"  # main one-zone run


def cache_path(config: str) -> Path:
    return GRID / f"market_uc_nbspread_{config}_2025.npz"


def cache_key(config: str) -> str:
    """Hash of the inputs and the market code (as n1_redispatch.uc_market, plus the zone parts); the base flows and the
    critical lines come from the main one-zone run (CNEC_FILE)."""
    here = Path(__file__).parent
    src = [ROOT / "data" / "raw" / "grid" / "unit_commitment_params.csv", GRID / "plants_clusters_2025.csv",
           GRID / "entsoe_re_forecast_2025.csv", ROOT / "data" / "raw" / "wholesale_DE-LU.csv",
           here / "network.py", here / "market_run.py", here / "zonal_uc.py", here / "zonal_fb.py",
           NB_PRICES, GRID / "border_flows_country_hourly_2025.csv", GRID / "interconnectors_clusters.csv",
           GRID / "zone_configs.csv", CNEC_FILE]
    return hashlib.sha1(b"".join(p.read_bytes() for p in src) + config.encode()).hexdigest()


def flow_based_domain(config: str):
    """Zonal PTDF (CNEC x zone), RAM+ / RAM- (hours of 2025 x CNEC) and zone names from the zone runs' own method,
    on the base flows of the main model's one-zone market."""
    ctx = build_context(MIN_STABLE, n1_limit=N1_LIMIT, n1_voltages=(380,), unit_commitment=True, uc_starts="cost",
                        neighbours="spread")
    n_meas = build_network(level="clusters", lignite_cap="monthly", unit_commitment=True)  # cluster buses only
    g = dict(dispatch=pd.DataFrame(columns=ctx["blocks"].index), h=ctx["h"], mon=ctx["mon"], outages=ctx["outages"],
             m=ctx["m"], branches=ctx["branches"], cluster_of=ctx["cluster_of"], pb=ctx["pb"], pj=ctx["pj"],
             ps=ctx["ps"], f0=ctx["f0"], p0=ctx["p0"], rating_t=ctx["rating_t"],
             block_p_nom=ctx["blocks"]["p_nom_MW"].values, b0=ctx["b0"], b1=ctx["b1"],
             re_bus=ctx["curt"].mean(axis=0).sum(axis=1), n1_limit=ctx["n1_limit"], cnec_source=CNEC_FILE)
    zm = ZonalMarket(n_meas, config, g)
    assert len(ctx["times"]) == 8760
    return zm.zones, zm.zptdf, zm.ram_pos, zm.ram_neg


def neighbour_shares(zone_of: pd.Series, zones: list) -> pd.DataFrame:
    """Share of each neighbour price zone's exchange per German zone (its tie capacity there); rows = links."""
    ic = pd.read_csv(GRID / "interconnectors_clusters.csv")
    ic = ic[ic["country"].isin(neighbour_zones()["country"].unique())].copy()
    ic["nb"] = [NB_ZONE_OF.get((c, k), c) for c, k in zip(ic["country"], ic["kind"])]
    ic["zone"] = ic["cluster"].map(zone_of)
    cap = ic.groupby(["nb", "zone"])["capacity_MW"].sum()
    share = (cap / cap.groupby(level="nb").transform("sum")).unstack("zone", fill_value=0.0)
    share = share.reindex(columns=zones, fill_value=0.0)
    share.index = [f"NB {nb} exchange" for nb in share.index]
    assert np.allclose(share.sum(axis=1), 1.0)
    return share


def zonal_rules(n, sns, zones, zone_of, nb_share, zptdf, ram_pos, ram_neg):
    """extra_functionality: CHP floor + zone net positions + flow-based rows for the window sns."""
    chp_floor_rules(n, sns)
    m = n.model
    p, lk = m["Generator-p"], m["Link-p"]
    gens = n.generators.index[n.generators["bus"].isin(zone_of.index)]
    loads = n.get_switchable_as_dense("Load", "p_set", sns)
    loads = loads.loc[:, n.loads.loc[loads.columns, "bus"].isin(zone_of.index)]
    npv = m.add_variables(coords=[sns.rename("snapshot"), pd.Index(zones, name="zone")], name="Zone-net-position")
    for z in zones:
        gz = gens[n.generators.loc[gens, "bus"].map(zone_of) == z]
        lz = loads.loc[:, n.loads.loc[loads.columns, "bus"].map(zone_of) == z].sum(axis=1).rename_axis("snapshot")
        expr = p.sel(name=list(gz)).sum("name")
        links = list(nb_share.index[nb_share[z] > 0])
        if links:  # one weighted sum (adding scalar selections one by one mixes their "name" coordinates)
            w = xr.DataArray(nb_share.loc[links, z].values, coords=[pd.Index(links, name="name")])
            expr = expr + (lk.sel(name=links) * w).sum("name")
        m.add_constraints(npv.sel(zone=z) - expr == -lz, name=f"Zone-net-position-{z}")
    hours = n.snapshots.get_indexer(sns)
    cn = pd.Index(np.arange(len(zptdf)), name="cnec")
    flow = (npv * xr.DataArray(zptdf, coords=[cn, pd.Index(zones, name="zone")])).sum("zone")
    m.add_constraints(flow <= xr.DataArray(ram_pos[hours], coords=[sns.rename("snapshot"), cn]), name="Zone-cnec-upper")
    m.add_constraints(flow >= -xr.DataArray(ram_neg[hours], coords=[sns.rename("snapshot"), cn]), name="Zone-cnec-lower")


def solve(n, days: list, ef, zones: list, zone_of: pd.Series) -> tuple[pd.DatetimeIndex, pd.DataFrame, pd.DataFrame]:
    """Unit commitment day by day with look-ahead, then the price by fix-and-resolve month by month (as
    market_run.solve_uc / fix_and_resolve, with the zone rows). Returns the hours, zone prices and net positions."""
    sns = n.snapshots
    gap = {"MIPGap": MIP_GAP} if SOLVER == "gurobi" else {"mip_rel_gap": MIP_GAP}
    t0, took = time.time(), []
    for i, d in enumerate(days):
        t1 = time.time()
        window = sns[24 * d: 24 * (d + 1) + LOOKAHEAD]
        status, condition = n.optimize(snapshots=window, **PYPSA_KW, **gap, extra_functionality=ef)
        assert status == "ok", f"day {window[0]:%Y-%m-%d}: {status} {condition}"
        took.append(time.time() - t1)
        if (i + 1) % 30 == 0 or i + 1 == len(days):
            print(f"  unit commitment with zones: {i + 1} of {len(days)} days after {time.time() - t0:.0f} s "
                  f"(mean {np.mean(took):.1f} s per day)", flush=True)
    kept = sns[np.concatenate([np.arange(24 * d, 24 * (d + 1)) for d in days])]

    g = n.generators
    uc = g.index[g["committable"].astype(bool)]
    status = n.generators_t.status.loc[kept, uc].round()
    saved = {a: n.generators_t[a].copy() for a in ("p_min_pu", "p_max_pu", "status")}
    min_load = g.loc[uc, "p_min_pu"].copy()
    p_max = n.get_switchable_as_dense("Generator", "p_max_pu", kept)[uc]
    g.loc[uc, "committable"] = False
    for a, fixed in (("p_min_pu", status.mul(min_load, axis=1)), ("p_max_pu", status * p_max)):
        full = pd.DataFrame(0.0, index=sns, columns=uc)
        full.loc[kept] = fixed
        n.generators_t[a] = pd.concat([saved[a].drop(columns=uc, errors="ignore"), full], axis=1)
    prices, npos = [], []
    t1 = time.time()
    try:
        for _, month in kept.to_series().groupby(kept.month):
            res, condition = n.optimize(snapshots=month.index, **PYPSA_KW, extra_functionality=ef)
            assert res == "ok", f"fix-and-resolve {month.index[0]:%Y-%m}: {res} {condition}"
            price = n.buses_t.marginal_price.loc[month.index, zone_of.index]
            zp = {}
            for z in zones:
                nu = n.model.constraints[f"Zone-net-position-{z}"].dual.to_pandas().reindex(month.index)
                pz = price[zone_of.index[zone_of == z]].sub(nu, axis=0)
                assert (pz.max(axis=1) - pz.min(axis=1)).max() < 0.01, f"{z}: more than one price inside the zone"
                zp[z] = pz.mean(axis=1)
            prices.append(pd.DataFrame(zp))
            npos.append(n.model.solution["Zone-net-position"].to_pandas().reindex(month.index)[zones])
    finally:  # restore the unit-commitment settings (share_equal_cost keeps committable blocks as solved)
        g.loc[uc, "committable"] = True
        for a, df in saved.items():
            n.generators_t[a] = df
    print(f"  fix-and-resolve (zone prices) solved in {time.time() - t1:.0f} s", flush=True)
    return kept, pd.concat(prices), pd.concat(npos)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="z2", help="zone configuration (zone_configs.csv column)")
    parser.add_argument("--month", type=int, help="only this month (test; no cache)")
    parser.add_argument("--test-days", type=int, help="only the first N days, cache with suffix _test (code check)")
    args = parser.parse_args()
    t_all = time.time()

    zones, zptdf, ram_pos, ram_neg = flow_based_domain(args.config)
    print(f"flow-based domain: {len(zones)} zones, {len(zptdf)} CNECs; set up after {time.time() - t_all:.0f} s")
    n = build_network(level="clusters", lignite_cap="monthly", unit_commitment=True, neighbours="spread")
    n.lines["s_nom"] = 1e6  # inside a zone: no grid limits (as market_run.solve)
    zone_of = cluster_zones(args.config).reindex(german_buses(n))
    assert zone_of.notna().all(), "a cluster without a zone"
    nb_share = neighbour_shares(zone_of, zones)
    print("neighbour exchange shares per zone:\n", nb_share.round(2).to_string())

    ef = lambda nn, sns: zonal_rules(nn, sns, zones, zone_of, nb_share, zptdf, ram_pos, ram_neg)  # noqa: E731
    sns = n.snapshots
    days = [d for d in range(len(sns) // 24) if args.month is None or sns[24 * d].month == args.month]
    days = days[:args.test_days] if args.test_days else days
    kept, zp, npos = solve(n, days, ef, zones, zone_of)

    hrs = sns.get_indexer(kept)
    fl = npos.values @ zptdf.T  # hours x CNEC
    use = np.maximum(fl / ram_pos[hrs], -fl / ram_neg[hrs]).max(axis=1)
    at = use >= 0.999
    gap = (zp.max(axis=1) - zp.min(axis=1)).values
    assert np.abs(npos.sum(axis=1)).max() < 1.0, "zone net positions do not add up to the neighbour trade"
    ex_zone = market_exchange(n, by="zone").loc[kept]
    out = zp.add_prefix("price_").join(npos.add_prefix("net_position_")).join(ex_zone.add_prefix("exchange_"))
    out = out.assign(fb_use=use, price_real=real_day_ahead(kept).values)
    out.index.name = "time_utc"
    if args.month:
        out.round(2).to_csv(GRID / f"zonal_uc_test_2025_{args.config}_m{args.month}.csv")
    else:
        assert len(kept) == 8760 or args.test_days
        tag = "_test" if args.test_days else ""
        out.round(2).to_csv(GRID / f"zonal_uc_market_2025_{args.config}{tag}.csv")
        gen = n.generators
        conv = gen.index[~gen.carrier.isin(FIXED + ["net_import"] + NB_CARRIERS)]
        dispatch = share_equal_cost(n, conv, region=zone_of).loc[kept]  # equal-cost blocks share only within a zone
        re = gen.index[gen["carrier"].isin(CURTAILABLE)]
        avail = n.get_switchable_as_dense("Generator", "p_max_pu")[re] * gen.loc[re, "p_nom"]
        curt = (avail - n.generators_t.p[re]).loc[kept].clip(lower=0.0)
        curt_zone = curt.T.groupby(gen.loc[re, "bus"].map(zone_of).values).sum().T.reindex(columns=zones, fill_value=0)
        ex = market_exchange(n).loc[kept]  # per country (+ = import), for the redispatch's border injections
        status = n.generators_t.status.loc[kept]
        path = cache_path(args.config).with_stem(cache_path(args.config).stem + tag)
        np.savez_compressed(path, key=cache_key(args.config), p=dispatch.values,
                            blocks=dispatch.columns.values, status=status.values, uc=status.columns.values,
                            curt_zone=curt_zone.values, zones=np.array(zones), price=zp.values,
                            net_position=npos.values, exchange=ex.values, countries=ex.columns.values, fb_use=use,
                            n_cnec=len(zptdf))
        print(f"cache written: {path.name}; market curtailment "
              f"{curt_zone.sum().sum() / 1e6:.2f} TWh")

    print(f"\nzone prices (€/MWh, mean): " + ", ".join(f"{z} {zp[z].mean():.1f}" for z in zones)
          + f"; real {out['price_real'].mean():.1f}; hours at a flow-based limit {at.sum()}, with a zone price gap "
          f"> 0.5: {(gap > 0.5).sum()} (off the limit max gap {gap[~at].max() if (~at).any() else 0:.2f}); "
          f"total {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()

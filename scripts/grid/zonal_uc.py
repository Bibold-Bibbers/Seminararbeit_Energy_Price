"""Grid model, zones on the main model's market (TEST, Lukas 2026-11-09): German bidding zones inside the
unit-commitment market with the neighbours at their real price and the price-gap rule, exchange between the zones
flow-based. First step: time one month (May) for one zone configuration before deciding how to run all splits.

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
- Price: fix-and-resolve (on/off status fixed, LP) with the same rows; zone price = dual of a bus balance in the zone
Limitation: a neighbour's exchange enters the rows through its zone's GSK, not at its own border substations

Output: data/processed/grid/zonal_uc_test_2025_<config>_m<M>.csv (hourly zone prices, net positions, exchange)
Run:  .venv/bin/python scripts/grid/zonal_uc.py [--config z2] [--month 5]   (Mac, Gurobi)
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lp_solver import PYPSA_KW, SOLVER  # noqa: E402
from market_run import LOOKAHEAD, MIP_GAP, chp_floor_rules, real_day_ahead  # noqa: E402
from n1_redispatch import MIN_STABLE, N1_LIMIT, build_context  # noqa: E402
from network import GRID, build_network, german_buses, market_exchange, neighbour_zones  # noqa: E402
from zonal_fb import ZonalMarket, cluster_zones  # noqa: E402


def flow_based_domain(config: str):
    """Zonal PTDF (CNEC x zone), RAM+ / RAM- (hours of 2025 x CNEC) and zone names from the zone runs' own method,
    on the base flows of the main model's one-zone market."""
    ctx = build_context(MIN_STABLE, n1_limit=N1_LIMIT, n1_voltages=(380,), unit_commitment=True, uc_starts="cost",
                        neighbours="spread")
    n_meas = build_network(level="clusters", lignite_cap="monthly", unit_commitment=True)  # cluster buses only
    br = ctx["branches"]
    g = dict(dispatch=pd.DataFrame(columns=ctx["blocks"].index), h=ctx["h"], mon=ctx["mon"], outages=ctx["outages"],
             m=ctx["m"], branches=br, cluster_of=ctx["cluster_of"], pb=ctx["pb"], pj=ctx["pj"], ps=ctx["ps"],
             f0=ctx["f0"], p0=ctx["p0"], rating_t=ctx["rating_t"], block_p_nom=ctx["blocks"]["p_nom_MW"].values,
             b0=ctx["b0"], b1=ctx["b1"], re_bus=ctx["curt"].mean(axis=0).sum(axis=1), n1_limit=ctx["n1_limit"],
             cnec_source=GRID / f"n1_redispatch_constraints_2025_n1lim{N1_LIMIT * 100:.0f}_n1v380.npz")
    zm = ZonalMarket(n_meas, config, g)
    assert len(ctx["times"]) == 8760
    return zm.zones, zm.zptdf, zm.ram_pos, zm.ram_neg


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
        links = [k for k, v in nb_share[z].items() if v > 0]
        if links:  # one weighted sum (adding scalar selections one by one mixes their "name" coordinates)
            w = xr.DataArray([nb_share[z][k] for k in links], coords=[pd.Index(links, name="name")])
            expr = expr + (lk.sel(name=links) * w).sum("name")
        m.add_constraints(npv.sel(zone=z) - expr == -lz, name=f"Zone-net-position-{z}")
    hours = n.snapshots.get_indexer(sns)
    cn = pd.Index(np.arange(len(zptdf)), name="cnec")
    ptdf = xr.DataArray(zptdf, coords=[cn, pd.Index(zones, name="zone")])
    flow = (npv * ptdf).sum("zone")
    rp = xr.DataArray(ram_pos[hours], coords=[sns.rename("snapshot"), cn])
    rn = xr.DataArray(ram_neg[hours], coords=[sns.rename("snapshot"), cn])
    m.add_constraints(flow <= rp, name="Zone-cnec-upper")
    m.add_constraints(flow >= -rn, name="Zone-cnec-lower")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="z2", help="zone configuration (zone_configs.csv column)")
    parser.add_argument("--month", type=int, default=5)
    args = parser.parse_args()
    t_all = time.time()

    zones, zptdf, ram_pos, ram_neg = flow_based_domain(args.config)
    print(f"flow-based domain: {len(zones)} zones, {len(zptdf)} CNECs; set up after {time.time() - t_all:.0f} s")

    n = build_network(level="clusters", lignite_cap="monthly", unit_commitment=True, neighbours="spread")
    n.lines["s_nom"] = 1e6  # inside a zone: no grid limits (as market_run.solve)
    zone_of = cluster_zones(args.config).reindex(german_buses(n))
    assert zone_of.notna().all(), "a cluster without a zone"
    # each neighbour's exchange shared over the German zones by its tie capacity there
    ic = pd.read_csv(GRID / "interconnectors_clusters.csv")
    nbz = neighbour_zones()
    ic = ic[ic["country"].isin(nbz["country"].unique())].copy()
    from network import NB_ZONE_OF
    ic["nb"] = [NB_ZONE_OF.get((c, k), c) for c, k in zip(ic["country"], ic["kind"])]
    ic["zone"] = ic["cluster"].map(zone_of)
    cap = ic.groupby(["nb", "zone"])["capacity_MW"].sum()
    share = (cap / cap.groupby(level="nb").transform("sum")).unstack("zone", fill_value=0.0)
    nb_share = {z: {f"NB {nb} exchange": share.at[nb, z] if z in share.columns else 0.0 for nb in share.index}
                for z in zones}
    print("neighbour exchange shares per zone:\n", share.round(2).to_string())

    ef = lambda nn, sns: zonal_rules(nn, sns, zones, zone_of, nb_share, zptdf, ram_pos, ram_neg)  # noqa: E731
    sns = n.snapshots
    days = [d for d in range(len(sns) // 24) if sns[24 * d].month == args.month]
    gap = {"MIPGap": MIP_GAP} if SOLVER == "gurobi" else {"mip_rel_gap": MIP_GAP}
    t0 = time.time()
    times = []
    for d in days:
        t1 = time.time()
        window = sns[24 * d: 24 * (d + 1) + LOOKAHEAD]
        status, condition = n.optimize(snapshots=window, **PYPSA_KW, **gap, extra_functionality=ef)
        assert status == "ok", f"day {window[0]:%Y-%m-%d}: {status} {condition}"
        times.append(time.time() - t1)
    print(f"unit commitment with zones: {len(days)} days in {time.time() - t0:.0f} s "
          f"(per day mean {np.mean(times):.1f} s, max {np.max(times):.1f} s)", flush=True)

    # price: fix-and-resolve with the status fixed (as market_run.fix_and_resolve, with the zone rows)
    kept = sns[np.concatenate([np.arange(24 * d, 24 * (d + 1)) for d in days])]
    g = n.generators
    uc = g.index[g["committable"].astype(bool)]
    status = n.generators_t.status.loc[kept, uc].round()
    min_load = g.loc[uc, "p_min_pu"].copy()
    p_max = n.get_switchable_as_dense("Generator", "p_max_pu", kept)[uc]
    g.loc[uc, "committable"] = False
    for a, fixed in (("p_min_pu", status.mul(min_load, axis=1)), ("p_max_pu", status * p_max)):
        full = pd.DataFrame(0.0, index=sns, columns=uc)
        full.loc[kept] = fixed
        n.generators_t[a] = pd.concat([n.generators_t[a].drop(columns=uc, errors="ignore"), full], axis=1)
    t1 = time.time()
    res, condition = n.optimize(snapshots=kept, **PYPSA_KW, extra_functionality=ef)
    assert res == "ok", f"fix-and-resolve: {res} {condition}"
    print(f"fix-and-resolve solved in {time.time() - t1:.0f} s")

    # zone price = bus price + what the zone row adds: a load in zone z enters its bus balance and, with -1, the
    # right-hand side of the zone's net-position row, so price_z = bus dual - dual of that row (0 while no limit binds)
    price = n.buses_t.marginal_price.loc[kept]
    for z in zones:
        nu = n.model.constraints[f"Zone-net-position-{z}"].dual.to_pandas().reindex(kept)  # one row (no merge)
        cols = zone_of.index[zone_of == z]
        price[cols] = price[cols].sub(nu, axis=0)
    zp = pd.DataFrame({z: price[zone_of.index[zone_of == z]].mean(axis=1) for z in zones})
    spread_in_zone = max(float(price[zone_of.index[zone_of == z]].sub(zp[z], axis=0).abs().max().max()) for z in zones)
    npos = n.model.solution["Zone-net-position"].to_pandas() if "Zone-net-position" in n.model.solution else None
    ex = market_exchange(n, by="zone").loc[kept]
    out = zp.add_prefix("price_")
    if npos is not None:
        out = out.join(npos.reindex(kept).add_prefix("net_position_"))
    out = out.join(ex.add_prefix("exchange_")).assign(price_real=real_day_ahead(kept).values)
    out.index.name = "time_utc"
    path = GRID / f"zonal_uc_test_2025_{args.config}_m{args.month}.csv"
    out.round(2).to_csv(path)

    gap_h = (zp.max(axis=1) - zp.min(axis=1)) > 0.5
    if npos is not None:  # how close the zone exchange comes to the flow-based limits
        hrs = sns.get_indexer(kept)
        fl = npos.reindex(kept)[zones].values @ zptdf.T  # hours x CNEC
        use = np.maximum(fl / ram_pos[hrs], -fl / ram_neg[hrs]).max(axis=1)
        print(f"flow-based use (max over CNECs of flow / RAM): mean {use.mean():.2f}, hours >= 0.999: "
              f"{(use >= 0.999).sum()}, max {use.max():.3f}; net position {zones[0]} min "
              f"{npos[zones[0]].min():,.0f} / max {npos[zones[0]].max():,.0f} MW")
        at = use >= 0.999
        exp0 = npos.reindex(kept)[zones[0]].values > 0
        d = (zp[zones[0]] - zp[zones[1]]).values if len(zones) == 2 else None
        if d is not None:  # sign check: a zone exporting at the limit must be the cheaper one
            print(f"price {zones[0]} - {zones[1]} at the limit: when {zones[0]} exports {d[at & exp0].mean():+.1f} "
                  f"({(at & exp0).sum()} h), when it imports {d[at & ~exp0].mean():+.1f} ({(at & ~exp0).sum()} h), "
                  f"off the limit {np.abs(d[~at]).max():.2f} max")
    print(f"\nzone prices {kept[0]:%B %Y} (€/MWh, mean): " + ", ".join(f"{z} {zp[z].mean():.1f}" for z in zones)
          + f"; real {out['price_real'].mean():.1f}; hours with a zone price gap > 0.5: {gap_h.sum()} of {len(kept)}; "
          f"largest price difference inside a zone {spread_in_zone:.3f}")
    print(f"exchange with neighbours (net import, GWh): {ex.sum().sum() / 1e3:,.0f}")
    print(f"written {path.name}; total {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()

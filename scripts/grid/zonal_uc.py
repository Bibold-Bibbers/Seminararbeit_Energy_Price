"""Grid model, zones on the main model's market (Lukas 2026-11-09): German bidding zones inside the unit-commitment
market with the neighbours at their real price and the price-gap rule, exchange between the zones flow-based. The
redispatch of a zone run (n1_redispatch.py --zones <config>) starts from this market (cache below).

How:
- Market = the main model's market (network.build_network(unit_commitment=True, neighbours="spread")): unit
  commitment day by day with 24 h look-ahead (Gurobi, 1 % gap), CHP heat floor, wind/solar curtailable at -1 €/MWh,
  neighbours on their price curves with the price-gap rule. Inside a zone no grid limits (copper plate)
- Zones: zone_configs.csv (city_zones.py). Net position of a zone = its generators (incl. fixed imports at its
  clusters) - its load + the neighbour exchange that enters the zone
- Neighbours, dynamic split (Lukas 2026-11-10, default): each neighbour price zone keeps its price curve and the
  price-gap rule on its total exchange, which ends at a hub; from the hub one link per German zone it borders, limited
  to the pair's ties (AC x NB_AC_LIMIT + HVDC, never below the pair's share of the measured flow); the market chooses
  the split every hour (zone_pairs, add_zone_links). The redispatch places each pair's flow on that pair's border
  substations (full_grid_flows.zone_flow_placement). No transit through a neighbour: per hour all its zone links run
  in one direction (binary; otherwise NL / CZ became a free bypass between the German zones), and a 0.01 €/MWh
  tie-breaker keeps the split at the capacity shares where nothing depends on it (transit_rules). --fixed-shares = the old split by fixed tie-capacity shares
  (before 2026-11-10; suffix _fixshare)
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
flow-based use, exchange per neighbour zone x German zone) and zonal_uc_market_2025_<config>.csv (hourly zone prices,
net positions, exchange per neighbour zone, zx_<neighbour zone>|<German zone> = the split);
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
from network import (CURTAILABLE, FIXED, GRID, NB_AC_LIMIT, NB_CARRIERS, NB_PRICES, NB_ZONE_OF, RE_ERA5,  # noqa: E402
                     measured_by_zone,
                     build_network, curve_prices, german_buses, market_exchange, neighbour_zones)
from zonal_fb import ZonalMarket  # noqa: E402
from zone_pieces import interconnectors, piece_zone  # noqa: E402

ROOT = GRID.parents[2]
CNEC_FILE = GRID / f"n1_redispatch_constraints_2025_n1lim{N1_LIMIT * 100:.0f}_n1v380.npz"  # main one-zone run
SPLIT_EPS = 0.01  # €/MWh per MW away from the capacity split (dynamic split, tie-breaker only)


def cache_path(config: str, fixed_shares: bool = False) -> Path:
    return GRID / f"market_uc_nbspread_{config}{'_fixshare' if fixed_shares else ''}_2025.npz"


def cache_key(config: str, fixed_shares: bool = False) -> str:
    """Hash of the inputs and the market code (as n1_redispatch.uc_market, plus the zone parts); the base flows and the
    critical lines come from the main one-zone run (CNEC_FILE)."""
    here = Path(__file__).parent
    src = [ROOT / "data" / "raw" / "grid" / "unit_commitment_params.csv", GRID / "plants_clusters_2025.csv",
           GRID / "entsoe_re_forecast_2025.csv", ROOT / "data" / "raw" / "wholesale_DE-LU.csv",
           here / "network.py", here / "market_run.py", here / "zonal_uc.py", here / "zonal_fb.py",
           NB_PRICES, GRID / "border_flows_country_hourly_2025.csv", GRID / "interconnectors_clusters.csv",
           GRID / "zone_configs.csv", CNEC_FILE, RE_ERA5,  # RE_ERA5: regional wind/solar split (added 2026-11-10)
           here / "zone_pieces.py", GRID / "zone_piece_shares.csv", GRID / "zone_piece_units.csv"]  # 2026-11-23
    return hashlib.sha1(b"".join(p.read_bytes() for p in src) + config.encode()
                        + (b"fixed shares" if fixed_shares else b"")).hexdigest()


def flow_based_domain(config: str):
    """Zonal PTDF (CNEC x zone), RAM+ / RAM- (hours of 2025 x CNEC) and zone names from the zone runs' own method,
    on the base flows of the main model's one-zone market."""
    ctx = build_context(MIN_STABLE, n1_limit=N1_LIMIT, n1_voltages=(380,), unit_commitment=True, uc_starts="cost",
                        neighbours="spread")
    g = dict(bus_list=ctx["bus_list"], merged=ctx["merged"],  # zone per substation (2026-11-23)
             dispatch=pd.DataFrame(columns=ctx["blocks"].index), h=ctx["h"], mon=ctx["mon"], outages=ctx["outages"],
             m=ctx["m"], branches=ctx["branches"], cluster_of=ctx["cluster_of"], pb=ctx["pb"], pj=ctx["pj"],
             ps=ctx["ps"], f0=ctx["f0"], p0=ctx["p0"], rating_t=ctx["rating_t"],
             block_p_nom=ctx["blocks"]["p_nom_MW"].values, b0=ctx["b0"], b1=ctx["b1"],
             re_bus=ctx["curt"].mean(axis=0).sum(axis=1), n1_limit=ctx["n1_limit"], cnec_source=CNEC_FILE)
    zm = ZonalMarket(None, config, g, domain_only=True)
    assert len(ctx["times"]) == 8760
    return zm.zones, zm.zptdf, zm.ram_pos, zm.ram_neg


def neighbour_shares(zone_of: pd.Series, zones: list, config: str | None = None) -> pd.DataFrame:
    """Share of each neighbour price zone's exchange per German zone (its tie capacity there); rows = links."""
    ic = interconnectors(config)  # with config: the zone piece of each tie's German substation
    ic = ic[ic["country"].isin(neighbour_zones()["country"].unique())].copy()
    ic["nb"] = [NB_ZONE_OF.get((c, k), c) for c, k in zip(ic["country"], ic["kind"])]
    ic["zone"] = ic["cluster"].map(zone_of)
    cap = ic.groupby(["nb", "zone"])["capacity_MW"].sum()
    share = (cap / cap.groupby(level="nb").transform("sum")).unstack("zone", fill_value=0.0)
    share = share.reindex(columns=zones, fill_value=0.0)
    share.index = [f"NB {nb} exchange" for nb in share.index]
    assert np.allclose(share.sum(axis=1), 1.0)
    return share


def zone_pairs(zone_of: pd.Series, config: str | None = None) -> pd.DataFrame:
    """Dynamic split (Lukas 2026-11-10): one row per neighbour price zone × German zone it borders, with the tie
    capacity, the exchange limit (AC × NB_AC_LIMIT + HVDC, as network.neighbour_zones), the limit's share of the
    neighbour zone's total and the cluster with the largest ties of the pair (the zone is a copper plate in the market,
    so the cluster only matters for the bookkeeping). With config, "cluster" is the zone piece of the ties' German
    substations (zones per substation, 2026-11-23)."""
    ic = interconnectors(config)
    ic = ic[ic["country"].isin(neighbour_zones()["country"].unique())].copy()
    ic["nb"] = [NB_ZONE_OF.get((c, k), c) for c, k in zip(ic["country"], ic["kind"])]
    ic["zone"] = ic["cluster"].map(zone_of)
    assert ic["zone"].notna().all(), "an interconnector cluster without a zone"
    ic["limit"] = ic["capacity_MW"] * np.where(ic["kind"] == "AC", NB_AC_LIMIT, 1.0)
    pr = ic.groupby(["nb", "zone"]).agg(capacity_MW=("capacity_MW", "sum"), limit_MW=("limit", "sum")).reset_index()
    pr["cluster"] = [ic[(ic["nb"] == a) & (ic["zone"] == z)].groupby("cluster")["capacity_MW"].sum().idxmax()
                     for a, z in zip(pr["nb"], pr["zone"])]
    pr["share"] = pr["limit_MW"] / pr.groupby("nb")["limit_MW"].transform("sum")
    pr["cap_share"] = pr["capacity_MW"] / pr.groupby("nb")["capacity_MW"].transform("sum")  # = the old fixed split
    pr["link"] = "NB " + pr["nb"] + " > " + pr["zone"]
    return pr.set_index("link")


def add_zone_links(n, zone_of: pd.Series, zones: list, config: str | None = None) -> pd.DataFrame:
    """Dynamic split: the neighbour's exchange link (price curve and price-gap rule on its total, network.
    add_neighbour_curves) now ends at a hub bus "NB <zone> hub"; from the hub one link per German zone the neighbour
    borders carries that zone's part, limited per hour to the pair's tie limit (never below the pair's share of the
    measured flow, so the measured flow always stays possible). The market chooses the split every hour. Returns the
    weights of the zone links in the zone net positions (1 for the link's own zone), as neighbour_shares."""
    pairs = zone_pairs(zone_of, config)
    nbz = neighbour_zones(config)
    flows = pd.read_csv(GRID / "border_flows_country_hourly_2025.csv", index_col="time", parse_dates=["time"])
    flows = flows.reindex(n.snapshots)
    for nb, z in nbz.iterrows():
        hub, ex = f"NB {nb} hub", f"NB {nb} exchange"
        assert ex in n.links.index, f"{ex} missing: build the network with neighbours='spread'"
        n.add("Bus", hub, x=n.buses.at[z["cluster"], "x"], y=n.buses.at[z["cluster"], "y"], v_nom=380, carrier="AC")
        n.links.at[ex, "bus1"] = hub
        measured = measured_by_zone(n.snapshots)[nb].abs()  # DK1 / DK2 measured separately (2026-11-23)
        for link, r in pairs[pairs["nb"] == nb].iterrows():
            lim = np.maximum(r["limit_MW"], measured * r["share"])
            p_nom = float(lim.max())
            n.add("Link", link, bus0=hub, bus1=r["cluster"], carrier="nb_zone_link", p_nom=p_nom,
                  p_max_pu=lim / p_nom, p_min_pu=-lim / p_nom)
    n.add("Carrier", "nb_zone_link")
    w = pd.DataFrame(0.0, index=pairs.index, columns=zones)
    for link, r in pairs.iterrows():
        w.at[link, r["zone"]] = 1.0
    return w


def zone_link_exchange(n) -> pd.DataFrame:
    """The market's exchange per neighbour price zone and German zone [MW, + = import], columns "<nb>|<zone>"."""
    lk = n.links.index[n.links["carrier"] == "nb_zone_link"]
    x = n.links_t.p0[lk].copy()
    x.columns = [name.removeprefix("NB ").replace(" > ", "|") for name in lk]
    return x


def transit_rules(n, sns, pairs: pd.DataFrame, state: dict) -> None:
    """extra_functionality for the dynamic split (2026-11-10, after the May test: without it the neighbours became a
    free transit between German zones, e.g. North-West -> NL -> South at 2.4 GW in most hours):
    - no transit: per neighbour with several zone links and hour, all its links run in one direction (binary
      "Zone-link-import" in the unit-commitment stage; in fix-and-resolve the direction is fixed from that stage, so
      the price stage stays an LP)
    - tie-breaker: SPLIT_EPS €/MWh per MW a link deviates from the capacity split (cap_share × the neighbour's total),
      so the split stays at the old fixed shares where nothing depends on it and moves only where it pays"""
    multi = pairs[pairs["nb"].duplicated(keep=False)]
    if multi.empty:
        return
    m = n.model
    lk = m["Link-p"]
    snap = sns.rename("snapshot")
    nbs = sorted(multi["nb"].unique())
    if state["stage"] == "uc":
        d = m.add_variables(binary=True, coords=[snap, pd.Index(nbs, name="nb")], name="Zone-link-import")
    pens = []
    for nb in nbs:
        total = lk.sel(name=f"NB {nb} exchange")
        for link, r in multi[multi["nb"] == nb].iterrows():
            tag = link.replace(" ", "_")
            x = lk.sel(name=link)
            ub = xr.DataArray((n.links_t.p_max_pu.loc[sns, link] * n.links.at[link, "p_nom"]).values, coords=[snap])
            if state["stage"] == "uc":
                m.add_constraints(x - d.sel(nb=nb) * ub <= 0, name=f"No-transit-imp-{tag}")
                m.add_constraints(x - d.sel(nb=nb) * ub >= -ub, name=f"No-transit-exp-{tag}")
            else:
                imp = xr.DataArray(state["dir"].loc[sns, nb].values, coords=[snap])
                m.add_constraints(x <= ub * imp, name=f"No-transit-imp-{tag}")
                m.add_constraints(x >= -ub * (1 - imp), name=f"No-transit-exp-{tag}")
            u = m.add_variables(lower=0, coords=[snap], name=f"Split-dev-{tag}")
            m.add_constraints(u - x + r["cap_share"] * total >= 0, name=f"Split-dev-pos-{tag}")
            m.add_constraints(u + x - r["cap_share"] * total >= 0, name=f"Split-dev-neg-{tag}")
            pens.append(u.sum())
    m.add_objective(m.objective.expression + SPLIT_EPS * sum(pens), overwrite=True)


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


def solve(n, days: list, ef, zones: list, zone_of: pd.Series, state: dict | None = None
          ) -> tuple[pd.DatetimeIndex, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Unit commitment day by day with look-ahead, then the price by fix-and-resolve month by month (as
    market_run.solve_uc / fix_and_resolve, with the zone rows). Returns the hours, zone prices, net positions and the
    neighbours' curve prices (network.curve_prices)."""
    sns = n.snapshots
    gap = {"MIPGap": MIP_GAP} if SOLVER == "gurobi" else {"mip_rel_gap": MIP_GAP}
    t0, took = time.time(), []
    for i, d in enumerate(days):
        t1 = time.time()
        window = sns[24 * d: 24 * (d + 1) + LOOKAHEAD]
        status, condition = n.optimize(snapshots=window, **PYPSA_KW, **gap, extra_functionality=ef)
        assert status == "ok", f"day {window[0]:%Y-%m-%d}: {status} {condition}"
        if state is not None and "Zone-link-import" in n.model.solution:  # direction per neighbour, kept day
            sol = n.model.solution["Zone-link-import"].to_pandas()
            state["dir"].loc[window[:24], sol.columns] = sol.loc[window[:24]].round().values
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
    prices, npos, curves = [], [], []
    t1 = time.time()
    if state is not None:
        state["stage"] = "fix"  # directions fixed from the unit-commitment stage: the price stage stays an LP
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
            curves.append(curve_prices(n).loc[month.index])
    finally:  # restore the unit-commitment settings (share_equal_cost keeps committable blocks as solved)
        g.loc[uc, "committable"] = True
        for a, df in saved.items():
            n.generators_t[a] = df
    print(f"  fix-and-resolve (zone prices) solved in {time.time() - t1:.0f} s", flush=True)
    return kept, pd.concat(prices), pd.concat(npos), pd.concat(curves)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="z2", help="zone configuration (zone_configs.csv column)")
    parser.add_argument("--month", type=int, help="only this month (test; no cache)")
    parser.add_argument("--test-days", type=int, help="only the first N days, cache with suffix _test (code check)")
    parser.add_argument("--fixed-shares", action="store_true",
                        help="old split: neighbour exchange over the zones by fixed tie-capacity shares (suffix _fixshare)")
    args = parser.parse_args()
    t_all = time.time()

    zones, zptdf, ram_pos, ram_neg = flow_based_domain(args.config)
    print(f"flow-based domain: {len(zones)} zones, {len(zptdf)} CNECs; set up after {time.time() - t_all:.0f} s")
    # zones per substation (2026-11-23): clusters cut by a zone border are split into zone pieces (zone_pieces.py)
    n = build_network(level="clusters", lignite_cap="monthly", unit_commitment=True, neighbours="spread",
                      zones=args.config)
    n.lines["s_nom"] = 1e6  # inside a zone: no grid limits (as market_run.solve)
    zone_of = piece_zone(args.config).reindex(german_buses(n))
    assert zone_of.notna().all(), "a piece without a zone"
    if args.fixed_shares:  # old split (before 2026-11-10): each neighbour's exchange by fixed tie-capacity shares
        nb_share = neighbour_shares(zone_of, zones, args.config)
        print("neighbour exchange shares per zone (fixed):\n", nb_share.round(2).to_string())
    else:  # dynamic split: one link per neighbour zone × German zone, the market chooses the split every hour
        nb_share = add_zone_links(n, zone_of, zones, args.config)
        print("neighbour links per German zone (tie limit, MW):\n",
              zone_pairs(zone_of, args.config)[["limit_MW", "share", "cluster"]].round(2).to_string())
    sfx = "_fixshare" if args.fixed_shares else ""
    state = None
    if not args.fixed_shares:
        pairs = zone_pairs(zone_of, args.config)
        multi = sorted(pairs.loc[pairs["nb"].duplicated(keep=False), "nb"].unique())
        state = dict(stage="uc", dir=pd.DataFrame(np.nan, index=n.snapshots, columns=multi))

    def ef(nn, sns):
        zonal_rules(nn, sns, zones, zone_of, nb_share, zptdf, ram_pos, ram_neg)
        if state is not None:
            transit_rules(nn, sns, pairs, state)
    sns = n.snapshots
    days = [d for d in range(len(sns) // 24) if args.month is None or sns[24 * d].month == args.month]
    days = days[:args.test_days] if args.test_days else days
    kept, zp, npos, curve = solve(n, days, ef, zones, zone_of, state)

    hrs = sns.get_indexer(kept)
    fl = npos.values @ zptdf.T  # hours x CNEC
    use = np.maximum(fl / ram_pos[hrs], -fl / ram_neg[hrs]).max(axis=1)
    at = use >= 0.999
    gap = (zp.max(axis=1) - zp.min(axis=1)).values
    assert np.abs(npos.sum(axis=1)).max() < 1.0, "zone net positions do not add up to the neighbour trade"
    ex_zone = market_exchange(n, by="zone").loc[kept]
    out = zp.add_prefix("price_").join(npos.add_prefix("net_position_")).join(ex_zone.add_prefix("exchange_"))
    out = out.join(curve.add_prefix("curve_")).assign(fb_use=use, price_real=real_day_ahead(kept).values)
    if not args.fixed_shares:  # the market's split per neighbour zone × German zone (+ = import)
        zx = zone_link_exchange(n).loc[kept]
        out = out.join(zx.add_prefix("zx_"))
        print("mean split per neighbour (GW, + = import): " + ", ".join(
            f"{c} {v / 1e3:+.2f}" for c, v in zx.mean().items()))
    out.index.name = "time_utc"
    if args.month:
        out.round(2).to_csv(GRID / f"zonal_uc_test_2025_{args.config}{sfx}_m{args.month}.csv")
    else:
        assert len(kept) == 8760 or args.test_days
        tag = "_test" if args.test_days else ""
        out.round(2).to_csv(GRID / f"zonal_uc_market_2025_{args.config}{sfx}{tag}.csv")
        gen = n.generators
        conv = gen.index[~gen.carrier.isin(FIXED + ["net_import"] + NB_CARRIERS)]
        dispatch = share_equal_cost(n, conv, region=zone_of).loc[kept]  # equal-cost blocks share only within a zone
        re = gen.index[gen["carrier"].isin(CURTAILABLE)]
        avail = n.get_switchable_as_dense("Generator", "p_max_pu")[re] * gen.loc[re, "p_nom"]
        curt = (avail - n.generators_t.p[re]).loc[kept].clip(lower=0.0)
        curt_zone = curt.T.groupby(gen.loc[re, "bus"].map(zone_of).values).sum().T.reindex(columns=zones, fill_value=0)
        ex = market_exchange(n).loc[kept]  # per country (+ = import), for the redispatch's border injections
        status = n.generators_t.status.loc[kept]
        path = cache_path(args.config, args.fixed_shares)
        path = path.with_stem(path.stem + tag)
        dyn = {} if args.fixed_shares else dict(exchange_zone=zx.values, zone_links=zx.columns.values)
        np.savez_compressed(path, key=cache_key(args.config, args.fixed_shares), p=dispatch.values, **dyn,
                            blocks=dispatch.columns.values, status=status.values, uc=status.columns.values,
                            curt_zone=curt_zone.values, zones=np.array(zones), price=zp.values,
                            net_position=npos.values, exchange=ex.values, countries=ex.columns.values, fb_use=use,
                            n_cnec=len(zptdf), nb_price=curve.values, nb_zones=curve.columns.values)
        print(f"cache written: {path.name}; market curtailment "
              f"{curt_zone.sum().sum() / 1e6:.2f} TWh")

    print(f"\nzone prices (€/MWh, mean): " + ", ".join(f"{z} {zp[z].mean():.1f}" for z in zones)
          + f"; real {out['price_real'].mean():.1f}; hours at a flow-based limit {at.sum()}, with a zone price gap "
          f"> 0.5: {(gap > 0.5).sum()} (off the limit max gap {gap[~at].max() if (~at).any() else 0:.2f}); "
          f"total {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()

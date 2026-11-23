"""Grid model step 5: a north/south split of the German bidding zone (DE2) and a nodal benchmark.

Zones (decided 2026-10-26): the DE2 configuration of the ENTSO-E Bidding Zone Review 2025 (map in its Annex I)
follows our TSO nodes: north = 50Hertz + TenneT North, south = Amprion + TenneT South + TransnetBW.

Exchange capacity between the zones (decided 2026-10-26: from the grid, every hour, a simplified flow-based
approach): a north->south transfer of 1 MW raises generation in the north and lowers it in the south, each spread over
the zone's conventional plants by capacity (generation shift keys); its effect on each critical real line
(critical_lines.py) is the line's zone-to-zone sensitivity. Lines with a sensitivity of at least CNE_THRESHOLD (5 %,
as in the Core flow-based capacity calculation) are cross-zonal critical lines; the others do not limit trade
between the zones. Per hour and line: the flow without any north/south exchange F0 = status-quo market flow −
sensitivity × status-quo transfer; the margin left for the exchange is RAM = limit − F0 in the direction of the flow
(limit + F0 against it), but at least MIN_RAM = 70 % of the limit: EU Regulation 2019/943 Art. 16(8) requires TSOs to
offer at least 70 % of each critical element's capacity for cross-zonal trade, flows inside a zone may not take more.
(Without this rule some lines, already overloaded by flows inside a zone, gave a capacity of 0 in 97 % of hours.)
The capacity north->south is the smallest RAM / sensitivity over the cross-zonal lines, likewise south->north.
Lines inside a zone do not limit the zonal market; they and anything above a line's RAM are handled by redispatch
afterwards, as today.

Cases (each at the critical-line limit of --margin, default 80 %, sensitivity 70 %):
- zonal: market with two zones (lines inside a zone unlimited, the zones joined by one link limited by the hourly
  capacity), then redispatch on the critical lines starting from the zonal dispatch (redispatch.py). In the zonal
  market wind and solar can be curtailed at the curtailment cost (= bid of −46 €/MWh, roughly the lost market
  premium): without it a zone with much wind and must-run CHP had more power than its load plus the export capacity
  (infeasible). Market curtailment is passed on to the redispatch as reduced feed-in.
- nodal: market with all critical lines (one price per cluster); wind and solar may be curtailed at the
  curtailment cost; no redispatch needed (benchmark)

Cross-border flows stay at their measured 2025 values in every case (limitation: a zone split would change trade).

Outputs (suffix _margin70 for 70 %)
- data/processed/grid/zonal_capacity_2025.csv           hourly capacity north->south / south->north [MW], status-quo
                                                        transfer, limiting line
- data/processed/grid/zonal_market_hourly_2025.csv      hourly zone prices, transfer, capacity, load per zone
- data/processed/grid/redispatch_*_2025_zonal.csv       redispatch after the zonal market (as redispatch.py)
- data/processed/grid/nodal_market_hourly_2025.csv      hourly price per cluster

Run:  .venv/bin/python scripts/grid/zones.py capacity|zonal|nodal [--margin 0.7]   (after critical_lines.py)
"""

import argparse
import logging

import numpy as np
import pandas as pd
from market_run import share_equal_cost, solve
from network import FIXED, GRID, build_network
from redispatch import (CRITICAL_MARGIN, CURTAIL_COST, MIN_STABLE, CriticalLines, add_curtailment, add_redispatch,
                        report_critical, solve_months, summarise)

NORTH = ("50Hertz", "TenneT_North")
CNE_THRESHOLD = 0.05
MIN_RAM = 0.7  # EU Regulation 2019/943 Art. 16(8): at least 70 % of a critical element's capacity for cross-zonal trade


def zones() -> pd.Series:
    """Cluster -> 'north' / 'south'."""
    node = pd.read_csv(GRID / "clusters.csv").set_index("cluster")["node"]
    return pd.Series(np.where(node.isin(NORTH), "north", "south"), index=node.index)


def net_export_north(n) -> pd.Series:
    """Hourly net export of the northern zone [MW] = its generation (incl. imports) − its load."""
    z = zones()
    gen = n.generators_t.p.T.groupby(n.generators["bus"].map(z)).sum().T
    load = n.loads_t.p_set.T.groupby(n.loads["bus"].map(z)).sum().T
    return gen["north"] - load["north"]


def transfer_sensitivity(n, crit: CriticalLines) -> pd.Series:
    """Per critical line: flow change for 1 MW north->south (zones' conventional plants by capacity)."""
    gen = n.generators
    conv = crit.group.index[~gen.loc[crit.group.index, "carrier"].isin(FIXED + ["net_import"])]
    z = gen.loc[conv, "bus"].map(zones())
    gsk = pd.Series(0.0, index=crit.s.columns)
    for zone, sign in (("north", 1.0), ("south", -1.0)):
        cap = gen.loc[conv[z == zone], "p_nom"]
        w = (cap / cap.sum()).groupby(crit.group[cap.index].values).sum()
        gsk = gsk.add(sign * w, fill_value=0)
    return pd.Series(crit.s.values @ gsk.reindex(crit.s.columns).values, index=crit.s.index)


def capacity(margin: float) -> pd.DataFrame:
    """Hourly exchange capacity between the zones from the status-quo market and the critical lines."""
    n = build_network(level="clusters")
    solve(n)
    t0 = net_export_north(n)
    crit = CriticalLines(n, margin)
    ptdf = transfer_sensitivity(n, crit)
    cne = ptdf.index[ptdf.abs() >= CNE_THRESHOLD]
    lim, s = crit.limit[cne], ptdf[cne]
    f0 = crit.f_market[cne] - np.outer(t0.values, s.values)  # flow without north/south exchange
    ram_pos = (-f0 + lim).clip(lower=MIN_RAM * lim, axis=1)  # room for flow in the line's positive direction
    ram_neg = (f0 + lim).clip(lower=MIN_RAM * lim, axis=1)
    pos = pd.DataFrame(np.broadcast_to((s > 0).values, f0.shape), index=f0.index, columns=f0.columns)
    ns = (ram_pos / s).where(pos, ram_neg / -s)  # transfer north->south until the line's RAM is used up
    sn = (ram_neg / s).where(pos, ram_pos / -s)
    out = pd.DataFrame({
        "status_quo_transfer_MW": t0,
        "cap_north_to_south_MW": ns.min(axis=1),
        "cap_south_to_north_MW": sn.min(axis=1),
        "limiting_line_north_to_south": ns.idxmin(axis=1),
        "limiting_line_south_to_north": sn.idxmin(axis=1),
        "min_ram_used_north_to_south": ram_pos.where(pos, ram_neg).le(MIN_RAM * lim + 1e-6, axis=1).any(axis=1)})
    out.index.name = "time_utc"
    print(f"{len(cne)} of {len(ptdf)} critical lines are cross-zonal (|sensitivity| >= {CNE_THRESHOLD:.0%}); "
          f"largest sensitivities:\n{ptdf[cne].sort_values(key=abs, ascending=False).head(8).round(3).to_string()}")
    q = out[["status_quo_transfer_MW", "cap_north_to_south_MW", "cap_south_to_north_MW"]].quantile(
        [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]) / 1e3
    print("GW:\n" + q.round(1).to_string())
    above = (out["status_quo_transfer_MW"] > out["cap_north_to_south_MW"] + 1)
    print(f"hours in which the status-quo transfer exceeds the capacity (zones would split): {above.sum()} "
          f"({above.mean():.0%})")
    print("most frequent limiting lines north->south:\n"
          + out.loc[above, "limiting_line_north_to_south"].value_counts().head(6).to_string())
    return out


def zonal_market(margin: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Market with two zones: lines inside a zone unlimited, the zones joined by one link with the hourly capacity."""
    sfx = suffix_for(margin)
    cap = pd.read_csv(GRID / f"zonal_capacity_2025{sfx}.csv", index_col=0, parse_dates=True)
    n = build_network(level="clusters")
    z = zones()
    cross = n.lines.index[n.lines["bus0"].map(z) != n.lines["bus1"].map(z)]
    n.remove("Line", cross)
    n.determine_network_topology()
    assert len(n.sub_networks) == 2, "each zone must be connected on its own"
    north, south = z.index[z == "north"][0], z.index[z == "south"][0]
    add_curtailment(n, CURTAIL_COST)
    big = 1e5
    n.add("Link", "north-south exchange", bus0=north, bus1=south, p_nom=big,
          p_max_pu=cap["cap_north_to_south_MW"].reindex(n.snapshots).values / big,
          p_min_pu=-cap["cap_south_to_north_MW"].reindex(n.snapshots).values / big)
    solve(n)
    conv = n.generators.index[~n.generators["carrier"].isin(FIXED + ["net_import", "curtail"])]
    dispatch = share_equal_cost(n, conv, z)
    curtail = n.generators_t.p.loc[:, n.generators["carrier"] == "curtail"]  # ≤ 0, "<cluster> <tech> curtail"
    price = n.buses_t.marginal_price
    assert price[z.index[z == "north"]].sub(price[north], axis=0).abs().max().max() < 1e-6, "one price per zone"
    load = n.loads_t.p_set.T.groupby(n.loads["bus"].map(z)).sum().T
    mc = n.get_switchable_as_dense("Generator", "marginal_cost")[conv]
    hourly = pd.DataFrame({
        "price_north": price[north], "price_south": price[south],
        "transfer_north_to_south_MW": n.links_t.p0["north-south exchange"],
        "cap_north_to_south_MW": cap["cap_north_to_south_MW"].reindex(n.snapshots).values,
        "cap_south_to_north_MW": cap["cap_south_to_north_MW"].reindex(n.snapshots).values,
        "load_north_MW": load["north"], "load_south_MW": load["south"],
        "generation_cost_EUR": (dispatch * mc).sum(axis=1),
        "market_curtailment_MW": -curtail.sum(axis=1)})
    hourly.index.name = "time_utc"
    hourly.round(3).to_csv(GRID / f"zonal_market_hourly_2025{sfx}.csv")
    split = (hourly["price_south"] - hourly["price_north"]).abs() > 0.01
    w = hourly[["load_north_MW", "load_south_MW"]]
    print(f"zonal market: zones split in {split.sum()} h ({split.mean():.0%}); load-weighted price north "
          f"{(hourly['price_north'] * w['load_north_MW']).sum() / w['load_north_MW'].sum():.1f}, south "
          f"{(hourly['price_south'] * w['load_south_MW']).sum() / w['load_south_MW'].sum():.1f} €/MWh; "
          f"generation cost {hourly['generation_cost_EUR'].sum() / 1e9:.3f} bn €, market curtailment "
          f"{hourly['market_curtailment_MW'].sum() / 1e6:.2f} TWh")
    return dispatch, curtail, hourly


def redispatch_after(dispatch: pd.DataFrame, curtail: pd.DataFrame, margin: float, case: str) -> None:
    """Redispatch on the critical lines starting from a given market dispatch (as redispatch.py --critical-lines);
    wind/solar curtailed in the market enter with their reduced feed-in."""
    sfx = f"{suffix_for(margin)}_clusters_critical_{case}"
    n = build_network(level="clusters")
    fixed = curtail.columns.str.removesuffix(" curtail")
    p_nom = n.generators.loc[fixed, "p_nom"].values
    feed_in = n.get_switchable_as_dense("Generator", "p_max_pu")[fixed] * p_nom + curtail.values
    n.generators_t.p_max_pu[fixed] = feed_in.values / p_nom
    n.generators_t.p_min_pu[fixed] = feed_in.values / p_nom
    add_redispatch(n, dispatch, CURTAIL_COST, "clusters", MIN_STABLE)
    n.lines["s_nom"] = 1e6
    crit = CriticalLines(n, margin)
    crit.f_market = crit.flows_of(dispatch)  # the starting point is this market, not the one-zone market
    crit.add_violations(crit.f_market)
    print(f"critical line-hours above the limit after the {case} market: {sum(map(len, crit.active.values())):,}")
    solve_months(n, crit)
    market_flows = pd.DataFrame(0.0, index=n.snapshots, columns=n.lines.index)  # equivalent lines carry no limit
    summarise(n, dispatch, market_flows, CURTAIL_COST, sfx)
    report_critical(crit, sfx)


def nodal_prices(n, crit: CriticalLines, conv: pd.Index, mc: pd.DataFrame) -> pd.DataFrame:
    """Nodal price per cluster [€/MWh] = system price + Σ over critical lines of shadow price × the line's sensitivity
    to the cluster's load ('cluster|load'). The line limits act on the injection groups, not on the clusters' energy
    balance, so the balance's dual is one system price; the locational part comes from the line limits (LMP formula).
    The sign is checked against plants that set the price (strictly between their limits)."""
    lam = n.buses_t.marginal_price.iloc[:, 0]
    mu = pd.concat(crit.duals).reindex(n.snapshots).fillna(0.0)
    sens = crit.s.T  # groups × lines
    val = mu.values @ sens.T.values  # hours × groups: Σ_l μ_l S_l,g
    val = pd.DataFrame(val, index=n.snapshots, columns=sens.index)
    p = n.generators_t.p[conv]
    p_min = n.get_switchable_as_dense("Generator", "p_min_pu")[conv] * n.generators.loc[conv, "p_nom"]
    p_max = n.get_switchable_as_dense("Generator", "p_max_pu")[conv] * n.generators.loc[conv, "p_nom"]
    marginal = (p > p_min + 1) & (p < p_max - 1)
    g = crit.group[conv].values
    errs = {}
    for sign in (1.0, -1.0):
        lmp = lam.values[:, None] + sign * val[g].values
        errs[sign] = np.abs(lmp - mc[conv].values)[marginal.values].mean()
    sign = min(errs, key=errs.get)
    print(f"nodal prices: mean |price − marginal cost| of price-setting plants {errs[sign]:.3f} €/MWh "
          f"(other sign {errs[-sign]:.1f})")
    assert errs[sign] < 1.0, "nodal prices do not match the price-setting plants"
    clusters = n.buses.index
    return pd.DataFrame(lam.values[:, None] + sign * val[[f"{c}|load" for c in clusters]].values,
                        index=n.snapshots, columns=clusters)


def nodal_market(margin: float) -> None:
    """Market with all critical lines: one price per cluster, no redispatch needed (benchmark)."""
    sfx = suffix_for(margin)
    n = build_network(level="clusters")
    n.lines["s_nom"] = 1e6  # the critical real lines are the grid limits
    add_curtailment(n, CURTAIL_COST)
    crit = CriticalLines(n, margin)
    crit.add_violations(crit.f_market)  # start from the line-hours above the limit in the one-zone market
    solve_months(n, crit)
    gen = n.generators
    conv = gen.index[~gen["carrier"].isin(FIXED + ["net_import", "curtail"])]
    curtail = gen.index[gen["carrier"] == "curtail"]
    mc = n.get_switchable_as_dense("Generator", "marginal_cost")
    price = nodal_prices(n, crit, conv, mc)
    load = n.loads_t.p_set.set_axis(n.loads["bus"].values, axis=1)
    z = zones()
    hourly = pd.DataFrame({
        "generation_cost_EUR": (n.generators_t.p[conv] * mc[conv]).sum(axis=1),
        "curtailment_MW": -n.generators_t.p[curtail].sum(axis=1),
        "curtailment_cost_EUR": -(n.generators_t.p[curtail] * CURTAIL_COST).sum(axis=1),
        "consumer_cost_north_EUR": (price[load.columns] * load).T.groupby(z[load.columns].values).sum().T["north"],
        "consumer_cost_south_EUR": (price[load.columns] * load).T.groupby(z[load.columns].values).sum().T["south"]})
    hourly.index.name = "time_utc"
    hourly.round(1).to_csv(GRID / f"nodal_market_hourly_2025{sfx}.csv")
    price.round(3).to_csv(GRID / f"nodal_prices_2025{sfx}.csv")
    lw = (price[load.columns] * load).sum() / load.sum()
    print(f"nodal market: generation cost {hourly['generation_cost_EUR'].sum() / 1e9:.3f} bn €, curtailment "
          f"{hourly['curtailment_MW'].sum() / 1e6:.2f} TWh; load-weighted price per cluster [€/MWh]:\n"
          + lw.groupby(z[lw.index].values).describe()[["min", "50%", "max"]].round(1).to_string())
    report_critical(crit, f"{sfx}_clusters_critical_nodal")


def suffix_for(margin: float) -> str:
    return "" if margin == CRITICAL_MARGIN else f"_margin{margin * 100:.0f}"


def main() -> None:
    logging.getLogger("pypsa").setLevel(logging.WARNING)
    logging.getLogger("linopy").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["capacity", "zonal", "nodal"])
    parser.add_argument("--margin", type=float, default=CRITICAL_MARGIN)
    args = parser.parse_args()
    sfx = suffix_for(args.margin)
    if args.case == "capacity":
        capacity(args.margin).round(1).to_csv(GRID / f"zonal_capacity_2025{sfx}.csv")
    elif args.case == "zonal":
        dispatch, curtail, _ = zonal_market(args.margin)
        redispatch_after(dispatch, curtail, args.margin, "zonal")
    else:
        nodal_market(args.margin)


if __name__ == "__main__":
    main()

"""Grid model: the one-zone day-ahead market 2025 (one price for Germany, no grid limits) and its backtest.

What the day-ahead market does: all of Germany (DE-LU) is one bidding zone, so the exchange ignores the internal grid
and runs the cheapest plants wherever they are. The model copies that: one German node (network.py), so there is one
price; each plant block keeps its cluster for the redispatch.

With load and feed-in fixed, the model decides which conventional plants cover the rest, how much wind and solar stops
at negative prices and (neighbours="spread", the main model) how much Germany trades with each neighbour at its real
day-ahead price. Plant costs follow the monthly fuel and CO2 prices of 2025, the CHP plants keep a must-run floor per
TSO node and lignite a monthly availability (network.py).

Unit commitment (network.build_network; decided by Lukas 2026-11-06): lignite plants and coal / CCGT blocks switch on
and off (minimum load, minimum up/down times, start-up cost; PyPSA-Eur's literature values), wind and solar may stop in
the market at 0 €/MWh (-1 until 2026-12-03), the CHP floor is a sum rule. Solved like the day-ahead market, one day at a time: each day is a
MILP over that day plus the next day as look-ahead (48 h), only the first 24 h are kept, and the next day starts from
their on/off history (PyPSA reads the status of the hours already solved). A MILP has no prices, so the price comes from
fix-and-resolve (Lukas 2026-11-03): with every plant's on/off status fixed, the same market is solved again as an LP and
its duals are the price; start-up and stand-by costs shape the on/off decisions but are not in the price. In a surplus
hour the plants that are on sit at minimum load and wind/solar are curtailed, so the price is their bid (0 €/MWh). Wind
and solar offer what was fed in plus, in hours with a real price <= 0, what stopped on its own in reality
(network.re_offer_extra, from the TSOs' day-ahead forecast; Lukas 2026-11-06), because SMARD shows only what the market
accepted.

The full-year market of the model runs is solved and cached by n1_redispatch.py --market-only (uc_market); this script
is the test run: --months M [M ...] solves only these months (suffix _m<M>; May ~2.3 min on the Mac with Gurobi) and
writes the backtest. --neighbours measured = every cross-border flow fixed at its measured value (comparison, suffix
_nbfixed). Removed 2026-12-01 (Lukas: old comparisons; in git at 75f9781b): the LP market without unit commitment, the
5-node level, the "curve" neighbours without the price-gap rule and the must-run / fuel-price variants.

Outputs (times in UTC)
- data/processed/grid/market_run_hourly_2025{suffix}.csv     model vs. actual day-ahead price and conventional
                                                             generation, the wind/solar offer, the part of it that
                                                             stopped in reality, and the market curtailment
- data/processed/grid/market_uc_run_2025{suffix}.npz         (git-ignored) on/off status, output, minimum up/down times
                                                             per plant, for tests/test_market_uc.py
- data/processed/grid/market_run_exchange_2025{suffix}.csv   exchange per neighbour price zone, model vs. measured, and
                                                             each neighbour's price on its curve (neighbours="spread")
- data/processed/grid/market_run_dispatch_2025{suffix}.csv   model dispatch per cluster × plant type, hourly, long format
- data/processed/grid/market_run_node_check_2025{suffix}.csv model vs. SMARD generation per cluster × fuel, TWh

Run:  .venv/bin/python scripts/grid/market_run.py --months 5 [--neighbours measured]   (Gurobi)
"""

import argparse
import time
import logging

import numpy as np
import pandas as pd
from lp_solver import PYPSA_KW, SOLVER

from network import (CONVENTIONAL, CURTAILABLE, FIXED, GERMAN_BUS, GRID, NB_CARRIERS, build_network, curve_prices,
                     market_exchange, measured_by_zone, read_inputs, real_day_ahead)

MIP_GAP = 0.01  # relative optimality gap of the unit-commitment market (MILP)
LOOKAHEAD = 24  # h; unit commitment: each day is solved with the next day as look-ahead (Lukas 2026-11-06)

# EWI plant type → SMARD series, to compare the model with SMARD's generation per control area
TYPE_TO_SMARD = {"Lignite": "lignite", "Coal": "hard_coal", "CCGT": "gas", "OCGT": "gas",
                 "Oil": "other_conventional", "Other": "other_conventional", "Waste": "other_conventional"}


def chp_floor_rules(n, snapshots) -> None:
    """Unit commitment (network.build_network): CHP floor as a sum rule per TSO node and fuel,
    sum of the node's must-run blocks >= floor in every hour (n.meta["chp_floor"])."""
    p = n.model["Generator-p"]
    for name, gens, floor in n.meta.get("chp_floor", []):
        rhs = floor.loc[snapshots].rename_axis("snapshot")
        n.model.add_constraints(p.sel(name=gens).sum("name") >= rhs, name=name)


def solve_uc(n, months: list | None = None) -> None:
    """Unit commitment, one day at a time (see the module docstring): MILP over the day + LOOKAHEAD hours, keep the
    day; then the price by fix-and-resolve. months: only these months (tests); the other hours stay empty."""
    sns = n.snapshots
    days = [d for d in range(len(sns) // 24) if months is None or sns[24 * d].month in months]
    # stop at 1 % optimality gap (Lukas 2026-11-05; at the default 0.01 % one month took 12-35 min)
    gap = {"MIPGap": MIP_GAP} if SOLVER == "gurobi" else {"mip_rel_gap": MIP_GAP}
    t0 = time.time()
    for i, d in enumerate(days):
        window = sns[24 * d: 24 * (d + 1) + LOOKAHEAD]
        status, condition = n.optimize(snapshots=window, **PYPSA_KW, **gap, extra_functionality=chp_floor_rules)
        assert status == "ok", f"day {window[0]:%Y-%m-%d}: {status} {condition}"
        if (i + 1) % 30 == 0 or i + 1 == len(days):
            print(f"  unit commitment: {i + 1} of {len(days)} days solved after {time.time() - t0:.0f} s", flush=True)
    kept = sns[np.concatenate([np.arange(24 * d, 24 * (d + 1)) for d in days])]
    fix_and_resolve(n, kept)


def fix_and_resolve(n, hours: pd.DatetimeIndex) -> None:
    """Market price under unit commitment (Lukas 2026-11-03): fix each plant's on/off status from the MILP (on: between
    minimum load and available capacity, off: 0) and solve the market again as an LP, month by month; its duals are the
    price and its dispatch replaces the MILP's (the same up to ties). With the status fixed nothing links the hours,
    and start-up and stand-by costs are constants. The network's unit-commitment settings are restored afterwards."""
    g = n.generators
    uc = g.index[g["committable"].astype(bool)]
    status = n.generators_t.status.loc[hours, uc].round()
    saved = {a: n.generators_t[a].copy() for a in ("p_min_pu", "p_max_pu", "status")}
    min_load = g.loc[uc, "p_min_pu"].copy()
    p_max = n.get_switchable_as_dense("Generator", "p_max_pu", hours)[uc]
    g.loc[uc, "committable"] = False
    for a, fixed in (("p_min_pu", status.mul(min_load, axis=1)), ("p_max_pu", status * p_max)):
        full = pd.DataFrame(0.0, index=n.snapshots, columns=uc)
        full.loc[hours] = fixed
        n.generators_t[a] = pd.concat([saved[a].drop(columns=uc, errors="ignore"), full], axis=1)
    t0 = time.time()
    try:
        for _, month in hours.to_series().groupby(hours.month):
            res, condition = n.optimize(snapshots=month.index, **PYPSA_KW, extra_functionality=chp_floor_rules)
            assert res == "ok", f"fix-and-resolve {month.index[0]:%Y-%m}: {res} {condition}"
    finally:
        g.loc[uc, "committable"] = True
        for a, df in saved.items():
            n.generators_t[a] = df
    print(f"  fix-and-resolve (price with the on/off status fixed) solved in {time.time() - t0:.0f} s", flush=True)


def market_curtailment(n) -> pd.DataFrame:
    """Wind/solar feed-in and what the market curtailed of it, MW per hour (Germany; unit commitment only)."""
    g = n.generators
    re = g.index[g["carrier"].isin(CURTAILABLE)]
    avail = n.get_switchable_as_dense("Generator", "p_max_pu")[re] * g.loc[re, "p_nom"]
    out = pd.DataFrame({"wind_solar_MW": avail.sum(axis=1),
                        "market_curtailment_MW": (avail - n.generators_t.p[re]).sum(axis=1).clip(lower=0.0)})
    # of the offer: what stopped on its own in reality (estimated, network.re_offer_extra); 0 without it
    out["offer_extra_MW"] = n.meta.get("re_offer_extra", pd.Series(0.0, index=n.snapshots)).reindex(out.index)
    return out


def share_equal_cost(n, conv: pd.Index, region: pd.Series | None = None) -> pd.DataFrame:
    """Spread the dispatch of blocks with identical marginal cost in proportion to their free capacity.

    Each block keeps its must-run minimum; what the group produces above the minima is shared out in proportion
    to each block's room between minimum and available capacity (p_max_pu, e.g. the monthly lignite cap) in that
    hour. With region (location -> zone), blocks are only shared within a zone, so each zone keeps its net position.
    """
    p = n.generators_t.p[conv]
    # blocks with unit commitment keep their solved output (sharing would move output onto plants that are off)
    conv_shared = conv[~n.generators.loc[conv, "committable"].astype(bool).values]
    # same type + same EWI cost = same efficiency, so the same cost in every month
    cost = (n.generators.loc[conv_shared, "carrier"] + " "
            + n.generators.loc[conv_shared, "marginal_cost"].round(6).astype(str))
    if region is not None:
        cost = cost + " " + n.generators.loc[conv_shared, "location"].map(region).astype(str)
    # unit commitment: the CHP floor is a sum rule per TSO node and fuel, so share only within one floor group (fixed
    # 2026-11-06: sharing OCGT output across nodes left e.g. 50Hertz gas up to 374 MW below its floor in 5,781 hours)
    group = {g: name for name, gens, _ in n.meta.get("chp_floor", []) for g in gens}
    cost = cost + " " + pd.Series(conv_shared, index=conv_shared).map(group).fillna("").values
    p_nom = n.generators.loc[conv, "p_nom"]
    p_min = n.get_switchable_as_dense("Generator", "p_min_pu")[conv] * p_nom
    p_max = n.get_switchable_as_dense("Generator", "p_max_pu")[conv] * p_nom
    out = p.copy()
    for _, names in cost.groupby(cost).groups.items():
        if len(names) > 1:
            room = p_max[names] - p_min[names]
            above = (p[names] - p_min[names]).sum(axis=1)
            out[names] = p_min[names] + room.mul(above / room.sum(axis=1), axis=0).fillna(0)
    return out


def main() -> None:
    logging.getLogger("pypsa").setLevel(logging.WARNING)
    logging.getLogger("linopy").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("--months", type=int, nargs="+", help="only these months (tests; suffix _m<M>)")
    parser.add_argument("--neighbours", choices=["spread", "measured"], default="spread",
                        help="spread (main model): neighbours at their real price with the price-gap rule; measured: "
                        "fixed measured flows (suffix _nbfixed)")
    args = parser.parse_args()
    suffix = (("_nbfixed" if args.neighbours == "measured" else "")
              + ("_m" + "-".join(str(m) for m in sorted(args.months)) if args.months else ""))
    n = build_network(neighbours=args.neighbours)
    t0 = time.time()
    solve_uc(n, args.months)
    print(f"market solved in {time.time() - t0:.0f} s")
    solved = n.snapshots if not args.months else n.snapshots[n.snapshots.month.isin(args.months)]

    gen = n.generators
    conv = gen.index[~gen.carrier.isin(FIXED + ["net_import"] + NB_CARRIERS)]
    dispatch = share_equal_cost(n, conv).loc[solved]
    assert (dispatch.le(gen.loc[conv, "p_nom"] + 1e-3)).all().all(), "redistributed dispatch above capacity"
    p_min = (n.get_switchable_as_dense("Generator", "p_min_pu")[conv] * gen.loc[conv, "p_nom"]).loc[solved]
    uc = conv[gen.loc[conv, "committable"].astype(bool).values]
    status = n.generators_t.status.loc[solved, uc].round()  # the minimum load holds only while a plant is on
    p_min[uc] = p_min[uc] * status
    assert (dispatch[uc].where(status == 0, 0.0).abs() < 1e-3).all().all(), "a plant that is off produces"
    assert (dispatch.ge(p_min - 1e-3)).all().all(), "redistributed dispatch below must-run"

    series, _, _ = read_inputs()
    hourly = pd.DataFrame({
        "price_model": n.buses_t.marginal_price.loc[solved, GERMAN_BUS],
        "price_actual": real_day_ahead(n.snapshots).loc[solved],
        "conventional_model_MW": dispatch.sum(axis=1),
        "conventional_actual_MW": series[CONVENTIONAL].sum(axis=1).loc[solved],
        "load_MW": series["load"].sum(axis=1).loc[solved],
    })
    hourly = hourly.join(market_curtailment(n).loc[solved])
    # the rest of the balance (tests/test_market_uc.py): other fixed feed-in and the net import (fixed flows, residual
    # and the neighbours' trade)
    other = gen.index[gen["carrier"].isin([c for c in FIXED if c not in CURTAILABLE])]
    hourly["other_fixed_MW"] = n.generators_t.p.loc[solved, other].sum(axis=1)
    hourly["net_import_MW"] = n.generators_t.p.loc[solved, gen.index[gen["carrier"] == "net_import"]].sum(axis=1)
    if args.neighbours != "measured":
        hourly["net_import_MW"] += market_exchange(n).loc[solved].sum(axis=1)
    np.savez_compressed(GRID / f"market_uc_run_2025{suffix}.npz", hour=n.snapshots.get_indexer(solved),
                        status=status.values.astype(np.int8), p=dispatch[uc].values.astype(np.float32),
                        p_nom=gen.loc[uc, "p_nom"].values, min_load=gen.loc[uc, "p_min_pu"].values,
                        min_up=gen.loc[uc, "min_up_time"].values, min_down=gen.loc[uc, "min_down_time"].values,
                        name=np.asarray(uc, dtype=str), type=np.asarray(gen.loc[uc, "carrier"], dtype=str))
    hourly.index.name = "time_utc"
    hourly.round(3).to_csv(GRID / f"market_run_hourly_2025{suffix}.csv")
    if args.neighbours != "measured":
        model_x = market_exchange(n, by="zone").loc[solved]
        real_x = measured_by_zone(n.snapshots).loc[solved, model_x.columns]  # DK1 / DK2 measured separately
        ex = pd.concat({"model": model_x, "measured": real_x}, axis=1)
        ex.columns = [f"{c}_{k}_MW" for k, c in ex.columns]
        curve = curve_prices(n).loc[solved, model_x.columns]  # the neighbour's price on its curve (2026-11-20)
        ex = ex.join(curve.set_axis([f"{c}_curve_EUR" for c in curve.columns], axis=1))
        ex.index.name = "time_utc"
        ex.round(1).to_csv(GRID / f"market_run_exchange_2025{suffix}.csv")

    by_type = dispatch.T.groupby([gen.loc[conv, "location"], gen.loc[conv, "carrier"]]).sum().T
    long = by_type.stack(["location", "carrier"]).rename("MW").reset_index()
    long.columns = ["time_utc", "node", "type", "MW"]
    long.round(1).to_csv(GRID / f"market_run_dispatch_2025{suffix}.csv", index=False)

    model_twh = long.assign(series=long["type"].map(TYPE_TO_SMARD)).groupby(["node", "series"])["MW"].sum() / 1e6
    smard_twh = series[CONVENTIONAL].loc[solved].sum().rename_axis(["series", "node"]).swaplevel() / 1e6
    check = pd.DataFrame({"model_TWh": model_twh, "smard_TWh": smard_twh}).fillna(0)
    check.round(2).to_csv(GRID / f"market_run_node_check_2025{suffix}.csv")

    # Backtest
    m, a = hourly["price_model"], hourly["price_actual"]
    ok = a.notna()
    print(f"hours {len(hourly)} (with day-ahead price {ok.sum()})")
    print(f"mean price  model {m.mean():.1f}  actual {a.mean():.1f} €/MWh")
    print(f"correlation {np.corrcoef(m[ok], a[ok])[0, 1]:.2f}, mean absolute error {(m - a).abs().mean():.1f} €/MWh, "
          f"std model {m.std():.1f} actual {a.std():.1f} €/MWh")
    neg = a < 0
    print(f"hours with a negative actual price: {neg.sum()}, model mean there {m[neg].mean():.1f} €/MWh")
    print(f"hours at or below 0 €/MWh: model {(m <= 0).sum()}, actual {(a <= 0).sum()}")
    if args.neighbours != "measured":
        print("\nexchange per price zone (+ = import), model vs. measured")
        print(pd.DataFrame({"model_TWh": model_x.sum() / 1e6, "measured_TWh": real_x.sum() / 1e6,
                            "corr": model_x.corrwith(real_x), "mean_abs_diff_MW": (model_x - real_x).abs().mean()})
              .round(2).to_string())
    c = hourly["market_curtailment_MW"]
    print(f"market curtailment of wind/solar: {c.sum() / 1e6:.2f} TWh in {(c > 1).sum()} hours "
          f"({c.sum() / hourly['wind_solar_MW'].sum():.1%} of the feed-in); starts: "
          + ", ".join(f"{t} {int((status[uc[gen.loc[uc, 'carrier'] == t]].diff() > 0.5).sum().sum())}"
                      for t in gen.loc[uc, "carrier"].unique()))
    monthly = hourly[["price_model", "price_actual"]].groupby(hourly.index.month).mean().round(1)
    print("\nmonthly mean price (€/MWh)\n", monthly.T.to_string())
    print("\nconventional generation per cluster and fuel, model vs. SMARD (TWh)")
    print(check.unstack("series").round(1).to_string())


if __name__ == "__main__":
    main()

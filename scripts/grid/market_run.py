"""Grid model step 2: one-zone market run for 2025 (one price for Germany, no grid limits) and backtest.

What the day-ahead market does: all of Germany (DE-LU) is one bidding zone, so the exchange ignores the internal grid
and runs the cheapest plants wherever they are. The model copies that: the 5-node network from network.py with
unlimited lines (a "copper plate"), so every node gets the same price.

With feed-in and net import fixed at their actual values, the model only decides which conventional plants cover the
rest. That rest equals the actual conventional generation in every hour, so the run is the hourly merit-order
backtest of plot_merit_order.py done in PyPSA, now with a location for every MWh. The hourly price is the dual of
the energy balance = marginal cost of the most expensive running block. Gas blocks carry a CHP must-run floor
(network.py) and plant costs follow the monthly fuel and CO2 prices of 2025 (network.py). Sensitivities:
--no-mustrun = pure merit order without CHP floor and lignite cap (suffix _no_mustrun), --ewi-prices = EWI annual fuel/CO2 prices (suffix _ewi_prices),
--mustrun-window H = other CHP window (suffix _mr<H>), --no-coal-mustrun = gas-only floor (_nocoalmr),
--no-lignite-cap = no monthly lignite availability (_noligcap); the setup before 2026-10-26 is
--mustrun-window 168 --no-coal-mustrun --no-lignite-cap.
--level clusters runs the 34-cluster network (cluster_network.py, suffix _clusters); in one zone the price is the same.

Blocks of the same type with exactly the same EWI cost (the spread "< 10 MW" units, EWI default costs) make the dispatch
non-unique: the solver may run one node's copy and not another's. Their dispatch is therefore shared out in
proportion to capacity after solving; prices and total cost are unchanged.

The year is solved month by month (no storage or ramping links the hours, so this gives the same result).

Outputs (times in UTC)
- data/processed/grid/market_run_hourly_2025.csv     model vs. actual day-ahead price and conventional generation
- data/processed/grid/market_run_dispatch_2025.csv   model dispatch per node × plant type, hourly, long format
- data/processed/grid/market_run_node_check_2025.csv model vs. SMARD generation per node × fuel, TWh

Run:  .venv/bin/python scripts/grid/market_run.py [--no-mustrun]   (after the step-1 scripts, ~30 s)
"""

import argparse
import time
import logging

import numpy as np
import pandas as pd
from lp_solver import PYPSA_KW, SOLVER

MIP_GAP = 0.01  # relative optimality gap of the unit-commitment market (MILP)
from network import CONVENTIONAL, FIXED, GRID, MUSTRUN_WINDOW, ROOT, build_network, read_inputs

# EWI plant type → SMARD series, to compare the model with SMARD's generation per control area
TYPE_TO_SMARD = {"Lignite": "lignite", "Coal": "hard_coal", "CCGT": "gas", "OCGT": "gas",
                 "Oil": "other_conventional", "Other": "other_conventional", "Waste": "other_conventional"}


def day_ahead_2025(snapshots: pd.DatetimeIndex) -> pd.Series:
    s = pd.read_csv(ROOT / "data" / "raw" / "wholesale_DE-LU.csv", index_col=0).iloc[:, 0]
    s.index = pd.to_datetime(s.index, utc=True).tz_localize(None)
    return s.resample("h").mean().reindex(snapshots)  # 15-min products since Oct 2025


def chp_floor_rules(n, snapshots) -> None:
    """Unit commitment (network.build_network(unit_commitment=True)): CHP floor as a sum rule per TSO node and fuel,
    sum of the node's must-run blocks >= floor in every hour (n.meta["chp_floor"])."""
    p = n.model["Generator-p"]
    for name, gens, floor in n.meta.get("chp_floor", []):
        rhs = floor.loc[snapshots].rename_axis("snapshot")
        n.model.add_constraints(p.sel(name=gens).sum("name") >= rhs, name=name)


def solve(n, months: list | None = None) -> None:
    """One-zone market, month by month. months: only these months (unit-commitment tests); the other hours stay empty.
    With unit commitment (committable generators) each month is a MILP: no duals, so no market price from the solve."""
    n.lines["s_nom"] = 1e6  # one bidding zone: no internal grid limits
    uc = bool(n.generators["committable"].any())
    for m, month in n.snapshots.to_series().groupby(n.snapshots.month):
        if months is not None and m not in months:
            continue
        t0 = time.time()
        # unit commitment: stop at 1 % optimality gap (Lukas 2026-11-05; at the default 0.01 % one month took 12-35 min)
        gap = ({"MIPGap": MIP_GAP} if SOLVER == "gurobi" else {"mip_rel_gap": MIP_GAP}) if uc else {}
        status, condition = n.optimize(snapshots=month.index, **PYPSA_KW, **gap,
                                       extra_functionality=chp_floor_rules if uc else None)
        assert status == "ok", f"month {month.index[0]:%Y-%m}: {status} {condition}"
        if uc:
            print(f"  market month {m}: unit commitment solved in {time.time() - t0:.0f} s", flush=True)


def share_equal_cost(n, conv: pd.Index, region: pd.Series | None = None) -> pd.DataFrame:
    """Spread the dispatch of blocks with identical marginal cost in proportion to their free capacity.

    Each block keeps its must-run minimum; what the group produces above the minima is shared out in proportion
    to each block's room between minimum and available capacity (p_max_pu, e.g. the monthly lignite cap) in that
    hour. With region (bus -> zone), blocks are only shared within a zone, so each zone keeps its net position.
    """
    p = n.generators_t.p[conv]
    # blocks with unit commitment keep their solved output (sharing would move output onto plants that are off)
    conv_shared = conv[~n.generators.loc[conv, "committable"].astype(bool).values]
    # same type + same EWI cost = same efficiency, so the same cost in every month
    cost = (n.generators.loc[conv_shared, "carrier"] + " "
            + n.generators.loc[conv_shared, "marginal_cost"].round(6).astype(str))
    if region is not None:
        cost = cost + " " + n.generators.loc[conv_shared, "bus"].map(region).astype(str)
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
    parser.add_argument("--no-mustrun", action="store_true",
                        help="pure merit order: no CHP must-run floor and no monthly lignite cap")
    parser.add_argument("--ewi-prices", action="store_true", help="EWI annual fuel/CO2 prices instead of monthly")
    parser.add_argument("--level", choices=["nodes", "clusters"], default="nodes")
    parser.add_argument("--mustrun-window", type=int, default=MUSTRUN_WINDOW, help="hours of the rolling minimum")
    parser.add_argument("--no-coal-mustrun", action="store_true", help="CHP floor for gas only")
    parser.add_argument("--no-lignite-cap", action="store_true", help="no monthly lignite availability")
    args = parser.parse_args()
    suffix = (("_no_mustrun" if args.no_mustrun else "") + ("_ewi_prices" if args.ewi_prices else "")
              + ("" if args.mustrun_window == MUSTRUN_WINDOW else f"_mr{args.mustrun_window}")
              + ("_nocoalmr" if args.no_coal_mustrun else "") + ("_noligcap" if args.no_lignite_cap else "")
              + ("_clusters" if args.level == "clusters" else ""))
    n = build_network(mustrun_window=None if args.no_mustrun else args.mustrun_window,
                      fuel_prices="ewi" if args.ewi_prices else "monthly", level=args.level,
                      mustrun_fuels=("gas",) if args.no_coal_mustrun else ("gas", "hard_coal"),
                      lignite_cap=None if args.no_lignite_cap or args.no_mustrun else "monthly")
    solve(n)

    gen = n.generators
    conv = gen.index[~gen.carrier.isin(FIXED + ["net_import"])]
    dispatch = share_equal_cost(n, conv)
    assert (dispatch.le(gen.loc[conv, "p_nom"] + 1e-3)).all().all(), "redistributed dispatch above capacity"
    p_min = n.get_switchable_as_dense("Generator", "p_min_pu")[conv] * gen.loc[conv, "p_nom"]
    assert (dispatch.ge(p_min - 1e-3)).all().all(), "redistributed dispatch below must-run"

    price = n.buses_t.marginal_price
    assert price.sub(price.iloc[:, 0], axis=0).abs().max().max() < 1e-6, "one zone must have one price"
    series, _, _ = read_inputs(args.level)
    hourly = pd.DataFrame({
        "price_model": price.iloc[:, 0],
        "price_actual": day_ahead_2025(n.snapshots),
        "conventional_model_MW": dispatch.sum(axis=1),
        "conventional_actual_MW": series[CONVENTIONAL].sum(axis=1),
        "load_MW": series["load"].sum(axis=1),
    })
    hourly.index.name = "time_utc"
    hourly.round(3).to_csv(GRID / f"market_run_hourly_2025{suffix}.csv")

    by_type = dispatch.T.groupby([gen.loc[conv, "bus"], gen.loc[conv, "carrier"]]).sum().T
    long = by_type.stack(["bus", "carrier"]).rename("MW").reset_index()
    long.columns = ["time_utc", "node", "type", "MW"]
    long.round(1).to_csv(GRID / f"market_run_dispatch_2025{suffix}.csv", index=False)

    model_twh = long.assign(series=long["type"].map(TYPE_TO_SMARD)).groupby(["node", "series"])["MW"].sum() / 1e6
    smard_twh = series[CONVENTIONAL].sum().rename_axis(["series", "node"]).swaplevel() / 1e6
    check = pd.DataFrame({"model_TWh": model_twh, "smard_TWh": smard_twh}).fillna(0)
    check.round(2).to_csv(GRID / f"market_run_node_check_2025{suffix}.csv")

    # Backtest
    m, a = hourly["price_model"], hourly["price_actual"]
    ok = a.notna()
    print(f"hours {len(hourly)} (with day-ahead price {ok.sum()}), objective {n.objective / 1e9:.2f} bn €")
    print(f"mean price  model {m.mean():.1f}  actual {a.mean():.1f} €/MWh  (target 89.3, EWI curve backtest 90.1)")
    print(f"correlation {np.corrcoef(m[ok], a[ok])[0, 1]:.2f}, mean absolute error {(m - a).abs().mean():.1f} €/MWh")
    neg = a < 0
    print(f"hours with a negative actual price: {neg.sum()}, model mean there {m[neg].mean():.1f} €/MWh")
    monthly = hourly[["price_model", "price_actual"]].groupby(hourly.index.month).mean().round(1)
    print("\nmonthly mean price (€/MWh)\n", monthly.T.to_string())
    print("\nconventional generation per node and fuel, model vs. SMARD (TWh)")
    print(check.unstack("series").round(1).to_string())


if __name__ == "__main__":
    main()

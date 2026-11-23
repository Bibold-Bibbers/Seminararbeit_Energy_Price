"""Grid model step 3: redispatch run 2025 (cost-based redispatch on the 5-node network with line limits).

Status 2026-11-23 (Lukas): the runs of this script on 34 clusters (--level clusters, --critical-lines) belong to the
old 34-cluster model, archived in archive/cluster_model/ (critical_lines.py, zones.py and their tests). The file stays
because the main model imports its building blocks (block_bounds, add_redispatch, CURTAIL_COST, MIN_STABLE, ... in
n1_redispatch.py, zonal_fb.py, redispatch_costs.py, zone_costs.py). Main model: n1_redispatch.py.

The day-ahead market (step 2) ignores the grid. Where its flows exceed what a line can carry, the TSOs change the
dispatch afterwards: plants behind the bottleneck go up, plants before it go down or wind and solar are curtailed.
In Germany this is cost-based: plants are paid their costs for going up and refund the fuel they save going down;
curtailed renewables are compensated for lost revenue.

Model (per hour, solved month by month with HiGHS):
- Start: the market dispatch of market_run.py per conventional block, fixed. Cross-border flows stay as they were.
- Up: every market block up to its available capacity, at its (monthly) marginal cost; the grid reserve
  (Netzreserve, 8.8 GW, plants_nodes_2025.csv role grid_reserve) only up, at its cost. Reserve plants are outside the
  market and some are cheaper than the market's marginal plant, so without a rule the optimiser would run them just
  to save money. They get a priority markup (RESERVE_MARKUP) in the objective, so they are used only when market
  plants cannot relieve the line; reported costs use their real marginal cost.
- Down: every market block down to 0 or its CHP must-run floor, saving its marginal cost. Lignite and hard-coal
  blocks that run in the market can only go down to a minimum stable output (MIN_STABLE × their market output, added
  2026-10-25 after step 4a): running units can be turned down to minimum load but not switched off by redispatch.
  Without it the model turned lignite down 4× more than BNetzA reports and curtailed far too little wind/solar.
  Simplification (approach 1): a fixed share in a linear model. More realistic would be unit commitment (MILP) with
  on/off decisions, minimum load, start-up costs and minimum up/down times per unit, at a much higher solve time.
  --no-min-stable gives the run without it (suffix _no_minstable); --lignite-min / --coal-min change the shares
  (suffix _minstable<lignite><coal>, e.g. _minstable6040).
- Curtailment: wind onshore, wind offshore and solar down to 0, at CURTAIL_COST €/MWh = compensation paid per MWh
  curtailed in 2025 (BNetzA: 433 m€ for 9,379 GWh = 46 €/MWh; changed from an assumed 70 €/MWh on 2026-10-26, kept as
  sensitivity --curtail-cost 70). Since Redispatch 2.0 the TSO replaces the curtailed energy in the operator's
  balance group, so the operator keeps its market revenue and is compensated mainly for the lost market premium; the
  replacement energy is the "up" redispatch, paid separately.
- A tiny penalty (EPS) on every change avoids pointless up/down swaps between blocks of the same cost.
- Load shedding as a last resort at 10,000 €/MWh, to show if line limits cannot be met.
- Lines: thermal rating × 70 % (n-1 proxy), reactance from the real border lines (network.py).

Implementation as in the PyPSA redispatch example: the market dispatch is fixed and every flexible unit gets an
"up" generator (positive output, cost = marginal cost) and a "down" generator (negative output, cost = marginal cost,
so going down saves money); curtailment is a "down" generator with negative cost (curtailing costs money).

--level clusters runs it on the 34-cluster network (suffix _clusters).

--critical-lines (clusters only, suffix _critical; added 2026-10-26): instead of the equivalent lines between the
clusters, the redispatch must keep the real critical lines of critical_lines.py below 70 % of their rating, as in
flow-based market coupling. Flow of critical line l in hour t = fixed part (load, renewables, pumped storage at their
actual feed-in, cross-border flows) + Σ over (cluster, category) of sensitivity × the clusters' injection of that
category (conventional plants per type, grid reserve, curtailment per technology, load shedding). The equivalent
lines get no limit. Constraints are added only where needed: first the line-hours above the limit in the market,
then, after each solve, any line-hour the redispatch pushes above the limit, until none is left (iterative
constraint generation; checking all ~100 lines in all hours at once would make the LP far too large).
Default limit for the critical lines: CRITICAL_MARGIN = 80 % of rating (calibrated 2026-10-26 on BNetzA 2025: at 70 / 80
/ 90 % plants up incl. countertrading 16.8 / 11.0 / 7.0 TWh vs. ~11.0, wind/solar curtailment 6.8 / 3.7 / 1.8 TWh vs.
~6.1; 80 % fits volume and cost of plant redispatch, 70 % the curtailment; report results at 70 / 80 / 90 %).

Outputs (times UTC; suffix _curtail<cost> for other curtailment costs)
- data/processed/grid/redispatch_hourly_2025.csv   per node: up, down, grid reserve, curtailment, shedding [MW]
- data/processed/grid/redispatch_lines_2025.csv    per line and hour: market flow, redispatch flow, limit, shadow price
- data/processed/grid/redispatch_summary_2025.csv  annual totals: volumes [TWh] and cost [€] by node and kind
- data/processed/grid/redispatch_by_type_2025.csv  annual volumes [TWh] by kind and plant type / technology
- data/processed/grid/redispatch_critical_lines_2025_clusters_critical.csv  per critical line: market overload hours,
  hours at the limit after redispatch (only with --critical-lines)

Run:  .venv/bin/python scripts/grid/redispatch.py [--curtail-cost 46] [--margin 0.7]   (after market_run.py, ~3 min)
"""

import argparse
import logging

import numpy as np
import pandas as pd
import xarray as xr
from lp_solver import PYPSA_KW
from market_run import share_equal_cost, solve
from network import (CURTAILABLE, FIXED, GRID, MARGIN, NB_CARRIERS, build_network, conventional_blocks,  # noqa: F401
                     monthly_costs, monthly_fuel_prices, read_inputs)

CURTAIL_COST = 46.0  # €/MWh, compensation for curtailed RE 2025 (BNetzA 433 m€ / 9,379 GWh)
SHED_COST = 10_000.0  # €/MWh
EPS = 0.01  # €/MWh on every change
RESERVE_MARKUP = 200.0  # €/MWh, objective only: grid reserve is used after market plants
# minimum stable output of a running unit, as share of its market output (typical minimum loads of German units)
MIN_STABLE = {"Lignite": 0.4, "Coal": 0.3}
CRITICAL = GRID / "critical_lines_2025.npz"
CRITICAL_MARGIN = 0.8  # default share of the rating usable on the critical real lines (see docstring)


class CriticalLines:
    """Real-line limits for the cluster redispatch: flow = fixed part + sensitivities × cluster injections."""

    def __init__(self, n, margin: float):
        d = np.load(CRITICAL)
        times = pd.DatetimeIndex(d["times"])
        self.limit = pd.Series(d["limit"] * margin / MARGIN, index=d["lines"])  # stored at MARGIN
        self.s = pd.DataFrame(d["s"], index=d["lines"], columns=d["groups"])
        self.f_fixed = pd.DataFrame(d["f_fixed"], index=times, columns=d["lines"])
        self.f_market = pd.DataFrame(d["f_market"], index=times, columns=d["lines"])
        self.group = self.generator_groups(n)
        missing = set(self.group) - set(self.s.columns)
        assert not missing, f"no sensitivities for {sorted(missing)[:5]}"
        self.active: dict[str, set] = {}
        self.flows_after = []
        self.names: dict[int, str] = {}  # constraint number -> line, for the current solve
        self.duals = []  # per month: hours × lines, shadow price of the line limit (up + down constraint)

    @staticmethod
    def generator_groups(n) -> pd.Series:
        """Generator -> 'cluster|category' for everything the redispatch can change; fixed feed-in is left out."""
        gen = n.generators
        car = gen["carrier"]
        kind = car.str.rsplit(" ", n=1).str[0].where(car.str.endswith((" up", " down")), car)
        bus = gen["bus"].astype(str)
        tech = pd.Series(gen.index.str.split(" ").str[1], index=gen.index).astype(str)  # "<bus> <tech> curtail"
        label = pd.Series({"curtail": "", "grid_reserve": "|plant_reserve", "shed": "|load"})
        out = pd.Series(np.nan, index=gen.index, dtype=object)
        plant = ~kind.isin(FIXED + ["net_import", "curtail", "grid_reserve", "shed"])
        out[plant] = bus[plant] + "|plant_" + kind[plant].astype(str)
        for c, suffix in label.items():
            m = car == c
            if m.any():
                out[m] = bus[m] + (("|curtail_" + tech[m]) if c == "curtail" else suffix)
        return out.dropna()

    def flows(self, n, snapshots) -> pd.DataFrame:
        p = n.generators_t.p.loc[snapshots, self.group.index]
        q = p.T.groupby(self.group.values).sum().T.reindex(columns=self.s.columns, fill_value=0)
        return self.f_fixed.loc[snapshots] + q.values @ self.s.T.values

    def flows_of(self, dispatch: pd.DataFrame) -> pd.DataFrame:
        """Critical-line flows of a market dispatch (conventional blocks only, hours × lines)."""
        g = self.group.reindex(dispatch.columns)
        q = dispatch.T.groupby(g.values).sum().T.reindex(columns=self.s.columns, fill_value=0)
        return self.f_fixed.loc[dispatch.index] + q.values @ self.s.T.values

    def add_violations(self, flows: pd.DataFrame) -> int:
        """Add line-hours above the limit to the constraint set; returns how many are new."""
        over = flows.abs().gt(self.limit + 1)
        new = 0
        for line in over.columns[over.any()]:
            hours = set(over.index[over[line]])
            new += len(hours - self.active.get(line, set()))
            self.active[line] = self.active.get(line, set()) | hours
        return new

    def constraints(self, n, snapshots) -> None:
        m = n.model
        p = m["Generator-p"]
        gdim = next(d for d in p.dims if d != "snapshot")  # generator dimension ("name" in PyPSA 1.x)
        grp = xr.DataArray(self.group.values, coords={gdim: self.group.index.values}, dims=gdim, name="group")
        q = p.sel({gdim: self.group.index.values}).groupby(grp).sum()
        used = list(q.indexes["group"])
        snaps = set(snapshots)
        slacks = []
        self.names = {}
        for i, (line, hours) in enumerate(self.active.items()):
            hrs = sorted(h for h in hours if h in snaps)
            if not hrs:
                continue
            sens = xr.DataArray(self.s.loc[line, used].values, coords={"group": used}, dims="group")
            expr = (q.sel(snapshot=hrs) * sens).sum("group")
            const = xr.DataArray(self.f_fixed.loc[hrs, line].values, coords={"snapshot": hrs}, dims="snapshot")
            # slack: a line the redispatch cannot relieve (flow driven by fixed injections, e.g. cross-border
            # flows) may stay above its limit at SHED_COST per MWh instead of making the month infeasible
            slack = m.add_variables(lower=0, coords=[pd.Index(hrs, name="snapshot")], name=f"critical_slack_{i}")
            m.add_constraints(expr - slack <= self.limit[line] - const, name=f"critical_up_{i}")
            m.add_constraints(expr + slack >= -self.limit[line] - const, name=f"critical_down_{i}")
            slacks.append(slack.sum())
            self.names[i] = line
        if slacks:
            m.add_objective(m.objective.expression + SHED_COST * sum(slacks), overwrite=True)

    def capture_duals(self, n, snapshots) -> None:
        """Shadow prices of the critical-line limits of the last solve [€/MWh per MW of flow]."""
        out = pd.DataFrame(0.0, index=snapshots, columns=self.s.index)
        for i, line in self.names.items():
            for kind in ("up", "down"):
                d = n.model.constraints[f"critical_{kind}_{i}"].dual.to_series()
                out.loc[d.index, line] += d.values
        self.duals.append(out)

    def summary(self, suffix: str) -> pd.DataFrame:
        after = pd.concat(self.flows_after)
        market = self.f_market.loc[after.index]
        excess = (after.abs() - self.limit).clip(lower=0)
        out = pd.DataFrame({"limit_MW": self.limit, "market_overload_h": market.abs().gt(self.limit + 1).sum(),
                            "at_limit_after_h": after.abs().ge(self.limit - 1).sum(),
                            "above_limit_after_h": excess.gt(1).sum(), "excess_after_TWh": excess.sum() / 1e6,
                            "max_after_loading": (after.abs() / self.limit).max().round(3)})
        out.index.name = "line_id"
        out.to_csv(GRID / f"redispatch_critical_lines_2025{suffix}.csv")
        return out


def market(n) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Market dispatch per conventional block and the physical line flows it causes (lines unlimited)."""
    solve(n)
    conv = n.generators.index[~n.generators.carrier.isin(FIXED + ["net_import"] + NB_CARRIERS)]
    return share_equal_cost(n, conv), n.lines_t.p0.copy()


def block_bounds(n, dispatch: pd.DataFrame, min_stable: dict[str, float] | None = None, uc_starts: str = "free"
                 ) -> tuple:
    """Per conventional block and hour [MW]: market output, lowest output redispatch may go down to (must-run floor,
    minimum stable output), available capacity (e.g. monthly lignite availability), and the marginal cost.
    uc_starts (unit commitment only): "free" = blocks off in the market may start (2026-11-05), "none" = they may not
    (test A, 2026-11-06), "cost" = they may, with a start cost in the redispatch LP (test B, n1_redispatch.DayLP)."""
    gen = n.generators
    conv = dispatch.columns
    p_nom = gen.loc[conv, "p_nom"]
    cost = n.get_switchable_as_dense("Generator", "marginal_cost")[conv]
    p_min = n.get_switchable_as_dense("Generator", "p_min_pu")[conv] * p_nom
    p_max = n.get_switchable_as_dense("Generator", "p_max_pu")[conv] * p_nom
    uc = conv[gen.loc[conv, "committable"].astype(bool).values] if "committable" in gen else conv[:0]
    if len(uc):
        # unit commitment (fixed 2026-11-05): p_min_pu of a committable block is its minimum load WHEN ON. Before,
        # every block was clipped up to it, so blocks that are off in the market entered the redispatch at ~40 %.
        # Now the market status decides: off -> output 0, lower bound 0, may be started up to its available capacity
        # (no minimum load in the LP, as in the twin, option A); on -> down to its minimum load only
        status = n.generators_t.status.reindex(index=dispatch.index, columns=uc)
        assert status.notna().all().all(), "unit commitment: market status missing for some blocks or hours"
        on = status > 0.5
        p_min[uc] = p_min[uc].where(on, 0.0)
        if uc_starts == "none":  # test A (Lukas 2026-11-06): a block the market kept off stays off in the redispatch
            p_max[uc] = p_max[uc].where(on.values, 0.0)
        # heat floor (fixed 2026-11-06): under unit commitment it is a sum rule per TSO node and fuel that only the
        # market saw (market_run.chp_floor_rules), so the redispatch turned heat-bound CHP below it (test A: 4.9 TWh a
        # year). Each block of a floor group keeps its share of the group's floor, in proportion to its market output,
        # as its lower bound; the shares add up to the floor and never exceed a block's own market output
        for _, gens, floor in n.meta.get("chp_floor", []):
            gens = [g for g in gens if g in conv]
            out = dispatch[gens].clip(lower=0.0)
            tot = out.sum(axis=1)
            share = out.div(tot.where(tot > 0), axis=0).fillna(0.0)
            keep = share.mul(floor.reindex(dispatch.index).clip(upper=tot), axis=0)
            p_min[gens] = np.maximum(p_min[gens].values, keep.values)
        off_out = dispatch[uc].where(~on, 0.0).abs().max().max()
        assert off_out < 1.0, f"unit commitment: a block that is off produces {off_out:.1f} MW in the market"
        # part-load costs: a block that is on moves at its marginal cost; one started by the redispatch pays the full
        # average cost (marginal + stand-by cost per MW), else the LP would start off blocks too cheaply
        if not n.generators_t.stand_by_cost.empty:
            sb = n.generators_t.stand_by_cost.reindex(index=cost.index, columns=uc).fillna(0.0)
            cost[uc] = cost[uc].where(on.reindex(cost.index, fill_value=False), cost[uc] + sb / p_nom[uc])
    p_set = dispatch.clip(lower=p_min)  # guard against solver tolerances below the must-run floor
    for kind, share in (min_stable or {}).items():  # running units only down to their minimum stable output
        cols = conv[(gen.loc[conv, "carrier"] == kind).values].difference(uc)  # UC blocks: their own minimum load
        p_min[cols] = p_min[cols].clip(lower=share * p_set[cols])
    return p_set, p_min, p_max, cost


def add_redispatch(n, dispatch: pd.DataFrame, curtail_cost: float, level: str = "nodes",
                   min_stable: dict[str, float] | None = None) -> None:
    gen = n.generators
    conv = dispatch.columns
    p_nom = gen.loc[conv, "p_nom"]
    p_set, p_min, p_max, cost = block_bounds(n, dispatch, min_stable)
    max_pu = p_max / p_nom

    fixed_pu = p_set / p_nom
    n.generators_t.p_min_pu[conv] = fixed_pu
    n.generators_t.p_max_pu[conv] = fixed_pu

    def copies(suffix, p_min_pu, p_max_pu, mc):
        names = conv + suffix
        n.add("Generator", names, bus=gen.loc[conv, "bus"].values, carrier=gen.loc[conv, "carrier"].values + suffix,
              p_nom=p_nom.values, p_min_pu=p_min_pu.set_axis(names, axis=1),
              p_max_pu=p_max_pu.set_axis(names, axis=1), marginal_cost=mc.set_axis(names, axis=1))

    zero = fixed_pu * 0
    copies(" up", zero, (max_pu - fixed_pu).clip(lower=0), cost + EPS)
    copies(" down", -((p_set - p_min) / p_nom).clip(lower=0), zero, cost - EPS)

    add_curtailment(n, curtail_cost)

    # Grid reserve: only up, at its monthly cost
    series, plants, _ = read_inputs(level)
    buses = list(n.buses.index)
    load = series["load"][buses].sum()
    reserve = conventional_blocks(plants, "grid_reserve", load / load.sum())
    reserve.index = reserve.index + " reserve"
    r_cost = monthly_costs(reserve, monthly_fuel_prices()).loc[n.snapshots.month].set_axis(n.snapshots)
    n.add("Generator", reserve.index, bus=reserve["node"].values, carrier="grid_reserve",
          p_nom=reserve["p_nom_MW"].values, marginal_cost=r_cost + RESERVE_MARKUP)

    n.add("Generator", [f"{bus} shed" for bus in buses], bus=buses, carrier="shed", p_nom=1e5,
          marginal_cost=SHED_COST)
    n.add("Carrier", sorted(set(n.generators.carrier) - set(n.carriers.index)))


def add_curtailment(n, curtail_cost: float) -> None:
    """Curtailment of wind and solar at their node, compensated at curtail_cost per MWh."""
    gen = n.generators
    re = gen.index[gen.carrier.isin(CURTAILABLE)]
    profile = n.get_switchable_as_dense("Generator", "p_max_pu")[re]
    names = re + " curtail"
    n.add("Generator", names, bus=gen.loc[re, "bus"].values, carrier="curtail", p_nom=gen.loc[re, "p_nom"].values,
          p_min_pu=-profile.set_axis(names, axis=1), p_max_pu=0.0, marginal_cost=-(curtail_cost + EPS))
    if "curtail" not in n.carriers.index:
        n.add("Carrier", "curtail")


def solve_months(n, crit: "CriticalLines | None") -> None:
    """Solve month by month; with critical lines, add line-hours above the limit and solve again until none."""
    for _, month in n.snapshots.to_series().groupby(n.snapshots.month):
        for it in range(8):
            status, condition = n.optimize(snapshots=month.index, **PYPSA_KW,
                                           assign_all_duals=True,
                                           extra_functionality=crit.constraints if crit else None)
            assert status == "ok", f"month {month.index[0]:%Y-%m}: {status} {condition}"
            if crit is None:
                break
            flows = crit.flows(n, month.index)
            new = crit.add_violations(flows)
            if not new:
                crit.flows_after.append(flows)
                crit.capture_duals(n, month.index)
                break
            print(f"  {month.index[0]:%Y-%m} round {it + 1}: {new} new line-hours above the limit, solving again")
        else:
            raise RuntimeError(f"month {month.index[0]:%Y-%m}: critical lines still violated after 8 rounds")


def report_critical(crit: "CriticalLines", suffix: str) -> None:
    s = crit.summary(suffix)
    print(f"\ncritical lines: {(s['market_overload_h'] > 0).sum()} above the limit in the market, "
          f"{(s['at_limit_after_h'] > 0).sum()} at the limit after redispatch, "
          f"{(s['above_limit_after_h'] > 0).sum()} still above it (cannot be relieved), max loading after "
          f"{s['max_after_loading'].max():.3f}")
    print(s.sort_values("at_limit_after_h", ascending=False).head(15).round(3).to_string())
    print("lines that redispatch cannot relieve:")
    print(s[s["above_limit_after_h"] > 0].sort_values("excess_after_TWh", ascending=False).round(3).to_string())


def summarise(n, dispatch: pd.DataFrame, market_flows: pd.DataFrame, curtail_cost: float, suffix: str) -> None:
    gen = n.generators
    p = n.generators_t.p
    cost = n.get_switchable_as_dense("Generator", "marginal_cost")
    conv = dispatch.columns

    kinds = {"up": conv + " up", "down": conv + " down", "grid_reserve": gen.index[gen.carrier == "grid_reserve"],
             "curtail": gen.index[gen.carrier == "curtail"], "shed": gen.index[gen.carrier == "shed"]}
    hourly = {}
    for kind, names in kinds.items():
        hourly[kind] = p[names].abs().T.groupby(gen.loc[names, "bus"]).sum().T.reindex(columns=n.buses.index, fill_value=0)
    h = pd.concat(hourly, axis=1).stack(future_stack=True).rename_axis(["time_utc", "node"]).reset_index()
    h.round(1).to_csv(GRID / f"redispatch_hourly_2025{suffix}.csv", index=False)

    def kind_of(names):
        return next(k for k, v in kinds.items() if v is names)

    # Cost without the EPS penalty and the reserve markup: up and reserve pay their cost, down saves it, curtailment is compensated
    def money(names, sign, per_mwh=None):
        c = per_mwh if per_mwh is not None else cost[names] - (RESERVE_MARKUP if kind_of(names) == "grid_reserve"
                                                                else EPS if sign > 0 else -EPS)
        return (p[names].abs() * c * sign).T.groupby(gen.loc[names, "bus"]).sum().T.sum()

    euro = pd.DataFrame({
        "up": money(kinds["up"], 1), "grid_reserve": money(kinds["grid_reserve"], 1),
        "down": money(kinds["down"], -1), "curtail": money(kinds["curtail"], 1, curtail_cost),
        "shed": money(kinds["shed"], 1, SHED_COST)}).reindex(n.buses.index).fillna(0)
    twh = pd.DataFrame({k: v.sum() / 1e6 for k, v in hourly.items()})
    curtail_tech = p[kinds["curtail"]].abs().sum().groupby(gen.loc[kinds["curtail"], "carrier"].index.str.split(" ").str[1]).sum() / 1e6
    summary = pd.concat({"TWh": twh, "EUR": euro}, axis=1)
    summary.loc["Germany"] = summary.sum()
    summary.round(3).to_csv(GRID / f"redispatch_summary_2025{suffix}.csv")

    # volumes by plant type (EWI types for plants, wind/solar technology for curtailment)
    by_type = []
    for kind, names in kinds.items():
        if kind == "shed":
            continue
        if kind == "curtail":
            types = pd.Series(names.str.split(" ").str[1], index=names)
        elif kind == "grid_reserve":
            types = pd.Series(names.str.split(" ").str[1], index=names)
        else:
            types = gen.loc[names, "carrier"].str.rsplit(" ", n=1).str[0]
        twh_type = p[names].abs().sum().groupby(types.values).sum() / 1e6
        by_type += [{"kind": kind, "type": k, "TWh": v} for k, v in twh_type.items()]
    pd.DataFrame(by_type).round(3).to_csv(GRID / f"redispatch_by_type_2025{suffix}.csv", index=False)

    lines = []
    for line in n.lines.index:
        limit = n.lines.at[line, "s_nom"]
        lines.append(pd.DataFrame({
            "time_utc": n.snapshots, "line": line, "limit_MW": limit,
            "market_flow_MW": market_flows[line].values, "redispatch_flow_MW": n.lines_t.p0[line].values,
            "shadow_price": (n.lines_t.mu_upper[line] - n.lines_t.mu_lower[line]).values
            if line in n.lines_t.mu_upper else 0.0}))
    lines = pd.concat(lines)
    lines.round(2).to_csv(GRID / f"redispatch_lines_2025{suffix}.csv", index=False)

    print(f"\nredispatch volumes 2025 [TWh] (curtailment cost {curtail_cost:.0f} €/MWh)")
    print(summary["TWh"].round(2).to_string())
    print("curtailment by technology [TWh]:", curtail_tech.round(2).to_dict())
    total = summary.loc["Germany", "EUR"]
    print(f"\ncost [m€]: up {total['up'] / 1e6:,.0f}, grid reserve {total['grid_reserve'] / 1e6:,.0f}, "
          f"down {total['down'] / 1e6:,.0f}, curtailment {total['curtail'] / 1e6:,.0f}, shedding "
          f"{total['shed'] / 1e6:,.0f} -> net {total.sum() / 1e6:,.0f} m€")
    lines["over_market"] = lines["market_flow_MW"].abs() > lines["limit_MW"] + 1
    lines["binding"] = lines["redispatch_flow_MW"].abs() >= lines["limit_MW"] - 1
    stats = lines.groupby("line").agg(
        limit_MW=("limit_MW", "first"), market_overload_h=("over_market", "sum"),
        market_max_loading=("market_flow_MW", lambda s: s.abs().max()), binding_h=("binding", "sum"),
        mean_shadow=("shadow_price", lambda s: s.abs().mean()))
    stats["market_max_loading"] = stats["market_max_loading"] / stats["limit_MW"]
    print("\nlines: hours the market flow exceeds the limit, max market loading, hours binding after redispatch")
    print(stats.round(2).sort_values("market_overload_h", ascending=False).to_string())


def main() -> None:
    logging.getLogger("pypsa").setLevel(logging.WARNING)
    logging.getLogger("linopy").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("--curtail-cost", type=float, default=CURTAIL_COST)
    parser.add_argument("--margin", type=float, default=None,
                        help=f"share of the rating usable (default {MARGIN}, with --critical-lines {CRITICAL_MARGIN})")
    parser.add_argument("--level", choices=["nodes", "clusters"], default="nodes")
    parser.add_argument("--no-min-stable", action="store_true", help="lignite/coal can be turned down to 0")
    parser.add_argument("--lignite-min", type=float, default=MIN_STABLE["Lignite"])
    parser.add_argument("--coal-min", type=float, default=MIN_STABLE["Coal"])
    parser.add_argument("--critical-lines", action="store_true",
                        help="limit the real critical lines (critical_lines.py) instead of the equivalent lines")
    args = parser.parse_args()
    assert not args.critical_lines or args.level == "clusters", "--critical-lines needs --level clusters"
    default_margin = CRITICAL_MARGIN if args.critical_lines else MARGIN
    margin_given = args.margin is not None and args.margin != default_margin
    args.margin = args.margin if args.margin is not None else default_margin
    suffix = ("" if args.curtail_cost == CURTAIL_COST else f"_curtail{args.curtail_cost:.0f}") + \
             (f"_margin{args.margin * 100:.0f}" if margin_given else "")

    min_stable = {"Lignite": args.lignite_min, "Coal": args.coal_min}
    if args.no_min_stable:
        suffix += "_no_minstable"
    elif min_stable != MIN_STABLE:
        suffix += f"_minstable{args.lignite_min * 100:.0f}{args.coal_min * 100:.0f}"
    suffix += "_clusters" if args.level == "clusters" else ""
    suffix += "_critical" if args.critical_lines else ""
    dispatch, market_flows = market(build_network(margin=args.margin, level=args.level))
    n = build_network(margin=args.margin, level=args.level)
    add_redispatch(n, dispatch, args.curtail_cost, args.level, None if args.no_min_stable else min_stable)
    crit = None
    if args.critical_lines:
        n.lines["s_nom"] = 1e6  # the critical real lines replace the equivalent-line limits
        crit = CriticalLines(n, args.margin)
        crit.add_violations(crit.f_market)
        print(f"critical lines: {len(crit.limit)}, line-hours above the limit in the market: "
              f"{sum(len(h) for h in crit.active.values()):,}")
    solve_months(n, crit)
    summarise(n, dispatch, market_flows, args.curtail_cost, suffix)
    if crit:
        report_critical(crit, suffix)


if __name__ == "__main__":
    main()

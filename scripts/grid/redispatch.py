"""Shared redispatch building blocks: cost constants, the market dispatch per block and each block's redispatch bounds.

Used by the main model (n1_redispatch.py) and by zonal_fb.py and redispatch_costs.py. The script's own runs (the 5-node
redispatch of step 3 and the 34-cluster redispatch with critical lines) were deleted on 2026-12-01 (Lukas: delete
every model that is not used; last commit with them: 75f9781b).

The day-ahead market ignores the grid. Where its flows exceed what a line can carry, the TSOs change the dispatch
afterwards: plants behind the bottleneck go up, plants before it go down or wind and solar are curtailed. In Germany
this is cost-based: plants are paid their costs for going up and refund the fuel they save going down; curtailed
renewables are compensated for lost revenue. The rules below are those of the main model:
- Up: every market block up to its available capacity, at its (monthly) marginal cost; the grid reserve
  (Netzreserve, role grid_reserve) only up. Reserve plants are outside the market and some are cheaper than the
  market's marginal plant, so without a rule the optimiser would run them just to save money. They get a priority
  markup (RESERVE_MARKUP) in the objective, so they are used only when market plants cannot relieve the line;
  reported costs use their real marginal cost.
- Down: every market block down to 0 or its CHP must-run floor, saving its marginal cost. Lignite and hard-coal
  blocks without unit commitment can only go down to a minimum stable output (MIN_STABLE × their market output,
  added 2026-10-25 after step 4a): running units can be turned down to minimum load but not switched off. Without it
  the model turned lignite down 4× more than BNetzA reports. Under unit commitment the market status decides
  (block_bounds).
- Curtailment: wind onshore, wind offshore and solar down to 0, at CURTAIL_COST €/MWh = compensation paid per MWh
  curtailed in 2025 (BNetzA: 433 m€ for 9,379 GWh = 46 €/MWh). Since Redispatch 2.0 the TSO replaces the curtailed
  energy in the operator's balance group, so the operator keeps its market revenue and is compensated mainly for the
  lost market premium; the replacement energy is the "up" redispatch, paid separately.
- A tiny penalty (EPS) on every change avoids pointless up/down swaps between blocks of the same cost.
- Load shedding as a last resort at SHED_COST, to show if line limits cannot be met.
"""

import numpy as np
import pandas as pd
from market_run import share_equal_cost, solve
from network import CURTAILABLE, FIXED, NB_CARRIERS  # noqa: F401  (CURTAILABLE is imported from here by others)

CURTAIL_COST = 46.0  # €/MWh, compensation for curtailed RE 2025 (BNetzA 433 m€ / 9,379 GWh)
SHED_COST = 10_000.0  # €/MWh
EPS = 0.01  # €/MWh on every change
RESERVE_MARKUP = 200.0  # €/MWh, objective only: grid reserve is used after market plants
# minimum stable output of a running unit, as share of its market output (typical minimum loads of German units)
MIN_STABLE = {"Lignite": 0.4, "Coal": 0.3}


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

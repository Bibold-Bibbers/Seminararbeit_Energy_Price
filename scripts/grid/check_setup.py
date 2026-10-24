"""Check that PyPSA and the HiGHS solver work, using a two-node toy grid.

North has cheap wind, South has the demand and an expensive gas plant, and one
line with limited capacity connects them. Solving once without and once with the
line limit shows the mechanism of the grid chapter in miniature: without the limit
there is one price, with it the prices split and the gas plant has to run.
"""

import pypsa

WIND_MW, GAS_MW, LOAD_MW, LINE_MW = 1000, 1000, 800, 500
WIND_COST, GAS_COST = 0, 110  # €/MWh, gas ≈ 2025 CCGT marginal cost (plot_plant_costs.py)


def build(line_limit_mw):
    n = pypsa.Network()
    n.set_snapshots(range(1))
    n.add("Bus", "North", x=10.0, y=53.5)
    n.add("Bus", "South", x=11.0, y=48.5)
    n.add("Generator", "Wind North", bus="North", p_nom=WIND_MW, marginal_cost=WIND_COST)
    n.add("Generator", "Gas South", bus="South", p_nom=GAS_MW, marginal_cost=GAS_COST)
    n.add("Load", "Demand South", bus="South", p_set=LOAD_MW)
    # x, r: line reactance/resistance in ohms; only matter once there are loops
    n.add("Line", "North-South", bus0="North", bus1="South", s_nom=line_limit_mw, x=10, r=1)
    return n


for label, limit in [("without line limit", 1e6), (f"line limit {LINE_MW} MW", LINE_MW)]:
    n = build(limit)
    n.optimize(solver_name="highs", log_to_console=False)
    # + 0 turns the solver's -0.0 into 0.0 for printing
    gen = n.generators_t.p.iloc[0] + 0
    price = n.buses_t.marginal_price.iloc[0] + 0
    flow = n.lines_t.p0.iloc[0]["North-South"] + 0
    print(f"\n{label}")
    print(f"  wind {gen['Wind North']:.0f} MW, gas {gen['Gas South']:.0f} MW, flow N→S {flow:.0f} MW")
    print(f"  price North {price['North']:.0f} €/MWh, South {price['South']:.0f} €/MWh")
    print(f"  total cost {n.objective:,.0f} €/h")

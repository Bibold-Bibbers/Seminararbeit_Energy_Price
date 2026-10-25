"""Build the 5-node PyPSA network of Germany for 2025 from the step-1 inputs (used by the market and redispatch runs).

Nodes = the TSO control areas, TenneT split into North and South. Per node and hour:
- Load: SMARD load (TenneT split by population × consumption per head, split_tennet.py)
- Fixed feed-in: SMARD actual generation of wind on/offshore, solar, biomass, hydro, other RE and pumped storage,
  as generators fixed at the actual value (marginal cost 0). The model does not decide these.
- Net import: load − all actual German generation, every hour, fixed. Measured physical cross-border flows enter at
  the node of their interconnector (border_flows.py, step 3); the rest (losses, unmetered generation, about
  10 TWh) is spread over the nodes by load share. Summed over the nodes it is the same every hour.
- Conventional plants: the EWI market blocks (mean available capacity, EWI marginal cost), one generator per
  node × type × marginal cost (blocks with identical cost at one node are merged, which does not change the LP).
  The six aggregated "< 10 MW" rows have no location and are spread by load share. The model dispatches these to
  cover what remains (= actual conventional generation, because feed-in and net import are fixed).
- CHP must-run (decided 2026-10-25, option B): heat-driven CHP gas plants run whatever the power price (43 % of
  2025 gas generation ran below gas cost, ~2 GW even at negative prices). Per node, the gas blocks (CCGT, OCGT)
  must produce at least the rolling 7-day minimum of the node's actual SMARD gas generation, shared over the blocks
  in proportion to capacity. 2025: 23.9 TWh of 60.5 TWh gas. Uses generation only, no prices, so the price
  backtest stays independent. mustrun_window=None switches it off (pure merit order).
- Monthly fuel and CO2 prices (added 2026-10-25): EWI uses one fuel and CO2 price for the whole year. Here every
  block's marginal cost is recomputed per month of 2025 with the EWI formula
  MC = fuel / efficiency + EUA × emission factor / efficiency + other variable cost, using the real monthly TTF gas
  price (× 1.11 Hs→Hi, + 0.50 transport, as EWI), South African coal scaled to the API2 level (× 14.30 / 13.44,
  + 1.25 transport) and the monthly EUA auction price (data/processed/fuel_co2_prices_monthly.csv). Each block's
  efficiency is recovered from its EWI cost (each EWI plant type has exactly one fuel). Lignite, oil, other and
  waste keep the EWI fuel price (no monthly market price). fuel_prices="ewi" keeps the EWI annual defaults.
- Lines: one equivalent line per node border with s_nom = summed thermal rating × security margin
  (border_capacities_5node.csv). Reactance = the real lines crossing that border in parallel, each converted to a
  380 kV base (x × (380 / U)²), from the PyPSA-Eur OSM network (step 3). This ignores the grid inside the nodes,
  a simplification of the 5-node prototype. All buses are 380 kV.

Grid reserve and capacity reserve are not in the market (they are added for upward redispatch in step 3).

Sources: data/processed/grid/{smard_nodes_hourly_2025, plants_nodes_2025, border_capacities_5node}.csv,
node_areas.gpkg (bus coordinates)
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pypsa
from border_capacities import read_net

pypsa.options.api.legacy_string_dtype = False

ROOT = Path(__file__).resolve().parents[2]
GRID = ROOT / "data" / "processed" / "grid"

NODES = ["50Hertz", "TenneT_North", "TenneT_South", "Amprion", "TransnetBW"]
FIXED = ["wind_onshore", "wind_offshore", "solar", "biomass", "hydro", "other_renewable", "pumped_storage"]
CONVENTIONAL = ["lignite", "hard_coal", "gas", "other_conventional"]  # SMARD series the model replaces
MARGIN = 0.7  # share of the thermal rating usable for flows (n-1 proxy), sensitivities 0.6 / 0.8
MUSTRUN_WINDOW = 168  # hours; CHP must-run floor = rolling minimum of actual gas generation over this window
GAS_TYPES = ["CCGT", "OCGT"]

# EWI Merit-Order Tool 2025 defaults (documentation tables 1-6, as in plot_merit_order.py), per EWI plant type
EWI_EUA = 69.35  # €/t CO2
EWI_FUEL = {"Lignite": 3.10, "Coal": 14.30 + 1.25, "CCGT": 40.19 + 0.50, "OCGT": 40.19 + 0.50, "Oil": 95.59 + 0.30,
            "Other": 95.59, "Waste": 0.0}  # €/MWh_th incl. transport
EMISSION = {"Lignite": 0.404, "Coal": 0.337, "CCGT": 0.201, "OCGT": 0.201, "Oil": 0.28, "Other": 0.214, "Waste": 0.0}
OTHER_VAR = {"Lignite": 1.7, "Coal": 1.3, "CCGT": 1.5, "OCGT": 1.0, "Oil": 1.0, "Other": 1.0, "Waste": 1.0}
HS_TO_HI = 1.11  # TTF is quoted on the gross calorific value; EWI's gas price = 2025 TTF mean × 1.11
COAL_TO_API2 = 14.30 / 13.44  # EWI API2 vs. World Bank South African coal, H2 2024 - H1 2025 (fetch_fuel_co2_prices.py)
GAS_TRANSPORT, COAL_TRANSPORT = 0.50, 1.25


def monthly_fuel_prices(year: int = 2025) -> pd.DataFrame:
    """Fuel incl. transport (€/MWh_th) and EUA (€/t) per month 1-12, from fetch_fuel_co2_prices.py."""
    m = pd.read_csv(ROOT / "data" / "processed" / "fuel_co2_prices_monthly.csv", index_col="month")
    m = m[m.index.str.startswith(str(year))]
    assert len(m) == 12 and m.notna().all().all(), f"monthly fuel prices for {year} incomplete"
    m.index = m.index.str[5:].astype(int)
    return pd.DataFrame({"gas": m["gas_ttf_eur_mwh"] * HS_TO_HI + GAS_TRANSPORT,
                         "coal": m["coal_sa_eur_mwh"] * COAL_TO_API2 + COAL_TRANSPORT,
                         "eua": m["eua_eur_t"]})


def monthly_costs(blocks: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Marginal cost (€/MWh) per month (rows) and block (columns), with each block's efficiency taken from its EWI
    cost: efficiency = (fuel + EUA × emission factor) / (cost − other variable cost)."""
    kind = blocks["type"]
    fuel, ef, ov = kind.map(EWI_FUEL), kind.map(EMISSION), kind.map(OTHER_VAR)
    eta = (fuel + EWI_EUA * ef) / (blocks["marginal_cost_EUR_MWh"] - ov)
    month_fuel = pd.DataFrame({b: fuel[b] for b in blocks.index}, index=prices.index)
    month_fuel.loc[:, kind.isin(GAS_TYPES).values] = prices[["gas"]].values
    month_fuel.loc[:, (kind == "Coal").values] = prices[["coal"]].values
    cost = (month_fuel + prices["eua"].values[:, None] * ef.values) / eta.values + ov.values
    waste = (kind == "Waste").values  # no fuel cost and no CO2 in EWI: cost = other variable cost
    cost.loc[:, waste] = blocks.loc[waste, "marginal_cost_EUR_MWh"].values
    return cost


def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    smard = pd.read_csv(GRID / "smard_nodes_hourly_2025.csv", parse_dates=["time"])
    smard["time"] = smard["time"].dt.tz_localize(None)  # PyPSA needs naive timestamps; all times are UTC
    series = smard.pivot_table(index="time", columns=["series", "node"], values="MW")
    plants = pd.read_csv(GRID / "plants_nodes_2025.csv", dtype={"plz": str})
    borders = pd.read_csv(GRID / "border_capacities_5node.csv")
    return series, plants, borders


def chp_floor(series: pd.DataFrame, window: int = MUSTRUN_WINDOW) -> pd.DataFrame:
    """Must-run gas generation per node and hour [MW]: rolling minimum of the actual gas generation."""
    return series["gas"].rolling(window, center=True, min_periods=1).min()


def conventional_blocks(plants: pd.DataFrame, role: str, load_share: pd.Series) -> pd.DataFrame:
    """EWI plants of one role per node × type × cost; units without location spread by load share."""
    units = plants[plants["role"] == role]
    located = units[units["node"] != "unlocated"]
    spread = units[units["node"] == "unlocated"]
    spread = pd.concat([spread.assign(node=node, p_nom_MW=spread["p_nom_MW"] * load_share[node]) for node in NODES])
    blocks = (pd.concat([located, spread])
              .groupby(["node", "type", "marginal_cost_EUR_MWh"], as_index=False)["p_nom_MW"].sum())
    blocks.index = blocks["node"] + " " + blocks["type"] + " " + blocks["marginal_cost_EUR_MWh"].round(2).astype(str)
    return blocks


def border_reactance() -> pd.Series:
    """Equivalent reactance [Ω at 380 kV] per node border: the crossing lines in parallel."""
    lines = pd.read_csv(GRID / "border_lines_5node.csv")
    x = lines["line_id"].map(read_net("lines.csv").set_index("line_id")["x"])
    assert x.notna().all()
    susceptance = 1 / (x * (380 / lines["voltage"]) ** 2)
    return 1 / susceptance.groupby([lines["from"], lines["to"]]).sum()


def node_imports(series: pd.DataFrame) -> pd.DataFrame:
    """Net import per node and hour [MW]: measured border flows at their nodes + residual by load share."""
    f = pd.read_csv(GRID / "border_flows_nodes_hourly_2025.csv", parse_dates=["time"])
    f["time"] = f["time"].dt.tz_localize(None)
    imports = (f["import_MW"] + f["residual_MW"]).groupby([f["time"], f["node"]]).sum().unstack("node")[NODES]
    generation = series.drop(columns="load", level="series").T.groupby(level="node").sum().T
    total = series["load"][NODES].sum(axis=1) - generation.sum(axis=1)
    assert np.allclose(imports.sum(axis=1).loc[total.index], total, atol=1), "border flows do not add up"
    return imports.loc[series.index]


def build_network(margin: float = MARGIN, mustrun_window: int | None = MUSTRUN_WINDOW,
                  fuel_prices: str = "monthly") -> pypsa.Network:
    series, plants, borders = read_inputs()
    n = pypsa.Network()
    n.set_snapshots(series.index)

    centroids = gpd.read_file(GRID / "node_areas.gpkg").set_index("node").geometry.centroid.to_crs(4326)
    for node in NODES:
        n.add("Bus", node, x=centroids[node].x, y=centroids[node].y, v_nom=380, carrier="AC")

    load = series["load"][NODES]
    load_share = load.sum() / load.sum().sum()
    n.add("Load", [f"{node} load" for node in NODES], bus=NODES, p_set=load.set_axis(
        [f"{node} load" for node in NODES], axis=1))

    def add_fixed(name: str, carrier: str, node: str, profile: pd.Series) -> None:
        p_nom = max(profile.abs().max(), 1.0)
        n.add("Generator", name, bus=node, carrier=carrier, p_nom=p_nom, marginal_cost=0.0,
              p_max_pu=profile / p_nom, p_min_pu=profile / p_nom)

    for tech in FIXED:
        for node in series[tech].columns:  # only where SMARD has the series (e.g. no offshore wind in Amprion)
            add_fixed(f"{node} {tech}", tech, node, series[tech][node])

    imports = node_imports(series)
    for node in NODES:
        add_fixed(f"{node} net_import", "net_import", node, imports[node])

    blocks = conventional_blocks(plants, "market", load_share)
    n.add("Generator", blocks.index, bus=blocks["node"], carrier=blocks["type"], p_nom=blocks["p_nom_MW"],
          marginal_cost=blocks["marginal_cost_EUR_MWh"])
    if fuel_prices == "monthly":
        cost = monthly_costs(blocks, monthly_fuel_prices())
        n.generators_t.marginal_cost[blocks.index] = cost.loc[n.snapshots.month].values
    else:
        assert fuel_prices == "ewi", fuel_prices

    if mustrun_window:
        floor = chp_floor(series, mustrun_window)
        gas = blocks[blocks["type"].isin(GAS_TYPES)]
        gas_cap = gas.groupby("node")["p_nom_MW"].sum()
        assert (floor.max() <= gas_cap[floor.columns]).all(), "must-run floor above the node's gas capacity"
        min_pu = (floor / gas_cap[floor.columns]).reindex(columns=gas["node"])  # same share for all gas blocks
        n.generators_t.p_min_pu[gas.index] = min_pu.set_axis(gas.index, axis=1).values

    s_nom = borders["s_nom_MVA"] * margin
    names = borders["from"] + "-" + borders["to"]
    x = border_reactance().loc[list(zip(borders["from"], borders["to"]))].values
    n.add("Line", names, bus0=borders["from"].values, bus1=borders["to"].values, s_nom=s_nom.values,
          x=x, r=x / 10, carrier="AC")
    n.add("Carrier", ["AC", *FIXED, "net_import", *blocks["type"].unique()])
    return n


if __name__ == "__main__":
    n = build_network()
    gen = n.generators
    conv = gen[~gen.carrier.isin(FIXED + ["net_import"])]
    print(f"{len(n.buses)} buses, {len(n.lines)} lines, {len(gen)} generators ({len(conv)} conventional), "
          f"{len(n.snapshots)} hours")
    print(f"conventional market capacity {conv.p_nom.sum() / 1e3:.2f} GW")
    print(conv.pivot_table(index="bus", columns="carrier", values="p_nom", aggfunc="sum").div(1e3).round(2))
    print(n.lines[["bus0", "bus1", "s_nom", "x"]].round(2))

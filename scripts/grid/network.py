"""Build the 5-node PyPSA network of Germany for 2025 from the step-1 inputs (used by the market and redispatch runs).

Nodes = the TSO control areas, TenneT split into North and South. Per node and hour:
- Load: SMARD load (TenneT split by population × consumption per head, split_tennet.py)
- Fixed feed-in: SMARD actual generation of wind on/offshore, solar, biomass, hydro, other RE and pumped storage,
  as generators fixed at the actual value (marginal cost 0). The model does not decide these.
- Net import: load − all actual German generation, every hour, fixed. It is the cross-border exchange including
  everything SMARD does not measure (losses, unmetered units). It is spread over the nodes by load share; that
  is irrelevant for a one-zone run but has to be replaced by real border flows before line limits are switched on
  (step 3).
- Conventional plants: the EWI market blocks (mean available capacity, EWI marginal cost), one generator per
  node × type × marginal cost (blocks with identical cost at one node are merged, which does not change the LP).
  The six aggregated "< 10 MW" rows have no location and are spread by load share. The model dispatches these to
  cover what remains (= actual conventional generation, because feed-in and net import are fixed).
- CHP must-run (decided 2026-10-25, option B): heat-driven CHP gas plants run whatever the power price (43 % of
  2025 gas generation ran below gas cost, ~2 GW even at negative prices). Per node, the gas blocks (CCGT, OCGT)
  must produce at least the rolling 7-day minimum of the node's actual SMARD gas generation, shared over the blocks
  in proportion to capacity. 2025: 23.9 TWh of 60.5 TWh gas. Uses generation only, no prices, so the price
  backtest stays independent. mustrun_window=None switches it off (pure merit order).
- Lines: one equivalent line per node border with s_nom = summed thermal rating × security margin
  (border_capacities_5node.csv). Reactance is a placeholder (inversely proportional to capacity) and only
  matters once limits are binding, i.e. from step 3 on.

Grid reserve and capacity reserve are not in the market (they are added for upward redispatch in step 3).

Sources: data/processed/grid/{smard_nodes_hourly_2025, plants_nodes_2025, border_capacities_5node}.csv,
node_areas.gpkg (bus coordinates)
"""

from pathlib import Path

import geopandas as gpd
import pandas as pd
import pypsa

pypsa.options.api.legacy_string_dtype = False

ROOT = Path(__file__).resolve().parents[2]
GRID = ROOT / "data" / "processed" / "grid"

NODES = ["50Hertz", "TenneT_North", "TenneT_South", "Amprion", "TransnetBW"]
FIXED = ["wind_onshore", "wind_offshore", "solar", "biomass", "hydro", "other_renewable", "pumped_storage"]
CONVENTIONAL = ["lignite", "hard_coal", "gas", "other_conventional"]  # SMARD series the model replaces
MARGIN = 0.7  # share of the thermal rating usable for flows (n-1 proxy), sensitivities 0.6 / 0.8
MUSTRUN_WINDOW = 168  # hours; CHP must-run floor = rolling minimum of actual gas generation over this window
GAS_TYPES = ["CCGT", "OCGT"]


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


def build_network(margin: float = MARGIN, mustrun_window: int | None = MUSTRUN_WINDOW) -> pypsa.Network:
    series, plants, borders = read_inputs()
    n = pypsa.Network()
    n.set_snapshots(series.index)

    centroids = gpd.read_file(GRID / "node_areas.gpkg").set_index("node").geometry.centroid.to_crs(4326)
    for node in NODES:
        n.add("Bus", node, x=centroids[node].x, y=centroids[node].y, carrier="AC")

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

    generation = series.drop(columns="load", level="series").T.groupby(level="node").sum().T
    net_import = load.sum(axis=1) - generation.sum(axis=1)
    for node in NODES:
        add_fixed(f"{node} net_import", "net_import", node, net_import * load_share[node])

    market = plants[plants["role"] == "market"].copy()
    located = market[market["node"] != "unlocated"]
    spread = market[market["node"] == "unlocated"]
    spread = pd.concat([spread.assign(node=node, p_nom_MW=spread["p_nom_MW"] * load_share[node]) for node in NODES])
    blocks = (pd.concat([located, spread])
              .groupby(["node", "type", "marginal_cost_EUR_MWh"], as_index=False)["p_nom_MW"].sum())
    blocks.index = blocks["node"] + " " + blocks["type"] + " " + blocks["marginal_cost_EUR_MWh"].round(2).astype(str)
    n.add("Generator", blocks.index, bus=blocks["node"], carrier=blocks["type"], p_nom=blocks["p_nom_MW"],
          marginal_cost=blocks["marginal_cost_EUR_MWh"])

    if mustrun_window:
        floor = chp_floor(series, mustrun_window)
        gas = blocks[blocks["type"].isin(GAS_TYPES)]
        gas_cap = gas.groupby("node")["p_nom_MW"].sum()
        assert (floor.max() <= gas_cap[floor.columns]).all(), "must-run floor above the node's gas capacity"
        min_pu = (floor / gas_cap[floor.columns]).reindex(columns=gas["node"])  # same share for all gas blocks
        n.generators_t.p_min_pu[gas.index] = min_pu.set_axis(gas.index, axis=1).values

    s_nom = borders["s_nom_MVA"] * margin
    names = borders["from"] + "-" + borders["to"]
    n.add("Line", names, bus0=borders["from"].values, bus1=borders["to"].values, s_nom=s_nom.values,
          x=(1e4 / s_nom).values, r=(1e3 / s_nom).values, carrier="AC")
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
    print(n.lines[["bus0", "bus1", "s_nom"]].round(0))

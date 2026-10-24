"""Assign the conventional plants of the EWI Merit-Order Tool 2025 to the five nodes of the grid model.

Nodes = German TSO control areas, with TenneT split into North and South because its area runs from the North Sea
coast to Bavaria and would otherwise hide the north-south bottleneck. Each federal state goes to the area that
covers most of it (approximation: western Lower Saxony, southern Hesse and Bavarian Swabia are in fact Amprion).

Source
- data/raw/ewi_merit_order_tool_2025/plant_list_2025.csv (EWI Merit-Order Tool 2025, MaStR as of 1 Jul 2025)

Roles
- market            the 648 blocks of the EWI merit order (mean available capacity, EWI marginal cost)
- grid_reserve      Netzreserve, outside the market; only for upward redispatch in the redispatch run
- capacity_reserve  Kapazitätsreserve, outside the market and not used for redispatch
The six aggregated "Nicht-EEG-Anlagen < 10 MW" rows have no location; they get node "unlocated" and are spread over
the nodes by load share when the network is built.

Output
- data/processed/grid/plants_nodes_2025.csv

Run:  .venv/bin/python scripts/grid/assign_plants.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "raw" / "ewi_merit_order_tool_2025" / "plant_list_2025.csv"
OUT = ROOT / "data" / "processed" / "grid"

NODES = ["50Hertz", "TenneT_North", "TenneT_South", "Amprion", "TransnetBW"]
STATE_TO_NODE = {
    "Berlin": "50Hertz", "Brandenburg": "50Hertz", "Mecklenburg-Vorpommern": "50Hertz", "Sachsen": "50Hertz",
    "Sachsen-Anhalt": "50Hertz", "Thüringen": "50Hertz", "Hamburg": "50Hertz",
    "Schleswig-Holstein": "TenneT_North", "Niedersachsen": "TenneT_North", "Bremen": "TenneT_North",
    "Hessen": "TenneT_South", "Bayern": "TenneT_South",
    "Nordrhein-Westfalen": "Amprion", "Rheinland-Pfalz": "Amprion", "Saarland": "Amprion",
    "Baden-Württemberg": "TransnetBW",
}
ROLE = {"Grid Reserve": "grid_reserve", "Capacity Reserve": "capacity_reserve"}


def main():
    df = pd.read_csv(SRC)
    in_mo = df["Included in the Merit Order?"] == "Yes"
    out = pd.DataFrame({
        "mastr_id": df["MaStR-Nr."],
        "operator": df["Plant Operator"],
        "unit": df["Unit Name"],
        "state": df["State"],
        "node": df["State"].map(STATE_TO_NODE).fillna("unlocated"),
        "type": df["Assigned Power Plant Type"],
        "role": df["Status"].map(ROLE).where(~in_mo, "market"),
        # market blocks: EWI's availability-weighted capacity; reserves have none, so use net nominal capacity
        "p_nom_MW": df["Mean Available Net Nominal Capacity [MW]"].where(
            in_mo, df["Net Nominal Capacity (Active Electrical Power) [MW]"]),
        "marginal_cost_EUR_MWh": df["Marginal Costs [EUR/MWhel]"],
    })
    assert out["role"].notna().all(), "plant with unknown status"
    assert set(out.loc[out["node"] == "unlocated", "operator"]) == {"Nicht-EEG-Anlagen < 10 MW"}, \
        "a located plant has a state outside STATE_TO_NODE"

    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "plants_nodes_2025.csv", index=False)

    gw = out.pivot_table(index=["role", "node"], columns="type", values="p_nom_MW", aggfunc="sum",
                         fill_value=0) / 1e3
    gw["total"] = gw.sum(axis=1)
    print("Capacity per role, node and type [GW]")
    print(gw.round(1).to_string())
    print(f"\nmarket total {out.loc[out.role == 'market', 'p_nom_MW'].sum() / 1e3:.2f} GW "
          f"({(out.role == 'market').sum()} blocks)")


if __name__ == "__main__":
    main()

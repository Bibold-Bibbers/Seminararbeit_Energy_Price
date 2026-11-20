"""Digital twin, step 5 (input): every market and grid-reserve plant unit with its substation and block, for unit
commitment. Runs in the thesis .venv (read-only on the thesis side).

Decided by Lukas 2026-11-03: UC for every single unit (the aggregates of < 10 MW plants stay continuous blocks).
Placement = the thesis unit rows (full_grid_flows.bus_weights → "unit_rows"): plants at their MaStR grid connection
or, for sites ≥ 300 MW, the nearest 380 kV substation keep that one substation; smaller sites are spread over the 3
nearest real substations there. A unit with on/off status must sit on one substation, so it goes to its largest
share (= the nearest of the three). Units located in a cluster but without a postcode position go to the cluster's
largest load substation. Block = the thesis block the unit belongs to (network.conventional_blocks naming), so the
unit inherits the block's hourly availability, must-run floor and monthly cost (exported by export_thesis_inputs.py).

Output: pypsa_twin/data/units_2025.csv  unit, mastr_id, type, role, p_nom_MW, block, bus, spread_buses, bus_share
Run:    .venv/bin/python pypsa_twin/export_units.py   (~2 min)
"""
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "grid"))
from border_capacities import CRS  # noqa: E402
from check_bottlenecks import buses  # noqa: E402
from full_grid_flows import Placer, bus_weights, grid  # noqa: E402
from network import GRID, block_label, read_inputs  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"


def main() -> None:
    series, plants, _ = read_inputs("clusters")
    b = buses()
    _, bus_list, merged = grid(b)
    placer = Placer(b, bus_list, merged)
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)
    weights = bus_weights(placer, areas, pd.read_csv(GRID / "plants_clusters_2025.csv", dtype={"plz": str}))
    rows, load_w = weights["unit_rows"], weights["load"]

    units = plants[plants["role"].isin(["market", "grid_reserve"]) & (plants["node"] != "unlocated")].copy()
    label = pd.concat([block_label(units[units["role"] == r]) for r in ("market", "grid_reserve")])
    units["block"] = units["node"] + " " + label.reindex(units.index)
    units.loc[units["role"] == "grid_reserve", "block"] = "reserve " + units.loc[units["role"] == "grid_reserve", "block"]
    r = rows[rows["unit"].isin(units.index)]
    top = r.sort_values("w", ascending=False).drop_duplicates("unit").set_index("unit")
    units["bus"] = top["bus"].reindex(units.index)
    units["spread_buses"] = r.groupby("unit")["bus"].nunique().reindex(units.index).fillna(0).astype(int)
    units["bus_share"] = (top["w"] / r.groupby("unit")["w"].sum()).reindex(units.index)
    nobus = units["bus"].isna()  # in a cluster, no postcode position: the cluster's largest load substation
    big_load = load_w.sort_values("share", ascending=False).drop_duplicates("cluster").set_index("cluster")["bus"]
    units.loc[nobus, "bus"] = units.loc[nobus, "node"].map(big_load)
    units.loc[nobus, "bus_share"] = float("nan")
    units = units.drop(columns="unit").rename_axis("unit").reset_index()  # unit = row label in plants
    units[["unit", "mastr_id", "type", "role", "p_nom_MW", "block", "bus", "spread_buses", "bus_share"]]\
        .round({"p_nom_MW": 3, "bus_share": 3}).to_csv(OUT / "units_2025.csv", index=False)
    blocks = pd.read_csv(OUT / "blocks_2025.csv", index_col="block")
    missing = set(units["block"]) - set(blocks.index)
    m = units["role"] == "market"
    print(f"{m.sum()} market units ({units.loc[m, 'p_nom_MW'].sum() / 1e3:.1f} GW), {(~m).sum()} reserve units; "
          f"{nobus.sum()} without position; moved off a 3-way spread: {(units['spread_buses'] > 1).sum()} units "
          f"({units.loc[units['spread_buses'] > 1, 'p_nom_MW'].sum() / 1e3:.1f} GW, mean share kept "
          f"{units.loc[units['spread_buses'] > 1, 'bus_share'].mean():.0%}); blocks not found: {len(missing)}")


if __name__ == "__main__":
    main()

"""Digital twin, step 3 (input): every MaStR onshore wind turbine with position, capacity, hub height, rotor diameter
and its substations, placed exactly as in the thesis model. Runs in the thesis .venv (read-only on the thesis side).

Placement = full_grid_flows.bus_weights for wind_onshore: MaStR units (assign_clusters.place_units), position from
coordinates, else the municipality's representative point; each turbine spread over the K_SPREAD nearest real
substations of its cluster (Placer.spread, A1 rule). Hub height and rotor diameter are not in assign_units.read_units,
so they are read from the same MaStR table in the same row order (checked against the capacity of every row).

Outputs in pypsa_twin/data/ (git-ignored)
- wind_turbines.csv     point, lon, lat, MW, hub_height_m, rotor_m, cluster
- wind_turbine_bus.csv  point, bus, w [MW of the turbine on that substation]

Run:  .venv/bin/python pypsa_twin/export_wind_turbines.py   (~1 min, needs MaStR)
"""
import sqlite3
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "grid"))
from assign_clusters import place_units  # noqa: E402
from assign_units import CAPACITY, DB, TABLES  # noqa: E402
from border_capacities import CRS  # noqa: E402
from check_bottlenecks import buses  # noqa: E402
from full_grid_flows import Placer, grid, load_municipalities  # noqa: E402
from network import GRID  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"


def main() -> None:
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)
    units, _ = place_units(areas)
    # wind is the first table of read_units: its rows keep the table's row order at the start of the index
    con = sqlite3.connect(DB)
    extra = pd.read_sql(f"select {CAPACITY['wind']} as kW, Nabenhoehe, Rotordurchmesser from {TABLES['wind']}", con)
    u = units[units["technology"] == "wind_onshore"].copy()
    assert u.index.max() < len(extra), "wind rows are not at the start of read_units"
    assert np.allclose(extra.loc[u.index, "kW"].values / 1000, u["MW"].values), "row order of the MaStR table changed"
    u["hub_height_m"] = extra.loc[u.index, "Nabenhoehe"].values
    u["rotor_m"] = extra.loc[u.index, "Rotordurchmesser"].values
    u = u[u["cluster"].notna()]

    # position as in full_grid_flows.bus_weights: coordinates, else the municipality's representative point
    xy = gpd.GeoSeries(gpd.points_from_xy(u["Laengengrad"], u["Breitengrad"]), crs="EPSG:4326").to_crs(CRS)
    u["X"], u["Y"] = xy.x.values, xy.y.values
    mun = load_municipalities(False)
    mun_pt = mun.set_index("AGS").representative_point()
    mun_pt = mun_pt[~mun_pt.index.duplicated()]
    by_mun = u["X"].isna() & u["Gemeindeschluessel"].isin(mun_pt.index)
    u.loc[by_mun, "X"] = u.loc[by_mun, "Gemeindeschluessel"].map(mun_pt.to_crs(CRS).x).values
    u.loc[by_mun, "Y"] = u.loc[by_mun, "Gemeindeschluessel"].map(mun_pt.to_crs(CRS).y).values
    u = u[u["X"].notna()].reset_index(drop=True)
    ll = gpd.GeoSeries(gpd.points_from_xy(u["X"], u["Y"]), crs=CRS).to_crs("EPSG:4326")
    u["lon"], u["lat"] = ll.x.values, ll.y.values

    b = buses()
    _, bus_list, merged = grid(b)
    rows = Placer(b, bus_list, merged).spread(u["cluster"], u["X"].values, u["Y"].values, u["MW"].values)
    u.rename_axis("point").reset_index()[["point", "lon", "lat", "MW", "hub_height_m", "rotor_m", "cluster"]]\
        .round({"lon": 5, "lat": 5, "MW": 4}).to_csv(OUT / "wind_turbines.csv", index=False)
    rows.groupby(["point", "bus"], as_index=False)["w"].sum().to_csv(OUT / "wind_turbine_bus.csv", index=False)
    print(f"{len(u):,} onshore turbines, {u['MW'].sum() / 1e3:.1f} GW ({by_mun.sum():,} by municipality); hub height "
          f"known for {u['hub_height_m'].notna().mean():.0%}; on {rows['bus'].nunique()} substations")


if __name__ == "__main__":
    main()

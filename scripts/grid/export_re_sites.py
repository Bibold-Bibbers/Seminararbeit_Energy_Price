"""Grid model: wind and solar sites for the ERA5 profiles (re_era5_profiles.py), added 2026-11-06.

Why (Lukas 2026-11-06: "more there where they are produced", ERA5 for onshore, offshore and solar, SMARD totals
fixed): the model shares each TSO area's SMARD wind/solar series over its clusters with one fixed capacity share, so
every cluster of an area moves in step. ERA5 weather at the real sites gives each cluster its own hourly shape.

Sites = the MaStR units exactly as assign_clusters.place_units places them (same capacities per cluster):
- position: coordinates, else the municipality's representative point, else (postcode only) the cluster area's
  representative point; offshore parks at their own coordinates (their cluster stays the landing substation's);
- onshore wind keeps the hub height class (re_era5_profiles.CLASSES; MaStR Nabenhoehe, read in the same row order
  as export_wind_turbines.py in the twin), unknown hub height = middle class;
- aggregated to a 0.05° grid per technology, cluster and class (an ERA5 cell is 0.25°).

Output: data/processed/grid/re_sites_2025.csv   technology, cluster, hub_class, lon, lat, MW, class_hub_m
        (class_hub_m = capacity-weighted median hub height of the onshore class)
Check: MW per technology and cluster = re_capacity_clusters_2025.csv.

Run:  .venv/bin/python scripts/grid/export_re_sites.py   (~1 min, needs MaStR)
"""
import sqlite3
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assign_clusters import place_units  # noqa: E402
from assign_units import CAPACITY, DB, TABLES  # noqa: E402
from border_capacities import CRS, load_municipalities  # noqa: E402
from network import CURTAILABLE, GRID  # noqa: E402

HUB_CLASSES = [(0, 90), (90, 120), (120, 999)]  # m, as re_era5_profiles.CLASSES (twin wind_era5.py)
GRID_DEG = 0.05


def main() -> None:
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)
    units, _ = place_units(areas)
    units = units[units["technology"].isin(CURTAILABLE) & units["cluster"].notna()].copy()

    # hub height of onshore wind: the wind table is read first by read_units, so its rows keep their order
    con = sqlite3.connect(DB)
    extra = pd.read_sql(f"select {CAPACITY['wind']} as kW, Nabenhoehe from {TABLES['wind']}", con)
    on = units["technology"] == "wind_onshore"
    assert units.index[on].max() < len(extra), "wind rows are not at the start of read_units"
    assert np.allclose(extra.loc[units.index[on], "kW"].values / 1000, units.loc[on, "MW"].values), \
        "row order of the MaStR wind table changed"
    hub = extra.loc[units.index[on], "Nabenhoehe"].fillna(100.0).values  # unknown: middle class
    units["hub_class"] = -1
    units.loc[on, "hub_class"] = np.searchsorted([h for _, h in HUB_CLASSES[:-1]], hub, side="right")
    known = extra.loc[units.index[on], "Nabenhoehe"].values
    median = {}  # capacity-weighted median hub height per class (known heights only), for the power curve
    for k in range(len(HUB_CLASSES)):
        m = (units.loc[on, "hub_class"].values == k) & ~np.isnan(known)
        h, w = known[m], units.loc[on, "MW"].values[m]
        o = np.argsort(h)
        median[k] = float(h[o][np.searchsorted(np.cumsum(w[o]), w.sum() / 2)])

    # position: coordinates, else municipality point, else the cluster area's point
    lon, lat = units["Laengengrad"].copy(), units["Breitengrad"].copy()
    mun = load_municipalities(False)
    pt = mun.set_index("AGS").representative_point().to_crs("EPSG:4326")
    pt = pt[~pt.index.duplicated()]
    by_mun = lon.isna() & units["Gemeindeschluessel"].isin(pt.index)
    lon[by_mun] = units.loc[by_mun, "Gemeindeschluessel"].map(pt.x)
    lat[by_mun] = units.loc[by_mun, "Gemeindeschluessel"].map(pt.y)
    cpt = areas.set_index("cluster").representative_point().to_crs("EPSG:4326")
    by_cl = lon.isna()
    lon[by_cl], lat[by_cl] = units.loc[by_cl, "cluster"].map(cpt.x), units.loc[by_cl, "cluster"].map(cpt.y)
    off = units["technology"] == "wind_offshore"
    assert units.loc[off, "Laengengrad"].notna().all(), "offshore unit without coordinates"
    units["lon"] = (lon / GRID_DEG).round() * GRID_DEG
    units["lat"] = (lat / GRID_DEG).round() * GRID_DEG

    sites = units.groupby(["technology", "cluster", "hub_class", "lon", "lat"], as_index=False)["MW"].sum()
    sites["class_hub_m"] = sites["hub_class"].map(median)  # onshore only
    ref = pd.read_csv(GRID / "re_capacity_clusters_2025.csv")
    ref = ref[ref["technology"].isin(CURTAILABLE)].set_index(["technology", "cluster"])["MW"]
    got = sites.groupby(["technology", "cluster"])["MW"].sum().reindex(ref.index, fill_value=0.0)
    diff = (got - ref).abs().max()
    assert diff < 1.0, f"site capacity differs from re_capacity_clusters_2025.csv by {diff:.1f} MW"
    sites.round({"lon": 3, "lat": 3, "MW": 4}).to_csv(GRID / "re_sites_2025.csv", index=False)
    how = pd.Series(np.select([~units["Laengengrad"].isna(), by_mun], ["coordinates", "municipality"], "cluster"),
                    index=units.index)
    print(f"{len(sites):,} sites from {len(units):,} units; capacity check vs. re_capacity_clusters_2025.csv: max "
          f"difference {diff:.3f} MW")
    print("GW by technology and position source:\n"
          + (units.groupby(["technology", how])["MW"].sum().unstack(fill_value=0) / 1e3).round(2).to_string())
    print("onshore GW by hub class:", (units[on].groupby("hub_class")["MW"].sum() / 1e3).round(1).to_dict(),
          "median hub height m:", {k: round(v) for k, v in median.items()})


if __name__ == "__main__":
    main()

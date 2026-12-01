"""Grid model: hourly wind and solar output per cluster from ERA5 weather (atlite), 2025, added 2026-11-06.

Decided by Lukas 2026-11-06: ERA5 for onshore wind, offshore wind and solar, so that each cluster gets its own hourly
shape (wind in the north while the south is calm); the SMARD totals per TSO area stay fixed. This script gives the
unscaled ERA5 output per cluster; network.read_inputs turns it into hourly shares within each TSO area and scales them
to SMARD (raw ERA5 onshore wind is ~1.4x the feed-in, so only its spatial and temporal shape is used).

Method (sites from export_re_sites.py; each site's capacity on its nearest ERA5 cell, 0.25°):
- onshore wind: as the twin (archive/pypsa_twin/wind_era5.py, deleted 2026-12-01, in git at 75f9781b), 3 hub-height classes with atlite power curves at the class's
  capacity-weighted median hub height (export_re_sites.py): < 90 m Enercon E-82 3 MW, 90-120 m Enercon E-101 3 MW, > 120 m NREL 2020 ATB
  5.5 MW;
- offshore wind: one generic curve, Vestas V164 7 MW offshore (German fleet mostly 3.6-9.5 MW turbines), parks at
  their own coordinates, output assigned to the cluster of their landing substation;
- solar: crystalline silicon panels facing south at 30° (atlite CSi).

Inputs: data/raw/grid/era5/de-2025-wind.nc (wind features; the twin's cutout) and de-2025-solar.nc (influx,
temperature), both atlite ERA5 cutouts 5.5-15.5° E, 47-55.5° N, git-ignored; --prepare downloads missing features
(Copernicus CDS account, ~/.cdsapirc; queue minutes to hours).
Output: data/processed/grid/re_era5_clusters_2025.csv   hourly MW (UTC), columns "<technology> <cluster>", unscaled

Run (PyPSA-Eur environment, which has atlite):
  cd ~/Documents/Code/Uni/pypsa-eur && pixi run python <repo>/scripts/grid/re_era5_profiles.py [--prepare]
"""
import argparse
import logging
from pathlib import Path

import atlite
import atlite.resource
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
ERA5 = ROOT / "data" / "raw" / "grid" / "era5"
GRID = ROOT / "data" / "processed" / "grid"
BOUNDS = dict(x=slice(5.5, 15.5), y=slice(47.0, 55.5), time=slice("2025-01-01", "2025-12-31"))
CLASSES = ["Enercon_E82_3000kW", "Enercon_E101_3000kW", "NREL_ReferenceTurbine_2020ATB_5.5MW"]  # hub_class 0, 1, 2
OFFSHORE = "Vestas_V164_7MW_offshore"
PV = dict(panel="CSi", orientation={"slope": 30.0, "azimuth": 180.0})


def cutout(name: str, features: list[str], prepare: bool) -> atlite.Cutout:
    c = atlite.Cutout(ERA5 / f"de-2025-{name}.nc", module="era5", **BOUNDS)
    if prepare:
        c.prepare(features=features)
    return c


def matrix(c: atlite.Cutout, sites: pd.DataFrame, clusters: list[str]) -> sp.csr_matrix:
    """MW of each site on its nearest ERA5 cell, summed per cluster (rows) and cell (columns)."""
    cells = c.grid[["x", "y"]].values
    cell = cKDTree(cells).query(sites[["lon", "lat"]].values)[1]
    row = sites["cluster"].map({k: i for i, k in enumerate(clusters)}).values
    return sp.csr_matrix((sites["MW"].values, (row, cell)), shape=(len(clusters), len(cells)))


def to_frame(da, clusters: list[str], tech: str) -> pd.DataFrame:
    df = da.to_pandas()
    df = df if df.index.name == "time" else df.T
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    return df[clusters].add_prefix(f"{tech} ")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="download missing ERA5 features first")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    sites = pd.read_csv(GRID / "re_sites_2025.csv")
    wind = cutout("wind", ["wind"], args.prepare)
    solar = cutout("solar", ["influx", "temperature"], args.prepare)
    out = []

    on = sites[sites["technology"] == "wind_onshore"]
    clusters = sorted(on["cluster"].unique())
    total = None
    for k, name in enumerate(CLASSES):
        s = on[on["hub_class"] == k]
        cfg = atlite.resource.get_windturbineconfig(name)
        cfg["hub_height"] = float(s["class_hub_m"].iloc[0])  # capacity-weighted median of the class (MaStR)
        p = wind.wind(turbine=cfg, matrix=matrix(wind, s, clusters), index=pd.Index(clusters, name="cluster"),
                      per_unit=False)
        p = to_frame(p, clusters, "wind_onshore")
        total = p if total is None else total + p
        logging.warning("onshore class %s: %.1f GW, hub height %.0f m, full-load hours %.0f", name,
                        s["MW"].sum() / 1e3, cfg["hub_height"], p.values.sum() / s["MW"].sum())
    out.append(total)

    off = sites[sites["technology"] == "wind_offshore"]
    oc = sorted(off["cluster"].unique())
    p = wind.wind(turbine=OFFSHORE, matrix=matrix(wind, off, oc), index=pd.Index(oc, name="cluster"), per_unit=False)
    out.append(to_frame(p, oc, "wind_offshore"))
    logging.warning("offshore: %.1f GW, full-load hours %.0f", off["MW"].sum() / 1e3,
                    out[-1].values.sum() / off["MW"].sum())

    pv = sites[sites["technology"] == "solar"]
    pc = sorted(pv["cluster"].unique())
    p = solar.pv(**PV, matrix=matrix(solar, pv, pc), index=pd.Index(pc, name="cluster"), per_unit=False)
    out.append(to_frame(p, pc, "solar"))
    logging.warning("solar: %.1f GW, full-load hours %.0f", pv["MW"].sum() / 1e3,
                    out[-1].values.sum() / pv["MW"].sum())

    df = pd.concat(out, axis=1).clip(lower=0.0)
    df.index.name = "time_utc"
    assert len(df) == 8760 and df.notna().all().all(), "ERA5 hours missing"
    df.round(1).to_csv(GRID / "re_era5_clusters_2025.csv")
    print(f"re_era5_clusters_2025.csv: {df.shape[1]} cluster series; TWh unscaled per technology:")
    print((df.T.groupby(df.columns.str.split(" ").str[0]).sum().sum(axis=1) / 1e6).round(1).to_string())


if __name__ == "__main__":
    main()

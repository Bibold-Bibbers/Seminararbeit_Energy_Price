"""Digital twin, step 3: onshore wind per substation from ERA5 (atlite), scaled to the thesis series per TSO area.

Decided by Lukas 2026-11-03: every substation gets its own wind profile (TenneT North has far more wind than TenneT
South; the thesis model gives all substations of a TSO area the same profile); onshore only; scaled hourly to the
SMARD total per TSO area. Target = the thesis series incl. the added-back TSO curtailment (Netztransparenz), because
SMARD is after curtailment.

Method
1. ERA5 cutout Germany 2025 (5.5–15.5° E, 47–55.5° N, hourly, ~0.25°), wind variables only; cached in
   pypsa_twin/data/era5/. Needs a Copernicus CDS account (~/.cdsapirc).
2. MaStR turbines (export_wind_turbines.py) in 3 classes by hub height, each with an atlite power curve at the class's
   capacity-weighted median hub height: < 90 m Enercon E-82 3 MW, 90–120 m Enercon E-101 3 MW, > 120 m NREL 2020
   ATB 5.5 MW (low specific power, like current German turbines). Unknown hub height: middle class.
3. Per substation: Σ over its turbines of (MW on that substation) × capacity factor of the turbine's ERA5 cell.
4. Scaling per TSO area and hour: factor = target / ERA5 sum. Used where ERA5 has ≥ 1 % of the area's capacity and
   0.2 ≤ factor ≤ 5; otherwise the hour keeps the thesis split. Both keep the area total exactly.

Outputs in pypsa_twin/data/ (git-ignored)
- fixed_wind_onshore_era5_2025.parquet   hours × substations [MW], scaled
- wind_era5_calibration.csv              per TSO area: hourly correlation, RMSE, bias of ERA5 vs target, fallback hours
- printed: the same plus TenneT North vs. South and per cluster, thesis vs. ERA5 split

Run (PyPSA-Eur env):
  cd ~/Documents/Code/Uni/pypsa-eur && pixi run python ../Seminararbeit_Energy_Price/pypsa_twin/wind_era5.py
  [--prepare-only]   download the cutout only (Copernicus queue: minutes to hours)
"""
import argparse
import logging

import atlite
import atlite.resource
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

from twin_network import DATA

CUTOUT = DATA / "era5" / "de-2025-wind.nc"
BOUNDS = dict(x=slice(5.5, 15.5), y=slice(47.0, 55.5), time=slice("2025-01-01", "2025-12-31"))
CLASSES = [(0, 90, "Enercon_E82_3000kW"), (90, 120, "Enercon_E101_3000kW"),
           (120, 999, "NREL_ReferenceTurbine_2020ATB_5.5MW")]
FACTOR = (0.2, 5.0)
MIN_ERA5_SHARE = 0.01


def tso(cluster: pd.Series) -> pd.Series:
    return cluster.str.replace(r"_(North|South)", "", regex=True).str.split("_").str[0]


def cutout() -> atlite.Cutout:
    CUTOUT.parent.mkdir(parents=True, exist_ok=True)
    c = atlite.Cutout(CUTOUT, module="era5", **BOUNDS)
    c.prepare(features=["wind"])
    return c


def era5_per_bus(c: atlite.Cutout, bus_list: list[str]) -> pd.DataFrame:
    turb = pd.read_csv(DATA / "wind_turbines.csv")
    rows = pd.read_csv(DATA / "wind_turbine_bus.csv")
    cells = c.grid[["x", "y"]].values
    turb["cell"] = cKDTree(cells).query(turb[["lon", "lat"]].values)[1]
    hub = turb["hub_height_m"].fillna(100.0)
    bi = {b: i for i, b in enumerate(bus_list)}
    rows = rows[rows["bus"].isin(bi)].merge(turb[["point", "cell"]], on="point")
    total = None
    for lo, hi, name in CLASSES:
        pts = turb.loc[(hub >= lo) & (hub < hi), "point"]
        r = rows[rows["point"].isin(pts)]
        cfg = atlite.resource.get_windturbineconfig(name)
        h = turb[turb["point"].isin(pts)].dropna(subset=["hub_height_m"]).sort_values("hub_height_m")
        mid = np.searchsorted(h["MW"].cumsum().values, h["MW"].sum() / 2)  # capacity-weighted median
        cfg["hub_height"] = float(h["hub_height_m"].iloc[min(mid, len(h) - 1)])
        m = sp.csr_matrix((r["w"].values, (r["bus"].map(bi).values, r["cell"].values)),
                          shape=(len(bus_list), len(cells)))
        p = c.wind(turbine=cfg, matrix=m, index=pd.Index(bus_list, name="bus"), per_unit=False,
                   add_cutout_windspeed=True)
        p = p.to_pandas()
        p = p if p.index.name == "time" else p.T
        logging.warning("class %s: %d turbines, %.1f GW, hub height %.0f m, full-load hours %.0f", name, len(pts),
                        r["w"].sum() / 1e3, cfg["hub_height"], p.values.sum() / max(r["w"].sum(), 1))
        total = p if total is None else total + p
    total.index = pd.DatetimeIndex(total.index).tz_localize(None)
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    c = cutout()
    if args.prepare_only:
        return

    target = pd.read_parquet(DATA / "fixed_wind_onshore_2025.parquet").astype(np.float64)
    tz = target.index.tz
    target.index = target.index.tz_localize(None) if tz is not None else target.index
    bus_list = list(target.columns)
    era5 = era5_per_bus(c, bus_list).reindex(index=target.index, columns=bus_list).fillna(0.0)
    buses = pd.read_csv(DATA / "buses_thesis.csv").set_index("bus_id")
    area = tso(buses["cluster"]).reindex(bus_list)
    cap = pd.read_csv(DATA / "wind_turbine_bus.csv").groupby("bus")["w"].sum().reindex(bus_list, fill_value=0)

    out, stats = target.copy(), []
    for a in sorted(area.unique()):
        cols = area.index[area == a]
        e, t = era5[cols].sum(axis=1), target[cols].sum(axis=1)
        f = t / e.where(e > 0)
        ok = (e >= MIN_ERA5_SHARE * cap[cols].sum()) & f.between(*FACTOR)
        out.loc[ok, cols] = era5.loc[ok, cols].mul(f[ok], axis=0)
        stats.append(dict(tso=a, corr=e.corr(t), rmse_pct=np.sqrt(((e - t) ** 2).mean()) / t.mean() * 100,
                          bias_pct=(e.sum() / t.sum() - 1) * 100, era5_TWh=e.sum() / 1e6, target_TWh=t.sum() / 1e6,
                          fallback_hours=int((~ok).sum())))
    assert np.allclose(out.sum(axis=1), target.sum(axis=1)), "scaling changed the total"
    st = pd.DataFrame(stats).round(3)
    st.to_csv(DATA / "wind_era5_calibration.csv", index=False)
    print("ERA5 (before scaling) vs. target per TSO area:\n" + st.to_string(index=False))

    clusters = buses["cluster"].reindex(bus_list)
    split = pd.DataFrame({"thesis_TWh": target.T.groupby(clusters).sum().sum(axis=1) / 1e6,
                          "era5_TWh": out.T.groupby(clusters).sum().sum(axis=1) / 1e6})
    split["cap_GW"] = cap.groupby(clusters).sum() / 1e3
    split["flh_thesis"] = split["thesis_TWh"] * 1e3 / split["cap_GW"]
    split["flh_era5"] = split["era5_TWh"] * 1e3 / split["cap_GW"]
    tn = split.groupby(clusters.groupby(clusters).first().str.extract(r"^(TenneT_(?:North|South))")[0]).sum()
    print("TenneT North vs. South (full-load hours = TWh / GW):")
    for k, r in tn.iterrows():
        print(f"  {k}: thesis {r.thesis_TWh:.1f} TWh ({r.thesis_TWh * 1e3 / r.cap_GW:,.0f} h), "
              f"ERA5 {r.era5_TWh:.1f} TWh ({r.era5_TWh * 1e3 / r.cap_GW:,.0f} h), {r.cap_GW:.1f} GW")
    print("per cluster:\n" + split.round(2).sort_values("flh_era5").to_string())
    if tz is not None:
        out.index = out.index.tz_localize(tz)
    out.astype(np.float32).to_parquet(DATA / "fixed_wind_onshore_era5_2025.parquet")


if __name__ == "__main__":
    main()

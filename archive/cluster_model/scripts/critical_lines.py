"""Grid model: critical real lines for the 34-cluster redispatch (flow-based approach, decided 2026-10-26).

Why: the cluster model limits only its equivalent lines (ratings of all lines between two clusters summed, no limit
inside a cluster). Diagnosis A (full_grid_flows.py) showed that this hides most of the congestion BNetzA reports,
e.g. TenneT's north-south axis into Hesse. Here the redispatch gets the limits of the real lines instead, as in
flow-based market coupling: each critical line's flow is a linear function of the clusters' injections.

Method
- Full grid, PTDF and the shares of every cluster's load, renewables, plants (per EWI type and grid reserve) over its
  substations as in full_grid_flows.py (generation shift keys).
- Sensitivity of critical line l to injection category k in cluster c: S[l, (c, k)] = Σ_bus PTDF[l, bus] ×
  share_k(bus | c). Categories that the redispatch can change: conventional plants per EWI type, grid reserve,
  curtailment of wind on/offshore and solar, load shedding (= load).
- Fixed part: flow of each critical line from load, renewables and pumped storage at their actual feed-in and the
  cross-border flows at the interconnectors, every hour.
- Critical lines: real lines above 70 % of their rating in at least MIN_HOURS hours of the one-zone market. 220 kV
  lines whose market flow exceeds twice their limit are left out: such loops in the 220 kV grid (e.g. the 5 km line
  Daxlanden–Maximiliansau in parallel to the 380 kV grid) are avoided in operation by switching (open couplers) or
  phase shifters, which a DC model on the OSM topology does not know. 380 kV lines stay in at any loading (the
  Emsland corridor, BNetzA's #1, is at ~220 %).
- Check: fixed part + S × market dispatch per cluster reproduces the full-grid market flows of full_grid_flows.py.

Output: data/processed/grid/critical_lines_2025.npz (git-ignored; lines, limits, groups, S, fixed flows, market
flows) and data/processed/grid/critical_lines_2025.csv (the selected lines).

Run:  .venv/bin/python scripts/grid/critical_lines.py   (after full_grid_flows.py; needs MaStR, ~2 min)
"""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_bottlenecks import buses  # noqa: E402
from full_grid_flows import MARGIN, Placer, bus_weights, grid, injections, ptdf  # noqa: E402
from border_capacities import CRS  # noqa: E402
from network import GRID  # noqa: E402

MIN_HOURS = 100
MAX_LOADING_220 = 2.0
OUT = GRID / "critical_lines_2025.npz"
RE_CURTAIL = ["wind_onshore", "wind_offshore", "solar"]


def select(lines: pd.DataFrame) -> pd.DataFrame:
    r = lines[(lines["kind"] == "line") & (lines["overload_h_70"] >= MIN_HOURS)].copy()
    loop = (r["voltage"] == 220) & (r["max_loading_70"] > MAX_LOADING_220)
    print(f"critical lines: {len(r)} real lines above 70 % in >= {MIN_HOURS} h; left out {loop.sum()} 220 kV loops "
          f"(market flow > {MAX_LOADING_220:.0f}× limit):")
    print(r.loc[loop, ["line_id", "cluster0", "cluster1", "overload_h_70", "max_loading_70"]].to_string(index=False))
    return r[~loop]


def main() -> None:
    b = buses()
    branches, connected, merged = grid(b)
    placer = Placer(b, connected, merged)
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)
    plants = pd.read_csv(GRID / "plants_clusters_2025.csv", dtype={"plz": str})
    weights = bus_weights(placer, areas, plants)
    p_fixed, p_disp, times = injections(weights, connected, b, merged)

    lines = pd.read_csv(GRID / "full_grid_lines_2025.csv")
    crit = select(lines)
    rows = branches.index[branches["line_id"].isin(crit["line_id"])]
    h = ptdf(branches, connected)[rows]  # critical lines × buses
    names = branches.loc[rows, "line_id"].values
    limit = MARGIN * branches.loc[rows, "s_nom"].values

    # sensitivities per (cluster, category)
    bi = {bus: i for i, bus in enumerate(connected)}
    cats = {f"plant_{k[6:]}": k for k in weights if k.startswith("plant_")}
    cats.update({f"curtail_{t}": t for t in RE_CURTAIL})
    cats["load"] = "load"
    groups, cols = [], []
    load = weights["load"]
    for cat, key in cats.items():
        w = weights[key]
        w = pd.concat([w, load[~load["cluster"].isin(set(w["cluster"]))]])  # clusters without own units: like load
        for c, g in w.groupby("cluster"):
            v = np.zeros(len(connected))
            np.add.at(v, g["bus"].map(bi).values, g["share"].values)
            groups.append(f"{c}|{cat}")
            cols.append(h @ v)
    s = np.column_stack(cols)  # lines × groups

    f_fixed = p_fixed @ h.T  # hours × lines (slack column of the PTDF is 0)
    f_market = (p_fixed + p_disp) @ h.T
    ref = lines.set_index("line_id").loc[names, "overload_h_70"].values
    check = (np.abs(f_market) > limit).sum(axis=0)
    assert np.array_equal(check, ref), "critical-line flows differ from full_grid_flows.py"
    print(f"{len(names)} critical lines ({(branches.loc[rows, 'voltage'] == 380).sum()} at 380 kV), {len(groups)} "
          f"(cluster, category) groups; market overload hours reproduced")
    np.savez_compressed(OUT, lines=names.astype(str), limit=limit, groups=np.array(groups, dtype=str), s=s,
                        f_fixed=f_fixed, f_market=f_market, times=times.values.astype("datetime64[s]").astype(str))
    crit.assign(limit_MW=crit["s_nom"] * MARGIN).to_csv(GRID / "critical_lines_2025.csv", index=False)


if __name__ == "__main__":
    main()

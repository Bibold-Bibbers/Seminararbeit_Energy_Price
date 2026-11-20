"""Digital twin, step 2: export the thesis model's prepared 2025 inputs for the twin (read-only on the thesis side).

Why: the twin runs in PyPSA-Eur's pixi environment (other PyPSA/linopy versions), so it cannot import scripts/grid/
directly. This script runs in the thesis .venv, calls the thesis functions unchanged and writes plain files.

What (decided by Lukas 2026-11-03): injections only on real substations (A1 rule, full_grid_flows.injection_sites,
incl. substation_overrides.csv), same placement weights as n1_redispatch.build_context, JAO line corrections.

Outputs in pypsa_twin/data/ (git-ignored, ~1–2 min)
- buses_thesis.csv            bus_id, real-substation site (empty = virtual junction / converter / transition),
                              kind, merged_to (isolated buses moved to the nearest connected one), cluster
- branches_thesis.csv         lines + transformers as the thesis uses them (JAO-corrected s_nom, x at 380 kV)
- fixed_<series>_2025.parquet hours × substations [MW]: load (positive = consumption), the fixed feed-in series
                              (network.FIXED), border = measured cross-border flows (positive = import)
- blocks_2025.csv             conventional blocks (market + grid reserve, prefixed "reserve "): type, p_nom, cluster
- block_bus_shares.csv        block, bus, share (each block over the substations of its own units)
- block_<attr>_2025.parquet   hours × market blocks: p_max_pu, p_min_pu, marginal_cost; reserve_cost (hours × reserve)

Run:  .venv/bin/python pypsa_twin/export_thesis_inputs.py
"""
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "grid"))
from border_capacities import CRS  # noqa: E402
from check_bottlenecks import buses  # noqa: E402
from full_grid_flows import Placer, bus_weights, grid, injection_sites, injections, to_matrix  # noqa: E402
from n1_redispatch import block_shares  # noqa: E402
from network import FIXED, GRID, build_network, conventional_blocks, monthly_costs, monthly_fuel_prices, \
    read_inputs  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"


def frame(x: np.ndarray, times: pd.DatetimeIndex, cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame(x.astype(np.float32), index=pd.Index(times, name="time_utc"), columns=cols)


def main() -> None:
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    series, plants, _ = read_inputs("clusters")
    clusters = sorted(series["load"].columns)
    load_share = series["load"][clusters].sum() / series["load"][clusters].sum().sum()
    b = buses()
    branches, bus_list, merged = grid(b)
    placer = Placer(b, bus_list, merged)
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)
    weights = bus_weights(placer, areas, pd.read_csv(GRID / "plants_clusters_2025.csv", dtype={"plz": str}))
    load_w = weights["load"]

    # buses: real substation or not (A1)
    site = injection_sites(b)
    site.index = b["bus_id"].values
    kind = np.where(site.notna(), "real", np.where(b["bus_id"].str.startswith("virtual"), "virtual", "other"))
    pd.DataFrame({"bus_id": b["bus_id"], "site": site.values, "kind": kind,
                  "merged_to": b["bus_id"].map(merged), "cluster": b["cluster"]}).to_csv(OUT / "buses_thesis.csv",
                                                                                        index=False)
    branches.drop(columns="geometry").to_csv(OUT / "branches_thesis.csv", index=False)

    # fixed hourly injections per substation; border = what injections() adds beyond load and FIXED
    p_fixed, _, times = injections(weights, bus_list, b, merged)
    load = series["load"][clusters].values @ to_matrix(load_w, load_w, clusters, bus_list)
    rest = -load
    frame(load, times, bus_list).to_parquet(OUT / "fixed_load_2025.parquet")
    for s in FIXED:
        if s in series:
            x = series[s].reindex(columns=clusters, fill_value=0).values @ to_matrix(weights[s], load_w, clusters,
                                                                                     bus_list)
            rest = rest + x
            frame(x, times, bus_list).to_parquet(OUT / f"fixed_{s}_2025.parquet")
    frame(p_fixed - rest, times, bus_list).to_parquet(OUT / "fixed_border_2025.parquet")

    # conventional blocks: hourly bounds and cost from the thesis network (market), monthly cost (grid reserve)
    n = build_network(level="clusters")
    market = conventional_blocks(plants, "market", load_share)
    reserve = conventional_blocks(plants, "grid_reserve", load_share)
    res_name = "reserve " + reserve.index  # market and reserve blocks can share a name (same cluster and type)
    gen = market.index
    assert gen.isin(n.generators.index).all(), "market blocks missing in the thesis network"
    for attr in ("p_max_pu", "p_min_pu", "marginal_cost"):
        df = n.get_switchable_as_dense("Generator", attr)[gen]
        frame(df.values, times, list(gen)).to_parquet(OUT / f"block_{attr}_2025.parquet")
    r_cost = monthly_costs(reserve, monthly_fuel_prices()).loc[times.month]
    frame(r_cost.values, times, list(res_name)).to_parquet(OUT / "block_reserve_cost_2025.parquet")
    pd.concat([market.assign(role="market"), reserve.set_axis(res_name).assign(role="grid_reserve")])[
        ["role", "node", "type", "p_nom_MW"]].rename_axis("block").to_csv(OUT / "blocks_2025.csv")
    shares = pd.concat([block_shares(market, plants, "market", weights["unit_rows"], load_w, load_share),
                        block_shares(reserve, plants, "grid_reserve", weights["unit_rows"], load_w, load_share)
                        .assign(block=lambda d: "reserve " + d["block"])])
    shares.to_csv(OUT / "block_bus_shares.csv", index=False)

    # checks
    real = set(site.dropna().index)
    for s in ["load"] + [s for s in FIXED if s in series and s != "wind_offshore"]:
        x = pd.read_parquet(OUT / f"fixed_{s}_2025.parquet")
        off = x.columns[~x.columns.isin(real) & (x.abs().sum() > 0)]
        print(f"{s}: {x.values.sum() / 1e6:,.1f} TWh on {(x.abs().sum() > 0).sum()} substations, "
              f"{len(off)} not real")
    print(f"border net import {(p_fixed - rest).sum() / 1e6:,.1f} TWh; {len(market)} market blocks, "
          f"{len(reserve)} reserve blocks over {shares['bus'].nunique()} substations; "
          f"{len(bus_list)} substations, {len(branches)} branches; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

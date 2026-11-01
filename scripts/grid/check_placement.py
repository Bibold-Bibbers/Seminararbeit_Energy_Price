"""Grid model, A1 check C: how much load, wind and solar moves when spread injections go only to real substations.

Why: since 2026-11-01 (decided by Lukas) the Placer of full_grid_flows.py spreads load, onshore wind, solar, biomass,
hydro and small plants only over real substations (OSM power=substation in our download or classified "working" in
substation_overrides.csv; no converters, no virtual line junctions; a site with two voltage levels is one candidate
split 50/50). This check compares the shares with the old placement (every bus a candidate) before any model run.

Method: bus_weights() with both placements; per category and cluster the shares are weighted with the cluster's 2025
energy of that series (read_inputs("clusters")), so every number is in TWh per year.

Outputs
- printed: per category the energy on virtual / non-real buses (old vs. new), the energy moved, the biggest gains and
  losses per bus and the clusters with the most movement
- data/processed/grid/placement_check_2025.csv  per category and bus: TWh old, new, change, bus kind

Run:  .venv/bin/python scripts/grid/check_placement.py   (needs MaStR, ~1–2 min)
"""

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from border_capacities import CRS  # noqa: E402
from check_bottlenecks import buses  # noqa: E402
from full_grid_flows import Placer, bus_weights, grid, injection_sites  # noqa: E402
from network import GRID, read_inputs  # noqa: E402

CATEGORIES = ["load", "wind_onshore", "solar", "biomass", "hydro"]


def main() -> None:
    series, _, _ = read_inputs("clusters")
    b = buses()
    _, bus_list, merged = grid(b)
    areas = gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS)
    plants = pd.read_csv(GRID / "plants_clusters_2025.csv", dtype={"plz": str})
    w = {kind: bus_weights(Placer(b, bus_list, merged, all_buses=kind == "old"), areas, plants)
         for kind in ("old", "new")}

    site = injection_sites(b)
    model_bus = b["bus_id"].map(lambda x: merged.get(x, x))
    real_bus = set(model_bus[site.notna().values])
    kind = pd.Series("not real (unmatched / converter)", index=pd.Index(model_bus.unique(), name="bus"))
    kind[kind.index.str.startswith("virtual")] = "virtual (junction)"
    kind[kind.index.isin(real_bus)] = "real substation"

    rows = []
    for cat in CATEGORIES:
        energy = series[cat].sum() / 1e6  # TWh per cluster
        tab = {}
        for k in ("old", "new"):
            s = w[k][cat]
            tab[k] = (s["share"] * s["cluster"].map(energy)).groupby(s["bus"]).sum()
        t = pd.DataFrame(tab).fillna(0.0)
        t["change"] = t["new"] - t["old"]
        t["kind"] = kind.reindex(t.index).fillna("not real (unmatched / converter)")
        t["category"] = cat
        rows.append(t.reset_index())
        by_kind = t.groupby("kind")[["old", "new"]].sum()
        moved = t["change"].clip(lower=0).sum()
        print(f"\n{cat}: {t['old'].sum():.1f} TWh, moved {moved:.2f} TWh ({moved / t['old'].sum() * 100:.1f} %)")
        print(by_kind.round(2).to_string())
        print("  biggest gains:", ", ".join(f"{i} +{v:.2f}" for i, v in t["change"].nlargest(5).items()))
        print("  biggest losses:", ", ".join(f"{i} {v:.2f}" for i, v in t["change"].nsmallest(5).items()))

    out = pd.concat(rows, ignore_index=True)[["category", "bus", "kind", "old", "new", "change"]]
    out.round(4).to_csv(GRID / "placement_check_2025.csv", index=False)
    cl = out.merge(b.assign(bus=model_bus)[["bus", "cluster"]].drop_duplicates("bus"), on="bus")
    mv = cl.assign(moved=cl["change"].clip(lower=0)).groupby("cluster")["moved"].sum().nlargest(8)
    print("\nclusters with the most energy moved (TWh, all categories):", mv.round(2).to_dict())
    print(f"wrote {GRID / 'placement_check_2025.csv'}")


if __name__ == "__main__":
    main()

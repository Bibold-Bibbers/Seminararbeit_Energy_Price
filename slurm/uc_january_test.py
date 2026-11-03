"""Unit-commitment test, January 2025 (2026-11-02): solve time and daily lignite profile, with vs. without UC."""
import sys, time
sys.path.insert(0, "scripts/grid")
import numpy as np, pandas as pd
from network import build_network, GRID
from market_run import solve

ent = pd.read_csv(GRID / "entsoe_generation_2025.csv", index_col=0, parse_dates=True)
units = pd.read_csv(GRID / "entsoe_generation_units_2025.csv").set_index("eic")
jan = ent.index.month == 1
out = {}
for uc in (False, True):
    t0 = time.time()
    n = build_network(level="clusters", unit_commitment=uc)
    print(f"uc={uc}: built in {time.time() - t0:.0f} s, committable {int(n.generators.committable.sum())}, "
          f"lignite generators {(n.generators.carrier == 'Lignite').sum()}", flush=True)
    t0 = time.time()
    solve(n, months=[1])
    print(f"uc={uc}: January solved in {time.time() - t0:.0f} s", flush=True)
    p = n.generators_t.p.loc[n.snapshots.month == 1]
    g = n.generators
    for area in ("50Hertz", "Amprion"):
        lig = g.index[(g.carrier == "Lignite") & g.bus.str.startswith(area)]
        out[(area, "uc" if uc else "base")] = p[lig].sum(axis=1).groupby(p.index.hour).mean() / 1e3
    if uc:
        st = n.generators_t.status.loc[n.snapshots.month == 1]
        starts = (st.diff() > 0.5).sum()
        print("starts in January per type:", starts.groupby(g.loc[starts.index, "carrier"]).sum().to_dict())
        print("chp floor rules:", len(n.meta["chp_floor"]))
for area in ("50Hertz", "Amprion"):
    eics = units.index[(units.fuel == "lignite") & (units.control_area == area)]
    r = ent.loc[jan, eics].sum(axis=1)
    out[(area, "real")] = r.groupby(r.index.hour).mean() / 1e3
d = pd.DataFrame(out).T
for area in ("50Hertz", "Amprion"):
    print(f"\n{area} lignite January, mean GW by hour (UTC):")
    for k in ("base", "uc", "real"):
        print(f"  {k:5s}" + " ".join(f"{v:5.1f}" for v in d.loc[(area, k)]))

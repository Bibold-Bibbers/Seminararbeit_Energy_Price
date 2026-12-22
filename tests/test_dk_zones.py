"""DK1 and DK2 as two countries (Lukas 2026-11-23): measured flow per Danish price zone and placement on each zone's
own ties (fetch_entsoe_physical_flows.py, network.measured_by_zone, full_grid_flows.injections)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import read

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "grid"))


def test_dk_zones_add_up_to_the_danish_total():
    z = read("border_flows_zone_hourly_2025.csv", index_col="time")
    total = read("border_flows_country_hourly_2025.csv", index_col="time")["DK"]
    assert len(z) == 8760
    assert np.allclose(z["DK1"] + z["DK2"], total.reindex(z.index), atol=0.2)
    assert (z["DK2"] == z["entsoe_DK2"]).all()  # DK2 = the ENTSO-E Kontek flow
    assert ((z["DK1"] + z["DK2"]) - (z["entsoe_DK1"] + z["entsoe_DK2"])).abs().mean() < 20  # sources agree


def test_measured_by_zone_uses_the_danish_zones():
    from network import measured_by_zone
    m = measured_by_zone()
    z = read("border_flows_zone_hourly_2025.csv", index_col="time")
    for k in ("DK1", "DK2"):
        assert np.allclose(m[k].values, z[k].values)
    flows = read("border_flows_country_hourly_2025.csv", index_col="time")
    for k in ("NL", "FR", "PL"):  # single-zone countries: the country's flow
        assert np.allclose(m[k].values, flows[k].values)


@pytest.mark.slow
def test_one_zone_placement_per_danish_zone():
    """One zone: each Danish zone's market exchange lands on its own ties. A shift of X MW from DK2 to DK1 (same
    Danish total) moves exactly X MW from the Kontek substation to the DK1 tie substations."""
    db = Path(__file__).resolve().parents[1] / "data/raw/grid/mastr/data/sqlite/open-mastr.db"
    if not db.exists() or db.stat().st_size == 0:  # else sqlite creates an empty file
        pytest.skip("MaStR database packed (unpack open-mastr.db.zst, see README.md)")
    import geopandas as gpd
    from border_capacities import CRS
    from check_bottlenecks import buses
    from full_grid_flows import Placer, bus_weights, grid, injections, interconnector_buses
    from network import GRID, measured_by_zone
    b = buses()
    _, bl, merged = grid(b)
    w = bus_weights(Placer(b, bl, merged), gpd.read_file(GRID / "cluster_areas.gpkg").to_crs(CRS),
                    pd.read_csv(GRID / "plants_clusters_2025.csv", dtype={"plz": str}))
    flows = read("border_flows_country_hourly_2025.csv", index_col="time")
    flows.index = pd.to_datetime(flows.index)
    mz = measured_by_zone()
    base, _, t = injections(w, bl, b, merged, flows=flows[["DK", "NL"]], flows_zone=mz[["DK1", "DK2", "NL"]])
    ref, _, _ = injections(w, bl, b, merged)
    assert np.allclose(base, ref, atol=1e-6), "market = measured must give the measured placement"
    shifted = mz[["DK1", "DK2", "NL"]].copy()
    shifted["DK1"] += 300.0
    shifted["DK2"] -= 300.0
    p, _, _ = injections(w, bl, b, merged, flows=flows[["DK", "NL"]], flows_zone=shifted)
    ic = interconnector_buses(b, merged, bl)
    bi = {x: i for i, x in enumerate(bl)}
    dk1 = sorted({bi[x] for x in ic.loc[ic["nb_zone"] == "DK1", "bus"]})
    dk2 = sorted({bi[x] for x in ic.loc[ic["nb_zone"] == "DK2", "bus"]})
    d = p - base
    assert np.allclose(d[:, dk1].sum(axis=1), 300.0) and np.allclose(d[:, dk2].sum(axis=1), -300.0)
    assert np.allclose(np.delete(d, dk1 + dk2, axis=1), 0.0)

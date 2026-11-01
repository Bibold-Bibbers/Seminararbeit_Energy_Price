"""A1 (decided by Lukas 2026-11-01): spread injections (load, onshore wind, solar, small plants) only go to real
substations; virtual buses and converters get none; a site with two voltage levels is one candidate split 50/50."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "grid"))
from check_bottlenecks import buses  # noqa: E402
from full_grid_flows import SUBSTATION_OVERRIDES, Placer, grid, injection_sites  # noqa: E402

FEDDERWARDEN = "way/31024391"  # converter station that is in our OSM download
WEHR_CABLE = "way/202865177"  # cable transition (Kabelanfang PSP Wehr): acts like a junction, no injection


@pytest.fixture(scope="module")
def setup():
    b = buses()
    _, bus_list, merged = grid(b)
    return b, merged, Placer(b, bus_list, merged), Placer(b, bus_list, merged, all_buses=True)


def test_sites_exclude_virtual_and_converters(setup):
    b, *_ = setup
    site = injection_sites(b)
    assert site[b["bus_id"].str.startswith("virtual").values].isna().all()
    assert site[(b["key"] == FEDDERWARDEN).values].isna().all()
    assert site[(b["key"] == WEHR_CABLE).values].isna().all()
    if SUBSTATION_OVERRIDES.exists():
        ov = pd.read_csv(SUBSTATION_OVERRIDES)
        assert set(ov["status"]) <= {"working", "converter", "disused", "gone", "construction"}
        for osm_id, status in zip(ov["osm_id"], ov["status"]):
            on = site[(b["key"] == osm_id).values]
            assert (on.notna() if status == "working" else on.isna()).all(), osm_id


def test_spread_only_on_real_substations(setup):
    b, merged, new, old = setup
    rng = np.random.default_rng(0)
    pts = b.sample(300, random_state=1)  # points at bus positions, incl. virtual ones
    xy = new.b.set_index("bus_id").loc[pts["bus_id"], ["X", "Y"]].values + rng.normal(0, 3000, (300, 2))
    rows = new.spread(pts["cluster"].reset_index(drop=True), xy[:, 0], xy[:, 1], np.ones(300))
    real = set(b["bus_id"][injection_sites(b).notna().values].map(lambda x: merged.get(x, x)))
    assert rows["bus"].isin(real).all()
    assert abs(rows["w"].sum() - 300) < 1e-6  # nothing lost
    old_rows = old.spread(pts["cluster"].reset_index(drop=True), xy[:, 0], xy[:, 1], np.ones(300))
    assert old_rows["bus"].str.startswith("virtual").any()  # the old placement did use junctions


def test_two_level_site_split_equally(setup):
    b, merged, new, _ = setup
    site = injection_sites(b)
    two = site.dropna().value_counts()
    key = two[two == 2].index[0]
    here = new.b[new.b["key"] == key]
    rows = new.spread(here["cluster"].iloc[:1].reset_index(drop=True), here["X"].values[:1], here["Y"].values[:1],
                      np.array([1.0]))
    on_site = rows[rows["bus"].isin(here["bus"])]
    assert len(on_site) == 2 and np.isclose(on_site["w"].iloc[0], on_site["w"].iloc[1])

"""Data tests for the inputs of the 5-node grid model (step 1), so they can be re-checked any time.

Two kinds of test:
- invariants: must always hold, whatever the data (sums add up, every row has a node, shares lie in 0..1)
- reference values: the numbers recorded in REFERENCE below. They only change when the data is
  deliberately rebuilt (e.g. a newer MaStR export); then check the new values and update REFERENCE.

Run:  .venv/bin/python -m pytest            (all tests, ~1 min; the MaStR checks need data/raw/grid/mastr/)
      .venv/bin/python -m pytest -m "not slow"   (skip the MaStR checks, a few seconds)
"""

import geopandas as gpd
import pandas as pd
import pytest
import shapely
from conftest import GRID, ROOT

NODES = ["50Hertz", "TenneT_North", "TenneT_South", "Amprion", "TransnetBW"]
TSO_AREAS = ["50Hertz", "TenneT", "Amprion", "TransnetBW"]
HOURS_2025 = 8760

# Reference values (as of 2026-10-25), with the tolerance each is checked to
REFERENCE = {
    "load_DE_TWh": (465.8, 0.5),
    "market_GW": (57.76, 0.01),
    "grid_reserve_GW": (8.8, 0.05),
    "capacity_reserve_GW": (1.4, 0.05),
    "plant_rows": 691,
    "substations": 781,
    "substations_from_osm": 618,
    "solar_GW": (108.8, 0.5),
    "onshore_GW": (65.4, 0.3),
    "offshore_GW": (9.2, 0.1),
    "biomass_GW": (9.0, 0.1),
    "hydro_GW": (5.4, 0.1),
    "population_M": (83.47, 0.05),
    "tennet_north_load_share": (0.446, 0.005),
    "tennet_north_south_70pct_MW": (6632, 1),
}
# North share of TenneT generation per series, from capacity
REFERENCE_NORTH_SHARE = {"wind_onshore": 0.827, "wind_offshore": 1.0, "solar": 0.327, "biomass": 0.579,
                         "hydro": 0.029}


def near(value, key):
    ref, tol = REFERENCE[key]
    return abs(value - ref) <= tol


# --- SMARD hourly series per control area (fetch_smard_regions.py) -------------------------------------------

def test_smard_regions_complete(smard_regions):
    """Every series has 8,760 hours for DE and each control area where the technology exists."""
    counts = smard_regions.groupby(["series", "region"]).size()
    assert (counts == HOURS_2025).all(), counts[counts != HOURS_2025]
    assert set(smard_regions["region"]) == {"DE", *TSO_AREAS}
    assert smard_regions["MW"].notna().all()


def test_smard_areas_add_up_to_germany(smard_regions):
    """The four control areas add up to DE within 0.5 % per series over the year."""
    twh = smard_regions.groupby(["series", "region"])["MW"].sum().unstack()
    areas = twh[TSO_AREAS].sum(axis=1)
    big = twh["DE"] > 1e6  # ignore series under 1 TWh, where rounding dominates
    rel = (areas / twh["DE"] - 1)[big]
    assert rel.abs().max() < 0.005, rel


def test_smard_load_reference(smard_regions):
    load = smard_regions.query("series == 'load' and region == 'DE'")["MW"].sum() / 1e6
    assert near(load, "load_DE_TWh"), load


# --- TenneT split (split_tennet.py) ----------------------------------------------------------------------------

def test_nodes_complete(smard_nodes):
    assert set(smard_nodes["node"]) == set(NODES)
    counts = smard_nodes.groupby(["series", "node"]).size()
    assert (counts == HOURS_2025).all()
    assert smard_nodes["MW"].notna().all()


def test_tennet_halves_add_up_every_hour(smard_regions, smard_nodes):
    """North + South = SMARD TenneT in every hour and series."""
    tennet = smard_regions[smard_regions["region"] == "TenneT"].set_index(["time", "series"])["MW"]
    halves = (smard_nodes[smard_nodes["node"].str.startswith("TenneT")]
              .groupby(["time", "series"])["MW"].sum())
    diff = (halves - tennet.reindex(halves.index)).abs()
    assert len(halves) == len(tennet)
    assert diff.max() < 1e-6


def test_other_areas_pass_through(smard_regions, smard_nodes):
    """50Hertz, Amprion and TransnetBW are SMARD's values, unchanged."""
    for area in ["50Hertz", "Amprion", "TransnetBW"]:
        a = smard_regions[smard_regions["region"] == area].set_index(["time", "series"])["MW"].sort_index()
        b = smard_nodes[smard_nodes["node"] == area].set_index(["time", "series"])["MW"].sort_index()
        pd.testing.assert_series_equal(a, b, check_names=False)


def test_halves_keep_profile(smard_regions, smard_nodes):
    """Each half is SMARD TenneT times one constant share, so the hourly shape is unchanged."""
    tennet = smard_regions[smard_regions["region"] == "TenneT"].set_index(["time", "series"])["MW"]
    north = smard_nodes[smard_nodes["node"] == "TenneT_North"].set_index(["time", "series"])["MW"]
    ratio = (north / tennet.reindex(north.index))[tennet.reindex(north.index).abs() > 100]
    spread = ratio.groupby(level="series").agg(lambda r: r.max() - r.min())
    assert (spread < 1e-9).all(), spread


def test_split_shares_valid(split_shares):
    assert split_shares["north_share"].between(0, 1).all()
    assert near(split_shares.at["load", "north_share"], "tennet_north_load_share")
    for series, ref in REFERENCE_NORTH_SHARE.items():
        assert split_shares.at[series, "north_share"] == pytest.approx(ref, abs=0.005), series


def test_no_negative_generation(smard_nodes):
    gen = smard_nodes[smard_nodes["series"] != "load"]
    assert (gen["MW"] >= -1e-9).all()


# --- Load weights per municipality (split_tennet.py) -----------------------------------------------------------

def test_every_municipality_has_a_node(municipalities):
    assert municipalities["node"].isin(NODES).all()
    assert municipalities["AGS"].is_unique
    assert near(municipalities["population"].sum() / 1e6, "population_M")


@pytest.mark.parametrize("city, node", [
    ("München", "TenneT_South"), ("Nürnberg", "TenneT_South"), ("Hannover", "TenneT_North"),
    ("Bremen", "TenneT_North"), ("Kiel", "TenneT_North"), ("Köln", "Amprion"), ("Dortmund", "Amprion"),
    ("Stuttgart", "TransnetBW"), ("Berlin", "50Hertz"), ("Hamburg", "50Hertz"), ("Leipzig", "50Hertz"),
])
def test_city_landmarks(municipalities, city, node):
    row = municipalities[municipalities["municipality"] == city].sort_values("population").iloc[-1]
    assert row["node"] == node


def test_load_method_vs_smard(municipalities, smard_regions):
    """Population x consumption per head, summed per control area, stays within 4 points of SMARD's load share.

    Recorded 2026-10-25: 50Hertz 20.3 vs 21.8 %, Amprion 35.0 vs 36.2, TenneT 33.0 vs 29.8, TransnetBW 11.7 vs 12.1.
    """
    tso = municipalities["node"].replace({"TenneT_North": "TenneT", "TenneT_South": "TenneT"})
    model = municipalities.groupby(tso)["load_weight"].sum()
    model = model / model.sum()
    load = smard_regions[(smard_regions["series"] == "load") & (smard_regions["region"] != "DE")]
    smard = load.groupby("region")["MW"].sum()
    smard = smard / smard.sum()
    assert ((model - smard).abs() < 0.04).all(), (model - smard)


def test_load_split_robust_to_method(municipalities):
    """Population only and population x consumption per head give nearly the same TenneT North share."""
    t = municipalities[municipalities["node"].str.startswith("TenneT")]
    by_pop = t.groupby("node")["population"].sum()
    by_load = t.groupby("node")["load_weight"].sum()
    share = lambda s: s["TenneT_North"] / s.sum()  # noqa: E731
    assert abs(share(by_pop) - share(by_load)) < 0.01


# --- Renewable capacity per node (assign_units.py) -------------------------------------------------------------

def test_re_capacity_reference(re_capacity):
    gw = re_capacity.sum(axis=1) / 1000
    for tech, key in [("solar", "solar_GW"), ("wind_onshore", "onshore_GW"), ("wind_offshore", "offshore_GW"),
                      ("biomass", "biomass_GW"), ("hydro", "hydro_GW")]:
        assert near(gw[tech], key), (tech, gw[tech])


def test_offshore_only_at_the_coast(re_capacity):
    off = re_capacity.loc["wind_offshore"]
    assert off[["TenneT_South", "Amprion", "TransnetBW"]].sum() == 0
    assert off["50Hertz"] == pytest.approx(1800, abs=100)  # Baltic Sea parks


def test_re_full_load_hours_similar_across_tso(re_capacity, smard_regions):
    """SMARD 2025 generation / MaStR capacity per control area lies in a plausible, similar range."""
    tso = re_capacity.T.rename(index={"TenneT_North": "TenneT", "TenneT_South": "TenneT"}).groupby(level=0).sum().T
    twh = smard_regions.groupby(["series", "region"])["MW"].sum() / 1e6
    ranges = {"wind_onshore": (1400, 1900), "solar": (550, 850), "biomass": (3000, 4600)}
    for tech, (lo, hi) in ranges.items():
        for area in TSO_AREAS:
            flh = twh[(tech, area)] / tso.at[tech, area] * 1e6
            assert lo <= flh <= hi, (tech, area, round(flh))


# --- Conventional plants per node (assign_plants.py) -----------------------------------------------------------

def test_plants_reference(plants):
    assert len(plants) == REFERENCE["plant_rows"]
    gw = plants.groupby("role")["p_nom_MW"].sum() / 1000
    assert near(gw["market"], "market_GW")
    assert near(gw["grid_reserve"], "grid_reserve_GW")
    assert near(gw["capacity_reserve"], "capacity_reserve_GW")
    assert plants["node"].isin(NODES + ["unlocated"]).all()
    assert (plants["node"] == "unlocated").sum() == 6


def test_market_plants_have_costs(plants):
    market = plants[plants["role"] == "market"]
    assert market["marginal_cost_EUR_MWh"].notna().all()
    assert (market["p_nom_MW"] > 0).all()


@pytest.mark.parametrize("unit, node", [
    ("Emsland B GT1", "Amprion"), ("bnBm GasKW BIB GT1", "Amprion"), ("bnBm Gaskraftwerk Leipheim", "Amprion"),
    ("Neurath F", "Amprion"), ("Irsching 6", "TenneT_South"), ("Staudinger 5", "TenneT_South"),
    ("Kraftwerk Wilhelmshaven Onyx", "TenneT_North"), ("Kraftwerk Jänschwalde Block A", "50Hertz"),
    ("Boxberg Block N", "50Hertz"), ("Rheinhafen-Dampfkraftwerk RDK 7", "TransnetBW"),
])
def test_plant_landmarks(plants, unit, node):
    assert (plants.loc[plants["unit"] == unit, "node"] == node).all()
    assert (plants["unit"] == unit).any()


# --- Substations, node areas and border capacities (tso_areas.py, border_capacities.py) ------------------------

def test_substations(buses):
    assert len(buses) == REFERENCE["substations"]
    assert (buses["source"] == "osm").sum() == REFERENCE["substations_from_osm"]
    assert buses["node"].isin(NODES).all()


@pytest.mark.parametrize("name, lon, lat, node", [
    ("Würgassen (NRW, TenneT)", 9.39, 51.64, "TenneT_North"),
    ("Biblis (Hesse, Amprion)", 8.42, 49.63, "Amprion"),
    ("Grafenrheinfeld (Bavaria)", 10.20, 50.00, "TenneT_South"),
    ("Brunsbüttel (Schleswig-Holstein)", 9.15, 53.90, "TenneT_North"),
    ("Philippsburg (Baden-Württemberg)", 8.44, 49.25, "TransnetBW"),
    ("Hamburg Ost (50Hertz)", 10.13, 53.56, "50Hertz"),
])
def test_node_area_landmarks(name, lon, lat, node):
    areas = gpd.read_file(GRID / "node_areas.gpkg")
    point = gpd.GeoSeries([shapely.Point(lon, lat)], crs="EPSG:4326").to_crs(areas.crs).iloc[0]
    assert areas.loc[areas.contains(point), "node"].tolist() == [node], name


def test_border_capacities(borders):
    assert len(borders) == 7
    pairs = {frozenset(p) for p in zip(borders["from"], borders["to"])}
    assert len(pairs) == 7  # each border once
    assert (borders["capacity_60pct_MW"] < borders["capacity_70pct_MW"]).all()
    assert (borders["capacity_70pct_MW"] < borders["capacity_80pct_MW"]).all()
    ns = borders[(borders["from"] == "TenneT_North") & (borders["to"] == "TenneT_South")]
    assert near(ns["capacity_70pct_MW"].iloc[0], "tennet_north_south_70pct_MW")


# --- Capacity-share assumption vs. official state statistics (needs MaStR, slow) -------------------------------

@pytest.mark.slow
def test_state_full_load_hours():
    """Known limitation, recorded 2026-10-25: solar in BY/HE yields more per MW than in SH/NI, so the North's solar
    share (32.7 %) is ~2 points too high (30.9 % corrected). Fails if the gap grows beyond 4 points."""
    db = ROOT / "data" / "raw" / "grid" / "mastr" / "data" / "sqlite" / "open-mastr.db"
    if not db.exists() or db.stat().st_size == 0:  # else sqlite creates an empty file
        pytest.skip("MaStR database missing or packed (fetch_mastr.py, or unpack open-mastr.db.zst, see README.md)")
    from split_tennet import corrected_north_share, state_full_load_hours
    flh = state_full_load_hours(refresh=False)
    shares = pd.read_csv(GRID / "tennet_split_shares.csv").set_index("series")["north_share"]
    solar = shares["solar"]
    assert abs(corrected_north_share(solar, flh, "solar") - solar) < 0.04
    # inland onshore wind: the south (HE, BY) is not weaker than NRW/Brandenburg
    inland = flh.loc[["Nordrhein-Westfalen", "Brandenburg"], "wind"].mean()
    assert flh.loc[["Hessen", "Bayern"], "wind"].mean() >= 0.9 * inland

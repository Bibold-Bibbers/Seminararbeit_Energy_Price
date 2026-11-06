"""Wind/solar split over the clusters from ERA5 (export_re_sites.py, re_era5_profiles.py, network.era5_split):
the sites carry exactly the model's capacity, the split keeps every TSO area's SMARD total in every hour, and raw
ERA5 follows SMARD closely before scaling (only its shape is used).

Run:  .venv/bin/python -m pytest tests/test_re_era5.py
"""
import pandas as pd
import pytest

from conftest import GRID

TECHS = ["wind_onshore", "wind_offshore", "solar"]


def need(name):
    if not (GRID / name).exists():
        pytest.skip(f"{name} missing (export_re_sites.py / re_era5_profiles.py)")


@pytest.fixture(scope="module")
def split():
    need("re_era5_clusters_2025.csv")
    from network import node_series, read_inputs, tso_of
    era5, _, _ = read_inputs("clusters", add_back=False, era5=True)
    fixed, _, _ = read_inputs("clusters", add_back=False, era5=False)
    return era5, fixed, node_series(), tso_of


def test_sites_carry_the_model_capacity():
    need("re_sites_2025.csv")
    sites = pd.read_csv(GRID / "re_sites_2025.csv").groupby(["technology", "cluster"])["MW"].sum()
    ref = pd.read_csv(GRID / "re_capacity_clusters_2025.csv")
    ref = ref[ref["technology"].isin(TECHS)].set_index(["technology", "cluster"])["MW"]
    assert (sites.reindex(ref.index, fill_value=0) - ref).abs().max() < 1.0


@pytest.mark.parametrize("tech", TECHS)
def test_area_totals_unchanged_every_hour(split, tech):
    era5, fixed, nodes, tso_of = split
    a = era5[tech].T.groupby(tso_of(era5[tech].columns).values).sum().T
    b = nodes[tech].T.groupby(tso_of(nodes[tech].columns).values).sum().T[a.columns]
    assert (a - b).abs().max().max() < 0.5
    assert (fixed[tech].T.groupby(tso_of(fixed[tech].columns).values).sum().T[a.columns] - b).abs().max().max() < 0.5


@pytest.mark.parametrize("tech", TECHS)
def test_era5_follows_smard_before_scaling(split, tech):
    """Raw ERA5 area sums correlate with SMARD hour by hour (else the shares would be noise)."""
    _, _, nodes, tso_of = split
    raw = pd.read_csv(GRID / "re_era5_clusters_2025.csv", index_col=0, parse_dates=True)
    raw = raw[[c for c in raw.columns if c.startswith(tech + " ")]]
    r = raw.T.groupby(tso_of(raw.columns.str.split(" ").str[1]).values).sum().T
    s = nodes[tech].T.groupby(tso_of(nodes[tech].columns).values).sum().T.reindex(r.index)
    for area in r.columns:
        if s[area].abs().sum() > 0:
            assert r[area].corr(s[area]) > 0.85, (tech, area, r[area].corr(s[area]))

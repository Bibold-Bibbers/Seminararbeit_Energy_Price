"""Shared fixtures for the data tests: paths and the processed grid-model files, read once per test run."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
GRID = ROOT / "data" / "processed" / "grid"
sys.path.insert(0, str(ROOT / "scripts" / "grid"))


def read(name, **kwargs):
    path = GRID / name
    if not path.exists():
        pytest.skip(f"{name} missing, run the grid pipeline first (see README.md)")
    return pd.read_csv(path, **kwargs)


@pytest.fixture(scope="session")
def smard_regions():
    return read("smard_regions_hourly_2025.csv")


@pytest.fixture(scope="session")
def smard_nodes():
    return read("smard_nodes_hourly_2025.csv")


@pytest.fixture(scope="session")
def split_shares():
    return read("tennet_split_shares.csv").set_index("series")


@pytest.fixture(scope="session")
def municipalities():
    return read("municipality_load_weights.csv", dtype={"AGS": str})


@pytest.fixture(scope="session")
def plants():
    return read("plants_nodes_2025.csv", dtype={"plz": str})


@pytest.fixture(scope="session")
def re_capacity():
    return read("re_capacity_nodes_2025.csv").pivot(index="technology", columns="node", values="MW")


@pytest.fixture(scope="session")
def borders():
    return read("border_capacities_5node.csv")


@pytest.fixture(scope="session")
def buses():
    return read("buses_nodes.csv")

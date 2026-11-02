"""Tests for the n-1 redispatch on the real substations (phase B, n1_redispatch.py) and its line data.

Reference values as of 2026-10-27: main case = n-1 checked on 380 kV lines, static ratings with the 10 JAO line
corrections, full year (suffix _n1v380); update together with RESULTS.md when the run is deliberately changed.
"""

import numpy as np
import pandas as pd
import pytest
from conftest import GRID, ROOT, read

MAIN = "_n1v380"
REFERENCE = {  # since 2026-10-28 with the real RE curtailment added back (before: 17.8 / 10.5 / 7.4 / 0.69)
    "up_TWh": (20.3, 0.2),
    "down_TWh": (9.3, 0.2),
    "curtail_TWh": (11.1, 0.2),
    "bnetza_found": (0.80, 0.02),
}
SENSITIVITIES = ["_n1lim120_n1v380", "_n1v380_dlr", "_n1v380_dlrjao"]  # all must need less redispatch than MAIN


def summary(sfx=MAIN):
    return read(f"n1_redispatch_summary_2025{sfx}.csv", header=[0, 1], index_col=0)


def found_share(sfx=MAIN):
    cmp = read(f"n1_redispatch_vs_bnetza_2023{sfx}.csv")
    dom = cmp[~cmp["verdict"].str.startswith("cross")]
    return dom.loc[dom["verdict"].str.startswith("found"), "bnetza_h_2023"].sum() / dom["bnetza_h_2023"].sum()


def test_reference_values():
    g = summary().loc["Germany", "TWh_per_year"]
    got = {"up_TWh": g["up"], "down_TWh": g["down"], "curtail_TWh": g["curtail"], "bnetza_found": found_share()}
    for key, (ref, tol) in REFERENCE.items():
        assert abs(got[key] - ref) <= tol, (key, got[key])


@pytest.mark.parametrize("sfx", [MAIN] + SENSITIVITIES)
def test_balanced_and_no_shedding(sfx):
    """What goes up (plants, reserve) equals what goes down (plants, curtailment); no load is shed."""
    g = summary(sfx).loc["Germany", "TWh_per_year"]
    assert g["shed"] < 0.001
    assert abs(g["up"] + g["grid_reserve"] - g["down"] - g["curtail"]) < 0.05


@pytest.mark.parametrize("sfx", [MAIN] + SENSITIVITIES)
def test_redispatch_never_saves_money(sfx):
    e = summary(sfx).loc["Germany", "mEUR_per_year"]
    assert e.drop("shed").sum() > 0


@pytest.mark.parametrize("sfx", SENSITIVITIES)
def test_looser_limits_need_less_redispatch(sfx):
    assert summary(sfx).loc["Germany", ("TWh_per_year", "up")] < summary().loc["Germany", ("TWh_per_year", "up")]


def test_hourly_balance():
    """Every hour: up + reserve + shedding = down + curtailment (hourly file is git-ignored; skipped if missing)."""
    h = read(f"n1_redispatch_hourly_2025{MAIN}.csv")
    t = h.groupby("time_utc")[["up", "down", "grid_reserve", "curtail", "shed"]].sum()
    gap = t["up"] + t["grid_reserve"] + t["shed"] - t["down"] - t["curtail"]
    assert len(t) == 8760
    assert gap.abs().max() < 1.0


def test_few_unrelievable_lines():
    """Only a handful of lines may keep a flow above their limit (slack): flows driven by fixed injections."""
    lines = read(f"n1_redispatch_lines_2025{MAIN}.csv")
    assert (lines["slack_h"] > 0).sum() <= 10
    path = GRID / f"n1_redispatch_constraints_2025{MAIN}.npz"
    if path.exists():  # git-ignored
        d = np.load(path)
        assert d["slack"].sum() / 1e6 < 0.1  # TWh-equivalent of MW above the limit, summed over line-hours


def test_line_corrections_consistent():
    """Every JAO correction names an existing OSM line and gives circuits, rating and reactance together."""
    from border_capacities import read_net
    corr = pd.read_csv(ROOT / "data" / "raw" / "grid" / "line_corrections.csv")
    assert corr["line_id"].is_unique
    assert (corr["circuits"] >= 1).all() and (corr["s_nom_MVA"] > 0).all() and (corr["x_ohm"] > 0).all()
    assert corr["source"].str.startswith("JAO").all()
    assert corr["line_id"].isin(read_net("lines.csv")["line_id"]).all()


FLAT = "_every4_flat70"  # comparison run (task 3, 2026-11-02): no n-1, every monitored line ≤ 70 % of its rating


def test_flat_limit_balanced_and_no_shedding():
    g = summary(FLAT).loc["Germany", "TWh_per_year"]
    assert g["shed"] < 0.001
    assert abs(g["up"] + g["grid_reserve"] - g["down"] - g["curtail"]) < 0.05


def test_flat_limit_held_after_redispatch():
    """After the redispatch no line is above 70 % of its rating, except lines reported with slack (unrelievable)."""
    lines = read(f"n1_redispatch_lines_2025{FLAT}.csv")
    path = GRID / f"n1_line_loading_2025{FLAT}.npz"
    if not path.exists():  # git-ignored
        pytest.skip(f"{path.name} missing")
    d = np.load(path)
    over = (np.abs(d["after_n0"]) > 71).any(axis=0)  # % of the real rating, rounded to whole percent
    slack_lines = set(lines.loc[lines["slack_h"] > 0, "line_id"])
    assert set(d["line_id"][over]) <= slack_lines

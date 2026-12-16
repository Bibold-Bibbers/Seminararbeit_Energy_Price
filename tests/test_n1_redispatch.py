"""Tests for the redispatch on the real substations (phase B, n1_redispatch.py) and its line data.

Reference values: main case since 2026-11-05 = n-1 on 380 kV with 120 % after an outage (suffix _n1lim120_n1v380);
comparisons kept on 2026-12-01 (Lukas) = flat 70 % without n-1 (_flat70, main 2026-11-02 to 11-05) and the neighbours
fixed at the measured flows (_nbfixed); all full year, static ratings with the JAO line corrections. The references of
the comparisons are from older model states until the batch rerun; update together with RESULTS.md when a run is
deliberately changed. Strict n-1, LP market and DLR runs were deleted (in git at 75f9781b).
"""

import numpy as np
import pandas as pd
import pytest
from conftest import GRID, ROOT, read

MAIN = "_n1lim120_n1v380"  # main case (Lukas): n-1 on 380 kV, 120 % after an outage (since 2026-11-05), market with
# unit commitment and start costs in the redispatch (since 2026-11-06), neighbours at their real price with the
# price-gap rule (since 2026-11-09)
FIXED = MAIN + "_nbfixed"  # same with the cross-border flows fixed at the measured values (main 2026-11-06 to 11-09)
FLAT = "_flat70"  # flat 70 %, no n-1: main case 2026-11-02 to 2026-11-05, now a comparison
REFERENCE = {  # full year 2025, with the real RE curtailment added back
    # UC market + start costs in the redispatch, ERA5 input, heat-floor and share fixes (2026-11-06)
    # + neighbours with the price-gap rule (2026-11-09)
    # + DK1 / DK2 as two countries (2026-11-24; before: 13.5 / 3.2 / 10.3 / 0.59)
    # + one-node market, Kriegers Flak, wind/solar bid 0 (batch 2026-12-03/04; before: 13.15 / 3.23 / 9.95 / 0.59,
    #   fixed 13.5 / 3.5 / 10.0 / 0.59, flat 70 % 17.3 / 9.1 / 8.3 / 0.69)
    MAIN: {"up_TWh": (13.16, 0.2), "down_TWh": (3.23, 0.2), "curtail_TWh": (9.96, 0.2), "bnetza_found": (0.63, 0.02)},
    FIXED: {"up_TWh": (12.92, 0.2), "down_TWh": (3.49, 0.2), "curtail_TWh": (9.45, 0.2), "bnetza_found": (0.59, 0.02)},
    # since 2026-11-05: change cost 20 €/MW in the redispatch (before: 18.0 / 9.9 / 8.1 / 0.69; n-1 20.3 / 9.3 / 11.0)
    FLAT: {"up_TWh": (18.15, 0.2), "down_TWh": (6.25, 0.2), "curtail_TWh": (12.09, 0.2), "bnetza_found": (0.88, 0.02)},
}
MAX_SLACK_LINES = {FLAT: 21, MAIN: 14, FIXED: 10}  # MAIN: see MAX_SHED_TWH  # unrelievable lines: 70 % binds more 220 kV lines (15 vs. 7 in 2025)
# MAIN 12 -> 14 (2026-11-20, price-gap rule caps only): 13 lines, the 2 new ones Munich 220 kV (TenneT_South_5,
# way/30859575 and way/41931917) with 1 hour each
# zone runs on the main model's market (zonal_uc.py, 2026-11-09): the same 4 GWh shedding in the same CZ/AT hours
ZONES = [f"{MAIN}_{c}" for c in ("z2", "z3_entsoe", "z3_tso", "z4_entsoe", "z4_tso", "z5_entsoe")]
# 2026-11-24 (zones per substation, DE5): 4-6 GWh in every split, as in one zone mostly TenneT_South (the CZ-border
# artefact below, MAX_SHED_TWH) + 1 GWh 50Hertz; DE3 5, DE5 6 GWh (before 0.005); DE3 / DE4 = ENTSO-E ID 12 / 13
# (2026-12-15): 4 / 3 GWh
MAX_SHED_ZONES = 0.007


def summary(sfx=MAIN):
    return read(f"n1_redispatch_summary_2025{sfx}.csv", header=[0, 1], index_col=0)


def found_share(sfx=MAIN):
    cmp = read(f"n1_redispatch_vs_bnetza_2023{sfx}.csv")
    dom = cmp[~cmp["verdict"].str.startswith("cross")]
    return dom.loc[dom["verdict"].str.startswith("found"), "bnetza_h_2023"].sum() / dom["bnetza_h_2023"].sum()


@pytest.mark.parametrize("sfx", [MAIN, FIXED, FLAT])
def test_reference_values(sfx):
    g = summary(sfx).loc["Germany", "TWh_per_year"]
    got = {"up_TWh": g["up"], "down_TWh": g["down"], "curtail_TWh": g["curtail"], "bnetza_found": found_share(sfx)}
    for key, (ref, tol) in REFERENCE[sfx].items():
        assert abs(got[key] - ref) <= tol, (key, got[key])


MAX_SHED_TWH = {FLAT: 0.011, MAIN: 0.005, MAIN + "_z4_tso": 0.007}  # z4_tso 6 -> 7 (2026-11-20: 6 GWh, was 5)  # MAIN (price-gap rule): 4.2 GWh in 16 hours, mostly Franconia/Upper
# Palatinate (TenneT_South_3): where DE, CZ and AT had the same real price the curve is free and the market exports
# 3-4 GW more to CZ and AT than measured, which the grid at the CZ border cannot carry (the redispatch keeps the
# exchange fixed); 11 unrelievable lines vs. 5 with fixed flows. Fixed flows: no shedding  # 70 % full year 2025: ~1 GWh in 16 cluster-hours (Karlsruhe TransnetBW_1 7 Feb, max
# 113 MW; TenneT_North_3 Feb/Mar), same 10,000 €/MWh penalty as the slack, i.e. lines that cannot be kept below 70 %


@pytest.mark.parametrize("sfx", [MAIN, FIXED, FLAT] + ZONES)
def test_balanced_and_no_shedding(sfx):
    """What goes up (plants, reserve) equals what goes down (plants, curtailment); (almost) no load is shed."""
    g = summary(sfx).loc["Germany", "TWh_per_year"]
    assert g["shed"] < MAX_SHED_TWH.get(sfx, MAX_SHED_ZONES if sfx in ZONES else 0.001)
    assert abs(g["up"] + g["grid_reserve"] - g["down"] - g["curtail"]) < 0.05


@pytest.mark.parametrize("sfx", [MAIN, FIXED, FLAT] + ZONES)
def test_redispatch_never_saves_money(sfx):
    e = summary(sfx).loc["Germany", "mEUR_per_year"]
    assert e.drop("shed").sum() > 0


@pytest.mark.parametrize("sfx", [MAIN, FLAT] + ZONES)
def test_hourly_balance(sfx):
    """Every hour: up + reserve + shedding = down + curtailment (hourly file not in the repo; skipped if missing)."""
    h = read(f"n1_redispatch_hourly_2025{sfx}.csv")
    t = h.groupby("time_utc")[["up", "down", "grid_reserve", "curtail", "shed"]].sum()
    gap = t["up"] + t["grid_reserve"] + t["shed"] - t["down"] - t["curtail"]
    assert len(t) == 8760
    assert gap.abs().max() < 1.0


@pytest.mark.parametrize("sfx", [MAIN, FIXED, FLAT])
def test_few_unrelievable_lines(sfx):
    """Only a handful of lines may keep a flow above their limit (slack): flows driven by fixed injections."""
    lines = read(f"n1_redispatch_lines_2025{sfx}.csv")
    assert (lines["slack_h"] > 0).sum() <= MAX_SLACK_LINES[sfx]
    path = GRID / f"n1_redispatch_constraints_2025{sfx}.npz"
    if path.exists():  # not in the repo
        d = np.load(path)
        assert d["slack"].sum() / 1e6 < 0.1  # TWh-equivalent of MW above the limit, summed over line-hours


@pytest.mark.parametrize("sfx", [FLAT])
def test_flat_limit_held_after_redispatch(sfx):
    """After the redispatch no line is above 70 % of its rating, except lines reported with slack (unrelievable)."""
    lines = read(f"n1_redispatch_lines_2025{sfx}.csv")
    path = GRID / f"n1_line_loading_2025{sfx}.npz"
    if not path.exists():  # not in the repo
        pytest.skip(f"{path.name} missing")
    d = np.load(path)
    over = (np.abs(d["after_n0"]) > 71).any(axis=0)  # % of the real rating, rounded to whole percent
    slack_lines = set(lines.loc[lines["slack_h"] > 0, "line_id"])
    assert set(d["line_id"][over]) <= slack_lines


def test_line_corrections_consistent():
    """Every JAO correction names an existing OSM line and gives circuits, rating and reactance together."""
    from border_capacities import read_net
    corr = pd.read_csv(ROOT / "data" / "raw" / "grid" / "line_corrections.csv")
    assert corr["line_id"].is_unique
    assert (corr["circuits"] >= 1).all() and (corr["s_nom_MVA"] > 0).all() and (corr["x_ohm"] > 0).all()
    assert corr["source"].str.startswith("JAO").all()
    assert corr["line_id"].isin(read_net("lines.csv")["line_id"]).all()


@pytest.mark.parametrize("sfx", ZONES)
def test_zone_split_needs_less_redispatch(sfx):
    """Every split on the main model's market needs less redispatch than one zone (the zone prices move part of the
    north-south transport into the market)."""
    assert summary(sfx).loc["Germany", ("TWh_per_year", "up")] < summary(MAIN).loc["Germany", ("TWh_per_year", "up")]

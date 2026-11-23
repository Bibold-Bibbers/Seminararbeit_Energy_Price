"""Archived 2026-11-23 from tests/test_clusters.py: the redispatch run of the old 34-cluster model
(redispatch.py --level clusters, 70 % limits on the equivalent lines). Reference values as of 2026-10-26.
Not run by the test suite (archive/ is outside tests/)."""

from conftest import read

REFERENCE = {"redispatch_up_TWh": (11.44, 0.05), "curtail_TWh": (3.06, 0.05)}


def test_redispatch_clusters():
    s = read("redispatch_summary_2025_clusters.csv", header=[0, 1], index_col=0)
    lines = read("redispatch_lines_2025_clusters.csv")
    assert (lines["redispatch_flow_MW"].abs() <= lines["limit_MW"] + 1).all()
    assert s.loc["Germany", ("TWh", "shed")] == 0
    assert s.loc["Germany", "EUR"].sum() >= 0
    for key, col in [("redispatch_up_TWh", "up"), ("curtail_TWh", "curtail")]:
        ref, tol = REFERENCE[key]
        assert abs(s.loc["Germany", ("TWh", col)] - ref) <= tol, (key, s.loc["Germany", ("TWh", col)])

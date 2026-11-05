"""Grid model: what does the gap between model and real redispatch follow? Solar, wind, imports (2026-11-02).

Why: compare_ntp_redispatch.py found the model's redispatch with an inverted daily profile (model up peaks at 18 UTC
and dips at midday, real peaks at 7-9 UTC), and compare_entsoe_dispatch.py ruled out the market dispatch as the cause
(right daily rhythm per fuel). Candidates (decided with Lukas to test together): regional solar (A2: within a TSO area
every MW gets the same profile), wind (same rule), the imports fixed at the measured flows.

Method
- Gap per hour = model - real MW on the matched sites (compare_ntp_redispatch.real_hourly / model_hourly), for up and
  down separately.
- Explanatory series per hour: solar north (TenneT_North, 50Hertz) and south (TenneT_South, TransnetBW, Amprion),
  wind onshore + offshore (SMARD, smard_nodes_hourly_2025.csv; solar and wind as measured, after the TSOs' curtailment),
  net imports by border group (border_flows_country_hourly_2025.csv, positive = import into DE: north DK/NO/SE,
  south AT/CH/FR, rest BE/NL/LU/PL/CZ), load as a control.
- OLS on standardized series: coefficient = MW of gap per standard deviation of the series; R^2 of the full model and
  without each group. Daily pattern: mean gap per hour of day before and after removing the fitted part. Hours are
  autocorrelated, so no significance tests: read effect sizes, not p-values. A link is not proof (solar, load and
  imports move together; the regression only separates them as far as the data allow).

Output: data/processed/grid/redispatch_gap_drivers_2025{sfx}.csv (coefficients and R^2) and
        data/processed/grid/redispatch_gap_by_hour_2025{sfx}.csv (mean gap per hour of day, raw and residual)

Run:  .venv/bin/python scripts/grid/explain_redispatch_gap.py [--sfx _flat70 | _n1v380]   (~10 s)
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_ntp_redispatch import pieces_file, GRID, RAW, TIMES, model_hourly, real_hourly  # noqa: E402

NORTH = ["TenneT_North", "50Hertz"]
BORDERS = {"imp_north": ["DK", "NO", "SE"], "imp_south": ["AT", "CH", "FR"], "imp_rest": ["BE", "NL", "LU", "PL", "CZ"]}
GROUPS = {"solar": ["solar_north", "solar_south"], "wind": ["wind"], "imports": list(BORDERS), "load": ["load"]}


def drivers() -> pd.DataFrame:
    s = pd.read_csv(GRID / "smard_nodes_hourly_2025.csv", parse_dates=["time"])
    s = s.pivot_table(index="time", columns=["series", "node"], values="MW", aggfunc="sum")
    s.index = s.index.tz_convert("UTC") if s.index.tz is not None else s.index.tz_localize("UTC")
    nodes = s["solar"].columns
    x = pd.DataFrame(index=s.index)
    x["solar_north"] = s["solar"][[n for n in nodes if n in NORTH]].sum(axis=1)
    x["solar_south"] = s["solar"][[n for n in nodes if n not in NORTH]].sum(axis=1)
    x["wind"] = s["wind_onshore"].sum(axis=1) + s["wind_offshore"].sum(axis=1)
    x["load"] = s["load"].sum(axis=1)
    b = pd.read_csv(GRID / "border_flows_country_hourly_2025.csv", index_col=0, parse_dates=True)
    b.index = b.index.tz_localize("UTC") if b.index.tz is None else b.index
    for k, cs in BORDERS.items():
        x[k] = b[[c for c in cs if c in b.columns]].sum(axis=1)
    return x.reindex(TIMES)


def ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    A = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    fit = A @ beta
    return beta[1:], 1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum(), fit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sfx", default="_n1lim120_n1v380")  # main case since 2026-11-02; n-1: _n1v380
    args = parser.parse_args()

    sites = pd.read_csv(RAW / "ntp_plant_map.csv")
    pieces = pd.read_csv(pieces_file(args.sfx))
    names = pd.read_csv(RAW / "netztransparenz_redispatch_2025.csv", sep=None, engine="python")["BETROFFENE_ANLAGE"]
    site_of = {n: next((s.site for s in sites.itertuples() if re.search(s.ntp_regex, n)), None)
               for n in names.dropna().unique()}
    real, _, _ = real_hourly(site_of)
    model, _ = model_hourly(pieces, sites, args.sfx)
    x = drivers()
    assert x.notna().all().all(), "missing driver hours"
    z = (x - x.mean()) / x.std()
    cols = [c for g in GROUPS.values() for c in g]

    rows, by_hour = [], {}
    for direction in ("up", "down"):
        r = sum(v for (s, d), v in real.items() if d == direction)
        m = sum(v for (s, d), v in model.items() if d == direction)
        gap = m - r
        beta, r2, fit = ols(gap, z[cols].to_numpy())
        row = {"direction": direction, "gap_mean_MW": gap.mean(), "gap_std_MW": gap.std(), "R2_all": r2}
        row.update({f"coef_{c}": b for c, b in zip(cols, beta)})
        for g, gc in GROUPS.items():  # R^2 lost without the group = its own contribution beyond the others
            rest = [c for c in cols if c not in gc]
            row[f"R2_drop_without_{g}"] = r2 - ols(gap, z[rest].to_numpy())[1]
        rows.append(row)
        hod = TIMES.hour
        resid = gap - fit + gap.mean()
        by_hour[(direction, "gap_raw")] = pd.Series(gap).groupby(hod).mean()
        by_hour[(direction, "gap_after_drivers")] = pd.Series(resid).groupby(hod).mean()
        by_hour[(direction, "real")] = pd.Series(r).groupby(hod).mean()
        by_hour[(direction, "model")] = pd.Series(m).groupby(hod).mean()
    res = pd.DataFrame(rows)
    hours = pd.DataFrame(by_hour)
    res.round(4).to_csv(GRID / f"redispatch_gap_drivers_2025{args.sfx}.csv", index=False)
    hours.round(1).to_csv(GRID / f"redispatch_gap_by_hour_2025{args.sfx}.csv")

    print("Gap = model - real redispatch on the matched sites [MW]; coefficients in MW per standard deviation")
    print("std of the drivers [MW]: " + ", ".join(f"{c} {x[c].std():,.0f}" for c in cols))
    print(res.set_index("direction").T.round(2).to_string())
    for direction in ("up", "down"):
        h = hours[direction]
        swing = lambda s: s.max() - s.min()
        print(f"\n{direction}: mean gap by hour (UTC), raw vs. after removing the drivers "
              f"(swing {swing(h['gap_raw']):.0f} -> {swing(h['gap_after_drivers']):.0f} MW)")
        print("  raw   " + " ".join(f"{v:5.0f}" for v in h["gap_raw"]))
        print("  after " + " ".join(f"{v:5.0f}" for v in h["gap_after_drivers"]))


if __name__ == "__main__":
    main()

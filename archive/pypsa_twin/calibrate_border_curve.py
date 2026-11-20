"""Digital twin, step 4: calibrate the steepness s of the neighbours' step price curve per border.

Decided by Lukas 2026-11-03: step-shaped price curve centred on the measured flow (twin_network.add_neighbours).
s [€/MWh per GW] is the only free parameter per border. Market run (no internal line limits; cross-border lines at
70 %) on 4 sample weeks, one per season, for each s in GRID (same s on every border in a run); per country the s
with the smallest hourly RMSE against the measured net import is kept.

Result 2026-11-03: degenerate (RMSE falls monotonically in s), so s = 40 was set by Lukas (twin_network.SLOPE).
Output: pypsa_twin/data/border_curve_slopes.csv (country, slope, rmse_MW, corr; not read by default) and
        pypsa_twin/data/border_curve_calibration.csv (every country × s)

Run (PyPSA-Eur env, ~10 min):
  cd ~/Documents/Code/Uni/pypsa-eur && pixi run python ../Seminararbeit_Energy_Price/pypsa_twin/calibrate_border_curve.py
"""
import logging
import time

import numpy as np
import pandas as pd

from twin_network import DATA, SLOPES, THESIS_GRID, build, net_import

WEEKS = [("2025-01-13", "2025-01-20"), ("2025-04-14", "2025-04-21"), ("2025-07-14", "2025-07-21"),
         ("2025-10-13", "2025-10-20")]
GRID = [2.0, 5.0, 10.0, 20.0, 40.0]


def main() -> None:
    logging.basicConfig(level=logging.ERROR)
    real = pd.read_csv(THESIS_GRID / "border_flows_country_hourly_2025.csv", index_col="time", parse_dates=True)
    rows = []
    for s in GRID:
        t0 = time.time()
        model = []
        for start, end in WEEKS:
            n = build(start, end, limits=False, neighbours="curve", slope=s, plants="blocks", uc=False)
            n.optimize(solver_name="gurobi", solver_options={"OutputFlag": 0, "Threads": 4})
            m = net_import(n)
            m.index = m.index.tz_localize(None) if m.index.tz is not None else m.index
            model.append(m)
        m = pd.concat(model)
        r = real.reindex(m.index)
        for c in m.columns:
            e = m[c] - r[c]
            rows.append(dict(country=c, slope=s, rmse_MW=float(np.sqrt((e ** 2).mean())), bias_MW=float(e.mean()),
                             corr=m[c].corr(r[c]), model_std=m[c].std(), real_std=r[c].std()))
        print(f"s = {s:g}: {time.time() - t0:.0f} s")
    df = pd.DataFrame(rows).round(3)
    df.to_csv(DATA / "border_curve_calibration.csv", index=False)
    best = df.loc[df.groupby("country")["rmse_MW"].idxmin()]
    best[["country", "slope", "rmse_MW", "corr"]].to_csv(SLOPES, index=False)
    print(df.pivot(index="country", columns="slope", values="rmse_MW").round(0).to_string())
    print("chosen:\n" + best[["country", "slope", "rmse_MW", "bias_MW", "corr", "model_std", "real_std"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
